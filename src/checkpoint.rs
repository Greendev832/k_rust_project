use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const CHECKPOINT_FILE: &str = "checkpoint.json";
pub const CHECKPOINT_TMP: &str = "checkpoint.json.tmp";
pub const CHECKPOINT_STALE: &str = "checkpoint.stale.json";
const CHECKPOINT_VERSION: u32 = 5;
const CHECKPOINT_FLUSH_SECS: u64 = 5;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CompletedRanges {
    pub ranges: Vec<(u64, u64)>,
}

impl CompletedRanges {
    pub fn contains(&self, b: u64) -> bool {
        self.ranges
            .binary_search_by(|&(s, e)| {
                if b < s { std::cmp::Ordering::Greater }
                else if b >= e { std::cmp::Ordering::Less }
                else { std::cmp::Ordering::Equal }
            })
            .is_ok()
    }

    pub fn insert(&mut self, b: u64) { self.insert_many(&[b]); }

    pub fn insert_many(&mut self, blocks: &[u64]) {
        if blocks.is_empty() {
            return;
        }
        let mut sorted = blocks.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        for &b in &sorted {
            if self.contains(b) {
                continue;
            }
            let mut start = b;
            let mut end = b.saturating_add(1);
            if end == start {
                continue;
            }
            let mut pos = self.ranges.partition_point(|&(s, _)| s < start);
            if pos > 0 && self.ranges[pos - 1].1 >= start {
                pos -= 1;
                start = self.ranges[pos].0;
                end = end.max(self.ranges[pos].1);
                self.ranges.remove(pos);
            }
            while pos < self.ranges.len() && self.ranges[pos].0 <= end {
                end = end.max(self.ranges[pos].1);
                self.ranges.remove(pos);
            }
            self.ranges.insert(pos, (start, end));
        }
    }

    pub fn total(&self) -> u64 { self.ranges.iter().map(|&(s, e)| e - s).sum() }
    pub fn is_empty(&self) -> bool { self.ranges.is_empty() }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint {
    pub version: u32,
    pub total_computed: u64,
    pub completed_labels: BTreeSet<String>,
    pub current: Option<TargetProgress>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetProgress {
    pub label: String,
    pub start_time_base: u64,
    pub end_time: u64,
    pub n_chunks: u64,
    pub completed: CompletedRanges,
}

impl Default for Checkpoint {
    fn default() -> Self {
        Checkpoint {
            version: CHECKPOINT_VERSION,
            total_computed: 0,
            completed_labels: BTreeSet::new(),
            current: None,
        }
    }
}

impl Checkpoint {
    pub fn load() -> Self {
        if !Path::new(CHECKPOINT_FILE).exists() { return Checkpoint::default(); }
        match fs::read_to_string(CHECKPOINT_FILE) {
            Ok(data) => match serde_json::from_str::<Checkpoint>(&data) {
                Ok(mut cp) => {
                    if cp.version != CHECKPOINT_VERSION {
                        eprintln!("WARNING: checkpoint version {} != {}, starting fresh", cp.version, CHECKPOINT_VERSION);
                        return Checkpoint::default();
                    }
                    if let Some(cur) = cp.current.clone() {
                        if cp.completed_labels.contains(&cur.label) { cp.current = None; }
                    }
                    cp
                }
                Err(e) => {
                    eprintln!("WARNING: checkpoint parse failed ({}), backing up", e);
                    let _ = fs::rename(CHECKPOINT_FILE, format!("{}.corrupt", CHECKPOINT_FILE));
                    Checkpoint::default()
                }
            },
            Err(e) => {
                eprintln!("WARNING: checkpoint read failed ({}), starting fresh", e);
                Checkpoint::default()
            }
        }
    }

    pub fn save_atomic(&self) -> bool {
        let json = match serde_json::to_string_pretty(self) {
            Ok(s) => s,
            Err(e) => { eprintln!("ERROR: checkpoint serialize failed: {}", e); return false; }
        };
        for attempt in 0..3 {
            let res = (|| -> std::io::Result<()> {
                let mut f = File::create(CHECKPOINT_TMP)?;
                f.write_all(json.as_bytes())?;
                f.sync_all()?;
                drop(f);
                if let Err(e) = fs::rename(CHECKPOINT_TMP, CHECKPOINT_FILE) {
                    eprintln!("WARNING: rename failed ({}), falling back to copy", e);
                    fs::copy(CHECKPOINT_TMP, CHECKPOINT_FILE)?;
                    let _ = fs::remove_file(CHECKPOINT_TMP);
                }
                // Directory fsync is Unix-only (Windows has no equivalent).
                #[cfg(unix)]
                {
                    if let Ok(dir) = File::open(".") { let _ = dir.sync_all(); }
                }
                Ok(())
            })();
            match res {
                Ok(()) => return true,
                Err(e) => {
                    eprintln!("WARNING: checkpoint save failed: {} (attempt {}/3)", e, attempt + 1);
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
        false
    }
}

pub struct SharedCheckpoint {
    inner: Mutex<Checkpoint>,
    dirty: AtomicBool,
    stop: AtomicBool,
}

impl SharedCheckpoint {
    pub fn new(cp: Checkpoint) -> Arc<Self> {
        Arc::new(SharedCheckpoint {
            inner: Mutex::new(cp),
            dirty: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        })
    }

    pub fn update<F: FnOnce(&mut Checkpoint)>(&self, f: F) {
        { let mut g = self.inner.lock().unwrap(); f(&mut g); }
        self.dirty.store(true, Ordering::Release);
    }

    pub fn with<F: FnOnce(&mut Checkpoint) -> R, R>(&self, f: F) -> R {
        let mut g = self.inner.lock().unwrap();
        f(&mut g)
    }

    pub fn mark_dirty(&self) { self.dirty.store(true, Ordering::Release); }

    pub fn flush_if_dirty(&self) -> bool {
        if !self.dirty.swap(false, Ordering::AcqRel) { return true; }
        let snap = self.snapshot();
        let ok = snap.save_atomic();
        if !ok { self.dirty.store(true, Ordering::Release); return false; }
        if self.dirty.load(Ordering::Acquire) { return self.flush_if_dirty(); }
        true
    }

    pub fn snapshot(&self) -> Checkpoint { self.inner.lock().unwrap().clone() }
    pub fn request_stop(&self) { self.stop.store(true, Ordering::Release); }
    pub fn should_stop(&self) -> bool { self.stop.load(Ordering::Acquire) }
}

pub fn spawn_flusher(shared: Arc<SharedCheckpoint>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        while !shared.should_stop() {
            std::thread::sleep(Duration::from_secs(CHECKPOINT_FLUSH_SECS));
            shared.flush_if_dirty();
        }
        shared.mark_dirty();
        shared.flush_if_dirty();
    })
}

pub fn ensure_target_progress(
    shared: &SharedCheckpoint,
    label: &str,
    start_time_base: u64,
    end_time: u64,
    n_chunks: u64,
) -> (CompletedRanges, bool) {
    shared.with(|cp| {
        let reuse = matches!(
            cp.current.as_ref(),
            Some(p) if p.label == label
                && p.start_time_base == start_time_base
                && p.end_time == end_time
                && p.n_chunks == n_chunks
        );
        if reuse {
            let p = cp.current.as_ref().unwrap();
            return (p.completed.clone(), true);
        }
        if let Some(stale) = cp.current.take() {
            eprintln!("WARNING: stale checkpoint for label='{}', backing up to {}", stale.label, CHECKPOINT_STALE);
            if let Ok(j) = serde_json::to_string_pretty(&stale) {
                let _ = fs::write(CHECKPOINT_STALE, j);
            }
        }
        cp.current = Some(TargetProgress {
            label: label.into(),
            start_time_base,
            end_time,
            n_chunks,
            completed: CompletedRanges::default(),
        });
        (CompletedRanges::default(), false)
    })
}

pub fn record_blocks_done(shared: &SharedCheckpoint, label: &str, blocks: &[u64]) {
    if blocks.is_empty() { return; }
    shared.update(|cp| {
        if let Some(cur) = cp.current.as_mut() {
            if cur.label == label { cur.completed.insert_many(blocks); }
        }
    });
}

pub fn mark_target_completed_if_complete(
    shared: &SharedCheckpoint,
    label: &str,
    computed: u64,
    expected_blocks: u64,
) -> bool {
    let complete = shared.with(|cp| {
        let actual = cp.current.as_ref()
            .filter(|p| p.label == label)
            .map(|p| p.completed.total())
            .unwrap_or(0);
        if actual != expected_blocks {
            eprintln!("ERROR: '{}' incomplete: {}/{} blocks done — target NOT marked completed", label, actual, expected_blocks);
            return false;
        }
        cp.total_computed = cp.total_computed.saturating_add(computed);
        cp.completed_labels.insert(label.into());
        if cp.current.as_ref().map(|c| c.label == label).unwrap_or(false) {
            cp.current = None;
        }
        true
    });
    // `with` does not set the dirty flag. Without this, a successful
    // completion is dropped by flush_if_dirty.
    if complete {
        shared.mark_dirty();
    }
    complete
}

#[cfg(test)]
mod tests {
    use super::CompletedRanges;

    #[test]
    fn coalesces_out_of_order_and_across_gaps() {
        let mut c = CompletedRanges::default();
        c.insert_many(&[0, 2, 5]);
        assert_eq!(c.ranges, vec![(0, 1), (2, 3), (5, 6)]);
        c.insert_many(&[1, 4, 3]);
        assert_eq!(c.ranges, vec![(0, 6)]);
        assert_eq!(c.total(), 6);
        assert!(c.contains(0));
        assert!(c.contains(5));
        assert!(!c.contains(6));
    }

    #[test]
    fn distant_block_starts_stay_separate() {
        let mut c = CompletedRanges::default();
        c.insert_many(&[1000, 5000, 1000]);
        assert_eq!(c.ranges, vec![(1000, 1001), (5000, 5001)]);
        assert_eq!(c.total(), 2);
        assert!(c.contains(1000));
        assert!(!c.contains(1001));
        assert!(!c.contains(3000));
        assert!(c.contains(5000));
    }
}