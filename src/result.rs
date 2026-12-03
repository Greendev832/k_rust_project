use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const RESULT_FILE: &str = "found_keys.jsonl";
const LEGACY_RESULT_FILE: &str = "found_keys.txt";
const MAX_RESULT_BYTES: u64 = 100 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MatchRecord {
    label: String,
    k: String,
    r: String,
    ts: u64,
}

pub struct ResultWriter {
    path: PathBuf,
    seen: Mutex<HashSet<(String, [u8; 32])>>,
}

impl ResultWriter {
    pub fn new(path: &str) -> Self {
        if let Ok(meta) = fs::metadata(path) {
            if meta.len() > MAX_RESULT_BYTES {
                let ts = now_secs();
                let archive = format!("{}.{}", path, ts);
                if fs::rename(path, &archive).is_ok() {
                    eprintln!("INFO: rotated {} -> {}", path, archive);
                }
            }
        }

        let mut seen = HashSet::new();
        if let Ok(f) = fs::File::open(path) {
            let reader = BufReader::new(f);
            for line in reader.lines().flatten() {
                if let Ok(rec) = serde_json::from_str::<MatchRecord>(&line) {
                    if let Ok(kb) = hex::decode(&rec.k) {
                        if kb.len() == 32 {
                            let mut arr = [0u8; 32];
                            arr.copy_from_slice(&kb);
                            seen.insert((rec.label, arr));
                        }
                    }
                }
            }
            eprintln!("INFO: loaded {} existing result(s) from {}", seen.len(), path);
        }

        if PathBuf::from(LEGACY_RESULT_FILE).exists() {
            eprintln!("INFO: migrating legacy {} -> {}", LEGACY_RESULT_FILE, path);
            if let Ok(f) = fs::File::open(LEGACY_RESULT_FILE) {
                let reader = BufReader::new(f);
                let mut out = OpenOptions::new().create(true).append(true).open(path).ok();
                for line in reader.lines().flatten() {
                    if let Some((label, k, r)) = parse_legacy(&line) {
                        if seen.insert((label.clone(), k)) {
                            if let Some(ref mut f) = out {
                                let rec = MatchRecord {
                                    label, k: hex::encode(k), r: hex::encode(r), ts: now_secs(),
                                };
                                if let Ok(s) = serde_json::to_string(&rec) {
                                    let _ = writeln!(f, "{}", s);
                                }
                            }
                        }
                    }
                }
                if let Some(f) = out {
                    let _ = f.sync_all();
                }
            }
            let _ = fs::rename(LEGACY_RESULT_FILE, format!("{}.migrated", LEGACY_RESULT_FILE));
        }

        ResultWriter { path: PathBuf::from(path), seen: Mutex::new(seen) }
    }

    pub fn persist(&self, label: &str, k: &[u8; 32], r: &[u8; 32]) -> bool {
        let key = (label.to_string(), *k);
        { let seen = self.seen.lock().unwrap(); if seen.contains(&key) { return true; } }
        let rec = MatchRecord {
            label: label.into(), k: hex::encode(k), r: hex::encode(r), ts: now_secs(),
        };
        let line = match serde_json::to_string(&rec) {
            Ok(s) => s + "\n",
            Err(e) => { eprintln!("ERROR: result serialize failed: {}", e); return false; }
        };
        for attempt in 0..3 {
            match OpenOptions::new().create(true).append(true).open(&self.path) {
                Ok(mut f) => {
                    if f.write_all(line.as_bytes()).is_ok() && f.sync_all().is_ok() {
                        self.seen.lock().unwrap().insert(key);
                        return true;
                    }
                }
                Err(e) => eprintln!("WARNING: result open failed: {} (attempt {}/3)", e, attempt + 1),
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        false
    }
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn parse_legacy(line: &str) -> Option<(String, [u8; 32], [u8; 32])> {
    let mut label = None;
    let mut k = None;
    let mut r = None;
    for part in line.split_whitespace() {
        if let Some(v) = part.strip_prefix("label=") { label = Some(v.to_string()); }
        else if let Some(v) = part.strip_prefix("k=") {
            let b = hex::decode(v).ok()?;
            if b.len() == 32 { let mut a = [0u8; 32]; a.copy_from_slice(&b); k = Some(a); }
        } else if let Some(v) = part.strip_prefix("r=") {
            let b = hex::decode(v).ok()?;
            if b.len() == 32 { let mut a = [0u8; 32]; a.copy_from_slice(&b); r = Some(a); }
        }
    }
    Some((label?, k?, r?))
}