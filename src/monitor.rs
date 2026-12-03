use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub struct MemoryMonitor {
    over_limit: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    current_mb: Arc<AtomicU64>,
    limit_mb: u64,
}

impl MemoryMonitor {
    pub fn new(limit_mb: u64) -> Arc<Self> {
        Arc::new(MemoryMonitor {
            over_limit: Arc::new(AtomicBool::new(false)),
            stop: Arc::new(AtomicBool::new(false)),
            current_mb: Arc::new(AtomicU64::new(0)),
            limit_mb,
        })
    }

    pub fn spawn(self: &Arc<Self>) -> std::thread::JoinHandle<()> {
        let over = Arc::clone(&self.over_limit);
        let stop = Arc::clone(&self.stop);
        let cur = Arc::clone(&self.current_mb);
        let limit = self.limit_mb;
        std::thread::spawn(move || {
            let mut tick: u64 = 0;
            while !stop.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_secs(1));
                tick += 1;
                if tick % 30 != 0 { continue; }
                if stop.load(Ordering::Acquire) { break; }
                if let Some(rss) = read_rss_mb() {
                    cur.store(rss, Ordering::Relaxed);
                    if rss > limit {
                        eprintln!("WARNING: RSS {} MB exceeds limit {} MB", rss, limit);
                        over.store(true, Ordering::Release);
                    }
                }
            }
        })
    }

    pub fn is_over(&self) -> bool { self.over_limit.load(Ordering::Acquire) }
    pub fn stop(&self) { self.stop.store(true, Ordering::Release); }
}

#[cfg(target_os = "linux")]
fn read_rss_mb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn read_rss_mb() -> Option<u64> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    unsafe {
        let handle = GetCurrentProcess();
        let mut pmc: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        let ok = K32GetProcessMemoryInfo(
            handle,
            &mut pmc,
            std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        );
        if ok != 0 {
            Some((pmc.WorkingSetSize / (1024 * 1024)) as u64)
        } else {
            None
        }
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
fn read_rss_mb() -> Option<u64> {
    // macOS/BSD via getrusage
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
            let rss = ru.ru_maxrss as u64;
            // macOS: bytes; BSD: KB
            #[cfg(target_os = "macos")]
            { return Some(rss / (1024 * 1024)); }
            #[cfg(not(target_os = "macos"))]
            { return Some(rss / 1024); }
        }
    }
    None
}

#[cfg(not(any(target_os = "linux", target_os = "windows", unix)))]
fn read_rss_mb() -> Option<u64> { None }