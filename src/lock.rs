use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

pub const LOCK_FILE: &str = "miner.lock";

pub struct InstanceLock {
    path: PathBuf,
}

impl InstanceLock {
    pub fn acquire() -> Result<Self, String> {
        let path = PathBuf::from(LOCK_FILE);
        if path.exists() {
            if let Ok(c) = fs::read_to_string(&path) {
                if let Ok(pid) = c.trim().parse::<u32>() {
                    if is_pid_alive(pid) {
                        return Err(format!(
                            "another instance is running (pid={}); remove {} if this is wrong",
                            pid, LOCK_FILE
                        ));
                    }
                }
            }
            let _ = fs::remove_file(&path);
        }
        let pid = std::process::id();

        #[cfg(unix)]
        let open_result = {
            use std::os::unix::fs::OpenOptionsExt;
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o644)
                .open(&path)
        };

        #[cfg(windows)]
        let open_result = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path);

        #[cfg(not(any(unix, windows)))]
        let open_result = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path);

        match open_result {
            Ok(mut f) => {
                writeln!(f, "{}", pid).map_err(|e| e.to_string())?;
                f.sync_all().map_err(|e| e.to_string())?;
                Ok(InstanceLock { path })
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                Err("lock file created concurrently by another instance".into())
            }
            Err(e) => Err(format!("failed to create lock file: {}", e)),
        }
    }
}

impl Drop for InstanceLock {
    fn drop(&mut self) { let _ = fs::remove_file(&self.path); }
}

#[cfg(target_os = "linux")]
fn is_pid_alive(pid: u32) -> bool {
    use std::path::Path;
    if !Path::new(&format!("/proc/{}", pid)).exists() { return false; }
    if let Ok(s) = fs::read_to_string(format!("/proc/{}/stat", pid)) {
        if let Some(st) = s.split_whitespace().nth(2) { return st != "Z"; }
    }
    true
}

#[cfg(target_os = "windows")]
fn is_pid_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    // STILL_ACTIVE (259): the process object exists and has not exited.
    const STILL_ACTIVE: u32 = 259;
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return false;
        }
        let mut code: u32 = 0;
        let ok = GetExitCodeProcess(handle, &mut code);
        let _ = CloseHandle(handle);
        ok != 0 && code == STILL_ACTIVE
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn is_pid_alive(pid: u32) -> bool {
    // Unix (macOS/BSD): kill(pid, 0) == 0 → alive
    #[cfg(unix)]
    unsafe {
        libc::kill(pid as i32, 0) == 0
    }
    #[cfg(not(unix))]
    { let _ = pid; false }
}