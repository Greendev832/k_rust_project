use crate::checkpoint::SharedCheckpoint;
use std::sync::Arc;

// ---------- Unix (Linux / macOS / BSD) ----------
#[cfg(unix)]
pub fn install(shared: Arc<SharedCheckpoint>) {
    use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
    use signal_hook::iterator::Signals;

    let mut signals = match Signals::new([SIGINT, SIGTERM, SIGHUP]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("WARNING: failed to install signal handlers: {}", e);
            return;
        }
    };

    std::thread::spawn(move || {
        for sig in signals.forever() {
            let name = match sig {
                SIGINT => "SIGINT",
                SIGTERM => "SIGTERM",
                SIGHUP => "SIGHUP",
                _ => "signal",
            };
            eprintln!(
                "\nINFO: {} received — flushing checkpoint and requesting graceful stop",
                name
            );
            shared.mark_dirty();
            shared.flush_if_dirty();
            shared.request_stop();
        }
    });
}

// ---------- Windows ----------
#[cfg(windows)]
pub fn install(shared: Arc<SharedCheckpoint>) {
    if let Err(e) = ctrlc::set_handler(move || {
        eprintln!(
            "\nINFO: SIGINT (Ctrl-C) received — flushing checkpoint and requesting graceful stop"
        );
        shared.mark_dirty();
        shared.flush_if_dirty();
        shared.request_stop();
    }) {
        eprintln!("WARNING: failed to install Ctrl-C handler: {}", e);
    }
}

// ---------- Fallback ----------
#[cfg(not(any(unix, windows)))]
pub fn install(_shared: Arc<SharedCheckpoint>) {
    eprintln!("WARNING: signal handling not implemented on this platform");
}