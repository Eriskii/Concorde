//! Protection for the machine we run on. A runaway kernel once ran ~100 s, starved WindowServer and made macOS
//! reboot (2026-12-09). Three guards, all on by default:
//!
//! - **One GPU process at a time.** The first context in a process takes an exclusive `flock` on a per-user lock
//!   file and holds it until exit, so concurrent test runs and agents queue up instead of piling onto the GPU.
//!   `CONCORDE_GPU_LOCK=0` opts out (for the real compiler binary, later).
//! - **Hard deadline.** Every wait on a command buffer is watched, and a batch committed with `commit_notify` is
//!   watched from its commit on; if one is still waiting after `CONCORDE_GPU_ABORT_MS` (default 5000), the process
//!   aborts, which tears down its GPU work. At most `MAX_IN_FLIGHT` (2) `commit_notify` batches are pending at once.
//! - **Soft limit.** A batch whose GPU time exceeds `CONCORDE_GPU_MAX_MS` (default 1000) returns an error, so slow
//!   kernels fail loudly long before they become dangerous.
//!
//! - **Tripwire.** Aborting a process does not stop a kernel already running on the GPU, so retrying stacks more
//!   runaway work (that rebooted the machine a second time). Before aborting, the watchdog writes
//!   `$TMPDIR/concorde-gpu.tripped`; while that file exists, every new context refuses to start. Only the lead removes
//!   it, after the kernel has been fixed and reviewed.
//!
//! None of this replaces bounded kernels: every loop in a kernel needs an iteration budget that reports overflow.

use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static LOCK: OnceLock<Option<File>> = OnceLock::new();

fn tripwire_path() -> std::path::PathBuf {
    std::env::temp_dir().join("concorde-gpu.tripped")
}

/// Panics if an earlier process tripped the watchdog; GPU use stays disabled until a person clears the tripwire.
fn refuse_if_tripped() {
    let path = tripwire_path();
    if let Ok(note) = std::fs::read_to_string(&path) {
        panic!(
            "GPU use is disabled: a previous process tripped the GPU watchdog ({}). A runaway kernel may still be \
             occupying the GPU, and retrying stacks more of them. Fix and review the kernel; only the lead deletes \
             {} to re-enable the GPU.",
            note.trim(),
            path.display()
        );
    }
}

/// Takes the process-wide GPU lock once (blocking while another process holds it). Later calls are free. Refuses
/// (panics) while the watchdog tripwire is set.
pub(crate) fn acquire_process_lock() {
    refuse_if_tripped();
    LOCK.get_or_init(|| {
        if std::env::var_os("CONCORDE_GPU_LOCK").is_some_and(|v| v == "0") {
            return None;
        }
        let path = std::env::temp_dir().join("concorde-gpu.lock");
        let file = OpenOptions::new().create(true).truncate(false).write(true).open(&path).ok()?;
        let fd = file.as_raw_fd();
        // SAFETY: `fd` is a valid open descriptor owned by `file`, which lives for the rest of the process.
        if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            eprintln!("[concorde-gpu] another process holds the GPU lock ({}); waiting", path.display());
            // SAFETY: as above.
            unsafe { libc::flock(fd, libc::LOCK_EX) };
        }
        Some(file)
    });
}

fn env_ms(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// GPU time above which a completed batch is reported as an error.
pub(crate) fn max_gpu_ms() -> f64 {
    static MAX: OnceLock<u64> = OnceLock::new();
    *MAX.get_or_init(|| env_ms("CONCORDE_GPU_MAX_MS", 1000)) as f64
}

struct Watch {
    id: u64,
    deadline: Instant,
}

static WATCHES: Mutex<Vec<Watch>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Registers a wait with the watchdog; dropping the returned token ends the watch.
pub(crate) struct WaitWatch(u64);

impl WaitWatch {
    pub(crate) fn start() -> Self {
        static WATCHDOG: OnceLock<()> = OnceLock::new();
        static ABORT_MS: OnceLock<u64> = OnceLock::new();
        let abort_ms = *ABORT_MS.get_or_init(|| env_ms("CONCORDE_GPU_ABORT_MS", 5000));
        WATCHDOG.get_or_init(|| {
            std::thread::Builder::new()
                .name("concorde-gpu-watchdog".into())
                .spawn(watchdog)
                .expect("spawn GPU watchdog thread");
        });
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let deadline = Instant::now() + Duration::from_millis(abort_ms);
        WATCHES.lock().unwrap_or_else(|e| e.into_inner()).push(Watch { id, deadline });
        WaitWatch(id)
    }
}

impl Drop for WaitWatch {
    fn drop(&mut self) {
        WATCHES.lock().unwrap_or_else(|e| e.into_inner()).retain(|w| w.id != self.0);
    }
}

fn watchdog() {
    loop {
        std::thread::sleep(Duration::from_millis(100));
        let now = Instant::now();
        let overdue = WATCHES.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|w| w.deadline <= now);
        if overdue {
            let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default();
            let when = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or_default();
            let note = format!("pid {} ({exe}) at unix time {when}", std::process::id());
            let _ = std::fs::write(tripwire_path(), note);
            eprintln!(
                "[concorde-gpu] a GPU wait exceeded CONCORDE_GPU_ABORT_MS; aborting the process to stop a runaway kernel \
                 before it starves the display. Bound every loop in your kernels."
            );
            std::process::abort();
        }
    }
}
