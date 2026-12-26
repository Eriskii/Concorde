//! Protection for the machine we run on. A runaway kernel once ran ~100 s, starved WindowServer and made macOS reboot.
//! Three guards, all on by default:
//!
//! - **One GPU process at a time.** The first context in a process takes an exclusive `flock` on a per-user lock
//!   file and holds it until exit (or `release_lock_when_idle`; the next command buffer takes it again), so concurrent
//!   test runs and agents queue up instead of piling onto the GPU.
//!   `CONCORDE_GPU_LOCK=0` opts out (for the real compiler binary, later).
//! - **Hard deadline.** Every wait on a command buffer is watched, and a batch committed with `commit_notify` is
//!   watched from its commit on; if one is still waiting after `CONCORDE_GPU_ABORT_MS` (default 60000), the process
//!   aborts, which tears down its GPU work. At most `MAX_IN_FLIGHT` (2) `commit_notify` batches are pending at once.
//! - **Soft limit.** A batch whose GPU time exceeds `CONCORDE_GPU_MAX_MS` (default 1000) returns an error, so slow
//!   kernels fail loudly long before they become dangerous.
//!
//! - **Tripwire.** Aborting a process does not stop a kernel already running on the GPU, so retrying stacks more
//!   runaway work (that rebooted the machine a second time). Before aborting, the watchdog writes
//!   `$TMPDIR/concorde-gpu.tripped`; while that file exists, every new context refuses to start. Only the lead removes
//!   it, after the kernel has been fixed and reviewed.
//! - **Queued or running.** The note and stderr say, for every command buffer in flight, whether it was still queued
//!   (committed or scheduled, not started) or running, for how long, and which kernels it holds (`flight`), and how
//!   long the process waited for the lock: a wait can be long because other GPU work runs ahead of it.
//!
//! None of this replaces bounded kernels: every loop in a kernel needs an iteration budget that reports overflow.

use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

static LOCK_FILE: OnceLock<Option<File>> = OnceLock::new();
static RELEASE_PENDING: AtomicBool = AtomicBool::new(false);
/// True iff this process currently holds the cross-process GPU `flock` AND no release is pending.
static LOCK_AVAILABLE: AtomicBool = AtomicBool::new(false);

struct LockState {
    held: bool,
    /// True while one thread in this process is blocked in `libc::flock(fd, LOCK_EX)` outside `LOCK_STATE`.
    /// Serializes all `libc::flock` calls on the shared `LOCK_FILE` descriptor so two threads never call
    /// `flock(fd, LOCK_EX)` concurrently on the same open file description (which permanently deadlocks XNU's
    /// `lf_advlock` on macOS while leaving the process holding the exclusive lock).
    acquiring: bool,
    release_pending: bool,
    committing: usize,
    /// When this process got the lock it holds, and the longest and the whole time it held it before.
    since: Option<Instant>,
    longest: Duration,
    all: Duration,
}

static LOCK_STATE: Mutex<LockState> = Mutex::new(LockState {
    held: false,
    acquiring: false,
    release_pending: false,
    committing: 0,
    since: None,
    longest: Duration::ZERO,
    all: Duration::ZERO,
});
static LOCK_ACQUIRED: Condvar = Condvar::new();

fn lock_path() -> std::path::PathBuf {
    std::env::temp_dir().join("concorde-gpu.lock")
}

fn lock_fd() -> Option<i32> {
    let file = LOCK_FILE.get_or_init(|| {
        if std::env::var_os("CONCORDE_GPU_LOCK").is_some_and(|v| v == "0") {
            return None;
        }
        OpenOptions::new().create(true).truncate(false).write(true).open(lock_path()).ok()
    });
    file.as_ref().map(|f| f.as_raw_fd())
}

fn mark_flock_held(st: &mut LockState) {
    st.release_pending = false;
    RELEASE_PENDING.store(false, Ordering::Release);
    st.held = true;
    if st.since.is_none() {
        st.since = Some(Instant::now());
    }
    LOCK_AVAILABLE.store(true, Ordering::SeqCst);
}

/// Acquires `LOCK_STATE` and guarantees this process owns the cross-process `flock`, NEVER holding `LOCK_STATE` across
/// a blocking `flock(LOCK_EX)` wait (preventing AB-BA deadlocks with callers of `try_lock()` / `lock_held()` /
/// `release_lock_when_idle()`) and ensuring AT MOST ONE thread in this process ever invokes `libc::flock` on the shared
/// `LOCK_FILE` descriptor at a time (preventing XNU's concurrent same-`fileglob` `flock(LOCK_EX)` deadlock).
fn acquire_flock_locked(quiet: bool) -> std::sync::MutexGuard<'static, LockState> {
    struct AcquiringGuard {
        fd: i32,
        flock_owned: bool,
        committed: bool,
    }
    impl Drop for AcquiringGuard {
        fn drop(&mut self) {
            if !self.committed {
                let mut st = LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner());
                if self.flock_owned {
                    // SAFETY: `self.fd` belongs to `LOCK_FILE`, open for the process lifetime, and `st.acquiring` is
                    // still true so no other thread is inside `libc::flock`.
                    unsafe { libc::flock(self.fd, libc::LOCK_UN) };
                }
                st.acquiring = false;
                LOCK_ACQUIRED.notify_all();
            }
        }
    }

    loop {
        let mut st = LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if st.held {
            mark_flock_held(&mut st);
            return st;
        }
        if st.acquiring {
            // Another thread in this process is already waiting in `flock(fd, LOCK_EX)`. Wait on the condvar instead
            // of issuing a concurrent `flock(fd, LOCK_EX)` on the same open file description.
            while st.acquiring && !st.held {
                st = LOCK_ACQUIRED.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            continue;
        }
        st.release_pending = false;
        RELEASE_PENDING.store(false, Ordering::Release);
        refuse_if_tripped();
        let Some(fd) = lock_fd() else {
            mark_flock_held(&mut st);
            return st;
        };
        // SAFETY: `fd` belongs to `LOCK_FILE`, which stays open for the lifetime of the process, and `!st.acquiring`
        // under `LOCK_STATE` guarantees exclusive access to `libc::flock(fd, ...)`.
        if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            mark_flock_held(&mut st);
            return st;
        }
        // Contended: claim sole `acquiring` ownership and drop `LOCK_STATE` before sleeping in blocking `flock(LOCK_EX)`.
        st.acquiring = true;
        drop(st);
        let mut guard = AcquiringGuard { fd, flock_owned: false, committed: false };
        if !quiet && !QUIET.load(Ordering::Relaxed) {
            eprintln!("[concorde-gpu] another process holds the GPU lock ({}); waiting", lock_path().display());
        }
        let _span = concorde_cpu::trace::span("gpu: waiting for the GPU lock (another process holds it)");
        let t = Instant::now();
        // SAFETY: as above; retry on `EINTR` so a signal never leaves `st.held = true` without the flock.
        let mut got_flock = false;
        loop {
            if unsafe { libc::flock(fd, libc::LOCK_EX) } == 0 {
                got_flock = true;
                break;
            }
            if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                break;
            }
        }
        guard.flock_owned = got_flock;
        LOCK_WAIT_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // Re-check after waiting for another process in case that process tripped the watchdog.
        // If this panics, `AcquiringGuard::drop` unlocks `fd` and wakes any intra-process waiters.
        refuse_if_tripped();
        let mut st = LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.acquiring = false;
        guard.committed = true;
        mark_flock_held(&mut st);
        LOCK_ACQUIRED.notify_all();
        return st;
    }
}

fn unlock_held(st: &mut LockState) {
    LOCK_AVAILABLE.store(false, Ordering::SeqCst);
    if st.held {
        if let Some(fd) = lock_fd() {
            // SAFETY: `fd` belongs to `LOCK_FILE`, which stays open for the lifetime of the process.
            unsafe { libc::flock(fd, libc::LOCK_UN) };
        }
        st.held = false;
        let time = st.since.take().map_or(Duration::ZERO, |t| t.elapsed());
        st.longest = st.longest.max(time);
        st.all += time;
    }
    st.release_pending = false;
    RELEASE_PENDING.store(false, Ordering::Release);
}

fn tripwire_path() -> std::path::PathBuf {
    std::env::temp_dir().join("concorde-gpu.tripped")
}

/// Panics if an earlier process tripped the watchdog; GPU use stays disabled until a person clears the tripwire.
fn refuse_if_tripped() {
    let path = tripwire_path();
    if let Ok(note) = std::fs::read_to_string(&path) {
        panic!(
            "GPU use is disabled: a previous process tripped the GPU watchdog ({}; the file has the details). A \
             runaway kernel may still be occupying the GPU, and retrying stacks more of them. Fix and review the \
             kernel; only the lead deletes {} to re-enable the GPU.",
            note.lines().next().unwrap_or_default().trim(),
            path.display()
        );
    }
}

/// Whether the note that this process waits for another's GPU lock is left out (`quiet_lock_wait`).
static QUIET: AtomicBool = AtomicBool::new(false);

/// Leaves out the note on stderr that this process waits for another process's GPU lock: for a compiler a build tool
/// runs (Cargo keeps what a compiler prints and shows it again on every later build that compiles nothing).
pub fn quiet_lock_wait() {
    QUIET.store(true, Ordering::Relaxed);
}

/// When `CONCORDE_DEFER_GPU_LOCK=1`, `MetalContext::from_parts` and `boot::wake` skip grabbing the cross-process GPU
/// `flock` eagerly; `flight::register` (`begin_commit`) acquires it lazily on the first real GPU batch commit.
pub(crate) fn defer_process_lock() -> bool {
    static DEFER: OnceLock<bool> = OnceLock::new();
    *DEFER.get_or_init(|| std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1"))
}

/// Takes the process-wide GPU lock (blocking while another process holds it). Re-entrant when already held. Refuses
/// (panics) while the watchdog tripwire is set.
pub(crate) fn acquire_process_lock() {
    start_watchdog();
    let _st = acquire_flock_locked(false);
}

/// Waits until this process has the GPU lock: to be called before a clock starts that is to count work on the GPU and not
/// the wait for it. (Every context and every commit takes the lock too.)
pub fn take_lock() {
    acquire_process_lock();
}

/// Takes the GPU lock if no other process has it, without waiting. A command buffer committed after it waits for nobody.
pub fn try_lock() -> bool {
    start_watchdog();
    let mut st = LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if !st.held {
        if st.acquiring {
            return false;
        }
        refuse_if_tripped();
        // SAFETY: `fd` belongs to `LOCK_FILE`, which stays open for the lifetime of the process, and `!st.acquiring`
        // under `LOCK_STATE` guarantees no other thread in this process is inside `libc::flock`.
        if lock_fd().is_some_and(|fd| unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } != 0) {
            return false;
        }
    }
    mark_flock_held(&mut st);
    true
}

/// Who waits for the lock in [`wait_for_lock`], and whether a thread stands in the queue for them.
struct Queue {
    waiting: usize,
    queued: bool,
    /// The lock is there for those who wait.
    got: bool,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue { waiting: 0, queued: false, got: false });
static GOT: Condvar = Condvar::new();

/// Waits until this process has the GPU lock, or it is `until` (`false`). It waits in one queue with the processes that
/// wait in [`take_lock`]: who only asks again and again ([`try_lock`]) never gets the lock while many others want it.
/// Other threads can use everything here meanwhile. Follow it with [`release_lock_when_idle`], also if nothing was
/// committed.
pub fn wait_for_lock(until: Option<Instant>) -> bool {
    if try_lock() {
        return true;
    }
    let start = Instant::now();
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if q.waiting == 0 {
        q.got = false;
    }
    q.waiting += 1;
    if !q.queued {
        q.queued = true;
        std::thread::spawn(queue);
    }
    while !q.got {
        let left = until.map_or(Duration::from_secs(3600), |t| t.saturating_duration_since(Instant::now()));
        if left.is_zero() {
            break;
        }
        q = GOT.wait_timeout(q, left).unwrap_or_else(|e| e.into_inner()).0;
    }
    q.waiting -= 1;
    LOCK_WAIT_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    q.got
}

/// Stands in the queue for the lock, and gives it back if nobody waits for it any more.
fn queue() {
    drop(acquire_flock_locked(true));
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    (q.queued, q.got) = (false, true);
    if q.waiting == 0 {
        release_lock_when_idle();
    }
    GOT.notify_all();
}

/// Holds the GPU lock across `flight::register` until the command buffer is recorded in `FLIGHTS.live`.
pub(crate) struct CommitGuard;

pub(crate) fn begin_commit() -> CommitGuard {
    start_watchdog();
    let mut st = acquire_flock_locked(false);
    st.committing += 1;
    CommitGuard
}

/// Lock-free check: true iff this process currently owns the GPU lock and is not releasing it.
pub(crate) fn lock_is_held() -> bool {
    LOCK_AVAILABLE.load(Ordering::SeqCst)
}

/// Whether the lock has not been given back yet, a release that waits for command buffers included.
#[cfg(test)]
pub(crate) fn holds_flock() -> bool {
    LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner()).held
}

/// Non-blocking commit guard for keep-awake leases (`Awake`): succeeds only when this process already owns the GPU
/// lock and no `release_lock_when_idle()` is pending. Never calls `flock`, never blocks, and never re-acquires a
/// released/deferred lock.
pub(crate) fn try_begin_awake_commit() -> Option<CommitGuard> {
    start_watchdog();
    let mut st = LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if !st.held || st.release_pending {
        return None;
    }
    st.committing += 1;
    Some(CommitGuard)
}

impl Drop for CommitGuard {
    fn drop(&mut self) {
        let mut st = LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.committing -= 1;
        if st.committing == 0 && st.release_pending && crate::flight::live_is_empty() {
            unlock_held(&mut st);
        }
    }
}

/// Releases the cross-process GPU `flock` as soon as zero command buffers are in flight, letting other processes use
/// the GPU during CPU-only phases. Any subsequent real command buffer commit automatically re-acquires the lock via
/// `flight::register`.
pub fn release_lock_when_idle() {
    {
        let mut st = LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !st.held {
            return;
        }
        // Publish `release_pending` BEFORE cancelling awake / checking `live_is_empty()` (`SeqCst` pairs with
        // `on_flights_empty()`'s `SeqCst` load after `flight::retire()` empties `FLIGHTS.live`), preventing a lost
        // unlock if the last command buffer retires concurrently on Metal's completion queue.
        LOCK_AVAILABLE.store(false, Ordering::SeqCst);
        st.release_pending = true;
        RELEASE_PENDING.store(true, Ordering::SeqCst);
    }
    // Cancel any running keep-awake leases outside `LOCK_STATE` so they drain in ~12 us and never re-acquire `flock`.
    crate::awake::pause_for_lock_release();
    let mut st = LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if st.held && st.release_pending && st.committing == 0 && crate::flight::live_is_empty() {
        unlock_held(&mut st);
    }
}

/// Called by `flight::retire` after `FLIGHTS` is unlocked when the last in-flight command buffer finishes.
pub(crate) fn on_flights_empty() {
    if !RELEASE_PENDING.load(Ordering::SeqCst) {
        return;
    }
    let mut st = LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if st.release_pending && st.committing == 0 && crate::flight::live_is_empty() {
        unlock_held(&mut st);
    }
}

/// How long this process waited for the cross-process lock (0 if it did not).
static LOCK_WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// Nanoseconds this process waited for the GPU lock before its first GPU use (0 if it did not wait).
pub(crate) fn lock_wait_ns() -> u64 {
    LOCK_WAIT_NS.load(Ordering::Relaxed)
}

/// Milliseconds this process waited for another process's GPU lock (0 if it did not), for timings.
pub fn lock_wait_ms() -> f64 {
    lock_wait_ns() as f64 / 1e6
}

/// How long this process kept others from the GPU: without a break until now (zero if it does not hold the lock), the
/// longest time without a break, and in all.
#[derive(Clone, Copy, Debug)]
pub struct LockHeld {
    pub now: Duration,
    pub longest: Duration,
    pub all: Duration,
}

pub fn lock_held() -> LockHeld {
    let st = LOCK_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let now = st.since.map_or(Duration::ZERO, |t| t.elapsed());
    LockHeld { now, longest: st.longest.max(now), all: st.all + now }
}

fn env_ms(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

static PARAVIRTUAL: AtomicBool = AtomicBool::new(false);

/// Records that the active Metal device is paravirtualized (e.g. GitHub Actions `macos-15` `Apple Paravirtual device`)
/// so the default soft GPU time ceiling rises from `1,000 ms` to `10,000 ms` unless `CONCORDE_GPU_MAX_MS` is set.
pub(crate) fn note_paravirtual_device() {
    PARAVIRTUAL.store(true, Ordering::Release);
}

/// GPU time above which a completed batch is reported as an error.
pub(crate) fn max_gpu_ms() -> f64 {
    static ENV: OnceLock<Option<u64>> = OnceLock::new();
    if let Some(v) = *ENV.get_or_init(|| std::env::var("CONCORDE_GPU_MAX_MS").ok().and_then(|v| v.parse().ok())) {
        return v as f64;
    }
    if PARAVIRTUAL.load(Ordering::Acquire) { 10_000.0 } else { 1_000.0 }
}

struct Watch {
    id: u64,
    /// The command buffer waited on (`flight` id; 0 for none).
    flight: u64,
    deadline: Instant,
}

static WATCHES: Mutex<Vec<Watch>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn start_watchdog() {
    static WATCHDOG: OnceLock<()> = OnceLock::new();
    WATCHDOG.get_or_init(|| {
        std::thread::Builder::new()
            .name("concorde-gpu-watchdog".into())
            .spawn(watchdog)
            .expect("spawn GPU watchdog thread");
    });
}

/// Registers a wait with the watchdog; dropping the returned token ends the watch. Public for command buffers made
/// outside `CommandBatch`: hold one across every wait on such a buffer.
pub struct WaitWatch(u64);

impl WaitWatch {
    /// Watches a wait on the command buffer `flight` (its `flight::register` id, or 0 for one not registered): past
    /// `CONCORDE_GPU_ABORT_MS` the watchdog writes the tripwire and aborts the process, as for any wait.
    pub fn start(flight: u64) -> Self {
        static ABORT_MS: OnceLock<u64> = OnceLock::new();
        let abort_ms = *ABORT_MS.get_or_init(|| env_ms("CONCORDE_GPU_ABORT_MS", 60_000));
        start_watchdog();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let deadline = Instant::now() + Duration::from_millis(abort_ms);
        WATCHES.lock().unwrap_or_else(|e| e.into_inner()).push(Watch { id, flight, deadline });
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
        let overdue: Vec<u64> = WATCHES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|w| w.deadline <= now)
            .map(|w| w.flight)
            .collect();
        if !overdue.is_empty() {
            trip(&overdue);
        }
    }
}

/// Writes the tripwire and aborts. The short note is written first; the report on the command buffers in flight
/// (`flight::report`) is made on a thread of its own and added if it is ready within a second, so nothing it waits on
/// can delay the abort.
fn trip(overdue: &[u64]) -> ! {
    let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default();
    let when =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or_default();
    let note = format!("pid {} ({exe}) at unix time {when}", std::process::id());
    let _ = std::fs::write(tripwire_path(), &note);
    let (tx, rx) = std::sync::mpsc::channel();
    let ids = overdue.to_vec();
    let _ = std::thread::Builder::new()
        .name("concorde-gpu-report".into())
        .spawn(move || tx.send(crate::flight::report(&ids, lock_wait_ns())));
    let report = rx.recv_timeout(Duration::from_secs(1)).unwrap_or_else(|_| "(no report: it took too long)".into());
    let _ = std::fs::write(tripwire_path(), format!("{note}\n{report}"));
    eprintln!(
        "[concorde-gpu] a GPU wait exceeded CONCORDE_GPU_ABORT_MS; aborting the process to stop a runaway kernel \
         before it starves the display. Bound every loop in your kernels.\n{report}"
    );
    std::process::abort();
}

#[cfg(test)]
static TEST_GPU_LOCK_CELL: std::sync::RwLock<()> = std::sync::RwLock::new(());

#[cfg(test)]
pub(crate) fn test_shared_lock() -> std::sync::RwLockReadGuard<'static, ()> {
    TEST_GPU_LOCK_CELL.read().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) fn test_exclusive_lock() -> std::sync::RwLockWriteGuard<'static, ()> {
    let g = TEST_GPU_LOCK_CELL.write().unwrap_or_else(|e| e.into_inner());
    // Wait for any Metal completion handlers from a just-finished `test_shared_lock` test to retire so
    // `live_is_empty()` is guaranteed true before lock-release tests begin.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !crate::flight::live_is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    g
}

#[cfg(test)]
pub(crate) struct ProbeFlock {
    file: File,
    locked: bool,
}

#[cfg(test)]
impl ProbeFlock {
    pub(crate) fn open() -> Self {
        let file = OpenOptions::new().create(true).truncate(false).write(true).open(lock_path()).unwrap();
        Self { file, locked: false }
    }

    pub(crate) fn try_lock(&mut self) -> bool {
        // SAFETY: `self.file` stays open until `ProbeFlock` is dropped.
        let rc = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            self.locked = true;
            true
        } else {
            false
        }
    }

    pub(crate) fn lock(&mut self) {
        // SAFETY: `self.file` stays open until `ProbeFlock` is dropped.
        while unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_EX) } != 0 {
            if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                panic!("flock failed: {}", std::io::Error::last_os_error());
            }
        }
        self.locked = true;
    }

    pub(crate) fn unlock(&mut self) {
        if self.locked {
            // SAFETY: `self.file` stays open until `ProbeFlock` is dropped.
            unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
            self.locked = false;
        }
    }
}

#[cfg(test)]
impl Drop for ProbeFlock {
    fn drop(&mut self) {
        self.unlock();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_lock_when_idle_unlocks_immediately_when_no_flights() {
        let _excl = test_exclusive_lock();
        acquire_process_lock();
        assert!(LOCK_STATE.lock().unwrap().held);
        let mut probe = ProbeFlock::open();
        if lock_fd().is_some() {
            // While held, a second open file description cannot acquire an exclusive flock.
            assert!(!probe.try_lock(), "expected flock to be held before release_lock_when_idle");
        }
        release_lock_when_idle();
        {
            let st = LOCK_STATE.lock().unwrap();
            assert!(!st.held && !st.release_pending, "must unlock immediately when zero flights are live");
        }
        if lock_fd().is_some() {
            assert!(probe.try_lock(), "expected flock to be released immediately after release_lock_when_idle");
            // `wait_for_lock` waits for it, and keeps nobody from asking how things are meanwhile. (Another process of the
            // machine may get the lock in between.)
            std::thread::scope(|s| {
                assert!(!wait_for_lock(Some(Instant::now() + Duration::from_millis(5))));
                let waiter = s.spawn(|| assert!(wait_for_lock(None)));
                std::thread::sleep(Duration::from_millis(30));
                assert!(!waiter.is_finished() && !lock_is_held() && !try_lock());
                assert_eq!(lock_held().now, Duration::ZERO);
                probe.unlock();
            });
            assert!(LOCK_STATE.lock().unwrap().held);
            release_lock_when_idle();
            assert!(!LOCK_STATE.lock().unwrap().held);
            // Who has stopped waiting when the lock comes does not keep it.
            probe.lock();
            assert!(!wait_for_lock(Some(Instant::now() + Duration::from_millis(5))));
            probe.unlock();
            while QUEUE.lock().unwrap().queued {
                std::thread::yield_now();
            }
            assert!(!LOCK_STATE.lock().unwrap().held);
        }
    }

    #[test]
    fn lock_state_never_held_across_blocking_flock() {
        let _excl = test_exclusive_lock();
        if lock_fd().is_none() {
            return;
        }
        release_lock_when_idle();
        assert!(!holds_flock(), "expected process flock to be released before probe acquires it");
        let mut probe = ProbeFlock::open();
        probe.lock();
        std::thread::scope(|s| {
            let waiter = s.spawn(acquire_process_lock);
            std::thread::sleep(Duration::from_millis(20));
            // Previously, `acquire_process_lock` held `LOCK_STATE` across blocking `flock(LOCK_EX)`, deadlocking any
            // thread calling `try_lock()` or `lock_held()` while an external flock was held.
            assert!(!try_lock(), "try_lock must return false immediately without deadlocking on LOCK_STATE");
            assert_eq!(lock_held().now, Duration::ZERO);
            assert!(!waiter.is_finished());
            probe.unlock();
            waiter.join().unwrap();
        });
        assert!(holds_flock());
        release_lock_when_idle();
    }

    #[test]
    fn concurrent_intra_process_acquire_never_deadlocks_xnu_flock() {
        let _excl = test_exclusive_lock();
        if lock_fd().is_none() {
            return;
        }
        for _ in 0..5 {
            release_lock_when_idle();
            assert!(!holds_flock());
            let mut probe = ProbeFlock::open();
            probe.lock();
            std::thread::scope(|s| {
                // Spawn 4 threads concurrently contending on the same `LOCK_FILE` fd (plus `wait_for_lock`).
                // On macOS XNU, calling blocking `flock(fd, LOCK_EX)` from two threads on the same open file
                // description permanently deadlocks both threads inside `lf_advlock` while holding the lock.
                let waiters: Vec<_> = (0..4).map(|_| s.spawn(acquire_process_lock)).collect();
                let queued = s.spawn(|| assert!(wait_for_lock(None)));
                std::thread::sleep(Duration::from_millis(25));
                assert!(!try_lock(), "try_lock must stay non-blocking while acquiring");
                assert_eq!(lock_held().now, Duration::ZERO);
                probe.unlock();
                for w in waiters {
                    w.join().unwrap();
                }
                queued.join().unwrap();
            });
            assert!(holds_flock());
            release_lock_when_idle();
            assert!(!holds_flock());
        }
    }

    #[test]
    fn paravirtual_raises_default_max_gpu_ms_when_env_unset() {
        let prev = PARAVIRTUAL.swap(false, Ordering::AcqRel);
        if std::env::var_os("CONCORDE_GPU_MAX_MS").is_none() {
            assert_eq!(max_gpu_ms(), 1_000.0);
            note_paravirtual_device();
            assert_eq!(max_gpu_ms(), 10_000.0);
        } else {
            let explicit = max_gpu_ms();
            note_paravirtual_device();
            assert_eq!(max_gpu_ms(), explicit, "explicit CONCORDE_GPU_MAX_MS must always override paravirtual default");
        }
        PARAVIRTUAL.store(prev, Ordering::Release);
    }
}
