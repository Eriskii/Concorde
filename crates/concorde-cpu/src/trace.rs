//! A whole-process timeline (`CONCORDE_TRACE=<file>`): spans of work per thread, GPU command buffers, and samples of
//! the process's CPU time, all on one clock that starts at `exec`, written as text when the process ends.
//!
//! - Spans: [`span`] returns a guard that records `(thread, name, start, end)` when dropped. Off (no env variable),
//!   a span is one relaxed load.
//! - GPU: [`gpu_interval`] takes a command buffer's `GPUStartTime` / `GPUEndTime` (seconds of host time, the same
//!   clock as `mach_absolute_time`).
//! - CPU: [`start_sampler`] reads `getrusage` (user + system time of all threads, idle spinning included) every
//!   500 us on a thread of its own.
//!
//! Format, one event per line, tab-separated: `span <tid> <thread> <name> <start_us> <end_us> <user_us> <sys_us>`,
//! `gpu - - <name> <start_us> <end_us>`, `commit - - <name> <commit_us> <gpu_start_us>`,
//! `cb - - <kernels> <commit_us> <gpu_end_us> <scheduled_us> <gpu_start_us>`,
//! `mark <tid> <thread> <name> <t_us> <t_us>`, `cpu - - - <t_us> <cpu_us>`, `sys - - - <t_us> <sys_us>`,
//! `flt - - - <t_us> <page reclaims>`, `idle <tid> <thread> <pool> <start_us> <end_us> <user_us> <sys_us>`,
//! `meta - - barrier-wait-cpu 0 0 <user_us> <sys_us>`, and `meta - - sampler-cpu 0 0 <user_us> <sys_us>`.

use std::cell::Cell;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

#[cfg(target_os = "macos")]
const CLOCK_UPTIME_RAW: u32 = 8;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn clock_gettime_nsec_np(clock: u32) -> u64;
    fn mach_port_deallocate(task: libc::mach_port_t, name: libc::mach_port_t) -> libc::kern_return_t;
}

/// 0 unknown, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);
/// Whether the front half's diagnostics on stderr are on (`CONCORDE_FRONT_TRACE`, any value: each stage's and round's
/// numbers) and, for a non-empty `word`, whether the value lists it (comma-separated: `files`, the loader's line per
/// file; `imports`, the imports that found nothing; `errors`, every syntax error).
pub fn front(word: &str) -> bool {
    static VALUE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let v = VALUE.get_or_init(|| std::env::var("CONCORDE_FRONT_TRACE").ok());
    v.as_deref().is_some_and(|v| word.is_empty() || v.split(',').any(|w| w == word))
}

/// `CLOCK_UPTIME_RAW` nanoseconds at `exec` (estimated from the process's start time).
static EPOCH: AtomicU64 = AtomicU64::new(0);
static NEXT_TID: AtomicU32 = AtomicU32::new(1);
static SAMPLING: AtomicBool = AtomicBool::new(false);

struct Event {
    kind: &'static str,
    tid: u32,
    name: String,
    start: u64,
    end: u64,
    /// Spans: the thread's user and system time during the span (microseconds).
    cpu: (u64, u64),
}

static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
static THREADS: Mutex<Vec<(u32, String)>> = Mutex::new(Vec::new());

thread_local! {
    static TID: Cell<u32> = const { Cell::new(0) };
    /// The names of the calling thread's open spans, innermost last (GPU batches are named after it).
    static OPEN: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether tracing is on (`CONCORDE_TRACE` names the output file). Safe before `main`.
#[inline]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    let on = unsafe { !libc::getenv(c"CONCORDE_TRACE".as_ptr()).is_null() };
    if on {
        let _ = EPOCH.compare_exchange(0, exec_time(), Ordering::AcqRel, Ordering::Acquire);
    }
    STATE.store(if on { 2 } else { 1 }, Ordering::Release);
    on
}

/// Monotonic nanoseconds since boot, whether tracing is on or not.
#[cfg(target_os = "macos")]
pub fn uptime_ns() -> u64 {
    // SAFETY: `clock_gettime_nsec_np` has no preconditions.
    unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }
}

/// Monotonic nanoseconds since boot, whether tracing is on or not.
#[cfg(target_os = "linux")]
pub fn uptime_ns() -> u64 {
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    // SAFETY: valid out-pointer; `CLOCK_MONOTONIC` is supported on Linux.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc != 0 {
        return 0;
    }
    (ts.tv_sec as u64).saturating_mul(1_000_000_000).saturating_add(ts.tv_nsec as u64)
}

/// The process's start on the monotonic clock, estimated from its start time. Falls back to now.
#[cfg(target_os = "macos")]
fn exec_time() -> u64 {
    let now = uptime_ns();
    unsafe {
        let mut info: libc::proc_bsdinfo = std::mem::zeroed();
        let size = std::mem::size_of::<libc::proc_bsdinfo>() as i32;
        let got = libc::proc_pidinfo(libc::getpid(), libc::PROC_PIDTBSDINFO, 0, (&raw mut info).cast(), size);
        let mut tv: libc::timeval = std::mem::zeroed();
        libc::gettimeofday(&mut tv, std::ptr::null_mut());
        if got != size {
            return now;
        }
        let wall_now = tv.tv_sec as u64 * 1_000_000 + tv.tv_usec as u64;
        let wall_start = info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec;
        let ago_ns = wall_now.saturating_sub(wall_start) * 1000;
        if ago_ns > 10_000_000_000 { now } else { now - ago_ns }
    }
}

/// The process's start on the monotonic clock, from field 22 (`starttime`) of `/proc/self/stat`. Falls back to now.
#[cfg(target_os = "linux")]
fn exec_time() -> u64 {
    let now = uptime_ns();
    let ticks = std::fs::read_to_string("/proc/self/stat").ok().and_then(|s| {
        let rest = &s[s.rfind(')')? + 2..];
        rest.split_whitespace().nth(19)?.parse::<u64>().ok()
    });
    // SAFETY: plain POSIX `sysconf` query.
    let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    match (ticks, hz) {
        (Some(t), h) if h > 0 => now.saturating_sub(t.saturating_mul(1_000_000_000) / h as u64),
        _ => now,
    }
}

/// Nanoseconds since `exec` (0 when tracing is off).
#[inline]
pub fn now() -> u64 {
    if !enabled() {
        return 0;
    }
    uptime_ns().saturating_sub(EPOCH.load(Ordering::Relaxed))
}

fn tid() -> u32 {
    TID.with(|t| {
        if t.get() == 0 {
            let id = NEXT_TID.fetch_add(1, Ordering::Relaxed);
            t.set(id);
            let name = std::thread::current().name().map_or_else(|| format!("t{id}"), str::to_string);
            THREADS.lock().unwrap_or_else(|e| e.into_inner()).push((id, name));
        }
        t.get()
    })
}

fn push(kind: &'static str, tid: u32, name: String, start: u64, end: u64) {
    push_cpu(kind, tid, name, start, end, (0, 0));
}

fn push_cpu(kind: &'static str, tid: u32, name: String, start: u64, end: u64, cpu: (u64, u64)) {
    EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(Event { kind, tid, name, start, end, cpu });
}

/// The calling thread's user and system time so far, in microseconds.
#[cfg(target_os = "macos")]
#[allow(deprecated)] // `mach_thread_self`, `mach_task_self`: libc points at the `mach2` crate, not worth a dependency.
fn thread_times() -> (u64, u64) {
    unsafe {
        let port = libc::mach_thread_self();
        let mut info: libc::thread_basic_info = std::mem::zeroed();
        let mut count = libc::THREAD_BASIC_INFO_COUNT;
        let r = libc::thread_info(port, libc::THREAD_BASIC_INFO as u32, (&raw mut info).cast(), &mut count);
        mach_port_deallocate(libc::mach_task_self(), port);
        if r != 0 {
            return (0, 0);
        }
        let us = |t: libc::time_value_t| t.seconds as u64 * 1_000_000 + t.microseconds as u64;
        (us(info.user_time), us(info.system_time))
    }
}

/// The calling thread's user and system time so far, in microseconds.
#[cfg(target_os = "linux")]
fn thread_times() -> (u64, u64) {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: valid out-pointer; Linux supports `RUSAGE_THREAD`.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut ru) };
    if rc != 0 {
        return (0, 0);
    }
    let us = |t: libc::timeval| (t.tv_sec as u64).saturating_mul(1_000_000).saturating_add(t.tv_usec as u64);
    (us(ru.ru_utime), us(ru.ru_stime))
}

/// Names the calling thread in the trace (threads made with `pthread_create` have no name).
pub fn name_thread(name: &str) {
    if enabled() {
        let id = tid();
        let mut t = THREADS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = t.iter_mut().find(|e| e.0 == id) {
            e.1 = name.to_string();
        }
    }
}

/// A span of work on the calling thread, recorded when dropped.
pub struct Span {
    name: Option<String>,
    start: u64,
    cpu: (u64, u64),
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(name) = self.name.take() {
            OPEN.with(|o| o.borrow_mut().pop());
            let (u, s) = thread_times();
            let cpu = (u.saturating_sub(self.cpu.0), s.saturating_sub(self.cpu.1));
            push_cpu("span", tid(), name, self.start, now(), cpu);
        }
    }
}

fn open(name: String) -> Span {
    OPEN.with(|o| o.borrow_mut().push(name.clone()));
    Span { name: Some(name), start: now(), cpu: thread_times() }
}

/// Starts a span named `name` on the calling thread.
#[inline]
pub fn span(name: &str) -> Span {
    if !enabled() {
        return Span { name: None, start: 0, cpu: (0, 0) };
    }
    open(name.to_string())
}

/// Like [`span`], with the name built only when tracing is on.
#[inline]
pub fn span_with(name: impl FnOnce() -> String) -> Span {
    if !enabled() {
        return Span { name: None, start: 0, cpu: (0, 0) };
    }
    open(name())
}

/// The innermost open span of the calling thread ("-" if none or tracing is off).
pub fn current() -> String {
    if !enabled() {
        return String::new();
    }
    OPEN.with(|o| o.borrow().last().cloned()).unwrap_or_else(|| "-".to_string())
}

/// Like [`current`], but usable anywhere, the allocator included: "-" when the thread's span stack is being
/// changed or already gone (thread exit).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))] // crash report only (macOS)
pub(crate) fn current_quiet() -> String {
    OPEN.try_with(|o| o.try_borrow().ok().and_then(|o| o.last().cloned())).ok().flatten().unwrap_or_else(|| "-".into())
}

/// System and user time of threads waiting for each other inside jobs (barriers), in microseconds.
static WAIT_CPU: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// The sampler thread's own user and system time so far (microseconds).
static SAMPLER_CPU: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// A stretch of a thread waiting rather than working (an idle pool worker spinning, yielding and parking; a barrier),
/// whose user and system time the trace accounts separately from the spans' (`docs/SPEED.md`, "Memory": most of the
/// kernel time of the front is idle workers yielding). Off, it costs one relaxed load.
pub struct Idle {
    pool: Option<&'static str>,
    start: u64,
    cpu: (u64, u64),
}

impl Idle {
    /// An idle period of a worker of `pool`, written as an `idle` event.
    #[inline]
    pub fn pool(pool: &'static str) -> Idle {
        if !enabled() {
            return Idle { pool: None, start: 0, cpu: (0, 0) };
        }
        Idle { pool: Some(pool), start: now(), cpu: thread_times() }
    }

    /// A wait inside a job (a barrier), added to the totals only.
    #[inline]
    pub fn wait() -> Idle {
        if !enabled() {
            return Idle { pool: None, start: 0, cpu: (0, 0) };
        }
        Idle { pool: Some(""), start: 0, cpu: thread_times() }
    }
}

impl Drop for Idle {
    fn drop(&mut self) {
        let Some(pool) = self.pool else { return };
        let (u, s) = thread_times();
        let cpu = (u.saturating_sub(self.cpu.0), s.saturating_sub(self.cpu.1));
        if pool.is_empty() {
            WAIT_CPU[0].fetch_add(cpu.0, Ordering::Relaxed);
            WAIT_CPU[1].fetch_add(cpu.1, Ordering::Relaxed);
        } else {
            push_cpu("idle", tid(), pool.to_string(), self.start, now(), cpu);
        }
    }
}

/// A point in time on the calling thread.
pub fn mark(name: &str) {
    if enabled() {
        let t = now();
        push("mark", tid(), name.to_string(), t, t);
    }
}

/// A GPU command buffer's execution, from Metal's `GPUStartTime` / `GPUEndTime` (seconds of host time), and when it
/// was committed (a value of [`now`]; 0 if unknown), written as a `commit` event from there to the GPU start.
pub fn gpu_interval(name: &str, committed: u64, start_s: f64, end_s: f64) {
    if !enabled() || end_s <= start_s {
        return;
    }
    let epoch = EPOCH.load(Ordering::Relaxed);
    let at = |s: f64| ((s * 1e9) as u64).saturating_sub(epoch);
    if committed > 0 && committed < at(start_s) {
        push("commit", 0, name.to_string(), committed, at(start_s));
    }
    push("gpu", 0, name.to_string(), at(start_s), at(end_s));
}

/// A command buffer as the GPU guard sees it (`concorde_gpu`'s flight record): the kernels encoded in it, when it was
/// committed and scheduled (values of [`now`]), and its `GPUStartTime` / `GPUEndTime`. Written as a `cb` event from the
/// commit to the GPU end, with the scheduled time and the GPU start as two more fields.
pub fn command_buffer(kernels: &str, committed: u64, scheduled: u64, start_s: f64, end_s: f64) {
    if !enabled() || end_s <= start_s {
        return;
    }
    let epoch = EPOCH.load(Ordering::Relaxed);
    let at = |s: f64| ((s * 1e9) as u64).saturating_sub(epoch);
    let fields = (scheduled / 1000, at(start_s) / 1000);
    push_cpu("cb", 0, kernels.to_string(), committed, at(end_s), fields);
}

/// Samples the process's CPU time every 500 us on a thread of its own, until [`finish`].
pub fn start_sampler() {
    if !enabled() || SAMPLING.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = std::thread::Builder::new().name("trace-sampler".into()).spawn(|| {
        let me = tid();
        while SAMPLING.load(Ordering::Acquire) {
            sample(me);
            let (u, s) = thread_times();
            SAMPLER_CPU[0].store(u, Ordering::Relaxed);
            SAMPLER_CPU[1].store(s, Ordering::Relaxed);
            std::thread::sleep(Duration::from_micros(500));
        }
    });
}

/// User and system time (microseconds) and page reclaims of the whole process.
fn rusage() -> (u64, u64, u64) {
    unsafe {
        let mut r: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut r);
        let us = |t: libc::timeval| t.tv_sec as u64 * 1_000_000 + t.tv_usec as u64;
        (us(r.ru_utime), us(r.ru_stime), r.ru_minflt as u64)
    }
}

/// One sample: `cpu` (user + system), `sys` and `flt` (page reclaims) events, cumulative.
fn sample(me: u32) {
    let t = now();
    let (user, sys, flt) = rusage();
    push("cpu", me, String::new(), t, (user + sys) * 1000);
    push("sys", me, String::new(), t, sys * 1000);
    push("flt", me, String::new(), t, flt * 1000);
}

/// Writes the trace to the file `CONCORDE_TRACE` names. Call once, at the end of the process.
pub fn finish() {
    if !enabled() {
        return;
    }
    SAMPLING.store(false, Ordering::Release);
    sample(0);
    let Some(path) = std::env::var_os("CONCORDE_TRACE") else { return };
    let threads = std::mem::take(&mut *THREADS.lock().unwrap_or_else(|e| e.into_inner()));
    let events = std::mem::take(&mut *EVENTS.lock().unwrap_or_else(|e| e.into_inner()));
    let name_of = |id: u32| threads.iter().find(|t| t.0 == id).map_or("-", |t| t.1.as_str());
    let mut out = Vec::with_capacity(events.len() * 48);
    for e in &events {
        let (tid, thread) = if matches!(e.kind, "gpu" | "cpu" | "sys" | "flt" | "commit" | "cb") {
            ("-".to_string(), "-")
        } else {
            (e.tid.to_string(), name_of(e.tid))
        };
        let name = if e.name.is_empty() { "-" } else { e.name.as_str() };
        let _ = write!(out, "{}\t{tid}\t{thread}\t{name}\t{}\t{}", e.kind, e.start / 1000, e.end / 1000);
        let _ = match e.kind {
            "span" | "idle" | "cb" => writeln!(out, "\t{}\t{}", e.cpu.0, e.cpu.1),
            _ => writeln!(out),
        };
    }
    let (wu, ws) = (WAIT_CPU[0].load(Ordering::Relaxed), WAIT_CPU[1].load(Ordering::Relaxed));
    let _ = writeln!(out, "meta\t-\t-\tbarrier-wait-cpu\t0\t0\t{wu} {ws}");
    let (su, ss) = (SAMPLER_CPU[0].load(Ordering::Relaxed), SAMPLER_CPU[1].load(Ordering::Relaxed));
    let _ = writeln!(out, "meta\t-\t-\tsampler-cpu\t0\t0\t{su} {ss}");
    if let Err(e) = std::fs::write(&path, out) {
        eprintln!("concorde: trace: {}: {e}", path.to_string_lossy());
    }
}
