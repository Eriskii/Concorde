//! A whole-process timeline (`CONCORDE_TRACE=<file>`): spans of work per thread, GPU command buffers, and samples of
//! the process's CPU time, all on one clock that starts at `exec`, written as text when the process ends
//! (`docs/SPEED.md` reads it).
//!
//! - Spans: [`span`] returns a guard that records `(thread, name, start, end)` when dropped. Off (no env variable),
//!   a span is one relaxed load.
//! - GPU: [`gpu_interval`] takes a command buffer's `GPUStartTime` / `GPUEndTime` (seconds of host time, the same
//!   clock as `mach_absolute_time`).
//! - CPU: [`start_sampler`] reads `getrusage` (user + system time of all threads, idle spinning included) every
//!   500 us on a thread of its own.
//!
//! Format, one event per line, tab-separated: `span <tid> <thread> <name> <start_us> <end_us> <user_us> <sys_us>`
//! (the thread's CPU time inside the span),
//! `gpu - - <name> <start_us> <end_us>` (named after the span that committed it), `commit - - <name> <commit_us>
//! <gpu_start_us>` (time queued), `mark <tid> <thread> <name> <t_us> <t_us>`, `cpu - - - <t_us> <cpu_us>`
//! (cumulative CPU time of the process, user + system), `sys - - - <t_us> <sys_us>` (system time alone) and
//! `flt - - - <t_us> <page reclaims>`.

use std::cell::Cell;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

const CLOCK_UPTIME_RAW: u32 = 8;

unsafe extern "C" {
    fn clock_gettime_nsec_np(clock: u32) -> u64;
    fn mach_port_deallocate(task: libc::mach_port_t, name: libc::mach_port_t) -> libc::kern_return_t;
}

/// 0 unknown, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);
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

fn uptime_ns() -> u64 {
    unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }
}

/// The process's start in `CLOCK_UPTIME_RAW` nanoseconds: the kernel's start time (wall clock) moved onto the
/// uptime clock by the current offset between the two. Falls back to now.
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

/// A span that already happened, from `start` (a value of [`now`]) until now.
pub fn span_since(name: &str, start: u64) {
    if enabled() {
        push("span", tid(), name.to_string(), start, now());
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

/// Samples the process's CPU time every 500 us on a thread of its own, until [`finish`].
pub fn start_sampler() {
    if !enabled() || SAMPLING.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = std::thread::Builder::new().name("trace-sampler".into()).spawn(|| {
        let me = tid();
        while SAMPLING.load(Ordering::Acquire) {
            sample(me);
            std::thread::sleep(Duration::from_micros(500));
        }
    });
}

/// User plus system time of the whole process, in nanoseconds.
pub fn cpu_ns() -> u64 {
    let (user, sys, _) = rusage();
    (user + sys) * 1000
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
        let (tid, thread) = if matches!(e.kind, "gpu" | "cpu" | "sys" | "flt" | "commit") {
            ("-".to_string(), "-")
        } else {
            (e.tid.to_string(), name_of(e.tid))
        };
        let name = if e.name.is_empty() { "-" } else { e.name.as_str() };
        let _ = write!(out, "{}\t{tid}\t{thread}\t{name}\t{}\t{}", e.kind, e.start / 1000, e.end / 1000);
        let _ = if e.kind == "span" { writeln!(out, "\t{}\t{}", e.cpu.0, e.cpu.1) } else { writeln!(out) };
    }
    if let Err(e) = std::fs::write(&path, out) {
        eprintln!("concorde: trace: {}: {e}", path.to_string_lossy());
    }
}
