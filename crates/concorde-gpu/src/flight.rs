//! Every command buffer the process commits, from its commit until it completes, for the watchdog's report and the
//! timeline (docs/GPU-SAFETY.md, "Queued or running"). A wait longer than `CONCORDE_GPU_ABORT_MS` is either a kernel
//! that runs that long or a command buffer that waits behind other work on the GPU (the user's own jobs keep it busy),
//! and a bare abort cannot tell them apart. So each command buffer records:
//!
//! - when it was committed, and when Metal scheduled it (`addScheduledHandler`);
//! - whether the GPU has started it: `begin_batch` encodes a signal of a shared event before the first dispatch, which
//!   the CPU can read at any time (an observer thread notes when it first sees it, every `OBSERVE_MS`);
//! - on completion, `GPUStartTime` and `GPUEndTime`;
//! - the kernels encoded in it (the pipelines bound, named from a table filled when the pipelines are created).
//!
//! On an abort the watchdog writes all of it, for every command buffer in flight and the last few that completed, into
//! the tripwire note and stderr (`report`). With `CONCORDE_TRACE`, each command buffer also gets a `cb` event.
//! All times are `CLOCK_UPTIME_RAW` nanoseconds, the clock of `GPUStartTime`.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fmt::Write;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, Once};
use std::time::Duration;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLComputePipelineState, MTLDevice, MTLSharedEvent};

use concorde_cpu::trace;

/// How often the observer reads the start events of the command buffers in flight.
const OBSERVE_MS: u64 = 50;
/// Completed command buffers kept for the report.
const RECENT: usize = 8;

type Event = Retained<ProtocolObject<dyn MTLSharedEvent>>;

/// The names of the pipelines by address (a pipeline lives as long as the process).
static NAMES: LazyLock<Mutex<HashMap<usize, Box<str>>>> = LazyLock::new(Default::default);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn pipeline_addr(pso: &ProtocolObject<dyn MTLComputePipelineState>) -> usize {
    pso as *const ProtocolObject<dyn MTLComputePipelineState> as *const u8 as usize
}

/// Records the kernel name of a pipeline just created.
pub(crate) fn name_pipeline(pso: &ProtocolObject<dyn MTLComputePipelineState>, name: &str) {
    lock(&NAMES).insert(pipeline_addr(pso), name.into());
}

/// An event the command buffer signals before its first dispatch, and the value it signals.
pub(crate) struct StartMark {
    pub(crate) event: Event,
    pub(crate) value: u64,
}

/// A context's start events that no open or pending batch uses, with the last value each was given (so a value is
/// never signaled twice on one event, whatever order batches are committed in).
pub(crate) type MarkPool = Rc<RefCell<Vec<(Event, u64)>>>;

/// A start mark from the pool (or a new event); `None` if Metal gives no event (then the start stays unknown).
pub(crate) fn take_mark(pool: &MarkPool, device: &ProtocolObject<dyn MTLDevice>) -> Option<StartMark> {
    let (event, last) = match pool.borrow_mut().pop() {
        Some(e) => e,
        None => (device.newSharedEvent()?, 0),
    };
    Some(StartMark { event, value: last + 1 })
}

pub(crate) fn return_mark(pool: &MarkPool, mark: StartMark) {
    pool.borrow_mut().push((mark.event, mark.value));
}

/// One committed command buffer.
struct Flight {
    id: u64,
    /// Pipelines bound, in order.
    kernels: Vec<usize>,
    /// Its name in the timeline, and what it holds when it binds no pipeline ("" for a `CommandBatch`).
    label: &'static str,
    /// True for background keep-awake lease command buffers (`Awake`), which yield immediately to real work.
    is_awake: bool,
    /// A batch of `CommandBatch::commit_notify` (`take_turn`).
    is_queued: bool,
    committed: u64,
    /// Set when it happens (0 until then): Metal scheduled it, the observer saw its start event, it completed.
    scheduled: AtomicU64,
    seen_running: AtomicU64,
    done: AtomicU64,
    /// `GPUStartTime`, `GPUEndTime` in nanoseconds, on completion.
    gpu: [AtomicU64; 2],
    start: Option<(Event, u64)>,
    /// The span that committed it and the trace clock at the commit (with `CONCORDE_TRACE`).
    trace: Option<(String, u64)>,
}

impl Flight {
    fn started(&self) -> bool {
        self.seen_running.load(Relaxed) != 0 || self.done.load(Relaxed) != 0
    }

    /// The kernels as `a x3, b, c x2` (distinct names in first-bind order, with their bind counts).
    fn kernel_names(&self) -> String {
        if self.kernels.is_empty() {
            return if self.label.is_empty() { "(no dispatch)".to_string() } else { self.label.to_string() };
        }
        let names = NAMES.try_lock().ok();
        let mut seen: Vec<(String, u32)> = Vec::new();
        for &k in &self.kernels {
            let n = names.as_ref().and_then(|t| t.get(&k).map(|s| s.to_string())).unwrap_or_else(|| format!("{k:#x}"));
            match seen.iter_mut().find(|s| s.0 == n) {
                Some(s) => s.1 += 1,
                None => seen.push((n, 1)),
            }
        }
        let mut out = String::new();
        for (i, (n, c)) in seen.iter().enumerate() {
            if i == 12 {
                let _ = write!(out, ", and {} more", seen.len() - 12);
                break;
            }
            let _ = write!(
                out,
                "{}{n}{}",
                if i > 0 { ", " } else { "" },
                if *c > 1 { format!(" x{c}") } else { String::new() }
            );
        }
        out
    }
}

#[derive(Default)]
struct Registry {
    live: Vec<Arc<Flight>>,
    /// Command buffers in flight or about to be: batches of `commit_notify`, and all others but keep-awake leases.
    queued: usize,
    others: usize,
    /// Commits of others that wait for the batches of `commit_notify` to end.
    waiting: usize,
    recent: VecDeque<Arc<Flight>>,
}

static FLIGHTS: Mutex<Registry> =
    Mutex::new(Registry { live: Vec::new(), queued: 0, others: 0, waiting: 0, recent: VecDeque::new() });
/// Signaled whenever a command buffer completes (`retire`) while threads are blocked in `wait_for_room`.
static RETIRED: Condvar = Condvar::new();
static WAITERS: AtomicUsize = AtomicUsize::new(0);
/// Non-awake command buffers currently in flight (`> 0` pauses `Awake` leases within microseconds so real GPU work
/// never stalls behind keep-awake spinning).
static REAL_FLIGHTS: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn has_real_flights() -> bool {
    REAL_FLIGHTS.load(Acquire) != 0
}

/// The most command buffers of the process in flight at once (committed and not completed), whatever committed them:
/// a commit beyond waits for the oldest to complete (watched like any wait). Every buffer is bounded in time
/// (docs/GPU-SAFETY.md), so a wait on one of them holds at most this many bounds of the process's own work: anything
/// longer is other work on the GPU. The front's chain commits 13 (the body count, 4 of the resolver, the header pass, 6
/// of collect, the body paths).
pub const MAX_LIVE: usize = 16;

/// Blocks while `MAX_LIVE` command buffers are in flight, watching the wait on the oldest of them.
fn wait_for_room() {
    let mut r = lock(&FLIGHTS);
    if r.live.len() < MAX_LIVE {
        return;
    }
    WAITERS.fetch_add(1, Release);
    while r.live.len() >= MAX_LIVE {
        let oldest = r.live[0].id;
        let _watch = crate::guard::WaitWatch::start(oldest);
        r = RETIRED.wait(r).unwrap_or_else(|e| e.into_inner());
    }
    WAITERS.fetch_sub(1, Release);
}

/// Waits until a command buffer of its kind may be in flight, and counts it from then until `retire`. The batches of
/// `commit_notify` (a long search that keeps the GPU busy) and everything else the process commits take turns: they are
/// never in flight together, whatever contexts and threads they come from. So a stage that needs the GPU waits for
/// `MAX_IN_FLIGHT` bounded batches at most (it goes before the next one), and a search never adds to the work a stage has
/// there. Keep-awake leases take no turn: one thread that ends within microseconds of any other commit.
fn take_turn(queued: bool) {
    let mut r = lock(&FLIGHTS);
    let blocked = |r: &Registry| if queued { r.others > 0 || r.waiting > 0 } else { r.queued > 0 };
    if blocked(&r) {
        WAITERS.fetch_add(1, Release);
        r.waiting += !queued as usize;
        while blocked(&r) {
            let _watch = crate::guard::WaitWatch::start(r.live.first().map_or(0, |f| f.id));
            r = RETIRED.wait(r).unwrap_or_else(|e| e.into_inner());
        }
        r.waiting -= !queued as usize;
        WAITERS.fetch_sub(1, Release);
    }
    *(if queued { &mut r.queued } else { &mut r.others }) += 1;
}

/// The end of a turn, under the lock; the caller wakes those who wait for theirs.
fn end_turn(r: &mut Registry, queued: bool) {
    *(if queued { &mut r.queued } else { &mut r.others }) -= 1;
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn live_is_empty() -> bool {
    lock(&FLIGHTS).live.is_empty()
}

/// Registers a keep-awake command buffer (`Awake`) only if this process already owns the GPU lock and is not
/// releasing it; returns `None` immediately (without blocking on `flock`) otherwise.
pub(crate) fn register_awake(cmd: &ProtocolObject<dyn MTLCommandBuffer>) -> Option<u64> {
    let commit = crate::guard::try_begin_awake_commit()?;
    Some(register_with_guard(cmd, Vec::new(), "awake lease", None, Kind::Awake, commit))
}

/// Registers `cmd` (about to be committed): its scheduled and completed handlers fill in its record. Returns its id
/// (what `guard::WaitWatch` names). `kernels` are the pipelines bound; a command buffer made outside `CommandBatch`
/// has a `label`, its name in the timeline (the committing span's otherwise).
pub(crate) fn register(
    cmd: &ProtocolObject<dyn MTLCommandBuffer>,
    kernels: Vec<usize>,
    label: &'static str,
    start: Option<&StartMark>,
) -> u64 {
    wait_for_room();
    let commit = crate::guard::begin_commit();
    let kind = if label == "awake lease" { Kind::Awake } else { Kind::Other };
    register_with_guard(cmd, kernels, label, start, kind, commit)
}

/// `register` for a batch of `commit_notify`.
pub(crate) fn register_queued(
    cmd: &ProtocolObject<dyn MTLCommandBuffer>,
    kernels: Vec<usize>,
    start: Option<&StartMark>,
) -> u64 {
    wait_for_room();
    register_with_guard(cmd, kernels, "", start, Kind::Queued, crate::guard::begin_commit())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Awake,
    Queued,
    Other,
}

fn register_with_guard(
    cmd: &ProtocolObject<dyn MTLCommandBuffer>,
    kernels: Vec<usize>,
    label: &'static str,
    start: Option<&StartMark>,
    kind: Kind,
    _commit: crate::guard::CommitGuard,
) -> u64 {
    let is_awake = kind == Kind::Awake;
    if !is_awake {
        take_turn(kind == Kind::Queued);
    }
    if !is_awake && REAL_FLIGHTS.fetch_add(1, AcqRel) == 0 {
        crate::awake::pause_for_real_work();
    }
    let id = NEXT_ID.fetch_add(1, Relaxed);
    let trace =
        trace::enabled().then(|| (if label.is_empty() { trace::current() } else { label.to_string() }, trace::now()));
    let f = Arc::new(Flight {
        id,
        kernels,
        label,
        is_awake,
        is_queued: kind == Kind::Queued,
        committed: trace::uptime_ns(),
        scheduled: AtomicU64::new(0),
        seen_running: AtomicU64::new(0),
        done: AtomicU64::new(0),
        gpu: [AtomicU64::new(0), AtomicU64::new(0)],
        start: start.map(|m| (m.event.clone(), m.value)),
        trace,
    });
    let s = f.clone();
    let scheduled = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        s.scheduled.store(trace::uptime_ns(), Relaxed);
    });
    let c = f.clone();
    let completed = RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
        // SAFETY: Metal passes the completed command buffer, alive for the call.
        let cb = unsafe { cb.as_ref() };
        let (start_s, end_s) = (cb.GPUStartTime(), cb.GPUEndTime());
        c.gpu[0].store((start_s * 1e9) as u64, Relaxed);
        c.gpu[1].store((end_s * 1e9) as u64, Relaxed);
        c.done.store(trace::uptime_ns(), Relaxed);
        if let Some((name, at)) = &c.trace {
            trace::gpu_interval(name, *at, start_s, end_s);
            let sched = c.scheduled.load(Relaxed).saturating_sub(c.committed);
            trace::command_buffer(&c.kernel_names(), *at, *at + sched, start_s, end_s);
        }
        retire(c.id);
    });
    // SAFETY: Metal copies (retains) the blocks; they capture only `Send + Sync` state.
    unsafe {
        cmd.addScheduledHandler(RcBlock::as_ptr(&scheduled));
        cmd.addCompletedHandler(RcBlock::as_ptr(&completed));
    }
    let observe = f.start.is_some();
    lock(&FLIGHTS).live.push(f);
    drop(_commit);
    if observe {
        static OBSERVER: Once = Once::new();
        OBSERVER.call_once(|| {
            let _ = std::thread::Builder::new().name("concorde-gpu-observer".into()).spawn(observer);
        });
    }
    id
}

/// The kernels of command buffer `id` (`a x3, b`), if it is in flight or among the last that completed.
pub(crate) fn kernels_of(id: u64) -> Option<String> {
    let r = FLIGHTS.try_lock().ok()?;
    r.live.iter().chain(r.recent.iter()).find(|f| f.id == id).map(|f| f.kernel_names())
}

pub(crate) fn retire(id: u64) {
    let mut r = lock(&FLIGHTS);
    let mut resume_awake = false;
    if let Some(i) = r.live.iter().position(|f| f.id == id) {
        let f = r.live.remove(i);
        if !f.is_awake && REAL_FLIGHTS.fetch_sub(1, AcqRel) == 1 {
            resume_awake = true;
        }
        if !f.is_awake {
            end_turn(&mut r, f.is_queued);
        }
        if r.recent.len() == RECENT {
            r.recent.pop_front();
        }
        r.recent.push_back(f);
    }
    let empty = r.live.is_empty();
    let notify = WAITERS.load(Acquire) != 0;
    drop(r);
    if resume_awake {
        crate::awake::resume_when_idle();
    }
    if notify {
        RETIRED.notify_all();
    }
    if empty {
        crate::guard::on_flights_empty();
    }
}

/// Notes when each command buffer in flight is first seen executing. A thread of its own, so that a Metal call that
/// blocks here can never hold up the watchdog.
fn observer() {
    loop {
        std::thread::sleep(Duration::from_millis(OBSERVE_MS));
        let waiting: Vec<Arc<Flight>> = lock(&FLIGHTS).live.iter().filter(|f| !f.started()).cloned().collect();
        for f in waiting {
            if let Some((event, value)) = &f.start
                && event.signaledValue() >= *value
            {
                let _ = f.seen_running.compare_exchange(0, trace::uptime_ns(), Relaxed, Relaxed);
            }
        }
    }
}

fn secs(ns: u64) -> String {
    let ms = ns as f64 / 1e6;
    if ms >= 1000.0 {
        format!("{:.2} s", ms / 1e3)
    } else if ms >= 10.0 {
        format!("{ms:.1} ms")
    } else {
        format!("{ms:.3} ms")
    }
}

/// What happened to `f` so far, at `now`, and a one-word verdict for the headline.
fn describe(f: &Flight, now: u64) -> (String, &'static str) {
    let after = |t: u64| secs(t.saturating_sub(f.committed));
    let (sched, run, done) = (f.scheduled.load(Relaxed), f.seen_running.load(Relaxed), f.done.load(Relaxed));
    let mut s = format!("committed {} ago", secs(now.saturating_sub(f.committed)));
    let verdict = if done != 0 {
        let (g0, g1) = (f.gpu[0].load(Relaxed), f.gpu[1].load(Relaxed));
        let _ =
            write!(s, ", completed: queued {} (commit to GPU start), ran {}", after(g0), secs(g1.saturating_sub(g0)));
        "completed"
    } else if run != 0 {
        let _ = write!(
            s,
            ", RUNNING: started by {} after the commit (queued at most that long), executing for at least {}",
            after(run),
            secs(now.saturating_sub(run))
        );
        "running"
    } else if f.start.is_none() {
        let _ = write!(s, ", {} (whether it started is unknown)", if sched != 0 { "scheduled" } else { "committed" });
        "unknown"
    } else if sched != 0 {
        let _ = write!(s, ", scheduled after {} but NOT STARTED: queued for {}", after(sched), after(now));
        "queued"
    } else {
        let _ = write!(s, ", committed, NOT SCHEDULED: queued for {}", after(now));
        "queued"
    };
    if sched != 0 && done == 0 && run != 0 {
        let _ = write!(s, " (scheduled after {})", after(sched));
    }
    (s, verdict)
}

/// The watchdog's report: a headline on the overdue command buffers (`overdue` are their ids; 0 for a wait on none),
/// then every command buffer in flight and the last that completed, with their kernels.
pub(crate) fn report(overdue: &[u64], lock_wait_ns: u64) -> String {
    let now = trace::uptime_ns();
    let Ok(r) = FLIGHTS.try_lock() else { return "command buffers: the registry is locked".to_string() };
    let mut head = Vec::new();
    let mut body = String::from("command buffers in flight, oldest first:\n");
    for f in &r.live {
        let (s, verdict) = describe(f, now);
        let late = overdue.contains(&f.id);
        if late {
            head.push(format!("#{} {verdict} ({})", f.id, f.kernel_names()));
        }
        let _ = writeln!(body, "  #{}{}: {s}; kernels: {}", f.id, if late { " OVERDUE" } else { "" }, f.kernel_names());
    }
    body.push_str("recently completed, newest last:\n");
    for f in &r.recent {
        let _ = writeln!(body, "  #{}: {}; kernels: {}", f.id, describe(f, now).0, f.kernel_names());
    }
    let lock = if lock_wait_ns == 0 {
        "the process did not wait for the GPU lock".to_string()
    } else {
        format!("the process waited {} for the GPU lock (another process held it)", secs(lock_wait_ns))
    };
    let head =
        if head.is_empty() { "no command buffer of this process is overdue".to_string() } else { head.join("; ") };
    format!("overdue: {head}\n{lock}\n{body}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MetalContext, ops};
    use objc2_metal::MTLCommandQueue;

    /// Signals the gate when dropped, so the command buffer waiting on it never outlives the test.
    struct Gate(Event);

    impl Drop for Gate {
        fn drop(&mut self) {
            self.0.setSignaledValue(1);
        }
    }

    fn line(r: &str, id: u64) -> &str {
        r.lines()
            .find(|l| l.trim_start().starts_with(&format!("#{id}:")) || l.contains(&format!("#{id} OVERDUE")))
            .unwrap_or_else(|| panic!("no line for #{id} in\n{r}"))
    }

    /// Committing more than `MAX_LIVE` command buffers without waiting blocks until older ones complete: the process
    /// never has more in flight.
    #[test]
    fn at_most_max_live_command_buffers_are_in_flight() {
        let _excl = crate::guard::test_exclusive_lock();
        let mut ctx = MetalContext::empty().unwrap();
        ops::register(&mut ctx).unwrap();
        let buf = ctx.alloc_buffer::<u32>(1024).unwrap();
        let mut pending = Vec::new();
        for k in 0..MAX_LIVE + 8 {
            let b = ctx.begin_batch().unwrap();
            ops::encode_fill_u32(&ctx, &b, &buf, 1024, k as u32).unwrap();
            pending.push(b.commit());
            assert!(lock(&FLIGHTS).live.len() <= MAX_LIVE);
        }
        for p in pending {
            p.wait().unwrap();
        }
    }

    /// `take_turn` without a GPU: threads of both kinds take thousands of turns, never both at once; a commit of other
    /// work goes before the next batch of a search that always has one ready.
    #[test]
    fn searches_and_other_work_take_turns() {
        let _excl = crate::guard::test_exclusive_lock();
        let end = |queued| {
            end_turn(&mut lock(&FLIGHTS), queued);
            if WAITERS.load(Acquire) != 0 {
                RETIRED.notify_all();
            }
        };
        let in_flight = [AtomicUsize::new(0), AtomicUsize::new(0)];
        let done = std::sync::atomic::AtomicBool::new(false);
        let batches = AtomicU64::new(0);
        let turn = |queued: bool| {
            take_turn(queued);
            let (mine, theirs) = (&in_flight[queued as usize], &in_flight[!queued as usize]);
            mine.fetch_add(1, AcqRel);
            std::hint::spin_loop();
            assert_eq!(theirs.load(Acquire), 0, "both kinds in flight");
            mine.fetch_sub(1, AcqRel);
            end(queued);
        };
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    while !done.load(Acquire) {
                        turn(true);
                        batches.fetch_add(1, Relaxed);
                    }
                });
            }
            let others: Vec<_> = (0..3).map(|_| s.spawn(|| (0..5000).for_each(|_| turn(false)))).collect();
            let ended = others.into_iter().map(|t| t.join()).collect::<Vec<_>>();
            done.store(true, Release);
            assert!(ended.iter().all(|e| e.is_ok()));
        });
        assert!(batches.load(Relaxed) > 0);
        let r = lock(&FLIGHTS);
        assert_eq!((r.queued, r.others, r.waiting), (0, 0, 0));
    }

    /// A batch of `commit_notify` from one context waits for a command buffer of another, and the other way around.
    #[test]
    fn a_search_batch_waits_for_other_contexts() {
        let _excl = crate::guard::test_exclusive_lock();
        let (a, mut b) = (MetalContext::empty().unwrap(), MetalContext::empty().unwrap());
        ops::register(&mut b).unwrap();
        let buf = b.alloc_buffer::<u32>(1024).unwrap();
        for queued_first in [false, true] {
            // `hold` is in flight until the gate opens.
            let gate = Gate(a.device().newSharedEvent().unwrap());
            let hold = a.queue().commandBuffer().unwrap();
            hold.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate.0), 1);
            let id = if queued_first {
                register_queued(&hold, Vec::new(), None)
            } else {
                register(&hold, Vec::new(), "test gate", None)
            };
            hold.commit();
            let opened = std::sync::atomic::AtomicBool::new(false);
            std::thread::scope(|s| {
                s.spawn(|| {
                    let gate = gate;
                    std::thread::sleep(Duration::from_millis(30));
                    opened.store(true, Release);
                    drop(gate);
                });
                let batch = b.begin_batch().unwrap();
                ops::encode_fill_u32(&b, &batch, &buf, 1024, 7).unwrap();
                let p = if queued_first { batch.commit() } else { batch.commit_notify(|| {}).unwrap() };
                assert!(opened.load(Acquire), "committed beside the other kind (queued first: {queued_first})");
                p.wait().unwrap();
            });
            hold.waitUntilCompleted();
            retire(id);
        }
        let r = lock(&FLIGHTS);
        assert_eq!((r.queued, r.others, r.waiting), (0, 0, 0));
    }

    /// A command buffer queued behind one that waits for the CPU (an event wait, no kernel) is reported as queued, not
    /// running, with its kernel's name; once it completed, with its queue and GPU times.
    #[test]
    fn the_report_tells_queued_from_completed_and_names_the_kernels() {
        let _excl = crate::guard::test_exclusive_lock();
        let mut ctx = MetalContext::empty().unwrap();
        ops::register(&mut ctx).unwrap();
        let buf = ctx.alloc_buffer::<u32>(1024).unwrap();
        let gate = Gate(ctx.device().newSharedEvent().unwrap());
        let hold = ctx.queue().commandBuffer().unwrap();
        hold.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate.0), 1);
        register(&hold, Vec::new(), "test gate", None);
        hold.commit();
        let batch = ctx.begin_batch().unwrap();
        ops::encode_fill_u32(&ctx, &batch, &buf, 1024, 7).unwrap();
        let pending = batch.commit();
        let id = pending.flight;
        std::thread::sleep(Duration::from_millis(4 * OBSERVE_MS));
        let r = report(&[id], 0);
        eprintln!("{r}");
        assert!(r.contains(&format!("#{id} queued (ops_fill_u32)")), "{r}");
        assert!(line(&r, id).contains("NOT S"), "{r}");
        assert!(r.contains("did not wait for the GPU lock"), "{r}");
        drop(gate);
        pending.wait().unwrap();
        hold.waitUntilCompleted();
        let t = std::time::Instant::now();
        while lock(&FLIGHTS).live.iter().any(|f| f.id == id) && t.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let r = report(&[], 1_500_000);
        eprintln!("{r}");
        let done = line(&r, id);
        assert!(done.contains("completed: queued") && done.contains("kernels: ops_fill_u32"), "{r}");
        assert!(r.contains("waited 1.500 ms for the GPU lock"), "{r}");
    }
}
