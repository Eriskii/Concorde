//! Runs the kernels of `shaders/superopt_eval.metal` for [`crate::gpu_eval::Evaluator`].
//!
//! A batch gets a [`Slot`] of buffers and a place in the queue. At most `MAX_IN_FLIGHT` command buffers are on the GPU,
//! and two only if the work of both fits the bound of one ([`Beside`]); the others wait here, filled, and go out whenever
//! anyone looks at the queue ([`Session::pump`]). Every command buffer holds one dispatch and is refused unless its worst
//! case is under the target (`bound::check`).
//!
//! A batch of programs has as many threads as one command buffer may have (`bound::split`). A batch of mutations keeps
//! its slot for as many command buffers as it needs, one after the other: a thread's number decides what it does and
//! where it writes, so they leave what one would. Threads that run out of fuel are an error.
//!
//! The same queue can run the CPU versions of the kernels instead ([`Session::twin`]): on every program the search meets,
//! what the threads take is measured without a GPU (`CONCORDE_SUPEROPT_TWIN=1`).
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{AcqRel, Acquire};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, PendingBatch, Place};

use crate::bound;
use crate::gpu_eval::{self, Found, GpuScore, GpuStokeHit, GpuStokeParams, GpuSuperVecs};

const SOURCES: &[(&str, &str)] = &[
    ("prelude", "#include <metal_stdlib>\nusing namespace metal;\n"),
    ("fuel.metal", concorde_gpu::safety::FUEL_MSL),
    ("superopt_eval.metal", include_str!("../shaders/superopt_eval.metal")),
];

pub const SPEC: LibrarySpec<'static> = LibrarySpec {
    label: "concorde-superopt/eval",
    sources: SOURCES,
    kernels: &[
        "superopt_eval_batch",
        "superopt_eval_super",
        "superopt_fingerprint_super",
        "superopt_score_super_batch",
        "superopt_stoke_mutate_score",
    ],
};

/// Whether the bounds of these kernels have been reviewed since their last change. A change to a kernel sets this to
/// `false`: then they run only for whoever asks for them with `CONCORDE_SUPEROPT_GPU=1` (their own tests and
/// measurements), and -O4 and a plain `cargo test` use the CPU.
const REVIEWED: bool = true;

/// Another process had the GPU until it was too late for the batch.
pub const OUT_OF_TIME: &str = "no time left to wait for the GPU";

/// The process's waits for the GPU: its threads that wait now and since when, all the waiting so far, and the batches given
/// up because it was too late for them.
struct Line {
    waiting: u32,
    since: Option<Instant>,
    all: Duration,
    late: u64,
}

static LINE: Mutex<Line> = Mutex::new(Line { waiting: 0, since: None, all: Duration::ZERO, late: 0 });

fn line() -> MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Waits until the process has the GPU lock; `false` if that takes longer than `until`: then one batch is given up.
pub fn wait_for_lock(until: Option<Instant>) -> bool {
    let mut l = line();
    l.waiting += 1;
    l.since.get_or_insert_with(Instant::now);
    drop(l);
    let got = concorde_gpu::wait_for_lock(until);
    let mut l = line();
    l.waiting -= 1;
    if l.waiting == 0 {
        let waited = l.since.take().map_or(Duration::ZERO, |t| t.elapsed());
        l.all += waited;
    }
    l.late += !got as u64;
    got
}

/// How a search shares the GPU with other processes, from [`Turns::begin`] on.
pub struct Turns {
    line: (Duration, u64),
    held: Duration,
}

impl Turns {
    pub fn begin() -> Self {
        let l = line();
        Turns { line: (l.all, l.late), held: concorde_gpu::lock_held().all }
    }

    pub fn report(&self) -> String {
        let l = line();
        format!(
            "had the GPU lock {} ms and stood in line for it {} ms, {} batches too late",
            (concorde_gpu::lock_held().all.saturating_sub(self.held)).as_millis(),
            (l.all.saturating_sub(self.line.0)).as_millis(),
            l.late - self.line.1
        )
    }
}

/// Batches prepared or running at once.
const SLOTS: usize = 8;
/// How long a batch that is wanted now waits for a place on the GPU while other sessions of the process have all of them.
const PATIENCE: Duration = Duration::from_millis(100);

/// How long the process keeps other processes from the GPU without a break, and the break it makes then.
const STRETCH: Duration = Duration::from_millis(400);
const BREAK: Duration = Duration::from_millis(2);

/// From this much work on (ms) a measured command buffer may take half of it only.
pub const LARGE: f64 = 4.9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Batch,
    Super,
    Print,
    Score,
    Mutate,
}

pub const KERNELS: [Kernel; 5] = [Kernel::Batch, Kernel::Super, Kernel::Print, Kernel::Score, Kernel::Mutate];

impl Kernel {
    pub fn name(self) -> &'static str {
        SPEC.kernels[self as usize]
    }

    /// Threads of a threadgroup.
    pub fn group(self) -> usize {
        // (The mutations keep their programs in threadgroup memory, 128 of them.)
        if self == Kernel::Mutate { 128 } else { 256 }
    }
}

/// `SoRun` of the shader.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub n: u32,
    pub max_matches: u32,
    pub cap: u32,
    pub pad: u32,
}

/// A batch: what the kernel reads, as bytes, and what it may take.
pub struct Job<'a> {
    pub kernel: Kernel,
    pub input: &'a [u8],
    pub vecs: &'a [u8],
    pub params: &'a [u8],
    /// Bytes the kernel writes.
    pub out: usize,
    /// More than one command buffer may have only for the mutations.
    pub threads: usize,
    pub cap: u32,
    /// The most steps the threads of a command buffer may take together.
    pub pool: u32,
    /// For mutations that are scored on the first of these vectors: before the batch is done, the programs that are right
    /// on those go through the scoring kernel with the others, and [`Slot::hits`] has what is left.
    pub check: Option<&'a GpuSuperVecs>,
}

/// The bytes of plain values without padding.
pub fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: only called with the shader's structs, integers with no padding between them.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// The start of `b` as `n` values.
pub fn view<T: Copy>(b: &GpuBuffer<u64>, n: usize) -> &[T] {
    assert!(align_of::<T>() <= 8 && n * size_of::<T>() <= b.byte_len());
    // SAFETY: in bounds and aligned; `T` is one of the shader's structs of integers, valid for any bits.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), n) }
}

pub fn view_mut<T: Copy>(b: &mut GpuBuffer<u64>, n: usize) -> &mut [T] {
    assert!(align_of::<T>() <= 8 && n * size_of::<T>() <= b.byte_len());
    // SAFETY: as in `view`; the borrow is exclusive.
    unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().cast(), n) }
}

/// The buffers of one batch.
pub struct Slot {
    pub input: GpuBuffer<u64>,
    pub vecs: GpuBuffer<u64>,
    pub params: GpuBuffer<u64>,
    pub out: GpuBuffer<u64>,
    /// Matches or hits counted.
    pub counts: GpuBuffer<u32>,
    /// The pool, and the threads that ran out.
    pub fuel: GpuBuffer<u32>,
    id: u64,
    kernel: Kernel,
    /// The threads of the command buffer that waits or runs, and those that come after it.
    pub threads: usize,
    left: usize,
    pub cap: u32,
    pool: u32,
    most_pool: u32,
    /// Its time on the GPU.
    pub ms: f64,
    found: Option<Found>,
    state: State,
}

impl Slot {
    /// Puts as many of the threads that are left into a command buffer as may be there at once.
    fn fill(&mut self) {
        let threads = if self.kernel == Kernel::Mutate {
            // (One thread that is too much for a command buffer: `bound::check` refuses it.)
            let n = self.left.min(bound::room(self.kernel, self.cap).max(1));
            view_mut::<GpuStokeParams>(&mut self.params, 1)[0].n_cands = n as u32;
            n
        } else {
            self.left
        };
        let all = u32::try_from(threads as u64 * self.cap as u64).unwrap_or(u32::MAX);
        (self.threads, self.left, self.pool) = (threads, self.left - threads, self.most_pool.min(all));
        self.state = State::Queued;
    }

    /// What comes after a command buffer that ended with `r`: the next threads of its batch, the mutations that have to be
    /// tried on more vectors, or the batch's end.
    fn go_on(&mut self, ctx: &MetalContext, r: Result<(), String>) {
        if r.is_ok() && self.left > 0 {
            view_mut::<GpuStokeParams>(&mut self.params, 1)[0].base += self.threads as u32;
            return self.fill();
        }
        match r.and_then(|()| self.check(ctx)) {
            Ok(true) => (),
            Ok(false) => self.state = State::Done(Ok(())),
            Err(e) => self.state = State::Done(Err(e)),
        }
    }

    /// Makes the slot a batch of the scoring kernel, with programs its mutations found right on the first vectors and the
    /// other vectors. `false` if there are none to be tried (any more).
    fn check(&mut self, ctx: &MetalContext) -> Result<bool, String> {
        let Some(found) = &mut self.found else {
            return Ok(false);
        };
        if self.kernel == Kernel::Mutate {
            let room = view::<GpuStokeParams>(&self.params, 1)[0].room;
            found.take(view(&self.out, room as usize));
        } else {
            found.tried(view(&self.out, self.threads));
        }
        let limit = if found.others.n_vecs == 0 {
            Found::MOST
        } else {
            bound::room(Kernel::Score, found.max_score_cap()).min(Found::MOST).max(1)
        };
        let cands = found.next_bounded(limit);
        if cands.is_empty() {
            return Ok(false);
        }
        let need = || cands.iter().map(|c| bound::super_steps(c, &found.others).1);
        (self.kernel, self.left) = (Kernel::Score, cands.len());
        (self.cap, self.most_pool) = (need().max().unwrap_or(0), need().sum());
        grow(ctx, &mut self.input, size_of_val(&cands[..]))?;
        grow(ctx, &mut self.out, cands.len() * size_of::<GpuScore>())?;
        view_mut(&mut self.input, cands.len()).copy_from_slice(&cands);
        view_mut(&mut self.vecs, 1)[0] = found.others;
        view_mut(&mut self.params, 1)[0] = Run { n: cands.len() as u32, max_matches: 0, cap: self.cap, pad: 0 };
        self.fill();
        Ok(true)
    }

    /// The hits of a batch of mutations with [`Job::check`].
    pub fn hits(&self) -> Vec<GpuStokeHit> {
        self.found.as_ref().map_or(vec![], Found::hits)
    }
}

/// A new buffer if this one has fewer than `bytes`.
fn grow(ctx: &MetalContext, buf: &mut GpuBuffer<u64>, bytes: usize) -> Result<(), String> {
    if buf.byte_len() < bytes {
        *buf = ctx.alloc_buffer(bytes.div_ceil(8).next_power_of_two())?;
    }
    Ok(())
}

enum State {
    Free,
    Queued,
    Running(PendingBatch, Beside),
    Done(Result<(), String>),
}

/// The calculated work (ns) of the process's batches that are on the GPU.
static ON_GPU: AtomicU64 = AtomicU64::new(0);

/// The work of a batch on the GPU, taken from what may be there at once. Command buffers that run side by side share the
/// machine, and each one's time can hold the work of the others: so all of them together, and the delay any can meet,
/// have the bound of one (`bound::MS`). It is given back when the batch was waited for; the one exception is that of
/// `Place`: a batch dropped while its thread panics is not waited for, and its work is given back all the same.
struct Beside(u64);

impl Beside {
    /// `None` if a batch of `work` ms has to wait for those that are running.
    fn take(work: f64) -> Option<Self> {
        let ns = (work * 1e6).ceil() as u64;
        ON_GPU.try_update(AcqRel, Acquire, |on| beside(on, ns)).ok().map(|_| Beside(ns))
    }
}

/// The work on the GPU with another `ns` beside the `on` that is there, if that fits (a batch by itself always does).
fn beside(on: u64, ns: u64) -> Option<u64> {
    let most = ((bound::MS - bound::DELAY_MS) * 1e6) as u64;
    (on == 0 || on + ns <= most).then_some(on + ns)
}

impl Drop for Beside {
    fn drop(&mut self) {
        ON_GPU.fetch_sub(self.0, AcqRel);
    }
}

/// A batch handed in: its slot, and its number (a slot is used again).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    id: u64,
    slot: usize,
    /// Programs the batch evaluates.
    pub n_cands: usize,
}

/// What a kernel's batches took so far.
#[derive(Clone, Copy, Debug, Default)]
pub struct Use {
    pub buffers: u64,
    pub threads: u64,
    pub steps: u64,
    /// The largest worst case of a command buffer; all their own time on the GPU, and the longest one's (ms).
    pub worst: f64,
    pub ms: f64,
    pub longest: f64,
    /// The largest part of its worst case a command buffer took, of those whose work may take [`LARGE`] or more.
    pub part: f64,
    /// Command buffers' work the CPU did because there was no place on the GPU.
    pub cpu: u64,
}

pub struct Session {
    ctx: MetalContext,
    twin: bool,
    slots: Vec<Slot>,
    next: u64,
    pub used: [Use; 5],
    /// The most steps one thread took, by kernel (only the CPU versions count them).
    pub most: [u32; 5],
    /// While the kernels are measured (`CONCORDE_SUPEROPT_USE`), the first command buffer that takes too long ends the
    /// session: nothing more goes to the GPU.
    strict: bool,
    stop: Option<String>,
    /// Until then the GPU is for other processes.
    pause: Option<Instant>,
    /// Whether batches wait only because another process has the GPU.
    kept_out: bool,
    /// When the whole search ends: no batch waits longer for the GPU.
    pub until: Option<Instant>,
}

/// Whether a command buffer whose work may take `work` ms took longer than a measured one may: the delay any command
/// buffer can meet (`bound::DELAY_MS`), and half of its work, or all of it if that is little.
pub fn too_long(ms: f64, work: f64) -> bool {
    ms > bound::DELAY_MS + if work < LARGE { work } else { work / 2.0 }
}

// SAFETY: the context, the buffers and the batches in flight stay inside the session, which one thread at a time uses
// (the evaluator's mutex); Metal's own objects may move between threads.
unsafe impl Send for Session {}

impl Session {
    /// On the GPU. Returns when the process has the GPU lock and the kernels are loaded, which can take long on a busy
    /// machine: a budget starts after it.
    pub fn new() -> Result<Self, String> {
        if gpu_eval::gpu_disabled_by_env() {
            return Err("CONCORDE_UNITS=no-gpu".to_string());
        }
        if !REVIEWED && std::env::var_os("CONCORDE_SUPEROPT_GPU").is_none_or(|v| v != "1") {
            return Err("the bounds of the search's kernels wait for a review (CONCORDE_SUPEROPT_GPU=1)".to_string());
        }
        let mut ctx = MetalContext::empty()?;
        if !ctx.has_device() {
            return Err("no Metal GPU device".to_string());
        }
        ctx.add_libraries(&[SPEC])?;
        concorde_gpu::take_lock();
        concorde_gpu::release_lock_when_idle();
        Ok(Self::with(ctx, false))
    }

    /// The CPU versions of the kernels behind the same queue.
    pub fn twin() -> Self {
        Self::with(MetalContext::host_only(), true)
    }

    fn with(ctx: MetalContext, twin: bool) -> Self {
        let strict = !twin && std::env::var_os("CONCORDE_SUPEROPT_USE").is_some();
        Session { ctx, twin, slots: vec![], next: 1, used: Default::default(), most: [0; 5], strict, stop: None, pause: None, kept_out: false, until: None }
    }

    /// Puts a batch into the queue; `None` when all slots are taken.
    pub fn submit(&mut self, job: &Job, n_cands: usize) -> Result<Option<Ticket>, String> {
        if job.kernel != Kernel::Mutate {
            bound::check(job.kernel, job.cap, job.threads)?;
        }
        self.pump();
        if let Some(why) = &self.stop {
            return Err(why.clone());
        }
        let slot = match self.slots.iter().position(|s| matches!(s.state, State::Free)) {
            Some(i) => i,
            None if self.slots.len() < SLOTS => {
                let words = |n: usize| self.ctx.alloc_buffer::<u64>(n);
                self.slots.push(Slot {
                    input: words(1 << 12)?,
                    vecs: words(1 << 11)?,
                    params: words(64)?,
                    out: words(1 << 12)?,
                    counts: self.ctx.alloc_zeroed(16)?,
                    fuel: self.ctx.alloc_zeroed(2)?,
                    id: 0,
                    kernel: job.kernel,
                    threads: 0,
                    left: 0,
                    cap: 0,
                    pool: 0,
                    most_pool: 0,
                    ms: 0.0,
                    found: None,
                    state: State::Free,
                });
                self.slots.len() - 1
            }
            None => return Ok(None),
        };
        let s = &mut self.slots[slot];
        grow(&self.ctx, &mut s.input, job.input.len())?;
        grow(&self.ctx, &mut s.out, job.out)?;
        for (buf, bytes) in [(&mut s.input, job.input), (&mut s.vecs, job.vecs), (&mut s.params, job.params)] {
            view_mut::<u8>(buf, bytes.len()).copy_from_slice(bytes);
        }
        s.counts.as_mut_slice().fill(0);
        if job.kernel == Kernel::Mutate {
            // (A thread writes only what it finds.)
            view_mut::<u8>(&mut s.out, job.out).fill(0);
        }
        s.found = job.check.map(|vecs| {
            let p = &view::<GpuStokeParams>(&s.params, 1)[0];
            Found::new(view(&s.input, p.n_seeds as usize), vecs, p)
        });
        (s.kernel, s.left, s.cap, s.most_pool, s.ms) = (job.kernel, job.threads, job.cap, job.pool, 0.0);
        s.fill();
        s.id = self.next;
        self.next += 1;
        let ticket = Ticket { id: s.id, slot, n_cands };
        self.pump();
        Ok(Some(ticket))
    }

    /// Takes finished batches off the GPU and sends the oldest waiting ones.
    pub fn pump(&mut self) {
        for i in 0..self.slots.len() {
            if matches!(&self.slots[i].state, State::Running(p, _) if p.is_complete()) {
                self.finish(i);
            }
        }
        // (The places on the GPU are the process's: another session may have them. The oldest goes first, also when a
        // later one would fit beside what is running.)
        while let Some(i) = self.oldest(|s| matches!(s, State::Queued)) {
            let s = &self.slots[i];
            let work = bound::work_ms(s.kernel, s.cap, s.threads);
            let place = if self.twin { None } else { self.place(work) };
            if place.is_none() && !self.twin {
                break;
            }
            self.start(i, place);
            if !self.twin {
                // The lock goes back when the last batch that is on the GPU ends, whatever this process does then.
                concorde_gpu::release_lock_when_idle();
            }
        }
    }

    /// A place on the GPU for `work` ms, if there is one now: beside the process's other batches, and between those of
    /// other processes. Batch after batch would keep these away for good: so after a [`STRETCH`] there is a [`BREAK`].
    fn place(&mut self, work: f64) -> Option<(Place, Beside)> {
        self.kept_out = false;
        if concorde_gpu::lock_held().now > STRETCH {
            self.pause = Some(Instant::now() + BREAK);
        }
        if self.pause.is_some_and(|t| Instant::now() < t) {
            return None;
        }
        let place = (Place::take()?, Beside::take(work)?);
        self.kept_out = !concorde_gpu::try_lock();
        (!self.kept_out).then_some(place)
    }

    /// Whether nothing moves until this process gets the GPU lock (`concorde_gpu::wait_for_lock`).
    pub fn kept_out(&self) -> bool {
        self.kept_out && self.oldest(|s| matches!(s, State::Running(..))).is_none()
    }

    /// Takes a batch that nobody waits for any more out of the queue, if it is still there.
    pub fn forget(&mut self, t: Ticket) -> bool {
        let slot = self.slots.get_mut(t.slot).filter(|s| s.id == t.id && matches!(s.state, State::Queued));
        slot.map(|s| s.state = State::Free).is_some()
    }

    fn oldest(&self, which: impl Fn(&State) -> bool) -> Option<usize> {
        (0..self.slots.len()).filter(|&i| which(&self.slots[i].state)).min_by_key(|&i| self.slots[i].id)
    }

    /// Commits slot `i`'s dispatch, or runs the CPU version if it has no place on the GPU.
    fn start(&mut self, i: usize, place: Option<(Place, Beside)>) {
        let s = &mut self.slots[i];
        s.fuel.as_mut_slice().copy_from_slice(&[s.pool, 0]);
        let Some((place, beside)) = place else {
            let most = &mut self.most[s.kernel as usize];
            *most = gpu_eval::twin(s.kernel, s).max(*most);
            let r = self.account(i, 0.0);
            return self.slots[i].go_on(&self.ctx, r);
        };
        let commit = || {
            if let Some(why) = &self.stop {
                return Err(why.clone());
            }
            bound::check(s.kernel, s.cap, s.threads)?;
            let batch = self.ctx.begin_batch()?;
            batch.bind_pipeline(self.ctx.pipeline(s.kernel.name()));
            for (at, buf) in [&s.input, &s.vecs, &s.out].into_iter().enumerate() {
                batch.set_buffer(at, buf);
            }
            batch.set_buffer(3, &s.counts);
            batch.set_buffer(4, &s.params);
            batch.set_buffer(5, &s.fuel);
            batch.dispatch_threads(s.threads, s.kernel.group());
            Ok(batch.commit_queued(place, || {}))
        };
        let state = match commit() {
            Ok(p) => State::Running(p, beside),
            Err(e) => State::Done(Err(e)),
        };
        self.slots[i].state = state;
    }

    /// Waits for the command buffer of slot `i` if it is on the GPU.
    fn finish(&mut self, i: usize) {
        match std::mem::replace(&mut self.slots[i].state, State::Free) {
            State::Running(p, beside) => {
                let end = p.wait();
                drop(beside);
                let r = end.and_then(|ms| self.account(i, ms));
                self.slots[i].go_on(&self.ctx, r);
            }
            other => self.slots[i].state = other,
        }
    }

    /// Notes what the command buffer took; an error if threads ran out of fuel.
    fn account(&mut self, i: usize, ms: f64) -> Result<(), String> {
        let s = &mut self.slots[i];
        s.ms += ms;
        let [pool, dry] = [s.fuel.as_slice()[0], s.fuel.as_slice()[1]];
        let (worst, work) = (bound::ms(s.kernel, s.cap, s.threads), bound::work_ms(s.kernel, s.cap, s.threads));
        let u = &mut self.used[s.kernel as usize];
        u.buffers += 1;
        u.threads += s.threads as u64;
        u.steps += (s.pool - pool.min(s.pool)) as u64;
        u.ms += ms;
        u.longest = u.longest.max(ms);
        u.worst = u.worst.max(worst);
        if work >= LARGE {
            u.part = u.part.max(ms / worst);
        }
        if self.strict && self.stop.is_none() && too_long(ms, work) {
            let why = format!(
                "TOO LONG: {}, {} threads of at most {} steps: {ms:.2} ms, worst case {worst:.2}",
                s.kernel.name(),
                s.threads,
                s.cap
            );
            eprintln!("{why}");
            self.stop = Some(why);
        }
        if let Some(why) = &self.stop {
            return Err(why.clone());
        }
        if dry > 0 { Err(format!("{}: {dry} threads out of fuel", s.kernel.name())) } else { Ok(()) }
    }

    /// Whether the batch is done.
    pub fn ready(&mut self, t: Ticket) -> bool {
        self.pump();
        self.slots.get(t.slot).is_none_or(|s| s.id != t.id || matches!(s.state, State::Done(_) | State::Free))
    }

    /// Waits for the batch, gives `read` its buffers, and frees the slot.
    pub fn collect<R>(&mut self, t: Ticket, read: impl FnOnce(&Slot) -> R) -> Result<R, String> {
        if self.slots.get(t.slot).is_none_or(|s| s.id != t.id || matches!(s.state, State::Free)) {
            return Err("no such batch".to_string());
        }
        let r = self.wait(t.slot).map(|()| read(&self.slots[t.slot]));
        self.pump();
        r
    }

    /// Waits until slot `i` is done and frees it (its buffers stay as they are until the next `submit`): the batches on
    /// the GPU end one by one and make room for it. If other sessions keep the places for long, the CPU does it.
    fn wait(&mut self, i: usize) -> Result<(), String> {
        // (Since when nothing has moved.)
        let mut start = Instant::now();
        loop {
            match std::mem::replace(&mut self.slots[i].state, State::Free) {
                State::Done(end) => return end,
                State::Free => return Err("no such batch".to_string()),
                other => self.slots[i].state = other,
            }
            if let Some(oldest) = self.oldest(|s| matches!(s, State::Running(..))) {
                self.finish(oldest);
                start = Instant::now();
            } else if self.kept_out {
                if !wait_for_lock(self.until) {
                    self.slots[i].state = State::Free;
                    return Err(OUT_OF_TIME.to_string());
                }
                self.pump();
                concorde_gpu::release_lock_when_idle();
                start = Instant::now();
                continue;
            } else if start.elapsed() > PATIENCE {
                self.used[self.slots[i].kernel as usize].cpu += 1;
                self.start(i, None);
                continue;
            } else {
                std::thread::sleep(Duration::from_micros(200));
            }
            self.pump();
        }
    }

    /// How many of the session's batches are on the GPU.
    pub fn on_gpu(&self) -> usize {
        self.slots.iter().filter(|s| matches!(s.state, State::Running(..))).count()
    }

    /// A line per kernel that ran.
    pub fn report(&self) -> String {
        let mut out = String::new();
        for k in KERNELS {
            let (u, most) = (self.used[k as usize], self.most[k as usize]);
            if u.buffers > 0 {
                out += &format!(
                    "{}{}: {} buffers, {} threads, {:.1} steps a thread (most {most}), {:.1}M a buffer, worst case {:.1} \
                     ms, {:.2} ms a buffer (longest {:.2}, large ones at most {:.0} % of the worst case), {} by the CPU\n",
                    k.name(),
                    if self.twin { " (CPU)" } else { "" },
                    u.buffers,
                    u.threads,
                    u.steps as f64 / u.threads.max(1) as f64,
                    u.steps as f64 / u.buffers as f64 / 1e6,
                    u.worst,
                    u.ms / u.buffers as f64,
                    u.longest,
                    u.part * 100.0,
                    u.cpu,
                );
            }
        }
        out
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // Nothing stays on the GPU when nobody waits for it any more.
        (0..self.slots.len()).for_each(|i| self.finish(i));
        if std::env::var_os("CONCORDE_SUPEROPT_USE").is_some() {
            eprint!("{}", self.report());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_batches_have_the_bound_of_one() {
        let ns = |ms: f64| (ms * 1e6) as u64;
        let most = ns(bound::MS - bound::DELAY_MS);
        assert_eq!(beside(0, most), Some(most));
        assert_eq!(beside(ns(10.0), most - ns(10.0)), Some(most));
        assert_eq!(beside(ns(10.0), most - ns(9.9)), None);
        assert_eq!(beside(most, 1), None);
    }

    #[test]
    fn wave97_h6_found_check_chunks_to_bound_room_on_5core_gpu() {
        struct CoresGuard(Option<std::ffi::OsString>);
        impl Drop for CoresGuard {
            fn drop(&mut self) {
                // SAFETY: unit tests run serially (`--test-threads=1`); restores env var on exit/panic.
                unsafe {
                    match &self.0 {
                        Some(v) => std::env::set_var("CONCORDE_GPU_CORES", v),
                        None => std::env::remove_var("CONCORDE_GPU_CORES"),
                    }
                }
            }
        }
        let _guard = CoresGuard(std::env::var_os("CONCORDE_GPU_CORES"));
        // SAFETY: unit tests run serially (`--test-threads=1`).
        unsafe { std::env::set_var("CONCORDE_GPU_CORES", "5") };

        let mut seed = gpu_eval::GpuSuperCand { header: 16 | (19 << 8), ..Default::default() };
        for k in 0..16usize {
            // Valid 16-op chain of Add(0, 1) -> reg 4+k.
            seed.insts[k] = gpu_eval::GpuSuperInst { word0: 4 | (1 << 16), imm: 0 };
        }
        let mut vecs = GpuSuperVecs {
            ty: 3,
            bits: 64,
            n_vecs: 64,
            n_inputs: 4,
            mask: u64::MAX,
            ..Default::default()
        };
        for v in 0..64usize {
            vecs.inputs[v][0] = gpu_eval::GpuVal128 { lo: (v as u64).wrapping_mul(3) + 1, hi: 0 };
            vecs.inputs[v][1] = gpu_eval::GpuVal128 { lo: (v as u64).wrapping_mul(5) + 2, hi: 0 };
            vecs.expected[v] = gpu_eval::GpuVal128 {
                lo: vecs.inputs[v][0].lo.wrapping_add(vecs.inputs[v][1].lo),
                hi: 0,
            };
        }
        let p = GpuStokeParams {
            n_seeds: 1,
            n_cands: 12_000,
            max_ops: 16,
            n_trials: 4,
            target_max_words: 16,
            room: 48_000,
            ..Default::default()
        };
        let mut found = Found::new(&[seed], &vecs, &p);
        // Mark 12,000 Tier-0 hits whose first-16-vec check passed (tier=0, approx_words=1, mismatches=0, bit_err=0).
        let words: Vec<u32> = (0..12_000).map(|_| (1u32 << 31) | (1u32 << 21)).collect();
        found.take(&words);

        let max_cap = found.max_score_cap();
        let room = bound::room(Kernel::Score, max_cap);
        assert!(room < Found::MOST, "5-core GPU room ({room}) must be strictly smaller than Found::MOST ({})", Found::MOST);
        assert!(
            bound::check(Kernel::Score, max_cap, Found::MOST).is_err(),
            "old unchunked Found::MOST batch must exceed 5-core budget"
        );

        let limit = room.min(Found::MOST).max(1);
        let mut chunks = 0usize;
        let mut total_tried = 0usize;
        loop {
            let cands = found.next_bounded(limit);
            if cands.is_empty() {
                break;
            }
            chunks += 1;
            total_tried += cands.len();
            assert!(cands.len() <= limit, "chunk {} exceeded 5-core room {limit}", cands.len());
            let actual_cap = cands.iter().map(|c| bound::super_steps(c, &found.others).1).max().unwrap_or(0);
            assert!(
                bound::check(Kernel::Score, actual_cap, cands.len()).is_ok(),
                "chunk {chunks} ({} cands, cap {actual_cap}) must fit 5-core bound",
                cands.len()
            );
            // Simulate all-wrong 48-vec scores so `found` keeps draining across multiple chunks!
            let wrong = vec![GpuScore { bit_err: 4, vec_mismatches: 1 }; cands.len()];
            found.tried(&wrong);
        }
        assert!(chunks >= 3, "12,000 hits on 5-core GPU must split into >= 3 chunks (got {chunks})");
        assert!(total_tried > room, "must drain more candidates ({total_tried}) than one 5-core buffer ({room})");
    }
}
