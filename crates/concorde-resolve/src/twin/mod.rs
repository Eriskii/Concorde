//! The CPU twin of the body resolver (`res_body_count` and `res_body_paths` in `shaders/bodies.metal`, with every
//! helper they call from `scope.metal`, `paths.metal`, `lookup.metal` and `tables.metal`), written in kernel shape for GPU safety
//! rule 0: flat arrays, one "thread" per body, every loop counting its steps against the budgets in `consts::fuel` and
//! reporting through the same status words as the kernels. It reads the tables of a finished `resolve_headers` from
//! their (shared-storage) buffers, so the kernels and the twin see the same input, and it must give byte-identical
//! records (`concorde-front/tests/body_twin.rs`). `heads.rs` is the twin of the header pass (the records collect needs,
//! with a fraction of the walk; `concorde-front/tests/head_pass.rs`).
//!
//! Each thread also keeps a `Meter`: the most steps any single loop of each class took, and the steps of all its
//! loops together. Those maxima, over every body of the std graph, are where the budgets come from (`FORMAT.md`,
//! "Fuel").

#![allow(clippy::too_many_arguments)]

mod bodies;
mod heads;
mod item_path;
mod locals;
mod look;
pub(crate) mod paths;
mod scope;

use crate::input::ArenaView;
use crate::tables::Resolved;

pub use bodies::{Arena, body_count, body_paths};
pub use heads::{NOT_HEADER, head_count, head_paths};
pub use item_path::{resolve_block_value, resolve_item_path, resolve_item_value};
pub use look::Tab;
pub use paths::{PathOut, resolve_segs};

/// Loop classes (indices of `Meter::max`), one per budget in `consts::fuel`, and the binary searches (at most
/// `BIN_STEPS` each).
pub mod class {
    pub const UP: usize = 0;
    pub const KIDS: usize = 1;
    pub const WALK: usize = 2;
    pub const DEFS: usize = 3;
    pub const CONTS: usize = 4;
    pub const LOOK: usize = 5;
    pub const LOCALS: usize = 6;
    pub const BIN: usize = 7;
    pub const N: usize = 8;
    pub const NAMES: [&str; N] = ["up", "kids", "walk", "defs", "conts", "look", "locals", "bin"];
}

/// Step counts of one thread: the longest single loop of each class, and all steps together (`total`: what the
/// thread charges its fuel in time, `consts::cap`, but for the loops with a small constant bound).
#[derive(Clone, Copy, Debug, Default)]
pub struct Meter {
    pub max: [u32; class::N],
    pub total: u64,
    /// Steps of each class together.
    pub sum: [u64; class::N],
}

impl Meter {
    /// A loop of class `c` ended after `steps` steps.
    #[inline]
    pub fn note(&mut self, c: usize, steps: u32) {
        if steps > self.max[c] {
            self.max[c] = steps;
        }
        self.total += steps as u64;
        self.sum[c] += steps as u64;
    }

    pub fn merge(&mut self, o: &Meter) {
        for c in 0..class::N {
            self.max[c] = self.max[c].max(o.max[c]);
        }
        self.total = self.total.max(o.total);
    }
}

/// What the twin produced for a list of bodies, in the layout of the kernels' output.
#[derive(Clone, Debug, Default)]
pub struct TwinOut {
    /// `(node, res, flags | rest)` per path node, the records of body `t` at `off[t]..off[t + 1]`.
    pub recs: Vec<[u32; 3]>,
    pub off: Vec<u32>,
    /// `consts::bst` bits per body (the path pass), and those of the counting pass for all bodies together.
    pub status: Vec<u32>,
    pub count_status: u32,
    /// Per body: its meter (count pass and path pass together).
    pub meters: Vec<Meter>,
}

/// Runs the twin over `bodies` (arena nodes of body leaves) on `threads` threads, each body with the locals slice
/// the counting pass bounds.
pub fn resolve_bodies(r: &Resolved, arena: &Arena<'_>, bodies: &[u32], threads: usize) -> TwinOut {
    resolve_bodies_inner(r, arena, bodies, threads, true)
}

/// Like [`resolve_bodies`], omitting per-body [`Meter`] storage when the caller only needs the records and status.
/// Uses the single-pass fast path (`body_paths_single_pass`) with a worker-persistent 256-entry module [`ModCache`]
/// and largest-first (LPT) task scheduling, falling back per body to the exact two-pass twin on any fuel overflow or
/// missing owner so the output is 100% byte-identical to [`resolve_bodies`] and the GPU kernels.
pub fn resolve_bodies_no_meters(r: &Resolved, arena: &Arena<'_>, bodies: &[u32], threads: usize) -> TwinOut {
    run_bodies_fast(r, arena, bodies, threads)
}

fn resolve_bodies_inner(r: &Resolved, arena: &Arena<'_>, bodies: &[u32], threads: usize, keep_meters: bool) -> TwinOut {
    run(r, bodies, threads, keep_meters, |tab, d0, crates, b, locals, out, m, o| {
        let (cnt, nloc) = body_count(arena, b, m, o);
        bodies::body_paths_with(tab, arena, d0, crates, b, cnt, nloc as usize, locals, out, m)
    })
}

/// Worker-persistent scratch buffers for single-pass body and header resolution.
/// Allocated once on the heap per thread and reset in O(1) via epochs at the start of every pass, eliminating
/// ~100 KiB × N-thread stack memsets and per-body `BlockGlobs` / `locals` churn.
struct WorkerScratch {
    locals: Vec<[u32; 4]>,
    nc: scope::NameCache<{ scope::FAST_NAME_CACHE }>,
    mc: paths::ModCache,
    bg: scope::BlockGlobs,
}

impl WorkerScratch {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            locals: Vec::new(),
            nc: scope::NameCache::new(),
            mc: paths::ModCache::new(),
            bg: scope::BlockGlobs::new(),
        })
    }

    #[inline]
    fn reset_for_pass(&mut self) {
        self.nc.reset();
        self.mc.reset();
    }
}

thread_local! {
    static WORKER_SCRATCH: std::cell::RefCell<Option<Box<WorkerScratch>>> = const { std::cell::RefCell::new(None) };
}

fn with_worker_scratch<R>(f: impl FnOnce(&mut WorkerScratch) -> R) -> R {
    WORKER_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let scratch = guard.get_or_insert_with(WorkerScratch::new_boxed);
            scratch.reset_for_pass();
            f(scratch)
        } else {
            let mut scratch = WorkerScratch::new_boxed();
            f(&mut scratch)
        }
    })
}

/// Compact per-task output for single-pass resolution (`lens` and `status` are written directly into flat `0..nb`
/// buffers, eliminating `2 * n_tasks` small heap allocations and serial `status` copies).
#[derive(Default)]
struct FastBlockOut {
    recs: Vec<[u32; 3]>,
    count_status: u32,
}

/// Fast single-pass body resolver for [`resolve_bodies_no_meters`]: splits oversized bodies (`size >= LARGE_BODY`)
/// into dedicated 1-body tasks, packs consecutive small bodies into blocks of up to `BLOCK`, schedules tasks largest
/// total node count first (LPT) across `shared_pool()`, and reuses one thread-local [`WorkerScratch`] per worker.
fn run_bodies_fast(r: &Resolved, arena: &Arena<'_>, bodies: &[u32], threads: usize) -> TwinOut {
    const BLOCK: usize = 64;
    const LARGE_BODY: u32 = 512;
    let tab = Tab::of(r);
    let n_defs = r.n(crate::consts::slot::DEFS);
    let (d0, crates) = (&r.d0.as_slice()[..n_defs], r.crates.as_slice());
    let nb = bodies.len();
    let resolve_one = |b: u32, scratch: &mut WorkerScratch, out: &mut Vec<[u32; 3]>, count_status: &mut u32| -> u32 {
        if let Some(st) = bodies::body_paths_single_pass_with(
            &tab,
            arena,
            d0,
            crates,
            b,
            &mut scratch.locals,
            out,
            &mut scratch.nc,
            &mut scratch.mc,
            &mut scratch.bg,
        ) {
            return st;
        }
        let (mut m, mut o) = (Meter::default(), 0u32);
        let (cnt, nloc) = body_count(arena, b, &mut m, &mut o);
        let st = bodies::body_paths_with(
            &tab,
            arena,
            d0,
            crates,
            b,
            cnt,
            nloc as usize,
            &mut scratch.locals,
            out,
            &mut m,
        );
        if o & crate::consts::ovf::FUEL != 0 {
            *count_status |= crate::consts::bst::FUEL;
        }
        st
    };
    if threads <= 1 || nb <= BLOCK {
        let mut out = TwinOut {
            recs: Vec::new(),
            off: Vec::with_capacity(nb + 1),
            status: Vec::with_capacity(nb),
            count_status: 0,
            meters: Vec::new(),
        };
        with_worker_scratch(|scratch| {
            for &b in bodies {
                out.off.push(out.recs.len() as u32);
                let st = resolve_one(b, scratch, &mut out.recs, &mut out.count_status);
                out.status.push(st);
            }
        });
        out.off.push(out.recs.len() as u32);
        return out;
    }

    // Partition `bodies` into contiguous ranges `(lo, hi, weight)` in original order, isolating large bodies so they
    // start immediately on their own worker instead of straggling inside a 64-body tail block.
    let mut tasks: Vec<(usize, usize, u64)> = Vec::with_capacity(nb.div_ceil(BLOCK) + 16);
    let mut i = 0usize;
    while i < nb {
        let sz = arena.size(bodies[i]);
        if sz >= LARGE_BODY {
            tasks.push((i, i + 1, sz as u64));
            i += 1;
            continue;
        }
        let lo = i;
        let mut weight = 0u64;
        while i < nb && i - lo < BLOCK {
            let s = arena.size(bodies[i]);
            if s >= LARGE_BODY {
                break;
            }
            weight += s as u64;
            i += 1;
        }
        tasks.push((lo, i, weight));
    }
    let n_tasks = tasks.len();
    let mut order: Vec<usize> = (0..n_tasks).collect();
    order.sort_unstable_by(|&a, &b| tasks[b].2.cmp(&tasks[a].2).then_with(|| a.cmp(&b)));

    let mut blocks: Vec<FastBlockOut> = (0..n_tasks).map(|_| FastBlockOut::default()).collect();
    let mut lens: Vec<u32> = Vec::with_capacity(nb);
    let mut status: Vec<u32> = Vec::with_capacity(nb);
    let slot = SyncSlot(blocks.as_mut_ptr());
    let lens_raw = concorde_cpu::RawSlice::new(lens.as_mut_ptr(), nb);
    let status_raw = concorde_cpu::RawSlice::new(status.as_mut_ptr(), nb);
    let next = std::sync::atomic::AtomicUsize::new(0);
    concorde_cpu::shared_pool().run_claimed(&|_| {
        with_worker_scratch(|scratch| loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k >= n_tasks {
                break;
            }
            let ti = order[k];
            let (lo, hi, weight) = tasks[ti];
            let len = hi - lo;
            // ~1 record per 4 arena nodes (std: 387k recs / 1.46M body nodes): sizes both small blocks and huge
            // 1-body tasks in a single allocation without geometric realloc churn.
            let mut recs = Vec::with_capacity(((weight as usize) >> 2).max(len * 4));
            let mut count_status = 0u32;
            for (j, &b) in bodies[lo..hi].iter().enumerate() {
                let before = recs.len();
                let st = resolve_one(b, scratch, &mut recs, &mut count_status);
                // SAFETY: `tasks` partitions `0..nb` into disjoint ranges `[lo, hi)`, each claimed once.
                unsafe {
                    lens_raw.as_ptr().add(lo + j).write((recs.len() - before) as u32);
                    status_raw.as_ptr().add(lo + j).write(st);
                }
            }
            // SAFETY: `order` is a permutation of `0..n_tasks` and each `k` is claimed once via `fetch_add`.
            unsafe {
                slot.write(ti, FastBlockOut { recs, count_status });
            }
        });
    });
    // SAFETY: `tasks` covers every index in `0..nb` exactly once.
    unsafe {
        lens.set_len(nb);
        status.set_len(nb);
    }

    let mut off = Vec::with_capacity(nb + 1);
    let mut count_status = 0u32;
    let mut total_recs = 0usize;
    let mut blk_rec_off = Vec::with_capacity(n_tasks);
    for (ti, blk) in blocks.iter().enumerate() {
        blk_rec_off.push(total_recs);
        count_status |= blk.count_status;
        let (lo, hi, _) = tasks[ti];
        for &l in &lens[lo..hi] {
            off.push(total_recs as u32);
            total_recs += l as usize;
        }
    }
    off.push(total_recs as u32);
    drop(lens);

    let recs = flatten_fast_recs(&mut blocks, &blk_rec_off, total_recs);
    TwinOut { recs, off, status, count_status, meters: Vec::new() }
}

/// Runs the twin of the header pass (`res_head_count`, `res_head_paths`) over `bodies`; `flags` are the splice's node
/// flags (`NOT_HEADER`). The layout of the output is `resolve_bodies`'s.
pub fn resolve_heads(r: &Resolved, arena: &Arena<'_>, flags: &[u32], bodies: &[u32], threads: usize) -> TwinOut {
    resolve_heads_inner(r, arena, flags, bodies, threads, true)
}

/// Like [`resolve_heads`], omitting per-body [`Meter`] storage when the caller only needs the records and status.
/// Uses the single-pass fast path (`head_paths_single_pass_with`) with O(1) `NOT_HEADER` skipping, worker-persistent
/// [`WorkerScratch`], and largest-first (LPT) task scheduling, falling back per body to exact two-pass `head_count` +
/// `head_paths` on any fuel overflow or missing owner so output is 100% byte-identical to [`resolve_heads`] and GPU.
pub fn resolve_heads_no_meters(r: &Resolved, arena: &Arena<'_>, flags: &[u32], bodies: &[u32], threads: usize) -> TwinOut {
    run_heads_fast(r, arena, flags, bodies, threads)
}

fn run_heads_fast(r: &Resolved, arena: &Arena<'_>, flags: &[u32], bodies: &[u32], threads: usize) -> TwinOut {
    const BLOCK: usize = 64;
    const LARGE_BODY: u32 = 512;
    let tab = Tab::of(r);
    let n_defs = r.n(crate::consts::slot::DEFS);
    let (d0, crates) = (&r.d0.as_slice()[..n_defs], r.crates.as_slice());
    let nb = bodies.len();
    let resolve_one = |b: u32, scratch: &mut WorkerScratch, out: &mut Vec<[u32; 3]>, count_status: &mut u32| -> u32 {
        if let Some(st) = heads::head_paths_single_pass_with(
            &tab,
            arena,
            flags,
            d0,
            crates,
            b,
            out,
            &mut scratch.nc,
            &mut scratch.mc,
            &mut scratch.bg,
        ) {
            return st;
        }
        let (mut m, mut o) = (Meter::default(), 0u32);
        let cnt = head_count(arena, flags, b, &mut m, &mut o);
        let st = head_paths(&tab, arena, flags, d0, crates, b, cnt, out, &mut m);
        if o & crate::consts::ovf::FUEL != 0 {
            *count_status |= crate::consts::bst::FUEL;
        }
        st
    };
    let is_trivial_not_header = |b: u32| -> bool {
        let sz = arena.size(b);
        if sz <= 1 {
            return true;
        }
        let first = (b + 1) as usize;
        first < flags.len()
            && (flags[first] & heads::NOT_HEADER) != 0
            && arena.size(b + 1).saturating_add(1) >= sz
    };
    if threads <= 1 || nb <= BLOCK {
        let mut out = TwinOut {
            recs: Vec::new(),
            off: Vec::with_capacity(nb + 1),
            status: Vec::with_capacity(nb),
            count_status: 0,
            meters: Vec::new(),
        };
        with_worker_scratch(|scratch| {
            for &b in bodies {
                out.off.push(out.recs.len() as u32);
                let st = if is_trivial_not_header(b) {
                    0
                } else {
                    resolve_one(b, scratch, &mut out.recs, &mut out.count_status)
                };
                out.status.push(st);
            }
        });
        out.off.push(out.recs.len() as u32);
        return out;
    }

    let mut tasks: Vec<(usize, usize, u64)> = Vec::with_capacity(nb.div_ceil(BLOCK) + 16);
    let mut i = 0usize;
    while i < nb {
        let b = bodies[i];
        let sz = if is_trivial_not_header(b) { 1 } else { arena.size(b) };
        if sz >= LARGE_BODY {
            tasks.push((i, i + 1, sz as u64));
            i += 1;
            continue;
        }
        let lo = i;
        let mut weight = 0u64;
        while i < nb && i - lo < BLOCK {
            let bi = bodies[i];
            let s = if is_trivial_not_header(bi) { 1 } else { arena.size(bi) };
            if s >= LARGE_BODY {
                break;
            }
            weight += s as u64;
            i += 1;
        }
        tasks.push((lo, i, weight));
    }
    let n_tasks = tasks.len();
    let mut order: Vec<usize> = (0..n_tasks).collect();
    order.sort_unstable_by(|&a, &b| tasks[b].2.cmp(&tasks[a].2).then_with(|| a.cmp(&b)));

    let mut blocks: Vec<FastBlockOut> = (0..n_tasks).map(|_| FastBlockOut::default()).collect();
    let mut lens: Vec<u32> = Vec::with_capacity(nb);
    let mut status: Vec<u32> = Vec::with_capacity(nb);
    let slot = SyncSlot(blocks.as_mut_ptr());
    let lens_raw = concorde_cpu::RawSlice::new(lens.as_mut_ptr(), nb);
    let status_raw = concorde_cpu::RawSlice::new(status.as_mut_ptr(), nb);
    let next = std::sync::atomic::AtomicUsize::new(0);
    concorde_cpu::shared_pool().run_claimed(&|_| {
        with_worker_scratch(|scratch| loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k >= n_tasks {
                break;
            }
            let ti = order[k];
            let (lo, hi, _) = tasks[ti];
            let mut recs = Vec::new();
            let mut count_status = 0u32;
            for (j, &b) in bodies[lo..hi].iter().enumerate() {
                if is_trivial_not_header(b) {
                    // SAFETY: `tasks` partitions `0..nb` into disjoint ranges `[lo, hi)`, each claimed once.
                    unsafe {
                        lens_raw.as_ptr().add(lo + j).write(0);
                        status_raw.as_ptr().add(lo + j).write(0);
                    }
                    continue;
                }
                let before = recs.len();
                let st = resolve_one(b, scratch, &mut recs, &mut count_status);
                // SAFETY: `tasks` partitions `0..nb` into disjoint ranges `[lo, hi)`, each claimed once.
                unsafe {
                    lens_raw.as_ptr().add(lo + j).write((recs.len() - before) as u32);
                    status_raw.as_ptr().add(lo + j).write(st);
                }
            }
            // SAFETY: `order` is a permutation of `0..n_tasks` and each `k` is claimed once via `fetch_add`.
            unsafe {
                slot.write(ti, FastBlockOut { recs, count_status });
            }
        });
    });
    // SAFETY: `tasks` covers every index in `0..nb` exactly once.
    unsafe {
        lens.set_len(nb);
        status.set_len(nb);
    }

    let mut off = Vec::with_capacity(nb + 1);
    let mut count_status = 0u32;
    let mut total_recs = 0usize;
    let mut blk_rec_off = Vec::with_capacity(n_tasks);
    for (ti, blk) in blocks.iter().enumerate() {
        blk_rec_off.push(total_recs);
        count_status |= blk.count_status;
        let (lo, hi, _) = tasks[ti];
        for &l in &lens[lo..hi] {
            off.push(total_recs as u32);
            total_recs += l as usize;
        }
    }
    off.push(total_recs as u32);
    drop(lens);

    let recs = flatten_fast_recs(&mut blocks, &blk_rec_off, total_recs);
    TwinOut { recs, off, status, count_status, meters: Vec::new() }
}

/// Flattens per-block `[u32; 3]` record slices into one contiguous `Vec`, freeing each block immediately after
/// copying (in parallel across `shared_pool()` for multi-megabyte outputs `>= 262_144` records ≈ 3 MiB when not
/// running `is_beside()`).
fn flatten_fast_recs(blocks: &mut [FastBlockOut], blk_rec_off: &[usize], total_recs: usize) -> Vec<[u32; 3]> {
    let mut recs: Vec<[u32; 3]> = Vec::with_capacity(total_recs);
    if total_recs < 262_144 || blocks.len() <= 1 || concorde_cpu::is_beside() {
        for blk in blocks.iter_mut() {
            let v = std::mem::take(&mut blk.recs);
            recs.extend_from_slice(&v);
        }
        return recs;
    }
    let dst = concorde_cpu::RawSlice::new(recs.as_mut_ptr(), total_recs);
    let slot = SyncSlot(blocks.as_mut_ptr());
    concorde_cpu::shared_pool().for_each_claimed(blocks.len(), 0, |bi| {
        // SAFETY: `for_each_claimed` visits each `bi` in `0..blocks.len()` at most once; taking moves `blk.recs`
        // exclusively onto this worker so it is copied and freed in parallel.
        let v = unsafe { slot.take_recs(bi) };
        if !v.is_empty() {
            let lo = blk_rec_off[bi];
            // SAFETY: block `bi` exclusively owns `[lo, lo + v.len())` inside `recs`'s reserved capacity.
            unsafe { dst.slice_mut(lo, lo + v.len()).copy_from_slice(&v) };
        }
        drop(v);
    });
    // SAFETY: disjoint block ranges cover `0..total_recs`.
    unsafe { recs.set_len(total_recs) };
    recs
}

fn resolve_heads_inner(
    r: &Resolved,
    arena: &Arena<'_>,
    flags: &[u32],
    bodies: &[u32],
    threads: usize,
    keep_meters: bool,
) -> TwinOut {
    run(r, bodies, threads, keep_meters, |tab, d0, crates, b, _, out, m, o| {
        let cnt = head_count(arena, flags, b, m, o);
        head_paths(tab, arena, flags, d0, crates, b, cnt, out, m)
    })
}

/// One block's flat records (one `Vec` per block of bodies instead of one per body).
struct BlockOut {
    recs: Vec<[u32; 3]>,
    lens: Vec<u32>,
    status: Vec<u32>,
    count_status: u32,
    meters: Vec<Meter>,
}

struct SyncSlot<T>(*mut T);
// SAFETY: each worker writes strictly disjoint indices claimed once via `AtomicUsize::fetch_add`.
unsafe impl<T: Send> Sync for SyncSlot<T> {}
impl<T> SyncSlot<T> {
    #[inline]
    unsafe fn write(&self, i: usize, v: T) {
        // SAFETY: caller guarantees `i` is in bounds and exclusively owned by this worker.
        unsafe { *self.0.add(i) = v };
    }
}
impl SyncSlot<FastBlockOut> {
    #[inline]
    unsafe fn take_recs(&self, i: usize) -> Vec<[u32; 3]> {
        // SAFETY: caller guarantees `i` is in bounds and exclusively owned by this worker.
        unsafe { std::mem::take(&mut (*self.0.add(i)).recs) }
    }
}

/// `pass` (a body's counting and paths passes, appending its records into the block's flat `out`) over `bodies` on
/// `shared_pool()` when `threads > 1`, laid out as the kernels' output.
fn run(
    r: &Resolved,
    bodies: &[u32],
    threads: usize,
    keep_meters: bool,
    pass: impl Fn(&Tab, &[[u32; 4]], &[[u32; 4]], u32, &mut Vec<[u32; 4]>, &mut Vec<[u32; 3]>, &mut Meter, &mut u32) -> u32
    + Sync,
) -> TwinOut {
    const BLOCK: usize = 64;
    let tab = Tab::of(r);
    let n_defs = r.n(crate::consts::slot::DEFS);
    let (d0, crates) = (&r.d0.as_slice()[..n_defs], r.crates.as_slice());
    let nb = bodies.len();
    let n_blocks = nb.div_ceil(BLOCK);
    if threads <= 1 || n_blocks <= 1 {
        let mut out = TwinOut {
            recs: Vec::new(),
            off: Vec::with_capacity(nb + 1),
            status: Vec::with_capacity(nb),
            count_status: 0,
            meters: if keep_meters { Vec::with_capacity(nb) } else { Vec::new() },
        };
        let mut locals = Vec::new();
        for &b in bodies {
            let (mut m, mut o) = (Meter::default(), 0u32);
            out.off.push(out.recs.len() as u32);
            let st = pass(&tab, d0, crates, b, &mut locals, &mut out.recs, &mut m, &mut o);
            out.status.push(st);
            if o & crate::consts::ovf::FUEL != 0 {
                out.count_status |= crate::consts::bst::FUEL;
            }
            if keep_meters {
                out.meters.push(m);
            }
        }
        out.off.push(out.recs.len() as u32);
        return out;
    }

    let mut blocks: Vec<Option<BlockOut>> = (0..n_blocks).map(|_| None).collect();
    let slot = SyncSlot(blocks.as_mut_ptr());
    let next = std::sync::atomic::AtomicUsize::new(0);
    concorde_cpu::shared_pool().run_claimed(&|_| {
        let mut locals = Vec::new();
        loop {
            let bi = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if bi >= n_blocks {
                break;
            }
            let lo = bi * BLOCK;
            let hi = (lo + BLOCK).min(nb);
            let len = hi - lo;
            let mut recs = Vec::with_capacity(len * 8);
            let mut lens = Vec::with_capacity(len);
            let mut status = Vec::with_capacity(len);
            let mut meters = if keep_meters { Vec::with_capacity(len) } else { Vec::new() };
            let mut count_status = 0u32;
            for &b in &bodies[lo..hi] {
                let (mut m, mut o) = (Meter::default(), 0u32);
                let before = recs.len();
                let st = pass(&tab, d0, crates, b, &mut locals, &mut recs, &mut m, &mut o);
                lens.push((recs.len() - before) as u32);
                status.push(st);
                if o & crate::consts::ovf::FUEL != 0 {
                    count_status |= crate::consts::bst::FUEL;
                }
                if keep_meters {
                    meters.push(m);
                }
            }
            // SAFETY: `bi` is claimed once via `fetch_add` and in `0..n_blocks`.
            unsafe { slot.write(bi, Some(BlockOut { recs, lens, status, count_status, meters })) };
        }
    });

    let mut off = Vec::with_capacity(nb + 1);
    let mut status = Vec::with_capacity(nb);
    let mut meters = if keep_meters { Vec::with_capacity(nb) } else { Vec::new() };
    let mut count_status = 0u32;
    let mut total_recs = 0usize;
    for blk in &blocks {
        let blk = blk.as_ref().unwrap();
        count_status |= blk.count_status;
        for &l in &blk.lens {
            off.push(total_recs as u32);
            total_recs += l as usize;
        }
        status.extend_from_slice(&blk.status);
        if keep_meters {
            meters.extend_from_slice(&blk.meters);
        }
    }
    off.push(total_recs as u32);

    let mut recs: Vec<[u32; 3]> = Vec::with_capacity(total_recs);
    // Copy `blocks[bi].recs` into `recs` on this thread: `recs` is freshly mapped (~4-6 MB on std), so copying on
    // 18 pool threads simultaneously serializes on XNU's `vm_map` lock (2.8 ms sys time) and stalls concurrent side
    // jobs (`flatten ahead`), whereas one thread faults + copies linearly in ~0.4 ms with zero contention.
    for blk in &blocks {
        recs.extend_from_slice(&blk.as_ref().unwrap().recs);
    }
    TwinOut { recs, off, status, count_status, meters }
}

/// Twin of `res_body_merge`: the records of type paths and trait bounds replace the `IN_BODY` placeholders of the
/// header path table (`pnode` sorted, `pres`, `pflags`).
pub fn merge(head: &[u32], recs: &[[u32; 3]], pnode: &[u32], pres: &mut [u32], pflags: &mut [u32]) {
    use concorde_syntax::ast as k;
    let np = pnode.len();
    if np == 0 || recs.is_empty() {
        return;
    }
    let mut cur = 0usize;
    for r in recs {
        let node = r[0];
        let kd = head[node as usize] & 0xFFFF;
        if kd != k::TY_PATH as u32 && kd != k::TRAIT_BOUND as u32 {
            continue;
        }
        // `recs` is monotonic in `node` on normal body/header walks: gallop forward from `cur`, falling back to full
        // `partition_point` only if `node < pnode[cur]` (unsorted caller).
        let p = if cur < np && pnode[cur] == node {
            cur
        } else if cur < np && pnode[cur] < node {
            let mut step = 1usize;
            let mut lo = cur + 1;
            while lo + step < np && pnode[lo + step] < node {
                lo += step;
                step <<= 1;
            }
            let hi = (lo + step + 1).min(np);
            lo + pnode[lo..hi].partition_point(|&x| x < node)
        } else if cur == np && pnode[np - 1] < node {
            np
        } else {
            pnode.partition_point(|&x| x < node)
        };
        cur = p;
        if p < np && pnode[p] == node && pflags[p] & crate::consts::pf::IN_BODY != 0 {
            pres[p] = r[1];
            pflags[p] = r[2];
        }
    }
}

/// A view of the arena columns (and hygiene) for the twin.
pub fn arena<'a>(a: &'a ArenaView<'a>, hyg: Option<crate::input::Hygiene<'a>>) -> Arena<'a> {
    Arena {
        head: a.head.as_slice(),
        parent: a.parent.as_slice(),
        size: a.size.as_slice(),
        tok_lo: a.tok_lo.as_slice(),
        payload: a.payload.as_slice(),
        tok_ctx: hyg.map_or(&[][..], |h| h.tok_ctx.as_slice()),
        ctx_crate: hyg.map_or(&[][..], |h| h.ctx_crate.as_slice()),
        ctx_site: ctx_table(hyg, 1),
        ctx_strip: ctx_table(hyg, 2),
        ctx_def: ctx_table(hyg, 3),
    }
}

/// Table `k` of `ctx_crate` after the crates of the contexts (`Hygiene`), if it is there.
fn ctx_table<'a>(hyg: Option<crate::input::Hygiene<'a>>, k: usize) -> &'a [u32] {
    hyg.map_or(&[][..], |h| {
        let (n, s) = (h.n_ctx as usize, h.ctx_crate.as_slice());
        if n > 0 && s.len() >= (k + 1) * n { &s[k * n..(k + 1) * n] } else { &[][..] }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::{NONE, NS_TYPE, NS_VALUE, PUBLIC, dk, res};
    use concorde_syntax::ast as k;

    #[test]
    fn single_pass_with_mod_cache_matches_two_pass_bit_for_bit() {
        // Symbols: 100 = Foo (struct in mod 0), 101 = f1, 102 = f2, 103 = T (generic param of f2), 104 = x (local).
        const SYM_FOO: u32 = 100;
        const SYM_F1: u32 = 101;
        const SYM_F2: u32 = 102;
        const SYM_T: u32 = 103;
        const SYM_X: u32 = 104;

        // Arena layout:
        // 0: FILE (root, size 16)
        // 1: FN f1 (non-generic, size 7)
        //   2: FN_BODY (size 6)
        //     3: PAT_IDENT x (size 1)
        //     4: E_PATH -> PATH_SEG x (size 2)
        //       5: PATH_SEG x (size 1)
        //     6: TY_PATH -> PATH_SEG Foo (size 2)
        //       7: PATH_SEG Foo (size 1)
        // 8: FN f2<T> (generic, size 8)
        //   9: GENERICS (size 2)
        //     10: TYPE_PARAM T (size 1)
        //   11: FN_BODY (size 5)
        //     12: TY_PATH -> PATH_SEG Foo (size 2)  (hits ModCache populated by f1!)
        //       13: PATH_SEG Foo (size 1)
        //     14: TY_PATH -> PATH_SEG T (size 2)    (hits f2's generic param T, must not be shadowed by ModCache)
        //       15: PATH_SEG T (size 1)
        let head = vec![
            k::FILE as u32,
            k::FN as u32,
            k::FN_BODY as u32,
            k::PAT_IDENT as u32,
            k::E_PATH as u32,
            k::PATH_SEG as u32,
            k::TY_PATH as u32,
            k::PATH_SEG as u32,
            k::FN as u32,
            k::GENERICS as u32,
            k::TYPE_PARAM as u32,
            k::FN_BODY as u32,
            k::TY_PATH as u32,
            k::PATH_SEG as u32,
            k::TY_PATH as u32,
            k::PATH_SEG as u32,
        ];
        let parent = vec![NONE, 0, 1, 2, 2, 4, 2, 6, 0, 8, 9, 8, 11, 12, 11, 14];
        let size = vec![16, 7, 6, 1, 2, 1, 2, 1, 8, 2, 1, 5, 2, 1, 2, 1];
        let tok_lo = vec![0; 16];
        let payload = vec![
            0, SYM_F1, 0, SYM_X, 0, SYM_X, 0, SYM_FOO, SYM_F2, 0, SYM_T, 0, 0, SYM_FOO, 0, SYM_T,
        ];
        let arena = Arena {
            head: &head,
            parent: &parent,
            size: &size,
            tok_lo: &tok_lo,
            payload: &payload,
            tok_ctx: &[],
            ctx_crate: &[],
            ctx_site: &[],
            ctx_strip: &[],
            ctx_def: &[],
        };
        // Defs sorted by node:
        // d=0: mod root (node 0), d=1: fn f1 (node 1), d=2: fn f2 (node 8), d=3: TYPE_PARAM T (node 10), d=4: struct Foo (node 100)
        let d0 = vec![
            [0, dk::MOD, 0, NONE],
            [1, dk::FN, SYM_F1, 0],
            [8, dk::FN, SYM_F2, 0],
            [10, dk::TY_PARAM, SYM_T, 2],
            [100, dk::STRUCT, SYM_FOO, 0],
        ];
        let d1 = vec![
            [0, 0, 0, 0],
            [0, NONE, 0, 0],
            [0, NONE, 0, 0],
            [0, NONE, 0, 0],
            [0, NONE, 0, 0],
        ];
        let cinfo = vec![[0, NONE, dk::MOD, 0]];
        let sb = 16u32;
        let key_foo = ((NS_TYPE as u64) << sb) | SYM_FOO as u64;
        let key_t_mod = ((NS_TYPE as u64) << sb) | SYM_T as u64;
        let key_x_val = ((NS_VALUE as u64) << sb) | SYM_X as u64;
        let ekey = vec![key_foo, key_t_mod, key_x_val];
        let eval = vec![res::make(res::DEF, 4), res::make(res::DEF, 4), res::make(res::DEF, 1)];
        let evis = vec![PUBLIC, PUBLIC, PUBLIC];
        let seg_tab = vec![[0u32, ekey.len() as u32]];
        let gseg = vec![[0u32, 0u32]];
        let cprelude = vec![NONE];
        let croot = vec![0u32];
        let croot_def = vec![0u32];
        let wk_tab = vec![NONE; 32];
        let crates = vec![[0u32, 0, 0, 2]];
        let tab = Tab {
            d1: &d1,
            cinfo: &cinfo,
            ekey: &ekey,
            eval: &eval,
            evis: &evis,
            seg: &seg_tab,
            glob0: &[],
            gtarget: &[],
            gseg: &gseg,
            cprelude: &cprelude,
            croot: &croot,
            croot_def: &croot_def,
            ext_key: &[],
            ext_val: &[],
            wk: &wk_tab,
            dyn_ext: &[],
            dyn_n: 0,
            dyn_cap: 0,
            sb,
            n_ext: 0,
            prim_bloom: Tab::compute_prim_bloom(&wk_tab),
        };

        let mut nc = scope::NameCache::<{ scope::FAST_NAME_CACHE }>::new();
        let mut mc = paths::ModCache::new();
        let mut locals_fast = Vec::new();
        let mut locals_ref = Vec::new();
        for &body in &[2u32, 11u32, 2u32] {
            let mut out_fast = Vec::new();
            let st_fast = bodies::body_paths_single_pass(
                &tab,
                &arena,
                &d0,
                &crates,
                body,
                &mut locals_fast,
                &mut out_fast,
                &mut nc,
                &mut mc,
            )
            .expect("single pass succeeds on valid body");

            let (mut m, mut o) = (Meter::default(), 0u32);
            let (cnt, nloc) = body_count(&arena, body, &mut m, &mut o);
            let mut out_ref = Vec::new();
            let st_ref =
                bodies::body_paths_with(&tab, &arena, &d0, &crates, body, cnt, nloc as usize, &mut locals_ref, &mut out_ref, &mut m);

            assert_eq!(st_fast, st_ref, "status mismatch for body {body}");
            assert_eq!(out_fast, out_ref, "records mismatch for body {body}");
        }
    }

    #[test]
    fn block_glob_use_skips_private_item_for_later_public_glob() {
        // Exact `libc::macros::tests::c_enum_vis` shape: inside `fn f()`, `mod priv1` has private `X` (def 4) and
        // `mod priv2` has public `X` (def 6); `use priv1::*; use priv2::*; let _ = X;` must resolve `X` to def 6!
        const SYM_F: u32 = 100;
        const SYM_PRIV1: u32 = 101;
        const SYM_PRIV2: u32 = 102;
        const SYM_X: u32 = 103;
        const SYM_PUB1: u32 = 104;

        let head = vec![
            k::FILE as u32,
            k::FN as u32,
            k::FN_BODY as u32,
            k::E_BLOCK as u32,
            k::MOD as u32,
            k::MOD as u32,
            k::USE as u32,
            (k::USE_TREE as u32) | (k::F_GLOB << 16),
            k::PATH_SEG as u32,
            k::USE as u32,
            (k::USE_TREE as u32) | (k::F_GLOB << 16),
            k::PATH_SEG as u32,
            k::E_PATH as u32,
            k::PATH_SEG as u32,
            k::E_PATH as u32,
            k::PATH_SEG as u32,
        ];
        let parent = vec![NONE, 0, 1, 2, 3, 3, 3, 6, 7, 3, 9, 10, 3, 12, 3, 14];
        let size = vec![16, 15, 14, 13, 1, 1, 3, 2, 1, 3, 2, 1, 2, 1, 2, 1];
        let tok_lo = vec![0; 16];
        let payload = vec![
            0, SYM_F, 0, 0, SYM_PRIV1, SYM_PRIV2, 0, NONE, SYM_PRIV1, 0, NONE, SYM_PRIV2, 0, SYM_X, 0, SYM_PUB1,
        ];
        let arena = Arena {
            head: &head,
            parent: &parent,
            size: &size,
            tok_lo: &tok_lo,
            payload: &payload,
            tok_ctx: &[],
            ctx_crate: &[],
            ctx_site: &[],
            ctx_strip: &[],
            ctx_def: &[],
        };
        let d0 = vec![
            [0, dk::MOD, 0, NONE],
            [1, dk::FN, SYM_F, 0],
            [4, dk::MOD, SYM_PRIV1, 1],
            [5, dk::MOD, SYM_PRIV2, 1],
            [100, dk::CONST, SYM_X, 2],
            [101, dk::CONST, SYM_PUB1, 2],
            [102, dk::CONST, SYM_X, 3],
        ];
        let d1 = vec![
            [0, 0, 0, 0],
            [0, NONE, 0, 0],
            [0, 1, 0, 0],
            [0, 2, 0, 0],
            [1, NONE, 0, 0],
            [1, NONE, 0, 0],
            [2, NONE, 0, 0],
        ];
        let cinfo = vec![[0, NONE, dk::MOD, 0], [2, 0, dk::MOD, 0], [3, 0, dk::MOD, 0]];
        let sb = 16u32;
        let ent_key = |c: u32, ns: u32, name: u32| -> u64 {
            ((c as u64) << (sb + 2)) | ((ns as u64) << sb) | name as u64
        };
        let ekey = vec![
            ent_key(1, NS_VALUE, SYM_X),
            ent_key(1, NS_VALUE, SYM_PUB1),
            ent_key(2, NS_VALUE, SYM_X),
        ];
        let eval = vec![res::make(res::DEF, 4), res::make(res::DEF, 5), res::make(res::DEF, 6)];
        let evis = vec![1, PUBLIC, PUBLIC];
        let seg_tab = vec![[0u32, 0], [0, 2], [2, 3]];
        let gseg = vec![[0u32, 0]; 3];
        let cprelude = vec![NONE];
        let croot = vec![0u32];
        let croot_def = vec![0u32];
        let wk_tab = vec![NONE; 32];
        let crates = vec![[0u32, 0, 0, 2]];
        let tab = Tab {
            d1: &d1,
            cinfo: &cinfo,
            ekey: &ekey,
            eval: &eval,
            evis: &evis,
            seg: &seg_tab,
            glob0: &[],
            gtarget: &[],
            gseg: &gseg,
            cprelude: &cprelude,
            croot: &croot,
            croot_def: &croot_def,
            ext_key: &[],
            ext_val: &[],
            wk: &wk_tab,
            dyn_ext: &[],
            dyn_n: 0,
            dyn_cap: 0,
            sb,
            n_ext: 0,
            prim_bloom: Tab::compute_prim_bloom(&wk_tab),
        };

        let mut nc = scope::NameCache::<{ scope::FAST_NAME_CACHE }>::new();
        let mut mc = paths::ModCache::new();
        let mut locals = Vec::new();
        let mut out = Vec::new();
        let st = bodies::body_paths_single_pass(&tab, &arena, &d0, &crates, 2, &mut locals, &mut out, &mut nc, &mut mc)
            .expect("single pass succeeds");
        assert_eq!(st, 0);
        let x_res = out.iter().find(|p| p[0] == 12).expect("E_PATH X")[1];
        let pub1_res = out.iter().find(|p| p[0] == 14).expect("E_PATH PUB1")[1];
        assert_eq!(x_res, res::make(res::DEF, 6), "private priv1::X must be skipped in favor of pub priv2::X");
        assert_eq!(pub1_res, res::make(res::DEF, 5), "pub priv1::PUB1 must still be visible via priv1::*");
    }

    #[test]
    fn head_paths_single_pass_matches_two_pass_and_skips_not_header() {
        use crate::consts::{NONE, PUBLIC, dk, res};
        use concorde_syntax::ast as k;

        const NS_TYPE: u32 = 0;
        const SYM_F: u32 = 100;
        const SYM_T: u32 = 101;
        const SYM_INNER: u32 = 102;

        // 0: FILE -> 1: FN f -> 2: FN_BODY -> 3: E_BLOCK -> 4: FN inner -> 5: TY_PATH -> 6: PATH_SEG(T)
        // Plus 7: FN g -> 8: FN_BODY -> 9: E_BLOCK (NOT_HEADER)
        let head = vec![
            k::FILE as u32,
            k::FN as u32,
            k::FN_BODY as u32,
            k::E_BLOCK as u32,
            k::FN as u32,
            k::TY_PATH as u32,
            k::PATH_SEG as u32,
            k::FN as u32,
            k::FN_BODY as u32,
            k::E_BLOCK as u32,
        ];
        let parent = vec![NONE, 0, 1, 2, 3, 4, 5, 0, 7, 8];
        let size = vec![10, 6, 5, 4, 3, 2, 1, 3, 2, 1];
        let tok_lo = vec![0; 10];
        let payload = vec![0, SYM_F, 0, 0, SYM_INNER, 0, SYM_T, SYM_F, 0, 0];
        let flags = vec![0, 0, 0, 0, 0, 0, 0, 0, 0, NOT_HEADER];
        let arena = Arena {
            head: &head,
            parent: &parent,
            size: &size,
            tok_lo: &tok_lo,
            payload: &payload,
            tok_ctx: &[],
            ctx_crate: &[],
            ctx_site: &[],
            ctx_strip: &[],
            ctx_def: &[],
        };
        let d0 = vec![
            [0, dk::MOD, 0, NONE],
            [1, dk::FN, SYM_F, 0],
            [4, dk::FN, SYM_INNER, 1],
            [100, dk::STRUCT, SYM_T, 0],
        ];
        let d1 = vec![[0, 0, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0]];
        let cinfo = vec![[0, NONE, dk::MOD, 0]];
        let sb = 16u32;
        let ekey = vec![((NS_TYPE as u64) << sb) | SYM_T as u64];
        let eval = vec![res::make(res::DEF, 3)];
        let evis = vec![PUBLIC];
        let seg_tab = vec![[0u32, 1]];
        let gseg = vec![[0u32, 0]];
        let cprelude = vec![NONE];
        let croot = vec![0u32];
        let croot_def = vec![0u32];
        let wk_tab = vec![NONE; 32];
        let crates = vec![[0u32, 0, 0, 2]];
        let tab = Tab {
            d1: &d1,
            cinfo: &cinfo,
            ekey: &ekey,
            eval: &eval,
            evis: &evis,
            seg: &seg_tab,
            glob0: &[],
            gtarget: &[],
            gseg: &gseg,
            cprelude: &cprelude,
            croot: &croot,
            croot_def: &croot_def,
            ext_key: &[],
            ext_val: &[],
            wk: &wk_tab,
            dyn_ext: &[],
            dyn_n: 0,
            dyn_cap: 0,
            sb,
            n_ext: 0,
            prim_bloom: Tab::compute_prim_bloom(&wk_tab),
        };

        let mut nc = scope::NameCache::<{ scope::FAST_NAME_CACHE }>::new();
        let mut mc = paths::ModCache::new();
        for b in [2u32, 8u32] {
            let (mut m, mut o) = (Meter::default(), 0u32);
            let mut ref_out = Vec::new();
            let cnt = head_count(&arena, &flags, b, &mut m, &mut o);
            let ref_st = head_paths(&tab, &arena, &flags, &d0, &crates, b, cnt, &mut ref_out, &mut m);
            let mut fast_out = Vec::new();
            let fast_st =
                heads::head_paths_single_pass(&tab, &arena, &flags, &d0, &crates, b, &mut fast_out, &mut nc, &mut mc)
                    .expect("single-pass head_paths succeeds");
            assert_eq!(fast_st, ref_st, "status mismatch for body {b}");
            assert_eq!(fast_out, ref_out, "records mismatch for body {b}");
        }
    }

    #[test]
    fn wave118_look_in_fast_path_and_prim_bloom_match_reference_meters() {
        use crate::consts::wk;
        use look::{LK_ABSENT, LK_FOUND, LK_INDET};

        let mut wk_tab = vec![NONE; 32];
        for i in 0..19 {
            wk_tab[wk::PRIM0 + i] = 500 + (i as u32) * 37;
        }
        let sb = 16u32;
        let ent_key = |c: u32, ns: u32, name: u32| -> u64 {
            ((c as u64) << (sb + 2)) | ((ns as u64) << sb) | name as u64
        };
        // Containers: 0 (root, glob -> 1), 1 (child of 0, glob -> 2), 2 (child of 1, no globs).
        let cinfo = vec![[0, NONE, dk::MOD, 0], [1, 0, dk::MOD, 0], [2, 1, dk::MOD, 0]];
        let d1 = vec![[0, 0, 0, 0]; 8];
        // Entries:
        // c=0: sym 10 (explicit public), sym 11 (pending public)
        // c=1: sym 20 (explicit vis=1), sym 21 (explicit public)
        // c=2: sym 30 (explicit public)
        let ekey = vec![
            ent_key(0, NS_TYPE, 10),
            ent_key(0, NS_TYPE, 11),
            ent_key(1, NS_TYPE, 20),
            ent_key(1, NS_TYPE, 21),
            ent_key(2, NS_TYPE, 30),
        ];
        let eval = vec![
            res::make(res::DEF, 1),
            0, // pending
            res::make(res::DEF, 2),
            res::make(res::DEF, 3),
            res::make(res::DEF, 4),
        ];
        let evis = vec![PUBLIC, PUBLIC, 1, PUBLIC, PUBLIC];
        let seg_tab = vec![[0, 2], [2, 4], [4, 5]];
        let glob0 = vec![[0, PUBLIC, 0, 0], [1, PUBLIC, 0, 0]];
        let gtarget = vec![2, 3]; // target+1 -> c=1, c=2
        let gseg = vec![[0, 1], [1, 2], [2, 2]];
        let cprelude = vec![NONE];
        let croot = vec![0];
        let croot_def = vec![0];
        let tab = Tab {
            d1: &d1,
            cinfo: &cinfo,
            ekey: &ekey,
            eval: &eval,
            evis: &evis,
            seg: &seg_tab,
            glob0: &glob0,
            gtarget: &gtarget,
            gseg: &gseg,
            cprelude: &cprelude,
            croot: &croot,
            croot_def: &croot_def,
            ext_key: &[],
            ext_val: &[],
            wk: &wk_tab,
            dyn_ext: &[],
            dyn_n: 0,
            dyn_cap: 0,
            sb,
            n_ext: 0,
            prim_bloom: Tab::compute_prim_bloom(&wk_tab),
        };

        // 1. Primitive bloom filter: exact match for all 19 primitives, 0 for all others and NONE.
        for i in 0..19 {
            let sym = wk_tab[wk::PRIM0 + i];
            assert_eq!(tab.prim_of(sym), res::make(res::PRIM, i as u32));
        }
        assert_eq!(tab.prim_of(NONE), 0);
        for s in 0..2000u32 {
            if !wk_tab[wk::PRIM0..wk::PRIM0 + 19].contains(&s) {
                assert_eq!(tab.prim_of(s), 0, "false positive prim_of({s})");
            }
        }

        // 2. Visibility fast paths preserve exact Meter::CONTS.
        let (mut m, mut o) = (Meter::default(), 0u32);
        assert!(tab.vis_accessible(PUBLIC, 2, &mut o, &mut m));
        assert_eq!(m.sum[class::CONTS], 0);
        assert!(tab.vis_accessible(1, 1, &mut o, &mut m));
        assert_eq!(m.sum[class::CONTS], 1);
        assert!(tab.vis_ge(1, 1, &mut o, &mut m));
        assert_eq!(m.sum[class::CONTS], 2);
        assert!(tab.vis_accessible(1, 2, &mut o, &mut m));
        assert_eq!(m.sum[class::CONTS], 4);
        assert!(!tab.vis_accessible(2, 1, &mut o, &mut m));

        // 3. `look_in` explicit hit, zero-glob miss, pending, and 2-hop glob resolution + exact LOOK fuel.
        let none3 = [NONE; 3];
        let (mut m, mut o) = (Meter::default(), 0u32);
        let r = tab.look_in(0, NS_TYPE, 10, NONE, none3, 0, &mut o, &mut m);
        assert_eq!((r.status, r.res), (LK_FOUND, res::make(res::DEF, 1)));
        assert_eq!(m.sum[class::LOOK], 2); // 1 top + 1 explicit entry

        let (mut m, mut o) = (Meter::default(), 0u32);
        let r = tab.look_in(0, NS_TYPE, 11, NONE, none3, 0, &mut o, &mut m);
        assert_eq!(r.status, LK_INDET);
        assert_eq!(m.sum[class::LOOK], 2);

        let (mut m, mut o) = (Meter::default(), 0u32);
        let r = tab.look_in(2, NS_TYPE, 999, NONE, none3, 2, &mut o, &mut m);
        assert_eq!(r.status, LK_ABSENT);
        assert_eq!(m.sum[class::LOOK], 1); // zero-glob fast path

        let (mut m, mut o) = (Meter::default(), 0u32);
        let r = tab.look_in(0, NS_TYPE, 30, NONE, none3, 0, &mut o, &mut m);
        assert_eq!((r.status, r.res), (LK_FOUND, res::make(res::DEF, 4)));
        assert_eq!(o, 0);
        // 1 (sp=0 top) + 1 (glob 0->1) + 1 (sp=1 top) + 1 (glob 1->2) + 1 (sp=2 top) + 1 (entry 30) + 1 (sp=1 pop) + 1 (sp=0 pop) = 8
        assert_eq!(m.sum[class::LOOK], 8);
    }

    #[test]
    fn merge_gallop_matches_sorted_and_unsorted_records() {
        use crate::consts::pf;
        use concorde_syntax::ast as k;

        let mut head = vec![k::E_PATH as u32; 256];
        for i in (0..256).step_by(3) {
            head[i] = k::TY_PATH as u32;
        }
        for i in (1..256).step_by(5) {
            head[i] = k::TRAIT_BOUND as u32;
        }
        let pnode: Vec<u32> = (0..256u32).filter(|x| x % 2 == 0).collect();

        let ref_merge = |recs: &[[u32; 3]], pres: &mut [u32], pflags: &mut [u32]| {
            for r in recs {
                let kd = head[r[0] as usize] & 0xFFFF;
                if kd != k::TY_PATH as u32 && kd != k::TRAIT_BOUND as u32 {
                    continue;
                }
                let p = pnode.partition_point(|&x| x < r[0]);
                if p < pnode.len() && pnode[p] == r[0] && pflags[p] & pf::IN_BODY != 0 {
                    pres[p] = r[1];
                    pflags[p] = r[2];
                }
            }
        };

        let sorted_recs: Vec<[u32; 3]> = (0..256u32).map(|i| [i, 1000 + i, 7]).collect();
        let mut unsorted_recs = sorted_recs.clone();
        unsorted_recs.reverse();
        unsorted_recs.extend_from_slice(&[[0, 9999, 1], [255, 8888, 2], [42, 7777, 3]]);

        for recs in [&sorted_recs[..], &unsorted_recs[..]] {
            let mut pres_a = vec![0u32; pnode.len()];
            let mut pflags_a: Vec<u32> = (0..pnode.len()).map(|i| if i % 3 == 0 { 0 } else { pf::IN_BODY }).collect();
            let mut pres_b = pres_a.clone();
            let mut pflags_b = pflags_a.clone();

            ref_merge(recs, &mut pres_a, &mut pflags_a);
            merge(&head, recs, &pnode, &mut pres_b, &mut pflags_b);
            assert_eq!(pres_b, pres_a);
            assert_eq!(pflags_b, pflags_a);
        }
    }

    #[test]
    fn wave122_block_globs_and_name_cache_match_two_pass() {
        use crate::consts::{NONE, NS_TYPE, NS_VALUE, PUBLIC, dk, res};
        use concorde_syntax::ast as k;

        // Containers: 0 = root mod, 1 = EnumA, 2 = EnumB.
        // Defs: 0 = root mod, 1 = EnumA, 2 = EnumB, 3 = fn f, 4 = EnumA::V1, 5 = EnumA::V2,
        //       6 = EnumA::Dual (ty), 7 = EnumA::Dual (val), 8 = EnumB::V1, 9 = EnumB::V3.
        let sym_ea = 50u32;
        let sym_eb = 51u32;
        let sym_v1 = 100u32;
        let sym_v2 = 101u32;
        let sym_dual = 102u32;
        let sym_v3 = 103u32;
        let sb = 10u32;
        let ekey_of = |c: u32, ns: u32, name: u32| -> u64 { ((c as u64) << (sb + 2)) | ((ns as u64) << sb) | name as u64 };
        let ekey = vec![
            // c = 0 (root mod): EnumA, EnumB in NS_TYPE
            ekey_of(0, NS_TYPE, sym_ea),
            ekey_of(0, NS_TYPE, sym_eb),
            // c = 1 (EnumA): Dual in NS_TYPE; V1, V2, Dual in NS_VALUE
            ekey_of(1, NS_TYPE, sym_dual),
            ekey_of(1, NS_VALUE, sym_v1),
            ekey_of(1, NS_VALUE, sym_v2),
            ekey_of(1, NS_VALUE, sym_dual),
            // c = 2 (EnumB): V1, V3 in NS_VALUE
            ekey_of(2, NS_VALUE, sym_v1),
            ekey_of(2, NS_VALUE, sym_v3),
        ];
        let eval = vec![
            res::make(res::DEF, 1),
            res::make(res::DEF, 2),
            res::make(res::DEF, 6),
            res::make(res::DEF, 4),
            res::make(res::DEF, 5),
            res::make(res::DEF, 7),
            res::make(res::DEF, 8),
            res::make(res::DEF, 9),
        ];
        let evis = vec![PUBLIC; eval.len()];
        let seg = vec![[0, 2], [2, 6], [6, 8]];
        let gseg = vec![[0, 0]; 3];
        let cinfo = vec![[0, NONE, dk::MOD, 0], [1, 0, dk::ENUM, 0], [2, 0, dk::ENUM, 0]];
        let d1 = vec![
            [NONE, 0, 0, 0], // 0: root mod
            [0, 1, 0, 0],    // 1: EnumA -> cont 1
            [0, 2, 0, 0],    // 2: EnumB -> cont 2
            [0, NONE, 0, 0], // 3: fn f in mod 0
            [1, NONE, 0, 0],
            [1, NONE, 0, 0],
            [1, NONE, 0, 0],
            [1, NONE, 0, 0],
            [2, NONE, 0, 0],
            [2, NONE, 0, 0],
        ];
        let wk = vec![NONE; 32];
        let tab = Tab {
            d1: &d1,
            cinfo: &cinfo,
            ekey: &ekey,
            eval: &eval,
            evis: &evis,
            seg: &seg,
            glob0: &[],
            gtarget: &[],
            gseg: &gseg,
            cprelude: &[NONE],
            croot: &[0],
            croot_def: &[0],
            ext_key: &[],
            ext_val: &[],
            wk: &wk,
            dyn_ext: &[],
            dyn_n: 0,
            dyn_cap: 0,
            sb,
            n_ext: 0,
            prim_bloom: Tab::compute_prim_bloom(&wk),
        };

        // Build a synthetic AST arena for `fn f() { { use EnumA::*; V1; V2; Dual; Dual(ty); V3; V1; } { use EnumB::*; V1; V3; V2; } }`.
        let mut head = Vec::<u32>::new();
        let mut parent = Vec::<u32>::new();
        let mut size = Vec::<u32>::new();
        let mut payload = Vec::<u32>::new();
        let push = |h: &mut Vec<u32>, p: &mut Vec<u32>, s: &mut Vec<u32>, pl: &mut Vec<u32>, kd: u16, fl: u32, par: u32, pay: u32| -> u32 {
            let idx = h.len() as u32;
            h.push((fl << 16) | kd as u32);
            p.push(par);
            s.push(1);
            pl.push(pay);
            idx
        };
        let finish = |s: &mut Vec<u32>, idx: u32| {
            s[idx as usize] = (s.len() as u32) - idx;
        };
        let add_path = |h: &mut Vec<u32>, p: &mut Vec<u32>, s: &mut Vec<u32>, pl: &mut Vec<u32>, par: u32, kd: u16, sym: u32| {
            let pn = push(h, p, s, pl, kd, 0, par, 0);
            push(h, p, s, pl, k::PATH_SEG, 0, pn, sym);
            finish(s, pn);
        };
        let add_glob = |h: &mut Vec<u32>, p: &mut Vec<u32>, s: &mut Vec<u32>, pl: &mut Vec<u32>, par: u32, sym: u32| {
            let u = push(h, p, s, pl, k::USE, 0, par, 0);
            let ut = push(h, p, s, pl, k::USE_TREE, k::F_GLOB, u, NONE);
            push(h, p, s, pl, k::PATH_SEG, 0, ut, sym);
            finish(s, ut);
            finish(s, u);
        };

        let fn_node = push(&mut head, &mut parent, &mut size, &mut payload, k::FN, 0, NONE, 999);
        let body_node = push(&mut head, &mut parent, &mut size, &mut payload, k::FN_BODY, 0, fn_node, 0);
        // Sibling block 1: `use EnumA::*;`
        let b1 = push(&mut head, &mut parent, &mut size, &mut payload, k::E_BLOCK, 0, body_node, 0);
        add_glob(&mut head, &mut parent, &mut size, &mut payload, b1, sym_ea);
        add_path(&mut head, &mut parent, &mut size, &mut payload, b1, k::E_PATH, sym_v1);
        add_path(&mut head, &mut parent, &mut size, &mut payload, b1, k::E_PATH, sym_v2);
        add_path(&mut head, &mut parent, &mut size, &mut payload, b1, k::TY_PATH, sym_dual);
        add_path(&mut head, &mut parent, &mut size, &mut payload, b1, k::E_PATH, sym_dual);
        add_path(&mut head, &mut parent, &mut size, &mut payload, b1, k::E_PATH, sym_v3);
        add_path(&mut head, &mut parent, &mut size, &mut payload, b1, k::E_PATH, sym_v1);
        finish(&mut size, b1);
        // Sibling block 2 (reuses the same `blocks[0]` slot!): `use EnumB::*;`
        let b2 = push(&mut head, &mut parent, &mut size, &mut payload, k::E_BLOCK, 0, body_node, 0);
        add_glob(&mut head, &mut parent, &mut size, &mut payload, b2, sym_eb);
        add_path(&mut head, &mut parent, &mut size, &mut payload, b2, k::E_PATH, sym_v1);
        add_path(&mut head, &mut parent, &mut size, &mut payload, b2, k::E_PATH, sym_v3);
        add_path(&mut head, &mut parent, &mut size, &mut payload, b2, k::E_PATH, sym_v2);
        finish(&mut size, b2);
        finish(&mut size, body_node);
        finish(&mut size, fn_node);

        let tok_lo = vec![0u32; head.len()];
        let arena = Arena {
            head: &head,
            parent: &parent,
            size: &size,
            tok_lo: &tok_lo,
            payload: &payload,
            tok_ctx: &[],
            ctx_crate: &[],
            ctx_site: &[],
            ctx_strip: &[],
            ctx_def: &[],
        };
        let d0_sorted = vec![
            [fn_node, dk::FN, 999, NONE],
            [1000, dk::ENUM, sym_ea, NONE],
            [1001, dk::ENUM, sym_eb, NONE],
            [1002, dk::VARIANT, sym_v1, 1],
            [1003, dk::VARIANT, sym_v2, 1],
            [1004, dk::STRUCT, sym_dual, 1],
            [1005, dk::CONST, sym_dual, 1],
            [1006, dk::VARIANT, sym_v1, 2],
            [1007, dk::VARIANT, sym_v3, 2],
        ];
        let d1_sorted = vec![
            [0, NONE, 0, 0], // 0: fn f in mod 0
            [0, 1, 0, 0],    // 1: EnumA -> cont 1
            [0, 2, 0, 0],    // 2: EnumB -> cont 2
            [1, NONE, 0, 0], // 3: EnumA::V1
            [1, NONE, 0, 0], // 4: EnumA::V2
            [1, NONE, 0, 0], // 5: EnumA::Dual (ty)
            [1, NONE, 0, 0], // 6: EnumA::Dual (val)
            [2, NONE, 0, 0], // 7: EnumB::V1
            [2, NONE, 0, 0], // 8: EnumB::V3
        ];
        let eval_sorted = vec![
            res::make(res::DEF, 1),
            res::make(res::DEF, 2),
            res::make(res::DEF, 5),
            res::make(res::DEF, 3),
            res::make(res::DEF, 4),
            res::make(res::DEF, 6),
            res::make(res::DEF, 7),
            res::make(res::DEF, 8),
        ];
        let tab = Tab { d1: &d1_sorted, eval: &eval_sorted, ..tab };
        let crates = [[0, 0, 0, 0]];

        let (mut m_ref, mut o_ref) = (Meter::default(), 0u32);
        let (cnt, nloc) = body_count(&arena, body_node, &mut m_ref, &mut o_ref);
        let mut ref_recs = Vec::new();
        let mut ref_locals = Vec::new();
        let ref_st = bodies::body_paths_with(
            &tab,
            &arena,
            &d0_sorted,
            &crates,
            body_node,
            cnt,
            nloc as usize,
            &mut ref_locals,
            &mut ref_recs,
            &mut m_ref,
        );

        let mut fast_recs = Vec::new();
        let mut fast_locals = Vec::new();
        let mut nc = scope::NameCache::<{ scope::FAST_NAME_CACHE }>::new();
        let mut mc = paths::ModCache::new();
        let fast_st = bodies::body_paths_single_pass(
            &tab,
            &arena,
            &d0_sorted,
            &crates,
            body_node,
            &mut fast_locals,
            &mut fast_recs,
            &mut nc,
            &mut mc,
        )
        .expect("single-pass must succeed");

        assert_eq!(fast_st, ref_st);
        assert_eq!(fast_recs, ref_recs);
        // Spot-check key resolutions: b1 has EnumA::V1 (def 3), Dual(ty=5, val=6); b2 has EnumB::V1 (def 7), V3 (def 8).
        assert_eq!(fast_recs[1][1], res::make(res::DEF, 3)); // b1 V1 -> EnumA::V1
        assert_eq!(fast_recs[3][1], res::make(res::DEF, 5)); // b1 Dual (ty) -> EnumA::Dual (ty)
        assert_eq!(fast_recs[4][1], res::make(res::DEF, 6)); // b1 Dual (val) -> EnumA::Dual (val)
        assert_eq!(fast_recs[8][1], res::make(res::DEF, 7)); // b2 V1 -> EnumB::V1 (not stale EnumA::V1!)
        assert_eq!(fast_recs[9][1], res::make(res::DEF, 8)); // b2 V3 -> EnumB::V3
    }

    #[test]
    fn wave125_local_bloom_matches_two_pass_across_shadowing_or_pats_and_globals() {
        use crate::consts::{NONE, NS_VALUE, PUBLIC, dk, res};
        use concorde_syntax::ast as k;

        // Build a synthetic fn with:
        //  - 40 distinct local bindings (`let x0 = g0; ...; let x39 = g19;`)
        //  - an inner block that shadows `x0` and expires before a later use of `x0`
        //  - an or-pattern (`match x2 { p | p => p }`) sharing one binding node
        //  - 20 global value references (module-level fns never bound as locals, exercising bloom fast-reject)
        let mut head: Vec<u32> = Vec::new();
        let mut parent: Vec<u32> = Vec::new();
        let mut size: Vec<u32> = Vec::new();
        let mut payload: Vec<u32> = Vec::new();
        macro_rules! push {
            ($kind:expr, $flags:expr, $par:expr, $pay:expr) => {{
                let id = head.len() as u32;
                head.push(($kind as u32) | (($flags as u32) << 16));
                parent.push($par);
                size.push(1);
                payload.push($pay);
                id
            }};
        }

        let fn_node = push!(k::FN, k::F_HAS_BODY, NONE, 999);
        let body_node = push!(k::FN_BODY, 0, fn_node, 0);
        let blk_main = push!(k::E_BLOCK, 0, body_node, 0);

        let sym_local = |idx: u32| 100 + idx;
        let sym_global = |idx: u32| 500 + idx;

        // 40 `let x_i = g_i;` statements (each tests bloom miss on fresh `PAT_IDENT` + bloom miss on global `E_PATH`).
        let mut local_pats = Vec::new();
        for idx in 0..40u32 {
            let stmt = push!(k::STMT_LET, 0, blk_main, 0);
            let pat = push!(k::PAT_IDENT, 0, stmt, sym_local(idx));
            local_pats.push(pat);
            let e_path = push!(k::E_PATH, 0, stmt, 0);
            let _ = push!(k::PATH_SEG, 0, e_path, sym_global(idx % 20));
            size[e_path as usize] = 2;
            size[stmt as usize] = 4;
        }

        // Inner block shadowing `x0`, then referencing `x0` (must resolve to inner `pat_inner`).
        let blk_inner = push!(k::E_BLOCK, 0, blk_main, 0);
        let stmt_sh = push!(k::STMT_LET, 0, blk_inner, 0);
        let pat_inner = push!(k::PAT_IDENT, 0, stmt_sh, sym_local(0));
        let e_sh_init = push!(k::E_PATH, 0, stmt_sh, 0);
        let _ = push!(k::PATH_SEG, 0, e_sh_init, sym_local(1));
        size[e_sh_init as usize] = 2;
        size[stmt_sh as usize] = 4;
        let e_inner_use = push!(k::E_PATH, 0, blk_inner, 0);
        let _ = push!(k::PATH_SEG, 0, e_inner_use, sym_local(0));
        size[e_inner_use as usize] = 2;
        size[blk_inner as usize] = 1 + 4 + 2;

        // After inner block ends, `x0` must resolve back to outer `local_pats[0]` (expired inner local popped).
        let e_outer_use = push!(k::E_PATH, 0, blk_main, 0);
        let _ = push!(k::PATH_SEG, 0, e_outer_use, sym_local(0));
        size[e_outer_use as usize] = 2;

        // Match arm with or-pattern `p | p => p` (tests duplicate or-pattern binding check with bloom hit).
        let e_match = push!(k::E_MATCH, 0, blk_main, 0);
        let e_scrut = push!(k::E_PATH, 0, e_match, 0);
        let _ = push!(k::PATH_SEG, 0, e_scrut, sym_local(2));
        size[e_scrut as usize] = 2;
        let arm = push!(k::ARM, 0, e_match, 0);
        let pat_or = push!(k::PAT_OR, 0, arm, 0);
        let p_sym = 300u32;
        let pat_p1 = push!(k::PAT_IDENT, 0, pat_or, p_sym);
        let pat_p2 = push!(k::PAT_IDENT, 0, pat_or, p_sym);
        size[pat_or as usize] = 3;
        let e_arm_body = push!(k::E_PATH, 0, arm, 0);
        let _ = push!(k::PATH_SEG, 0, e_arm_body, p_sym);
        size[e_arm_body as usize] = 2;
        size[arm as usize] = 1 + 3 + 2;
        size[e_match as usize] = 1 + 2 + 6;

        let total_nodes = head.len() as u32;
        size[blk_main as usize] = total_nodes - blk_main;
        size[body_node as usize] = total_nodes - body_node;
        size[fn_node as usize] = total_nodes - fn_node;

        let tok_lo = vec![0u32; head.len()];
        let arena = Arena {
            head: &head,
            parent: &parent,
            size: &size,
            tok_lo: &tok_lo,
            payload: &payload,
            tok_ctx: &[],
            ctx_crate: &[],
            ctx_site: &[],
            ctx_strip: &[],
            ctx_def: &[],
        };

        // Module 0 defines 20 global fns `sym_global(0..20)`.
        let sb = 12u32;
        let ekey_of = |c: u32, ns: u32, name: u32| -> u64 { ((c as u64) << (sb + 2)) | ((ns as u64) << sb) | name as u64 };
        let mut d0 = vec![[fn_node, dk::FN, 999, NONE]];
        let mut d1 = vec![[0u32, NONE, 0, 0]];
        let mut ekey = Vec::new();
        let mut eval = Vec::new();
        for idx in 0..20u32 {
            let def_id = d0.len() as u32;
            d0.push([1000 + idx, dk::FN, sym_global(idx), NONE]);
            d1.push([0, NONE, 0, 0]);
            ekey.push(ekey_of(0, NS_VALUE, sym_global(idx)));
            eval.push(res::make(res::DEF, def_id));
        }
        let evis = vec![PUBLIC; eval.len()];
        let seg = vec![[0u32, ekey.len() as u32]];
        let gseg = vec![[0u32, 0]];
        let cinfo = vec![[0u32, NONE, dk::MOD, 0]];
        let wk = vec![NONE; crate::consts::N_WK];
        let crates = [[0u32, 0, 0, 0]];
        let tab = Tab {
            d1: &d1,
            cinfo: &cinfo,
            ekey: &ekey,
            eval: &eval,
            evis: &evis,
            seg: &seg,
            glob0: &[],
            gtarget: &[],
            gseg: &gseg,
            cprelude: &[NONE],
            croot: &[0],
            croot_def: &[0],
            ext_key: &[],
            ext_val: &[],
            wk: &wk,
            dyn_ext: &[],
            dyn_n: 0,
            dyn_cap: 0,
            sb,
            n_ext: 0,
            prim_bloom: Tab::compute_prim_bloom(&wk),
        };

        let (mut m_ref, mut o_ref) = (Meter::default(), 0u32);
        let (cnt, nloc) = body_count(&arena, body_node, &mut m_ref, &mut o_ref);
        let mut ref_recs = Vec::new();
        let mut ref_locals = Vec::new();
        let ref_st = bodies::body_paths_with(
            &tab, &arena, &d0, &crates, body_node, cnt, nloc as usize, &mut ref_locals, &mut ref_recs, &mut m_ref,
        );

        let mut fast_recs = Vec::new();
        let mut fast_locals = Vec::new();
        let mut nc = scope::NameCache::<{ scope::FAST_NAME_CACHE }>::new();
        let mut mc = paths::ModCache::new();
        let fast_st = bodies::body_paths_single_pass(
            &tab, &arena, &d0, &crates, body_node, &mut fast_locals, &mut fast_recs, &mut nc, &mut mc,
        )
        .expect("single-pass must succeed");

        assert_eq!(fast_st, ref_st);
        assert_eq!(fast_recs, ref_recs);
        // Verify inner shadow, outer restore after block exit, and or-pattern deduplication.
        let find_res = |node: u32| fast_recs.iter().find(|r| r[0] == node).expect("record present")[1];
        assert_eq!(find_res(e_inner_use), res::make(res::LOCAL, pat_inner));
        assert_eq!(find_res(e_outer_use), res::make(res::LOCAL, local_pats[0]));
        assert_eq!(find_res(pat_p1), res::make(res::LOCAL, pat_p1));
        assert_eq!(find_res(pat_p2), res::make(res::LOCAL, pat_p1));
        assert_eq!(find_res(e_arm_body), res::make(res::LOCAL, pat_p1));
    }

    #[test]
    fn wave138_single_pass_binding_and_local_fast_paths_bit_exact() {
        use crate::consts::{PUBLIC, dk};
        use concorde_lex::sym;
        use concorde_syntax::ast as k;

        let mut head = Vec::new();
        let mut parent = Vec::new();
        let mut size = Vec::new();
        let mut payload = Vec::new();
        macro_rules! push {
            ($kd:expr, $fl:expr, $par:expr, $pl:expr) => {{
                let id = head.len() as u32;
                head.push(($kd as u32) | (($fl as u32) << 16));
                parent.push($par);
                size.push(1);
                payload.push($pl);
                id
            }};
        }

        let sym_const = 200u32;
        let sym_struct = 201u32;
        let sym_mut = 300u32;
        let sym_ref = 301u32;
        let sym_sub = 302u32;
        let sym_field = 303u32;
        let sym_plain = 304u32;

        let file = push!(k::FILE, 0, NONE, NONE);
        let fn_node = push!(k::FN, k::F_HAS_BODY, file, 100);
        let body_node = push!(k::FN_BODY, 0, fn_node, NONE);
        let blk = push!(k::E_BLOCK, 0, body_node, NONE);

        // 1. `let mut m = C;` (`!pbc` PAT_IDENT with `F_PAT_MUT` + single-seg global E_PATH)
        let s1 = push!(k::STMT_LET, 0, blk, NONE);
        let pat_mut = push!(k::PAT_IDENT, k::F_PAT_MUT, s1, sym_mut);
        let e_c1 = push!(k::E_PATH, 0, s1, 0);
        let _ = push!(k::PATH_SEG, 0, e_c1, sym_const);
        size[e_c1 as usize] = head.len() as u32 - e_c1;
        size[s1 as usize] = head.len() as u32 - s1;

        // 2. `let ref r = m;` (`!pbc` PAT_IDENT with `F_PAT_REF` + single-seg local E_PATH hit)
        let s2 = push!(k::STMT_LET, 0, blk, NONE);
        let pat_ref = push!(k::PAT_IDENT, k::F_PAT_REF, s2, sym_ref);
        let e_m_use = push!(k::E_PATH, 0, s2, 0);
        let _ = push!(k::PATH_SEG, 0, e_m_use, sym_mut);
        size[e_m_use as usize] = head.len() as u32 - e_m_use;
        size[s2 as usize] = head.len() as u32 - s2;

        // 3. `let sub @ _ = r;` (`!pbc` PAT_IDENT with `F_HAS_SUB` + `_` PAT_IDENT)
        let s3 = push!(k::STMT_LET, 0, blk, NONE);
        let pat_sub = push!(k::PAT_IDENT, k::F_HAS_SUB, s3, sym_sub);
        let pat_under = push!(k::PAT_IDENT, k::F_PAT_MUT, s3, sym::UNDERSCORE);
        let e_r_use = push!(k::E_PATH, 0, s3, 0);
        let _ = push!(k::PATH_SEG, 0, e_r_use, sym_ref);
        size[e_r_use as usize] = head.len() as u32 - e_r_use;
        size[s3 as usize] = head.len() as u32 - s3;

        // 4. `let S { f, _ } = sub;` (PAT_STRUCT + shorthand PAT_FIELD + non-shorthand PAT_FIELD + TY_PATH)
        let s4 = push!(k::STMT_LET, 0, blk, NONE);
        let pat_st = push!(k::PAT_STRUCT, 0, s4, NONE);
        let pat_st_path = push!(k::PAT_PATH, 0, pat_st, 0);
        let _ = push!(k::PATH_SEG, 0, pat_st_path, sym_struct);
        size[pat_st_path as usize] = head.len() as u32 - pat_st_path;
        let pat_fld_sh = push!(k::PAT_FIELD, k::F_SHORTHAND, pat_st, sym_field);
        let pat_fld_under = push!(k::PAT_FIELD, k::F_SHORTHAND, pat_st, sym::UNDERSCORE);
        let _pat_fld_non_sh = push!(k::PAT_FIELD, 0, pat_st, sym_plain);
        size[pat_st as usize] = head.len() as u32 - pat_st;
        let ty_ann = push!(k::TY_PATH, 0, s4, 0);
        let _ = push!(k::PATH_SEG, 0, ty_ann, sym_struct);
        size[ty_ann as usize] = head.len() as u32 - ty_ann;
        size[s4 as usize] = head.len() as u32 - s4;

        // 5. `let C = f;` (plain `pbc` PAT_IDENT matching module const `sym_const` — MUST stay DEF, not LOCAL!)
        let s5 = push!(k::STMT_LET, 0, blk, NONE);
        let pat_const = push!(k::PAT_IDENT, 0, s5, sym_const);
        let e_f_use = push!(k::E_PATH, 0, s5, 0);
        let _ = push!(k::PATH_SEG, 0, e_f_use, sym_field);
        size[e_f_use as usize] = head.len() as u32 - e_f_use;
        size[s5 as usize] = head.len() as u32 - s5;

        // 6. `S { f, ..m }` (E_STRUCT first child E_PATH => NS_TYPE, E_FIELD_INIT shorthand, base E_PATH => NS_VALUE)
        let e_st = push!(k::E_STRUCT, 0, blk, NONE);
        let e_st_ty = push!(k::E_PATH, 0, e_st, 0);
        let _ = push!(k::PATH_SEG, 0, e_st_ty, sym_struct);
        size[e_st_ty as usize] = head.len() as u32 - e_st_ty;
        let e_fi = push!(k::E_FIELD_INIT, k::F_FI_SHORTHAND, e_st, sym_field);
        let e_st_base = push!(k::E_PATH, 0, e_st, 0);
        let _ = push!(k::PATH_SEG, 0, e_st_base, sym_mut);
        size[e_st_base as usize] = head.len() as u32 - e_st_base;
        size[e_st as usize] = head.len() as u32 - e_st;

        size[blk as usize] = head.len() as u32 - blk;
        size[body_node as usize] = head.len() as u32 - body_node;
        size[fn_node as usize] = head.len() as u32 - fn_node;
        size[file as usize] = head.len() as u32 - file;

        let tok_lo = vec![0u32; head.len()];
        let arena = Arena {
            head: &head,
            parent: &parent,
            size: &size,
            tok_lo: &tok_lo,
            payload: &payload,
            tok_ctx: &[],
            ctx_crate: &[],
            ctx_site: &[],
            ctx_strip: &[],
            ctx_def: &[],
        };

        let d0 = vec![
            [file, dk::MOD, NONE, NONE],
            [fn_node, dk::FN, 100, 0],
            [1000, dk::CONST, sym_const, 0],
            [1001, dk::STRUCT, sym_struct, 0],
        ];
        let d1 = vec![
            [NONE, 0, 0, 0],
            [0, NONE, 0, 0],
            [0, NONE, 0, 0],
            [0, NONE, 0, 0],
        ];
        let sb = 10u32;
        let ent = |ns: u32, name: u32| (ns as u64) << sb | name as u64;
        let mut entries = vec![
            (ent(NS_TYPE, sym_struct), res::make(res::DEF, 3)),
            (ent(NS_VALUE, sym_const), res::make(res::DEF, 2)),
        ];
        entries.sort_by_key(|&(k, _)| k);
        let ekey: Vec<u64> = entries.iter().map(|&(k, _)| k).collect();
        let eval: Vec<u32> = entries.iter().map(|&(_, v)| v).collect();
        let evis = vec![PUBLIC; eval.len()];
        let seg = vec![[0u32, ekey.len() as u32]];
        let gseg = vec![[0u32, 0]];
        let cinfo = vec![[0u32, NONE, dk::MOD, 0]];
        let wk = vec![NONE; crate::consts::N_WK];
        let crates = [[0u32, 0, 0, 0]];
        let tab = Tab {
            d1: &d1,
            cinfo: &cinfo,
            ekey: &ekey,
            eval: &eval,
            evis: &evis,
            seg: &seg,
            glob0: &[],
            gtarget: &[],
            gseg: &gseg,
            cprelude: &[NONE],
            croot: &[0],
            croot_def: &[0],
            ext_key: &[],
            ext_val: &[],
            wk: &wk,
            dyn_ext: &[],
            dyn_n: 0,
            dyn_cap: 0,
            sb,
            n_ext: 0,
            prim_bloom: Tab::compute_prim_bloom(&wk),
        };

        let (mut m_ref, mut o_ref) = (Meter::default(), 0u32);
        let (cnt, nloc) = body_count(&arena, body_node, &mut m_ref, &mut o_ref);
        let mut ref_recs = Vec::new();
        let mut ref_locals = Vec::new();
        let ref_st = bodies::body_paths_with(
            &tab, &arena, &d0, &crates, body_node, cnt, nloc as usize, &mut ref_locals, &mut ref_recs, &mut m_ref,
        );

        let mut fast_recs = Vec::new();
        let mut fast_locals = Vec::new();
        let mut nc = scope::NameCache::<{ scope::FAST_NAME_CACHE }>::new();
        let mut mc = paths::ModCache::new();
        let fast_st = bodies::body_paths_single_pass(
            &tab, &arena, &d0, &crates, body_node, &mut fast_locals, &mut fast_recs, &mut nc, &mut mc,
        )
        .expect("single-pass must succeed");

        assert_eq!(fast_st, ref_st);
        assert_eq!(fast_recs, ref_recs);
        let find_res = |node: u32| fast_recs.iter().find(|r| r[0] == node).expect("record present")[1];
        assert_eq!(find_res(pat_mut), res::make(res::LOCAL, pat_mut));
        assert_eq!(find_res(pat_ref), res::make(res::LOCAL, pat_ref));
        assert_eq!(find_res(pat_sub), res::make(res::LOCAL, pat_sub));
        assert_eq!(find_res(pat_under), res::make(res::ERR, 0));
        assert_eq!(find_res(pat_fld_sh), res::make(res::LOCAL, pat_fld_sh));
        assert_eq!(find_res(pat_fld_under), res::make(res::ERR, 0));
        assert_eq!(find_res(pat_const), res::make(res::DEF, 2));
        assert_eq!(find_res(e_m_use), res::make(res::LOCAL, pat_mut));
        assert_eq!(find_res(e_r_use), res::make(res::LOCAL, pat_ref));
        assert_eq!(find_res(e_f_use), res::make(res::LOCAL, pat_fld_sh));
        assert_eq!(find_res(ty_ann), res::make(res::DEF, 3));
        assert_eq!(find_res(e_st_ty), res::make(res::DEF, 3));
        assert_eq!(find_res(e_fi), res::make(res::LOCAL, pat_fld_sh));
        assert_eq!(find_res(e_st_base), res::make(res::LOCAL, pat_mut));
    }

    #[test]
    fn wave143_mod_cache_epoch_reset_and_worker_scratch_isolation() {
        // Verifies `ModCache::reset()` invalidates prior-pass entries in O(1) across `with_worker_scratch`
        // invocations so cached module lookups never leak across distinct `Resolved` tables.
        let mut head = Vec::new();
        let mut parent = Vec::new();
        let mut size = Vec::new();
        let mut tok_lo = Vec::new();
        let mut payload = Vec::new();
        let mut push = |kind: u16, flags: u32, par: u32, sz: u32, pay: u32| -> u32 {
            let idx = head.len() as u32;
            head.push((kind as u32) | (flags << 16));
            parent.push(par);
            size.push(sz);
            tok_lo.push(0);
            payload.push(pay);
            idx
        };
        const SYM_FOO: u32 = 500;
        const SYM_F: u32 = 501;
        let file = push(k::FILE, 0, NONE, 5, 0);
        let fn_f = push(k::FN, 0, file, 4, SYM_F);
        let body = push(k::FN_BODY, 0, fn_f, 3, 0);
        let ty_path = push(k::TY_PATH, 0, body, 2, 0);
        let _seg = push(k::PATH_SEG, 0, ty_path, 1, SYM_FOO);

        let arena = Arena {
            head: &head,
            parent: &parent,
            size: &size,
            tok_lo: &tok_lo,
            payload: &payload,
            tok_ctx: &[],
            ctx_crate: &[],
            ctx_site: &[],
            ctx_def: &[],
            ctx_strip: &[],
        };
        let d0 = [
            [file, dk::MOD, 0, NONE],
            [fn_f, dk::FN, SYM_F, 0],
            [10, dk::STRUCT, SYM_FOO, 0],
            [11, dk::STRUCT, SYM_FOO, 0],
        ];
        let d1 = [[NONE, 0, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0]];
        let cinfo = [[0, NONE, dk::MOD, 0]];
        let sb = 16u32;
        let ekey = [(0u64 << (sb + 2)) | ((NS_TYPE as u64) << sb) | (SYM_FOO as u64)];
        let evis = [PUBLIC];
        let seg_tbl = [[0u32, 1]];
        let gseg = [[0u32, 0]];
        let cprelude = [NONE];
        let croot = [0u32];
        let croot_def = [0u32];
        let wk_tbl = [NONE; 32];
        let crates = [[0, 0, 0, 2]];
        let eval_pass1 = [res::make(res::DEF, 2)];
        let eval_pass2 = [res::make(res::DEF, 3)];
        let tab1 = Tab {
            d1: &d1,
            cinfo: &cinfo,
            ekey: &ekey,
            eval: &eval_pass1,
            evis: &evis,
            seg: &seg_tbl,
            glob0: &[],
            gtarget: &[],
            gseg: &gseg,
            cprelude: &cprelude,
            croot: &croot,
            croot_def: &croot_def,
            ext_key: &[],
            ext_val: &[],
            wk: &wk_tbl,
            dyn_ext: &[],
            dyn_n: 0,
            dyn_cap: 0,
            sb,
            n_ext: 0,
            prim_bloom: 0,
        };
        let tab2 = Tab { eval: &eval_pass2, ..tab1 };
        let r1 = with_worker_scratch(|scratch| {
            let mut out = Vec::new();
            bodies::body_paths_single_pass_with(
                &tab1,
                &arena,
                &d0,
                &crates,
                body,
                &mut scratch.locals,
                &mut out,
                &mut scratch.nc,
                &mut scratch.mc,
                &mut scratch.bg,
            )
            .expect("pass 1");
            out[0][1]
        });
        let r2 = with_worker_scratch(|scratch| {
            let mut out = Vec::new();
            bodies::body_paths_single_pass_with(
                &tab2,
                &arena,
                &d0,
                &crates,
                body,
                &mut scratch.locals,
                &mut out,
                &mut scratch.nc,
                &mut scratch.mc,
                &mut scratch.bg,
            )
            .expect("pass 2");
            out[0][1]
        });
        assert_eq!(r1, res::make(res::DEF, 2));
        assert_eq!(r2, res::make(res::DEF, 3), "O(1) ModCache epoch reset must prevent cross-pass leakage");
    }
}
