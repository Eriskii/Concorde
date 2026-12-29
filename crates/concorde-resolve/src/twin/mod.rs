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

    const EMPTY_WK: [u32; 32] = [NONE; 32];

    fn make_arena<'a>(
        head: &'a [u32],
        parent: &'a [u32],
        size: &'a [u32],
        tok_lo: &'a [u32],
        payload: &'a [u32],
    ) -> Arena<'a> {
        Arena {
            head,
            parent,
            size,
            tok_lo,
            payload,
            tok_ctx: &[],
            ctx_crate: &[],
            ctx_site: &[],
            ctx_strip: &[],
            ctx_def: &[],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_tab<'a>(
        d1: &'a [[u32; 4]],
        cinfo: &'a [[u32; 4]],
        ekey: &'a [u64],
        eval: &'a [u32],
        evis: &'a [u32],
        seg: &'a [[u32; 2]],
        gseg: &'a [[u32; 2]],
        sb: u32,
    ) -> Tab<'a> {
        Tab {
            d1,
            cinfo,
            ekey,
            eval,
            evis,
            seg,
            glob0: &[],
            gtarget: &[],
            gseg,
            cprelude: &[NONE],
            croot: &[0],
            croot_def: &[0],
            ext_key: &[],
            ext_val: &[],
            wk: &EMPTY_WK,
            dyn_ext: &[],
            dyn_n: 0,
            dyn_cap: 0,
            sb,
            n_ext: 0,
            prim_bloom: 0,
        }
    }

    fn ent_key(sb: u32, c: u32, ns: u32, name: u32) -> u64 {
        ((c as u64) << (sb + 2)) | ((ns as u64) << sb) | name as u64
    }

    #[derive(Default)]
    struct TestAst {
        head: Vec<u32>,
        parent: Vec<u32>,
        size: Vec<u32>,
        tok_lo: Vec<u32>,
        payload: Vec<u32>,
    }

    impl TestAst {
        fn push(&mut self, kd: u16, fl: u32, par: u32, pay: u32) -> u32 {
            let id = self.head.len() as u32;
            self.head.push((kd as u32) | (fl << 16));
            self.parent.push(par);
            self.size.push(1);
            self.tok_lo.push(0);
            self.payload.push(pay);
            id
        }
        fn finish(&mut self, idx: u32) {
            self.size[idx as usize] = self.head.len() as u32 - idx;
        }
        fn add_path(&mut self, par: u32, kd: u16, sym: u32) -> u32 {
            let pn = self.push(kd, 0, par, 0);
            self.push(k::PATH_SEG, 0, pn, sym);
            self.finish(pn);
            pn
        }
        fn add_glob(&mut self, par: u32, sym: u32) {
            let u = self.push(k::USE, 0, par, 0);
            let ut = self.push(k::USE_TREE, k::F_GLOB, u, NONE);
            self.push(k::PATH_SEG, 0, ut, sym);
            self.finish(ut);
            self.finish(u);
        }
        fn arena(&self) -> Arena<'_> {
            make_arena(&self.head, &self.parent, &self.size, &self.tok_lo, &self.payload)
        }
    }

    fn run_and_compare_body(
        tab: &Tab<'_>,
        arena: &Arena<'_>,
        d0: &[[u32; 4]],
        crates: &[[u32; 4]],
        body: u32,
    ) -> Vec<[u32; 3]> {
        let (mut m_ref, mut o_ref) = (Meter::default(), 0u32);
        let (cnt, nloc) = body_count(arena, body, &mut m_ref, &mut o_ref);
        let (mut ref_recs, mut ref_locals) = (Vec::new(), Vec::new());
        let ref_st = bodies::body_paths_with(
            tab,
            arena,
            d0,
            crates,
            body,
            cnt,
            nloc as usize,
            &mut ref_locals,
            &mut ref_recs,
            &mut m_ref,
        );
        let (mut fast_recs, mut fast_locals) = (Vec::new(), Vec::new());
        let (mut nc, mut mc) = (scope::NameCache::<{ scope::FAST_NAME_CACHE }>::new(), paths::ModCache::new());
        let fast_st = bodies::body_paths_single_pass(
            tab,
            arena,
            d0,
            crates,
            body,
            &mut fast_locals,
            &mut fast_recs,
            &mut nc,
            &mut mc,
        )
        .expect("single-pass must succeed");
        assert_eq!(fast_st, ref_st);
        assert_eq!(fast_recs, ref_recs);
        fast_recs
    }

    #[test]
    fn single_pass_with_mod_cache_matches_two_pass_bit_for_bit() {
        const SYM_FOO: u32 = 100;
        const SYM_F1: u32 = 101;
        const SYM_F2: u32 = 102;
        const SYM_T: u32 = 103;
        const SYM_X: u32 = 104;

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
        let payload = vec![0, SYM_F1, 0, SYM_X, 0, SYM_X, 0, SYM_FOO, SYM_F2, 0, SYM_T, 0, 0, SYM_FOO, 0, SYM_T];
        let arena = make_arena(&head, &parent, &size, &tok_lo, &payload);
        let d0 = vec![
            [0, dk::MOD, 0, NONE],
            [1, dk::FN, SYM_F1, 0],
            [8, dk::FN, SYM_F2, 0],
            [10, dk::TY_PARAM, SYM_T, 2],
            [100, dk::STRUCT, SYM_FOO, 0],
        ];
        let d1 = vec![[0, 0, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0]];
        let cinfo = vec![[0, NONE, dk::MOD, 0]];
        let sb = 16u32;
        let ekey =
            vec![ent_key(sb, 0, NS_TYPE, SYM_FOO), ent_key(sb, 0, NS_TYPE, SYM_T), ent_key(sb, 0, NS_VALUE, SYM_X)];
        let eval = vec![res::make(res::DEF, 4), res::make(res::DEF, 4), res::make(res::DEF, 1)];
        let evis = vec![PUBLIC, PUBLIC, PUBLIC];
        let seg_tab = vec![[0u32, ekey.len() as u32]];
        let gseg = vec![[0u32, 0u32]];
        let crates = vec![[0u32, 0, 0, 2]];
        let tab = make_tab(&d1, &cinfo, &ekey, &eval, &evis, &seg_tab, &gseg, sb);

        let (mut nc, mut mc) = (scope::NameCache::<{ scope::FAST_NAME_CACHE }>::new(), paths::ModCache::new());
        let (mut locals_fast, mut locals_ref) = (Vec::new(), Vec::new());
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
            let st_ref = bodies::body_paths_with(
                &tab,
                &arena,
                &d0,
                &crates,
                body,
                cnt,
                nloc as usize,
                &mut locals_ref,
                &mut out_ref,
                &mut m,
            );
            assert_eq!(st_fast, st_ref, "status mismatch for body {body}");
            assert_eq!(out_fast, out_ref, "records mismatch for body {body}");
        }
    }

    #[test]
    fn block_glob_use_skips_private_item_for_later_public_glob() {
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
        let payload =
            vec![0, SYM_F, 0, 0, SYM_PRIV1, SYM_PRIV2, 0, NONE, SYM_PRIV1, 0, NONE, SYM_PRIV2, 0, SYM_X, 0, SYM_PUB1];
        let arena = make_arena(&head, &parent, &size, &tok_lo, &payload);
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
        let ekey =
            vec![ent_key(sb, 1, NS_VALUE, SYM_X), ent_key(sb, 1, NS_VALUE, SYM_PUB1), ent_key(sb, 2, NS_VALUE, SYM_X)];
        let eval = vec![res::make(res::DEF, 4), res::make(res::DEF, 5), res::make(res::DEF, 6)];
        let evis = vec![1, PUBLIC, PUBLIC];
        let seg_tab = vec![[0u32, 0], [0, 2], [2, 3]];
        let gseg = vec![[0u32, 0]; 3];
        let crates = vec![[0u32, 0, 0, 2]];
        let tab = make_tab(&d1, &cinfo, &ekey, &eval, &evis, &seg_tab, &gseg, sb);

        let (mut nc, mut mc) = (scope::NameCache::<{ scope::FAST_NAME_CACHE }>::new(), paths::ModCache::new());
        let (mut locals, mut out) = (Vec::new(), Vec::new());
        let st = bodies::body_paths_single_pass(&tab, &arena, &d0, &crates, 2, &mut locals, &mut out, &mut nc, &mut mc)
            .expect("single pass succeeds");
        assert_eq!(st, 0);
        assert_eq!(out.iter().find(|p| p[0] == 12).expect("E_PATH X")[1], res::make(res::DEF, 6));
        assert_eq!(out.iter().find(|p| p[0] == 14).expect("E_PATH PUB1")[1], res::make(res::DEF, 5));
    }

    #[test]
    fn head_paths_single_pass_matches_two_pass_and_skips_not_header() {
        const SYM_F: u32 = 100;
        const SYM_T: u32 = 101;
        const SYM_INNER: u32 = 102;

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
        let arena = make_arena(&head, &parent, &size, &tok_lo, &payload);
        let d0 =
            vec![[0, dk::MOD, 0, NONE], [1, dk::FN, SYM_F, 0], [4, dk::FN, SYM_INNER, 1], [100, dk::STRUCT, SYM_T, 0]];
        let d1 = vec![[0, 0, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0]];
        let cinfo = vec![[0, NONE, dk::MOD, 0]];
        let sb = 16u32;
        let ekey = vec![ent_key(sb, 0, NS_TYPE, SYM_T)];
        let eval = vec![res::make(res::DEF, 3)];
        let evis = vec![PUBLIC];
        let seg_tab = vec![[0u32, 1]];
        let gseg = vec![[0u32, 0]];
        let crates = vec![[0u32, 0, 0, 2]];
        let tab = make_tab(&d1, &cinfo, &ekey, &eval, &evis, &seg_tab, &gseg, sb);

        let (mut nc, mut mc) = (scope::NameCache::<{ scope::FAST_NAME_CACHE }>::new(), paths::ModCache::new());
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
        let cinfo = vec![[0, NONE, dk::MOD, 0], [1, 0, dk::MOD, 0], [2, 1, dk::MOD, 0]];
        let d1 = vec![[0, 0, 0, 0]; 8];
        let ekey = vec![
            ent_key(sb, 0, NS_TYPE, 10),
            ent_key(sb, 0, NS_TYPE, 11),
            ent_key(sb, 1, NS_TYPE, 20),
            ent_key(sb, 1, NS_TYPE, 21),
            ent_key(sb, 2, NS_TYPE, 30),
        ];
        let eval =
            vec![res::make(res::DEF, 1), 0, res::make(res::DEF, 2), res::make(res::DEF, 3), res::make(res::DEF, 4)];
        let evis = vec![PUBLIC, PUBLIC, 1, PUBLIC, PUBLIC];
        let seg_tab = vec![[0, 2], [2, 4], [4, 5]];
        let glob0 = vec![[0, PUBLIC, 0, 0], [1, PUBLIC, 0, 0]];
        let gtarget = vec![2, 3];
        let gseg = vec![[0, 1], [1, 2], [2, 2]];
        let tab = Tab {
            glob0: &glob0,
            gtarget: &gtarget,
            wk: &wk_tab,
            prim_bloom: Tab::compute_prim_bloom(&wk_tab),
            ..make_tab(&d1, &cinfo, &ekey, &eval, &evis, &seg_tab, &gseg, sb)
        };

        for i in 0..19 {
            assert_eq!(tab.prim_of(wk_tab[wk::PRIM0 + i]), res::make(res::PRIM, i as u32));
        }
        assert_eq!(tab.prim_of(NONE), 0);
        for s in 0..2000u32 {
            if !wk_tab[wk::PRIM0..wk::PRIM0 + 19].contains(&s) {
                assert_eq!(tab.prim_of(s), 0, "false positive prim_of({s})");
            }
        }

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

        let none3 = [NONE; 3];
        let (mut m, mut o) = (Meter::default(), 0u32);
        let r = tab.look_in(0, NS_TYPE, 10, NONE, none3, 0, &mut o, &mut m);
        assert_eq!((r.status, r.res, m.sum[class::LOOK]), (LK_FOUND, res::make(res::DEF, 1), 2));

        let (mut m, mut o) = (Meter::default(), 0u32);
        assert_eq!(tab.look_in(0, NS_TYPE, 11, NONE, none3, 0, &mut o, &mut m).status, LK_INDET);
        assert_eq!(m.sum[class::LOOK], 2);

        let (mut m, mut o) = (Meter::default(), 0u32);
        assert_eq!(tab.look_in(2, NS_TYPE, 999, NONE, none3, 2, &mut o, &mut m).status, LK_ABSENT);
        assert_eq!(m.sum[class::LOOK], 1);

        let (mut m, mut o) = (Meter::default(), 0u32);
        let r = tab.look_in(0, NS_TYPE, 30, NONE, none3, 0, &mut o, &mut m);
        assert_eq!((r.status, r.res, o, m.sum[class::LOOK]), (LK_FOUND, res::make(res::DEF, 4), 0, 8));
    }

    #[test]
    fn merge_gallop_matches_sorted_and_unsorted_records() {
        use crate::consts::pf;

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
            let (mut pres_b, mut pflags_b) = (pres_a.clone(), pflags_a.clone());
            ref_merge(recs, &mut pres_a, &mut pflags_a);
            merge(&head, recs, &pnode, &mut pres_b, &mut pflags_b);
            assert_eq!((pres_b, pflags_b), (pres_a, pflags_a));
        }
    }

    #[test]
    fn wave122_block_globs_and_name_cache_match_two_pass() {
        let (sym_ea, sym_eb, sym_v1, sym_v2, sym_dual, sym_v3, sb) = (50u32, 51, 100, 101, 102, 103, 10u32);
        let ekey = vec![
            ent_key(sb, 0, NS_TYPE, sym_ea),
            ent_key(sb, 0, NS_TYPE, sym_eb),
            ent_key(sb, 1, NS_TYPE, sym_dual),
            ent_key(sb, 1, NS_VALUE, sym_v1),
            ent_key(sb, 1, NS_VALUE, sym_v2),
            ent_key(sb, 1, NS_VALUE, sym_dual),
            ent_key(sb, 2, NS_VALUE, sym_v1),
            ent_key(sb, 2, NS_VALUE, sym_v3),
        ];
        let seg = vec![[0, 2], [2, 6], [6, 8]];
        let gseg = vec![[0, 0]; 3];
        let cinfo = vec![[0, NONE, dk::MOD, 0], [1, 0, dk::ENUM, 0], [2, 0, dk::ENUM, 0]];
        let mut ast = TestAst::default();
        let fn_node = ast.push(k::FN, 0, NONE, 999);
        let body_node = ast.push(k::FN_BODY, 0, fn_node, 0);
        let b1 = ast.push(k::E_BLOCK, 0, body_node, 0);
        ast.add_glob(b1, sym_ea);
        for (kd, s) in [
            (k::E_PATH, sym_v1),
            (k::E_PATH, sym_v2),
            (k::TY_PATH, sym_dual),
            (k::E_PATH, sym_dual),
            (k::E_PATH, sym_v3),
            (k::E_PATH, sym_v1),
        ] {
            ast.add_path(b1, kd, s);
        }
        ast.finish(b1);
        let b2 = ast.push(k::E_BLOCK, 0, body_node, 0);
        ast.add_glob(b2, sym_eb);
        for s in [sym_v1, sym_v3, sym_v2] {
            ast.add_path(b2, k::E_PATH, s);
        }
        ast.finish(b2);
        ast.finish(body_node);
        ast.finish(fn_node);

        let d0 = vec![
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
        let d1 = vec![
            [0, NONE, 0, 0],
            [0, 1, 0, 0],
            [0, 2, 0, 0],
            [1, NONE, 0, 0],
            [1, NONE, 0, 0],
            [1, NONE, 0, 0],
            [1, NONE, 0, 0],
            [2, NONE, 0, 0],
            [2, NONE, 0, 0],
        ];
        let eval = vec![
            res::make(res::DEF, 1),
            res::make(res::DEF, 2),
            res::make(res::DEF, 5),
            res::make(res::DEF, 3),
            res::make(res::DEF, 4),
            res::make(res::DEF, 6),
            res::make(res::DEF, 7),
            res::make(res::DEF, 8),
        ];
        let evis = vec![PUBLIC; eval.len()];
        let tab = make_tab(&d1, &cinfo, &ekey, &eval, &evis, &seg, &gseg, sb);
        let fast_recs = run_and_compare_body(&tab, &ast.arena(), &d0, &[[0, 0, 0, 0]], body_node);
        assert_eq!(fast_recs[1][1], res::make(res::DEF, 3));
        assert_eq!(fast_recs[3][1], res::make(res::DEF, 5));
        assert_eq!(fast_recs[4][1], res::make(res::DEF, 6));
        assert_eq!(fast_recs[8][1], res::make(res::DEF, 7));
        assert_eq!(fast_recs[9][1], res::make(res::DEF, 8));
    }

    #[test]
    fn wave125_local_bloom_matches_two_pass_across_shadowing_or_pats_and_globals() {
        let mut ast = TestAst::default();
        let fn_node = ast.push(k::FN, k::F_HAS_BODY, NONE, 999);
        let body_node = ast.push(k::FN_BODY, 0, fn_node, 0);
        let blk_main = ast.push(k::E_BLOCK, 0, body_node, 0);
        let sym_local = |idx: u32| 100 + idx;
        let sym_global = |idx: u32| 500 + idx;

        let mut local_pats = Vec::new();
        for idx in 0..40u32 {
            let stmt = ast.push(k::STMT_LET, 0, blk_main, 0);
            local_pats.push(ast.push(k::PAT_IDENT, 0, stmt, sym_local(idx)));
            ast.add_path(stmt, k::E_PATH, sym_global(idx % 20));
            ast.finish(stmt);
        }
        let blk_inner = ast.push(k::E_BLOCK, 0, blk_main, 0);
        let stmt_sh = ast.push(k::STMT_LET, 0, blk_inner, 0);
        let pat_inner = ast.push(k::PAT_IDENT, 0, stmt_sh, sym_local(0));
        ast.add_path(stmt_sh, k::E_PATH, sym_local(1));
        ast.finish(stmt_sh);
        let e_inner_use = ast.add_path(blk_inner, k::E_PATH, sym_local(0));
        ast.finish(blk_inner);
        let e_outer_use = ast.add_path(blk_main, k::E_PATH, sym_local(0));

        let e_match = ast.push(k::E_MATCH, 0, blk_main, 0);
        ast.add_path(e_match, k::E_PATH, sym_local(2));
        let arm = ast.push(k::ARM, 0, e_match, 0);
        let pat_or = ast.push(k::PAT_OR, 0, arm, 0);
        let p_sym = 300u32;
        let pat_p1 = ast.push(k::PAT_IDENT, 0, pat_or, p_sym);
        let pat_p2 = ast.push(k::PAT_IDENT, 0, pat_or, p_sym);
        ast.finish(pat_or);
        let e_arm_body = ast.add_path(arm, k::E_PATH, p_sym);
        ast.finish(arm);
        ast.finish(e_match);
        ast.finish(blk_main);
        ast.finish(body_node);
        ast.finish(fn_node);

        let sb = 12u32;
        let mut d0 = vec![[fn_node, dk::FN, 999, NONE]];
        let mut d1 = vec![[0u32, NONE, 0, 0]];
        let (mut ekey, mut eval) = (Vec::new(), Vec::new());
        for idx in 0..20u32 {
            let def_id = d0.len() as u32;
            d0.push([1000 + idx, dk::FN, sym_global(idx), NONE]);
            d1.push([0, NONE, 0, 0]);
            ekey.push(ent_key(sb, 0, NS_VALUE, sym_global(idx)));
            eval.push(res::make(res::DEF, def_id));
        }
        let evis = vec![PUBLIC; eval.len()];
        let seg = vec![[0u32, ekey.len() as u32]];
        let tab = make_tab(&d1, &[[0u32, NONE, dk::MOD, 0]], &ekey, &eval, &evis, &seg, &[[0u32, 0]], sb);
        let fast_recs = run_and_compare_body(&tab, &ast.arena(), &d0, &[[0, 0, 0, 0]], body_node);
        let find_res = |node: u32| fast_recs.iter().find(|r| r[0] == node).expect("record present")[1];
        assert_eq!(find_res(e_inner_use), res::make(res::LOCAL, pat_inner));
        assert_eq!(find_res(e_outer_use), res::make(res::LOCAL, local_pats[0]));
        assert_eq!(find_res(pat_p1), res::make(res::LOCAL, pat_p1));
        assert_eq!(find_res(pat_p2), res::make(res::LOCAL, pat_p1));
        assert_eq!(find_res(e_arm_body), res::make(res::LOCAL, pat_p1));
    }

    #[test]
    fn wave138_single_pass_binding_and_local_fast_paths_bit_exact() {
        use concorde_lex::sym;

        let mut ast = TestAst::default();
        let (sym_const, sym_struct) = (200u32, 201u32);
        let (sym_mut, sym_ref, sym_sub, sym_field, sym_plain) = (300u32, 301, 302, 303, 304);

        let file = ast.push(k::FILE, 0, NONE, NONE);
        let fn_node = ast.push(k::FN, k::F_HAS_BODY, file, 100);
        let body_node = ast.push(k::FN_BODY, 0, fn_node, NONE);
        let blk = ast.push(k::E_BLOCK, 0, body_node, NONE);

        let s1 = ast.push(k::STMT_LET, 0, blk, NONE);
        let pat_mut = ast.push(k::PAT_IDENT, k::F_PAT_MUT, s1, sym_mut);
        ast.add_path(s1, k::E_PATH, sym_const);
        ast.finish(s1);

        let s2 = ast.push(k::STMT_LET, 0, blk, NONE);
        let pat_ref = ast.push(k::PAT_IDENT, k::F_PAT_REF, s2, sym_ref);
        let e_m_use = ast.add_path(s2, k::E_PATH, sym_mut);
        ast.finish(s2);

        let s3 = ast.push(k::STMT_LET, 0, blk, NONE);
        let pat_sub = ast.push(k::PAT_IDENT, k::F_HAS_SUB, s3, sym_sub);
        let pat_under = ast.push(k::PAT_IDENT, k::F_PAT_MUT, s3, sym::UNDERSCORE);
        let e_r_use = ast.add_path(s3, k::E_PATH, sym_ref);
        ast.finish(s3);

        let s4 = ast.push(k::STMT_LET, 0, blk, NONE);
        let pat_st = ast.push(k::PAT_STRUCT, 0, s4, NONE);
        ast.add_path(pat_st, k::PAT_PATH, sym_struct);
        let pat_fld_sh = ast.push(k::PAT_FIELD, k::F_SHORTHAND, pat_st, sym_field);
        let pat_fld_under = ast.push(k::PAT_FIELD, k::F_SHORTHAND, pat_st, sym::UNDERSCORE);
        ast.push(k::PAT_FIELD, 0, pat_st, sym_plain);
        ast.finish(pat_st);
        let ty_ann = ast.add_path(s4, k::TY_PATH, sym_struct);
        ast.finish(s4);

        let s5 = ast.push(k::STMT_LET, 0, blk, NONE);
        let pat_const = ast.push(k::PAT_IDENT, 0, s5, sym_const);
        let e_f_use = ast.add_path(s5, k::E_PATH, sym_field);
        ast.finish(s5);

        let e_st = ast.push(k::E_STRUCT, 0, blk, NONE);
        let e_st_ty = ast.add_path(e_st, k::E_PATH, sym_struct);
        let e_fi = ast.push(k::E_FIELD_INIT, k::F_FI_SHORTHAND, e_st, sym_field);
        let e_st_base = ast.add_path(e_st, k::E_PATH, sym_mut);
        ast.finish(e_st);
        for n in [blk, body_node, fn_node, file] {
            ast.finish(n);
        }

        let d0 = vec![
            [file, dk::MOD, NONE, NONE],
            [fn_node, dk::FN, 100, 0],
            [1000, dk::CONST, sym_const, 0],
            [1001, dk::STRUCT, sym_struct, 0],
        ];
        let d1 = vec![[NONE, 0, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0]];
        let sb = 10u32;
        let mut entries = vec![
            (ent_key(sb, 0, NS_TYPE, sym_struct), res::make(res::DEF, 3)),
            (ent_key(sb, 0, NS_VALUE, sym_const), res::make(res::DEF, 2)),
        ];
        entries.sort_by_key(|&(k, _)| k);
        let ekey: Vec<u64> = entries.iter().map(|&(k, _)| k).collect();
        let eval: Vec<u32> = entries.iter().map(|&(_, v)| v).collect();
        let evis = vec![PUBLIC; eval.len()];
        let seg = vec![[0u32, ekey.len() as u32]];
        let tab = make_tab(&d1, &[[0u32, NONE, dk::MOD, 0]], &ekey, &eval, &evis, &seg, &[[0u32, 0]], sb);
        let fast_recs = run_and_compare_body(&tab, &ast.arena(), &d0, &[[0, 0, 0, 0]], body_node);
        let find_res = |node: u32| fast_recs.iter().find(|r| r[0] == node).expect("record present")[1];
        for (node, expected) in [
            (pat_mut, res::make(res::LOCAL, pat_mut)),
            (pat_ref, res::make(res::LOCAL, pat_ref)),
            (pat_sub, res::make(res::LOCAL, pat_sub)),
            (pat_under, res::make(res::ERR, 0)),
            (pat_fld_sh, res::make(res::LOCAL, pat_fld_sh)),
            (pat_fld_under, res::make(res::ERR, 0)),
            (pat_const, res::make(res::DEF, 2)),
            (e_m_use, res::make(res::LOCAL, pat_mut)),
            (e_r_use, res::make(res::LOCAL, pat_ref)),
            (e_f_use, res::make(res::LOCAL, pat_fld_sh)),
            (ty_ann, res::make(res::DEF, 3)),
            (e_st_ty, res::make(res::DEF, 3)),
            (e_fi, res::make(res::LOCAL, pat_fld_sh)),
            (e_st_base, res::make(res::LOCAL, pat_mut)),
        ] {
            assert_eq!(find_res(node), expected);
        }
    }

    #[test]
    fn wave143_mod_cache_epoch_reset_and_worker_scratch_isolation() {
        const SYM_FOO: u32 = 500;
        const SYM_F: u32 = 501;
        let mut ast = TestAst::default();
        let file = ast.push(k::FILE, 0, NONE, 0);
        let fn_f = ast.push(k::FN, 0, file, SYM_F);
        let body = ast.push(k::FN_BODY, 0, fn_f, 0);
        ast.add_path(body, k::TY_PATH, SYM_FOO);
        for n in [body, fn_f, file] {
            ast.finish(n);
        }
        let arena = ast.arena();
        let d0 = [
            [file, dk::MOD, 0, NONE],
            [fn_f, dk::FN, SYM_F, 0],
            [10, dk::STRUCT, SYM_FOO, 0],
            [11, dk::STRUCT, SYM_FOO, 0],
        ];
        let d1 = [[NONE, 0, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0], [0, NONE, 0, 0]];
        let sb = 16u32;
        let ekey = [ent_key(sb, 0, NS_TYPE, SYM_FOO)];
        let (eval_pass1, eval_pass2) = ([res::make(res::DEF, 2)], [res::make(res::DEF, 3)]);
        let tab1 =
            make_tab(&d1, &[[0, NONE, dk::MOD, 0]], &ekey, &eval_pass1, &[PUBLIC], &[[0u32, 1]], &[[0u32, 0]], sb);
        let tab2 = Tab { eval: &eval_pass2, ..tab1 };
        let run = |tab: &Tab<'_>| {
            with_worker_scratch(|scratch| {
                let mut out = Vec::new();
                bodies::body_paths_single_pass_with(
                    tab,
                    &arena,
                    &d0,
                    &[[0, 0, 0, 2]],
                    body,
                    &mut scratch.locals,
                    &mut out,
                    &mut scratch.nc,
                    &mut scratch.mc,
                    &mut scratch.bg,
                )
                .expect("pass");
                out[0][1]
            })
        };
        assert_eq!(run(&tab1), res::make(res::DEF, 2));
        assert_eq!(run(&tab2), res::make(res::DEF, 3), "O(1) ModCache epoch reset must prevent cross-pass leakage");
    }
}
