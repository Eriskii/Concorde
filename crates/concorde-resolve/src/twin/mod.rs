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
pub use item_path::resolve_item_path;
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

/// Fast single-pass body resolver for [`resolve_bodies_no_meters`]: splits oversized bodies (`size >= LARGE_BODY`)
/// into dedicated 1-body tasks, packs consecutive small bodies into blocks of up to `BLOCK`, schedules tasks largest
/// total node count first (LPT) across `shared_pool()`, and reuses one `ModCache` per worker thread.
fn run_bodies_fast(r: &Resolved, arena: &Arena<'_>, bodies: &[u32], threads: usize) -> TwinOut {
    const BLOCK: usize = 64;
    const LARGE_BODY: u32 = 512;
    let tab = Tab::of(r);
    let n_defs = r.n(crate::consts::slot::DEFS);
    let (d0, crates) = (&r.d0.as_slice()[..n_defs], r.crates.as_slice());
    let nb = bodies.len();
    let resolve_one = |b: u32,
                       locals: &mut Vec<[u32; 4]>,
                       out: &mut Vec<[u32; 3]>,
                       nc: &mut scope::NameCache<64>,
                       mc: &mut paths::ModCache,
                       count_status: &mut u32|
     -> u32 {
        if let Some(st) = bodies::body_paths_single_pass(&tab, arena, d0, crates, b, locals, out, nc, mc) {
            return st;
        }
        let (mut m, mut o) = (Meter::default(), 0u32);
        let (cnt, nloc) = body_count(arena, b, &mut m, &mut o);
        let st = bodies::body_paths_with(&tab, arena, d0, crates, b, cnt, nloc as usize, locals, out, &mut m);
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
        let mut locals = Vec::new();
        let mut nc = scope::NameCache::<64>::new();
        let mut mc = paths::ModCache::new();
        for &b in bodies {
            out.off.push(out.recs.len() as u32);
            let st = resolve_one(b, &mut locals, &mut out.recs, &mut nc, &mut mc, &mut out.count_status);
            out.status.push(st);
        }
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

    let mut blocks: Vec<Option<BlockOut>> = (0..n_tasks).map(|_| None).collect();
    let slot = SyncSlot(blocks.as_mut_ptr());
    let next = std::sync::atomic::AtomicUsize::new(0);
    concorde_cpu::shared_pool().run(&|_| {
        let mut locals = Vec::new();
        let mut nc = scope::NameCache::<64>::new();
        let mut mc = paths::ModCache::new();
        loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k >= n_tasks {
                break;
            }
            let ti = order[k];
            let (lo, hi, _) = tasks[ti];
            let len = hi - lo;
            let mut recs = Vec::with_capacity(len * 8);
            let mut lens = Vec::with_capacity(len);
            let mut status = Vec::with_capacity(len);
            let mut count_status = 0u32;
            for &b in &bodies[lo..hi] {
                let before = recs.len();
                let st = resolve_one(b, &mut locals, &mut recs, &mut nc, &mut mc, &mut count_status);
                lens.push((recs.len() - before) as u32);
                status.push(st);
            }
            // SAFETY: `order` is a permutation of `0..n_tasks` and each `k` is claimed once via `fetch_add`.
            unsafe {
                slot.write(ti, Some(BlockOut { recs, lens, status, count_status, meters: Vec::new() }));
            }
        }
    });

    let blocks: Vec<BlockOut> = blocks.into_iter().map(Option::unwrap).collect();
    let mut off = Vec::with_capacity(nb + 1);
    let mut status = Vec::with_capacity(nb);
    let mut count_status = 0u32;
    let mut total_recs = 0usize;
    let mut blk_rec_off = Vec::with_capacity(blocks.len());
    for blk in &blocks {
        blk_rec_off.push(total_recs);
        count_status |= blk.count_status;
        for &l in &blk.lens {
            off.push(total_recs as u32);
            total_recs += l as usize;
        }
        status.extend_from_slice(&blk.status);
    }
    off.push(total_recs as u32);

    let recs = flatten_block_recs(&blocks, &blk_rec_off, total_recs);
    TwinOut { recs, off, status, count_status, meters: Vec::new() }
}

/// Runs the twin of the header pass (`res_head_count`, `res_head_paths`) over `bodies`; `flags` are the splice's node
/// flags (`NOT_HEADER`). The layout of the output is `resolve_bodies`'s.
pub fn resolve_heads(r: &Resolved, arena: &Arena<'_>, flags: &[u32], bodies: &[u32], threads: usize) -> TwinOut {
    resolve_heads_inner(r, arena, flags, bodies, threads, true)
}

/// Like [`resolve_heads`], omitting per-body [`Meter`] storage when the caller only needs the records and status.
/// Uses the single-pass fast path (`head_paths_single_pass`) with O(1) `NOT_HEADER` skipping, worker-persistent
/// [`ModCache`], and largest-first (LPT) task scheduling, falling back per body to exact two-pass `head_count` +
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
    let resolve_one = |b: u32, out: &mut Vec<[u32; 3]>, mc: &mut paths::ModCache, count_status: &mut u32| -> u32 {
        if let Some(st) = heads::head_paths_single_pass(&tab, arena, flags, d0, crates, b, out, mc) {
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
    if threads <= 1 || nb <= BLOCK {
        let mut out = TwinOut {
            recs: Vec::new(),
            off: Vec::with_capacity(nb + 1),
            status: Vec::with_capacity(nb),
            count_status: 0,
            meters: Vec::new(),
        };
        let mut mc = paths::ModCache::new();
        for &b in bodies {
            out.off.push(out.recs.len() as u32);
            let st = resolve_one(b, &mut out.recs, &mut mc, &mut out.count_status);
            out.status.push(st);
        }
        out.off.push(out.recs.len() as u32);
        return out;
    }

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

    let mut blocks: Vec<Option<BlockOut>> = (0..n_tasks).map(|_| None).collect();
    let slot = SyncSlot(blocks.as_mut_ptr());
    let next = std::sync::atomic::AtomicUsize::new(0);
    concorde_cpu::shared_pool().run(&|_| {
        let mut mc = paths::ModCache::new();
        loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k >= n_tasks {
                break;
            }
            let ti = order[k];
            let (lo, hi, _) = tasks[ti];
            let len = hi - lo;
            let mut recs = Vec::new();
            let mut lens = Vec::with_capacity(len);
            let mut status = Vec::with_capacity(len);
            let mut count_status = 0u32;
            for &b in &bodies[lo..hi] {
                let before = recs.len();
                let st = resolve_one(b, &mut recs, &mut mc, &mut count_status);
                lens.push((recs.len() - before) as u32);
                status.push(st);
            }
            // SAFETY: `order` is a permutation of `0..n_tasks` and each `k` is claimed once via `fetch_add`.
            unsafe {
                slot.write(ti, Some(BlockOut { recs, lens, status, count_status, meters: Vec::new() }));
            }
        }
    });

    let blocks: Vec<BlockOut> = blocks.into_iter().map(Option::unwrap).collect();
    let mut off = Vec::with_capacity(nb + 1);
    let mut status = Vec::with_capacity(nb);
    let mut count_status = 0u32;
    let mut total_recs = 0usize;
    let mut blk_rec_off = Vec::with_capacity(blocks.len());
    for blk in &blocks {
        blk_rec_off.push(total_recs);
        count_status |= blk.count_status;
        for &l in &blk.lens {
            off.push(total_recs as u32);
            total_recs += l as usize;
        }
        status.extend_from_slice(&blk.status);
    }
    off.push(total_recs as u32);

    let recs = flatten_block_recs(&blocks, &blk_rec_off, total_recs);
    TwinOut { recs, off, status, count_status, meters: Vec::new() }
}

/// Flattens per-block `[u32; 3]` record slices into one contiguous `Vec`, scattering in parallel across
/// `shared_pool()` when `total_recs >= 16_384` so multi-million-record outputs never fault pages on one thread.
fn flatten_block_recs(blocks: &[BlockOut], blk_rec_off: &[usize], total_recs: usize) -> Vec<[u32; 3]> {
    let mut recs: Vec<[u32; 3]> = Vec::with_capacity(total_recs);
    if total_recs < 16_384 || blocks.len() <= 1 {
        for blk in blocks {
            recs.extend_from_slice(&blk.recs);
        }
        return recs;
    }
    let dst = concorde_cpu::RawSlice::new(recs.as_mut_ptr(), total_recs);
    concorde_cpu::shared_pool().for_each_claimed(blocks.len(), 0, |bi| {
        let src = &blocks[bi].recs;
        if !src.is_empty() {
            let lo = blk_rec_off[bi];
            // SAFETY: block `bi` exclusively owns `[lo, lo + src.len())` inside `recs`'s reserved capacity.
            unsafe { dst.slice_mut(lo, lo + src.len()).copy_from_slice(src) };
        }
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
    concorde_cpu::shared_pool().run(&|_| {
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

    let blocks: Vec<BlockOut> = blocks.into_iter().map(Option::unwrap).collect();
    let mut off = Vec::with_capacity(nb + 1);
    let mut status = Vec::with_capacity(nb);
    let mut meters = if keep_meters { Vec::with_capacity(nb) } else { Vec::new() };
    let mut count_status = 0u32;
    let mut total_recs = 0usize;
    for blk in &blocks {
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
        recs.extend_from_slice(&blk.recs);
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
        };

        let mut nc = scope::NameCache::<64>::new();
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
        };

        let mut nc = scope::NameCache::<64>::new();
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
        };

        let mut mc = paths::ModCache::new();
        for b in [2u32, 8u32] {
            let (mut m, mut o) = (Meter::default(), 0u32);
            let mut ref_out = Vec::new();
            let cnt = head_count(&arena, &flags, b, &mut m, &mut o);
            let ref_st = head_paths(&tab, &arena, &flags, &d0, &crates, b, cnt, &mut ref_out, &mut m);
            let mut fast_out = Vec::new();
            let fast_st = heads::head_paths_single_pass(&tab, &arena, &flags, &d0, &crates, b, &mut fast_out, &mut mc)
                .expect("single-pass head_paths succeeds");
            assert_eq!(fast_st, ref_st, "status mismatch for body {b}");
            assert_eq!(fast_out, ref_out, "records mismatch for body {b}");
        }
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
}
