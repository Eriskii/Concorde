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
pub fn resolve_bodies_no_meters(r: &Resolved, arena: &Arena<'_>, bodies: &[u32], threads: usize) -> TwinOut {
    resolve_bodies_inner(r, arena, bodies, threads, false)
}

fn resolve_bodies_inner(r: &Resolved, arena: &Arena<'_>, bodies: &[u32], threads: usize, keep_meters: bool) -> TwinOut {
    run(r, bodies, threads, keep_meters, |tab, d0, crates, b, locals, out, m, o| {
        let (cnt, nloc) = body_count(arena, b, m, o);
        bodies::body_paths_with(tab, arena, d0, crates, b, cnt, nloc as usize, locals, out, m)
    })
}

/// Runs the twin of the header pass (`res_head_count`, `res_head_paths`) over `bodies`; `flags` are the splice's node
/// flags (`NOT_HEADER`). The layout of the output is `resolve_bodies`'s.
pub fn resolve_heads(r: &Resolved, arena: &Arena<'_>, flags: &[u32], bodies: &[u32], threads: usize) -> TwinOut {
    run(r, bodies, threads, true, |tab, d0, crates, b, _, out, m, o| {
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
    for r in recs {
        let kd = head[r[0] as usize] & 0xFFFF;
        if kd != k::TY_PATH as u32 && kd != k::TRAIT_BOUND as u32 {
            continue;
        }
        let p = pnode.partition_point(|&x| x < r[0]);
        if p < pnode.len() && pnode[p] == r[0] && pflags[p] & crate::consts::pf::IN_BODY != 0 {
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
