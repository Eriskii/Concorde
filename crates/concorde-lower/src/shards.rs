//! Parallel shard lowering without rounds: each shard clones `Cx` in O(1) via frozen `BaseMap`/`Tcx`, claims
//! roots and generic instances by canonical form (`claim.rs`, `canon.rs`), and merges deterministically (`merge.rs`).

use crate::R;
use crate::canon::Prefix;
use crate::cx::{BaseMap, Cx, RootIndex};
use crate::inst::{Key, kind};
use crate::merge::{self, Appendix, Base, FnRec, Ident, Order, Shift};
use crate::refs::{Refs, ShardLog};
use crate::worklist::{Drain, Opts, Stats, Stub, What, is_user, what_of};
use concorde_check::facts::Facts;
use concorde_check::session::{Provider, Session};
use concorde_codegen::cpu::StencilCheck;
use concorde_codegen::ir::{Caps, FuncId, ModuleBuf, Op};
use concorde_cpu::trace;
use concorde_layout::{AdtTable, HeaderCx};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Tcx, World};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

mod claim;
mod done;

use claim::Pool;
pub(crate) use done::{Namer, SymShared};
use done::Out;

/// The starting state, which every shard shares (`BaseMap`, frozen `Tcx`).
struct Phase<'a> {
    tcx: &'a Tcx,
    table: &'a Arc<AdtTable>,
    fids: &'a BaseMap<Key, FuncId>,
    queue: &'a [Key],
    strs: &'a BaseMap<Vec<u8>, u32>,
    vtables: &'a BaseMap<(u32, u32), u32>,
    statics: &'a BaseMap<u32, u32>,
    static_list: &'a [(u32, u32, u32)],
    static_vals: &'a Option<BaseMap<u32, ()>>,
    link_sections: &'a Arc<concorde_cpu::FxMap<String, (u32, u32)>>,
    empty_section_off: u32,
    user_krate: u32,
    libs: &'a std::sync::Arc<[crate::inst::LibKrate]>,
    krate_table: &'a Option<std::sync::Arc<crate::cx::KrateTable>>,
    target: concorde_load::TargetSpec,
    user_file: &'a str,
    panic_abort: bool,
    user_ovf: bool,
    is_pm_host: bool,
    opt_mode: u8,
    layout_policy: concorde_layout::LayoutPolicy,
    ptr_tag_certs: Option<Arc<concorde_cpu::FxMap<u32, concorde_layout::optimize::ClosedWorldCert>>>,
    panic_handler: Option<u32>,
    global_alloc: Option<Option<u32>>,
    locs: &'a BaseMap<(u32, u32, u32), u32>,
    sh: &'a Arc<crate::shared::Shared>,
}

/// Everything one shard starts from.
struct Job<'a> {
    f: &'a Facts,
    w: &'a World,
    dump: &'a Dump<'a>,
    sess: Session<'a>,
    prov: Provider<'a>,
    phase: &'a Phase<'a>,
    /// The roots by def, this job's index, and total shard count.
    owners: &'a RootIndex,
    index: u32,
    n_shards: usize,
    /// The base module, which the shard copies into `module` (made ahead, `Ahead`) or a module of capacity `caps` (in
    /// its thread).
    base: &'a ModuleBuf,
    module: Option<ModuleBuf>,
    ctx: &'a concorde_gpu::MetalContext,
    caps: Caps,
    /// The prior lowering this one starts from (`prior.rs`), shared.
    prior: Option<&'a crate::prior::OnPrior>,
}

// SAFETY: a job moves to one shard thread and is used only there. What it shares with the other shards (facts, solver
// world, dump and the GPU buffers it views, expander arena, typed bodies behind `Arc`, the starting state and base
// module it copies) is only read while the shards run; its module is its own (Metal buffer retain counts are atomic,
// and the device allocates from any thread).
unsafe impl Send for Job<'_> {}

/// What functions are (to name them) and their user flags, by function id.
type Names = Vec<(u32, What, bool)>;

pub(crate) fn form_hash(f: &[u32]) -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::hash::BuildHasherDefault::<concorde_ty::solve_cpu::tcx::Fx>::default().build_hasher();
    for &w in f {
        h.write_u32(w);
    }
    h.write_usize(f.len());
    h.finish()
}

/// One shard's state, on its thread.
struct Shard<'a> {
    index: u32,
    cx: Cx<'a>,
    m: ModuleBuf,
    base: Base,
    prefix: Prefix,
    st: Stats,
    dr: Drain,
    /// The claim index of each instance the shard asked for or took from another shard (by its function id here).
    of: FxMap<u32, u32>,
    /// The roots it took that were in the base (index, id).
    base_roots: Vec<(u32, u32)>,
    /// Time lowering (not waiting for work), and counts: claims made, claims taken from others, runs of roots taken.
    ms: f64,
    counts: [usize; 3],
}

/// A shard module's lean capacity for `n >= 4` shards (~10x headroom per shard for full `std`), and tighter
/// reachability-driven (`n_roots == 0`, `main_only_lower`) caps for `<= 200k`-def worlds (`-414 MiB` Metal buffers).
const SHARD_OPS: usize = 1 << 21;
const SHARD_FUNCS: usize = 1 << 17;
const SHARD_BLOCKS: usize = 1 << 19;
const MAIN_ONLY_OPS: usize = 1 << 19;
const MAIN_ONLY_FUNCS: usize = 1 << 15;
const MAIN_ONLY_BLOCKS: usize = 1 << 17;
/// `World::defs.len()` threshold (`std` ~120k, `regex`/`tokio`/`serde_derive` ~150–190k, `selfhost` ~260k+,
/// `bevy` ~750k+) below which `main_only_lower` (`n_roots == 0`) uses lean `MAIN_ONLY_*` shard caps (`-414 MiB`).
pub(crate) const MAIN_ONLY_MAX_DEFS: usize = 200_000;

/// Per-shard module capacity scaled to shard count `n`: full headroom when `n <= 1` (`CONCORDE_THREADS=1`),
/// intermediate for `n = 2..=3`, and lean (`SHARD_*`) for `n >= 4` (saving 1.64 GiB VM across 16 shards).
pub(crate) fn shard_caps(base_funcs: usize, n: usize) -> Caps {
    match n {
        0 | 1 => Caps { ops: 1 << 23, funcs: base_funcs + (1 << 18), blocks: 1 << 21 },
        2 | 3 => Caps { ops: 1 << 22, funcs: base_funcs + (1 << 18), blocks: 1 << 20 },
        _ => Caps { ops: SHARD_OPS, funcs: base_funcs + SHARD_FUNCS, blocks: SHARD_BLOCKS },
    }
}

/// Root-count threshold above which per-shard virtual capacities scale up for multi-hundred-crate graphs (e.g. 380-crate
/// Bevy); `std` + medium Cargo binaries (`<= 48k` roots) stay at lean `SHARD_*` (`2M` ops/shard = `33.5M` ops total)
/// saving ~550 MB of Metal allocations per build while keeping `Ahead::make_for` reuse exact.
const LARGE_GRAPH_ROOTS: usize = 49_152;

/// Per-shard module capacity scaled to shard count `n` and total root count `n_roots` (assuming `<= 200k` defs when
/// `n_roots == 0`).
#[cfg(test)]
pub(crate) fn shard_caps_for(base_funcs: usize, n: usize, n_roots: usize) -> Caps {
    shard_caps_for_world(base_funcs, n, n_roots, 0)
}

/// Per-shard module capacity scaled to shard count `n`, root count `n_roots`, and total world def count `n_defs`:
/// - Reachability-driven (`n_roots == 0`, `n_defs <= 200k`, `n >= 2`) builds (`hello`, `regex`, `tokio`, `rkyv`,
///   `serde_derive`, concurrent 2-shard Cargo `build.rs`) use lean `MAIN_ONLY_*` (`512K` ops = `8 MiB/shard` for
///   `n >= 4`, `1M` ops = `16 MiB/shard` for `n = 2..=3`, cutting `build.rs` Metal allocations `8.5×` from `274 MiB`
///   to `32 MiB` with `25×` headroom).
/// - Larger worlds (`selfhost` `~260k` defs, `bevy` `~750k` defs) or single-shard (`n = 1`) divide a scaled
///   total graph budget across `n.max(1)` (2x multi-shard skew headroom) so neither `selfhost` nor 3-vCPU CI runners
///   can blow per-shard op capacity.
pub(crate) fn shard_caps_for_world(base_funcs: usize, n: usize, n_roots: usize, n_defs: usize) -> Caps {
    if n_roots == 0 && n_defs <= MAIN_ONLY_MAX_DEFS && n >= 2 {
        let mult = if n >= 4 { 1 } else { 2 };
        return Caps {
            ops: MAIN_ONLY_OPS * mult,
            funcs: base_funcs + MAIN_ONLY_FUNCS * mult,
            blocks: MAIN_ONLY_BLOCKS * mult,
        };
    }
    let eff_roots = if n_roots == 0 && n_defs > MAIN_ONLY_MAX_DEFS { n_defs / 3 } else { n_roots };
    let mut c = shard_caps(base_funcs, n);
    let scale = if eff_roots > LARGE_GRAPH_ROOTS {
        eff_roots.div_ceil(LARGE_GRAPH_ROOTS).next_power_of_two().clamp(1, 8)
    } else {
        1
    };
    let n_sh = n.max(1);
    let share = |total: usize| {
        if n_sh == 1 { total } else { (total * 2).div_ceil(n_sh).next_power_of_two().min(total) }
    };
    let share_ops = share(((1usize << 23) * scale).min(1usize << 27));
    let share_blocks = share(((1usize << 21) * scale).min(1usize << 25));
    let share_funcs = share(((1usize << 18) * scale.min(4)).min(1usize << 21));
    c.ops = c.ops.max(share_ops).max(SHARD_OPS * scale);
    c.blocks = c.blocks.max(share_blocks).max(SHARD_BLOCKS * scale);
    c.funcs = c.funcs.max(base_funcs + share_funcs).max(base_funcs + SHARD_FUNCS * scale.min(4));
    c
}

/// `World::defs.len()` threshold above which lowering synchronously drops shard Metal buffers, `CxGarbage`, and
/// `Namer` shard interners right after merge/naming instead of deferring `1–4.5 GiB` onto a low-priority
/// `Qos::Utility` thread across `concorde-opt` + `concorde-codegen`. Kept above `std` + `build.rs` (~125k–190k defs,
/// `32 MiB` shard buffers) while still catching `selfhost` (`260k+`), `rustc-main` (`600k+`), and `bevy` (`750k+`).
pub(crate) const SYNC_DROP_MIN_DEFS: usize = 220_000;
/// Total simultaneous shard Metal-buffer byte threshold above which shard buffers are dropped synchronously on
/// `-O1+` or `<= 24 GiB` hosts.
pub(crate) const SYNC_DROP_MIN_SHARD_BYTES: usize = 256 << 20;
/// Host RAM threshold below which shard Metal-buffer budgets stay extra tight (`<= 16 GiB` laptops).
const TIGHT_RAM_BYTES: u64 = 16 << 30;

/// Whether large lowering teardown (`apps`, `garbages`, `Namer`, `CxGarbage`, `ceval` scratch) must run synchronously
/// in parallel on `shared_pool()` instead of on a `Qos::Utility` background thread: always synchronous on large worlds
/// (`> 220k` defs or `>= 256 MiB` of shard Metal buffers, e.g. `selfhost`, `rustc-main`, `makima`, `bevy`) so `1–3 GiB`
/// of shard memory is reclaimed BEFORE `merge`/`symbols`/`codegen`/`PriorPack` hit peak RSS, while small/medium crates
/// (`std`, `hello`, `regex`, `tokio`, `build.rs`) keep teardown off the critical path.
#[inline]
pub(crate) fn need_sync_drop(_mid_opt: bool, n_defs: usize, shard_buf_bytes: usize) -> bool {
    n_defs > SYNC_DROP_MIN_DEFS || shard_buf_bytes >= SYNC_DROP_MIN_SHARD_BYTES
}

/// Exact Metal-buffer byte footprint of a single shard `ModuleBuf::new(ctx, c)` allocation.
#[inline]
pub(crate) fn caps_bytes(c: Caps) -> usize {
    c.ops
        .saturating_mul(std::mem::size_of::<Op>())
        .saturating_add(c.funcs.saturating_mul(std::mem::size_of::<u32>()))
        .saturating_add(c.blocks.saturating_mul(std::mem::size_of::<u32>()))
}

/// Simultaneous Metal-buffer byte budget across all lowering shards: `5%` of host RAM on `<= 16 GiB` laptops
/// (`~819 MiB` on 16 GiB, clamped `[256 MiB, 1.5 GiB]`, `1.5 GiB` fallback if host RAM is unavailable). Individual
/// hot shards still grow seamlessly on demand via `ModuleBuf`'s `grow_ir`.
pub(crate) fn shard_ram_budget_bytes(host_ram_bytes: u64) -> usize {
    const MIN_BUDGET: u64 = 256 << 20;
    const MAX_BUDGET: u64 = 1536 << 20;
    if host_ram_bytes == 0 {
        return MAX_BUDGET as usize;
    }
    let frac = if host_ram_bytes <= TIGHT_RAM_BYTES { host_ram_bytes / 20 } else { host_ram_bytes / 16 };
    frac.clamp(MIN_BUDGET, MAX_BUDGET) as usize
}

/// Bounds per-shard `ops`/`blocks` capacities so `n` simultaneous shard `ModuleBuf` Metal buffers stay within
/// `shard_ram_budget_bytes(host_ram_bytes)` on `<= 16 GiB` machines while never shrinking `MAIN_ONLY` or
/// `std` when it already fits within the budget (and scaling down to `MAIN_ONLY_OPS` if needed on low-RAM hosts).
pub(crate) fn bound_shard_caps_for_ram(mut c: Caps, n: usize, host_ram_bytes: u64) -> Caps {
    let n_sh = n.max(1);
    let budget = shard_ram_budget_bytes(host_ram_bytes);
    let min_ops = if host_ram_bytes > 0 && host_ram_bytes <= TIGHT_RAM_BYTES { MAIN_ONLY_OPS } else { SHARD_OPS };
    let min_blocks =
        if host_ram_bytes > 0 && host_ram_bytes <= TIGHT_RAM_BYTES { MAIN_ONLY_BLOCKS } else { SHARD_BLOCKS };
    while n_sh.saturating_mul(caps_bytes(c)) > budget && c.ops > min_ops {
        c.ops = (c.ops / 2).max(min_ops);
        if c.blocks > min_blocks {
            c.blocks = (c.blocks / 2).max(min_blocks);
        }
    }
    c
}

/// `shard_caps_for_world` bounded by host physical RAM (`concorde_cpu::caps::host_memory_bytes()`).
pub(crate) fn shard_caps_for_world_budgeted(base_funcs: usize, n: usize, n_roots: usize, n_defs: usize) -> Caps {
    bound_shard_caps_for_ram(
        shard_caps_for_world(base_funcs, n, n_roots, n_defs),
        n,
        concorde_cpu::caps::host_memory_bytes(),
    )
}

/// Tree fanout when growing the persistent shard worker pool, and each worker thread's stack (64 MiB).
const FAN: usize = 4;
const SHARD_STACK: usize = 64 << 20;

/// Persistent reusable worker pool for lowering shards (parked between builds so repeated builds pay 0 ms of OS thread
/// creation/destruction).
struct ShardWorkers {
    run_lock: Mutex<()>,
    state: Arc<WorkerState>,
}

struct WorkerState {
    mu: Mutex<WorkerInner>,
    wake: Condvar,
    done: Condvar,
}

#[derive(Default)]
struct WorkerInner {
    spawned: usize,
    epoch: u64,
    active: usize,
    remaining: usize,
    /// `*const &(dyn Fn(usize) + Sync)` valid while `remaining > 0`.
    job: usize,
}

impl ShardWorkers {
    fn global() -> &'static ShardWorkers {
        static POOL: std::sync::OnceLock<ShardWorkers> = std::sync::OnceLock::new();
        POOL.get_or_init(|| ShardWorkers {
            run_lock: Mutex::new(()),
            state: Arc::new(WorkerState { mu: Mutex::default(), wake: Condvar::new(), done: Condvar::new() }),
        })
    }

    fn worker_loop(state: Arc<WorkerState>, id: usize, mut my_epoch: u64) {
        concorde_cpu::Qos::UserInitiated.set_current();
        loop {
            let job_addr = {
                let mut g = state.mu.lock().unwrap_or_else(|e| e.into_inner());
                while g.epoch == my_epoch {
                    g = state.wake.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                my_epoch = g.epoch;
                if id >= g.active {
                    continue;
                }
                g.job
            };
            // SAFETY: `run` keeps the `&dyn Fn(usize)` alive on its stack until `remaining` reaches 0 (`FinishGuard`).
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                let f = &*(job_addr as *const &(dyn Fn(usize) + Sync));
                f(id);
            }));
            let mut g = state.mu.lock().unwrap_or_else(|e| e.into_inner());
            g.remaining -= 1;
            if g.remaining == 0 {
                state.done.notify_all();
            }
        }
    }

    fn spawn_range(&self, lo: usize, hi: usize, start_epoch: u64) {
        if lo >= hi {
            return;
        }
        let count = hi - lo;
        let fan = FAN.min(count);
        for g in 0..fan {
            let st = self.state.clone();
            let first = lo + g;
            std::thread::Builder::new()
                .name(format!("concorde-lower-{first}"))
                .stack_size(SHARD_STACK)
                .spawn(move || {
                    for id in (first + fan..hi).step_by(fan) {
                        let st2 = st.clone();
                        std::thread::Builder::new()
                            .name(format!("concorde-lower-{id}"))
                            .stack_size(SHARD_STACK)
                            .spawn(move || Self::worker_loop(st2, id, start_epoch))
                            .expect("lowering shard thread");
                    }
                    Self::worker_loop(st, first, start_epoch);
                })
                .expect("lowering shard thread");
        }
    }

    fn ensure_spawned(&self, n: usize) -> u64 {
        let (lo, start_epoch) = {
            let mut g = self.state.mu.lock().unwrap_or_else(|e| e.into_inner());
            let old = g.spawned;
            if n > old {
                g.spawned = n;
            }
            (old, g.epoch)
        };
        if n > lo {
            self.spawn_range(lo, n, start_epoch);
        }
        start_epoch
    }

    fn warm(&self, n: usize) {
        if n > 0 {
            self.ensure_spawned(n);
        }
    }

    fn run(&self, n: usize, body: &(dyn Fn(usize) + Sync), on_wait: impl FnOnce()) {
        struct FinishGuard<'a>(&'a WorkerState);
        impl Drop for FinishGuard<'_> {
            fn drop(&mut self) {
                let mut g = self.0.mu.lock().unwrap_or_else(|e| e.into_inner());
                while g.remaining > 0 {
                    g = self.0.done.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                g.job = 0;
            }
        }
        let _run_guard = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        let start_epoch = self.ensure_spawned(n);
        let job_addr = (&body as *const &(dyn Fn(usize) + Sync)) as usize;
        let _finish = FinishGuard(&self.state);
        {
            let mut g = self.state.mu.lock().unwrap_or_else(|e| e.into_inner());
            (g.active, g.remaining, g.job, g.epoch) = (n, n, job_addr, start_epoch + 1);
            self.state.wake.notify_all();
        }
        on_wait();
    }
}

/// Ensures at least `threads` persistent lowering shard workers are spawned and parked (`concorde_lower::warm_pool`).
pub fn warm_pool(threads: usize) {
    ShardWorkers::global().warm(threads);
}

/// Runs `body(0..n)` on `n` already-warm persistent lowering shard workers while the calling thread executes
/// `on_wait()`.
pub(crate) fn run_workers(n: usize, body: &(dyn Fn(usize) + Sync), on_wait: impl FnOnce()) {
    if n == 0 {
        on_wait();
        return;
    }
    ShardWorkers::global().run(n, body, on_wait);
}

/// A lowering context started from the state `ph`: shares the frozen base maps, ADT table and interner with zero deep
/// clones, with fresh per-shard caches.
#[allow(clippy::too_many_arguments)]
fn start_cx<'a>(
    f: &'a Facts,
    w: &'a World,
    sess: Session<'a>,
    prov: Provider<'a>,
    dump: &'a Dump<'a>,
    ph: &Phase<'_>,
    owners: Option<(&'a RootIndex, u32)>,
    prior: Option<&'a crate::prior::OnPrior>,
) -> Cx<'a> {
    let tcx = {
        let _s = trace::span("lower: shard setup: interner");
        ph.tcx.clone()
    };
    let mut hcx = HeaderCx::with_table(dump, w, tcx, ph.table.clone());
    hcx.ptr_tag_certs = ph.ptr_tag_certs.clone();
    let layouts = ph.sh.layouts.get().cloned();
    if layouts.is_some() {
        hcx.shared_below = ph.tcx.n_ents() as u32;
    }
    let mut cx = Cx {
        fids: ph.fids.share(),
        queue: Vec::new(),
        strs: ph.strs.share(),
        vtables: ph.vtables.share(),
        statics: ph.statics.share(),
        static_list: ph.static_list.to_vec(),
        user_krate: ph.user_krate,
        libs: ph.libs.clone(),
        krate_table: ph.krate_table.clone(),
        target: ph.target,
        user_file: ph.user_file.to_string(),
        panic_abort: ph.panic_abort,
        user_ovf: ph.user_ovf,
        is_pm_host: ph.is_pm_host,
        opt_mode: ph.opt_mode,
        panic_handler: ph.panic_handler,
        global_alloc: ph.global_alloc,
        locs: ph.locs.share(),
        owners,
        static_vals: ph.static_vals.as_ref().map(BaseMap::share),
        link_sections: ph.link_sections.clone(),
        empty_section_off: ph.empty_section_off,
        prior,
        ..Cx::new_with_shared(f, w, sess, prov, hcx, ph.sh.clone())
    };
    cx.lc.set_policy(ph.layout_policy);
    cx.lc.table = layouts;
    cx
}

impl<'a> Shard<'a> {
    /// Copies the starting state (shard 0 also takes the starting worklist).
    fn new(j: Job<'a>) -> R<Shard<'a>> {
        let t0 = Instant::now();
        let _span = trace::span_with(|| format!("lower: shard {} setup", j.index));
        let sp = trace::span("lower: shard setup: module");
        let m = match j.module {
            Some(m) => merge::fork_into(m, j.base),
            None => merge::fork(j.ctx, j.base, j.caps)?,
        };
        drop(sp);
        let base = Base::of(&m);
        let ph = j.phase;
        let sp = trace::span("lower: shard setup: context");
        let mut cx = start_cx(j.f, j.w, j.sess, j.prov, j.dump, ph, Some((j.owners, j.index)), j.prior);
        drop(sp);
        cx.deferred = Some(vec![]);
        cx.refs = Some(Box::default());
        // Distribute Phase A starting roots (`panic_handler`, `rust_eh_personality`, `main`, `lang_start`, exports,
        // base statics) round-robin across all shards so reachability-driven (`main_only_lower`) builds fan out
        // across multiple shards immediately at `t = 0` (`merge.rs` orders all `Ident::Base` functions by `fid`).
        let stride = j.n_shards.max(1);
        cx.queue.extend(ph.queue.iter().skip(j.index as usize).step_by(stride).cloned());
        let is_x86 = cx.target.arch == concorde_load::Arch::X86_64;
        let dr = Drain { qi: 0, statics_done: cx.static_list.len(), phase_a: false, stencils: StencilCheck::for_arch(is_x86) };
        Ok(Shard {
            index: j.index,
            cx,
            m,
            base,
            prefix: Prefix::of(ph.tcx),
            st: Stats::default(),
            dr,
            of: FxMap::default(),
            base_roots: vec![],
            ms: t0.elapsed().as_secs_f64() * 1e3,
            counts: [0; 3],
        })
    }

    /// Queues the roots `idx` (indices into `roots`): each declared here unless it already is; a root of the base is
    /// left to the base's worklist (shard 0).
    fn queue_roots(&mut self, roots: &[u32], idx: std::ops::Range<u32>) {
        for i in idx {
            let key = Key::item(roots[i as usize], vec![]);
            if let Some(&id) = self.cx.fids.get(&key) {
                if (id.0 as usize) < self.base.funcs {
                    self.base_roots.push((i, id.0));
                    continue;
                }
            } else {
                self.cx.fids.insert(key.clone(), self.m.declare_func());
            }
            self.cx.queue.push(key);
        }
    }
}

/// What lowering produces beside the merged module: per-shard `(names, shift)` pairs (scattered directly into
/// `st.what`/`st.user` in parallel with zero intermediate copy) and the statics initialized before `main`.
pub(crate) struct Lowered {
    pub names: Vec<(Names, Shift)>,
    pub inits: Vec<(FuncId, u32, u32)>,
    pub namer: done::Namer,
    /// `Opts::keep`: what a later lowering of the same world takes (`prior.rs`).
    pub kept: Option<crate::prior::Kept>,
}

/// Allocates a zeroed `Box<[AtomicU8]>` via OS demand-paged `calloc` (`vec![0u8; n]`) so untouched type entries
/// on giant crates (`rustc-main`, `bevy`) never eagerly fault physical pages during shard setup.
#[inline]
fn alloc_zeroed_atomic_u8_box(n: usize) -> Box<[std::sync::atomic::AtomicU8]> {
    const {
        assert!(std::mem::size_of::<std::sync::atomic::AtomicU8>() == std::mem::size_of::<u8>());
        assert!(std::mem::align_of::<std::sync::atomic::AtomicU8>() == std::mem::align_of::<u8>());
    }
    let raw = Box::into_raw(vec![0u8; n].into_boxed_slice()) as *mut [std::sync::atomic::AtomicU8];
    // SAFETY: `AtomicU8` has identical size and alignment to `u8`, all-zero bytes are valid, and `raw` came from `Box`.
    unsafe { Box::from_raw(raw) }
}

/// Allocates a zeroed `Box<[AtomicU16]>` via OS demand-paged `calloc` (`vec![0u16; n]`) for `Shared::needs_drop`.
#[inline]
fn alloc_zeroed_atomic_u16_box(n: usize) -> Box<[std::sync::atomic::AtomicU16]> {
    const {
        assert!(std::mem::size_of::<std::sync::atomic::AtomicU16>() == std::mem::size_of::<u16>());
        assert!(std::mem::align_of::<std::sync::atomic::AtomicU16>() == std::mem::align_of::<u16>());
    }
    let raw = Box::into_raw(vec![0u16; n].into_boxed_slice()) as *mut [std::sync::atomic::AtomicU16];
    // SAFETY: `AtomicU16` matches `u16` size/alignment, all-zero bytes are valid, and `raw` came from `Box`.
    unsafe { Box::from_raw(raw) }
}

/// Lowers `opts.roots` and everything they need over `opts.shards` shards started from the state in `cx` and `m`
/// (`main` and the `#[panic_handler]` declared, nothing lowered), then merges the shards' modules after `m`. Adds the
/// shards' counts, stubs (reached from `main` or not) and roots to `st`.
pub(crate) fn run<'a>(
    cx: &mut Cx<'a>,
    m: &mut ModuleBuf,
    dump: &'a Dump<'a>,
    ctx: &concorde_gpu::MetalContext,
    opts: &Opts,
    st: &mut Stats,
    mut ahead: Vec<ModuleBuf>,
) -> R<Lowered> {
    let t0 = Instant::now();
    // Base statics allocated before shards start (`init_func_statics`, rooted `#[used]`/`#[link_section]` statics):
    // queue runtime initializers for any that did not const-evaluate into `cx.static_vals` before freezing `Base`.
    let mut base_statics: Vec<u32> = Vec::with_capacity(cx.static_list.len());
    let mut seen_bs = concorde_cpu::FxSet::default();
    for &(d, _, _) in &cx.static_list {
        if seen_bs.insert(d) {
            base_statics.push(d);
        }
    }
    if let Some(r) = cx.refs.as_deref() {
        for &e in &r.log {
            if let crate::refs::Ev::Static(d) = e
                && seen_bs.insert(d)
            {
                base_statics.push(d);
            }
        }
    }
    for &d in &base_statics {
        if !cx.static_vals.as_ref().is_some_and(|v| v.contains_key(&d)) {
            cx.func_id(m, Key::item(d, vec![]));
        }
    }
    let base = Base::of(m);
    // The shards' modules hold none of the base's ops and blocks (`merge::fork`): to the merge, their base has none.
    let sbase = Base { ops: 0, blocks: 0, ..base };
    // What the shards copy: `m` itself receives the merge.
    let span = trace::span("lower: copy the base");
    let bm = merge::fork(ctx, m, Caps { ops: 1, funcs: base.funcs.max(1), blocks: 1 })?;
    drop(span);
    let n = opts.shards.min(opts.threads).max(1);
    let owners = RootIndex::of(&opts.roots);
    // Each shard's module: the base's functions plus room for its share (lean `MAIN_ONLY_*` when `n_roots == 0` on
    // `<= 200k`-def worlds, scaled for low `n` and giant multi-hundred-crate graphs, bounded by host RAM); made ahead
    // when it fits.
    let caps = shard_caps_for_world_budgeted(base.funcs, n, opts.roots.len(), cx.w.defs.len());
    ahead.retain(|m| {
        m.func_first_op.len() >= caps.funcs && m.ops.len() >= caps.ops && m.block_first_op.len() >= caps.blocks
    });
    // What the entry's start reached (phase A's starting worklist). On a prior lowering the start's references to the
    // prior's functions are not queued: its log has them all, in order (`lower_all`). Always include `m.exports` so
    // `cdylib`/`staticlib` exported roots and their transitive callees are marked reachable in parallel shard mode.
    let start: Vec<u32> = {
        let mut seen = concorde_cpu::FxSet::default();
        let mut out: Vec<u32> = match cx.refs.as_deref() {
            Some(r) => r
                .log
                .iter()
                .filter_map(|e| if let crate::refs::Ev::Func(f) = *e { Some(f) } else { None })
                .filter(|f| seen.insert(*f))
                .collect(),
            None => cx.queue.iter().map(|k| cx.fids[k].0).filter(|f| seen.insert(*f)).collect(),
        };
        for &(_, f) in &m.exports {
            if seen.insert(f) {
                out.push(f);
            }
        }
        out
    };
    // What a later lowering of the same world needs of the start (`Opts::keep`): the shards' shared prefix, and the
    // functions the start declared.
    let keep_start = opts.keep.then(|| {
        let mut base: Vec<(Key, u32)> = cx.fids.iter().map(|(k, f)| (k.clone(), f.0)).collect();
        base.sort_unstable_by_key(|x| x.1);
        (Prefix::of(&cx.lc.tcx.solver.tcx), base)
    });
    // The shards' common interner prefix is this context's interner now: freeze it and the base hash maps once into
    // shared Arc storage so every shard clones them in O(1), and share its types' layouts and resolved instances.
    cx.lc.tcx.solver.tcx.freeze();
    cx.freeze_base_maps();
    let _ = cx.sh.prefix.set(Prefix::of(&cx.lc.tcx.solver.tcx));
    let n_base_ents = cx.lc.tcx.solver.tcx.n_ents();
    let _ = cx.sh.layouts.set(std::sync::Arc::new(concorde_layout::ty::LayoutTable::new(n_base_ents)));
    let _ = cx.sh.clean_shapes.set(alloc_zeroed_atomic_u8_box(n_base_ents));
    let _ = cx.sh.needs_drop.set(alloc_zeroed_atomic_u16_box(n_base_ents));
    let phase = Phase {
        tcx: &cx.lc.tcx.solver.tcx,
        table: cx.lc.tcx.table(),
        fids: &cx.fids,
        queue: &cx.queue,
        strs: &cx.strs,
        vtables: &cx.vtables,
        statics: &cx.statics,
        static_list: &cx.static_list,
        static_vals: &cx.static_vals,
        link_sections: &cx.link_sections,
        empty_section_off: cx.empty_section_off,
        user_krate: cx.user_krate,
        libs: &cx.libs,
        krate_table: &cx.krate_table,
        target: cx.target,
        user_file: &cx.user_file,
        panic_abort: cx.panic_abort,
        user_ovf: cx.user_ovf,
        is_pm_host: cx.is_pm_host,
        opt_mode: cx.opt_mode,
        layout_policy: cx.lc.policy(),
        ptr_tag_certs: cx.lc.tcx.ptr_tag_certs.clone(),
        panic_handler: cx.panic_handler,
        global_alloc: cx.global_alloc,
        locs: &cx.locs,
        sh: &cx.sh,
    };
    let mut jobs: Vec<Option<Job>> = vec![];
    let (base_copy, owners) = (&bm, &owners);
    for i in 0..n {
        let sess = cx.sess.share();
        let (f, w, prov, phase, index, prior) = (cx.f, cx.w, *cx.prov_ref(), &phase, i as u32, cx.prior);
        let module = ahead.pop();
        jobs.push(Some(Job {
            f,
            w,
            dump,
            sess,
            prov,
            phase,
            owners,
            index,
            n_shards: n,
            base: base_copy,
            module,
            ctx,
            caps,
            prior,
        }));
    }
    let jobs = Mutex::new(jobs);
    let pool = Pool::new(n, opts.roots.len());
    let mut claim_order = done::ClaimOrder::default();
    let fault = Fault::default();
    let (outs, outs_ready): (Mutex<Vec<Option<R<Out>>>>, _) =
        (Mutex::new((0..n).map(|_| None).collect()), Condvar::new());
    let mut err: Option<String> = None;
    let mut t_work = 0.0;
    // One shard per thread, started in a tree (each thread start is serial): this thread starts `FAN` threads, each of
    // which starts its share of the others before its own shard.
    let body = |i: usize| {
        let (jobs, outs, outs_ready, pool, fault) = (&jobs, &outs, &outs_ready, &pool, &fault);
        let stage = std::sync::atomic::AtomicU8::new(0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> R<Out> {
            let j = jobs.lock().unwrap_or_else(|e| e.into_inner())[i].take().ok_or("lowering shard: no job")?;
            let mut sh = Shard::new(j)?;
            stage.store(1, Ordering::Relaxed);
            let span = trace::span_with(|| format!("lower: shard {i} work"));
            sh.claim_work(pool, i, opts, fault)?;
            drop(span);
            stage.store(2, Ordering::Relaxed);
            sh.finish()
        }))
        .unwrap_or_else(|p| {
            let stg = match stage.load(Ordering::Relaxed) {
                0 => "setup",
                1 => "claim_work",
                2 => "finish",
                _ => "unknown",
            };
            Err(format_shard_panic(i, stg, &*p))
        });
        if r.is_err() {
            pool.abort();
        }
        outs.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(r);
        outs_ready.notify_all();
    };
    let body = &body;
    std::thread::scope(|s| {
        // The merge writes `m`'s ops and blocks past the base; their pages (fresh memory) are faulted in meanwhile on
        // multi-shard builds (`n > 2`). Skip spawning the extra prefault thread on `<= 2`-shard concurrent `build.rs`
        // processes so they avoid 30 extra OS thread spawns and core contention.
        let pf = (n > 2).then(|| {
            let (ops, blocks) =
                (&mut m.ops.as_mut_slice()[base.ops..], &mut m.block_first_op.as_mut_slice()[base.blocks..]);
            let fault = &fault;
            s.spawn(move || fault.run(ops, blocks))
        });
        ShardWorkers::global().run(n, body, || {
            // Meanwhile, the claims are put in order in geometric batches as they arrive (`ClaimOrder::pull_batch`).
            let mut g = outs.lock().unwrap();
            while g.iter().any(|o| o.is_none()) {
                g = outs_ready.wait_timeout(g, std::time::Duration::from_millis(15)).unwrap().0;
                drop(g);
                claim_order.pull_batch(&pool);
                g = outs.lock().unwrap();
            }
            drop(g);
        });
        t_work = t0.elapsed().as_secs_f64() * 1e3;
        fault.done.store(true, Ordering::Release);
        if let Some(pf) = pf {
            pf.thread().unpark();
        }
    });
    let mut done: Vec<Out> = vec![];
    for o in outs.into_inner().unwrap_or_else(|e| e.into_inner()) {
        match o.unwrap_or_else(|| Err("lowering shard did not finish".into())) {
            Ok(o) => done.push(o),
            Err(e) => err = err.take().or(Some(e)),
        }
    }
    let outs = done;
    if let Some(e) = err {
        return Err(e);
    }
    drop(jobs);
    done::merged(cx, m, ctx, sbase, opts, st, outs, pool, claim_order, bm, &start, &base_statics, keep_start, t0, t_work)
}

/// Targets of the merged module's page faulting (`Fault::run`): ops and blocks past the base the shards hold so far,
/// and the end of the work.
#[derive(Default)]
struct Fault {
    ops: AtomicUsize,
    blocks: AtomicUsize,
    done: AtomicBool,
}

impl Fault {
    /// Faults in the pages of `ops` and `blocks` (fresh, zero-filled memory nothing reads before the merge writes it) up
    /// to the targets as they grow, until `done`: one zero written per page.
    fn run(&self, ops: &mut [Op], blocks: &mut [u32]) {
        let _span = trace::span("lower: fault in the merged module's pages");
        const PAGE: usize = 16384;
        let (mut o, mut b) = (0, 0);
        loop {
            let done = self.done.load(Ordering::Acquire);
            let to = self.ops.load(Ordering::Acquire).min(ops.len());
            while o < to {
                ops[o] = Op::default();
                o += PAGE / std::mem::size_of::<Op>();
            }
            let to = self.blocks.load(Ordering::Acquire).min(blocks.len());
            while b < to {
                blocks[b] = 0;
                b += PAGE / std::mem::size_of::<u32>();
            }
            if done {
                return;
            }
            std::thread::park_timeout(std::time::Duration::from_micros(100));
        }
    }
}

pub(super) fn panic_payload_str(p: &(dyn std::any::Any + Send)) -> &str {
    if let Some(s) = p.downcast_ref::<&str>() {
        s
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.as_str()
    } else {
        ""
    }
}

fn format_shard_panic(shard: usize, stage: &str, p: &(dyn std::any::Any + Send)) -> String {
    let msg = panic_payload_str(p);
    if msg.is_empty() {
        format!("lowering shard {shard} panicked in {stage}")
    } else {
        format!("lowering shard {shard} panicked in {stage}: {msg}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_panic_payload_formats_stage_and_message() {
        let p_str: Box<dyn std::any::Any + Send> = Box::new("index out of bounds: the len is 4 but the index is 4");
        assert_eq!(
            format_shard_panic(3, "finish", &*p_str),
            "lowering shard 3 panicked in finish: index out of bounds: the len is 4 but the index is 4"
        );
        let p_owned: Box<dyn std::any::Any + Send> = Box::new(String::from("function capacity exceeded"));
        assert_eq!(
            format_shard_panic(0, "claim_work", &*p_owned),
            "lowering shard 0 panicked in claim_work: function capacity exceeded"
        );
        let p_other: Box<dyn std::any::Any + Send> = Box::new(42u32);
        assert_eq!(format_shard_panic(1, "setup", &*p_other), "lowering shard 1 panicked in setup");
    }

    #[test]
    fn shard_caps_scales_for_large_graphs_without_changing_std() {
        let std_caps = shard_caps_for(1024, 16, 15_000);
        assert_eq!(std_caps.ops, SHARD_OPS);
        assert_eq!(std_caps.blocks, SHARD_BLOCKS);
        assert_eq!(std_caps.funcs, 1024 + SHARD_FUNCS);

        let med = shard_caps_for(1024, 16, 60_000);
        assert_eq!(med.ops, SHARD_OPS * 2);
        assert_eq!(med.blocks, SHARD_BLOCKS * 2);
        assert_eq!(med.funcs, 1024 + SHARD_FUNCS * 2);

        let bevy = shard_caps_for(4096, 16, 120_000);
        assert_eq!(bevy.ops, SHARD_OPS * 4);
        assert_eq!(bevy.blocks, SHARD_BLOCKS * 4);
        assert_eq!(bevy.funcs, 4096 + SHARD_FUNCS * 4);

        let huge = shard_caps_for(4096, 16, 400_000);
        assert_eq!(huge.ops, SHARD_OPS * 8);
        assert_eq!(huge.blocks, SHARD_BLOCKS * 8);
        assert_eq!(huge.funcs, 4096 + SHARD_FUNCS * 4);

        // Low shard counts (1..=4, e.g. 3-vCPU CI runners) divide total graph budget cleanly without blowing 4M cap.
        let selfhost_1 = shard_caps_for(1024, 1, 90_000);
        assert_eq!(selfhost_1.ops, 1 << 24);
        assert_eq!(selfhost_1.blocks, 1 << 22);
        assert_eq!(selfhost_1.funcs, 1024 + (1 << 19));

        let selfhost_2 = shard_caps_for(1024, 2, 90_000);
        assert_eq!(selfhost_2.ops, 1 << 24);
        assert_eq!(selfhost_2.blocks, 1 << 22);

        let selfhost_4 = shard_caps_for(1024, 4, 90_000);
        assert_eq!(selfhost_4.ops, 1 << 23);
        assert_eq!(selfhost_4.blocks, 1 << 21);

        let bevy_1 = shard_caps_for(4096, 1, 400_000);
        assert_eq!(bevy_1.ops, 1 << 26);
        assert_eq!(bevy_1.blocks, 1 << 24);
        assert_eq!(bevy_1.funcs, 4096 + (1 << 20));

        // Reachability-driven (`n_roots == 0`, `main_only_lower`) uses lean `MAIN_ONLY_*` (`512K` ops/shard for
        // `n >= 4`, `1M` ops/shard for 2–3-shard concurrent `build.rs` crates) on `<= 200k` solver-def worlds
        // (`std` ~120k, `regex`/`tokio`/`serde_derive` ~150–190k) and scales up for `selfhost` (~260k defs ->
        // `eff_roots ~87k`) and `bevy` (~750k defs).
        let main_only = shard_caps_for_world(1024, 16, 0, 180_000);
        assert_eq!(main_only.ops, MAIN_ONLY_OPS);
        assert_eq!(main_only.blocks, MAIN_ONLY_BLOCKS);
        assert_eq!(main_only.funcs, 1024 + MAIN_ONLY_FUNCS);

        let build_rs_2 = shard_caps_for_world(1024, 2, 0, 125_000);
        assert_eq!(build_rs_2.ops, MAIN_ONLY_OPS * 2);
        assert_eq!(build_rs_2.blocks, MAIN_ONLY_BLOCKS * 2);
        assert_eq!(build_rs_2.funcs, 1024 + MAIN_ONLY_FUNCS * 2);
        assert!(2 * caps_bytes(build_rs_2) < SYNC_DROP_MIN_SHARD_BYTES);
        assert!(SYNC_DROP_MIN_DEFS > 190_000 && SYNC_DROP_MIN_DEFS < 260_000);

        let main_only_selfhost = shard_caps_for_world(1024, 16, 0, 260_000);
        assert!(main_only_selfhost.ops >= SHARD_OPS * 2);

        let main_only_ci1 = shard_caps_for_world(1024, 1, 0, 260_000);
        assert!(main_only_ci1.ops >= (1 << 24));
    }

    #[test]
    fn bound_shard_caps_for_ram_keeps_large_worlds_within_budget_without_shrinking_std() {
        const GIB: u64 = 1 << 30;
        // `std` and `MAIN_ONLY` stay 100% untouched on 16 GiB and 64 GiB hosts; 8 GiB bounds 16-shard `std` cleanly.
        let std_caps = shard_caps_for_world(1024, 16, 15_000, 120_000);
        for ram in [16 * GIB, 64 * GIB] {
            let b = bound_shard_caps_for_ram(std_caps, 16, ram);
            assert_eq!(b.ops, std_caps.ops);
            assert_eq!(b.blocks, std_caps.blocks);
        }
        assert!(16 * caps_bytes(bound_shard_caps_for_ram(std_caps, 16, 8 * GIB)) <= shard_ram_budget_bytes(8 * GIB));
        let main_only = shard_caps_for_world(1024, 16, 0, 180_000);
        assert_eq!(bound_shard_caps_for_ram(main_only, 16, 8 * GIB).ops, MAIN_ONLY_OPS);

        // Large worlds (`makima` 300k defs / `bevy` 400k roots) on 16 GiB hosts stay strictly <= 819 MiB total
        // simultaneous Metal buffers (`<= 5%` of host RAM) while retaining >= SHARD_OPS per shard.
        let makima_raw = shard_caps_for_world(4096, 16, 0, 300_000);
        let makima_16g = bound_shard_caps_for_ram(makima_raw, 16, 16 * GIB);
        assert!(16 * caps_bytes(makima_16g) <= shard_ram_budget_bytes(16 * GIB));
        assert!(makima_16g.ops >= SHARD_OPS);

        let bevy_raw = shard_caps_for_world(4096, 16, 400_000, 750_000);
        let bevy_16g = bound_shard_caps_for_ram(bevy_raw, 16, 16 * GIB);
        assert!(16 * caps_bytes(bevy_16g) <= shard_ram_budget_bytes(16 * GIB));
        assert!(bevy_16g.ops >= SHARD_OPS);

        // High-RAM hosts (64 GiB) cap 4.4 GiB down to <= 1.5 GiB.
        let bevy_64g = bound_shard_caps_for_ram(bevy_raw, 16, 64 * GIB);
        assert!(16 * caps_bytes(bevy_64g) <= shard_ram_budget_bytes(64 * GIB));
        assert_eq!(bevy_64g.ops, SHARD_OPS * 2);

        // `need_sync_drop` reclaims large worlds synchronously even at `-O0` while keeping small crates async.
        assert!(!need_sync_drop(false, 180_000, 128 << 20));
        assert!(need_sync_drop(false, 260_000, 0));
        assert!(need_sync_drop(false, 120_000, 300 << 20));
    }
}
