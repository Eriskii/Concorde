//! The world the front makes from the expanded crates (`world_of`: the splice, the inputs of the GPU stages,
//! resolve, the header pass, collect), and the `World` the caller gets from it (`Front::into_world`).

use crate::adapt::CrateMap;
use crate::inputs;
use crate::run::{Front, Options, Timings, ms};
use crate::splice;
use crate::upload;
use concorde_cpu::trace;
use concorde_expand::driver::Expander;
use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_load::Loaded;
use concorde_resolve::Resolved;
use concorde_ty::Lowered;
use std::time::Instant;

/// The crates of a world shared by a program and its macro host (`run_shared`), by their index in `Options::libs`.
/// The libraries are ordered so that the host's crates come first: the host's own libraries, its proc-macro crates
/// (`Options::pm_host_crates`) and its root, then the program's libraries and the stub crates; the user crate is the
/// program's. The host's world is every crate up to and including its root.
#[derive(Clone, Debug)]
pub struct ShareOpts {
    pub host_root: usize,
    /// Per stub crate: its library index and the position of the proc-macro crate it stands for in `pm_host_crates`.
    pub stubs: Vec<(usize, usize)>,
    /// The program's world needs the paths and flat bodies of its own crates' bodies only (its check takes the host's
    /// typed bodies of the others): `World::body_paths` and the side job's second argument say so.
    pub own_bodies_only: bool,
}

/// What a shared world's host build gives back to the front (`run_shared`): the Metal context, the loader's output and
/// the expander, which the program's crates go on with.
pub type HostBack = (MetalContext, Loaded, Expander);

/// The buffers the splice and the GPU stages of a world take: the splice's columns, the token buffers, the type
/// stage's tables (made early and made resident during the expansion, for the first world) and the batches that make
/// them resident.
pub(crate) struct Tail {
    pub cols: splice::Cols,
    pub tb: upload::TokBufs,
    pub reserve: Option<concorde_ty::Reserve>,
    pub warm: Option<(concorde_gpu::PendingBatch, concorde_gpu::PendingBatch)>,
}

/// Upper bound on spliced column capacity for `ex`: includes headroom for synthesized `mod_root` `ITEM_LIST` nodes
/// and glob fn-delegation nodes so `splice` never fails when macro-heavy graphs exceed the initial estimate.
fn splice_need(ex: &Expander) -> usize {
    ex.arena.len() + ex.mod_root.len() + (ex.arena.len() / 16).max(4096)
}

/// Counts nonzero bytes in `b` using 64B/iter branchless AArch64 NEON accumulation (`vminq_u8(v, 1)`).
#[inline]
fn count_nonzero_u8(b: &[u8]) -> usize {
    let n = b.len();
    let mut total = 0usize;
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    if n >= 64 && concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        // SAFETY: all 16-byte loads stay strictly inside `0..n` and NEON is verified.
        unsafe {
            let p = b.as_ptr();
            let v1 = vdupq_n_u8(1);
            // Each lane accumulates at most `1` per 64B step, so up to 240 steps fit without `u8` overflow.
            while i + 64 <= n {
                let mut a0 = vdupq_n_u8(0);
                let mut a1 = vdupq_n_u8(0);
                let mut a2 = vdupq_n_u8(0);
                let mut a3 = vdupq_n_u8(0);
                let limit = (i + 64 * 240).min(n - 63);
                while i < limit {
                    a0 = vaddq_u8(a0, vminq_u8(vld1q_u8(p.add(i)), v1));
                    a1 = vaddq_u8(a1, vminq_u8(vld1q_u8(p.add(i + 16)), v1));
                    a2 = vaddq_u8(a2, vminq_u8(vld1q_u8(p.add(i + 32)), v1));
                    a3 = vaddq_u8(a3, vminq_u8(vld1q_u8(p.add(i + 48)), v1));
                    i += 64;
                }
                let s16 = vaddq_u16(
                    vaddq_u16(vpaddlq_u8(a0), vpaddlq_u8(a1)),
                    vaddq_u16(vpaddlq_u8(a2), vpaddlq_u8(a3)),
                );
                total += vaddlvq_u16(s16) as usize;
            }
        }
    }
    while i < n {
        total += usize::from(b[i] != 0);
        i += 1;
    }
    total
}

/// Tight estimate of live spliced nodes for Metal reserve tables (`concorde_resolve::reserve::Reserve` and
/// `Tail::fresh`'s `concorde_ty::Reserve`, both of which fall back cleanly per buffer on any miss): subtracts
/// `#[cfg]`-dead nodes (`ex.dead`) that `splice` always drops, saving 15–30% wired Metal reserve RAM + wiring ms.
fn live_arena_est(ex: &Expander) -> usize {
    let n = ex.arena.len();
    let n_dead = ex.dead.get(..n).map_or(0, count_nonzero_u8);
    let live = n.saturating_sub(n_dead);
    live + ex.mod_root.len() + (live / 64).max(4096)
}

impl Tail {
    /// Buffers for the expander's arena and tokens as they are now (the second world of a shared build).
    pub(crate) fn fresh(ctx: &MetalContext, ex: &Expander) -> Result<Tail, String> {
        let n = splice_need(ex);
        let res_n = live_arena_est(ex).min(n);
        Ok(Tail {
            cols: splice::Cols::alloc(ctx, n)?,
            tb: upload::TokBufs::alloc(ctx, ex)?,
            reserve: Some(concorde_ty::Reserve::new(ctx, res_n)?),
            warm: None,
        })
    }
}

/// The buffers of the whole world of a shared build (`run_shared`), made while the host's back end runs: the splice's
/// columns, the token buffers and the type stage's tables, allocated for the host's world's size and a margin (the
/// program's crates and its proc macros' outputs come on top; a world that outgrows them allocates again, as
/// `Tail::fresh` does), their pages faulted in on threads of their own, and made resident once the context is back.
/// Made after the host's world instead (`Tail::fresh`), the splice faults the columns in and the type stage's first
/// command buffer waits for the driver to make its tables resident (about 4-7 ms each).
pub(crate) struct NextTail(std::thread::JoinHandle<Result<SendTail, String>>);

/// The parts of a `Tail` on their way from the thread that made them.
struct SendTail(splice::Cols, upload::TokBufs, concorde_ty::Reserve);

// SAFETY: Metal buffers (atomic reference counts, usable from any thread), moved whole; the context they were allocated
// with stays on the thread that made them.
unsafe impl Send for SendTail {}

/// Computes RAM-bounded Metal capacities and prefault touch counts for the shared-world program `NextTail`
/// (allocated beside the host backend). Small proc-macro workspaces keep generous headroom (`6×`/`5×`/`4×`/`4×`),
/// while large graphs (`ld_nodes > 500K` or `ld_tokens > 2.5M`) use lean multipliers and cap total wired Metal
/// reservation to `<= 20%` of `host_mem_bytes` (min 512 MiB) and prefault touches to `<= 10%` (`Cols::alloc` and
/// `TokBufs::fit` grow cleanly on demand if expansion overflows).
pub(crate) fn next_tail_caps(
    n_now: usize,
    nt_now: usize,
    ns_now: usize,
    ld_nodes: usize,
    ld_tokens: usize,
    ld_src: usize,
    host_mem_bytes: u64,
) -> ((usize, usize, usize, usize), (usize, usize, usize)) {
    let large = ld_nodes > 500_000 || ld_tokens > 2_500_000;
    let mut n_cap = if large {
        (n_now + n_now / 2 + (1 << 16)).max(ld_nodes * 30 / 10 + (1 << 16))
    } else {
        (n_now * 2 + (1 << 17)).max(ld_nodes * 6 + (1 << 17))
    };
    let mut nt_cap = if large {
        (nt_now + nt_now / 2 + (1 << 16)).max(ld_tokens * 22 / 10 + (1 << 16))
    } else {
        (nt_now * 2 + (1 << 17)).max(ld_tokens * 5 + (1 << 17))
    };
    let mut ns_cap = if large {
        (ns_now + ns_now / 2 + (2 << 20)).max(ld_src + ld_src * 4 / 10 + (2 << 20))
    } else {
        (ns_now * 2 + (8 << 20)).max(ld_src * 4 + (8 << 20))
    };
    let mut res_cap = if large {
        (n_now + n_now / 3 + (1 << 16)).max(ld_nodes * 24 / 10 + (1 << 16))
    } else {
        (n_now + n_now / 2 + (1 << 16)).max(ld_nodes * 4 + (1 << 16))
    };

    let min_n = (n_now + n_now / 4 + (1 << 16)).max(ld_nodes * 15 / 10 + (1 << 16)).min(n_cap);
    let min_nt = (nt_now + nt_now / 4 + (1 << 16)).max(ld_tokens * 15 / 10 + (1 << 16)).min(nt_cap);
    let min_ns = (ns_now + ns_now / 4 + (1 << 20)).max(ld_src + ld_src / 4 + (1 << 20)).min(ns_cap);

    let budget_bytes = if host_mem_bytes > 0 {
        (host_mem_bytes / 5).clamp(512u64 << 20, crate::run::FRONT_METAL_MAX_BUDGET)
    } else {
        crate::run::FRONT_METAL_MAX_BUDGET
    };
    let want_bytes = crate::run::front_metal_bytes(n_cap, nt_cap, ns_cap);
    if want_bytes > budget_bytes {
        let floor_bytes = crate::run::front_metal_bytes(min_n, min_nt, min_ns);
        if floor_bytes >= budget_bytes {
            n_cap = min_n;
            nt_cap = min_nt;
            ns_cap = min_ns;
        } else {
            let extra_want = want_bytes - floor_bytes;
            let extra_allow = budget_bytes - floor_bytes;
            n_cap = min_n + (((n_cap - min_n) as u128 * extra_allow as u128) / extra_want as u128) as usize;
            nt_cap = min_nt + (((nt_cap - min_nt) as u128 * extra_allow as u128) / extra_want as u128) as usize;
            ns_cap = min_ns + (((ns_cap - min_ns) as u128 * extra_allow as u128) / extra_want as u128) as usize;
        }
    }
    res_cap = res_cap.min(n_cap);

    let (mut n_touch, mut nt_touch, mut ns_touch) = if large {
        (
            (n_now + n_now / 4 + (1 << 16)).max(ld_nodes * 16 / 10 + (1 << 16)).min(n_cap),
            (nt_now + nt_now / 4 + (1 << 16)).max(ld_tokens * 15 / 10 + (1 << 16)).min(nt_cap),
            (ns_now + ns_now / 8 + (1 << 20)).max(ld_src + ld_src / 4 + (1 << 20)).min(ns_cap),
        )
    } else {
        (
            (n_now + n_now / 2 + (1 << 16)).max(ld_nodes * 3 + (1 << 16)).min(n_cap),
            (nt_now + nt_now / 2 + (1 << 16)).max(ld_tokens * 2 + (1 << 16)).min(nt_cap),
            (ns_now + ns_now / 2 + (2 << 20)).max(ld_src * 3 / 2 + (2 << 20)).min(ns_cap),
        )
    };
    let touch_budget = budget_bytes / 2;
    let touch_bytes = crate::run::front_metal_bytes(n_touch, nt_touch, ns_touch);
    if touch_bytes > touch_budget && touch_bytes > 0 {
        n_touch = ((n_touch as u128 * touch_budget as u128) / touch_bytes as u128) as usize;
        nt_touch = ((nt_touch as u128 * touch_budget as u128) / touch_bytes as u128) as usize;
        ns_touch = ((ns_touch as u128 * touch_budget as u128) / touch_bytes as u128) as usize;
    }
    ((n_cap, nt_cap, ns_cap, res_cap), (n_touch, nt_touch, ns_touch))
}

impl NextTail {
    /// `(cap, touch)` for nodes, tokens, and source bytes after the host's world `ex`: generous virtual capacity on
    /// small proc-macro crates and RAM-bounded caps on large graphs so `NextTail` never over-wires multi-GiB buffers
    /// beside the host backend (`Cols::alloc` and `TokBufs::fit` grow cleanly on actual overflow).
    pub(crate) fn size_after(ex: &Expander, ld: &Loaded) -> ((usize, usize, usize, usize), (usize, usize, usize)) {
        next_tail_caps(
            ex.arena.len(),
            ex.toks.len(),
            ex.src.base.len() + ex.src.ext.len(),
            ld.n_nodes,
            ld.n_tokens,
            ld.src_len,
            concorde_cpu::host_memory_bytes(),
        )
    }

    /// Starts making the buffers for `(cap, touch)` (`size_after`).
    pub(crate) fn start(size: ((usize, usize, usize, usize), (usize, usize, usize))) -> NextTail {
        let ((n_cap, nt_cap, ns_cap, res_cap), (n_touch, nt_touch, ns_touch)) = size;
        NextTail(std::thread::spawn(move || {
            let _span = trace::span("front: the whole world's buffers (beside the host's back end)");
            // A context of this thread's own (the device's, from the boot) to allocate with.
            let ctx = MetalContext::empty()?;
            let cols = splice::Cols::alloc(&ctx, n_cap)?.prefault_async(n_touch);
            let tb = upload::TokBufs::alloc_cap(&ctx, nt_cap, ns_cap)?.prefault_async(nt_touch, ns_touch);
            let reserve = concorde_ty::Reserve::new(&ctx, res_cap)?;
            let t = SendTail(cols.join(), tb.join(), reserve);
            Ok(t)
        }))
    }

    /// The buffers (their residency started on `ctx`), or `None` (`Tail::fresh` then).
    pub(crate) fn finish(self, ctx: &MetalContext) -> Option<Tail> {
        let SendTail(cols, tb, reserve) = self.0.join().ok()?.ok()?;
        let (tw, tbytes) = tb.columns();
        let words: Vec<&GpuBuffer<u32>> = cols.columns().into_iter().chain(tw).collect();
        let warm = upload::make_resident(ctx, &words, &tbytes, &[]).ok()?;
        let warm_tables = upload::make_resident(ctx, &[], &[], reserve.buffers()).ok()?;
        drop(words);
        Some(Tail { cols, tb, reserve: Some(reserve), warm: Some((warm, warm_tables)) })
    }
}

/// The rest of the front once the crates `..limit` (all with `None`) are expanded: the splice of those crates, the
/// inputs of the GPU stages, resolve, the header pass (or every body's paths) and collect, with `side` over the
/// expander beside them. `rounds`: the item rounds the expansion took.
#[allow(clippy::too_many_arguments)]
pub(crate) fn world_of<R: Send, S: Fn(&Expander, Option<u16>) -> R + Sync>(
    opts: &Options,
    t0: Instant,
    ctx: MetalContext,
    ld: Loaded,
    map: CrateMap,
    mut ex: Expander,
    mut tm: Timings,
    tail: Tail,
    rounds: usize,
    crates: (Option<usize>, Option<u16>),
    awake: Option<concorde_gpu::awake::Awake>,
    spliced_prefix: Option<&splice::SplicedPrefixView<'_>>,
    side: &S,
) -> Result<(Front, R), String> {
    // The crates spliced (`..limit`, all with `None`), and the first crate whose bodies get their paths (all with `None`).
    let (limit, own) = crates;
    let Tail { cols, tb, reserve, warm } = tail;
    let mut reserve = reserve;
    let unresolved_calls = ex.pending_calls();
    // Free per-worker DFS expansion lanes and matcher scratch before `splice`/`resolve`/`collect`/`check` peak RSS.
    ex.release_scratch();
    // The token columns and the sources are final: copy them into Metal buffers on worker threads while this thread
    // splices.
    let t = Instant::now();
    let span = trace::span("front: names, upload prep");
    let nm = inputs::intern_names(&mut ex);
    if let Some((warm, warm_tables)) = warm {
        warm.wait()?;
        warm_tables.wait()?;
    }
    // The resolver's limit-sized tables, for a tight upper bound of the spliced arena (`need`, not the oversized
    // pre-allocation `est`), made resident while the CPU splices (the GPU is idle then): otherwise the resolver's
    // first command buffer waits for them. Skipped when `CONCORDE_DEFER_GPU_LOCK=1` is set so the GPU lock isn't
    // acquired until `resolve`.
    let defer_gpu_lock = std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1");
    let need = splice_need(&ex);
    let resolve_need = live_arena_est(&ex).min(need);
    let n_crates_res = limit.unwrap_or(ex.crates.len()).min(ex.crates.len()) + 1;
    let (resolve_reserve, resolve_warm) = if defer_gpu_lock {
        // Without residency overlap, let `resolve_headers_begin_reserved` allocate tight `merged.n`-sized tables once.
        (None, None)
    } else {
        let rr = concorde_resolve::reserve::Reserve::new(&ctx, resolve_need, n_crates_res)?;
        let rw = upload::make_resident(&ctx, &[], &[], rr.buffers())?;
        (Some(rr), Some(rw))
    };
    let mut tb = tb.fit(&ctx, &ex)?;
    let tasks = tb.tasks(&ex);
    let cols = if cols.cap() < need {
        // Drop the undersized 7-column Metal buffer set before allocating the larger one to avoid 2× peak RSS.
        drop(cols);
        splice::Cols::alloc(&ctx, need)?
    } else {
        cols
    };
    tm.stage = ms(t);
    drop(span);
    let (mut merged, cols) = upload::overlapped(tasks, || {
        let t = Instant::now();
        let _span = trace::span("front: splice");
        let r = match spliced_prefix {
            Some(pfx) => splice::splice_with_prefix(&ex, &ld, &map, cols, limit, pfx),
            None => splice::splice(&ex, &ld, &map, cols, limit),
        };
        tm.splice = ms(t);
        r
    })?;
    let cfg_attr = merged.cfg_attr;
    tm.overlap_wait = ms(t) - tm.stage - tm.splice;
    let t = Instant::now();
    let span = trace::span("front: stage inputs");
    let staged = inputs::stage(&ctx, &ex, &nm, &merged, cols, tb)?;
    if let Some(rw) = resolve_warm {
        rw.wait()?;
    }
    drop(span);
    // From here on the expander is only read until it moves into `Front`, after the side job is joined; resolve, body
    // paths and collect mostly wait for the GPU meanwhile. (Started before the splice, the job slowed the splice down
    // from about 11 to 17-21 ms: both allocate and fault in memory.)
    let side = crate::side::Side::start(&ex, move |e: &Expander| side(e, own));
    // The bodies whose paths are made (`World::body_paths`): with `own`, those of its crates on (the last ones).
    let path_leaves: Option<Vec<u32>> = own.and_then(|c| merged.range.get(c as usize)).map(|r| {
        let lo = r.0;
        merged.body_leaves.iter().copied().filter(|&l| l >= lo).collect()
    });
    tm.stage += ms(t);

    // Every body's paths, and the records of type paths merged into the header path table, so the headers of items
    // declared inside bodies resolve in collect. With `Options::defer_body_paths` the caller makes them after collect
    // (`World::body_paths`), and the front runs only the header pass here: the records of the type paths and trait
    // bounds outside item-free body subtrees (all collect reads of the bodies), merged; resolve, the header pass and
    // collect then run as one chain of command buffers (`chain.rs`). Without the deferral the header pass would only
    // add its own time, so the full pass runs here, before collect. `CONCORDE_FRONT_BODY_PATHS=0` leaves both out (the
    // first runs of a changed body kernel on small inputs, GPU safety rule 0).
    let body_on = opts.bodies && std::env::var_os("CONCORDE_FRONT_BODY_PATHS").is_none_or(|v| v != "0");
    let body_paths_deferred = body_on && opts.defer_body_paths;
    let (resolved, lowered, body_paths, body_paths_pending) = if body_paths_deferred {
        let reserves = (resolve_reserve, reserve.take().unwrap());
        let c =
            crate::chain::resolve_and_collect(&ctx, &staged, &merged, path_leaves.as_deref(), reserves, awake, &mut tm)?;
        trace_resolve(&ex, &merged, &c.resolved, tm.resolve);
        (c.resolved, c.lowered, None, c.bodies)
    } else {
        drop(resolve_reserve);
        let t = Instant::now();
        let span = trace::span("front: resolve");
        let resolved = concorde_resolve::resolve_headers(&ctx, &staged.resolve_input())?;
        drop(span);
        tm.resolve = ms(t);
        trace_resolve(&ex, &merged, &resolved, tm.resolve);
        let mut body_paths = None;
        if body_on {
            let t = Instant::now();
            let _span = trace::span("front: body paths");
            let arena = staged.arena();
            let hyg = staged.resolve_input().hygiene;
            body_paths = Some(resolved.resolve_bodies(&ctx, &arena, hyg, &merged.body_leaves, true)?);
            tm.body_resolve = ms(t);
        }
        let t = Instant::now();
        let _span = trace::span("front: collect");
        let lowered = concorde_ty::lower_headers_reserved(&ctx, &staged.ty_input(&resolved), reserve.take().unwrap())?;
        tm.collect = ms(t);
        drop(awake);
        (resolved, lowered, body_paths, None)
    };
    // Under burst-locked `CONCORDE_DEFER_GPU_LOCK=1` (concurrent Cargo `build.rs` processes), release the cross-process
    // GPU lock the instant `resolve + collect` retires (when no GPU `body_paths_pending` flight remains) instead of
    // holding it across `side.join()`, `bg_drop.join()`, `duplicate_defs()`, and `Front::into_world()`.
    // Release idle `resolve`/`collect` Metal scratch buffers immediately once no GPU `body_paths_pending` flight
    // remains so `ScratchPool` never carries hundreds of MiB of `IOAccelerator` buffers into `tables`/`check`/`lower`.
    let gpu_body_paths_in_flight =
        body_paths_pending.as_ref().is_some_and(|b| b.ready_ref().is_none());
    if !gpu_body_paths_in_flight {
        drop(ctx.take_scratch());
    }
    if defer_gpu_lock && !gpu_body_paths_in_flight {
        concorde_gpu::release_lock_when_idle();
    }
    let w = Instant::now();
    let side = {
        let _span = trace::span("front: wait for the side job");
        match side.join() {
            Ok(s) => s,
            Err(e) => {
                if let Some(b) = body_paths_pending {
                    b.abandon();
                }
                return Err(e);
            }
        }
    };
    tm.side_wait = ms(w);
    // Join splice/expander background drop and prefault threads now (they ran during the 25+ ms resolve/collect/side
    // window, so joining costs ~0 ms and guarantees zero detached threads survive past `front`).
    merged.bg_drop.join();
    ex.join_bg_drops();
    if let Err(e) = crate::errors::duplicate_defs(&ex, &map, &staged, &resolved) {
        if let Some(b) = body_paths_pending {
            b.abandon();
        }
        return Err(e);
    }
    tm.total = ms(t0);
    let diags = ex.diags.clone();
    let front = Front {
        ctx,
        ld,
        map,
        ex,
        merged,
        staged,
        resolved,
        lowered,
        cfg_attr,
        rounds,
        body_paths,
        body_paths_deferred,
        body_paths_pending,
        path_leaves,
        unresolved_calls,
        diags,
        timings: tm,
        is_final_world: limit.is_none(),
    };
    Ok((front, side))
}

/// `CONCORDE_FRONT_TRACE`: the resolver's counts; with `imports`, the imports (not globs) that found nothing in any
/// namespace.
fn trace_resolve(ex: &Expander, merged: &splice::Merged, r: &Resolved, resolve_ms: f64) {
    use concorde_resolve::consts::{ABSENT, imp, slot, st};
    if !trace::front("") {
        return;
    }
    let sa = r.status.as_slice();
    eprintln!(
        "[front] resolve {resolve_ms:.1} ms; nodes {}, defs {}, imports {}, paths {}, unresolved {}, ambiguous {}, \
         duplicates {}, overflow {}",
        merged.n,
        r.n(slot::DEFS),
        r.n(slot::IMPORTS),
        r.n(slot::PATHS),
        sa[st::UNRESOLVED],
        sa[st::AMBIGUOUS],
        sa[st::DUPLICATES],
        sa[st::OVERFLOW]
    );
    if trace::front("imports") {
        let none = |i: &concorde_resolve::output::Import| i.res.iter().all(|&x| x == 0 || x == ABSENT);
        for i in r.imports().iter().filter(|i| i.flags & imp::GLOB == 0 && none(i)) {
            let segs: Vec<String> =
                i.segs.iter().map(|&s| String::from_utf8_lossy(ex.syms.text(&ex.src, s)).into_owned()).collect();
            eprintln!("[front] unresolved import {} in crate {}: {}", i.index, i.krate, segs.join("::"));
        }
    }
}

/// The world but its Metal context (`World::into_parts`): held to be freed, or (the host's world of a shared build,
/// `run_shared`) to give the expander and the loader's output back to the front.
pub struct WorldRest(Box<RestParts>);

type RestParts = (
    concorde_resolve::harness::Corpus,
    Resolved,
    Lowered,
    Expander,
    Loaded,
    Option<concorde_resolve::bodies::BodyRes>,
    Vec<u32>,
    Option<(Vec<u32>, Option<crate::compat::HygieneCols>)>,
);

/// A part of a `WorldRest` on its way to the thread that frees it.
struct Part<T>(T);

// SAFETY: the world is held only to be freed (`World::into_parts`): each part is dropped by one thread and touched by
// no other, and Metal objects may be released on any thread.
unsafe impl<T> Send for Part<T> {}

impl WorldRest {
    /// Frees the world, its parts at once on threads of their own (the staged corpus, the resolver's tables and the
    /// type stage's tables are mostly Metal buffers, whose release is the kernel's work; the expander and the loader
    /// are heap), and returns when all are freed: 4.6-6.6 ms instead of 7.6-10.5 ms one after the other (std hello,
    /// beside code generation and the other freeing threads, load 15; docs/SPEED.md, "Exit").
    pub fn free(self) {
        let (corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred) = *self.0;
        let (a, b, c, d, e) = (Part(corpus), Part(resolved), Part(lowered), Part(ex), Part(ld));
        let rest = (bodies, merged_old, deferred);
        let caps = concorde_cpu::Capabilities::global();
        if caps.pinned && caps.cpu_threads <= 2 {
            std::thread::scope(|s| {
                s.spawn(move || drop((a, b, c)));
                drop((d, e, rest));
            });
        } else {
            std::thread::scope(|s| {
                s.spawn(move || drop(a));
                s.spawn(move || drop(b));
                s.spawn(move || drop(c));
                s.spawn(move || drop(d));
                s.spawn(move || drop(e));
                drop(rest);
            });
        }
    }

    /// The expander and the loader's output, which the front of a shared build goes on with (`run_shared`); the rest
    /// is freed on a tracked background thread joined when the program's `front` finishes.
    pub fn into_front(self) -> (Expander, Loaded) {
        let (corpus, resolved, lowered, mut ex, ld, bodies, merged_old, deferred) = *self.0;
        let rest = Part((corpus, resolved, lowered, bodies, merged_old, deferred));
        ex.push_bg_drop(std::thread::spawn(move || drop(rest)));
        (ex, ld)
    }
}

pub struct World {
    pub ctx: MetalContext,
    pub corpus: concorde_resolve::harness::Corpus,
    pub resolved: Resolved,
    pub lowered: Lowered,
    pub ex: Expander,
    pub ld: Loaded,
    pub timings: Timings,
    /// Milliseconds spent moving the buffers into the `Corpus` (`compat`).
    pub compat_ms: f64,
    /// The resolved paths of every body (`Options::bodies`), and the expander node of every arena node
    /// (`Merged::old`), which maps the records' arena nodes back to the expander's.
    pub bodies: Option<concorde_resolve::bodies::BodyRes>,
    pub merged_old: Vec<u32>,
    /// What `body_paths` reads with `Options::defer_body_paths`: the body leaves and (until consumed) the hygiene
    /// Metal columns (`tok_ctx` + `ctx_crate`, `110–300+ MiB`). Wrapped in `RefCell` so `body_paths()` drops them
    /// immediately upon completion instead of keeping them wired through `check`/`lower`/`opt`/`codegen`.
    deferred: std::cell::RefCell<Option<(Vec<u32>, Option<crate::compat::HygieneCols>)>>,
    /// Every body's paths started in the front (`Front::body_paths_pending`), taken by `body_paths`.
    pending: std::cell::RefCell<Option<concorde_resolve::chained::BodiesBegun>>,
}

impl Front {
    /// The target platform this front build compiled for.
    pub fn target(&self) -> concorde_load::TargetSpec {
        self.ld.target()
    }

    pub fn into_world(mut self) -> Result<World, String> {
        let t = Instant::now();
        // `duplicate_defs` already ran before `Front` was returned; release `eperm` + `pre_val` before `prep`/`check`.
        self.resolved.release_dup_scratch();
        // On final worlds (after any `FrontSnapshot::capture_from_front(&front)` call has had a chance to run, and
        // never on `run_shared`'s intermediate host world), release pre-front item-only state (`odd_attrs`,
        // `mod_resolver`, `linked`, `unlinked`, `last`) now while keeping `by_name`/`local_defs`/`exports`/`renames`
        // intact for post-front `prepare_sig_consts` (which then calls `ex.release_if_final()`).
        if self.is_final_world {
            self.ex.mark_final_world();
        }
        let (corpus, hyg) = crate::compat::corpus(&self.ctx, &self.ex, &self.ld, self.staged)?;
        let leaves = self.path_leaves.unwrap_or(self.merged.body_leaves);
        // When `body_paths_pending` already finished on the CPU twin (`ready_ref().is_some()`), `body_paths()`
        // returns those records directly without reading `hyg`: drop `tok_ctx` + `ctx_crate` (`110–300+ MiB`) now!
        let pending_ready = self.body_paths_pending.as_ref().is_some_and(|b| b.ready_ref().is_some());
        let deferred = self.body_paths_deferred.then(|| (leaves, (!pending_ready).then_some(hyg)));
        Ok(World {
            ctx: self.ctx,
            corpus,
            resolved: self.resolved,
            lowered: self.lowered,
            ex: self.ex,
            ld: self.ld,
            timings: self.timings,
            compat_ms: ms(t),
            bodies: self.body_paths,
            merged_old: self.merged.old,
            deferred: std::cell::RefCell::new(deferred),
            pending: std::cell::RefCell::new(self.body_paths_pending),
        })
    }
}

impl World {
    /// The target platform this world was compiled for.
    pub fn target(&self) -> concorde_load::TargetSpec {
        self.ld.target()
    }

    /// The Metal context, and the rest of the world to free, for a caller that still uses the context while another
    /// thread frees the rest: the expander's columns, the staged corpus and the resolver's and the type stage's tables
    /// are about 1 GB, which the kernel's teardown at exit would otherwise walk.
    pub fn into_parts(self) -> (MetalContext, WorldRest) {
        let World { ctx, corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred, .. } = self;
        (ctx, WorldRest(Box::new((corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred.into_inner()))))
    }

    /// With `Options::defer_body_paths`: every body's paths (`Resolved::resolve_bodies`, about 20 ms of GPU time), for
    /// `World::bodies`; `None` otherwise. Call it on the thread that owns the Metal context. It only reads the arena,
    /// the hygiene columns and the resolver's tables (no merge: the header path table keeps its `IN_BODY`
    /// placeholders for the type paths of item-free body subtrees, which collect skipped and nothing after the front
    /// reads), so other threads may read the world meanwhile (`concorde_check::prep::prepare_world_beside`).
    /// Consumes and drops the deferred `HygieneCols` (`tok_ctx` + `ctx_crate`, `110–300+ MiB` of Metal shared memory)
    /// immediately upon completion so they never stay wired through `check`/`lower`/`opt`/`codegen`.
    pub fn body_paths(&self) -> Result<Option<concorde_resolve::bodies::BodyRes>, String> {
        let Some((leaves, h)) = self.deferred.borrow_mut().take() else { return Ok(None) };
        let _span = trace::span("front: body paths (deferred)");
        let hyg = h.as_ref().map(|h| concorde_resolve::Hygiene {
            tok_ctx: &h.tok_ctx,
            ctx_crate: &h.ctx_crate,
            n_ctx: h.n_ctx,
        });
        let arena = self.corpus.input().arena;
        let res = if let Some(b) = self.pending.borrow_mut().take() {
            b.finish(&self.resolved, &arena, hyg, &leaves).map(Some)
        } else {
            self.resolved.resolve_bodies(&self.ctx, &arena, hyg, &leaves, false).map(Some)
        };
        drop((leaves, h));
        // Body-paths GPU batch is retired; release any idle Metal scratch buffers immediately before `check`/`lower`.
        drop(self.ctx.take_scratch());
        res
    }
}

#[cfg(test)]
mod tests {
    use super::next_tail_caps;
    use crate::run::front_metal_bytes;

    #[test]
    fn wave134_next_tail_caps_bounds_large_shared_builds_and_keeps_small_headroom() {
        let gib = 1u64 << 30;
        // 1. Giant shared-world proc-macro workspace (12M nodes, 65M tokens, 180 MiB src) on a 16 GiB Mac:
        //    previously allocated ~10+ GiB unbounded and touched ~3.4 GiB; now bounded <= 20% cap & <= 10% touch!
        let ((n_cap, nt_cap, ns_cap, res_cap), (n_touch, nt_touch, ns_touch)) =
            next_tail_caps(8_000_000, 40_000_000, 120 << 20, 12_000_000, 65_000_000, 180 << 20, 16 * gib);
        let cap_bytes = front_metal_bytes(n_cap, nt_cap, ns_cap);
        let touch_bytes = front_metal_bytes(n_touch, nt_touch, ns_touch);
        assert!(cap_bytes <= 16 * gib / 5 + 64, "cap {} MiB exceeded 20% of 16 GiB", cap_bytes >> 20);
        assert!(touch_bytes <= 16 * gib / 10 + 64, "touch {} MiB exceeded 10% of 16 GiB", touch_bytes >> 20);
        assert!(res_cap <= n_cap);
        assert!(n_touch <= n_cap && nt_touch <= nt_cap && ns_touch <= ns_cap);

        // 2. Small proc-macro crate (200K nodes, 1M tokens, 4 MiB src) keeps generous 6×/5×/4×/4× headroom.
        let ((sn, snt, sns, sres), (stn, stnt, stns)) =
            next_tail_caps(300_000, 1_500_000, 6 << 20, 200_000, 1_000_000, 4 << 20, 16 * gib);
        assert_eq!(sn, 200_000 * 6 + (1 << 17));
        assert_eq!(snt, 1_000_000 * 5 + (1 << 17));
        assert_eq!(sns, (4 << 20) * 4 + (8 << 20));
        assert_eq!(sres, 200_000 * 4 + (1 << 16));
        assert!(stn <= sn && stnt <= snt && stns <= sns);

        // 3. Wave 141: on 128 GiB hosts, large shared builds still obey `FRONT_METAL_MAX_BUDGET` (`2.5 GiB`) and
        //    use lean zero-copy multipliers (`3.0×`/`2.2×`/`1.4×`).
        let ((bn, bnt, bns, _), _) =
            next_tail_caps(8_000_000, 40_000_000, 120 << 20, 12_000_000, 65_000_000, 180 << 20, 128 * gib);
        let bbytes = front_metal_bytes(bn, bnt, bns);
        assert!(
            bbytes <= crate::run::FRONT_METAL_MAX_BUDGET + 64,
            "128 GiB next_tail cap must obey 2.5 GiB ceiling, got {} MiB",
            bbytes >> 20
        );
    }

    #[test]
    fn wave141_live_arena_est_excludes_cfg_dead_nodes() {
        let mut ex = concorde_expand::driver::Expander::new(concorde_expand::driver::ExpandInput {
            toks: Default::default(),
            src: concorde_expand::tok::Source::new(vec![]),
            syms: concorde_expand::tok::Symbols::new(vec![], vec![]),
            arena: concorde_expand::arena::Arena {
                head: vec![0; 100_000],
                parent: vec![0; 100_000],
                size: vec![1; 100_000],
                tok_lo: vec![0; 100_000],
                tok_hi: vec![0; 100_000],
                payload: vec![0; 100_000],
            },
            crates: vec![],
        });
        ex.dead = vec![0u8; 100_000];
        for d in &mut ex.dead[..30_000] {
            *d = 1;
        }
        let est = super::live_arena_est(&ex);
        assert_eq!(est, 70_000 + 4096);
        assert!(est < super::splice_need(&ex));
    }

    #[test]
    fn wave120_count_nonzero_u8_neon_matches_scalar() {
        for n in [0usize, 1, 15, 63, 64, 65, 191, 192, 193, 64 * 240 + 73] {
            let buf: Vec<u8> = (0..n).map(|i| match i % 7 { 0 => 1, 3 => 2, 5 => 0xFF, _ => 0 }).collect();
            let want = buf.iter().filter(|&&x| x != 0).count();
            assert_eq!(super::count_nonzero_u8(&buf), want, "n={n}");
        }
    }
}
