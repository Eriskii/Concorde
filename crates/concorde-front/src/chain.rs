//! Resolve, the header pass and collect as one chain of command buffers (with `Options::defer_body_paths`).
//!
//! The three stages read each other's tables only on the GPU: the header pass reads the resolver's tables and its def
//! count (copied into its parameters on the GPU), collect reads the resolver's counts and the header path table the
//! header pass merged into, both through indirect dispatch. So all three are encoded and committed back to back
//! (`resolve_headers_begin`, `Resolved::body_heads_begin`, `lower_headers_begin`) and the GPU runs them without a CPU
//! round trip between them; the driver makes each later buffer resident while the earlier ones run. Only then does
//! this thread wait, stage by stage.
//!
//! The chain is valid if the resolver's first command buffer was its last (the std graph needs 4 of its 8 import
//! rounds). If it needed more rounds, the lenient pass or a retry with larger work lists, its header path table was
//! written again after the chain read it (`res_paths` rewrites every header path, so a stale merge does not survive):
//! the header pass and collect are then run again on the final tables, as without the chain.
//!
//! Every body's paths, which the caller waits for after the front (`World::body_paths`), are started here too, so the
//! GPU goes on to them right after collect: their counting pass reads the arena only and is committed right after the
//! resolver (whose encoding is shorter: the chain's GPU work starts sooner), where it runs beside it (Metal runs two command buffers of a queue at once when neither may
//! write a buffer the other binds, `concorde-gpu/examples/queues.rs`); their paths pass is committed once the
//! resolver's tables are final and reads collect's status words first, so it starts when collect is done
//! (`Resolved::body_paths_begin`: beside collect it made collect as slow as itself). The largest bodies (`CPU_SHARE`
//! of the body nodes) are resolved by the CPU twin instead, on this thread while the GPU runs collect (the CPU is idle
//! then): the GPU pass is one thread per body and takes as long as its longest walks, so without them it ends sooner
//! (`concorde_resolve::chained::BodySplit`).

use crate::inputs::Staged;
use crate::run::{Timings, ms};
use crate::splice::Merged;
use concorde_cpu::trace;
use concorde_gpu::MetalContext;
use concorde_resolve::bodies::BodyCount;
use concorde_resolve::chained::{BodiesBegun, BodySplit, HeadsBegun};
use concorde_resolve::{ResolveBegun, Resolved};
use concorde_ty::{LowerBegun, Lowered, Reserve};
use std::time::Instant;

/// Whether to resolve all body paths on the CPU twin immediately after `resolve` finishes (overlapping both
/// `body_heads` and `collect` on the GPU, avoiding GPU `body_count`/`body_paths` dispatches and `BodySplit::merge`
/// so `World::body_paths()` returns in `0.0 ms`).
///
/// Always enabled under burst-locked `CONCORDE_DEFER_GPU_LOCK=1` (concurrent Cargo `build_script_build` processes,
/// whose thread count is capped to 2–4 so GPU `body_paths` behind `collect` would otherwise hold `concorde-gpu.lock`
/// across `front -> into_world -> tables`) and for small crates (`n_bodies <= 256`, `< 1 ms` on CPU).
fn cpu_only_body_paths(defer_gpu_lock: bool, n_bodies: usize) -> bool {
    if defer_gpu_lock || n_bodies <= 256 {
        return true;
    }
    !concorde_cpu::is_beside() && concorde_cpu::Capabilities::global().cpu_threads >= 8
}

/// Share of body nodes routed to the CPU twin when using the split CPU+GPU path (beside a macro host or `< 8` cores).
fn cpu_share() -> u32 {
    let threads = concorde_cpu::Capabilities::global().cpu_threads as u32;
    (threads * 2).clamp(10, 20)
}

/// The twin's threads, from discovered or pinned CPU parallelism.
fn twin_threads() -> usize {
    let caps = concorde_cpu::Capabilities::global();
    if caps.pinned {
        caps.cpu_threads.max(1)
    } else {
        caps.cpu_threads.saturating_sub(2).clamp(1, 16)
    }
}

/// What the chain made: the resolver's tables, collect's, and every body's paths in flight (if started).
pub struct Chained {
    pub resolved: Resolved,
    pub lowered: Lowered,
    pub bodies: Option<BodiesBegun>,
}

/// What the chain committed and has not waited for yet. On an early return (an error) `Drop` waits for all of it:
/// the front never leaves work on the GPU behind a failure.
#[derive(Default)]
struct InFlight {
    count: Option<BodyCount>,
    resolve: Option<ResolveBegun>,
    heads: Option<HeadsBegun>,
    lowering: Option<LowerBegun>,
    bodies: Option<BodiesBegun>,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Some(c) = self.count.take() {
            c.abandon();
        }
        if let Some(r) = self.resolve.take() {
            r.abandon();
        }
        if let Some(h) = self.heads.take() {
            h.abandon();
        }
        if let Some(l) = self.lowering.take() {
            l.abandon();
        }
        if let Some(b) = self.bodies.take() {
            b.abandon();
        }
    }
}

/// Resolve (its tables from `reserves.0` where they fit), then the header pass over `merged.body_leaves` (merged into
/// the header path table), then collect (its tables from `reserves.1`), as one chain, with every body's paths queued
/// behind; fills `tm.resolve`, `tm.head_resolve` and `tm.collect` with the time
/// from the start (or the previous stage's end) until each stage's results were in.
/// `path_leaves`: the bodies whose paths are made, if not all of `merged.body_leaves` (the header pass reads them all).
pub fn resolve_and_collect(
    ctx: &MetalContext,
    staged: &Staged,
    merged: &Merged,
    path_leaves: Option<&[u32]>,
    reserves: (Option<concorde_resolve::reserve::Reserve>, Reserve),
    awake: Option<concorde_gpu::awake::Awake>,
    tm: &mut Timings,
) -> Result<Chained, String> {
    let (resolve_reserve, reserve) = reserves;
    let t = Instant::now();
    let (rin, arena, flags, leaves, head_leaves) =
        (staged.resolve_input(), staged.arena(), &staged.node_flags, &merged.body_leaves, &merged.head_leaves);
    let paths = path_leaves.unwrap_or(leaves);
    let defer_gpu_lock = std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1");
    let cpu_all = cpu_only_body_paths(defer_gpu_lock, paths.len());
    // When running body paths on the CPU twin (`cpu_all`) and there are many body-header leaves (`> 256`, e.g.
    // `rustc-main` where GPU `res_head_paths` can exhaust its fuel pool and abandon speculative `collect`), resolve
    // headers first, run the bit-exact CPU twin `resolve_body_heads_cpu` (~3 ms on 16 cores), then commit `collect`
    // and overlap `body_paths_cpu` behind it. Burst-locked `build.rs` builds (`CONCORDE_DEFER_GPU_LOCK=1`, even
    // though `std`'s prefix has `> 256` head leaves) and small crates (`<= 256` head leaves) keep the zero-gap
    // back-to-back GPU chain (`resolve -> heads -> collect`) to overlap buffer residency wiring with `resolve` and
    // minimize cross-process `concorde-gpu.lock` hold time.
    if !defer_gpu_lock && cpu_all && head_leaves.len() > 256 {
        let span = trace::span("front: chain: commit resolve");
        let (resolved, begun) = concorde_resolve::resolve_headers_begin_reserved(ctx, &rin, resolve_reserve)?;
        drop(span);
        let span = trace::span("front: resolve");
        let (resolved, _) = begun.finish(ctx, &rin, resolved)?;
        drop(span);
        tm.resolve = ms(t);
        let t = Instant::now();
        let span = trace::span("front: header paths (CPU twin)");
        resolved.resolve_body_heads_cpu(&arena, rin.hygiene, flags, head_leaves, twin_threads())?;
        drop(span);
        tm.head_resolve = ms(t);
        let t = Instant::now();
        let span = trace::span("front: chain: commit collect");
        let mut f = InFlight::default();
        f.lowering = Some(concorde_ty::lower_headers_begin(ctx, &staged.ty_input(&resolved), reserve)?);
        drop(span);
        let mut bodies_out = None;
        let mut run_tail = || -> Result<Lowered, String> {
            if !paths.is_empty() {
                let _span = trace::span("front: body paths, CPU twin (beside collect)");
                bodies_out = Some(resolved.body_paths_cpu(&arena, rin.hygiene, paths, twin_threads())?);
            }
            let _span = trace::span("front: collect");
            let lowered = f.lowering.take().unwrap().finish(ctx, &staged.ty_input(&resolved))?;
            if defer_gpu_lock {
                concorde_gpu::release_lock_when_idle();
            }
            Ok(lowered)
        };
        let lowered = if let Some(awake) = awake {
            std::thread::scope(|sc| {
                let stop_awake = sc.spawn(move || drop(awake));
                let res = run_tail();
                let _ = stop_awake.join();
                res
            })?
        } else {
            run_tail()?
        };
        tm.collect = ms(t);
        return Ok(Chained { resolved, lowered, bodies: bodies_out });
    }
    let mut f = InFlight::default();
    // The resolver first: the chain's GPU work starts with it, and every later part of the chain waits for it.
    let span = trace::span("front: chain: commit resolve");
    let (resolved, begun) = concorde_resolve::resolve_headers_begin_reserved(ctx, &rin, resolve_reserve)?;
    f.resolve = Some(begun);
    drop(span);
    let mut split = if cpu_all {
        None
    } else {
        let s = BodySplit::by_size(&arena, paths, cpu_share());
        let span = trace::span("front: chain: commit body count");
        f.count = Resolved::body_count_begin(ctx, &arena, s.as_ref().map_or(paths, |s| &s.gpu[..]))?;
        drop(span);
        s
    };
    let span = trace::span("front: chain: commit header paths");
    f.heads = Some(resolved.body_heads_begin(ctx, &arena, rin.hygiene, flags, head_leaves, merged.head_cap)?);
    drop(span);
    let span = trace::span("front: chain: commit collect");
    f.lowering = Some(concorde_ty::lower_headers_begin(ctx, &staged.ty_input(&resolved), reserve)?);
    drop(span);

    let span = trace::span("front: resolve");
    let (resolved, valid) = f.resolve.take().unwrap().finish(ctx, &rin, resolved)?;
    drop(span);
    tm.resolve = ms(t);
    let t = Instant::now();
    if !valid {
        // The resolver's tables changed after the chain read them: abandon the speculative chain, re-run the header
        // pass and collect on the final tables, and still overlap CPU body-path resolution with them when `cpu_all`.
        drop(f);
        let bodies = if cpu_all && !paths.is_empty() {
            let heads = resolved.body_heads_begin(ctx, &arena, rin.hygiene, flags, head_leaves, merged.head_cap)?;
            let _span = trace::span("front: body paths, CPU twin (beside heads again)");
            let b = resolved.body_paths_cpu(&arena, rin.hygiene, paths, twin_threads())?;
            drop(_span);
            let span = trace::span("front: header paths (again)");
            let h = heads.finish_or_reused(&resolved, &arena, rin.hygiene, flags, path_leaves.is_none())?;
            drop(span);
            if h.as_ref().is_none_or(|h| h.redone) {
                match h {
                    Some(h) => {
                        resolved.merge_body_paths(ctx, &arena, &h)?;
                    }
                    None => {
                        let ready = b.ready_ref().expect("cpu_all ready");
                        resolved.merge_body_paths_cpu(&arena, ready);
                    }
                }
            }
            Some(b)
        } else {
            let span = trace::span("front: header paths (again)");
            resolved.resolve_body_heads(ctx, &arena, rin.hygiene, flags, head_leaves)?;
            drop(span);
            None
        };
        tm.head_resolve = ms(t);
        let t = Instant::now();
        let _span = trace::span("front: collect (again)");
        let lowered = concorde_ty::lower_headers(ctx, &staged.ty_input(&resolved))?;
        if defer_gpu_lock {
            concorde_gpu::release_lock_when_idle();
        }
        tm.collect = ms(t);
        drop(awake);
        return Ok(Chained { resolved, lowered, bodies });
    }
    // Every body's paths, on the final tables: queued behind collect on split builds, or resolved immediately on the
    // CPU twin below (overlapping both `heads` and `collect` on the GPU) on wide builds.
    if !cpu_all
        && let Some(c) = f.count.take()
    {
        let _span = trace::span("front: chain: commit body paths");
        let after = f.lowering.as_ref().map(|l| l.status());
        let begun = resolved.body_paths_begin(ctx, &arena, rin.hygiene, c, after)?;
        f.bodies = Some(match split.take() {
            Some(s) => begun.with_split(s),
            None => begun,
        });
    }
    // All GPU work of the front is committed: stop the keep-awake lease on a helper thread beside header-paths/collect
    // so its final lease drains in parallel with zero critical-path overhead (zero thread spawn when `awake` is None).
    let mut run_tail = || -> Result<Lowered, String> {
        if cpu_all && !paths.is_empty() {
            // Resolver tables (d0/d1/entries/imports/globs) are final right after `resolve.finish()` (`body_paths`
            // never reads `pres`/`pflags`), so resolve all body paths on the CPU twin now while the GPU runs both
            // `body_heads` and `collect`.
            let span = trace::span("front: body paths, CPU twin (beside heads + collect)");
            f.bodies = Some(resolved.body_paths_cpu(&arena, rin.hygiene, paths, twin_threads())?);
            drop(span);
        }
        let span = trace::span("front: header paths");
        let all_ready = path_leaves.is_none() && f.bodies.as_ref().and_then(|b| b.ready_ref()).is_some();
        let heads = f.heads.take().unwrap().finish_or_reused(&resolved, &arena, rin.hygiene, flags, all_ready)?;
        drop(span);
        if !cpu_all
            && let Some(s) = f.bodies.as_mut().and_then(|b| b.split_mut())
        {
            let _span = trace::span("front: body paths, the CPU share (beside collect)");
            s.run_twin(&resolved, &arena, rin.hygiene, twin_threads());
        }
        if heads.as_ref().is_none_or(|h| h.redone) {
            // The header pass's kernels ran out of fuel: collect read the header path table before body-header
            // paths were merged, so abandon it, merge the CPU records, and run collect again.
            if let Some(l) = f.lowering.take() {
                l.abandon();
            }
            match heads {
                Some(h) => {
                    resolved.merge_body_paths(ctx, &arena, &h)?;
                }
                None => {
                    let b = f.bodies.as_ref().and_then(|b| b.ready_ref()).expect("all_ready");
                    resolved.merge_body_paths_cpu(&arena, b);
                }
            }
            tm.head_resolve = ms(t);
            let t = Instant::now();
            let _span = trace::span("front: collect (again)");
            let lowered = concorde_ty::lower_headers(ctx, &staged.ty_input(&resolved))?;
            if defer_gpu_lock {
                concorde_gpu::release_lock_when_idle();
            }
            tm.collect = ms(t);
            return Ok(lowered);
        }
        tm.head_resolve = ms(t);
        let t = Instant::now();
        let span = trace::span("front: collect");
        let lowered = f.lowering.take().unwrap().finish(ctx, &staged.ty_input(&resolved))?;
        drop(span);
        if defer_gpu_lock && f.bodies.as_ref().is_none_or(|b| b.ready_ref().is_some()) {
            concorde_gpu::release_lock_when_idle();
        }
        tm.collect = ms(t);
        Ok(lowered)
    };
    let lowered = if let Some(awake) = awake {
        std::thread::scope(|sc| {
            let stop_awake = sc.spawn(move || drop(awake));
            let res = run_tail();
            let _ = stop_awake.join();
            res
        })?
    } else {
        run_tail()?
    };
    Ok(Chained { resolved, lowered, bodies: f.bodies.take() })
}
