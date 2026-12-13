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
//! `CONCORDE_FRONT_CHAIN=0` runs the three one after the other.
//!
//! Every body's paths, which the caller waits for after the front (`World::body_paths`), are started here too, so the
//! GPU goes on to them right after collect: their counting pass reads the arena only and is committed first, where it
//! runs beside the resolver (Metal runs two command buffers of a queue at once when neither may
//! write a buffer the other binds, `concorde-gpu/examples/queues.rs`); their paths pass is committed once the
//! resolver's tables are final and reads collect's status words first, so it starts when collect is done
//! (`Resolved::body_paths_begin`: beside collect it made collect as slow as itself). The largest bodies (70% of the
//! body nodes, `CONCORDE_BODY_PATHS_CPU`) are resolved by the CPU twin instead, on this thread while the GPU runs
//! collect (the CPU is idle then; 70% of the body nodes by default): the GPU pass is one thread per body and takes as long as its longest walks, so
//! without them it ends sooner (`concorde_resolve::chained::BodySplit`). `CONCORDE_FRONT_EARLY_BODY_PATHS=0` leaves
//! them to `World::body_paths` after the front; `=beside` runs them all on the GPU beside collect.

use crate::inputs::Staged;
use crate::run::Timings;
use crate::splice::Merged;
use concorde_cpu::trace;
use concorde_gpu::MetalContext;
use concorde_resolve::bodies::BodyCount;
use concorde_resolve::chained::{BodiesBegun, BodySplit, HeadsBegun};
use concorde_resolve::{ResolveBegun, Resolved};
use concorde_ty::{LowerBegun, Lowered, Reserve};
use std::time::Instant;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// The share of every body's paths (percent of the body nodes, the largest bodies) that the CPU twin resolves while
/// the GPU runs collect (`concorde_resolve::chained::BodySplit`): `CONCORDE_BODY_PATHS_CPU`, default 70 (the GPU's
/// share is waited for right after the front, where the bodies' preparation starts beside the tables: at 50 that wait
/// was 5.5 ms; the twin's 70% took 3.3 ms of collect's 6.5-7, docs/SPEED.md "Speed round five"); 0 leaves all of them
/// to the GPU.
fn cpu_share() -> u32 {
    std::env::var("CONCORDE_BODY_PATHS_CPU").ok().and_then(|v| v.parse().ok()).unwrap_or(70)
}

/// The twin's threads: the machine's cores but two, at most 16 (the driver's default).
fn twin_threads() -> usize {
    std::thread::available_parallelism().map_or(8, |n| n.get()).saturating_sub(2).clamp(1, 16)
}

/// Whether the chain is on (`CONCORDE_FRONT_CHAIN=0` turns it off).
pub fn enabled() -> bool {
    std::env::var_os("CONCORDE_FRONT_CHAIN").is_none_or(|v| v != "0")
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
    tm: &mut Timings,
) -> Result<Chained, String> {
    let (resolve_reserve, reserve) = reserves;
    let t = Instant::now();
    let (rin, arena, flags, leaves) = (staged.resolve_input(), staged.arena(), &staged.node_flags, &merged.body_leaves);
    let paths = path_leaves.unwrap_or(leaves);
    let mut f = InFlight::default();
    let early = std::env::var("CONCORDE_FRONT_EARLY_BODY_PATHS").unwrap_or_default();
    // The largest bodies' paths on the CPU twin while the GPU runs collect, the rest on the GPU behind it.
    let mut split =
        (early != "0" && early != "beside").then(|| BodySplit::by_size(&arena, paths, cpu_share())).flatten();
    if early != "0" {
        let _span = trace::span("front: chain: commit body count");
        let gpu_leaves = split.as_ref().map_or(paths, |s| &s.gpu[..]);
        f.count = Resolved::body_count_begin(ctx, &arena, gpu_leaves)?;
    }
    let span = trace::span("front: chain: commit resolve");
    let (resolved, begun) = concorde_resolve::resolve_headers_begin_reserved(ctx, &rin, resolve_reserve)?;
    f.resolve = Some(begun);
    drop(span);
    let span = trace::span("front: chain: commit header paths");
    f.heads = Some(resolved.body_heads_begin(ctx, &arena, rin.hygiene, flags, leaves, merged.head_cap)?);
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
        // The resolver's tables changed after the chain read them: the header pass and collect again, on the final
        // tables, and every body's paths left to the caller.
        drop(f);
        let span = trace::span("front: header paths (again)");
        resolved.resolve_body_heads(ctx, &arena, rin.hygiene, flags, leaves)?;
        drop(span);
        tm.head_resolve = ms(t);
        let t = Instant::now();
        let _span = trace::span("front: collect (again)");
        let lowered = concorde_ty::lower_headers(ctx, &staged.ty_input(&resolved))?;
        tm.collect = ms(t);
        return Ok(Chained { resolved, lowered, bodies: None });
    }
    // Every body's paths, on the final tables, queued behind collect.
    if let Some(c) = f.count.take() {
        let _span = trace::span("front: chain: commit body paths");
        let after = f.lowering.as_ref().filter(|_| early != "beside").map(|l| l.status());
        let begun = resolved.body_paths_begin(ctx, &arena, rin.hygiene, c, after)?;
        f.bodies = Some(match split.take() {
            Some(s) => begun.with_split(s),
            None => begun,
        });
    }
    let span = trace::span("front: header paths");
    let heads = f.heads.take().unwrap().finish(&resolved, &arena, rin.hygiene, flags)?;
    drop(span);
    // The tables the body pass reads are final (the header pass merged its records): the CPU share now, while the GPU
    // runs collect.
    if let Some(s) = f.bodies.as_mut().and_then(|b| b.split_mut()) {
        let _span = trace::span("front: body paths, the CPU share (beside collect)");
        s.run_twin(&resolved, &arena, rin.hygiene, twin_threads());
    }
    if heads.redone {
        // The header pass's kernels ran out of fuel and its CPU twin made the records: collect read the header path
        // table before they were merged, so it runs again after the merge.
        if let Some(l) = f.lowering.take() {
            l.abandon();
        }
        resolved.merge_body_paths(ctx, &arena, &heads)?;
        tm.head_resolve = ms(t);
        let t = Instant::now();
        let _span = trace::span("front: collect (again)");
        let lowered = concorde_ty::lower_headers(ctx, &staged.ty_input(&resolved))?;
        tm.collect = ms(t);
        return Ok(Chained { resolved, lowered, bodies: f.bodies.take() });
    }
    tm.head_resolve = ms(t);
    let t = Instant::now();
    let span = trace::span("front: collect");
    let lowered = f.lowering.take().unwrap().finish(ctx, &staged.ty_input(&resolved))?;
    drop(span);
    tm.collect = ms(t);
    Ok(Chained { resolved, lowered, bodies: f.bodies.take() })
}
