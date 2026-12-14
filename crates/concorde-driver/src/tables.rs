//! The tables after the front, with what this thread does beside them: the body sources, every body's paths, and the
//! bodies' preparation as far as it needs neither the tables' serial tail nor the facts (`back.rs` goes on from there).

use crate::pipeline::{Cfg, Side};
use crate::score::Score;
use concorde_check::prep::{
    BlockUses, BodySrc, Early, Flat, Picked, Tables, WorldRefs, prepare_flat_ahead, prepare_world_tables_beside,
};
use concorde_cpu::trace;
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::World as SWorld;

/// Read-only view sent to a scoped helper thread running `prepare_flat_ahead(..., None)` concurrently with
/// `World::body_paths()` on the driver thread.
struct PrepRo<'a>(&'a concorde_front::World, &'a BodySrc);

impl<'a> PrepRo<'a> {
    fn parts(self) -> (&'a concorde_front::World, &'a BodySrc) {
        (self.0, self.1)
    }
}

// SAFETY: `prepare_flat_ahead(..., None)` only reads `world.ex`, `world.corpus.parsed.ast.tok_lo`, `src.fn_by_tok`,
// and `src.pre` (all immutable/`Sync`), while the driver thread concurrently runs `world.body_paths()` on
// `world.{ctx, pending, deferred, resolved}` (disjoint fields; `corpus` is immutable).
unsafe impl Send for PrepRo<'_> {}

/// What `tables_and_sources` gives back.
pub(crate) type Fetched =
    (Tables, BodySrc, Option<(Flat, bool)>, Option<concorde_resolve::bodies::BodyRes>, Option<BlockUses>);

/// What the driver picks of the tables: per crate whether the program links it, and the defs with a body.
pub(crate) type Pick = (Vec<bool>, Vec<u32>);

/// The tables (`concorde_check::prep`), the body sources, the bodies flattened and taken beside `world.body_paths()`
/// and the tables when `ahead` is true (records applied right after in `back.rs`), and every body's paths fetched on
/// this thread (for `World::bodies`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn tables_and_sources(
    cfg: &Cfg,
    sc: &mut Score,
    world: &concorde_front::World,
    dump: &Dump<'_>,
    strips: &[String],
    early: &Early<Pick>,
    pick: impl FnOnce(&concorde_check::facts::Facts, &SWorld) -> Pick + Send,
    side: Side,
    ahead: bool,
) -> Result<Fetched, String> {
    let (pre, items) = side;
    if let Some(pre) = &pre {
        sc.notes.push(format!(
            "flattened {} bodies ahead, beside the front's last stages: {:.1} ms",
            pre.len(),
            pre.ms
        ));
    }
    let (mut pre, mut items) = (pre, Some(items));
    let mut made_src = None;
    let picked: Picked<(Vec<bool>, Vec<u32>)> = std::sync::OnceLock::new();
    let mut flat_ahead = None;
    let fetch = || {
        let s = trace::span("tables: BodySrc (beside the tables)");
        let mut made = BodySrc::with_items(world, items.take());
        drop(s);
        let bodies = if ahead && let Ok(src) = made.as_mut() {
            src.pre = pre.take();
            let ro = PrepRo(world, &*src);
            let picked_r = &picked;
            let threads = cfg.threads;
            let (bodies, flat_res) = std::thread::scope(|scope| {
                let h = scope.spawn(move || {
                    let (w, src_r) = ro.parts();
                    let (info, (_, defs)) = picked_r.wait().as_ref()?;
                    let _s = trace::span("bodies prep: beside body_paths & tables");
                    let refs = WorldRefs {
                        corpus: &w.corpus,
                        resolved: &w.resolved,
                        ctx: &w.ctx,
                        bodies: None,
                        merged_old: &w.merged_old[..],
                    };
                    prepare_flat_ahead(&w.ex, &refs, src_r, info, defs, threads, None)
                });
                let bodies = world.body_paths();
                let flat_res = h.join().expect("prepare_flat_ahead thread");
                (bodies, flat_res)
            });
            flat_ahead = flat_res.map(|(f, _)| (f, false));
            bodies
        } else {
            if let Ok(src) = made.as_mut() {
                src.pre = pre.take();
            }
            world.body_paths()
        };
        made_src = Some(made);
        bodies
    };
    let picked_ref = ahead.then_some(&picked);
    let (tables, bodies) =
        prepare_world_tables_beside(world, dump, strips, cfg.threads, fetch, early, picked_ref, pick);
    let bodies = bodies?;
    let src = made_src.expect("the tables' fetch ran")?;
    Ok((tables, src, flat_ahead, bodies, None))
}
