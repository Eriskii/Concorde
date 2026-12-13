//! The tables after the front, with what this thread does beside them: the body sources, every body's paths, and the
//! bodies' preparation as far as it needs neither the tables' serial tail nor the facts (`back.rs` goes on from there).

use crate::pipeline::{Cfg, Side};
use crate::score::Score;
use concorde_check::prep::{
    BlockUses, BodySrc, Early, Flat, Picked, Tables, WorldRefs, block_uses_beside, prepare_flat_ahead,
    prepare_world_early, prepare_world_tables, prepare_world_tables_beside,
};
use concorde_cpu::trace;
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::World as SWorld;

/// What `tables_and_sources` gives back.
pub(crate) type Fetched =
    (Tables, BodySrc, Option<(Flat, bool)>, Option<concorde_resolve::bodies::BodyRes>, Option<BlockUses>);

/// What the driver picks of the tables: per crate whether the program links it, and the defs with a body.
pub(crate) type Pick = (Vec<bool>, Vec<u32>);

/// The tables (`concorde_check::prep`), the body sources, the bodies flattened and taken (with the records on them but
/// the block traits: `true`) beside the tables when that could be done (`ahead`: not in a world shared with the macro
/// host, whose bodies are those the host did not check, known after the tables), and every body's paths if this thread
/// fetched them (for `World::bodies`) with their block `use`s (`Tables::add_block_uses`).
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
    // Every body's paths are still being made (`World::body_paths`: the GPU's share queued behind collect in the front,
    // the CPU twin's made beside collect): the tables go ahead without them, and this thread fetches them meanwhile, the
    // tables' solver world and serial tail running on a thread of their own (`prepare_world_tables_beside`; the GPU's
    // share ends during the tables). The traits of block `use`s, which need the records, are added beside the body
    // preparation, and the records waited for where preparation puts them onto the flat bodies (`prepare_flat`, then
    // `resolve_flat`). `CONCORDE_RECORDS_LATE=wait` waits for them only there (`prepare_world_tables`, the tables on
    // this thread); `=0` makes the tables wait for them (`prepare_world_early`).
    let late_mode = std::env::var("CONCORDE_RECORDS_LATE").unwrap_or_default();
    let records_late = late_mode != "0";
    // The body sources (the parsers and the item nodes by token), made on this thread before it fetches every body's
    // paths (the GPU's share is still running then), while the tables' thread is at work; without the records' leaf
    // index, which the body preparation makes beside itself.
    let mut made_src = None;
    let mut items = Some(items);
    if let Some(pre) = &pre {
        sc.notes.push(format!(
            "flattened {} bodies ahead, beside the front's last stages: {:.1} ms",
            pre.len(),
            pre.ms
        ));
    }
    let mut pre = pre;
    // Beside the tables' serial tail (which needs one core), this thread also fetches every body's paths (the GPU's
    // share, queued behind collect), indexes them by leaf, and, as soon as the tables' thread hands out the defs and
    // what `pick` made of them (`Picked`, before the tail), takes the bodies flattened ahead into the batch and puts the
    // records onto them, all but the block traits (`prepare_flat_ahead`, on threads of its own: about 100 ms of CPU
    // that ran after the tables). `CONCORDE_PREP_AHEAD=0` does it after the tables. Not in a world shared with the
    // macro host (its bodies are those the host did not check, known after the tables).
    let ahead_on = ahead && std::env::var_os("CONCORDE_PREP_AHEAD").is_none_or(|v| v != "0");
    let picked: Picked<(Vec<bool>, Vec<u32>)> = std::sync::OnceLock::new();
    let mut flat_ahead = None;
    let mut block_uses = None;
    let (tables, bodies) = if records_late && late_mode != "wait" {
        let fetch = || {
            let s = trace::span("tables: BodySrc (beside the tables)");
            let mut made = BodySrc::with_items(world, items.take());
            drop(s);
            let bodies = world.body_paths();
            if let Ok(src) = made.as_mut() {
                src.pre = pre.take();
                if ahead_on && let Some((info, (_, defs))) = picked.wait() {
                    let s = trace::span("bodies prep: beside the tables");
                    let old = &world.merged_old[..];
                    let records = match &bodies {
                        Ok(Some(b)) => Some((b, old)),
                        _ => None,
                    };
                    let refs = WorldRefs {
                        corpus: &world.corpus,
                        resolved: &world.resolved,
                        ctx: &world.ctx,
                        bodies: None,
                        merged_old: old,
                    };
                    let src_r = &*src;
                    let take = || prepare_flat_ahead(&world.ex, &refs, src_r, info, defs, cfg.threads, records);
                    // The block `use`s of the records beside it (the tables' block traits are made of them).
                    let (made, uses) = match records {
                        Some((b, _)) => {
                            let (u, f) = block_uses_beside(b, dump, take);
                            (f, Some(u))
                        }
                        None => (take(), None),
                    };
                    block_uses = uses;
                    flat_ahead = made.map(|(f, ix)| {
                        let applied = ix.is_some();
                        if let Some(ix) = ix {
                            src.leaf_rec = ix;
                        }
                        (f, applied)
                    });
                    drop(s);
                }
            }
            made_src = Some(made);
            bodies
        };
        let picked = ahead_on.then_some(&picked);
        let (tables, bodies) =
            prepare_world_tables_beside(world, dump, strips, cfg.threads, fetch, early, picked, pick);
        (tables, bodies?)
    } else if records_late {
        (prepare_world_tables(world, dump, strips, cfg.threads, early, pick), None)
    } else {
        let (tables, bodies) =
            prepare_world_early(world, dump, strips, cfg.threads, || world.body_paths(), early, pick);
        (tables, bodies?)
    };
    let span_s = trace::span("tables: BodySrc");
    let mut src = match made_src {
        Some(src) => src?,
        None => BodySrc::with_items(world, items.take())?,
    };
    drop(span_s);
    if src.pre.is_none() {
        src.pre = pre.take();
    }
    Ok((tables, src, flat_ahead, bodies, block_uses))
}
