//! The CPU type check, its chunk sizes, and the ADT table built beside it.

use crate::pipeline::ms;
use concorde_check::exec::run_typed_shared;
use concorde_check::exec::{AfterImport, EnvLater, Shared};
use concorde_cpu::trace;
use std::time::Instant;

/// Chunk sizes of the type checker's waves (nodes, bodies). A body's results do not depend on the other bodies of its
/// chunk, so these only trade per-chunk overhead against balance.
pub(crate) const WAVE_NODES: usize = 4000;

pub(crate) const WAVE_BODIES: usize = 64;

/// The CPU type check (`run_typed_shared`, the env table taken from `later` when given), with lowering's ADT table
/// optionally built meanwhile on a thread of its own (`build_adts`; skipped on `check_only` where no lowering runs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_cpu<'w>(
    f: &'w concorde_check::facts::Facts,
    inputs: AdtInputs<'w>,
    build_adts: bool,
    tcx: &'w concorde_ty::solve_cpu::Tcx,
    bodies: Vec<concorde_check::ast::Body>,
    threads: usize,
    later: Option<&'w EnvLater>,
    after: Option<&AfterImport<'w>>,
) -> ((concorde_check::exec::TypedRun, Shared, concorde_ty::solve_cpu::Tcx), (Option<concorde_layout::AdtTable>, f64)) {
    let w = inputs.1;
    if !build_adts {
        let r = run_typed_shared(f, w, tcx, bodies, threads, WAVE_NODES, WAVE_BODIES, later, after);
        return (r, (None, 0.0));
    }
    std::thread::scope(|scope| {
        let adts = scope.spawn(move || {
            let t = Instant::now();
            let _s = trace::span("ADT table");
            (Some(inputs.build()), ms(t))
        });
        let r = run_typed_shared(f, w, tcx, bodies, threads, WAVE_NODES, WAVE_BODIES, later, after);
        (r, adts.join().expect("ADT table thread"))
    })
}

/// What the ADT table is built from, sent to the thread that builds it (and with the type check to the thread that runs
/// it beside the signature consts' preparation).
#[derive(Clone, Copy)]
pub(crate) struct AdtInputs<'a>(pub &'a concorde_ty::dump::Dump<'a>, pub &'a concorde_ty::solve_cpu::World);

// SAFETY: the dump views Metal buffers (not `Sync`), but nothing writes them or the solver world while the type check
// runs; the ADT table's thread and the signature consts' preparation only read them (as the lowering shards do,
// `concorde-lower/src/shards.rs`), and the Metal context stays with the driver thread.
unsafe impl Send for AdtInputs<'_> {}

impl AdtInputs<'_> {
    pub(crate) fn build(self) -> concorde_layout::AdtTable {
        concorde_layout::AdtTable::build(self.0, self.1)
    }
}
