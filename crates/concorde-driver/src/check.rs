//! The type check's runs (on the CPU, or with the GPU's lockstep kernels), the chunk sizes, and the ADT table built
//! beside them.

use crate::pipeline::ms;
use crate::score::Score;
use concorde_check::exec::run_typed_shared;
use concorde_check::exec::{AfterImport, EnvLater, Shared};
use concorde_cpu::trace;
use std::time::Instant;

/// Chunk sizes of the type checker's waves (nodes, bodies). A body's results do not depend on the other bodies of its
/// chunk, so these only trade per-chunk overhead against balance; `CONCORDE_CHECK_CHUNK=nodes,bodies` overrides them.
pub(crate) const WAVE_NODES: usize = 4000;

pub(crate) const WAVE_BODIES: usize = 64;

pub(crate) fn wave_sizes() -> (usize, usize) {
    let v = std::env::var("CONCORDE_CHECK_CHUNK").unwrap_or_default();
    let mut it = v.split(',').map(|x| x.trim().parse::<usize>().ok());
    match (it.next().flatten(), it.next().flatten()) {
        (Some(n), Some(b)) if n > 0 && b > 0 => (n, b),
        _ => (WAVE_NODES, WAVE_BODIES),
    }
}

/// Whether the type checker's rounds run on the GPU. Off by default until the lockstep kernels implement the typing
/// rules the CPU checker gained for M2 (const inference variables, bindings from ambiguous answers, operator and probe
/// changes; docs/TYPES.md): on main they decide items with the old rules, so their results differ from `run_typed`
/// (std hello 93.6% clean against 97.5%, M2 12/18 against 16/18), and the CPU path is also faster (121 against
/// 213-296 ms on 8 threads). The GPU path comes back on when it equals the CPU path again.
pub(crate) fn check_on_gpu() -> bool {
    std::env::var_os("CONCORDE_CHECK_GPU").is_some_and(|v| v == "1")
}

/// User and system time of the process so far (ms).
pub(crate) fn cpu_ms() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `getrusage` fills the struct it is given.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 * 1e3 + t.tv_usec as f64 / 1e3;
    tv(ru.ru_utime) + tv(ru.ru_stime)
}

/// The CPU type check (`run_typed_shared`, the env table taken from `later` when given), with lowering's ADT table built
/// meanwhile on a thread of its own (from `inputs`: it needs only the dump and the solver world). Returns the check's results (shared,
/// as the session takes them) and interner, and the ADT table with the time it took.
pub(crate) fn check_cpu<'w>(
    f: &'w concorde_check::facts::Facts,
    inputs: AdtInputs<'w>,
    tcx: &'w concorde_ty::solve_cpu::Tcx,
    bodies: Vec<concorde_check::ast::Body>,
    threads: usize,
    later: Option<&'w EnvLater>,
    after: Option<&AfterImport<'w>>,
) -> ((concorde_check::exec::TypedRun, Shared, concorde_ty::solve_cpu::Tcx), (concorde_layout::AdtTable, f64)) {
    let w = inputs.1;
    std::thread::scope(|scope| {
        let adts = scope.spawn(move || {
            let t = Instant::now();
            let _s = trace::span("ADT table");
            (inputs.build(), ms(t))
        });
        let (wn, wb) = wave_sizes();
        let r = run_typed_shared(f, w, tcx, bodies, threads, wn, wb, later, after);
        (r, adts.join().expect("ADT table thread"))
    })
}

/// The type check with the item rules of every round on the GPU (`concorde_check::gpu::lockstep`): the results, or
/// the bodies back if the GPU cannot be set up (the CPU then checks everything).
pub(crate) fn check_gpu(
    f: &concorde_check::facts::Facts,
    w: &concorde_ty::solve_cpu::World,
    tcx: &mut concorde_ty::solve_cpu::Tcx,
    bodies: Vec<concorde_check::ast::Body>,
    threads: usize,
    sc: &mut Score,
) -> (Option<concorde_check::exec::TypedRun>, Vec<concorde_check::ast::Body>) {
    let opts = concorde_check::gpu::lockstep::Opts::from_env();
    let (wn, wb) = wave_sizes();
    match concorde_check::gpu::lockstep::run_typed_gpu(f, w, tcx, bodies, threads, wn, wb, opts) {
        Ok((r, rec, gs)) => {
            sc.notes.push(format!(
                "check on the GPU: {:.1} ms GPU in {} command buffers ({} submissions, {} items, {} chunk rounds), \
                 setup {:.1} ms, workers busy {:.1} ms and waiting {:.1} ms summed, {} chunks redone on the CPU{}",
                gs.gpu_ms,
                gs.cmd_buffers,
                gs.submits,
                gs.items,
                rec.rounds,
                gs.setup_ms,
                gs.cpu_ms,
                gs.wait_ms,
                gs.cpu_chunks,
                gs.error.map(|e| format!(", GPU error (rest decided on the CPU): {e}")).unwrap_or_default()
            ));
            if opts.verify {
                sc.notes.push(format!(
                    "check on the GPU, verified: {} item records, {} differ from the twin",
                    rec.verify[0], rec.verify[1]
                ));
            }
            (Some(r), vec![])
        }
        Err((b, e)) => {
            sc.notes.push(format!("check: no GPU ({e}), checked on the CPU"));
            (None, b)
        }
    }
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
