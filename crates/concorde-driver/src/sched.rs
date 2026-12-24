//! Dynamic co-processing phase scheduler (`concorde_cpu::Capabilities`): pairs concurrent CPU worker phases with
//! driver-thread GPU / table-prep work based on the active hardware capabilities.

use crate::bodies::{is_const, non_generic};
use crate::check::{AdtInputs, check_cpu};
use crate::devaids::check_repeat_beside;
use crate::pipeline::{Ahead, Cfg, ms};
use crate::pm::share::HostTyped;
use crate::sig::{SigBeside, SigGive};
use concorde_check::exec::{AfterImport, EnvLater, Shared, TypedRun};
use concorde_check::prep::{BodyBatch, BodySrc, Early, WorldRefs, prepare_sig_consts};
use concorde_codegen::ir::ModuleBuf;
use concorde_cpu::{Capabilities, trace};
use concorde_expand::driver::Expander;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

/// Shared-world macro host handoff (`pm/share.rs`): once the host's `main`-reachable executable is written, it hands
/// back the Metal context, loader output, expander, and typed bodies (`Handed`), then lowers the rest beside the
/// program's front when `lowering` is true (skipping host-only crates the program does not link).
pub(crate) struct Handoff {
    tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<Result<Handed, String>>>>,
    /// Whether Pass 1 keeps `(Prior, ModuleBuf)` for the target program to build on.
    pub lowering: bool,
    /// Whether Pass 2 pre-lowers remaining shared roots beside the program's front (false when the program uses
    /// reachability-only lowering, avoiding ~33k dead `std` roots + `Expander::reading_copy` + `AdtTable::clone`).
    pub pass2: bool,
    /// Decoupled shared world (`back::eager_own_only` program): the host checks only its own crates eagerly and the
    /// rest on demand while it lowers, and hands no typed bodies or lowering over (the program checks and lowers what
    /// it reaches itself).
    pub on_demand: bool,
    /// Per entry in `host_cr.libs`: whether that crate is host-only (not transitively linked by `program`).
    pub host_only_libs: Vec<bool>,
    /// Whether the target program itself links `proc_macro`.
    pub program_uses_proc_macro: bool,
}

impl Handoff {
    pub(crate) fn new(
        tx: std::sync::mpsc::Sender<Result<Handed, String>>,
        lowering: bool,
        pass2: bool,
        on_demand: bool,
        host_only_libs: Vec<bool>,
        program_uses_proc_macro: bool,
    ) -> Handoff {
        Handoff {
            tx: std::sync::Mutex::new(Some(tx)),
            lowering,
            pass2,
            on_demand,
            host_only_libs,
            program_uses_proc_macro,
        }
    }

    /// Hands `h` over once (`false` if already sent).
    pub(crate) fn send(&self, h: Result<Handed, String>) -> bool {
        match self.tx.lock().unwrap_or_else(|e| e.into_inner()).take() {
            Some(tx) => {
                let _ = tx.send(h);
                true
            }
            None => false,
        }
    }
}

/// Payload handed from the macro host's back end to the program's front (`Handoff`).
pub(crate) struct Handed {
    pub back: concorde_front::run::HostBack,
    pub typed: Option<HostTyped>,
}

// SAFETY: moved whole to the program's front after GPU work finishes; no references or `Rc` clones remain in the host
// back end, and Metal objects may be used from any thread.
unsafe impl Send for Handed {}

/// The macro host's lowering of everything and its module (`HostTyped::pending`).
pub(crate) struct HostLowered(pub Box<concorde_lower::prior::Prior>, pub ModuleBuf);

// SAFETY: moved whole from the host's back-end thread to the program's; Metal buffers are atomically refcounted.
unsafe impl Send for HostLowered {}

/// Shared lowering inputs besides interner, Metal context, prior state, and roots.
pub(crate) struct Lowering<'a> {
    pub cfg: &'a Cfg,
    pub facts: &'a concorde_check::facts::Facts,
    pub sworld: &'a concorde_ty::solve_cpu::World,
    pub dump: &'a concorde_ty::dump::Dump<'a>,
    pub user: u32,
    pub libs: Arc<[concorde_lower::inst::LibKrate]>,
}

impl<'a> Lowering<'a> {
    pub(crate) fn env(
        &self,
        tcx: concorde_ty::solve_cpu::Tcx,
        ctx: &'a concorde_gpu::MetalContext,
        adts: concorde_layout::AdtTable,
        prior: Option<concorde_lower::prior::OnPrior>,
        ahead: Option<concorde_lower::Ahead>,
    ) -> concorde_lower::Env<'a> {
        let crate_kind = match self.cfg.output_kind {
            crate::pipeline::OutputKind::Bin => concorde_lower::CrateKind::Bin,
            crate::pipeline::OutputKind::Cdylib => concorde_lower::CrateKind::Cdylib,
            crate::pipeline::OutputKind::Staticlib => concorde_lower::CrateKind::Staticlib,
        };
        concorde_lower::Env {
            facts: self.facts,
            sworld: self.sworld,
            dump: self.dump,
            tcx,
            user_krate: self.user,
            libs: self.libs.clone(),
            user_file: self.cfg.file.clone(),
            target: self.cfg.target,
            crate_kind,
            panic_abort: self.cfg.panic_abort,
            overflow_checks: self.cfg.overflow_checks,
            ctx: Some(ctx),
            adts: Some(adts),
            prior,
            ahead,
        }
    }

    pub(crate) fn opts(&self, roots: Vec<u32>, shards: usize, keep: bool) -> concorde_lower::Opts {
        let allow_opt_bs = self.cfg.build_script
            && std::env::var_os("CONCORDE_OPT_BUILD_SCRIPTS").is_some_and(|v| !v.is_empty() && v != "0");
        let (keep_going, threads, opt_mode) =
            (self.cfg.keep_going, self.cfg.threads, lower_opt_mode_for(self.cfg, allow_opt_bs));
        let import_check = if self.cfg.output_kind == crate::pipeline::OutputKind::Staticlib {
            None
        } else if self.cfg.target.is_host() {
            Some(crate::codegen::missing_of as _)
        } else if self.cfg.target.is_macho() {
            Some(crate::codegen::missing_of_x86_darwin as _)
        } else {
            None
        };
        concorde_lower::Opts { roots, keep_going, shards, threads, import_check, keep, opt_mode }
    }
}

/// Lowering `opt_mode` for `cfg`: throwaway Cargo `build_script_*` compilations (which already bypass `concorde-opt`
/// unless `CONCORDE_OPT_BUILD_SCRIPTS=1`) lower with `opt_mode::FAST` even when Cargo passes `-C opt-level=0|3`,
/// skipping heavy AST inlining, peephole, ICF/VFE, and `mid_opt` while keeping full typeck, NLL borrowck, and
/// `overflow_checks`/`debug_assertions` intact.
fn lower_opt_mode_for(cfg: &Cfg, allow_opt_bs: bool) -> u8 {
    if cfg.build_script && !allow_opt_bs { concorde_lower::opt_mode::FAST } else { cfg.opt_mode }
}

/// Pure decision core for [`backend_uses_gpu`]: whether any back-end stage after `co_check` (GPU merge, GPU superopt,
/// or GPU stencil codegen) will touch the Metal GPU. Native SSA builds (`-O1`/`-O2`/`-O3`/`-Os`/`-Oz` without
/// `--superopt`) always produce `m.has_native_fns() == true` and link on CPU, so skipping `Awake` and releasing
/// `concorde-gpu.lock` right after `front`/`bodies` eliminates GPU keep-awake contention and cross-process lock waits.
fn backend_uses_gpu_with(
    has_gpu: bool,
    lower_merge_gpu: bool,
    run_superopt: bool,
    run_ssa_opt: bool,
    cg_gpu: bool,
    cfg: &Cfg,
) -> bool {
    if !has_gpu {
        return false;
    }
    if lower_merge_gpu || run_superopt {
        return true;
    }
    if run_ssa_opt
        || cfg.in_memory
        || cfg.output_kind == crate::pipeline::OutputKind::Staticlib
        || (!cfg.target.is_macho() && cfg.target.arch == concorde_load::Arch::Aarch64)
    {
        return false;
    }
    cg_gpu
}

/// Whether any back-end stage after `co_check` (lowering GPU merge, GPU superopt, or GPU codegen) will use the GPU.
pub(crate) fn backend_uses_gpu(caps: Capabilities, cfg: &Cfg) -> bool {
    if !caps.has_gpu() {
        return false;
    }
    let lower_merge_gpu = std::env::var_os("CONCORDE_LOWER_MERGE").as_deref() == Some(std::ffi::OsStr::new("gpu"));
    let run_superopt = crate::generate::should_run_superopt(cfg);
    let run_ssa_opt = crate::generate::should_run_ssa_opt(cfg).is_some();
    let cg_gpu = crate::codegen::on_gpu_for(cfg.build_script);
    backend_uses_gpu_with(true, lower_merge_gpu, run_superopt, run_ssa_opt, cg_gpu, cfg)
}

/// Co-processing scheduler parameterized by the process's active `Capabilities`.
#[derive(Clone, Copy)]
pub(crate) struct PhaseSched {
    pub caps: Capabilities,
    pub threads: usize,
    pub build_script: bool,
}

impl PhaseSched {
    pub(crate) fn new(threads: usize, build_script: bool) -> Self {
        Self { caps: Capabilities::global(), threads, build_script }
    }

    /// Whether a background CPU phase should overlap with driver-thread work.
    pub(crate) fn can_overlap(&self) -> bool {
        self.threads > 1 || self.caps.has_gpu()
    }

    /// Pre-spawns lowering's persistent worker pool off the critical path when multiple CPU threads are active
    /// (skipped on concurrent Cargo build scripts to avoid competing with `tables` and `check`).
    pub(crate) fn warm_lower_pool(&self) {
        let n = crate::pipeline::LOWER_SHARDS.min(self.threads);
        if !self.build_script && self.caps.cpu_threads > 1 && n > 1 {
            std::thread::spawn(move || concorde_lower::warm_pool(n));
        }
    }

    /// Default worker count for parallel NLL borrow checking beside lowering: `cpu_threads / 4` clamped to `2..=6`
    /// (4 workers on 16–18 core chips), capped to 2 on concurrent Cargo build scripts and by `self.threads.max(1)`.
    pub(crate) fn borrowck_threads(&self) -> usize {
        if self.build_script {
            2.min(self.threads.max(1))
        } else {
            (self.caps.cpu_threads / 4).clamp(2, 6).min(self.threads.max(1))
        }
    }

    /// Runs `cpu` concurrently beside `driver` when the machine has spare capacity (`can_overlap`), else sequentially.
    pub(crate) fn co_run<A: Send, B>(&self, driver: impl FnOnce() -> B, cpu: impl FnOnce() -> A + Send) -> (A, B) {
        if self.can_overlap() {
            std::thread::scope(|s| {
                let h = s.spawn(cpu);
                let b = driver();
                (h.join().expect("co_run worker thread"), b)
            })
        } else {
            let b = driver();
            let a = cpu();
            (a, b)
        }
    }
}

/// Background param-env elaboration (`concorde_check::gpu::env`) overlapped with table construction, body prep, and
/// type checking.
pub(crate) struct EnvPhase {
    early: Arc<Early<crate::tables::Pick>>,
    later: Arc<EnvLater>,
    tables_done: Arc<AtomicBool>,
    handle: std::thread::JoinHandle<f64>,
}

impl EnvPhase {
    pub(crate) fn start(threads: usize) -> Self {
        let early: Arc<Early<crate::tables::Pick>> = Arc::new(Early::new());
        let later = Arc::new(EnvLater::new());
        let tables_done = Arc::new(AtomicBool::new(false));
        let (e, l, td) = (early.clone(), later.clone(), tables_done.clone());
        let handle = std::thread::spawn(move || {
            let (sw, tcx, (_, defs, _)) = e.wait();
            let t = Instant::now();
            let _s = trace::span("param envs");
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let low = || !td.load(Relaxed);
                concorde_check::gpu::env::build_beside_then(sw, tcx, defs, threads, &low, &|t, env| {
                    let _ = l.set(Some((t, env)));
                })
            }));
            let _ = l.set(None);
            ms(t)
        });
        Self { early, later, tables_done, handle }
    }

    pub(crate) fn early(&self) -> &Early<crate::tables::Pick> {
        &self.early
    }

    pub(crate) fn later(&self) -> &EnvLater {
        &self.later
    }

    pub(crate) fn mark_tables_done(&self) {
        self.tables_done.store(true, Relaxed);
    }

    /// Joins the background env thread and unpacks the solver world, interner, and optional `EnvTable`.
    pub(crate) fn finish(
        self,
    ) -> (concorde_ty::solve_cpu::World, concorde_ty::solve_cpu::Tcx, Option<concorde_check::gpu::env::EnvTable>, f64) {
        let _sp = trace::span("back: join the param envs");
        let env_ms = self.handle.join().expect("param env thread");
        let (sworld, tcx, _) = Arc::into_inner(self.early).and_then(|e| e.into_inner()).expect("the solver world");
        let later = Arc::into_inner(self.later).expect("the env table");
        let env_tab = later.into_inner().flatten().map(|(_, e)| e);
        (sworld, tcx, env_tab, env_ms)
    }
}

/// Outputs of the co-processed type-check phase.
pub(crate) struct CoCheckOut {
    pub tr: TypedRun,
    pub shared: Shared,
    pub new_tcx: concorde_ty::solve_cpu::Tcx,
    pub adts: (Option<concorde_layout::AdtTable>, f64),
    pub sig: Result<(), String>,
    pub sig_done: Option<crate::sig::SigTyped>,
    pub sig_left: Option<Vec<concorde_check::ast::Body>>,
    pub ahead: Ahead,
    pub body_kind: Vec<(u32, bool)>,
    pub roots: Vec<u32>,
    pub ex_copy: Option<Expander>,
    pub link_frameworks: Vec<String>,
    pub prepared: usize,
    pub prep_ms: f64,
    pub check_ms: f64,
}

/// Runs the type check (and ADT table) beside driver-thread signature-const prep, GPU-lock release, lowering module
/// allocation, root selection, `#[link(kind = "framework")]` scan, and optional expander copy for shared-world hosts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn co_check<'w>(
    sched: PhaseSched,
    batch: &mut BodyBatch,
    prep_t0: Instant,
    ex: &mut Expander,
    refs: &WorldRefs<'_>,
    dump: &'w concorde_ty::dump::Dump<'w>,
    src: &mut BodySrc,
    facts: &'w concorde_check::facts::Facts,
    sw: &'w concorde_ty::solve_cpu::World,
    tcx: &'w concorde_ty::solve_cpu::Tcx,
    later: &'w EnvLater,
    host_defs: &[u32],
    from_host_def: &(dyn Fn(u32) -> bool + Sync),
    own: &[u32],
    sig_linked: Option<&[bool]>,
    own_only_check: bool,
    total_body_defs: usize,
    host_reuse_buf: bool,
    split_copy: bool,
    check_only: bool,
    backend_gpu: bool,
    main_only_lower: bool,
    want_score: bool,
    link_libs: Option<&[concorde_lower::inst::LibKrate]>,
) -> CoCheckOut {
    let prep_ms = ms(prep_t0);
    let tc = Instant::now();
    let span = trace::span("type check");
    let bodies = std::mem::take(&mut batch.bodies);
    check_repeat_beside(facts, sw, tcx, &bodies, sched.threads, later);
    let defs: Vec<u32> = bodies.iter().map(|b| b.def).collect();
    let fails: Vec<u32> = batch.fails.iter().map(|x| x.0).collect();
    let prepared = defs.len();
    let beside = SigBeside::default();
    let inputs = AdtInputs(dump, sw);
    let threads = sched.threads;
    let after = |tcx: &mut concorde_ty::solve_cpu::Tcx, envs, next: &mut u32| beside.check(facts, sw, envs, tcx, next);
    let after: &AfterImport<'_> = &after;

    let (((tr, shared, new_tcx), adts), (sig, ahead, (body_kind, roots), ex_copy, link_frameworks)) = sched.co_run(
        || {
            let give = SigGive(&beside);
            let s = trace::span("signature consts: prepare (beside the check)");
            let own_mask: Vec<bool> = if own_only_check {
                let max_k = own.iter().copied().max().map_or(0, |k| k as usize + 1);
                let mut m = vec![false; max_k];
                for &k in own {
                    m[k as usize] = true;
                }
                m
            } else {
                Vec::new()
            };
            let skip_sig = |d: u32| {
                from_host_def(d)
                    || sig_linked.is_some_and(|l| {
                        !facts.krate.get(d as usize).is_some_and(|&k| l.get(k as usize).copied().unwrap_or(false))
                    })
                    || (own_only_check
                        && !facts.krate.get(d as usize).is_some_and(|&k| own_mask.get(k as usize).copied().unwrap_or(false)))
            };
            let prepared = prepare_sig_consts(ex, refs, dump, src, facts, sw, &skip_sig);
            drop(s);
            let sig = prepared.map(|b| give.hand(b));
            let release_early = sched.caps.has_gpu() && (check_only || sched.build_script || !backend_gpu);
            if release_early {
                concorde_gpu::release_lock_when_idle();
            }
            if check_only {
                return (sig, Ahead::default(), (vec![], vec![]), None, vec![]);
            }
            let pre_roots = if main_only_lower {
                let bk = if want_score {
                    defs.iter().chain(host_defs).chain(&fails).map(|&d| (d, is_const(sw, d))).collect()
                } else {
                    vec![]
                };
                (bk, vec![])
            } else {
                let _sp = trace::span("lowering's roots (beside the check)");
                roots_of(&defs, host_defs, &fails, sw, tcx, dump.l.abits.as_slice())
            };
            // A shared-world host's merged module becomes the program's starting module (`OnPrior`): size it with
            // the root-enumerating tiers so the program's own lowering never outgrows it.
            let cap_roots = if host_reuse_buf { pre_roots.1.len().max(1) } else { pre_roots.1.len() };
            let ahead = Ahead::make_for(
                refs.ctx,
                threads,
                pre_roots.1.len(),
                cap_roots,
                total_body_defs,
                sw.defs.len(),
                sched.build_script,
            );
            let link_frameworks = match link_libs {
                Some(libs) => {
                    let _sp = trace::span("native: link_frameworks (beside the check)");
                    crate::native::link_frameworks(&dump.c.parsed.ast, ex, facts, sw, libs)
                }
                None => vec![],
            };
            let ex_copy = split_copy.then(|| {
                let _sp = trace::span("copy expander for host lowering (beside the check)");
                ex.reading_copy()
            });
            (sig, ahead, pre_roots, ex_copy, link_frameworks)
        },
        move || check_cpu(facts, inputs, !check_only, tcx, bodies, threads, Some(later), Some(after)),
    );
    if sched.caps.has_gpu() && (check_only || sched.build_script || !backend_gpu) {
        concorde_gpu::release_lock_when_idle();
    }
    drop(span);
    CoCheckOut {
        tr,
        shared,
        new_tcx,
        adts,
        sig,
        sig_done: beside.take(),
        sig_left: beside.left(),
        ahead,
        body_kind,
        roots,
        ex_copy,
        link_frameworks,
        prepared,
        prep_ms,
        check_ms: ms(tc),
    }
}

/// Defs with a body to lower (`defs` checked, `host_defs` the macro host's, `fails` pre-check failures), each paired
/// with whether it is a const, and the non-generic lowering roots in def order (excluding `#[rustc_comptime]` fns).
#[allow(clippy::type_complexity)]
pub(crate) fn roots_of(
    defs: &[u32],
    host_defs: &[u32],
    fails: &[u32],
    sw: &concorde_ty::solve_cpu::World,
    tcx: &concorde_ty::solve_cpu::Tcx,
    abits: &[u32],
) -> (Vec<(u32, bool)>, Vec<u32>) {
    let body_kind: Vec<(u32, bool)> =
        defs.iter().chain(host_defs).chain(fails).map(|&d| (d, is_const(sw, d))).collect();
    let comptime = |d: u32| {
        let n = sw.defs.get(d as usize).map_or(u32::MAX, |x| x.node);
        abits.get(n as usize).is_some_and(|&b| b & (1 << concorde_ty::consts::attr::COMPTIME) != 0)
    };
    let mut roots: Vec<u32> = body_kind
        .iter()
        .map(|x| x.0)
        .filter(|&d| sw.kind(d) != concorde_resolve::consts::dk::FIELD && non_generic(sw, tcx, d) && !comptime(d))
        .collect();
    roots.sort_unstable();
    (body_kind, roots)
}

#[cfg(test)]
mod tests {
    use super::{backend_uses_gpu_with, lower_opt_mode_for};
    use crate::pipeline::{Cfg, OutputKind};
    use concorde_load::TargetSpec;

    #[test]
    fn build_scripts_lower_fast_unless_opted_in() {
        use concorde_lower::opt_mode as om;
        let normal = Cfg { opt_mode: om::O3, build_script: false, ..Default::default() };
        assert_eq!(lower_opt_mode_for(&normal, false), om::O3);
        let bs_o3 = Cfg { opt_mode: om::O3, build_script: true, ..Default::default() };
        assert_eq!(lower_opt_mode_for(&bs_o3, false), om::FAST);
        assert_eq!(lower_opt_mode_for(&bs_o3, true), om::O3);
        let bs_o0 = Cfg { opt_mode: om::DEFAULT, build_script: true, ..Default::default() };
        assert_eq!(lower_opt_mode_for(&bs_o0, false), om::FAST);
    }

    #[test]
    fn backend_uses_gpu_skips_native_ssa_opt_and_non_gpu_outputs_but_keeps_superopt() {
        let host = Cfg::default();
        // `-O0` on ARM64 macOS uses GPU stencil codegen when enabled.
        assert!(backend_uses_gpu_with(true, false, false, false, true, &host));
        assert!(!backend_uses_gpu_with(false, false, false, false, true, &host));
        // `-O1`/`-O2`/`-O3`/`-Os`/`-Oz` (native SSA opt, no superopt) never invoke GPU codegen.
        assert!(!backend_uses_gpu_with(true, false, false, true, true, &host));
        // `-O4 --superopt` uses Metal GPU superopt even though SSA opt is active.
        assert!(backend_uses_gpu_with(true, false, true, true, true, &host));
        // Explicit GPU merge keeps GPU active regardless of SSA opt.
        assert!(backend_uses_gpu_with(true, true, false, true, false, &host));
        // Staticlib, in-memory JIT, and ARM64 Linux ELF never use GPU codegen.
        assert!(!backend_uses_gpu_with(
            true,
            false,
            false,
            false,
            true,
            &Cfg { output_kind: OutputKind::Staticlib, ..Default::default() }
        ));
        assert!(!backend_uses_gpu_with(
            true,
            false,
            false,
            false,
            true,
            &Cfg { in_memory: true, ..Default::default() }
        ));
        assert!(!backend_uses_gpu_with(
            true,
            false,
            false,
            false,
            true,
            &Cfg { target: TargetSpec::AARCH64_UNKNOWN_LINUX_GNU, ..Default::default() }
        ));
    }
}
