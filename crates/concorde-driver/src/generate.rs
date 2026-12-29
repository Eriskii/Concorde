//! The end of a build after lowering: code generation, link and signature, the scoreboard's account of lowering's stubs
//! and the back end's rejections.

use crate::pipeline::{Cfg, Crates, ms};
use crate::pm::share::HostTyped;
use crate::score::Score;
use concorde_codegen::ir::ModuleBuf;
use concorde_cpu::trace;
use std::sync::Arc;
use std::time::Instant;

/// Dead front/check structures handed to `generate` to be freed concurrently on scoped threads beside codegen + link +
/// codesign (or forgotten on one-shot CLI exit).
pub(crate) struct Teardown {
    pub bodies: Vec<Arc<concorde_check::typed::TypedBody>>,
    pub fn_by_tok: concorde_cpu::FxMap<u32, u32>,
    pub lazy: Option<Arc<concorde_check::remap::LazyBodies>>,
    pub extra: Vec<Box<dyn std::any::Any + Send>>,
}

/// Wrapper sending `WorldRest` into a single scoped thread solely to run `WorldRest::free()` beside codegen.
struct DropRest(concorde_front::WorldRest);

// SAFETY: `WorldRest` is moved whole into one scoped thread solely to call `free()`, touched by no other thread, and
// joined before `generate` returns (same invariant as `concorde_front::world::Part`).
unsafe impl Send for DropRest {}

impl DropRest {
    fn free(self) {
        self.0.free();
    }
}

/// Splits `bodies` across up to 6 scoped threads via `split_off` (zero `Arc` refcount bumps) so ~55k `TypedBody`s drop
/// in parallel in ~3-4 ms beside codegen instead of ~20 ms serially inside `lower_all`.
fn drop_bodies_parallel<'s>(
    mut bodies: Vec<Arc<concorde_check::typed::TypedBody>>,
    threads: usize,
    scope: &'s std::thread::Scope<'s, '_>,
) {
    let n = bodies.len();
    if n == 0 {
        return;
    }
    let workers = threads.clamp(1, 6);
    if workers <= 1 || n < 1024 {
        scope.spawn(move || drop(bodies));
        return;
    }
    let chunk = n.div_ceil(workers);
    let mut parts = Vec::with_capacity(workers);
    while bodies.len() > chunk {
        let tail = bodies.split_off(bodies.len() - chunk);
        parts.push(tail);
    }
    if !bodies.is_empty() {
        parts.push(bodies);
    }
    for part in parts {
        scope.spawn(move || drop(part));
    }
}

/// Background resolution of already-known Mach-O or ELF native libraries overlapped with `lower_all`
/// (`None` with zero thread spawn when no native libraries or frameworks are linked).
pub(crate) enum PreNativeLibs {
    MachO {
        handle: std::thread::JoinHandle<Result<crate::native::NativeLibs, String>>,
        names: Vec<String>,
        dirs: Vec<String>,
        frameworks: Vec<String>,
        fw_dirs: Vec<String>,
    },
    Elf {
        handle: std::thread::JoinHandle<Result<crate::native::ElfLibs, String>>,
        names: Vec<String>,
        dirs: Vec<String>,
    },
}

/// Starts resolving already-known Mach-O or ELF native libraries & frameworks on a background thread before
/// `lower_all` so `libLLVM.dylib` export-trie reads, static-archive wrappers, and ELF `.a`/`.so` discovery overlap
/// 100% with lowering.
pub(crate) fn start_pre_native(cfg: &Cfg, cr: &Crates<'_>, link_frameworks: &[String]) -> Option<PreNativeLibs> {
    if cfg.output_kind == crate::pipeline::OutputKind::Staticlib || cfg.in_memory {
        return None;
    }
    if cfg.target.is_macho() {
        let names = lib_names(cfg.libs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.link)));
        let frameworks =
            dedup_strs(cfg.frameworks.iter().chain(cr.libs.iter().flat_map(|m| &m.1.frameworks)).chain(link_frameworks));
        if names.is_empty() && frameworks.is_empty() {
            return None;
        }
        let dirs = dedup_strs(cfg.lib_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.search)));
        let fw_dirs = dedup_strs(cfg.framework_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.framework_search)));
        let target = cfg.target;
        let (n, d, f, fd) = (names.clone(), dirs.clone(), frameworks.clone(), fw_dirs.clone());
        let handle = std::thread::Builder::new()
            .name("native-libs".into())
            .spawn(move || {
                let _sp = trace::span("native: NativeLibs::find_for_target (beside lower)");
                crate::native::NativeLibs::find_for_target(target, &n, &d, &f, &fd)
            })
            .ok()?;
        return Some(PreNativeLibs::MachO { handle, names, dirs, frameworks, fw_dirs });
    }
    if cfg.target.is_elf() {
        let names = dedup_strs(cfg.libs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.link)));
        if names.is_empty() {
            return None;
        }
        let dirs = dedup_strs(cfg.lib_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.search)));
        let (target, static_pie) = (cfg.target, cfg.static_pie);
        let (n, d) = (names.clone(), dirs.clone());
        let handle = std::thread::Builder::new()
            .name("elf-libs".into())
            .spawn(move || {
                let _sp = trace::span("native: find_elf_libs (beside lower)");
                crate::native::find_elf_libs(target, &n, &d, static_pie)
            })
            .ok()?;
        return Some(PreNativeLibs::Elf { handle, names, dirs });
    }
    None
}

/// What lowering hands code generation: the merged module, lowering's stats, whether each root is a const or static
/// initializer (by root in `Stats::root_fids` order, for the scoreboard), and the answer to which imports libSystem
/// lacks, asked beside the merge (`Opts::import_check`).
pub(crate) struct Lowered {
    pub m: ModuleBuf,
    pub ls: concorde_lower::Stats,
    pub root_const: Vec<bool>,
    pub missing: Option<(std::thread::JoinHandle<Vec<bool>>, Vec<u32>, usize)>,
    pub link_frameworks: Vec<String>,
    pub pre_native: Option<PreNativeLibs>,
    /// True when incremental binary `PatchMap` emission (`compile_incremental_patch_map`) is active for this build.
    pub use_patch_map: bool,
}

fn spawn_teardown<'s>(
    scope: &'s std::thread::Scope<'s, '_>,
    threads: usize,
    teardown: Teardown,
    drop_rest: Option<DropRest>,
    sworld: concorde_ty::solve_cpu::World,
) {
    let Teardown { bodies, fn_by_tok, lazy, extra } = teardown;
    drop_bodies_parallel(bodies, threads, scope);
    if let Some(r) = drop_rest {
        scope.spawn(move || r.free());
    }
    scope.spawn(move || drop((sworld, fn_by_tok, lazy, extra)));
}

/// Whether one-shot CLI `generate()` should reclaim dead front-end (`WorldRest`), `sworld`, and `Teardown`
/// (`TypedBody`s + `OnDemand`) in parallel BEFORE `codegen` allocates machine-code / SSA / Mach-O buffers:
/// active under high RSS (`>= 50%` watchdog limit), before heavy `-O1..O4/-Os/-Oz` SSA lifting on `>= 4k` fns,
/// and on giant `-O0` modules (`>= 32_768` fns, e.g. `rustc` ~210k fns / `Bevy`), keeping tiny/medium `-O0`
/// crates on zero-cost CLI fast-exit (`std::mem::forget`).
#[inline]
pub(crate) fn should_free_before_codegen(over_rss_half: bool, run_ssa_opt: bool, n_funcs: usize) -> bool {
    over_rss_half || (run_ssa_opt && n_funcs >= 4_096) || n_funcs >= 32_768
}

/// Code generation of the `lowered` module; for the macro host of a shared world (`typed_out`), its expander and
/// loader's output go back to the front (returned with the Metal context), and its lowering and module go into
/// `typed_out` for the program's lowering to start from.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate(
    cfg: &Cfg,
    sc: &mut Score,
    cr: &Crates<'_>,
    mut world: concorde_front::World,
    mut lowered: Lowered,
    tables: (concorde_check::facts::Facts, concorde_ty::solve_cpu::World),
    mut typed_out: Option<HostTyped>,
    awake: Option<concorde_gpu::awake::Awake>,
    teardown: Teardown,
) -> Result<(Option<concorde_front::run::HostBack>, Option<HostTyped>), String> {
    let keep = typed_out.is_some();
    let (facts, sworld) = tables;
    let prior = lowered.ls.prior.take().filter(|_| keep);
    let mut undo = prior.as_ref().map(|_| crate::codegen::Undo::default());
    if !keep && !cfg.pm_host && !cfg.in_memory {
        let pm = world.ex.pm.take();
        let (mut gpu, rest) = world.into_parts();
        let free_before_codegen = should_free_before_codegen(
            crate::rss::over_fraction(1, 2),
            should_run_ssa_opt(cfg).is_some(),
            lowered.m.n_funcs,
        );
        if free_before_codegen {
            // Reclaim dead front-end (`rest`: `Loaded` + `Expander` + `Cols` + `TokBufs`), `sworld`, all non-`paths`
            // `Facts` tables (keeping only `facts.paths` for codegen diagnostics), and `teardown` (`TypedBody`s +
            // `OnDemand`) in parallel BEFORE `codegen` allocates output/SSA buffers under high RSS (`>= 50%` of
            // watchdog limit), before heavy `-O1..O4/-Os/-Oz` SSA lifting on large crates (`>= 4k` fns), or on giant
            // `-O0` modules (`>= 32k` fns), cutting peak RSS by 2–4 GiB with zero overhead on small `-O0` crates.
            let mut facts = facts;
            let paths = std::mem::take(&mut facts.paths);
            std::thread::scope(|scope| {
                if let Some(pm) = pm {
                    scope.spawn(move || drop(pm));
                }
                scope.spawn(move || drop(facts));
                spawn_teardown(scope, cfg.threads, teardown, Some(DropRest(rest)), sworld);
            });
            drop(gpu.take_scratch());
            concorde_cpu::purge_alloc_caches();
            concorde_cpu::purge_page_cache();
            let r = codegen(cfg, sc, cr, &mut lowered, &paths, &mut gpu, None, awake);
            std::mem::forget((gpu, paths, lowered));
            r?;
            return Ok((None, None));
        }
        let r = std::thread::scope(|scope| {
            if let Some(pm) = pm {
                scope.spawn(move || drop(pm));
            }
            codegen(cfg, sc, cr, &mut lowered, &facts.paths, &mut gpu, None, awake)
        });
        std::mem::forget((gpu, teardown, rest, sworld, facts, lowered));
        r?;
        return Ok((None, None));
    }
    let (mut gpu, rest) = world.into_parts();
    let (kept, drop_rest) = if keep { (Some(rest.into_front()), None) } else { (None, Some(DropRest(rest))) };
    std::thread::scope(|scope| {
        spawn_teardown(scope, cfg.threads, teardown, drop_rest, sworld);
        codegen(cfg, sc, cr, &mut lowered, &facts.paths, &mut gpu, undo.as_mut(), awake)
    })?;
    let Lowered { mut m, .. } = lowered;
    if let (Some(p), Some(t), Some(u)) = (prior, typed_out.as_mut(), undo) {
        u.apply(&mut m);
        t.lowered = Some((p, m));
    }
    Ok((kept.map(|(ex, ld)| (gpu, ld, ex)), typed_out))
}

/// Finishes teardown after `codegen` when borrowck overlapped across it: frees in parallel on in-process host builds
/// (`free_arenas`), or shuts down any proc-macro host handles and forgets pure in-memory arenas on one-shot CLI exit.
pub(crate) fn finish_teardown(
    threads: usize,
    free_arenas: bool,
    mut world: concorde_front::World,
    facts: concorde_check::facts::Facts,
    sworld: concorde_ty::solve_cpu::World,
    lowered: Lowered,
    teardown: Teardown,
) {
    if !free_arenas {
        drop(world.ex.pm.take());
        let (gpu, rest) = world.into_parts();
        std::mem::forget((gpu, rest, sworld, facts, teardown, lowered));
        return;
    }
    let (_gpu, rest) = world.into_parts();
    std::thread::scope(|scope| spawn_teardown(scope, threads, teardown, Some(DropRest(rest)), sworld));
    drop((facts, lowered));
}

fn dedup_strs<'a>(it: impl IntoIterator<Item = &'a String>) -> Vec<String> {
    let mut seen = concorde_cpu::FxSet::default();
    it.into_iter().filter(|s| seen.insert(s.as_str())).cloned().collect()
}

/// The native libraries `libs`, once each, without their kind (Mach-O takes what it finds).
fn lib_names<'a>(libs: impl IntoIterator<Item = &'a String>) -> Vec<String> {
    let names: Vec<String> = libs.into_iter().map(|l| crate::native::lib_name(l).to_string()).collect();
    dedup_strs(&names)
}

/// Maps driver `opt_mode` (`concorde_lower::opt_mode`) to `concorde_opt::OptConfig::opt_mode`.
/// Returns `0` (disabled, `0.000 ms` overhead) for `-O0` (`DEFAULT`) and `--fast` (`FAST`).
#[inline]
pub(crate) fn ssa_opt_mode(opt_mode: u8) -> u8 {
    use concorde_lower::opt_mode as om;
    match opt_mode {
        om::DEFAULT | om::FAST => 0,
        om::O1 => 1,
        om::O2 => 2,
        om::O3 => 3,
        om::INTENSE_MIN..=250 => 4,
        om::OS => 5,
        om::OZ => 6,
        _ => 0,
    }
}

#[inline]
fn ssa_opt_mode_for(cfg: &Cfg, no_ssa_env: bool, allow_bs_env: bool) -> Option<(u8, concorde_opt::OptTarget)> {
    if cfg.pm_host || no_ssa_env || (cfg.build_script && !allow_bs_env) {
        return None;
    }
    let opt_target = match (cfg.target.arch, cfg.target.os) {
        (concorde_load::Arch::Aarch64, concorde_load::Os::MacOs) => concorde_opt::OptTarget::Arm64Macos,
        (concorde_load::Arch::Aarch64, concorde_load::Os::Linux | concorde_load::Os::Android | concorde_load::Os::None) => {
            concorde_opt::OptTarget::Arm64Linux
        }
        (concorde_load::Arch::X86_64, concorde_load::Os::Linux) => concorde_opt::OptTarget::X86_64Linux,
        (concorde_load::Arch::X86_64, concorde_load::Os::MacOs) => concorde_opt::OptTarget::X86_64Macos,
        _ => return None,
    };
    let mode = ssa_opt_mode(cfg.opt_mode);
    (mode > 0).then_some((mode, opt_target))
}

/// The CPU features optimized x86_64 code may use: the target's baseline changed by `-C target-feature`.
fn x64_features(cfg: &Cfg, baseline: concorde_opt::x64::X64Features) -> concorde_opt::x64::X64Features {
    use concorde_opt::x64::X64Features;
    let on = cfg.target_features_on.iter().fold(baseline, |f, n| f.with(X64Features::named(n)));
    cfg.target_features_off.iter().fold(on, |f, n| f.without(X64Features::named(n)))
}

#[inline]
pub(crate) fn should_run_ssa_opt(cfg: &Cfg) -> Option<(u8, concorde_opt::OptTarget)> {
    // Fast path: check cheap scalar fields first so `-O0` and `--fast` never even touch `std::env`.
    let allow_bs = cfg.build_script
        && std::env::var_os("CONCORDE_OPT_BUILD_SCRIPTS").is_some_and(|v| !v.is_empty() && v != "0");
    let spec = ssa_opt_mode_for(cfg, false, allow_bs)?;
    std::env::var_os("CONCORDE_NO_SSA_OPT").is_none().then_some(spec)
}

#[inline]
fn should_run_superopt_for(cfg: &Cfg, allow_bs_env: bool) -> bool {
    cfg.superopt && !cfg.no_superopt && !cfg.pm_host && (!cfg.build_script || allow_bs_env)
}

/// Whether Wave 65/106 superoptimization should run on this build: enabled by default on `-O3` (fast zero-bloat
/// GPU+E-Graph tier, opt-out via `--no-superopt` or `CONCORDE_NO_O3_SUPEROPT=1`), `-O4`/`-Omax`, and explicit
/// `--superopt*`; skips proc-macro hosts and Cargo `build_script_build` scripts by default so budgets stay 100%
/// focused on the target crate unless `CONCORDE_SUPEROPT_BUILD_SCRIPTS=1` opts in.
#[inline]
pub(crate) fn should_run_superopt(cfg: &Cfg) -> bool {
    if !cfg.superopt || cfg.no_superopt || cfg.pm_host {
        return false;
    }
    if !cfg.build_script {
        return true;
    }
    let allow = std::env::var_os("CONCORDE_SUPEROPT_BUILD_SCRIPTS")
        .is_some_and(|v| !v.is_empty() && v != "0");
    should_run_superopt_for(cfg, allow)
}

/// Built-in zero-config compile-time budget pacing for Wave 106 `-O3` (fast zero-bloat GPU+E-Graph tier, up to `20s`
/// on giant `rustc`-scale modules within the `8×` `-O3` budget) and `-O4`/`-Omax` (deep nuclear GPU+E-Graph tier, up
/// to `60s`), scaled smoothly by lowered function count (`n_funcs`) so tiny crates/tests (`hello`, `optfuzz`,
/// `cross_targets`) finish in milliseconds while large crates unleash full CPU+GPU power.
/// Explicit `--superopt-budget`, `-C superopt-budget`, or `CONCORDE_SUPEROPT_BUDGET` always overrides this pacing.
pub(crate) fn paced_superopt_budget(opt_mode: u8, n_funcs: usize) -> concorde_superopt::BudgetSpec {
    use concorde_lower::opt_mode as om;
    use std::time::Duration;
    let dur = match opt_mode {
        om::INTENSE_MIN..=250 => {
            if n_funcs <= 1_000 {
                Duration::from_secs(1)
            } else if n_funcs <= 3_000 {
                Duration::from_secs(5)
            } else if n_funcs <= 12_000 {
                Duration::from_secs(20)
            } else if n_funcs <= 40_000 {
                Duration::from_secs(45)
            } else {
                Duration::from_secs(60)
            }
        }
        om::O3 => {
            if n_funcs <= 1_000 {
                Duration::from_millis(200)
            } else if n_funcs <= 3_000 {
                Duration::from_secs(1)
            } else if n_funcs <= 12_000 {
                Duration::from_millis(2_500)
            } else if n_funcs <= 40_000 {
                Duration::from_secs(5)
            } else {
                Duration::from_secs(8)
            }
        }
        _ => {
            if n_funcs <= 1_000 {
                Duration::from_millis(200)
            } else if n_funcs <= 12_000 {
                Duration::from_secs(2)
            } else {
                Duration::from_secs(5)
            }
        }
    };
    concorde_superopt::BudgetSpec::Duration(dur)
}

/// Zero-alloc classifier for cold formatting, drop-glue, panic, backtrace, and diagnostic symbol names (matches both
/// demangled Rust paths and Rust legacy/v0 mangled symbols) so `-O3`/`-O4` superopt budgets focus strictly on hot
/// compute/hash/parser/solver code instead of `fmt::Debug::fmt` or `drop_in_place`.
fn is_cold_superopt_glue_name(name: &str) -> bool {
    // Fast byte pre-check: every cold-glue token contains one of a few distinctive substrings.
    const COLD_SUBSTRS: &[&str] = &[
        "drop_in_place",
        "fmt::Debug",
        "fmt::Display",
        "fmt::LowerHex",
        "fmt::UpperHex",
        "fmt::Octal",
        "fmt::Binary",
        "fmt::Pointer",
        "fmt::LowerExp",
        "fmt::UpperExp",
        "fmt::Formatter",
        "fmt::Arguments",
        "3fmt5Debug",
        "3fmt7Display",
        "3fmt9Formatter",
        "3fmt8LowerHex",
        "3fmt8UpperHex",
        "3fmt7Pointer",
        "panicking",
        "panic_fmt",
        "panic_nounwind",
        "panic_bounds_check",
        "panic_const",
        "begin_panic",
        "unwrap_failed",
        "expect_failed",
        "cold_path",
        "Backtrace",
        "backtrace",
        "emit_fatal",
        "delay_bug",
        "DiagCtxt",
    ];
    if COLD_SUBSTRS.iter().any(|s| name.contains(s)) {
        return true;
    }
    name.ends_with("::fmt")
}

/// Static superoptimization hotness score for `f` combining loop nesting depth, bitwise/shift/rotate/SIMD/branch
/// instruction density (weighted by `1 << loop_depth.min(3)*2`), and whole-program loop-weighted `call_fan_in`.
fn static_superopt_hotness(f: &concorde_opt::ir::SsaFn, call_fan_in: u32) -> (u16, u64) {
    use concorde_opt::ir::{Inst, IntBinOp, IntUnOp, Terminator};
    let mut max_depth = 0u16;
    let mut yield_score = 0u64;
    for blk in &f.blocks {
        if blk.is_cold || matches!(blk.term, Terminator::Trap | Terminator::Unreachable) {
            continue;
        }
        max_depth = max_depth.max(blk.loop_depth);
        let depth_w = 1u64 << (blk.loop_depth.min(3) * 2);
        let mut blk_pts = 0u64;
        for inst in &blk.insts {
            let pts: u64 = match inst {
                Inst::IntBin { op, .. } | Inst::IntBinImm { op, .. } => match op {
                    IntBinOp::And
                    | IntBinOp::Or
                    | IntBinOp::Xor
                    | IntBinOp::Shl
                    | IntBinOp::LShr
                    | IntBinOp::AShr
                    | IntBinOp::Ror => 3,
                    IntBinOp::Mul
                    | IntBinOp::UDiv
                    | IntBinOp::SDiv
                    | IntBinOp::URem
                    | IntBinOp::SRem
                    | IntBinOp::MulHU
                    | IntBinOp::MulHS => 2,
                    IntBinOp::Add | IntBinOp::Sub => 1,
                },
                Inst::IntUn { op, .. } => match op {
                    IntUnOp::Not | IntUnOp::Clz | IntUnOp::Rbit | IntUnOp::Bswap | IntUnOp::Popcnt => 3,
                    IntUnOp::Neg => 1,
                },
                Inst::Select { .. }
                | Inst::ICmp { .. }
                | Inst::ICmpImm { .. }
                | Inst::MAdd { .. }
                | Inst::IntOvf { .. } => 2,
                Inst::VecBin { .. }
                | Inst::VecUn { .. }
                | Inst::VecBsl { .. }
                | Inst::VecSplat { .. }
                | Inst::VecLoad { .. }
                | Inst::VecStore { .. }
                | Inst::VecExtract { .. }
                | Inst::VecInsert { .. }
                | Inst::VecReduceAdd { .. } => 4,
                Inst::ZExt { .. } | Inst::SExt { .. } | Inst::Trunc { .. } => 1,
                _ => 0,
            };
            blk_pts = blk_pts.saturating_add(pts);
        }
        let term_pts: u64 = match blk.term {
            Terminator::Switch { ref cases, .. } => 2 + (cases.len() as u64).min(8),
            Terminator::BrIf { .. } | Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. } => 2,
            _ => 0,
        };
        blk_pts = blk_pts.saturating_add(term_pts).min(256);
        yield_score = yield_score.saturating_add(blk_pts.saturating_mul(depth_w));
    }
    let heat_mult = 1u64 + (call_fan_in.min(128) as u64) / 2;
    (max_depth, yield_score.saturating_mul(heat_mult))
}

/// Temporarily masks cold glue (`fmt`/`Drop`/panic) and, on giant `-O3` modules (`> 4_096` fns, budget `< 45s`),
/// masks the lowest-hotness tail (`f.is_cold = true`) for the duration of `run_ssa_superopt` so GPU+E-Graph budgets
/// focus strictly on the hottest compute/hash/parser/solver functions. Returns the exact list of masked `fid`s to
/// restore via [`restore_cold_superopt_candidates`] immediately after superopt completes.
fn mask_cold_superopt_candidates(
    fns: &mut [Option<concorde_opt::ir::SsaFn>],
    budget: &concorde_superopt::BudgetSpec,
    min_fn_threshold: usize,
) -> Vec<usize> {
    use concorde_opt::ir::{CallTarget, Inst, Terminator};
    let n = fns.len();
    if n <= min_fn_threshold {
        return Vec::new();
    }
    let mut masked = Vec::new();
    let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16);
    let (non_glue_active, glue_fids) = if workers > 1 && n >= 2_048 {
        let chunk = 512usize;
        let n_chunks = n.div_ceil(chunk);
        let fns_ro: &[Option<concorde_opt::ir::SsaFn>] = &*fns;
        let parts: Vec<std::sync::OnceLock<(usize, Vec<usize>)>> =
            (0..n_chunks).map(|_| std::sync::OnceLock::new()).collect();
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
            let lo = ci * chunk;
            let hi = (lo + chunk).min(n);
            let mut active = 0usize;
            let mut glue = Vec::new();
            for (fid, slot) in fns_ro[lo..hi].iter().enumerate() {
                let Some(f) = slot.as_ref() else { continue };
                if f.is_cold || f.blocks.is_empty() {
                    continue;
                }
                if is_cold_superopt_glue_name(&f.name) {
                    glue.push(lo + fid);
                } else {
                    active += 1;
                }
            }
            let _ = parts[ci].set((active, glue));
        });
        let mut active = 0usize;
        let mut glue = Vec::new();
        for cell in parts {
            if let Some((a, mut g)) = cell.into_inner() {
                active += a;
                glue.append(&mut g);
            }
        }
        (active, glue)
    } else {
        let mut active = 0usize;
        let mut glue = Vec::new();
        for (fid, slot) in fns.iter().enumerate() {
            let Some(f) = slot.as_ref() else { continue };
            if f.is_cold || f.blocks.is_empty() {
                continue;
            }
            if is_cold_superopt_glue_name(&f.name) {
                glue.push(fid);
            } else {
                active += 1;
            }
        }
        (active, glue)
    };
    // Always keep cold glue available if a crate has almost nothing else (e.g. a tiny `fmt` test).
    if non_glue_active >= 64 {
        for fid in glue_fids {
            if let Some(f) = fns[fid].as_mut() {
                f.is_cold = true;
                masked.push(fid);
            }
        }
    }
    // On fast paced budgets (`< 45s`) over giant modules (`> 4_096` fns), focus superopt on the Top-K hottest
    // functions ranked by `static_superopt_hotness` (loop depth + bitwise/branch/SIMD yield + call fan-in).
    let top_k = match *budget {
        concorde_superopt::BudgetSpec::Duration(d) if d < std::time::Duration::from_secs(45) && n > 4_096 => {
            if d <= std::time::Duration::from_secs(3) { 2_048 } else { 6_144 }
        }
        _ => return masked,
    };
    if non_glue_active <= top_k {
        return masked;
    }
    let fns_ro: &[Option<concorde_opt::ir::SsaFn>] = &*fns;
    let chunk = 256usize;
    let n_chunks = n.div_ceil(chunk);
    let mut ranked: Vec<(u64, u16, u32, usize)> = if workers > 1 && n >= 2_048 {
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        let call_fan_in: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
            let lo = ci * chunk;
            let hi = (lo + chunk).min(n);
            for slot in &fns_ro[lo..hi] {
                let Some(f) = slot.as_ref() else { continue };
                if f.is_cold || f.blocks.is_empty() {
                    continue;
                }
                for blk in &f.blocks {
                    if blk.is_cold || matches!(blk.term, Terminator::Trap | Terminator::Unreachable) {
                        continue;
                    }
                    let site_w = 1u32 << (blk.loop_depth.min(3) * 2);
                    for inst in &blk.insts {
                        if let Inst::Call(ci) = inst
                            && let CallTarget::Direct(callee) = ci.target
                            && let Some(c) = call_fan_in.get(callee as usize)
                            && c.load(Relaxed) < 128
                        {
                            c.fetch_add(site_w, Relaxed);
                        }
                    }
                    if let Terminator::TailCall { target: CallTarget::Direct(callee), .. } = blk.term
                        && let Some(c) = call_fan_in.get(callee as usize)
                        && c.load(Relaxed) < 128
                    {
                        c.fetch_add(site_w, Relaxed);
                    }
                }
            }
        });
        let chunk_out: Vec<std::sync::OnceLock<Vec<(u64, u16, u32, usize)>>> =
            (0..n_chunks).map(|_| std::sync::OnceLock::new()).collect();
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
            let lo = ci * chunk;
            let hi = (lo + chunk).min(n);
            let mut local = Vec::with_capacity(hi - lo);
            for fid in lo..hi {
                let Some(f) = fns_ro[fid].as_ref() else { continue };
                if f.is_cold || f.blocks.is_empty() {
                    continue;
                }
                let fan_in = call_fan_in[fid].load(Relaxed).min(128);
                let (max_depth, score) = static_superopt_hotness(f, fan_in);
                local.push((score, max_depth, fan_in, fid));
            }
            let _ = chunk_out[ci].set(local);
        });
        let mut all = Vec::with_capacity(non_glue_active);
        for cell in chunk_out {
            if let Some(mut v) = cell.into_inner() {
                all.append(&mut v);
            }
        }
        all
    } else {
        let mut call_fan_in = vec![0u32; n];
        for slot in fns_ro {
            let Some(f) = slot.as_ref() else { continue };
            if f.is_cold || f.blocks.is_empty() {
                continue;
            }
            for blk in &f.blocks {
                if blk.is_cold || matches!(blk.term, Terminator::Trap | Terminator::Unreachable) {
                    continue;
                }
                let site_w = 1u32 << (blk.loop_depth.min(3) * 2);
                for inst in &blk.insts {
                    if let Inst::Call(ci) = inst
                        && let CallTarget::Direct(callee) = ci.target
                        && (callee as usize) < n
                    {
                        call_fan_in[callee as usize] = call_fan_in[callee as usize].saturating_add(site_w);
                    }
                }
                if let Terminator::TailCall { target: CallTarget::Direct(callee), .. } = blk.term
                    && (callee as usize) < n
                {
                    call_fan_in[callee as usize] = call_fan_in[callee as usize].saturating_add(site_w);
                }
            }
        }
        let mut all: Vec<(u64, u16, u32, usize)> = Vec::with_capacity(non_glue_active);
        for (fid, slot) in fns_ro.iter().enumerate() {
            let Some(f) = slot.as_ref() else { continue };
            if f.is_cold || f.blocks.is_empty() {
                continue;
            }
            let fan_in = call_fan_in[fid].min(128);
            let (max_depth, score) = static_superopt_hotness(f, fan_in);
            all.push((score, max_depth, fan_in, fid));
        }
        all
    };
    if ranked.len() <= top_k {
        return masked;
    }
    ranked.select_nth_unstable_by(top_k, |a, b| {
        b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| b.2.cmp(&a.2)).then_with(|| a.3.cmp(&b.3))
    });
    for &(_, _, _, fid) in &ranked[top_k..] {
        if let Some(f) = fns[fid].as_mut() {
            f.is_cold = true;
            masked.push(fid);
        }
    }
    masked
}

fn restore_cold_superopt_candidates(fns: &mut [Option<concorde_opt::ir::SsaFn>], masked: &[usize]) {
    for &fid in masked {
        if let Some(f) = fns.get_mut(fid).and_then(Option::as_mut) {
            f.is_cold = false;
        }
    }
}

/// Generates, links, and codesigns `lowered.m`, recording stubs/rejections (`undo` records mutations for shared-world
/// host reuse), draining `awake` concurrently, and releasing the GPU lock once idle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn codegen(
    cfg: &Cfg,
    sc: &mut Score,
    cr: &Crates<'_>,
    lowered: &mut Lowered,
    paths: &concorde_ty::dump::DefPaths,
    gpu: &mut concorde_gpu::MetalContext,
    mut undo: Option<&mut crate::codegen::Undo>,
    awake: Option<concorde_gpu::awake::Awake>,
) -> Result<(), String> {
    let use_patch_map = lowered.use_patch_map;
    let (m, ls) = (&mut lowered.m, &lowered.ls);
    let (root_const, missing, link_frameworks, pre_native) = (
        std::mem::take(&mut lowered.root_const),
        lowered.missing.take(),
        std::mem::take(&mut lowered.link_frameworks),
        lowered.pre_native.take(),
    );
    let t = Instant::now();
    let span = trace::span("codegen");
    // Only build the full scoreboard (normalizing 3.7k+ stub strings into maps) when it will actually be printed or
    // dumped (`--timings`, non-host `--keep-going`, or `CONCORDE_FAIL_LIST`); normal and proc-macro host builds only
    // need `sc.reach_stubs` + `sc.first_reach_stub` (`host_report` only prints the scoreboard under `CONCORDE_PM_TIMINGS`).
    let want_score =
        cfg.timings || (cfg.keep_going && !cfg.pm_host) || std::env::var_os("CONCORDE_FAIL_LIST").is_some();
    let (cg, lowered) = std::thread::scope(|scope| {
        if let Some(a) = awake {
            scope.spawn(move || drop(a));
        }
        let h = if want_score {
            Some(scope.spawn(move || {
                let _s = trace::span("scoreboard: lowering's stubs");
                Score::of_lowering(ls, root_const)
            }))
        } else {
            None
        };
        let cg = || {
            let is_staticlib = cfg.output_kind == crate::pipeline::OutputKind::Staticlib;
            let mut rejected = if !is_staticlib && (cfg.target.is_macho() || cfg.target.is_elf()) {
                if cfg.target.is_macho() {
                    let libs = if let Some(PreNativeLibs::MachO { handle, names, dirs, frameworks, fw_dirs }) = pre_native {
                        let mut libs =
                            handle.join().map_err(|_| "native library discovery thread panicked".to_string())??;
                        let extra: Vec<String> = lib_names(
                            ls.link_libs.iter().filter(|n| !names.iter().any(|p| p == crate::native::lib_name(n))),
                        );
                        if !extra.is_empty()
                            && !libs.extend_for_target(cfg.target, &extra, &dirs, &[], &fw_dirs)?
                        {
                            let mut all = names;
                            all.extend(extra);
                            libs = crate::native::NativeLibs::find_for_target(
                                cfg.target,
                                &all,
                                &dirs,
                                &frameworks,
                                &fw_dirs,
                            )?;
                        }
                        libs
                    } else {
                        let names =
                            lib_names(cfg.libs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.link)).chain(&ls.link_libs));
                        let dirs = dedup_strs(cfg.lib_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.search)));
                        let frameworks = dedup_strs(
                            cfg.frameworks
                                .iter()
                                .chain(cr.libs.iter().flat_map(|m| &m.1.frameworks))
                                .chain(&link_frameworks),
                        );
                        let fw_dirs = dedup_strs(
                            cfg.framework_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.framework_search)),
                        );
                        crate::native::NativeLibs::find_for_target(cfg.target, &names, &dirs, &frameworks, &fw_dirs)?
                    };
                    crate::codegen::check_imports(m, cfg.target, ls, paths, cfg.keep_going, missing, &libs, undo.as_deref_mut())?
                } else {
                    let libs = if let Some(PreNativeLibs::Elf { handle, names, dirs }) = pre_native {
                        let mut libs =
                            handle.join().map_err(|_| "ELF library discovery thread panicked".to_string())??;
                        let extra: Vec<String> = dedup_strs(
                            ls.link_libs
                                .iter()
                                .filter(|n| !names.iter().any(|p| crate::native::lib_name(p) == crate::native::lib_name(n))),
                        );
                        if !extra.is_empty() {
                            let more = crate::native::find_elf_libs(cfg.target, &extra, &dirs, cfg.static_pie)?;
                            for f in more.files {
                                if !libs.files.contains(&f) {
                                    libs.files.push(f);
                                }
                            }
                            for s in more.sonames {
                                if !libs.sonames.contains(&s) {
                                    libs.sonames.push(s);
                                }
                            }
                        }
                        libs
                    } else {
                        let names =
                            dedup_strs(cfg.libs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.link)).chain(&ls.link_libs));
                        let dirs = dedup_strs(cfg.lib_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.search)));
                        crate::native::find_elf_libs(cfg.target, &names, &dirs, cfg.static_pie)?
                    };
                    (m.link_files, m.dylibs) = (libs.files, libs.sonames);
                    vec![]
                }
            } else {
                vec![]
            };
            let t_imports = ms(t);
            let mut runs = vec![];
            // Wave 58 + Wave 120 (`FTLC #6`): Rodata deduplication & string-tail merging (`--merge-rodata`, auto-on in
            // `-O2`/`-O3`/`-O4`/`-Os`/`-Oz`, guarded off for `--incremental` `PatchMap` / `pm_host` / `build_script`).
            // Runs before `concorde-opt` so deduplicated rodata offsets lift straight into `NativeReloc::RodataAddr`.
            let rodata_note = if cfg.merge_rodata && !cfg.pm_host && !cfg.build_script && !use_patch_map {
                let t_ro = Instant::now();
                let st = concorde_codegen::strip::merge_rodata(m);
                Some((st, ms(t_ro)))
            } else {
                None
            };
            // Wave 63 + Wave 65: Native ARM64 SSA + Whole-Program Fat-LTO Optimizing Backend (`-O1`..`-O4`/`-Omax`/`-Os`/`-Oz`),
            // with Wave 65 SOTA superoptimization (`-O4`/`--superopt`) running directly over native `SsaFn`s before `emit_a64`
            // (eliminating all legacy `OP_RAW_A64` stencil fallbacks!).
            // Strictly bypassed with 0.000 ms overhead on `-O0` (`DEFAULT`), `--fast` (`FAST`), and `CONCORDE_NO_SSA_OPT=1`.
            let mut ssa_superopt_note: Option<(concorde_superopt::PortfolioStats, f64, String)> = None;
            let run_superopt = should_run_superopt(cfg);
            let ssa_opt_note = if let Some((mode, opt_target)) = should_run_ssa_opt(cfg) {
                let t_opt = Instant::now();
                let _s = trace::span("codegen: concorde-opt (SSA + Fat-LTO + Native Backend)");
                // Other compilers use the GPU while the passes on the CPU run. The next command buffer takes the lock again.
                concorde_gpu::release_lock_when_idle();
                let mut ocfg = concorde_opt::OptConfig::for_mode_target(mode, opt_target);
                ocfg.x64_features = x64_features(cfg, ocfg.x64_features);
                ocfg.elf_lib = cfg.target.is_elf() && cfg.output_kind != crate::pipeline::OutputKind::Bin;
                // P2-1: Install `--pgo-profile <path>` (if provided) for the duration of optimization,
                // automatically clearing it on drop so downstream builds/tests never observe stale profiles.
                let (_pgo_guard, _pgo_prof) = crate::pgo::ActiveProfileGuard::install_from_path(
                    cfg.pgo_profile.as_deref(),
                )?;
                // P1-1B: Stateless per-function / per-SCC incremental `-O3` optimization cache (`--inc-opt`).
                // Takes precedence over `-O3` auto-superopt; explicit `--superopt`/`-O4` still runs superopt.
                let st = if let Some(ref raw_dir) = cfg.inc_opt
                    && !(run_superopt && cfg.superopt_explicit)
                    && !cfg.pm_host
                    && !cfg.build_script
                {
                    let dir = if raw_dir.as_os_str().is_empty() {
                        crate::inc_opt::IncOptStore::default_for_output(&cfg.out, cfg.out_dir.as_deref())
                    } else {
                        raw_dir.clone()
                    };
                    let store = crate::inc_opt::IncOptStore::at(dir);
                    let rep = crate::inc_opt::optimize_incremental_sccs(m, ocfg, &store);
                    if cfg.timings || ocfg.stats {
                        eprintln!(
                            "[inc-opt] O{mode} sccs={}/{} fns={}/{} hit ({:.1}% skip) native={} ({:.1} ms)",
                            rep.scc_hits,
                            rep.scc_total,
                            rep.fn_hits,
                            rep.fn_hits + rep.fn_misses,
                            rep.skip_rate() * 100.0,
                            rep.native_fns,
                            rep.opt_ms
                        );
                    }
                    concorde_opt::OptStats {
                        total_fns: rep.total_fns,
                        lifted_fns: rep.lifted_fns,
                        native_fns: rep.native_fns,
                        fallback_fns: rep.total_fns.saturating_sub(rep.native_fns),
                        ..Default::default()
                    }
                } else if run_superopt {
                    let budget = cfg
                        .superopt_budget
                        .unwrap_or_else(|| paced_superopt_budget(cfg.opt_mode, m.n_funcs));
                    let cache_path = if cfg.no_superopt_cache {
                        None
                    } else {
                        cfg.superopt_cache
                            .clone()
                            .or_else(|| Some(concorde_superopt::lemma_db::LemmaDb::default_cache_path()))
                    };
                    let pcfg = concorde_superopt::PortfolioCfg {
                        budget,
                        cache_path,
                        // Never run the Apple Silicon `MAP_JIT` cycle-counter oracle on non-host cross targets!
                        enable_oracle: cfg.superopt_oracle && cfg.target.is_host(),
                        progress: cfg.superopt_progress,
                        use_gpu: concorde_cpu::Capabilities::global().has_gpu(),
                        prefer_size: matches!(
                            cfg.opt_mode,
                            concorde_lower::opt_mode::OS | concorde_lower::opt_mode::OZ
                        ),
                        ..concorde_superopt::PortfolioCfg::default()
                    };
                    concorde_opt::optimize_module_with_hook(m, ocfg, |fns, inner_cfg| {
                        let t_so = Instant::now();
                        let _so_span = trace::span("codegen: wave65 ssa superopt");
                        let turns = concorde_superopt::gpu_run::Turns::begin();
                        let masked = mask_cold_superopt_candidates(fns, &pcfg.budget, 256);
                        let pst = crate::superopt_ssa::run_ssa_superopt(fns, inner_cfg, pcfg.clone());
                        restore_cold_superopt_candidates(fns, &masked);
                        ssa_superopt_note = Some((pst, ms(t_so), turns.report()));
                        // Release cross-process Metal GPU lock immediately before CPU backend isel/regalloc/emit/link.
                        concorde_gpu::release_lock_when_idle();
                    })
                } else {
                    concorde_opt::optimize_module(m, ocfg)
                };
                Some((mode, st, ms(t_opt)))
            } else {
                if m.has_nonnull {
                    m.clear_nonnull(0..m.n_ops);
                }
                if cfg.target.arch == concorde_load::Arch::X86_64
                    && !cfg.pm_host
                    && concorde_opt::x64::tpde_x64::tpde_enabled()
                {
                    let base = if cfg.target.is_macho() {
                        concorde_opt::x64::X64Target::MACOS
                    } else {
                        concorde_opt::x64::X64Target::LINUX
                    };
                    let xt = concorde_opt::x64::X64Target {
                        macos: base.macos,
                        lib: cfg.target.is_elf() && cfg.output_kind != crate::pipeline::OutputKind::Bin,
                        features: x64_features(cfg, base.features),
                    };
                    let _ = concorde_opt::x64::tpde_x64::compile_module_tpde_x64(m, &xt);
                }
                None
            };
            // Legacy IR-level superoptimizer (ONLY when explicitly requested via `--superopt` / `-O4` and native
            // SSA superopt did not run, e.g. `-O0 --superopt` or `CONCORDE_NO_SSA_OPT=1`).
            let superopt_note = if run_superopt && cfg.superopt_explicit && ssa_superopt_note.is_none() {
                let t_so = Instant::now();
                let budget = cfg.superopt_budget_ms.unwrap_or(if cfg.opt_mode >= 250 { 5000 } else { 500 });
                let mut scfg = if cfg.opt_mode >= 250 {
                    concorde_superopt::SuperoptCfg::omax(budget)
                } else {
                    concorde_superopt::SuperoptCfg::o3(budget)
                };
                scfg.allow_raw_a64 = matches!(cfg.target.arch, concorde_load::Arch::Aarch64);
                scfg.use_gpu = concorde_cpu::Capabilities::global().has_gpu();
                scfg.prefer_size = matches!(cfg.opt_mode, concorde_lower::opt_mode::OS | concorde_lower::opt_mode::OZ);
                let st = concorde_superopt::superopt_module(m, scfg);
                Some((st, ms(t_so)))
            } else {
                None
            };
            // Wave 58 + Wave 120 (`FTLC #6`): Compact EH / LSDA deduplication (`--compact-eh`, auto-on in
            // `-O2`/`-O3`/`-O4`/`-Os`/`-Oz`, guarded off for `--incremental` `PatchMap` / `pm_host`).
            if cfg.compact_eh && !cfg.pm_host && !use_patch_map {
                m.compact_eh = true;
            }
            // Wave 120 (`FTLC #6`): Strip local `LC_SYMTAB`/`.symtab` symbols AFTER `concorde-opt` (so optimizer name
            // heuristics like `I-07` slab & cold-glue ranking stay 100% intact under `-O3 -C strip=symbols`) and
            // BEFORE Mach-O/ELF codegen (`RUST_BACKTRACE=1` on default builds & `--incremental` `PatchMap` stay intact;
            // restores `m.names` afterwards if `undo` will hand the shared module back to the target program's build).
            let strip_local = !use_patch_map && (cfg.strip_syms || (cfg.pm_host && crate::pm::strip_host_syms()));
            let saved_names = if strip_local && !m.names.is_empty() {
                let replacement = if m.exports.is_empty() {
                    Vec::new()
                } else {
                    let mut exports_only: Vec<Box<str>> = vec![Box::default(); m.names.len()];
                    for (name, fid) in &m.exports {
                        if let Some(slot) = exports_only.get_mut(*fid as usize) {
                            *slot = name.as_str().into();
                        }
                    }
                    exports_only
                };
                Some(std::mem::replace(&mut m.names, replacement))
            } else {
                None
            };
            let restore_names = saved_names.is_some() && undo.is_some();
            let (cg_rej, used_gpu) = if cfg.in_memory && !cfg.pm_host {
                let jit = crate::codegen::compile_in_memory(m, &mut runs)?;
                if let Some(slot) = &cfg.jit_out {
                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(crate::pipeline::SendJit(jit));
                }
                (vec![], false)
            } else if use_patch_map && cfg.incremental.is_some() && !cfg.pm_host {
                let (rej, pm, used_gpu) = crate::codegen::compile_incremental_patch_map(
                    m,
                    &cfg.out,
                    cfg.target,
                    cfg.output_kind,
                    cfg.static_pie,
                    strip_local,
                    ls,
                    paths,
                    cfg.keep_going,
                    &mut runs,
                    gpu,
                    undo,
                    crate::codegen::on_gpu_for(cfg.build_script),
                )?;
                if let (Some(pm), Some(slot)) = (pm, &cfg.patch_map_out) {
                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(pm);
                }
                (rej, used_gpu)
            } else {
                crate::codegen::compile(
                    m,
                    &cfg.out,
                    cfg.target,
                    cfg.output_kind,
                    cfg.static_pie,
                    strip_local,
                    ls,
                    paths,
                    cfg.keep_going,
                    &mut runs,
                    gpu,
                    undo,
                    crate::codegen::on_gpu_for(cfg.build_script),
                )?
            };
            if let Some(names) = saved_names
                && restore_names
            {
                m.names = names;
            }
            rejected.extend(cg_rej);
            Ok::<_, String>((rejected, t_imports, runs, used_gpu, ssa_opt_note, ssa_superopt_note, superopt_note, rodata_note))
        };
        (cg(), h.map(|h| h.join().expect("scoreboard thread")))
    });
    if concorde_cpu::Capabilities::global().has_gpu() {
        concorde_gpu::release_lock_when_idle();
    }
    if let Some(lowered) = lowered {
        sc.take_lowering(lowered);
    } else {
        sc.take_lowering_reach(ls);
    }
    let (rejected, t_imports, runs, used_gpu, ssa_opt_note, ssa_superopt_note, superopt_note, rodata_note) = cg?;
    let ssa_opt_ms = ssa_opt_note.as_ref().map(|&(_, _, opt_ms)| opt_ms);
    if let Some((pst, so_ms, turns)) = ssa_superopt_note {
        let longest = concorde_gpu::lock_held().longest.as_millis();
        let late = concorde_superopt::prover::given_up();
        let msg = format!(
            "superopt-ssa ({so_ms:.1} ms; {turns} (the whole build at most {longest} ms at a time); {late} proofs out of \
             time): {}",
            pst.format_summary()
        );
        if cfg.superopt_stats {
            eprintln!("[superopt] {msg}");
        }
        sc.notes.push(msg);
    }
    if let Some((mode, st, opt_ms)) = ssa_opt_note {
        let label = match mode {
            5 => "Os",
            6 => "Oz",
            _ => "",
        };
        let tier = if label.is_empty() { format!("O{mode}") } else { label.to_string() };
        sc.notes.push(format!(
            "ssa_opt ({tier}, {opt_ms:.1} ms): lifted={}/{} native={} fallback={} inlined={} sroa={} prom={} vec={} bce={} tce={} (lift={:.1} inl={:.1} mid={:.1} back={:.1} ms)",
            st.lifted_fns,
            st.total_fns,
            st.native_fns,
            st.fallback_fns,
            st.inlined_calls,
            st.sroa_slots,
            st.promoted_slots,
            st.vectorized_loops,
            st.bce_removed,
            st.tce_applied,
            st.lift_ms,
            st.inline_ms,
            st.mid_opt_ms,
            st.backend_ms,
        ));
    }
    if let Some((st, so_ms)) = superopt_note {
        let msg = format!(
            "superopt ({so_ms:.1} ms): windows={} cands={} proven={} cegis_ce={} rewrites={} (raw_a64={}) ops_saved={}",
            st.windows_scanned,
            st.candidates_tested,
            st.prover_proven,
            st.counterexamples_found,
            st.rewrites_applied,
            st.raw_a64_rewrites,
            st.ops_saved,
        );
        if cfg.superopt_stats {
            eprintln!("[superopt] {msg}");
        }
        sc.notes.push(msg);
    }
    if let Some((st, ro_ms)) = rodata_note
        && (cfg.timings || st.before_bytes > st.after_bytes)
    {
        sc.notes.push(format!(
            "merge_rodata ({ro_ms:.1} ms): {} -> {} B (exact_dedup={}, suffix_merged={})",
            st.before_bytes, st.after_bytes, st.exact_deduped, st.suffix_merged
        ));
    }
    if want_score {
        sc.take_rejected(&rejected, ls, paths);
    } else {
        sc.take_rejected_reach(&rejected, ls, paths);
    }
    let who = if cfg.in_memory { "jit" } else if used_gpu { "gpu" } else { "cpu" };
    if cfg.in_memory {
        sc.stage("codegen + MAP_JIT (in-memory, 0 B disk)", ms(t));
    } else if cfg.target.is_elf() {
        sc.stage(&format!("codegen + elf ({who})"), ms(t));
    } else {
        sc.stage(&format!("codegen + link + sign ({who})"), ms(t));
    }
    drop(span);
    if cfg.target.is_macho() {
        sc.stage_sub("imports libSystem lacks (stubs)", t_imports);
    }
    if let Some(opt_ms) = ssa_opt_ms {
        sc.stage_sub("ssa opt + native arm64 backend", opt_ms);
    }
    for (i, r) in runs.iter().enumerate() {
        sc.stage_sub(&format!("back end run {} (then stubs what it rejected)", i + 1), *r);
    }
    if want_score && !cfg.in_memory {
        sc.out_bytes = std::fs::metadata(&cfg.out).map_or(0, |m| m.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::cfg_of;
    use concorde_lower::opt_mode as om;

    fn cfg_for(target: &str, args: &[&str]) -> Cfg {
        let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        let spec = concorde_load::TargetSpec::from_triple(target).expect("valid target triple");
        cfg_of(&owned, 2021, spec)
    }

    #[test]
    fn free_before_codegen_guards_giant_o0_ssa_and_high_rss_while_keeping_small_o0_fast_exit() {
        assert!(!should_free_before_codegen(false, false, 500));
        assert!(!should_free_before_codegen(false, false, 24_000));
        assert!(!should_free_before_codegen(false, false, 32_767));
        assert!(should_free_before_codegen(false, false, 32_768));
        assert!(should_free_before_codegen(false, false, 210_000));
        assert!(!should_free_before_codegen(false, true, 4_095));
        assert!(should_free_before_codegen(false, true, 4_096));
        assert!(should_free_before_codegen(true, false, 1));
    }

    #[test]
    fn ssa_opt_mode_maps_all_opt_tiers_and_skips_o0_and_fast() {
        assert_eq!(ssa_opt_mode(om::DEFAULT), 0);
        assert_eq!(ssa_opt_mode(om::FAST), 0);
        assert_eq!(ssa_opt_mode(om::O1), 1);
        assert_eq!(ssa_opt_mode(om::O2), 2);
        assert_eq!(ssa_opt_mode(om::O3), 3);
        assert_eq!(ssa_opt_mode(om::INTENSE_MIN), 4);
        assert_eq!(ssa_opt_mode(250), 4);
        assert_eq!(ssa_opt_mode(om::OS), 5);
        assert_eq!(ssa_opt_mode(om::OZ), 6);
    }

    #[test]
    fn ssa_opt_gating_respects_mode_target_pm_host_and_escape_hatch() {
        use concorde_opt::OptTarget;
        let base = |extra: &[&str]| cfg_for("aarch64-apple-darwin", extra);
        assert_eq!(ssa_opt_mode_for(&base(&[]), false, false), None);
        assert_eq!(ssa_opt_mode_for(&base(&["-O0"]), false, false), None);
        assert_eq!(ssa_opt_mode_for(&base(&["--fast"]), false, false), None);
        assert_eq!(ssa_opt_mode_for(&base(&["-O1"]), false, false), Some((1, OptTarget::Arm64Macos)));
        assert_eq!(ssa_opt_mode_for(&base(&["-O2"]), false, false), Some((2, OptTarget::Arm64Macos)));
        assert_eq!(ssa_opt_mode_for(&base(&["-O3"]), false, false), Some((3, OptTarget::Arm64Macos)));
        assert_eq!(ssa_opt_mode_for(&base(&["-O4"]), false, false), Some((4, OptTarget::Arm64Macos)));
        assert_eq!(ssa_opt_mode_for(&base(&["-Omax"]), false, false), Some((4, OptTarget::Arm64Macos)));
        assert_eq!(ssa_opt_mode_for(&base(&["-Os"]), false, false), Some((5, OptTarget::Arm64Macos)));
        assert_eq!(ssa_opt_mode_for(&base(&["-Oz"]), false, false), Some((6, OptTarget::Arm64Macos)));
        assert_eq!(ssa_opt_mode_for(&base(&["-O3"]), true, false), None);

        let mut pm = base(&["-O3"]);
        pm.pm_host = true;
        assert_eq!(ssa_opt_mode_for(&pm, false, false), None);

        // Throwaway Cargo `build_script_build` scripts skip heavy Fat-LTO SSA opt by default unless opted in.
        let mut bs = base(&["-O3"]);
        bs.build_script = true;
        assert_eq!(ssa_opt_mode_for(&bs, false, false), None);
        assert_eq!(ssa_opt_mode_for(&bs, false, true), Some((3, OptTarget::Arm64Macos)));

        // Wave 73: All 3 Concorde 1.0 targets (ARM64 macOS, ARM64 Linux ELF, x86_64 Linux ELF) are enabled!
        let arm64_linux = cfg_for("aarch64-unknown-linux-gnu", &["-O3"]);
        assert_eq!(ssa_opt_mode_for(&arm64_linux, false, false), Some((3, OptTarget::Arm64Linux)));
        let arm64_musl = cfg_for("aarch64-unknown-linux-musl", &["-O2"]);
        assert_eq!(ssa_opt_mode_for(&arm64_musl, false, false), Some((2, OptTarget::Arm64Linux)));
        let arm64_android = cfg_for("aarch64-linux-android", &["-O3"]);
        assert_eq!(ssa_opt_mode_for(&arm64_android, false, false), Some((3, OptTarget::Arm64Linux)));
        let x64_linux = cfg_for("x86_64-unknown-linux-gnu", &["-O3"]);
        assert_eq!(ssa_opt_mode_for(&x64_linux, false, false), Some((3, OptTarget::X86_64Linux)));
        let x64_musl = cfg_for("x86_64-unknown-linux-musl", &["-O4"]);
        assert_eq!(ssa_opt_mode_for(&x64_musl, false, false), Some((4, OptTarget::X86_64Linux)));
        // `-O0` and `--fast` remain 0-overhead disabled on Linux targets too.
        assert_eq!(ssa_opt_mode_for(&cfg_for("x86_64-unknown-linux-gnu", &["-O0"]), false, false), None);
        assert_eq!(ssa_opt_mode_for(&cfg_for("aarch64-unknown-linux-gnu", &["--fast"]), false, false), None);

        let x86_mac = cfg_for("x86_64-apple-darwin", &["-O3"]);
        assert_eq!(ssa_opt_mode_for(&x86_mac, false, false), Some((3, OptTarget::X86_64Macos)));
    }

    #[test]
    fn superopt_skips_build_scripts_and_pm_hosts_unless_opted_in() {
        let normal = cfg_for("aarch64-apple-darwin", &["-O4", "--superopt-budget=6h"]);
        assert!(should_run_superopt_for(&normal, false));
        assert_eq!(
            normal.superopt_budget,
            Some(concorde_superopt::BudgetSpec::Duration(std::time::Duration::from_secs(6 * 3600)))
        );

        let mut bs = cfg_for("aarch64-apple-darwin", &["-O4", "--superopt-budget=6h"]);
        bs.build_script = true;
        assert!(!should_run_superopt_for(&bs, false), "build scripts must skip superopt by default");
        assert!(should_run_superopt_for(&bs, true), "CONCORDE_SUPEROPT_BUILD_SCRIPTS=1 opts build scripts in");

        let mut pm = normal;
        pm.pm_host = true;
        assert!(!should_run_superopt_for(&pm, false));
        assert!(!should_run_superopt_for(&pm, true));

        let inf = cfg_for("aarch64-apple-darwin", &["-O4", "--superopt-budget=inf"]);
        assert!(should_run_superopt_for(&inf, false));
        assert_eq!(inf.superopt_budget, Some(concorde_superopt::BudgetSpec::Infinite));
        assert!(!concorde_superopt::BudgetSpec::Infinite.is_expired(Instant::now()));

        // Wave 106: `-O3` auto-enables fast zero-bloat GPU+E-Graph superopt across all 4 targets (unless `--no-superopt`
        // or build script / pm_host), while `-O0`/`-O1`/`-O2`/`-Os`/`-Oz` stay off by default.
        for triple in [
            "aarch64-apple-darwin",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-gnu",
            "x86_64-apple-darwin",
        ] {
            let o3 = cfg_for(triple, &["-O3"]);
            assert!(should_run_superopt_for(&o3, false), "-O3 should auto-enable superopt on {triple}");
            assert!(!o3.superopt_explicit);
            let o3_no = cfg_for(triple, &["-O3", "--no-superopt"]);
            assert!(!should_run_superopt_for(&o3_no, false), "--no-superopt must disable -O3 superopt on {triple}");
            let o2 = cfg_for(triple, &["-O2"]);
            assert!(!should_run_superopt_for(&o2, false), "-O2 must not enable superopt on {triple}");
        }
        let mut o3_bs = cfg_for("aarch64-apple-darwin", &["-O3"]);
        o3_bs.build_script = true;
        assert!(!should_run_superopt_for(&o3_bs, false));
        assert!(should_run_superopt_for(&o3_bs, true));
        let o4_no = cfg_for("aarch64-apple-darwin", &["-O4", "--no-superopt"]);
        assert!(!should_run_superopt_for(&o4_no, false));
    }

    #[test]
    fn paced_superopt_budget_scales_smoothly_from_tiny_crates_to_rustc() {
        use concorde_superopt::BudgetSpec::Duration;
        use std::time::Duration as D;

        // `-O3` fast zero-bloat tier: tiny crates/optfuzz stay <= 200ms, rustc gets 8s (paired w/ plateau early-exit).
        assert_eq!(paced_superopt_budget(om::O3, 50), Duration(D::from_millis(200)));
        assert_eq!(paced_superopt_budget(om::O3, 1_000), Duration(D::from_millis(200)));
        assert_eq!(paced_superopt_budget(om::O3, 2_500), Duration(D::from_secs(1)));
        assert_eq!(paced_superopt_budget(om::O3, 8_000), Duration(D::from_millis(2_500)));
        assert_eq!(paced_superopt_budget(om::O3, 25_000), Duration(D::from_secs(5)));
        assert_eq!(paced_superopt_budget(om::O3, 210_000), Duration(D::from_secs(8)));

        // `-O4` / `-Omax` deep nuclear tier: tiny kernels get 1s, rustc gets 60s.
        assert_eq!(paced_superopt_budget(om::INTENSE_MIN, 128), Duration(D::from_secs(1)));
        assert_eq!(paced_superopt_budget(om::INTENSE_MIN, 2_500), Duration(D::from_secs(5)));
        assert_eq!(paced_superopt_budget(om::INTENSE_MIN, 8_000), Duration(D::from_secs(20)));
        assert_eq!(paced_superopt_budget(om::INTENSE_MIN, 25_000), Duration(D::from_secs(45)));
        assert_eq!(paced_superopt_budget(250, 210_000), Duration(D::from_secs(60)));

        // Explicit `--superopt` on `-O2` stays lean.
        assert_eq!(paced_superopt_budget(om::O2, 400), Duration(D::from_millis(200)));
        assert_eq!(paced_superopt_budget(om::O2, 5_000), Duration(D::from_secs(2)));
        assert_eq!(paced_superopt_budget(om::O2, 50_000), Duration(D::from_secs(5)));
    }

    #[test]
    fn cold_superopt_glue_name_classifier_catches_fmt_drop_panic_and_keeps_hot_compute() {
        for cold in [
            "core::ptr::drop_in_place::<alloc::vec::Vec<u8>>",
            "<MyStruct as core::fmt::Debug>::fmt",
            "__RNvXs0_NtC4core3fmt5Debug3fmt",
            "core::panicking::panic_bounds_check",
            "core::option::unwrap_failed",
            "rustc_errors::DiagCtxt::emit_fatal",
            "std::backtrace::Backtrace::capture",
        ] {
            assert!(is_cold_superopt_glue_name(cold), "expected cold glue: {cold}");
        }
        for hot in [
            "hashbrown::raw::RawTableInner::find_or_find_insert_slot_inner",
            "rustc_middle::ty::intern_ref",
            "concorde_opt::gvn::run",
            "crc32_step",
            "format_bitmask_fast",
        ] {
            assert!(!is_cold_superopt_glue_name(hot), "must keep hot compute: {hot}");
        }
    }

    #[test]
    fn hotness_guided_superopt_mask_deprioritizes_cold_glue_ranks_loops_bitwise_simd_and_restores_flags() {
        use concorde_opt::ir::{AbiReg, Block, Inst, IntBinOp, SsaFn, Terminator, Ty};
        use std::time::Duration as D;

        let mk_fn = |id: u32, name: &str, depth: u16, bitwise: bool| {
            let mut f = SsaFn::new(id, name.into());
            let a = f.new_val(Ty::I64);
            let b = f.new_val(Ty::I64);
            let r = f.new_val(Ty::I64);
            let op = if bitwise { IntBinOp::Xor } else { IntBinOp::Add };
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    Inst::IntBin { dst: r, ty: Ty::I64, op, lhs: a, rhs: b },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]),
                loop_depth: depth,
                is_cold: false,
            });
            f
        };

        // 1. Static hotness strictly prioritizes inner loops + bitwise density + call fan-in.
        let flat_add = mk_fn(0, "flat_add", 0, false);
        let loop_xor = mk_fn(1, "loop_xor", 2, true);
        let (d0, s0) = static_superopt_hotness(&flat_add, 0);
        let (d1, s1) = static_superopt_hotness(&loop_xor, 16);
        assert_eq!((d0, d1), (0, 2));
        assert!(s1 > s0 * 10, "loop bitwise fn with call heat ({s1}) must vastly outrank flat add ({s0})");

        // 2. Masking hides cold `fmt`/`drop_in_place` glue (leaving hot compute untouched) and restores `is_cold`!
        let mut fns: Vec<Option<SsaFn>> = Vec::with_capacity(80);
        fns.push(Some(mk_fn(0, "<Foo as core::fmt::Debug>::fmt", 1, true)));
        fns.push(Some(mk_fn(1, "core::ptr::drop_in_place::<Bar>", 0, false)));
        let mut already_cold = mk_fn(2, "already_cold_fn", 0, false);
        already_cold.is_cold = true;
        fns.push(Some(already_cold));
        for i in 3..80u32 {
            fns.push(Some(mk_fn(i, &format!("hot_compute_{i}"), 1, true)));
        }
        let budget = concorde_superopt::BudgetSpec::Duration(D::from_secs(10));
        let masked = mask_cold_superopt_candidates(&mut fns, &budget, 16);
        assert_eq!(masked, vec![0, 1]);
        assert!(fns[0].as_ref().unwrap().is_cold);
        assert!(fns[1].as_ref().unwrap().is_cold);
        assert!(fns[2].as_ref().unwrap().is_cold);
        assert!(!fns[3].as_ref().unwrap().is_cold);

        restore_cold_superopt_candidates(&mut fns, &masked);
        assert!(!fns[0].as_ref().unwrap().is_cold);
        assert!(!fns[1].as_ref().unwrap().is_cold);
        assert!(fns[2].as_ref().unwrap().is_cold, "pre-existing is_cold must remain true after restore");

        // 3. Parallel giant-module Top-K path (`n > 4_096`, budget <= 3s -> top_k = 2_048): keeps top hot loop/bitwise
        // functions unmasked, masks cold tail deterministically, and restores every masked flag cleanly.
        let mut giant: Vec<Option<SsaFn>> = Vec::with_capacity(4_500);
        for i in 0..4_500u32 {
            let hot = i < 16;
            giant.push(Some(mk_fn(i, &format!("fn_{i}"), if hot { 2 } else { 0 }, hot)));
        }
        let fast_budget = concorde_superopt::BudgetSpec::Duration(D::from_millis(2_500));
        let giant_masked = mask_cold_superopt_candidates(&mut giant, &fast_budget, 256);
        assert_eq!(giant_masked.len(), 4_500 - 2_048);
        for i in 0..16usize {
            assert!(!giant[i].as_ref().unwrap().is_cold, "top hot fn_{i} must remain active for superopt");
        }
        restore_cold_superopt_candidates(&mut giant, &giant_masked);
        assert!(giant.iter().all(|f| !f.as_ref().unwrap().is_cold));
    }
}
