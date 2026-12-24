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

/// Background resolution of already-known Mach-O native dylibs, frameworks, and static-archive wrappers overlapped
/// with `lower_all` (`None` with zero thread spawn when no native libraries or frameworks are linked).
pub(crate) struct PreNativeLibs {
    handle: std::thread::JoinHandle<Result<crate::native::NativeLibs, String>>,
    names: Vec<String>,
    dirs: Vec<String>,
    frameworks: Vec<String>,
    fw_dirs: Vec<String>,
}

/// Starts resolving already-known Mach-O native libraries & frameworks on a background thread before `lower_all` so
/// `libLLVM.dylib` export-trie disk reads, `dlopen_shared`, and static-archive `clang -dynamiclib` wrapper builds
/// overlap 100% with lowering.
pub(crate) fn start_pre_native(cfg: &Cfg, cr: &Crates<'_>, link_frameworks: &[String]) -> Option<PreNativeLibs> {
    if cfg.output_kind == crate::pipeline::OutputKind::Staticlib || !cfg.target.is_macho() || cfg.in_memory {
        return None;
    }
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
    Some(PreNativeLibs { handle, names, dirs, frameworks, fw_dirs })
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
        if crate::rss::over_fraction(1, 2) {
            // High memory pressure (`>= 50%` of RSS watchdog limit): synchronously free dead front-end (`rest`:
            // `Loaded` + `Expander` + `Cols` + `TokBufs`), `sworld`, and `teardown` (`TypedBody`s + `OnDemand`) in
            // parallel BEFORE `codegen` allocates the output binary + code buffers, reclaiming 2–4 GiB on giant crates
            // (0 ms overhead on normal/small builds).
            std::thread::scope(|scope| {
                if let Some(pm) = pm {
                    scope.spawn(move || drop(pm));
                }
                spawn_teardown(scope, cfg.threads, teardown, Some(DropRest(rest)), sworld);
            });
            let r = codegen(cfg, sc, cr, &mut lowered, &facts.paths, &mut gpu, None, awake);
            std::mem::forget((gpu, facts, lowered));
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
        (concorde_load::Arch::Aarch64, concorde_load::Os::Linux | concorde_load::Os::None) => {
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
    cfg.superopt && !cfg.pm_host && (!cfg.build_script || allow_bs_env)
}

/// Whether Wave 65 (or legacy) superoptimization should run on this build: skips proc-macro hosts and
/// Cargo `build_script_build` scripts by default so `-O4 --superopt-budget=15s` spends 100% of its
/// budget on the target crate unless `CONCORDE_SUPEROPT_BUILD_SCRIPTS=1` opts in.
#[inline]
pub(crate) fn should_run_superopt(cfg: &Cfg) -> bool {
    if !cfg.superopt || cfg.pm_host {
        return false;
    }
    if !cfg.build_script {
        return true;
    }
    let allow = std::env::var_os("CONCORDE_SUPEROPT_BUILD_SCRIPTS")
        .is_some_and(|v| !v.is_empty() && v != "0");
    should_run_superopt_for(cfg, allow)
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
                    let libs = if let Some(pre) = pre_native {
                        let mut libs =
                            pre.handle.join().map_err(|_| "native library discovery thread panicked".to_string())??;
                        let extra: Vec<String> = lib_names(
                            ls.link_libs.iter().filter(|n| !pre.names.iter().any(|p| p == crate::native::lib_name(n))),
                        );
                        if !extra.is_empty()
                            && !libs.extend_for_target(cfg.target, &extra, &pre.dirs, &[], &pre.fw_dirs)?
                        {
                            let mut all = pre.names;
                            all.extend(extra);
                            libs = crate::native::NativeLibs::find_for_target(
                                cfg.target,
                                &all,
                                &pre.dirs,
                                &pre.frameworks,
                                &pre.fw_dirs,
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
                    let names =
                        dedup_strs(cfg.libs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.link)).chain(&ls.link_libs));
                    let dirs = dedup_strs(cfg.lib_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.search)));
                    let libs = crate::native::find_elf_libs(cfg.target, &names, &dirs, cfg.static_pie)?;
                    (m.link_files, m.dylibs) = (libs.files, libs.sonames);
                    vec![]
                }
            } else {
                vec![]
            };
            let t_imports = ms(t);
            let mut runs = vec![];
            // Wave 58: Rodata deduplication & string-tail merging (`--merge-rodata`, auto-on in `-Os`/`-Oz`).
            // Runs before `concorde-opt` so deduplicated rodata offsets lift straight into `NativeReloc::RodataAddr`.
            let rodata_note = if cfg.merge_rodata && !cfg.pm_host && !cfg.build_script {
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
                let st = if run_superopt {
                    let default_budget = if matches!(cfg.opt_mode, concorde_lower::opt_mode::INTENSE_MIN..=250) {
                        concorde_superopt::BudgetSpec::Duration(std::time::Duration::from_secs(10))
                    } else {
                        concorde_superopt::BudgetSpec::Duration(std::time::Duration::from_secs(2))
                    };
                    let budget = cfg.superopt_budget.unwrap_or(default_budget);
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
                        let pst = crate::superopt_ssa::run_ssa_superopt(fns, inner_cfg, pcfg.clone());
                        ssa_superopt_note = Some((pst, ms(t_so), turns.report()));
                    })
                } else {
                    concorde_opt::optimize_module(m, ocfg)
                };
                Some((mode, st, ms(t_opt)))
            } else {
                if m.has_nonnull {
                    m.clear_nonnull(0..m.n_ops);
                }
                None
            };
            // Legacy IR-level superoptimizer (ONLY when native SSA superopt did not run, e.g. `-O0 --superopt`,
            // `CONCORDE_NO_SSA_OPT=1`, or non-Mach-O targets).
            let superopt_note = if run_superopt && ssa_superopt_note.is_none() {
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
            // Wave 58: Compact EH / LSDA deduplication (`--compact-eh`, auto-on in `-Oz`).
            if cfg.compact_eh && !cfg.pm_host {
                m.compact_eh = true;
            }
            // Strip local `LC_SYMTAB` symbols on ephemeral `/tmp/concorde-pm-*/host` binaries (shrinking `strtab` +
            // SHA-256 `codesign` overhead by ~30-40%), restoring `m.names` afterwards if `undo` will hand the shared
            // module back to the target program's build (`RUST_BACKTRACE=1` on the target binary stays 100% intact).
            let saved_names = if cfg.pm_host && crate::pm::strip_host_syms() && !m.names.is_empty() {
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
                    cfg.pm_host,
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
                    cfg.pm_host,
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
    }
}
