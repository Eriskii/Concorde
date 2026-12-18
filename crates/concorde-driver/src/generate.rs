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

/// What lowering hands code generation: the merged module, lowering's stats, whether each root is a const or static
/// initializer (by root in `Stats::root_fids` order, for the scoreboard), and the answer to which imports libSystem
/// lacks, asked beside the merge (`Opts::import_check`).
pub(crate) struct Lowered {
    pub m: ModuleBuf,
    pub ls: concorde_lower::Stats,
    pub root_const: Vec<bool>,
    pub missing: Option<(std::thread::JoinHandle<Vec<bool>>, Vec<u32>, usize)>,
    pub link_frameworks: Vec<String>,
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
    if !keep && !cfg.pm_host {
        let pm = world.ex.pm.take();
        let (mut gpu, rest) = world.into_parts();
        let r = if let Some(pm) = pm {
            std::thread::scope(|scope| {
                scope.spawn(move || drop(pm));
                codegen(cfg, sc, cr, &mut lowered, &facts.paths, &mut gpu, None, awake)
            })
        } else {
            codegen(cfg, sc, cr, &mut lowered, &facts.paths, &mut gpu, None, awake)
        };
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
    let (m, ls) = (&mut lowered.m, &lowered.ls);
    let (root_const, missing, link_frameworks) = (
        std::mem::take(&mut lowered.root_const),
        lowered.missing.take(),
        std::mem::take(&mut lowered.link_frameworks),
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
            let mut rejected = if cfg.target.is_macho() && !is_staticlib {
                let names = dedup_strs(cfg.libs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.link)).chain(&ls.link_libs));
                let dirs = dedup_strs(cfg.lib_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.search)));
                let frameworks = dedup_strs(
                    cfg.frameworks.iter().chain(cr.libs.iter().flat_map(|m| &m.1.frameworks)).chain(&link_frameworks),
                );
                let fw_dirs = dedup_strs(cfg.framework_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.framework_search)));
                let libs = crate::native::NativeLibs::find_for_target(cfg.target, &names, &dirs, &frameworks, &fw_dirs)?;
                crate::codegen::check_imports(m, cfg.target, ls, paths, cfg.keep_going, missing, &libs, undo.as_deref_mut())?
            } else {
                if cfg.target.is_elf() && !is_staticlib {
                    let names =
                        dedup_strs(cfg.libs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.link)).chain(&ls.link_libs));
                    let dirs = dedup_strs(cfg.lib_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.search)));
                    if !names.is_empty() && !dirs.is_empty() {
                        m.static_archives = crate::native::find_elf_static_archives(&names, &dirs);
                    }
                }
                vec![]
            };
            let t_imports = ms(t);
            let mut runs = vec![];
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
            let cg_res = crate::codegen::compile(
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
            );
            if let Some(names) = saved_names
                && restore_names
            {
                m.names = names;
            }
            let (cg_rej, used_gpu) = cg_res?;
            rejected.extend(cg_rej);
            Ok::<_, String>((rejected, t_imports, runs, used_gpu))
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
    let (rejected, t_imports, runs, used_gpu) = cg?;
    if want_score {
        sc.take_rejected(&rejected, ls, paths);
    } else {
        sc.take_rejected_reach(&rejected, ls, paths);
    }
    let who = if used_gpu { "gpu" } else { "cpu" };
    if cfg.target.is_elf() {
        sc.stage(&format!("codegen + elf ({who})"), ms(t));
    } else {
        sc.stage(&format!("codegen + link + sign ({who})"), ms(t));
    }
    drop(span);
    if cfg.target.is_macho() {
        sc.stage_sub("imports libSystem lacks (stubs)", t_imports);
    }
    for (i, r) in runs.iter().enumerate() {
        sc.stage_sub(&format!("back end run {} (then stubs what it rejected)", i + 1), *r);
    }
    if want_score {
        sc.out_bytes = std::fs::metadata(&cfg.out).map_or(0, |m| m.len());
    }
    Ok(())
}
