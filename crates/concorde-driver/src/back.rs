//! Everything after the front: tables, body preparation, co-processed type checking (`sched.rs`), session setup,
//! lowering, and code generation (`generate.rs`).

use crate::bodies::{is_const, linked_crates, pick_body_defs};
use crate::devaids::*;
use crate::generate::{Lowered, Teardown, generate};
use crate::pipeline::*;
use crate::pm::share::HostTyped;
use crate::sched::{CoCheckOut, EnvPhase, Lowering, PhaseSched, backend_uses_gpu, co_check};
pub(crate) use crate::sched::{Handed, Handoff, HostLowered};
use crate::score::Score;
use crate::tables::tables_and_sources;
use concorde_check::exec::{Shared, Verdict};
use concorde_check::prep::{WorldRefs, dump_with_items, prepare_flat, resolve_flat};
use concorde_check::session::{Provider, Session};
use concorde_codegen::ir::ModuleBuf;
use concorde_cpu::trace;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

/// Whether eager type checking covers all linked crates (`CONCORDE_CHECK_ALL=1`) instead of restricting to `own`
/// crates on `concorde check` (and on-demand builds).
pub(crate) fn check_all_env() -> bool {
    std::env::var_os("CONCORDE_CHECK_ALL").as_deref() == Some(std::ffi::OsStr::new("1"))
}

/// Whether lowering uses full non-generic root enumeration (`CONCORDE_LOWER_ALL=1`) instead of reachability-only
/// lowering (`roots = vec![]`).
pub(crate) fn lower_all_env() -> bool {
    std::env::var_os("CONCORDE_LOWER_ALL").as_deref() == Some(std::ffi::OsStr::new("1"))
}

/// Whether lowering uses reachability-only roots (`roots = vec![]`) for `cfg`: enabled on normal non-`keep_going`
/// `Bin` builds (including `--test` and `build.rs`) and standalone `pm_host` builds (where `host.rs`'s `main`
/// registers every served proc macro directly) unless `CONCORDE_LOWER_ALL=1` is set; keeps full `roots_of` for
/// user `keep_going` / `scoreboard`, `Cdylib`, `Staticlib`, and shared-world `host` (`keep == true`).
pub(crate) fn use_main_only_lower(cfg: &Cfg, keep: bool, lower_all: bool) -> bool {
    !lower_all && (!cfg.keep_going || cfg.pm_host) && cfg.output_kind == OutputKind::Bin && !keep
}

/// Whether `std`/registry bodies are type-checked on demand during reachability-only lowering (`OnDemand`) while the
/// eager check covers only `own` crates (user + non-registry local libs): normal standalone `Bin` builds unless
/// `CONCORDE_CHECK_ALL=1` / `CONCORDE_LOWER_ALL=1` / `--keep-going`; never on shared-world builds.
pub(crate) fn use_on_demand(cfg: &Cfg, keep: bool, shared: bool) -> bool {
    !cfg.check_only && !shared && use_main_only_lower(cfg, keep, lower_all_env()) && !check_all_env()
}

/// Whether the eager check covers only `own` crates (`concorde check`, or `use_on_demand`): the front's side job then
/// skips flattening every `std` body ahead (`PreFlat`).
pub(crate) fn eager_own_only(cfg: &Cfg, keep: bool, shared: bool) -> bool {
    let own_only_check = cfg.check_only && !keep && !cfg.pm_host && !cfg.keep_going && !check_all_env();
    own_only_check || use_on_demand(cfg, keep, shared)
}

/// What `back` returns: the user crate's source files (dep-info) and, for a shared-world macro host, the Metal
/// context, loader output, expander, and typed bodies handed to the program's build.
pub(crate) struct BackOut {
    pub user_files: Vec<std::path::PathBuf>,
    pub tracked_inputs: Vec<std::path::PathBuf>,
    pub keep: Option<concorde_front::run::HostBack>,
    pub typed: Option<HostTyped>,
}

macro_rules! world_refs {
    ($w:expr, $ctx:expr, $bodies:expr) => {
        WorldRefs { corpus: &$w.corpus, resolved: &$w.resolved, ctx: $ctx, bodies: $bodies, merged_old: &$w.merged_old }
    };
}

/// Everything after the front: tables, bodies, type check, lowering, and code generation for `cr`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn back(
    cfg: &Cfg,
    sc: &mut Score,
    cr: &Crates<'_>,
    front: concorde_front::Front,
    side: Side,
    host: Option<&Handoff>,
    from_host: Option<HostTyped>,
    tw_ctx: Option<&crate::store::TypeWorldCtx>,
) -> Result<BackOut, String> {
    let keep = host.is_some();
    let check_only = cfg.check_only && host.is_none() && !cfg.pm_host;
    let sched = PhaseSched::new(cfg.threads, cfg.build_script);
    if !check_only {
        sched.warm_lower_pool();
    }
    expand_diags(&front);
    if body_hash() {
        front.digest().iter().for_each(|l| eprintln!("[hash] front: {l}"));
    }
    sc.notes.push(format!("front: {}", front.timings.report()));
    let t = Instant::now();
    let span = trace::span("world");
    let mut world = front.into_world()?;
    // Release lowering-only Metal scratch buffers (`~770 MiB–1.15 GiB` on 380–450 crates) and unused boot prefaulted
    // mappings immediately after `front` finishes (before `Dump` borrows `world.lowered` or `tables`/`check` run).
    world.lowered.release_scratch();
    concorde_cpu::purge_page_cache();
    if crate::rss::over_fraction(2, 5) {
        drop(world.ctx.take_scratch());
        concorde_cpu::purge_alloc_caches();
    }
    if !sched.caps.has_gpu() {
        // `--units no-gpu`: the front end's names, which have no CPU version, were the last to use the GPU.
        concorde_gpu::release_lock_when_idle();
    }
    let cpu_body_parse = std::env::var_os("CONCORDE_BODY_PARSE").as_deref() == Some(std::ffi::OsStr::new("cpu"));
    let backend_gpu = backend_uses_gpu(sched.caps, cfg);
    if sched.caps.has_gpu() && !cpu_body_parse {
        concorde_syntax::register(&mut world.ctx)?;
    }
    // Release the cross-process GPU lock immediately after `front` whenever body parsing, type checking, and the
    // backend all run on CPU (e.g. concurrent Cargo `build_script_build`s and `-O1..-Oz` CPU-body-parse builds).
    if sched.caps.has_gpu()
        && cpu_body_parse
        && !backend_gpu
        && (cfg.build_script || check_only || std::env::var_os("CONCORDE_CHECK_CPU_ONLY").is_some_and(|v| v == "1"))
    {
        concorde_gpu::release_lock_when_idle();
    }
    // Keep the GPU awake across `co_check -> lower gpu_merge -> gpu codegen`; skipped for concurrent Cargo build
    // scripts, `check_only`, and native SSA builds (`-O1..-Oz` without `--superopt`) that never invoke GPU codegen.
    let mut awake = (!cfg.build_script && !check_only && backend_gpu)
        .then(|| concorde_gpu::awake::Awake::start(&mut world.ctx).ok())
        .flatten();
    sc.stage("world", ms(t));
    drop(span);

    let t = Instant::now();
    let span = trace::span("tables");
    let strips = vec![cr.strip.clone(), format!("{}/", cr.abs.parent().unwrap().to_string_lossy())];
    let span_d = trace::span("tables: dump");
    let dump = dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    drop(span_d);
    let span_w = trace::span("tables: prepare_world");
    let user = user_crate(&dump)?;
    let lib_ids = lib_crates(&world.ld, &cr.libs);
    let user_files = user_files(&world.ld);
    let mut tracked_inputs = if cfg.incremental.is_some() && !cfg.pm_host {
        crate::pipeline::tracked_inputs(&world.ld, cfg)
    } else {
        Vec::new()
    };
    let pass2_skip = host.filter(|h| h.lowering).map(|h| {
        let names: Vec<&str> = world.corpus.specs.iter().map(|s| s.name.as_str()).collect();
        pass2_skip_crates(&names, user, &lib_ids, &h.host_only_libs, h.program_uses_proc_macro)
    });
    let standalone_pm_no_ovf = cfg.pm_host && host.is_none_or(|h| !h.lowering) && !cfg.overflow_checks;
    let lib_krates = lib_krates(cfg, cr, user, &lib_ids, standalone_pm_no_ovf);
    // Libraries outside Cargo's registry fail the build on type errors like the user crate; registry crates are
    // counted like std (docs/TYPES.md, rule 514).
    let own_libs: Vec<u32> = cr
        .libs
        .iter()
        .zip(&lib_ids)
        .filter(|((_, m), _)| !crate::libs::in_registry(&m.root))
        .filter_map(|(_, id)| *id)
        .collect();
    let own: Vec<u32> = std::iter::once(user).chain(own_libs).collect();
    let own_only_check = check_only && !cfg.keep_going && !check_all_env();
    // A decoupled shared world's host (`Handoff::on_demand`) checks on demand too.
    let host_on_demand = host.is_some_and(|h| h.on_demand);
    let on_demand = host_on_demand || use_on_demand(cfg, keep, from_host.is_some());
    let eager_own = own_only_check || on_demand;
    // Verified crate boundary separating immutable prefix crates (`std + opts.libs[0..prefix_lib_count]`) from
    // mutable workspace/user crates for zero-copy `.cctw` prefix mounting (`P1-1A` Phase 3).
    let tw_min_non_prefix_krate: Option<u32> = if on_demand
        && !keep
        && !cfg.pm_host
        && !cfg.keep_going
        && from_host.is_none()
        && let Some(ctx) = tw_ctx
        && ctx.prefix_lib_count <= lib_ids.len()
        && lib_ids[..ctx.prefix_lib_count].iter().all(Option::is_some)
    {
        let min_non = std::iter::once(user)
            .chain(lib_ids[ctx.prefix_lib_count..].iter().flatten().copied())
            .min()
            .unwrap_or(user);
        let max_pref = lib_ids[..ctx.prefix_lib_count].iter().flatten().copied().max();
        max_pref.is_none_or(|m| m < min_non).then_some(min_non)
    } else {
        None
    };
    let lib_ids: Vec<u32> = lib_ids.into_iter().flatten().collect();
    let env_phase = EnvPhase::start(cfg.threads);
    let specs = &world.corpus.specs;
    let host_typed = from_host.as_ref().map(|h| &*h.typed);
    let host_defs_cell: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    let own_ref = &own;
    let ast_n = world.corpus.parsed.ast.n_nodes;
    let ast_head = &world.corpus.parsed.ast.head.as_slice()[..ast_n];
    let ast_size = &world.corpus.parsed.ast.size.as_slice()[..ast_n];
    let pick = |f: &concorde_check::facts::Facts, sw: &concorde_ty::solve_cpu::World| {
        let linked = linked_crates(specs, f, sw, user, &lib_ids, cfg.test.is_some());
        let (all, total_body_defs) =
            pick_body_defs(f, sw, ast_head, ast_size, &linked, own_ref, eager_own, host_typed.is_some());
        let defs = match host_typed {
            Some(h) => {
                let own_mask: Vec<bool> = if eager_own {
                    let max_k = own_ref.iter().copied().max().map_or(0, |k| k as usize + 1);
                    let mut m = vec![false; max_k];
                    for &k in own_ref {
                        m[k as usize] = true;
                    }
                    m
                } else {
                    Vec::new()
                };
                let mut defs = Vec::with_capacity(all.len() / 8 + 64);
                let mut hdefs = Vec::with_capacity(all.len());
                for d in all {
                    if h.contains_key(&d) {
                        hdefs.push(d);
                    } else if !eager_own
                        || f.krate.get(d as usize).is_some_and(|&k| own_mask.get(k as usize).copied().unwrap_or(false))
                    {
                        defs.push(d);
                    }
                }
                let _ = host_defs_cell.set(hdefs);
                defs
            }
            None => all,
        };
        (linked, defs, total_body_defs)
    };
    let release_after_body_paths = sched.caps.has_gpu() && (cfg.build_script || (cpu_body_parse && !backend_gpu));
    let tables_r = tables_and_sources(
        cfg,
        sc,
        &world,
        &dump,
        &strips,
        env_phase.early(),
        pick,
        side,
        release_after_body_paths,
    );
    env_phase.mark_tables_done();
    let (mut tables, mut src, mut flat_ahead, bodies) = tables_r?;
    if let Some(b) = bodies {
        world.bodies = Some(b);
    }
    // Release the cross-process GPU lock immediately once `body_paths` + `tables` finish when no GPU work remains.
    if world.bodies.is_some()
        && release_after_body_paths
        && std::env::var_os("CONCORDE_CHECK_CPU_ONLY").is_some_and(|v| v == "1")
    {
        concorde_gpu::release_lock_when_idle();
    }
    drop(span_w);
    // Once `World::build` inside `tables_and_sources` has copied `prow0`, `dof`, `lang_tok`, and `index`'s impl/trait
    // tables into CPU vectors, release those `~200–300 MiB` of Metal buffers on giant graphs or tight RSS budgets.
    let dump = if should_release_post_world(crate::rss::over_fraction(1, 3), world.corpus.specs.len()) {
        drop(dump);
        world.lowered.release_post_world();
        dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[])
    } else {
        dump
    };
    if crate::rss::over_fraction(2, 5) {
        drop(world.ctx.take_scratch());
        concorde_cpu::purge_alloc_caches();
    }
    sc.stage("tables (solver world, facts) [cpu]", ms(t));
    drop(span);
    for (k, v) in &tables.stats.ms {
        sc.stage_sub(k, *v);
    }

    let (sw, tcx, (linked, defs, total_body_defs)) = env_phase.early().get().expect("the tables put the solver world");
    let total_body_defs = *total_body_defs;
    let host_defs: Vec<u32> = host_defs_cell.into_inner().unwrap_or_default();
    let (defs, host_defs) = (defs.as_slice(), host_defs.as_slice());
    let host_n_real = from_host.as_ref().map_or(0, |h| h.n_real);
    let from_host_def = |d: u32| d < host_n_real;
    sc.crates = world.corpus.specs.iter().zip(linked).filter(|(_, l)| **l).map(|(s, _)| s.name.clone()).collect();
    let want_score =
        cfg.timings || (cfg.keep_going && !cfg.pm_host) || std::env::var_os("CONCORDE_FAIL_LIST").is_some();
    let main_only_lower = use_main_only_lower(cfg, keep, lower_all_env());
    let run_host_pass2 = host.is_some_and(|h| h.pass2);

    // Parse, expand, flatten, resolve: one batch.
    let t = Instant::now();
    let span_prep = trace::span("bodies prep");
    let beside = world.bodies.is_some();
    let flat = {
        let refs = world_refs!(world, &world.ctx, world.bodies.as_ref());
        let br = world.bodies.as_ref().filter(|_| beside);
        match (br, flat_ahead.take()) {
            (Some(b), Some(flat)) => {
                if src.leaf_rec.is_empty() && !b.bodies.is_empty() {
                    let old = &world.merged_old;
                    let (ix, ()) = sched.co_run(
                        || tables.add_body_records(&dump, sw, Some(b)),
                        move || concorde_check::prep::records::leaf_index(b, old),
                    );
                    src.leaf_rec = ix;
                } else {
                    tables.add_body_records(&dump, sw, Some(b));
                }
                Ok(flat)
            }
            (Some(b), None) => {
                if src.leaf_rec.is_empty() && !b.bodies.is_empty() {
                    let old = &world.merged_old;
                    let (ix, flat) = sched.co_run(
                        || {
                            tables.add_body_records_beside(&dump, sw, b, || {
                                prepare_flat(&mut world.ex, &refs, &mut src, sw, defs, cfg.threads)
                            })
                        },
                        move || concorde_check::prep::records::leaf_index(b, old),
                    );
                    src.leaf_rec = ix;
                    flat
                } else {
                    tables.add_body_records_beside(&dump, sw, b, || {
                        prepare_flat(&mut world.ex, &refs, &mut src, sw, defs, cfg.threads)
                    })
                }
            }
            (None, Some(flat)) => Ok(flat),
            (None, None) => prepare_flat(&mut world.ex, &refs, &mut src, sw, defs, cfg.threads),
        }
    };
    if !beside {
        let span = trace::span("bodies prep: wait for every body's paths");
        if let Some(b) = world.body_paths()? {
            world.bodies = Some(b);
        }
        drop(span);
        let (br, old) = (world.bodies.as_ref(), &world.merged_old);
        let (ix, ()) = sched.co_run(
            || tables.add_body_records(&dump, sw, br),
            || br.map(|b| concorde_check::prep::records::leaf_index(b, old)),
        );
        if let Some(ix) = ix {
            src.leaf_rec = ix;
        }
    }
    if body_hash()
        && let Some(b) = &world.bodies
    {
        eprintln!("[hash] front: {}", concorde_front::digest::body_paths_line(b));
    }
    let (batch, checked) = {
        let refs = world_refs!(world, &world.ctx, world.bodies.as_ref());
        let facts = &tables.facts;
        let mut batch = flat.and_then(|f| resolve_flat(f, &world.ex, &refs, &dump, &src, facts, sw, cfg.threads));
        drop(span_prep);
        // For concurrent Cargo `build_script_build` processes (where `co_check` and lower run on CPU), release the
        // cross-process GPU lock immediately now that `front` + `body_paths` + body parse are done (GPU codegen will
        // burst-acquire it for `< 1 ms` later).
        if sched.caps.has_gpu()
            && (cfg.build_script || !backend_gpu)
            && std::env::var_os("CONCORDE_CHECK_CPU_ONLY").is_some_and(|v| v == "1")
        {
            concorde_gpu::release_lock_when_idle();
        }
        let checked = batch.as_mut().ok().map(|b| {
            co_check(
                sched,
                b,
                t,
                &mut world.ex,
                &refs,
                &dump,
                &mut src,
                facts,
                sw,
                tcx,
                env_phase.later(),
                host_defs,
                &from_host_def,
                &own,
                (!keep).then_some(linked.as_slice()),
                own_only_check,
                total_body_defs,
                host.is_some_and(|h| h.lowering),
                run_host_pass2,
                check_only,
                backend_gpu,
                main_only_lower || (keep && !run_host_pass2),
                want_score,
                cfg.target.is_macho().then_some(lib_krates.as_ref()),
            )
        });
        (batch, checked)
    };
    let (sworld, tcx, env_tab, env_ms) = env_phase.finish();
    let mut p = tables.with(Some((sworld, tcx)));
    let batch = batch?;
    let CoCheckOut {
        tr,
        shared,
        new_tcx,
        adts,
        sig,
        sig_done,
        sig_left,
        mut ahead,
        body_kind,
        roots,
        ex_copy,
        link_frameworks,
        prepared,
        prep_ms,
        check_ms,
    } = checked.unwrap();
    p.tcx = new_tcx;
    let adt_ms = adts.1;
    let (mut adts_opt, adts_bg) = if run_host_pass2 && !check_only {
        let a = adts.0.expect("ADT table");
        let h = std::thread::spawn(move || {
            let b = a.clone();
            (a, b)
        });
        (None, Some(h))
    } else {
        (adts.0, None)
    };
    let mut deferred_drops: Vec<Box<dyn std::any::Any + Send>> = Vec::new();
    let high_mem = is_high_mem_world(total_body_defs, crate::rss::over_fraction(1, 2));
    let defer_prep_drops = !keep && !cfg.pm_host && !high_mem;
    macro_rules! maybe_defer {
        ($v:expr) => {
            if defer_prep_drops { deferred_drops.push(Box::new($v)); } else { drop($v); }
        };
    }
    // Free prep-only buffers immediately on massive multi-hundred-crate builds (e.g. 380-crate Bevy) to cap peak RSS,
    // or defer them into `Teardown` on normal one-shot builds to keep them off the post-check critical path.
    if let Some(pre) = src.pre.take() {
        if want_score {
            let (taken, missed) = (pre.taken.load(Relaxed), pre.missed.load(Relaxed));
            sc.notes.push(format!("bodies flattened ahead: {taken} taken, {missed} flattened during preparation"));
        }
        maybe_defer!(pre);
    }
    if on_demand {
        // Kept for `OnDemand`, which prepares `std` bodies during lowering from the GPU body-path records.
    } else if defer_prep_drops {
        deferred_drops.push(Box::new(std::mem::take(&mut src.leaf_rec)));
    } else {
        drop(src.gpu.take());
        src.leaf_rec = Default::default();
        drop(world.bodies.take());
    }
    sc.stage("bodies: parse+expand, flatten, resolve", prep_ms);
    sc.stage_sub("param envs of all defs, overlapped with preparation and the check [cpu, threads]", env_ms);
    for (k, v) in &batch.ms {
        sc.stage_sub(k, *v);
    }
    if batch.parse_gpu_ms > 0.0 {
        sc.notes.push(format!("body parse: {:.1} ms of GPU time", batch.parse_gpu_ms));
    }
    sc.take_batch(&batch);
    sc.prepared = prepared;
    if want_score {
        sc.with_body_consts = body_kind.iter().filter(|x| x.1).count();
        for &(_, why) in &batch.fails {
            let stage = if why.starts_with("parse") { 0 } else { 1 };
            sc.fail(stage, why.to_string());
        }
        sc.roots_consts = roots.iter().filter(|&&d| is_const(&p.sworld, d)).count();
    }
    maybe_defer!(body_kind);
    sc.roots = roots.len();

    if let Some(et) = env_tab {
        let _sp = trace::span("back: install the param envs");
        let st = concorde_check::gpu::env::install(&mut p.sworld, et);
        sc.notes.push(format!("param envs: {} for {} defs, {} clauses", st.envs, st.defs, st.clauses));
    }
    sc.stage(&format!("type check (T4) [cpu, {} threads]", cfg.threads), check_ms);
    sc.stage_sub("check + export deltas [cpu, threads]", tr.check_ms);
    sc.stage_sub("import types, chunk by chunk beside the workers [cpu, 1 thread]", tr.import_ms);
    sc.stage_sub("finish results (rewrite, bodies in, Arcs), chunk by chunk beside [cpu, summed]", tr.fix_ms);
    sc.stage_sub("lowering's ADT table, overlapped [cpu, 1 thread]", adt_ms);
    sc.notes.push(format!(
        "check: {} chunks, solver copies {:.1} ms summed, {} new types/list words imported, {} solver panics, rounds max {}",
        tr.chunks, tr.setup_ms, tr.new_types, tr.panics, tr.stats.rounds_total
    ));
    sc.checked = shared.ordered.len();
    if want_score {
        tr.verdicts.iter().for_each(|v| sc.verdict(v));
    }
    if std::env::var_os("CONCORDE_FAIL_LIST").is_some() {
        let v: Vec<String> = (shared.ordered.iter().zip(&tr.verdicts))
            .filter(|(_, v)| !matches!(v, Verdict::Clean))
            .map(|(tb, v)| format!("check\t{}\t{v:?}", p.facts.paths.get(tb.def as usize).map_or("", |s| s.as_str())))
            .collect();
        crate::score::fail_list(&v, true);
    }
    // Sparse map: only non-clean verdicts (missing defs default to `Verdict::Clean` in `pm/share.rs`).
    let verdicts: concorde_ty::solve_cpu::tcx::FxMap<u32, Verdict> = match keep {
        true => shared
            .ordered
            .iter()
            .zip(&tr.verdicts)
            .filter(|(_, v)| !matches!(v, Verdict::Clean))
            .map(|(tb, v)| (tb.def, v.clone()))
            .collect(),
        false => Default::default(),
    };
    let Shared { ordered, by_def, mut closures } = shared;
    let mut taken = match from_host {
        Some(h) => {
            let n_real = dump.defs.len() as u32;
            crate::pm::share::take_into(h, &mut p.tcx, &p.sworld, n_real, host_defs, &mut closures, sc, want_score)?
        }
        None => Default::default(),
    };
    deferred_drops.append(&mut taken.drop_keep);
    fingerprint("type check", &p.tcx, &p.sworld, ordered.iter().map(|tb| &**tb));
    if let Ok(pat) = std::env::var("CONCORDE_SHOW") {
        show(&p.facts, &p.tcx, ordered.iter().map(|tb| &**tb), &tr.verdicts, &pat);
    }
    // Type errors in the user crate and its path libraries fail the build (docs/TYPES.md, rules 240-259).
    if !(cfg.pm_host && cfg.keep_going && !cfg.timings) {
        let places = crate::errors::Places {
            ex: &world.ex,
            merged_old: &world.merged_old,
            user_file: &cfg.file,
            remap: &cfg.remap,
        };
        let names = || world.corpus.specs.iter().map(|s| s.name.clone()).collect();
        let failing = crate::errors::of_build(
            &places,
            &p.facts,
            &p.sworld,
            &p.tcx,
            &batch.fails,
            &ordered,
            &tr.verdicts,
            &own,
            names,
        );
        if !failing.is_empty() {
            if !cfg.keep_going {
                return Err(crate::errors::report(&failing, &p.facts, cfg.json_errors));
            }
            sc.notes.push(format!("{} type errors in the user crate (stubbed: --keep-going)", failing.len()));
        }
    }
    let allow_heavy_inc = should_capture_heavy_inc(
        cfg.incremental_explicit,
        total_body_defs,
        crate::rss::over_fraction(45, 100),
        cfg.build_script,
    );
    let mut capture_inc = allow_heavy_inc && cfg.inc_capture_out.is_some() && !keep && !cfg.pm_host && !cfg.check_only;
    let capture_check_inc =
        allow_heavy_inc && cfg.check_inc_out.is_some() && !keep && !cfg.pm_host && cfg.check_only;
    // Disk `PatchMap` incremental builds (`compile_incremental_patch_map`) emit on CPU, so stop GPU keep-awake and
    // release the cross-process GPU lock right after `co_check` unless GPU merge or GPU superopt still needs it.
    if capture_inc
        && !cfg.in_memory
        && cfg.target.is_host()
        && cfg.output_kind == crate::pipeline::OutputKind::Bin
        && sched.caps.has_gpu()
        && !crate::generate::should_run_superopt(cfg)
        && std::env::var_os("CONCORDE_LOWER_MERGE").as_deref() != Some(std::ffi::OsStr::new("gpu"))
    {
        drop(awake.take());
        concorde_gpu::release_lock_when_idle();
    }
    let inc_own_krates = (capture_inc || capture_check_inc).then(|| own.clone());
    let inc_own_files = (capture_inc || capture_check_inc).then(|| crate::pipeline::own_rs_files(&world.ld, cr));
    maybe_defer!(batch);
    // Freeze `p.tcx` once before borrowck/session/lower so `borrowck::tyq::Snapshot::from_tcx(&p.tcx)` shares
    // `base_ents`/`base_pool` via O(1) `Arc::clone` instead of copying unfrozen tables twice.
    if !check_only || !cfg.no_borrowck {
        p.tcx.freeze();
    }
    let mut tr = tr;
    let (bck, mut keep_alive) = if host.is_none() && !cfg.pm_host && !cfg.no_borrowck {
        crate::borrowck::start(cfg, sched, ordered, &tr.verdicts, &p.facts, &p.sworld, &p.tcx, &dump, own)
    } else {
        (None, ordered)
    };
    let mut inc_verdicts = (capture_inc || capture_check_inc).then(|| std::mem::take(&mut tr.verdicts));
    maybe_defer!(tr);
    // On large one-shot CLI builds (`>= 16k` body defs, e.g. `rustc`), asynchronously reclaim dead prep/typeck
    // structures (`BodyBatch`, `PreFlat`, `leaf_rec`, `TypedRun`) on a `Qos::Utility` thread BEFORE `Session`,
    // `lower_all`, and `codegen` hit peak RSS — cutting peak RAM by ~500–800 MiB with 0.0 ms critical-path cost.
    let bg_reclaim = should_bg_reclaim_prep(cfg.check_only, keep, cfg.pm_host, cfg.in_memory, total_body_defs);
    if bg_reclaim && !deferred_drops.is_empty() {
        let trash = std::mem::take(&mut deferred_drops);
        let _ = std::thread::Builder::new().name("prep-reclaim".into()).spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            drop(trash);
        });
    }

    // Fast `cargo check` / `concorde check` (`--emit=metadata` without `link`): full `front + tables + bodies +
    // typeck + NLL borrowck` already ran; stop cleanly before `session`, `lower`, `codegen`, and `codesign`.
    if cfg.check_only && host.is_none() && !cfg.pm_host {
        sig?;
        let bck_bodies = crate::borrowck::finish(bck, sc, &world.ex, &p.facts, &cfg.file, &cfg.remap, cfg.json_errors)?;
        if !bck_bodies.is_empty() {
            keep_alive = bck_bodies;
        }
        if sched.caps.has_gpu() {
            drop(awake.take());
            concorde_gpu::release_lock_when_idle();
        }
        std::mem::forget(dump);
        drop(world.ex.pm.take());
        if capture_check_inc
            && let (Some(verdicts_in), Some(slot)) = (inc_verdicts, cfg.check_inc_out.as_ref())
        {
            let ast = &world.corpus.parsed.ast;
            let n = ast.n_nodes;
            let ast_head = ast.head.as_slice()[..n].to_vec();
            let ast_size = ast.size.as_slice()[..n].to_vec();
            let ast_payload = ast.payload.as_slice()[..n].to_vec();
            let crate_stamps: Vec<concorde_check::inc_pack::CrateStamp> = world
                .corpus
                .specs
                .iter()
                .enumerate()
                .map(|(k, s)| concorde_check::inc_pack::CrateStamp {
                    krate: k as u32,
                    name: s.name.clone(),
                    edition: cfg.edition,
                    fingerprint: 0,
                })
                .collect();
            let own_krates = inc_own_krates.unwrap_or_else(|| vec![user]);
            let (typed_vec, verdicts, max_cl) = slim_typed_bodies_for_disk_inc(
                keep_alive,
                verdicts_in,
                &own_krates,
                &p.facts,
                &p.sworld,
                None,
                None,
                false,
            );
            p.sworld.set_envs(Vec::new(), Default::default());
            p.tcx.freeze();
            let mut checked_pack = concorde_check::inc_pack::CheckedPack::new(
                cfg.target.triple,
                crate_stamps,
                p.facts,
                p.sworld,
                p.tcx,
                typed_vec,
                verdicts,
            );
            checked_pack.next_closure_def = checked_pack.next_closure_def.max(max_cl);
            let cap = crate::inc_patch::CheckIncCapture {
                ast_head,
                ast_size,
                ast_payload,
                checked_pack,
                user_krate: user,
                own_krates,
                own_files: inc_own_files.unwrap_or_default(),
                user_file: cr.shown.clone(),
            };
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(cap);
            let (gpu, rest) = world.into_parts();
            std::mem::forget((gpu, rest, src, adts_opt, adts_bg, ahead, by_def, closures, deferred_drops));
        } else {
            let (gpu, rest) = world.into_parts();
            std::mem::forget((gpu, rest, p, keep_alive, src, adts_opt, adts_bg, ahead, by_def, closures, deferred_drops));
        }
        return Ok(BackOut { user_files, tracked_inputs, keep: None, typed: None });
    }

    let t = Instant::now();
    let span_sess = trace::span("back: the session");
    let mut sess = Session::new(&p.facts, &p.sworld);
    sess.fill_shared(by_def, closures);
    let keep_lazy = taken.lazy.clone();
    sess.lazy = taken.lazy;
    sess.put_sig_consts(taken.sig_consts);
    sig?;
    drop(span_sess);
    let span = trace::span("signature consts: check");
    let sig = match sig_done {
        Some(done) => {
            sess.put_sig_consts(done);
            vec![]
        }
        None => sig_left.unwrap_or_default(),
    };
    let n_sig = sig.len() + sess.sig_consts.len();
    sess.check_sig_consts(&mut p.tcx, sig);
    let inc_sig_consts = capture_inc.then(|| std::sync::Arc::clone(&sess.sig_consts));
    fingerprint("signature consts", &p.tcx, &p.sworld, std::iter::empty());
    // `std`/registry bodies the eager check skipped are checked when lowering first reaches them (`OnDemand`), over
    // the interner as lowering starts from it (frozen so every shard shares its prefix).
    let src_n_real = dump.defs.len() as u32;
    let tw_max_prefix_def: Option<u32> = tw_min_non_prefix_krate.and_then(|min_non| {
        let krates = p.facts.krate.get(..src_n_real as usize)?;
        let split = krates.partition_point(|&k| k < min_non);
        (split > 0 && krates[split..].iter().all(|&k| k >= min_non)).then_some(split as u32)
    });
    let shards = if cfg.build_script { LOWER_SHARDS.min(cfg.threads.max(1)) } else { LOWER_SHARDS };
    let ccs_eligible = cfg.opt_mode == 0
        && !cfg.check_only
        && !cfg.pm_host
        && !cfg.in_memory
        && !cfg.keep_going
        && cfg.pgo_profile.is_none()
        && !keep
        && host.is_none()
        && taken.lowered.is_none()
        && shards > 1
        && tw_ctx.is_some_and(|c| c.prefix_lib_count > 0)
        && tw_max_prefix_def.is_some_and(|mpd| (mpd as u64) * 4 >= (src_n_real as u64) * 3)
        && !crate::store::Store::is_disabled()
        && std::env::var_os("CONCORDE_NO_CCS").is_none();
    let mut ccs_loaded: Option<(concorde_lower::prior::OnPrior, ModuleBuf)> = None;
    if ccs_eligible
        && let (Some(ctx), Some(max_prefix_def)) = (tw_ctx, tw_max_prefix_def)
    {
        let extra_caps = concorde_codegen::ir::Caps { ops: 1 << 20, funcs: 1 << 16, blocks: 1 << 18 };
        if let Some((on_prior, base_mod, ccs_path)) = crate::store::try_load_ccs_store(
            cfg,
            ctx,
            max_prefix_def,
            src_n_real,
            &p.sworld,
            &mut p.tcx,
            &world.ctx,
            extra_caps,
        ) {
            if !tracked_inputs.is_empty() {
                tracked_inputs.push(ccs_path);
            }
            ccs_loaded = Some((on_prior, base_mod));
        }
    }
    let ccs_hit = ccs_loaded.is_some();
    let od = on_demand.then(|| {
        p.tcx.freeze();
        let od = concorde_check::on_demand::OnDemand::new(p.tcx.clone(), p.sworld.defs.len());
        if let (Some(ctx), Some(max_prefix_def)) = (tw_ctx, tw_max_prefix_def)
            && let Some((tw_world, tw_path)) = crate::store::try_mount_type_world(cfg, ctx, true)
        {
            od.attach_prefix_store(tw_world, max_prefix_def, src_n_real);
            if !tracked_inputs.is_empty() {
                tracked_inputs.push(tw_path);
            }
        }
        sess.set_on_demand(od.clone());
        od
    });
    sc.stage(&format!("session, signature consts' check ({n_sig}; prepared beside the check) [cpu]"), ms(t));
    drop(span);

    drop(world.ctx.take_scratch());
    if high_mem || crate::rss::over_fraction(2, 5) {
        concorde_cpu::purge_alloc_caches();
    }
    let t = Instant::now();
    let (m, prior) = match taken.lowered.or(ccs_loaded) {
        Some((prior, m)) => {
            let _ = ahead.module.take();
            (m, Some(prior))
        }
        None => match ahead.module.take() {
            Some(m) => (m, None),
            None => {
                let cap_roots = if host.is_some_and(|h| h.lowering) { roots.len().max(1) } else { roots.len() };
                (ModuleBuf::new(&world.ctx, lower_caps_for_build(cap_roots, total_body_defs, cfg.build_script))?, None)
            }
        },
    };
    sc.stage("module alloc", ms(t));
    let t = Instant::now();
    let prov_bodies = if on_demand { world.bodies.as_ref() } else { None };
    let prov = Provider { ex: &world.ex, refs: world_refs!(world, &world.ctx, prov_bodies), dump: &dump, src: &src };
    let want_ccs_publish = ccs_eligible
        && prior.is_none()
        && tw_ctx.is_some_and(|ctx| !crate::store::ccs_store_exists(cfg, ctx));
    let lw = Lowering { cfg, facts: &p.facts, sworld: &p.sworld, dump: &dump, user, libs: lib_krates };
    let typed_out = (keep && !host_on_demand).then(|| {
        let tcx = (shards <= 1 || host.is_some_and(|h| !h.lowering)).then_some(&p.tcx);
        HostTyped::of(tcx, &p.sworld, &sess, verdicts, dump.defs.len() as u32)
    });
    // Shared-world macro host lowers in two parts (`Handoff`): first `main`-reachable (codegen + handoff so the
    // program's front resumes), then either hands Pass 1's `(prior_a, ma)` directly when the program is reachability-
    // only (`!ho.pass2`) or pre-lowers the remaining shared roots beside the program's front (`ho.pass2`).
    if let Some(ho) = host.filter(|_| shards > 1) {
        let mut typed = typed_out;
        let (pending_tx, pending_rx) = std::sync::mpsc::channel();
        if let Some(t) = typed.as_mut().filter(|_| ho.lowering) {
            t.pending = Some(pending_rx);
        }
        let (adts_pass1, adts_pass2) = match adts_bg {
            Some(h) => {
                let (a, b) = h.join().expect("ADT table clone thread");
                (a, Some(b))
            }
            None => (adts_opt.take().expect("ADT table"), None),
        };
        let env_a = lw.env(p.tcx, &world.ctx, adts_pass1, None, ahead.lower.take());
        let lo_a = lw.opts(vec![], shards, ho.lowering);
        let span = trace::span("lower (what the macro host's main reaches)");
        let ex = &world.ex;
        let (ex_copy, ra) = if ex_copy.is_some() || !ho.pass2 {
            (ex_copy, concorde_lower::lower_all(env_a, sess.share(), prov, m, &lo_a))
        } else {
            sched.co_run(
                || concorde_lower::lower_all(env_a, sess.share(), prov, m, &lo_a),
                || {
                    let _s = trace::span("the expander copied, for the host's lowering of everything");
                    Some(ex.reading_copy())
                },
            )
        };
        drop(span);
        let (ma, mut lsa) = ra?;
        sc.stage("lower (what main reaches; the rest beside the program's front) [cpu, shards]", ms(t));
        sc.funcs = ma.n_funcs;
        sc.ops = ma.n_ops;
        sc.blocks = ma.n_blocks;
        let missing = lsa.missing_imports.take();
        let prior_a = lsa.prior.take();
        let mut undo = prior_a.as_ref().map(|_| crate::codegen::Undo::default());
        let mut a = Lowered {
            m: ma,
            ls: lsa,
            root_const: vec![],
            missing,
            link_frameworks,
            pre_native: None,
            use_patch_map: false,
        };
        crate::generate::codegen(cfg, sc, cr, &mut a, &p.facts.paths, &mut world.ctx, undo.as_mut(), awake.take())?;
        crate::codegen::join_unlinks();
        let Lowered { m: mut ma, .. } = a;
        if !ho.send(Ok(Handed { back: (world.ctx, world.ld, world.ex), typed })) {
            return Err("proc-macro host: its back end handed over twice".into());
        }
        if let Some(prior_a) = prior_a {
            if let Some(u) = undo {
                u.apply(&mut ma);
            }
            let t = Instant::now();
            let r: Result<_, String> = if !ho.pass2 {
                Ok((prior_a, ma))
            } else if let Some(ex) = ex_copy {
                // Only pre-lower non-generic roots the target program actually links (`std` + shared libs), skipping all
                // host-only proc-macro crates (`syn`, `quote`, `proc-macro2`, `*_derive`, `proc_macro`, `concorde_pm_host`).
                let pass2_roots: Vec<u32> = match pass2_skip.as_deref() {
                    Some(skip) => roots
                        .into_iter()
                        .filter(|&d| p.facts.krate.get(d as usize).is_none_or(|&k| !skip.get(k as usize).copied().unwrap_or(false)))
                        .collect(),
                    None => roots,
                };
                let shards = (shards / 2).max(2);
                let span = trace::span("lower (the macro host's, the rest: for the program's)");
                let r: Result<_, String> = if pass2_roots.is_empty() {
                    Ok((prior_a, ma))
                } else {
                    (|| -> Result<_, String> {
                        let ctx = concorde_gpu::MetalContext::empty()?;
                        let refs = world_refs!(world, &ctx, world.bodies.as_ref());
                        let prov = Provider { ex: &ex, refs, dump: &dump, src: &src };
                        let tcx = prior_a.tcx.clone();
                        let prior = Some(concorde_lower::prior::OnPrior::same_world(*prior_a));
                        let env = lw.env(tcx, &ctx, adts_pass2.expect("ADT table for host pass 2"), prior, None);
                        let lo = concorde_lower::Opts { import_check: None, ..lw.opts(pass2_roots, shards, true) };
                        let (m, mut ls) = concorde_lower::lower_all(env, sess, prov, ma, &lo)?;
                        let prior = ls.prior.take().ok_or("proc-macro host: its lowering kept nothing")?;
                        if ls.prior_funcs == 0 {
                            return Err(
                                "proc-macro host: its lowering of the rest did not start from the first part".into(),
                            );
                        }
                        Ok((prior, m))
                    })()
                };
                drop(span);
                r
            } else {
                Ok((prior_a, ma))
            };
            sc.notes.push(format!("lowering of the rest, beside the program's front: {:.1} ms", ms(t)));
            let _ = pending_tx.send(r.map(|(prior, m)| HostLowered(prior, m)));
        }
        return Ok(BackOut { user_files, tracked_inputs, keep: None, typed: None });
    }
    let adts_final = match adts_opt.take() {
        Some(a) => a,
        None => adts_bg.expect("ADT table").join().expect("ADT table clone thread").0,
    };
    if capture_inc && cfg.in_memory {
        p.tcx.freeze();
    }
    let inc_adts = (capture_inc && cfg.in_memory).then(|| adts_final.clone());
    let inc_tcx = (capture_inc && cfg.in_memory).then(|| p.tcx.clone());
    let inc_lib_krates = capture_inc.then(|| lw.libs.clone());
    let env = lw.env(p.tcx, &world.ctx, adts_final, prior, ahead.lower.take());
    let root_const: Vec<bool> = if cfg.timings || (cfg.keep_going && !cfg.pm_host) {
        roots.iter().map(|&d| is_const(&p.sworld, d)).collect()
    } else {
        vec![]
    };
    let lo = lw.opts(roots, shards, keep);
    crate::devaids::lower_repeat(&env, &sess, prov, &world.ctx, &lo);
    let pre_native = crate::generate::start_pre_native(cfg, cr, &link_frameworks);
    let span = trace::span("lower");
    let (m, mut ls) = if use_inc_patch_lower(capture_inc, keep) || (want_ccs_publish && !keep) {
        concorde_lower::worklist::lower_all_for_inc(env, sess, prov, m, &lo)?
    } else {
        concorde_lower::lower_all(env, sess, prov, m, &lo)?
    };
    if let Some(b) = bck.as_ref() {
        b.promote();
    }
    let missing = ls.missing_imports.take();
    drop(span);
    module_fingerprint("lower", &m);
    sc.stage(&format!("lower (all roots + instances) [cpu, {shards} shards]"), ms(t));
    if ls.prior_funcs > 0 {
        let src_kind = if ccs_hit { "the .ccs code store" } else { "the macro host's" };
        sc.notes.push(format!(
            "lowering: on {src_kind} ({} of its functions in this module), {} lowered here",
            ls.prior_funcs,
            m.n_funcs - ls.prior_funcs
        ));
    }
    if shards > 1 {
        let mx = ls.shard_ms.iter().copied().fold(0.0, f64::max);
        let mean = ls.shard_ms.iter().sum::<f64>() / ls.shard_ms.len().max(1) as f64;
        sc.notes.push(format!(
            "lowering: {} shards on as many threads, no rounds: {} instances claimed, {} claims taken from another shard, \
             roots in {} runs; time lowering per shard largest {mx:.1} ms, mean {mean:.1} ms",
            ls.shard_ms.len(),
            ls.claims[0],
            ls.claims[1],
            ls.claims[2]
        ));
    }
    for (k, v) in &ls.stages {
        sc.stage_sub(k.trim().trim_start_matches("of which: "), *v);
    }
    let mut inc_od: Option<std::sync::Arc<concorde_check::on_demand::OnDemand>> = None;
    let mut reclaim_od: Option<std::sync::Arc<concorde_check::on_demand::OnDemand>> = None;
    if let Some(od) = od {
        let (checked, closed, delta, missing_bodies, od_ms) = od.stats();
        let tw_hits = od.store_hits();
        if let (Some(ctx), Some(max_prefix_def)) = (tw_ctx, tw_max_prefix_def) {
            crate::store::publish_on_demand_type_world(cfg, ctx, &od, max_prefix_def, src_n_real, &p.sworld);
        }
        sc.checked += checked + tw_hits;
        if tw_hits > 0 {
            sc.notes.push(format!(
                "check on demand (std/registry bodies lowering reached): {checked} checked + {tw_hits} .cctw store \
                 hits ({closed} on the shared interner, {delta} with new types), {missing_bodies} without a body; \
                 {od_ms:.1} ms summed over the shards"
            ));
        } else {
            sc.notes.push(format!(
                "check on demand (std/registry bodies lowering reached): {checked} bodies ({closed} on the shared \
                 interner, {delta} with new types), {missing_bodies} without a body; \
                 {od_ms:.1} ms summed over the shards"
            ));
        }
        if capture_inc && !cfg.in_memory {
            inc_od = Some(od);
        } else if bg_reclaim && !capture_inc {
            reclaim_od = Some(od);
        } else if defer_prep_drops && !crate::rss::over_fraction(1, 2) {
            deferred_drops.push(Box::new(od));
        } else {
            drop(od);
        }
    }
    if bg_reclaim && !capture_inc {
        // Reclaim dead post-lower CPU arenas (`OnDemand`, `leaf_rec`, `BodyRes`, `merged_old`, `fn_by_tok`) on a
        // `Qos::Utility` thread right before `codegen` (0.0 ms critical path; `borrowck` touches none of them),
        // dropping Metal `src.gpu` on the owning driver thread first.
        drop(src.gpu.take());
        let leaf = std::mem::take(&mut src.leaf_rec);
        let bodies = world.bodies.take();
        let merged_old = std::mem::take(&mut world.merged_old);
        let fn_by_tok = std::mem::take(&mut src.fn_by_tok);
        let _ = std::thread::Builder::new().name("post-lower-reclaim".into()).spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            drop((reclaim_od, leaf, bodies, merged_old, fn_by_tok));
        });
    }
    sc.funcs = m.n_funcs;
    sc.ops = m.n_ops;
    sc.blocks = m.n_blocks;
    sc.code_bound_words = m.bound_words;
    if cfg.dump_ir {
        eprintln!("ops {} funcs {} blocks {}", m.n_ops, m.n_funcs, m.n_blocks);
    }

    let free_for_ssa = crate::generate::should_run_ssa_opt(cfg).is_some() && m.n_funcs >= 4_096;
    let free_before_cg = crate::generate::should_free_before_codegen(
        crate::rss::over_fraction(1, 2),
        free_for_ssa,
        m.n_funcs,
    );
    let mut lowered = Lowered { m, ls, root_const, missing, link_frameworks, pre_native, use_patch_map: capture_inc };
    let overlapped = !capture_inc
        && !want_ccs_publish
        && !free_before_cg
        && bck.as_ref().is_some_and(|b| !b.is_finished());
    let cg_res = overlapped.then(|| {
        // Borrowck is still running: overlap it across `codegen` (leaving `world`, `dump`, `p` live in place).
        crate::generate::codegen(cfg, sc, cr, &mut lowered, &p.facts.paths, &mut world.ctx, None, awake.take())
    });
    let bck_res = crate::borrowck::finish(bck, sc, &world.ex, &p.facts, &cfg.file, &cfg.remap, cfg.json_errors);
    let bck_bodies = match (cg_res, bck_res) {
        (Some(Err(e)), _) => return Err(e),
        (Some(Ok(())), Err(e)) => {
            let _ = std::fs::remove_file(&cfg.out);
            return Err(e);
        }
        (_, Err(e)) => return Err(e),
        (_, Ok(bodies)) => bodies,
    };
    if !bck_bodies.is_empty() {
        keep_alive = bck_bodies;
    }
    // Post-lower RSS pressure shed: if lowering pushed footprint >= 65% of the watchdog limit during automatic Cargo
    // dev incremental, drop heavy `Prior`/`PatchMap` capture so `generate()`'s `free_before_codegen` reclaims ~3–4 GiB
    // before `codegen` + link + DWARF (lightweight `NoOp`/`CommentOnly` stamps still persist in `pipeline::build`).
    if capture_inc && should_shed_capture_inc(cfg.incremental_explicit, cfg.in_memory, crate::rss::over_fraction(65, 100))
    {
        capture_inc = false;
        lowered.use_patch_map = false;
        drop(lowered.ls.prior.take());
        drop(inc_od.take());
        drop(inc_verdicts.take());
    }
    if capture_inc {
        if high_mem || crate::rss::over_fraction(2, 5) {
            drop(world.ctx.take_scratch());
            concorde_cpu::purge_alloc_caches();
        }
        if !cfg.pm_host && !cfg.in_memory && !high_mem && !crate::rss::over_fraction(1, 2) {
            std::mem::forget(dump);
        } else {
            drop(dump);
        }
        let own_krates = inc_own_krates.unwrap_or_else(|| vec![user]);
        let own_files = inc_own_files.unwrap_or_default();
        let mut prior = lowered.ls.prior.take();
        let mut undo = crate::codegen::Undo::default();
        let mut pre_saved: Option<crate::inc_patch::PreSavedInc> = None;
        let mut pre_slim: Option<(Vec<concorde_check::typed::TypedBody>, Vec<concorde_check::exec::Verdict>, u32)> = None;
        let crate_stamps: Vec<concorde_check::inc_pack::CrateStamp> = world
            .corpus
            .specs
            .iter()
            .enumerate()
            .map(|(k, s)| concorde_check::inc_pack::CrateStamp {
                krate: k as u32,
                name: s.name.clone(),
                edition: cfg.edition,
                fingerprint: 0,
            })
            .collect();
        if !cfg.in_memory && cfg.inc_capture_out.is_some() {
            // Overlap `ast-*.ccast`, `fp-*.ccfp`, `stamp_files_parallel`, `slim_typed_bodies_for_disk_inc`, AND
            // `CheckedPack::save_parts` (`checked-*.cckp`) concurrently with `codegen` so cold `--incremental`
            // builds pay zero critical-path cost for them!
            p.sworld.set_envs(Vec::new(), Default::default());
            let pre_inc = crate::inc::resolve_inc_dir(cfg)
                .filter(|d| std::fs::create_dir_all(d).is_ok())
                .map(|d| (d, crate::inc::build_key(cfg)));
            let ast = &world.corpus.parsed.ast;
            let n_ast = ast.n_nodes;
            let (a_head, a_size, a_pay) =
                (&ast.head.as_slice()[..n_ast], &ast.size.as_slice()[..n_ast], &ast.payload.as_slice()[..n_ast]);
            let tracked_for_stamp: &[std::path::PathBuf] =
                if tracked_inputs.is_empty() { &user_files } else { &tracked_inputs };
            let own_files_ref = &own_files;
            let own_krates_ref = &own_krates;
            let facts_ref = &p.facts;
            let sworld_ref = &p.sworld;
            let stamps_ref = &crate_stamps;
            let cname = crate::inc::crate_name_for_cfg(cfg);
            let slim_in = inc_verdicts.take().map(|v| (std::mem::take(&mut keep_alive), v, prior.take()));
            let od_ref = inc_od.as_deref();
            let empty_sig_consts = concorde_cpu::FxMap::default();
            let sig_consts_ref = inc_sig_consts.as_deref().unwrap_or(&empty_sig_consts);
            struct SendSlimMod(ModuleBuf);
            // SAFETY: Constructed solely on `MetalContext::host_only()` (pure CPU `Vec` storage, no Metal pointers)
            // and moved whole into one scoped thread.
            unsafe impl Send for SendSlimMod {}
            let pre_slim_mod = if pre_inc.is_some() && !high_mem && !crate::rss::over_fraction(1, 2) {
                clone_slim_module_for_disk_inc(&lowered.m).map(SendSlimMod)
            } else {
                None
            };
            let (cg_res, pre_out, slim_out) = std::thread::scope(|s| {
                let h_ast = pre_inc.as_ref().map(|(dir, key)| {
                    let ap = dir.join(format!("ast-{key:032x}.ccast"));
                    s.spawn(move || crate::inc_patch::save_sig_arena_slices(&ap, a_head, a_size, a_pay).is_ok().then_some(ap))
                });
                let h_fp_stamp = pre_inc.as_ref().map(|(dir, key)| {
                    let fp_path = dir.join(format!("fp-{key:032x}.ccfp"));
                    let cname = cname.clone();
                    s.spawn(move || {
                        let uniq = crate::inc::dedup_sorted_paths(tracked_for_stamp);
                        let stamped = crate::inc::stamp_files_parallel(&uniq).ok();
                        let fp_ok = crate::inc::write_workspace_fingerprints(
                            &fp_path,
                            Some(own_files_ref),
                            &uniq,
                            &cname,
                        );
                        (stamped, fp_ok)
                    })
                });
                let cp_opt = pre_inc.as_ref().map(|(dir, key)| dir.join(format!("checked-{key:032x}.cckp")));
                let pp_opt = pre_inc.as_ref().map(|(dir, key)| dir.join(format!("prior-{key:032x}.ccpr")));
                let target_triple = cfg.target.triple;
                let h_slim = slim_in.map(|(ka, vs, mut pr)| {
                    s.spawn(move || {
                        let (tv, vs_out, mc) = slim_typed_bodies_for_disk_inc(
                            ka,
                            vs,
                            own_krates_ref,
                            facts_ref,
                            sworld_ref,
                            pr.as_deref_mut(),
                            od_ref,
                            true,
                        );
                        let (slim_res, cp_saved, pp_saved) = std::thread::scope(|inner| {
                            let h_pp = pp_opt.zip(pre_slim_mod).and_then(|(pp, sm)| {
                                let pr_ref = pr.as_deref()?;
                                Some(inner.spawn(move || {
                                    let sm = sm;
                                    concorde_lower::PriorPack::save(&pp, pr_ref, &sm.0).is_ok().then_some(pp)
                                }))
                            });
                            let (slim_res, cp_saved) = if let Some(cp) = cp_opt {
                                let mut next_cl = (sworld_ref.defs.len() as u32).max(mc);
                                let entries: Vec<concorde_check::inc_pack::CheckedEntry> = tv
                                    .into_iter()
                                    .zip(vs_out)
                                    .map(|(typed, verdict)| {
                                        for cl in &typed.closures {
                                            if cl.def != concorde_check::ast::NONE && cl.def >= next_cl {
                                                next_cl = cl.def + 1;
                                            }
                                        }
                                        concorde_check::inc_pack::CheckedEntry { def: typed.def, verdict, typed }
                                    })
                                    .collect();
                                let empty_tcx = concorde_ty::solve_cpu::Tcx::from_frozen_tables(&[[0; 4]; 1], &[0]);
                                if concorde_check::inc_pack::CheckedPack::save_parts_with_sig_consts(
                                    &cp,
                                    target_triple,
                                    stamps_ref,
                                    facts_ref,
                                    sworld_ref,
                                    &empty_tcx,
                                    &entries,
                                    sig_consts_ref,
                                    next_cl,
                                )
                                .is_ok()
                                {
                                    (None, Some(cp))
                                } else {
                                    let (tv, vs_out): (Vec<_>, Vec<_>) =
                                        entries.into_iter().map(|e| (e.typed, e.verdict)).unzip();
                                    (Some((tv, vs_out, mc)), None)
                                }
                            } else {
                                (Some((tv, vs_out, mc)), None)
                            };
                            let pp_saved = h_pp.and_then(|h| h.join().ok().flatten());
                            (slim_res, cp_saved, pp_saved)
                        });
                        (slim_res, cp_saved, pp_saved, pr)
                    })
                });
                let cg_res = crate::generate::codegen(
                    cfg,
                    sc,
                    cr,
                    &mut lowered,
                    &p.facts.paths,
                    &mut world.ctx,
                    Some(&mut undo),
                    awake.take(),
                );
                let sig_arena_path = h_ast.and_then(|h| h.join().ok().flatten());
                let (stamped_inputs, fp_saved) =
                    h_fp_stamp.and_then(|h| h.join().ok()).unwrap_or((None, false));
                let (slim_res, checked_pack_path, prior_pack_path, pr) = match h_slim.and_then(|h| h.join().ok()) {
                    Some((res, cp, pp, pr)) => (res, cp, pp, pr),
                    None => (None, None, None, None),
                };
                let pre = pre_inc.map(|_| crate::inc_patch::PreSavedInc {
                    sig_arena_path,
                    checked_pack_path,
                    prior_pack_path,
                    fp_saved,
                    stamped_inputs,
                });
                (cg_res, pre, (slim_res, pr))
            });
            let (slim_res, pr) = slim_out;
            if slim_res.is_some() {
                pre_slim = slim_res;
            }
            if pr.is_some() {
                prior = pr;
            }
            cg_res?;
            pre_saved = pre_out;
        } else {
            crate::generate::codegen(cfg, sc, cr, &mut lowered, &p.facts.paths, &mut world.ctx, Some(&mut undo), awake.take())?;
        }
        if !cfg.pm_host && !cfg.in_memory && !high_mem && !crate::rss::over_fraction(1, 2) {
            std::mem::forget(inc_od);
        } else {
            drop(inc_od);
        }
        undo.apply(&mut lowered.m);
        if want_ccs_publish
            && let (Some(ctx), Some(max_prefix_def), Some(pr)) = (tw_ctx, tw_max_prefix_def, prior.as_deref())
        {
            crate::store::publish_ccs_store(cfg, ctx, max_prefix_def, src_n_real, &p.sworld, pr, &lowered.m);
        }
        if !cfg.in_memory {
            slim_module_for_disk_inc(&mut lowered.m);
        }
        let pre_checked_saved = pre_saved.as_ref().is_some_and(|p| p.checked_pack_path.is_some());
        let has_typed = pre_checked_saved || pre_slim.is_some() || inc_verdicts.is_some();
        if let (Some(mut prior), true, Some(inc_libs), Some(slot)) =
            (prior, has_typed, inc_lib_krates, cfg.inc_capture_out.as_ref())
        {
            let (typed_vec, verdicts, max_cl, pack_tcx) = if pre_checked_saved {
                let empty_tcx = concorde_ty::solve_cpu::Tcx::from_frozen_tables(&[[0; 4]; 1], &[0]);
                (Vec::new(), Vec::new(), 0, empty_tcx)
            } else if !cfg.in_memory {
                let (tv, vs, mc) = pre_slim.unwrap_or_else(|| {
                    slim_typed_bodies_for_disk_inc(
                        keep_alive,
                        inc_verdicts.unwrap_or_default(),
                        &own_krates,
                        &p.facts,
                        &p.sworld,
                        Some(&mut prior),
                        None,
                        true,
                    )
                });
                // `patch_disk_body_only` always seeds `pack.tcx = prior.tcx.clone()` (which is the strict append-only
                // superset of `inc_tcx`) and computes the single dirty fn's param env on demand (`0.02 ms`). Dropping
                // duplicate `Tcx` (~35 MiB) and precomputed `World::envs` (~30 MiB) cuts `checked-*.cckp` by ~5×!
                p.sworld.set_envs(Vec::new(), Default::default());
                let empty_tcx = concorde_ty::solve_cpu::Tcx::from_frozen_tables(&[[0; 4]; 1], &[0]);
                (tv, vs, mc, empty_tcx)
            } else {
                let inc_verdicts = inc_verdicts.unwrap_or_default();
                let tv: Vec<concorde_check::typed::TypedBody> =
                    keep_alive.into_iter().map(|a| std::sync::Arc::try_unwrap(a).unwrap_or_else(|a| (*a).clone())).collect();
                let vs = if inc_verdicts.len() == tv.len() {
                    inc_verdicts
                } else {
                    vec![concorde_check::exec::Verdict::Clean; tv.len()]
                };
                let tcx = inc_tcx.unwrap_or_else(|| concorde_ty::solve_cpu::Tcx::from_frozen_tables(&[[0; 4]; 1], &[0]));
                (tv, vs, 0, tcx)
            };
            let mut checked_pack = concorde_check::inc_pack::CheckedPack::new(
                cfg.target.triple,
                crate_stamps,
                p.facts,
                p.sworld,
                pack_tcx,
                typed_vec,
                verdicts,
            )
            .with_sig_consts(inc_sig_consts.unwrap_or_default());
            checked_pack.next_closure_def = checked_pack.next_closure_def.max(max_cl);
            let jit = cfg.jit_out.as_ref().and_then(|s| s.lock().unwrap_or_else(|e| e.into_inner()).take()).map(|s| s.0);
            let patch_map =
                cfg.patch_map_out.as_ref().and_then(|s| s.lock().unwrap_or_else(|e| e.into_inner()).take());
            let cap = crate::inc_patch::IncCapture {
                world,
                checked_pack,
                on_prior: concorde_lower::prior::OnPrior::same_world(*prior),
                base_mod: lowered.m,
                src,
                user_krate: user,
                own_krates,
                own_files,
                lib_krates: inc_libs,
                user_file: cr.shown.clone(),
                adts: inc_adts,
                bck_cache: None,
                jit,
                patch_map,
                pre_saved,
            };
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(crate::inc_patch::SendIncCapture(cap));
        }
        if !cfg.pm_host && !cfg.in_memory && !high_mem && !crate::rss::over_fraction(1, 2) {
            // One-shot CLI exit: skip synchronous single-threaded drop of deferred `batch`/`tr`/`pre`/`body_kind`.
            std::mem::forget(deferred_drops);
        }
        return Ok(BackOut { user_files, tracked_inputs, keep: None, typed: None });
    }
    if want_ccs_publish
        && let (Some(ctx), Some(max_prefix_def), Some(pr)) = (tw_ctx, tw_max_prefix_def, lowered.ls.prior.take())
    {
        crate::store::publish_ccs_store(cfg, ctx, max_prefix_def, src_n_real, &p.sworld, &pr, &lowered.m);
    }
    let free_before_cg = crate::generate::should_free_before_codegen(
        crate::rss::over_fraction(1, 2),
        free_for_ssa,
        lowered.m.n_funcs,
    );
    if !keep && !cfg.pm_host && !cfg.in_memory && !high_mem && !free_before_cg {
        // One-shot CLI exit (small/medium `-O0` crates): skip synchronous `WorldDump` drop right before `generate()`/`_exit(0)`.
        std::mem::forget(dump);
    } else {
        drop(dump);
    }
    let teardown = Teardown {
        bodies: keep_alive,
        fn_by_tok: std::mem::take(&mut src.fn_by_tok),
        lazy: keep_lazy,
        extra: deferred_drops,
    };
    if overlapped {
        crate::generate::finish_teardown(
            cfg.threads,
            keep || cfg.pm_host || cfg.in_memory,
            world,
            p.facts,
            p.sworld,
            lowered,
            teardown,
        );
        return Ok(BackOut { user_files, tracked_inputs, keep: None, typed: None });
    }
    let (keep, typed) = generate(cfg, sc, cr, world, lowered, (p.facts, p.sworld), typed_out, awake, teardown)?;
    Ok(BackOut { user_files, tracked_inputs, keep, typed })
}

/// Compacts a checked `Body` for on-disk `CheckedPack` persistence: keeps ONLY the verbatim `FN` + `PARAMS` header
/// (used by `copy_fn_header`), deduplicated minimal nodes for non-local resolved paths (used by `collect_old_paths`),
/// and 1-node `E_CLOSURE` semantic hash markers (`size == 1`, `payload == cl.def`, `litval == closure_subtree_hash`)
/// so `recheck_reparsed_body` can soundly reuse unchanged closure stand-in DefIds, stripping all expression/statement/
/// literal nodes and `lits` bytes (~10–15× smaller with 100% identical recheck).
fn compact_body_for_disk_inc(
    old: &concorde_check::ast::Body,
    closures: &[concorde_check::typed::ClosT],
    facts: Option<&concorde_check::facts::Facts>,
) -> concorde_check::ast::Body {
    use concorde_check::ast::{Body, NONE, k};
    use concorde_resolve::consts::{NS_TYPE, NS_VALUE, res};

    if old.is_empty() || old.kind[0] != k::FN {
        return old.clone();
    }
    let header_end = if old.len() > 1 && old.kind[1] == k::PARAMS {
        (1 + old.size[1] as usize).min(old.len())
    } else {
        1
    };
    let mut dst = Body {
        def: old.def,
        ret_override: old.ret_override,
        sig_len: old.sig_len,
        kind: old.kind[..header_end].to_vec(),
        flags: old.flags[..header_end].to_vec(),
        payload: old.payload[..header_end].to_vec(),
        size: old.size[..header_end].to_vec(),
        parent: old.parent[..header_end].to_vec(),
        span: old.span[..header_end].to_vec(),
        tok: old.tok[..header_end].to_vec(),
        res: old.res[..header_end].to_vec(),
        rest: old.rest[..header_end].to_vec(),
        lit: old.lit[..header_end].to_vec(),
        suffix: old.suffix[..header_end].to_vec(),
        litval: old.litval[..header_end].to_vec(),
        alias: old.alias[..header_end].to_vec(),
        old: old.old[..header_end].to_vec(),
        n_items: 0,
        n_unexpanded: 0,
        lits: Vec::new(),
        block_traits: Vec::new(),
        fmt_reqs: Vec::new(),
        wk: false,
    };

    // Track already-recorded `(ns, is_global, seg_payloads)` in ascending node order (matching `collect_old_paths`'s
    // `or_insert` first-occurrence semantics).
    let mut seen: concorde_cpu::FxSet<(u32, bool, Vec<u32>)> = concorde_cpu::FxSet::default();
    let collect_segs = |n: u32, take: usize| -> Vec<u32> {
        let mut segs = Vec::new();
        for c in old.children(n) {
            if old.kind[c as usize] == k::PATH_SEG {
                segs.push(old.payload[c as usize]);
                if segs.len() == take {
                    break;
                }
            }
        }
        segs
    };
    for n in 0..old.len() as u32 {
        let r = old.res[n as usize];
        if r == 0 || res::class(r) == res::LOCAL {
            continue;
        }
        let kd = old.kind[n as usize];
        let (ns, is_ident) = match kd {
            k::TY_PATH => (NS_TYPE, false),
            k::E_PATH | k::PAT_PATH => {
                let ns = if old.fl(n) & k::F_QSELF != 0 {
                    NS_TYPE
                } else {
                    let par = old.parent[n as usize];
                    if par != NONE && matches!(old.kind[par as usize], k::E_STRUCT | k::PAT_STRUCT) && par + 1 == n {
                        NS_TYPE
                    } else {
                        NS_VALUE
                    }
                };
                (ns, false)
            }
            k::PAT_IDENT => (NS_VALUE, true),
            _ => continue,
        };
        if is_ident {
            let key = (NS_VALUE, false, vec![old.payload[n as usize]]);
            if !seen.insert(key) || (n as usize) < header_end {
                continue;
            }
            let me = dst.push(k::PAT_IDENT, 0, old.payload[n as usize], 0, [NONE, NONE]);
            dst.res[me as usize] = r;
            dst.rest[me as usize] = old.rest[n as usize];
            continue;
        }
        let fl = old.fl(n);
        let qself = fl & k::F_QSELF != 0;
        let take = if qself { old.payload[n as usize] as usize } else { usize::MAX };
        if qself && take == 0 {
            continue;
        }
        let segs = collect_segs(n, take);
        let is_global = fl & k::F_GLOBAL != 0;
        if !seen.insert((ns, is_global, segs.clone())) || (n as usize) < header_end {
            continue;
        }
        let out_kd = if ns == NS_TYPE { k::TY_PATH } else { k::E_PATH };
        let out_fl = if is_global { k::F_GLOBAL } else { 0 };
        let me = dst.push(out_kd, out_fl, NONE, 0, [NONE, NONE]);
        dst.res[me as usize] = r;
        dst.rest[me as usize] = old.rest[n as usize];
        for seg_sym in segs {
            dst.push(k::PATH_SEG, 0, seg_sym, me, [NONE, NONE]);
        }
        dst.size[me as usize] = dst.len() as u32 - me;
    }
    if let Some(facts) = facts {
        for cl in closures {
            let h = concorde_check::inc_pack::closure_subtree_hash(old, cl.node, facts);
            let me = dst.push(k::E_CLOSURE, 0, cl.def, 0, [NONE, NONE]);
            dst.size[me as usize] = 1;
            dst.litval[me as usize] = h;
        }
    }
    dst.size[0] = dst.len() as u32;
    dst
}

/// Strips post-typeck tables and compacts bodies for on-disk `CheckedPack` persistence:
/// - Keeps ONLY `own_krates` monomorphic `FN`/`ASSOC_FN` items (the only defs that can ever enter `BodyOnly`
///   incremental recheck/patch), preserving `next_closure_def` across ALL bodies and retaining `closures` metadata
///   plus 1-node `E_CLOSURE` semantic hash markers for sound unchanged-closure DefId reuse.
/// - When `keep_aux_bodies` is true (compiled disk builds), also retains full (uncompacted) `TypedBody`s for:
///   1. Tiny monomorphic `own_krates` `CONST`/`ASSOC_CONST` literal items (`<= 24` nodes, e.g. `&str` / scalar consts)
///      so pack-only `ceval_share::literal_const` evaluates them in `O(1)` with zero `Provider` or new callees.
///   2. Tiny `<= 64`-node helpers (`own_krates` AND `on_demand` `core`/`alloc`/`std`/registry) that cold lowering
///      actually inspected via `try_inline_leaf` (`prior.attr_bits[d] != 0`) and either inlined away (`!prior.has_item(d)`)
///      or instantiated generically (`gen_total[d] > 0`) — only ~300–800 tiny defs total instead of tens of thousands of
///      dead functions, keeping `checked-*.cckp` compact while letting `lower_dirty_fns_pack_only` emit any needed helper
///      (e.g. `Default::default` / `Option::default`) cleanly into the `__TEXT` code cave.
/// - Compacts every other retained `FN`/`ASSOC_FN` `Body` via [`compact_body_for_disk_inc`].
#[allow(clippy::too_many_arguments)]
fn slim_typed_bodies_for_disk_inc(
    keep_alive: Vec<std::sync::Arc<concorde_check::typed::TypedBody>>,
    verdicts_in: Vec<concorde_check::exec::Verdict>,
    own_krates: &[u32],
    facts: &concorde_check::facts::Facts,
    sworld: &concorde_ty::solve_cpu::World,
    prior: Option<&mut concorde_lower::prior::Prior>,
    od: Option<&concorde_check::on_demand::OnDemand>,
    keep_aux_bodies: bool,
) -> (Vec<concorde_check::typed::TypedBody>, Vec<concorde_check::exec::Verdict>, u32) {
    use concorde_resolve::consts::dk;

    let max_k = own_krates.iter().copied().max().map_or(0, |k| k as usize + 1);
    let mut own_mask = vec![false; max_k];
    for &k in own_krates {
        own_mask[k as usize] = true;
    }
    let is_own_def = |d: u32| -> bool {
        facts
            .krate
            .get(d as usize)
            .is_some_and(|&k| own_mask.get(k as usize).copied().unwrap_or(false))
    };
    let has_verdicts = verdicts_in.len() == keep_alive.len();
    let mut max_cl = 0u32;
    let mut typed_out = Vec::with_capacity(keep_alive.len() / 3 + 64);
    let mut verdicts_out = Vec::with_capacity(keep_alive.len() / 3 + 64);
    let mut v_iter = verdicts_in.into_iter();
    for a in keep_alive {
        let verdict = if has_verdicts {
            v_iter.next().unwrap_or(concorde_check::exec::Verdict::Clean)
        } else {
            concorde_check::exec::Verdict::Clean
        };
        for c in &a.closures {
            max_cl = max_cl.max(c.def.saturating_add(1));
        }
        let d = a.def;
        if !is_own_def(d) {
            continue;
        }
        let kd = sworld.kind(d);
        let is_mono = sworld.gen_total.get(d as usize).copied().unwrap_or(0) == 0;
        if keep_aux_bodies && is_mono && matches!(kd, dk::CONST | dk::ASSOC_CONST) && a.body.len() <= 24 {
            let full = std::sync::Arc::try_unwrap(a).unwrap_or_else(|a| (*a).clone());
            typed_out.push(full);
            verdicts_out.push(verdict);
            continue;
        }
        if !matches!(kd, dk::FN | dk::ASSOC_FN) {
            continue;
        }
        let attr_touched = prior
            .as_deref()
            .is_some_and(|pr| pr.attr_bits.get(d as usize).copied().unwrap_or(0) != 0);
        let in_prior = prior.as_deref().is_some_and(|pr| pr.has_item(d));
        if keep_aux_bodies && attr_touched && (!in_prior || !is_mono) && a.body.len() <= 64 {
            let full = std::sync::Arc::try_unwrap(a).unwrap_or_else(|a| (*a).clone());
            typed_out.push(full);
            verdicts_out.push(verdict);
            continue;
        }
        if !is_mono {
            continue;
        }
        let compact = compact_body_for_disk_inc(&a.body, &a.closures, Some(facts));
        typed_out.push(concorde_check::typed::TypedBody {
            body: compact,
            def: d,
            ret: a.ret,
            closures: a.closures.clone(),
            ..Default::default()
        });
        verdicts_out.push(verdict);
    }
    // Also retain tiny `<= 64`-node `on_demand` (`core`/`alloc`/`std`/registry) helpers that cold lowering actually
    // inspected for inlining (`prior.attr_bits[d] != 0`) and either inlined away (`!has_item`) or instantiated
    // generically (`gen_total > 0`), e.g. `core::option::Option::default`.
    if keep_aux_bodies
        && let (Some(pr), Some(od)) = (prior, od)
    {
        for d_idx in 0..pr.attr_bits.len() {
            if pr.attr_bits[d_idx] == 0 {
                continue;
            }
            let d = d_idx as u32;
            if is_own_def(d) || !matches!(sworld.kind(d), dk::FN | dk::ASSOC_FN) {
                continue;
            }
            let is_mono = sworld.gen_total.get(d_idx).copied().unwrap_or(0) == 0;
            if is_mono && pr.has_item(d) {
                continue;
            }
            let tb = od.get_closed(d).or_else(|| od.materialize_if_checked(d, &mut pr.tcx));
            if let Some(tb) = tb
                && tb.body.len() <= 64
                && tb.closures.is_empty()
                && tb.unsupported.is_none()
                && tb.errors.is_empty()
            {
                typed_out.push((*tb).clone());
                verdicts_out.push(concorde_check::exec::Verdict::Clean);
            }
        }
    }
    (typed_out, verdicts_out, max_cl)
}

/// Clears tail-only `ModuleBuf` fields that `PriorPack::load_for_dirty_patch` completely skips (`[full_tail_off..]`),
/// preserving every dirty-essential table (`n_funcs`, `entry_func`, `rodata`, `data`, `tdata`, `imports`,
/// `weak_imports`, `dylibs`, `import_lib`, `relocs`, `tlvs`, `tdata_relocs`, `tbss_len`, `personality`, `data_items`,
/// `rodata_items`, `names`). Cuts `prior-*.ccpr` on `rustc` from ~800 MiB to ~50 MiB!
fn slim_module_for_disk_inc(m: &mut ModuleBuf) {
    m.n_ops = 0;
    m.n_blocks = 0;
    m.measured = None;
    m.exports.clear();
    m.data_exports.clear();
    m.vtable_method_relocs.clear();
    m.link_files.clear();
    m.raw_a64.clear();
}

/// Copies only the dirty-essential fields of `m` (matching `slim_module_for_disk_inc`) into a host-only `ModuleBuf`
/// so `prior-*.ccpr` can be written concurrently with `codegen` without aliasing `m.ops` or `m.strip_plan`.
fn clone_slim_module_for_disk_inc(m: &ModuleBuf) -> Option<ModuleBuf> {
    let host_ctx = concorde_gpu::MetalContext::host_only();
    let mut dst = ModuleBuf::new(
        &host_ctx,
        concorde_codegen::ir::Caps { ops: 1, funcs: m.n_funcs.max(1), blocks: 1 },
    )
    .ok()?;
    dst.n_funcs = m.n_funcs;
    dst.entry_func = m.entry_func;
    dst.bound_words = m.bound_words;
    dst.func_first_op.as_mut_slice()[..m.n_funcs].copy_from_slice(&m.func_first_op.as_slice()[..m.n_funcs]);
    dst.rodata = m.rodata.clone();
    dst.data = m.data.clone();
    dst.tdata = m.tdata.clone();
    dst.imports = m.imports.clone();
    dst.weak_imports = m.weak_imports.clone();
    dst.relocs = m.relocs.clone();
    dst.tlvs = m.tlvs.clone();
    dst.tdata_relocs = m.tdata_relocs.clone();
    dst.tbss_len = m.tbss_len;
    dst.personality = m.personality;
    dst.data_items = m.data_items.clone();
    dst.rodata_items = m.rodata_items.clone();
    dst.names = m.names.clone();
    dst.init_array = m.init_array;
    dst.compact_eh = m.compact_eh;
    Some(dst)
}

/// Whether prep/typeck dead buffers (`BodyBatch`, `PreFlat`, `TypedRun`, `OnDemand`, `leaf_rec`) should be reclaimed
/// asynchronously on a background `Qos::Utility` thread before `lower_all`/`codegen` hit peak RSS: enabled on large
/// one-shot CLI compiles (`>= 16_384` body defs, e.g. `rustc`, `ripgrep`, `Bevy`) while skipping tiny crates (`0`
/// thread spawns) and in-process/shared-world/resident builds (which join teardown deterministically).
pub(crate) fn should_bg_reclaim_prep(
    check_only: bool,
    keep: bool,
    pm_host: bool,
    in_memory: bool,
    total_body_defs: usize,
) -> bool {
    !check_only && !keep && !pm_host && !in_memory && total_body_defs >= 16_384
}

/// Whether prep/dump teardown should free eagerly instead of deferring into `Teardown` / CLI fast-exit: true only
/// on giant multi-hundred-crate worlds (`> 350_000` body defs, e.g. 380-crate Bevy) or when live RSS exceeds 50% of
/// the watchdog limit, allowing `rustc`-scale builds (`~210k` defs) to keep synchronous drops off the critical path.
pub(crate) fn is_high_mem_world(total_body_defs: usize, over_rss_half: bool) -> bool {
    total_body_defs > 350_000 || over_rss_half
}

/// Whether standalone incremental capture (`capture_inc && !keep`) routes through `lower_all_for_inc` so `Prior`
/// metadata is captured for `BodyOnly` `PatchMap` / resident JIT patching while still running strictly intra-function
/// peephole (`x19..x26` pinning, `x12..x15` BB cache, frameless leaves, stack-slot compaction) on the executable.
#[inline]
pub(crate) fn use_inc_patch_lower(capture_inc: bool, keep: bool) -> bool {
    capture_inc && !keep
}

/// Whether heavy incremental snapshot capture (`PriorPack`/`CheckedPack`/`PatchMap`) should run for this build:
/// always honored when the user explicitly passed `--incremental`, and automatically active on workspaces up to
/// `600_000` body defs (covering `rustc` ~210k and full 3D Bevy ~380k) while skipping under high memory pressure
/// (`footprint >= 45%` of RSS watchdog limit) during automatic `concorde cargo` dev incremental so multi-hundred-crate
/// builds stay well within RAM while still keeping lightweight `NoOp`/`CommentOnly` stamps and shared `std.cpack`.
pub(crate) fn should_capture_heavy_inc(
    incremental_explicit: bool,
    total_body_defs: usize,
    over_rss_45: bool,
    build_script: bool,
) -> bool {
    !build_script && (incremental_explicit || (total_body_defs <= 600_000 && !over_rss_45))
}

/// Post-lower RSS pressure relief: sheds automatic (non-explicit, on-disk) heavy incremental capture (`Prior`/`PatchMap`
/// keeping `World` live through `codegen`) when physical footprint reaches `>= 65%` of the RSS watchdog limit.
#[inline]
pub(crate) fn should_shed_capture_inc(incremental_explicit: bool, in_memory: bool, over_rss_65: bool) -> bool {
    !incremental_explicit && !in_memory && over_rss_65
}

/// Per-crate skip mask for a shared-world macro host's second lowering pass: excludes the host's generated root
/// (`user`), every host-only library not transitively linked by the target program (`host_only_libs`), and sysroot
/// `proc_macro` unless the target program links it.
fn pass2_skip_crates(
    crate_names: &[&str],
    user: u32,
    lib_ids: &[Option<u32>],
    host_only_libs: &[bool],
    program_uses_proc_macro: bool,
) -> Vec<bool> {
    let mut skip = vec![false; crate_names.len()];
    if let Some(slot) = skip.get_mut(user as usize) {
        *slot = true;
    }
    for (&id, &host_only) in lib_ids.iter().zip(host_only_libs) {
        if host_only
            && let Some(k) = id
            && let Some(slot) = skip.get_mut(k as usize)
        {
            *slot = true;
        }
    }
    if !program_uses_proc_macro {
        let n_sysroot = lib_ids.iter().flatten().copied().min().unwrap_or(user).min(user) as usize;
        for (k, &name) in crate_names[..n_sysroot.min(crate_names.len())].iter().enumerate() {
            if name == "proc_macro" {
                skip[k] = true;
            }
        }
    }
    skip
}

/// Whether to release `World::build`-only `Lowered` Metal buffers (`prow0`, `dof`, `lang_tok`, and `index`'s
/// impl/trait tables, `~200–300 MiB` on 380–450 crates) right after `tables_and_sources`: active on giant graphs
/// (`>= 250` crates, e.g. `makima`/Bevy) or when live footprint reaches `1/3` of the watchdog limit, while skipping
/// the `Dump` rebuild on normal crates and `rustc-main` on `>= 32 GiB` hosts.
#[inline]
pub(crate) fn should_release_post_world(over_rss_third: bool, n_crates: usize) -> bool {
    over_rss_third || n_crates >= 250
}

#[cfg(test)]
mod tests {
    use super::{
        compact_body_for_disk_inc, eager_own_only, is_high_mem_world, pass2_skip_crates, should_bg_reclaim_prep,
        should_capture_heavy_inc, should_release_post_world, should_shed_capture_inc, use_inc_patch_lower,
        use_main_only_lower, use_on_demand,
    };
    use crate::pipeline::{Cfg, OutputKind};

    #[test]
    fn compact_body_for_disk_inc_preserves_header_and_dedups_non_local_paths() {
        use concorde_check::ast::{Body, NONE, k};
        use concorde_resolve::consts::res;

        let mut b = Body { def: 7, ..Default::default() };
        // 0: FN, 1: PARAMS (size 2: PARAMS + PARAM)
        let fn_n = b.push(k::FN, 0, NONE, NONE, [0, 100]);
        let params_n = b.push(k::PARAMS, 0, NONE, fn_n, [3, 10]);
        b.push(k::PARAM, 0, 11, params_n, [4, 9]);
        b.size[params_n as usize] = 2;

        // Body block with expression noise + duplicate non-local E_PATH + struct literal E_PATH + local E_PATH + literals.
        let blk = b.push(k::E_BLOCK, 0, NONE, fn_n, [12, 99]);
        b.push(k::E_LIT, 0, 0, blk, [14, 20]);
        b.lits.extend_from_slice(b"huge string literal payload");

        // Local path (must be dropped).
        let loc_p = b.push(k::E_PATH, 0, NONE, blk, [22, 24]);
        b.res[loc_p as usize] = res::make(res::LOCAL, 2);
        b.push(k::PATH_SEG, 0, 11, loc_p, [22, 24]);
        b.size[loc_p as usize] = 2;

        // Non-local value path `foo::bar` repeated twice (kept once).
        for _ in 0..2 {
            let ep = b.push(k::E_PATH, 0, NONE, blk, [30, 38]);
            b.res[ep as usize] = res::make(res::DEF, 99);
            b.rest[ep as usize] = 0;
            b.push(k::PATH_SEG, 0, 50, ep, [30, 33]);
            b.push(k::PATH_SEG, 0, 51, ep, [35, 38]);
            b.size[ep as usize] = 3;
        }

        // Struct literal path `MyStruct { ... }` (must become TY_PATH -> NS_TYPE).
        let st = b.push(k::E_STRUCT, 0, NONE, blk, [40, 60]);
        let sp = b.push(k::E_PATH, 0, NONE, st, [40, 48]);
        b.res[sp as usize] = res::make(res::DEF, 77);
        b.push(k::PATH_SEG, 0, 60, sp, [40, 48]);
        b.size[sp as usize] = 2;
        b.size[st as usize] = 3;
        b.size[blk as usize] = b.len() as u32 - blk;
        b.size[fn_n as usize] = b.len() as u32;

        let compact = compact_body_for_disk_inc(&b, &[], None);
        assert!(compact.lits.is_empty());
        // Header preserved verbatim (`FN`, `PARAMS`, `PARAM`).
        assert_eq!(&compact.kind[..3], &[k::FN, k::PARAMS, k::PARAM]);
        assert_eq!(compact.size[1], 2);
        assert_eq!(compact.span[2], [4, 9]);
        // Only the 2 unique non-local paths kept (3 nodes for `foo::bar` + 2 nodes for `MyStruct` = 5 nodes; total 8 vs 15).
        assert_eq!(compact.len(), 8);
        assert_eq!(compact.size[0], 8);
        assert_eq!(compact.kind[3], k::E_PATH);
        assert_eq!(compact.res[3], res::make(res::DEF, 99));
        assert_eq!(compact.kind[6], k::TY_PATH);
        assert_eq!(compact.res[6], res::make(res::DEF, 77));

        // Closure hash marker emitted when `closures` + `facts` are provided.
        let cl_node = b.push(k::E_CLOSURE, 0, NONE, blk, [62, 70]);
        b.push(k::E_LIT, 0, 0, cl_node, [65, 68]);
        b.size[cl_node as usize] = 2;
        b.size[blk as usize] = b.len() as u32 - blk;
        b.size[fn_n as usize] = b.len() as u32;
        let facts = concorde_check::facts::Facts::default();
        let cl_info = concorde_check::typed::ClosT {
            def: 1234,
            node: cl_node,
            kind: 0,
            caps: Vec::new(),
            ty: 0,
            params: Vec::new(),
            ret: 0,
        };
        let want_h = concorde_check::inc_pack::closure_subtree_hash(&b, cl_node, &facts);
        let compact_cl = compact_body_for_disk_inc(&b, &[cl_info], Some(&facts));
        assert_eq!(compact_cl.len(), 9);
        assert_eq!(compact_cl.kind[8], k::E_CLOSURE);
        assert_eq!(compact_cl.size[8], 1);
        assert_eq!(compact_cl.payload[8], 1234);
        assert_eq!(compact_cl.litval[8], want_h);
    }

    #[test]
    fn heavy_incremental_capture_guards_giant_worlds_unless_explicit() {
        // Explicit `--incremental` always captures heavy snapshots (except throwaway Cargo `build.rs` scripts).
        assert!(should_capture_heavy_inc(true, 400_000, true, false));
        assert!(should_capture_heavy_inc(true, 10_000, false, false));
        assert!(!should_capture_heavy_inc(true, 10_000, false, true));
        assert!(!should_capture_heavy_inc(false, 10_000, false, true));
        // Automatic `concorde cargo` dev incremental captures through 3D Bevy-scale worlds (`<= 600k`),
        // skipping above or under high RSS.
        assert!(should_capture_heavy_inc(false, 60_000, false, false));
        assert!(should_capture_heavy_inc(false, 220_000, false, false));
        assert!(should_capture_heavy_inc(false, 600_000, false, false));
        assert!(!should_capture_heavy_inc(false, 600_001, false, false));
        assert!(!should_capture_heavy_inc(false, 60_000, true, false));
        // Post-lower RSS pressure shed: sheds automatic on-disk capture at >= 65% RSS while preserving explicit/in-memory.
        assert!(should_shed_capture_inc(false, false, true));
        assert!(!should_shed_capture_inc(false, false, false));
        assert!(!should_shed_capture_inc(true, false, true));
        assert!(!should_shed_capture_inc(false, true, true));
        // Serialization of in-process `pm_host` before `front` on giant apps or <= 16 GiB laptops.
        assert!(!crate::pipeline::should_serialize_pm_host(180, false));
        assert!(crate::pipeline::should_serialize_pm_host(250, false));
        assert!(crate::pipeline::should_serialize_pm_host(120, true));
        assert!(!crate::pipeline::should_serialize_pm_host(80, true));
        // Standalone incremental capture uses `lower_all_for_inc` (peephole ON, `Prior` captured); shared-world host
        // reuse (`keep == true`) keeps `m` untouched for the target program's `lower_all`.
        assert!(use_inc_patch_lower(true, false));
        assert!(!use_inc_patch_lower(false, false));
        assert!(!use_inc_patch_lower(true, true));
        assert!(!use_inc_patch_lower(false, true));
    }

    #[test]
    fn high_mem_world_threshold_defers_rustc_and_guards_giant_or_high_rss() {
        assert!(!is_high_mem_world(60_000, false));
        assert!(!is_high_mem_world(210_000, false));
        assert!(!is_high_mem_world(350_000, false));
        assert!(is_high_mem_world(350_001, false));
        assert!(is_high_mem_world(60_000, true));
        // Background Utility-QoS reclaim activates only on large one-shot CLI compiles (`>= 16k` body defs).
        assert!(!should_bg_reclaim_prep(false, false, false, false, 4_000));
        assert!(should_bg_reclaim_prep(false, false, false, false, 16_384));
        assert!(should_bg_reclaim_prep(false, false, false, false, 210_000));
        assert!(!should_bg_reclaim_prep(true, false, false, false, 210_000));
        assert!(!should_bg_reclaim_prep(false, true, false, false, 210_000));
        assert!(!should_bg_reclaim_prep(false, false, true, false, 210_000));
        assert!(!should_bg_reclaim_prep(false, false, false, true, 210_000));
    }

    #[test]
    fn on_demand_and_decoupled_shared_world_gating() {
        let bin = Cfg::default();
        // Normal standalone `Bin`: on demand; a shared-world program taking host bodies, or a host build: not.
        assert!(use_on_demand(&bin, false, false));
        assert!(!use_on_demand(&bin, false, true));
        assert!(!use_on_demand(&bin, true, false));
        assert!(eager_own_only(&bin, false, false));
        // `concorde check`: own-only eager check without on-demand lowering.
        let check = Cfg { check_only: true, ..Default::default() };
        assert!(!use_on_demand(&check, false, false));
        assert!(eager_own_only(&check, false, false));
        // Standalone proc-macro hosts (even with `keep_going: true`) check std/registry on demand and lower only what
        // `host.rs`'s `main` reaches (matching decoupled shared-world hosts, skipping eager std body parse/PreFlat).
        let pm = Cfg { pm_host: true, keep_going: true, ..Default::default() };
        assert!(use_on_demand(&pm, false, false));
        assert!(eager_own_only(&pm, false, false));
        assert!(!use_on_demand(&pm, true, false));
        // Scoreboard and library outputs keep the full eager check (and a coupled shared world).
        for cfg in [
            Cfg { keep_going: true, ..Default::default() },
            Cfg { output_kind: OutputKind::Cdylib, ..Default::default() },
            Cfg { output_kind: OutputKind::Staticlib, ..Default::default() },
        ] {
            assert!(!use_on_demand(&cfg, false, false));
            assert!(!eager_own_only(&cfg, false, false));
        }
    }

    #[test]
    fn main_only_lower_enabled_for_normal_bins_and_tests_only() {
        let base = Cfg { output_kind: OutputKind::Bin, ..Default::default() };
        assert!(use_main_only_lower(&base, false, false));
        assert!(use_main_only_lower(&Cfg { test: Some(false), ..Default::default() }, false, false));
        assert!(use_main_only_lower(&Cfg { build_script: true, ..Default::default() }, false, false));
        assert!(use_main_only_lower(&Cfg { pm_host: true, keep_going: true, ..Default::default() }, false, false));
        // Override / scoreboard / library / shared-world host modes keep full root enumeration.
        assert!(!use_main_only_lower(&base, false, true));
        assert!(!use_main_only_lower(&base, true, false));
        assert!(!use_main_only_lower(&Cfg { pm_host: true, keep_going: true, ..Default::default() }, true, false));
        assert!(!use_main_only_lower(&Cfg { pm_host: true, keep_going: true, ..Default::default() }, false, true));
        assert!(!use_main_only_lower(&Cfg { keep_going: true, ..Default::default() }, false, false));
        assert!(!use_main_only_lower(&Cfg { output_kind: OutputKind::Cdylib, ..Default::default() }, false, false));
        assert!(!use_main_only_lower(&Cfg { output_kind: OutputKind::Staticlib, ..Default::default() }, false, false));
    }

    #[test]
    fn pass2_skip_crates_excludes_host_only_root_and_unused_proc_macro() {
        // 0: core, 1: std, 2: proc_macro (sysroot)
        // 3: shared_dep (linked by both), 4: syn (host-only), 5: zerocopy_derive (host-only)
        // 6: concorde_pm_host (user)
        let names = ["core", "std", "proc_macro", "shared_dep", "syn", "zerocopy_derive", "concorde_pm_host"];
        let lib_ids = [Some(3), Some(4), Some(5)];
        let host_only = [false, true, true];

        assert_eq!(
            pass2_skip_crates(&names, 6, &lib_ids, &host_only, false),
            vec![false, false, true, false, true, true, true]
        );
        // When the target program itself links `proc_macro`, keep sysroot `proc_macro` in pass 2.
        assert_eq!(
            pass2_skip_crates(&names, 6, &lib_ids, &host_only, true),
            vec![false, false, false, false, true, true, true]
        );
        // A shared library literally named `"proc_macro"` after sysroot is governed only by `host_only_libs`.
        let names_shadow = ["core", "std", "proc_macro", "proc_macro", "concorde_pm_host"];
        assert_eq!(
            pass2_skip_crates(&names_shadow, 4, &[Some(3)], &[false], false),
            vec![false, false, true, false, true]
        );
    }

    #[test]
    fn release_post_world_triggers_on_giant_graphs_or_rss_pressure() {
        assert!(!should_release_post_world(false, 20));
        assert!(!should_release_post_world(false, 180));
        assert!(!should_release_post_world(false, 249));
        assert!(should_release_post_world(false, 250));
        assert!(should_release_post_world(false, 449));
        assert!(should_release_post_world(true, 10));
    }
}
