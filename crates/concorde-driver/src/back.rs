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
pub(crate) fn back(
    cfg: &Cfg,
    sc: &mut Score,
    cr: &Crates<'_>,
    front: concorde_front::Front,
    side: Side,
    host: Option<&Handoff>,
    from_host: Option<HostTyped>,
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
    let tracked_inputs = if cfg.incremental.is_some() && !cfg.pm_host {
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
    let high_mem = total_body_defs > 120_000 || crate::rss::over_fraction(1, 2);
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
    );
    let capture_inc = allow_heavy_inc && cfg.inc_capture_out.is_some() && !keep && !cfg.pm_host && !cfg.check_only;
    let capture_check_inc =
        allow_heavy_inc && cfg.check_inc_out.is_some() && !keep && !cfg.pm_host && cfg.check_only;
    let inc_verdicts = (capture_inc || capture_check_inc).then(|| tr.verdicts.clone());
    let inc_own_krates = (capture_inc || capture_check_inc).then(|| own.clone());
    let inc_own_files = (capture_inc || capture_check_inc).then(|| crate::pipeline::own_rs_files(&world.ld, cr));
    maybe_defer!(batch);
    // Freeze `p.tcx` once before borrowck/session/lower so `borrowck::tyq::Snapshot::from_tcx(&p.tcx)` shares
    // `base_ents`/`base_pool` via O(1) `Arc::clone` instead of copying unfrozen tables twice.
    if !check_only || !cfg.no_borrowck {
        p.tcx.freeze();
    }
    let (bck, mut keep_alive) = if host.is_none() && !cfg.pm_host && !cfg.no_borrowck {
        crate::borrowck::start(cfg, sched, ordered, &tr.verdicts, &p.facts, &p.sworld, &p.tcx, &dump, own)
    } else {
        (None, ordered)
    };
    maybe_defer!(tr);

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
            let typed_vec: Vec<concorde_check::typed::TypedBody> =
                keep_alive.into_iter().map(|a| std::sync::Arc::try_unwrap(a).unwrap_or_else(|a| (*a).clone())).collect();
            let verdicts = if verdicts_in.len() == typed_vec.len() {
                verdicts_in
            } else {
                vec![concorde_check::exec::Verdict::Clean; typed_vec.len()]
            };
            p.tcx.freeze();
            let checked_pack = concorde_check::inc_pack::CheckedPack::new(
                cfg.target.triple,
                crate_stamps,
                p.facts,
                p.sworld,
                p.tcx,
                typed_vec,
                verdicts,
            );
            let cap = crate::inc_patch::CheckIncCapture {
                ast_head,
                ast_size,
                ast_payload,
                checked_pack,
                user_krate: user,
                own_krates: inc_own_krates.unwrap_or_else(|| vec![user]),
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
    fingerprint("signature consts", &p.tcx, &p.sworld, std::iter::empty());
    // `std`/registry bodies the eager check skipped are checked when lowering first reaches them (`OnDemand`), over
    // the interner as lowering starts from it (frozen so every shard shares its prefix).
    let od = on_demand.then(|| {
        p.tcx.freeze();
        let od = concorde_check::on_demand::OnDemand::new(p.tcx.clone(), p.sworld.defs.len());
        sess.set_on_demand(od.clone());
        od
    });
    sc.stage(&format!("session, signature consts' check ({n_sig}; prepared beside the check) [cpu]"), ms(t));
    drop(span);

    drop(world.ctx.take_scratch());
    let t = Instant::now();
    let (m, prior) = match taken.lowered {
        Some((prior, m)) => (m, Some(prior)),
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
    let shards = if cfg.build_script { LOWER_SHARDS.min(cfg.threads.max(1)) } else { LOWER_SHARDS };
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
    if capture_inc {
        p.tcx.freeze();
    }
    let inc_adts = capture_inc.then(|| adts_final.clone());
    let inc_tcx = capture_inc.then(|| p.tcx.clone());
    let inc_lib_krates = capture_inc.then(|| lw.libs.clone());
    let env = lw.env(p.tcx, &world.ctx, adts_final, prior, ahead.lower.take());
    let root_const: Vec<bool> = if cfg.timings || (cfg.keep_going && !cfg.pm_host) {
        roots.iter().map(|&d| is_const(&p.sworld, d)).collect()
    } else {
        vec![]
    };
    let lo = lw.opts(roots, shards, keep || capture_inc);
    crate::devaids::lower_repeat(&env, &sess, prov, &world.ctx, &lo);
    let pre_native = crate::generate::start_pre_native(cfg, cr, &link_frameworks);
    let span = trace::span("lower");
    let (m, mut ls) = concorde_lower::lower_all(env, sess, prov, m, &lo)?;
    if let Some(b) = bck.as_ref() {
        b.promote();
    }
    let missing = ls.missing_imports.take();
    drop(span);
    module_fingerprint("lower", &m);
    sc.stage(&format!("lower (all roots + instances) [cpu, {shards} shards]"), ms(t));
    if ls.prior_funcs > 0 {
        sc.notes.push(format!(
            "lowering: on the macro host's ({} of its functions in this module), {} lowered here",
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
    if let Some(od) = od {
        let (checked, closed, delta, missing_bodies, od_ms) = od.stats();
        sc.checked += checked;
        sc.notes.push(format!(
            "check on demand (std/registry bodies lowering reached): {checked} bodies ({closed} on the shared \
             interner, {delta} with new types), {missing_bodies} without a body; {od_ms:.1} ms summed over the shards"
        ));
        if defer_prep_drops && !crate::rss::over_fraction(1, 2) {
            deferred_drops.push(Box::new(od));
        } else {
            drop(od);
        }
    }
    sc.funcs = m.n_funcs;
    sc.ops = m.n_ops;
    sc.blocks = m.n_blocks;
    sc.code_bound_words = m.bound_words;
    if cfg.dump_ir {
        eprintln!("ops {} funcs {} blocks {}", m.n_ops, m.n_funcs, m.n_blocks);
    }

    let mut lowered = Lowered { m, ls, root_const, missing, link_frameworks, pre_native, use_patch_map: capture_inc };
    let overlapped = !capture_inc && bck.as_ref().is_some_and(|b| !b.is_finished());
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
    if capture_inc {
        drop(dump);
        let mut undo = crate::codegen::Undo::default();
        crate::generate::codegen(cfg, sc, cr, &mut lowered, &p.facts.paths, &mut world.ctx, Some(&mut undo), awake.take())?;
        let prior = lowered.ls.prior.take();
        undo.apply(&mut lowered.m);
        if let (Some(prior), Some(inc_tcx), Some(inc_verdicts), Some(inc_libs), Some(slot)) =
            (prior, inc_tcx, inc_verdicts, inc_lib_krates, cfg.inc_capture_out.as_ref())
        {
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
            let typed_vec: Vec<concorde_check::typed::TypedBody> =
                keep_alive.into_iter().map(|a| std::sync::Arc::try_unwrap(a).unwrap_or_else(|a| (*a).clone())).collect();
            let verdicts = if inc_verdicts.len() == typed_vec.len() {
                inc_verdicts
            } else {
                vec![concorde_check::exec::Verdict::Clean; typed_vec.len()]
            };
            let checked_pack = concorde_check::inc_pack::CheckedPack::new(
                cfg.target.triple,
                crate_stamps,
                p.facts,
                p.sworld,
                inc_tcx,
                typed_vec,
                verdicts,
            );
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
                own_krates: inc_own_krates.unwrap_or_else(|| vec![user]),
                own_files: inc_own_files.unwrap_or_default(),
                lib_krates: inc_libs,
                user_file: cr.shown.clone(),
                adts: inc_adts,
                bck_cache: None,
                jit,
                patch_map,
            };
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(crate::inc_patch::SendIncCapture(cap));
        }
        return Ok(BackOut { user_files, tracked_inputs, keep: None, typed: None });
    }
    if !keep && !cfg.pm_host && !cfg.in_memory && !high_mem && !crate::rss::over_fraction(1, 2) {
        // One-shot CLI exit: skip synchronous `WorldDump` drop right before `generate()`/`_exit(0)`.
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

/// Whether heavy incremental snapshot capture (`PriorPack`/`CheckedPack`/`PatchMap`) should run for this build:
/// always honored when the user explicitly passed `--incremental`, and automatically skipped on giant worlds
/// (`total_body_defs > 150_000`) or under high memory pressure (`footprint >= 45%` of RSS watchdog limit) during
/// automatic `concorde cargo` dev incremental so multi-hundred-crate builds (`makima`, Bevy) stay well under 10 GiB
/// while still keeping lightweight `NoOp`/`CommentOnly` stamps and shared `std.cpack` active.
pub(crate) fn should_capture_heavy_inc(incremental_explicit: bool, total_body_defs: usize, over_rss_45: bool) -> bool {
    incremental_explicit || (total_body_defs <= 150_000 && !over_rss_45)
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

#[cfg(test)]
mod tests {
    use super::{eager_own_only, pass2_skip_crates, should_capture_heavy_inc, use_main_only_lower, use_on_demand};
    use crate::pipeline::{Cfg, OutputKind};

    #[test]
    fn heavy_incremental_capture_guards_giant_worlds_unless_explicit() {
        // Explicit `--incremental` always captures heavy snapshots.
        assert!(should_capture_heavy_inc(true, 300_000, true));
        assert!(should_capture_heavy_inc(true, 10_000, false));
        // Automatic `concorde cargo` dev incremental captures on normal/medium worlds, skips on giant or high-RSS builds.
        assert!(should_capture_heavy_inc(false, 60_000, false));
        assert!(should_capture_heavy_inc(false, 150_000, false));
        assert!(!should_capture_heavy_inc(false, 150_001, false));
        assert!(!should_capture_heavy_inc(false, 60_000, true));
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
}
