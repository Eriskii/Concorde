//! Everything after the front: the tables, the bodies' preparation, the type check (or, in a world shared with the
//! macro host, the host's typed bodies taken), the session, lowering; then `generate.rs`.

use crate::bodies::{body_defs, is_const, linked_crates, non_generic};
use crate::check::*;
use crate::devaids::*;
use crate::generate::{free_world, generate};
use crate::pipeline::*;
use crate::pm::share::HostTyped;
use crate::score::Score;
use crate::sig::{SigBeside, SigGive};
use crate::tables::tables_and_sources;
use concorde_check::exec::{AfterImport, EnvLater, Shared, Verdict};
use concorde_check::prep::{Early, WorldRefs, dump_with_items, prepare_flat, prepare_sig_consts, resolve_flat};
use concorde_check::session::{Provider, Session};
use concorde_codegen::ir::ModuleBuf;
use concorde_cpu::trace;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

/// What `back` gives back: the user crate's source files (its dep-info) and, when asked (the macro host of a shared
/// world), the Metal context, the loader's output and the expander, which the program's front goes on with, and the
/// host's typed bodies, which the program's check takes.
pub(crate) struct BackOut {
    pub user_files: Vec<std::path::PathBuf>,
    pub keep: Option<concorde_front::run::HostBack>,
    pub typed: Option<HostTyped>,
}

/// Where the macro host of a shared world (`pm/share.rs`) hands the program's front what it goes on with, once the
/// host's executable is written: the Metal context, the loader's output and the expander, with the host's typed
/// bodies for the program's check (`Handed`).
pub(crate) struct Handoff {
    tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<Result<Handed, String>>>>,
    /// Lower in two parts (`CONCORDE_PM_SPLIT` is not `0`): what the host's `main` reaches first, its executable made
    /// from that and handed over; then everything (for the program to start from) beside the program's front.
    pub split: bool,
    /// The program's lowering starts from the host's (else the second part is left out).
    pub lowering: bool,
}

impl Handoff {
    pub(crate) fn new(tx: std::sync::mpsc::Sender<Result<Handed, String>>, lowering: bool) -> Handoff {
        let split = std::env::var_os("CONCORDE_PM_SPLIT").is_none_or(|v| v != "0");
        Handoff { tx: std::sync::Mutex::new(Some(tx)), split, lowering }
    }

    /// Hands `h` over, once (false: it was handed over already).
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

/// What the macro host's back end hands the program's front (`Handoff`).
pub(crate) struct Handed {
    pub back: concorde_front::run::HostBack,
    pub typed: Option<HostTyped>,
}

// SAFETY: the context, the loader's output and the expander move to the program's front whole: the host's back end
// keeps no reference to them or clone of the context's `Rc`s (its GPU work is done, no batch of the context is in
// flight, and what it reads on is its own copy of the expander and a context of its own), and the front's thread does
// not touch them until it has received them. Metal objects may be used from any thread.
unsafe impl Send for Handed {}

/// The macro host's lowering of everything and its module (`HostTyped::pending`).
pub(crate) struct HostLowered(pub Box<concorde_lower::prior::Prior>, pub ModuleBuf);

// SAFETY: made on the host's back-end thread and moved whole to the program's: the module's buffers are Metal's (atomic
// reference counts, usable from any thread) and nothing else holds them.
unsafe impl Send for HostLowered {}

/// Everything after the front: tables, bodies, the type check, lowering, code generation, for the crates `cr`. `host`:
/// this is the macro host of a shared world, which hands the program's front what it goes on with (`Handoff`).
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
    let Crates { abs, shown, strip, .. } = cr;
    let (abs, shown, strip) = (abs.clone(), shown.clone(), strip.clone());
    expand_diags(&front);
    if body_hash() {
        front.digest().iter().for_each(|l| eprintln!("[hash] front: {l}"));
    }
    sc.notes.push(format!("front: {}", front.timings.report()));
    FRONT_CTX_US.store((front.timings.ctx * 1e3) as u64, Relaxed);
    let t = Instant::now();
    let span = trace::span("world");
    let mut world = front.into_world()?;
    concorde_syntax::register(&mut world.ctx)?;
    concorde_lower::flat::gpu::register(&mut world.ctx)?;
    sc.stage("world", ms(t));
    drop(span);

    let t = Instant::now();
    let span = trace::span("tables");
    let strips = vec![strip, format!("{}/", abs.parent().unwrap().to_string_lossy())];
    let span_d = trace::span("tables: dump");
    let dump = dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    drop(span_d);
    let span_w = trace::span("tables: prepare_world");
    // The param envs of every def with a body are elaborated on threads of their own (`concorde_check::gpu::env`; they
    // need only the solver world and the interner) into a copy of the interner, from the moment the tables' thread
    // puts those into `early` (with the crates the program links and the defs with a body, from the facts), while this
    // thread still makes every body's paths on the GPU (`World::body_paths`), then beside the body preparation and the
    // check. The CPU type check starts as soon as the bodies are prepared, before the table is done: its workers take
    // the table at their next chunk once it is, and the results and the interner are those of building the table
    // first (`concorde_check::typed_run`). `CONCORDE_ENV_TABLE=0` turns the table off; `=first` builds it before the
    // check.
    let env_mode = std::env::var("CONCORDE_ENV_TABLE").unwrap_or_default();
    let env_table = env_mode != "0";
    let user = user_crate(&dump)?;
    // The library crates' indices among the loaded crates (the front leaves out crates that were not loaded).
    let lib_ids = lib_crates(&world.ld, &cr.libs);
    // The files of the user crate (the loader's last crate): what its dep-info lists.
    let user_files = {
        let last = world.ld.crates.len().saturating_sub(1);
        let files = world.ld.files.iter().filter(|f| f.crate_id as usize == last).map(|f| f.path.clone());
        let data = world
            .ld
            .data
            .iter()
            .filter(|d| world.ld.files.get(d.includer as usize).is_some_and(|f| f.crate_id as usize == last));
        files.chain(data.map(|d| d.path.clone())).collect()
    };
    // The user crate's entry first (its `Location` paths), then the libraries'.
    let name = cr.name.as_str();
    let user_entry = concorde_lower::inst::LibKrate {
        krate: user,
        file: shown.clone(),
        root: abs.clone(),
        overflow_checks: cfg.overflow_checks,
        disambiguator: crate::libs::disambiguator(name, &cfg.metadata),
        optimize: cfg.optimize,
    };
    let lib_krates: Arc<[concorde_lower::inst::LibKrate]> = std::iter::once(user_entry)
        .chain(cr.libs.iter().zip(&lib_ids).filter_map(|((_, m), id)| {
            let krate = (*id)?;
            let (file, root, overflow_checks) = (m.given.clone(), m.root.clone(), m.overflow_checks);
            let disambiguator = crate::libs::disambiguator(&m.name, &m.metadata);
            // (A library takes the user crate's optimization level.)
            let optimize = cfg.optimize;
            Some(concorde_lower::inst::LibKrate { krate, file, root, overflow_checks, disambiguator, optimize })
        }))
        .collect();
    // The libraries whose type errors fail the build as the user crate's do: those outside Cargo's registry (path
    // dependencies, workspace members, `--extern` sources). A registry crate compiles with rustc, so an error the
    // checker finds in one is the checker's gap: it is listed and counted like the std graph's (docs/TYPES.md, rule
    // 514).
    let own_libs: Vec<u32> = cr
        .libs
        .iter()
        .zip(&lib_ids)
        .filter(|((_, m), _)| !crate::libs::in_registry(&m.root))
        .filter_map(|(_, id)| *id)
        .collect();
    let lib_ids: Vec<u32> = lib_ids.into_iter().flatten().collect();
    let early: Arc<Early<(Vec<bool>, Vec<u32>)>> = Arc::new(Early::new());
    let later = Arc::new(EnvLater::new());
    // The env workers (16 threads, 55-65 ms of CPU) start at the tables' serial tail's end, while the tables' last,
    // narrow part still runs, which the check waits for: until the tables are done they run at the utility class, on
    // the cores the tables leave idle. (At the default class the tables took 1.5-2.3 ms longer, 21 runs at load 22-27;
    // held back until the tables' end, the table came later and the check took as much longer.)
    let tables_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let env_thread = env_table.then(|| {
        let (early, later, threads, tables_done) = (early.clone(), later.clone(), cfg.threads, tables_done.clone());
        std::thread::spawn(move || {
            let (sw, tcx, (_, defs)) = early.wait();
            let t = Instant::now();
            let _s = trace::span("param envs");
            // The table goes to the check as soon as it is made, from the thread that makes it; none if that fails.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let low = || !tables_done.load(Relaxed);
                concorde_check::gpu::env::build_beside_then(sw, tcx, defs, threads, &low, &|t, e| {
                    let _ = later.set(Some((t, e)));
                })
            }));
            let _ = later.set(None);
            ms(t)
        })
    });
    let specs = &world.corpus.specs;
    // In a world shared with the macro host, the bodies the host's check typed are taken from it: only the others are
    // prepared and checked here, and get param envs (`CONCORDE_PM_SHARE_ENVS=all`: every body's).
    let host_typed = from_host.as_ref().map(|h| &*h.typed);
    let all_envs = std::env::var_os("CONCORDE_PM_SHARE_ENVS").is_some_and(|v| v == "all");
    let pick = |f: &concorde_check::facts::Facts, sw: &concorde_ty::solve_cpu::World| {
        let linked = linked_crates(specs, f, sw, user, &lib_ids, cfg.test.is_some());
        let mut defs = body_defs(f, sw, &linked);
        if let Some(h) = host_typed.filter(|_| !all_envs) {
            defs.retain(|d| !h.contains_key(d));
        }
        (linked, defs)
    };
    let tables_r = tables_and_sources(cfg, sc, &world, &dump, &strips, &early, pick, side, from_host.is_none());
    tables_done.store(true, Relaxed);
    let (mut tables, mut src, mut flat_ahead, bodies, block_uses) = tables_r?;
    if let Some(b) = bodies {
        world.bodies = Some(b);
    }
    // (`CONCORDE_RECORDS_LATE`, `tables.rs`.)
    let records_late = std::env::var_os("CONCORDE_RECORDS_LATE").is_none_or(|v| v != "0");
    drop(span_w);
    sc.stage("tables (solver world, facts) [cpu]", ms(t));
    drop(span);
    for (k, v) in &tables.stats.ms {
        sc.stage_sub(k, *v);
    }

    // Which crates, which bodies (picked by the tables' thread).
    let (sw, tcx, (linked, defs)) = early.get().expect("the tables put the solver world");
    // In a world shared with the macro host, the bodies the host's check typed are taken from it: only the others are
    // prepared and checked here.
    let (own, hosts): (Vec<u32>, Vec<u32>);
    let (defs, host_defs): (&[u32], &[u32]) = match &from_host {
        Some(h) => {
            own = defs.iter().copied().filter(|d| !h.typed.contains_key(d)).collect();
            hosts = body_defs(&tables.facts, sw, linked).into_iter().filter(|d| h.typed.contains_key(d)).collect();
            (&own, &hosts)
        }
        None => (defs, &[]),
    };
    // The signature consts of the host's world (its defs) are the host's too.
    let host_n_real = from_host.as_ref().map_or(0, |h| h.n_real);
    let from_host_def = |d: u32| d < host_n_real;
    sc.crates = world.corpus.specs.iter().zip(linked).filter(|(_, l)| **l).map(|(s, _)| s.name.clone()).collect();

    // Parse, expand, flatten, resolve: one batch.
    let t = Instant::now();
    let span_prep = trace::span("bodies prep");
    // With the records in already: the records indexed by leaf and the block traits added on threads of their own
    // beside the preparation (neither needs what it makes).
    let beside = records_late && world.bodies.is_some();
    let flat = {
        let refs = WorldRefs {
            corpus: &world.corpus,
            resolved: &world.resolved,
            ctx: &world.ctx,
            bodies: world.bodies.as_ref(),
            merged_old: &world.merged_old,
        };
        let (br, old) = (world.bodies.as_ref().filter(|_| beside), &world.merged_old);
        match (br, flat_ahead.take()) {
            // Taken (and given the records but the block traits) beside the tables: the block traits now.
            (Some(b), Some((flat, true))) => {
                match block_uses {
                    Some(u) => tables.add_block_uses(&dump, sw, u),
                    None => tables.add_body_records(&dump, sw, Some(b)),
                }
                Ok(flat)
            }
            // Taken beside the tables: the block traits now, the records' leaf index beside them.
            (Some(b), Some((flat, false))) => std::thread::scope(|s| {
                let ix = s.spawn(move || concorde_check::prep::records::leaf_index(b, old));
                tables.add_body_records(&dump, sw, Some(b));
                src.leaf_rec = ix.join().expect("leaf index thread");
                Ok(flat)
            }),
            (Some(b), None) => std::thread::scope(|s| {
                let ix = s.spawn(move || concorde_check::prep::records::leaf_index(b, old));
                let flat = tables.add_body_records_beside(&dump, sw, b, || {
                    prepare_flat(&mut world.ex, &refs, &mut src, sw, defs, cfg.threads)
                });
                src.leaf_rec = ix.join().expect("leaf index thread");
                flat
            }),
            (None, Some((flat, _))) => Ok(flat),
            (None, None) => prepare_flat(&mut world.ex, &refs, &mut src, sw, defs, cfg.threads),
        }
    };
    if records_late && !beside {
        let span = trace::span("bodies prep: wait for every body's paths");
        if let Some(b) = world.body_paths()? {
            world.bodies = Some(b);
        }
        drop(span);
        // The records indexed by leaf on a thread of their own while this one adds the block traits.
        let (br, old) = (world.bodies.as_ref(), &world.merged_old);
        std::thread::scope(|s| {
            let ix = s.spawn(|| br.map(|b| concorde_check::prep::records::leaf_index(b, old)));
            tables.add_body_records(&dump, sw, br);
            if let Some(ix) = ix.join().expect("leaf index thread") {
                src.leaf_rec = ix;
            }
        });
    }
    if body_hash()
        && let Some(b) = &world.bodies
    {
        eprintln!("[hash] front: {}", concorde_front::digest::body_paths_line(b));
    }
    let refs = WorldRefs {
        corpus: &world.corpus,
        resolved: &world.resolved,
        ctx: &world.ctx,
        bodies: world.bodies.as_ref(),
        merged_old: &world.merged_old,
    };
    // The param env table (started above) runs beside.
    let mut on_gpu = check_on_gpu();
    let overlap = env_table && !on_gpu && env_mode != "first";
    let facts = &tables.facts;
    let mut t_check = None;
    // Anonymous consts of signatures (`[u8; size_of::<Self>()]`): prepared beside the check (they need the expander and
    // the facts only), checked into the check's interner, evaluated by lowering. With the CPU check, the check's import
    // thread checks them after its middle chunk's import, where it has time to spare (`SigBeside`); else after the
    // check.
    let mut sig = None;
    let beside = SigBeside::default();
    let mut ahead = Ahead::default();
    let mut pre_roots = None;
    let split_copy = host.is_some_and(|h| h.split && h.lowering);
    let mut ex_copy: Option<concorde_expand::driver::Expander> = None;
    let (batch, checked, env_ms) = {
        let mut batch = flat.and_then(|f| resolve_flat(f, &world.ex, &refs, &dump, &src, facts, sw, cfg.threads));
        drop(span_prep);
        let mut checked = None;
        // The bodies are prepared: the CPU check starts here, unless the table must go in first.
        if let Ok(b) = batch.as_mut()
            && (overlap || !env_table)
            && !on_gpu
        {
            let prep_ms = ms(t);
            let tc = Instant::now();
            let span = trace::span("type check");
            let bodies = std::mem::take(&mut b.bodies);
            if overlap {
                check_repeat_beside(facts, sw, tcx, &bodies, cfg.threads, &later);
            }
            let defs: Vec<u32> = bodies.iter().map(|b| b.def).collect();
            let fails: Vec<u32> = b.fails.iter().map(|x| x.0).collect();
            // The check (with its import) runs on a thread of its own: the signature consts' preparation, which uses
            // the GPU, stays on this thread with the Metal context.
            let (later, inputs, threads) = (overlap.then_some(&*later), AdtInputs(&dump, sw), cfg.threads);
            let after =
                |tcx: &mut concorde_ty::solve_cpu::Tcx, envs, next: &mut u32| beside.check(facts, sw, envs, tcx, next);
            let after: &AfterImport<'_> = &after;
            let (tr, adts) = std::thread::scope(|scope| {
                let h = scope.spawn(move || check_cpu(facts, inputs, tcx, bodies, threads, later, Some(after)));
                // (The import thread waits for the bodies: they are handed over however the preparation ends.)
                let give = SigGive(&beside);
                let span = trace::span("signature consts: prepare (beside the check)");
                let prepared = prepare_sig_consts(&mut world.ex, &refs, &dump, &mut src, facts, sw, &from_host_def);
                drop(span);
                sig = Some(prepared.map(|b| give.hand(b)));
                ahead = Ahead::make(&world.ctx, cfg.threads);
                // Lowering's roots, while this thread waits for the check (the same solver world and interner types).
                let _sp = trace::span("lowering's roots (beside the check)");
                pre_roots = Some(roots_of(&defs, host_defs, &fails, sw, tcx, dump.l.abits.as_slice()));
                drop(_sp);
                // The macro host of a shared world: the copy of the expander its lowering of everything reads beside the
                // program's front (`Handoff::split`), made while the check runs (nothing changes the expander after the
                // signature consts' preparation).
                if split_copy {
                    let _sp =
                        trace::span("the expander copied, for the host's lowering of everything (beside the check)");
                    ex_copy = Some(world.ex.reading_copy());
                }
                h.join().expect("type check thread")
            });
            drop(span);
            t_check = Some((prep_ms, ms(tc)));
            checked = Some((tr, adts, defs));
        }
        let _sp = trace::span("back: join the param envs");
        let env_ms = env_thread.map(|h| h.join().expect("param env thread"));
        (batch, checked, env_ms)
    };
    // The env thread is done: the solver world and the interner come back.
    let (sworld, tcx, _) = Arc::into_inner(early).and_then(|e| e.into_inner()).expect("the solver world");
    let mut p = tables.with(Some((sworld, tcx)));
    let mut batch = batch?;
    let later = Arc::into_inner(later).expect("the env table");
    let (env_tcx, mut env_tab) = match later.into_inner().flatten() {
        Some((t, e)) => (Some(t), Some(e)),
        None => (None, None),
    };
    // Without the overlap (the GPU check, `CONCORDE_ENV_TABLE=first`), the table goes in before the check.
    if checked.is_none()
        && let Some(t) = env_tcx
    {
        p.tcx = t;
    }
    if let Some(pre) = &src.pre {
        let (taken, missed) = (pre.taken.load(Relaxed), pre.missed.load(Relaxed));
        sc.notes.push(format!("bodies flattened ahead: {taken} taken, {missed} flattened during preparation"));
    }
    let prep_ms = t_check.map_or_else(|| ms(t), |x| x.0);
    sc.stage("bodies: parse+expand, flatten, resolve", prep_ms);
    if let Some(env_ms) = env_ms {
        let how = if checked.is_some() && overlap { "overlapped with preparation and the check" } else { "overlapped" };
        sc.stage_sub(&format!("param envs of all defs, {how} [cpu, threads]"), env_ms);
    }
    for (k, v) in &batch.ms {
        sc.stage_sub(k, *v);
    }
    if batch.parse_gpu_ms > 0.0 {
        sc.notes.push(format!("body parse: {:.1} ms of GPU time", batch.parse_gpu_ms));
    }
    sc.take_batch(&batch);
    let span_roots = trace::span("back: the roots");
    sc.prepared = match &checked {
        Some((_, _, defs)) => defs.len(),
        None => batch.bodies.len(),
    };
    let (body_kind, roots) = match pre_roots {
        Some(r) => r,
        None => {
            let defs: Vec<u32> = match &checked {
                Some((_, _, defs)) => defs.clone(),
                None => batch.bodies.iter().map(|b| b.def).collect(),
            };
            let fails: Vec<u32> = batch.fails.iter().map(|x| x.0).collect();
            roots_of(&defs, host_defs, &fails, &p.sworld, &p.tcx, dump.l.abits.as_slice())
        }
    };
    sc.with_body_consts = body_kind.iter().filter(|x| x.1).count();
    for &(_, why) in &batch.fails {
        let stage = if why.starts_with("parse") { 0 } else { 1 };
        sc.fail(stage, why.to_string());
    }
    drop(span_roots);
    sc.roots = roots.len();
    sc.roots_consts = roots.iter().filter(|&&d| is_const(&p.sworld, d)).count();

    // Type check: one parallel batch over every prepared body (done above, beside the env table, unless the GPU check
    // or `CONCORDE_ENV_TABLE=first` asked for the table first).
    let (tr, shared, adts, check_ms) = match checked {
        Some(((tr, shared, new), adts, _)) => {
            // The interner the workers read is replaced by the one the chunks were imported into (which holds the env
            // table's types); freeing it is left to a thread of its own.
            let old = std::mem::replace(&mut p.tcx, new);
            std::thread::spawn(move || drop(old));
            (tr, shared, adts, t_check.map_or(0.0, |x| x.1))
        }
        None => {
            let t = Instant::now();
            let span = trace::span("type check");
            if let Some(et) = env_tab.take() {
                let st = concorde_check::gpu::env::install(&mut p.sworld, et);
                sc.notes.push(format!("param envs: {} for {} defs, {} clauses", st.envs, st.defs, st.clauses));
            }
            let mut bodies = std::mem::take(&mut batch.bodies);
            let mut out = None;
            if on_gpu {
                // With `CONCORDE_CHECK_GPU=1` the item rules of every round run on the GPU
                // (`concorde_check::gpu::lockstep`). If the GPU cannot be set up, the CPU checks everything.
                let (r, b) = check_gpu(&p.facts, &p.sworld, &mut p.tcx, bodies, cfg.threads, sc);
                on_gpu = r.is_some();
                (out, bodies) = (r, b);
            }
            let (tr, shared, adts) = match out {
                Some(mut tr) => {
                    let t_adt = Instant::now();
                    let shared = Shared::of(std::mem::take(&mut tr.typed), cfg.threads);
                    (tr, shared, (AdtInputs(&dump, &p.sworld).build(), ms(t_adt)))
                }
                None => {
                    check_repeat(&p.facts, &p.sworld, &p.tcx, &bodies, cfg.threads);
                    concorde_check::gpu2::dump::maybe_write(
                        &p.facts,
                        &p.sworld,
                        &p.tcx,
                        &bodies,
                        cfg.threads,
                        crate::check::wave_sizes(),
                    );
                    let ((tr, shared, new), adts) =
                        check_cpu(&p.facts, AdtInputs(&dump, &p.sworld), &p.tcx, bodies, cfg.threads, None, None);
                    let old = std::mem::replace(&mut p.tcx, new);
                    std::thread::spawn(move || drop(old));
                    (tr, shared, adts)
                }
            };
            drop(span);
            (tr, shared, adts, ms(t))
        }
    };
    // The table of the overlapped check goes in now (the check's interner already holds its types).
    if let Some(et) = env_tab.take() {
        let _sp = trace::span("back: install the param envs");
        let st = concorde_check::gpu::env::install(&mut p.sworld, et);
        sc.notes.push(format!("param envs: {} for {} defs, {} clauses", st.envs, st.defs, st.clauses));
    }
    let mode = if on_gpu { "gpu+cpu" } else { "cpu" };
    sc.stage(&format!("type check (T4) [{mode}, {} threads]", cfg.threads), check_ms);
    sc.stage_sub("check + export deltas [cpu, threads]", tr.check_ms);
    sc.stage_sub("import types, chunk by chunk beside the workers [cpu, 1 thread]", tr.import_ms);
    sc.stage_sub("finish results (rewrite, bodies in, Arcs), chunk by chunk beside [cpu, summed]", tr.fix_ms);
    sc.stage_sub("lowering's ADT table, overlapped [cpu, 1 thread]", adts.1);
    sc.notes.push(format!(
        "check: {} chunks, solver copies {:.1} ms summed, {} new types/list words imported, {} solver panics, rounds max {}",
        tr.chunks, tr.setup_ms, tr.new_types, tr.panics, tr.stats.rounds_total
    ));
    sc.checked = shared.ordered.len();
    tr.verdicts.iter().for_each(|v| sc.verdict(v));
    if std::env::var_os("CONCORDE_FAIL_LIST").is_some() {
        let v: Vec<String> = (shared.ordered.iter().zip(&tr.verdicts))
            .filter(|(_, v)| !matches!(v, Verdict::Clean))
            .map(|(tb, v)| format!("check\t{}\t{v:?}", p.facts.paths.get(tb.def as usize).map_or("", |s| s.as_str())))
            .collect();
        crate::score::fail_list(&v, true);
    }
    // The macro host's world (`keep`): its verdicts, for the program's scoreboard.
    let verdicts: concorde_ty::solve_cpu::tcx::FxMap<u32, Verdict> = match keep {
        true => shared.ordered.iter().zip(&tr.verdicts).map(|(tb, v)| (tb.def, v.clone())).collect(),
        false => Default::default(),
    };
    let Shared { ordered, by_def, mut closures } = shared;
    // The program of a shared world: the host's typed bodies of the crates it links, into this world's interner.
    let (host_sig, host_lowered, host_bodies) = match from_host {
        Some(h) => {
            let n_real = dump.defs.len() as u32;
            crate::pm::share::take_into(h, &mut p.tcx, &p.sworld, n_real, host_defs, &mut closures, sc)?
        }
        None => (vec![], None, None),
    };
    let sig_done = beside.take();
    fingerprint("type check", &p.tcx, &p.sworld, ordered.iter().map(|tb| &**tb));
    if let Ok(pat) = std::env::var("CONCORDE_SHOW") {
        show(&p.facts, &p.tcx, ordered.iter().map(|tb| &**tb), &tr.verdicts, &pat);
    }
    // Type errors: the user crate's fail the build (docs/TYPES.md, rules 240-259), the std graph's are the stubs and the
    // scoreboard's counts above.
    {
        let all = std::env::var_os("CONCORDE_TYPE_ERRORS").is_some();
        let mut user_found = vec![];
        let mut listed = vec![];
        for &(d, why) in &batch.fails {
            let k = p.facts.krate.get(d as usize).copied().unwrap_or(u32::MAX);
            if k == user || own_libs.contains(&k) || all {
                let msg = format!("body not prepared: {why}");
                let e = crate::errors::Found { def: d, kind: 0, msg, at: None, node: u32::MAX, node_kind: "-" };
                if k == user || own_libs.contains(&k) {
                    user_found.push(e.clone());
                }
                listed.push((k, e));
            }
        }
        // The libraries compiled from source are checked here, in the program's build (their own `concorde rustc`
        // compiles nothing): their errors fail the build as the user crate's do.
        let own = |k: u32| k == user || own_libs.contains(&k);
        for (tb, v) in ordered.iter().zip(&tr.verdicts) {
            // (A clean body may still carry lenient errors, recorded only for the list.)
            if *v == Verdict::Clean && (!all || tb.errors.is_empty()) {
                continue;
            }
            let k = p.facts.krate.get(tb.def as usize).copied().unwrap_or(u32::MAX);
            if own(k) || all {
                for e in crate::errors::of_body(&world.ex, tb, v, &cfg.file) {
                    if own(k) && e.kind & concorde_check::errors::ek::LENIENT == 0 {
                        user_found.push(e.clone());
                    }
                    listed.push((k, e));
                }
            }
        }
        let at = |n: u32| crate::errors::arena_place(&world.ex, &world.merged_old, n, &cfg.file);
        for &k in std::iter::once(&user).chain(&own_libs) {
            for e in crate::errors::of_headers(&p.sworld, &p.tcx, &p.facts, k, &at) {
                if e.kind & concorde_check::errors::ek::LENIENT == 0 {
                    user_found.push(e.clone());
                }
                listed.push((k, e));
            }
        }
        if all {
            let names: Vec<String> = world.corpus.specs.iter().map(|s| s.name.clone()).collect();
            crate::errors::list(&listed, &p.facts, &names);
        }
        if !user_found.is_empty() {
            if !cfg.keep_going {
                return Err(crate::errors::report(&user_found, &p.facts));
            }
            sc.notes.push(format!("{} type errors in the user crate (stubbed: --keep-going)", user_found.len()));
        }
    }
    std::thread::spawn(move || drop(ordered));
    // The session takes the check's results as the check left them (in `Arc`s, by def); the signature consts were
    // prepared beside the check (else they are here) and are checked now, into the interner after the chunks' types.
    let t = Instant::now();
    let span_sess = trace::span("back: the session");
    let mut sess = Session::new(&p.facts, &p.sworld);
    sess.fill_shared(by_def, closures);
    sess.lazy = host_bodies;
    sess.put_sig_consts(host_sig);
    let sig = match sig {
        Some(s) => s,
        None => {
            let _span = trace::span("signature consts: prepare");
            prepare_sig_consts(&mut world.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &from_host_def)
        }
    }?;
    drop(span_sess);
    let span = trace::span("signature consts: check");
    // Checked during the check (`SigBeside`), else here.
    let sig = match sig_done {
        Some(done) => {
            sess.put_sig_consts(done);
            vec![]
        }
        // (The bodies the import thread did not take, if it had them.)
        None if sig.is_empty() => beside.left().unwrap_or_default(),
        None => sig,
    };
    let n_sig = sig.len() + sess.sig_consts.len();
    sess.check_sig_consts(&mut p.tcx, sig);
    fingerprint("signature consts", &p.tcx, &p.sworld, std::iter::empty());
    sc.stage(&format!("session, signature consts' check ({n_sig}; prepared beside the check) [cpu]"), ms(t));
    drop(span);

    // The front's type stage and the body paths left about 240 MB of Metal scratch buffers in the context's pool, idle
    // since the signature consts' preparation (the last GPU work before code generation; a later GPU stage would make
    // its own): released on a thread of its own while lowering runs, rather than by the kernel's teardown at exit
    // (docs/SPEED.md, "Exit"). `CONCORDE_FREE_WORLD=0` leaves them to the exit with the world.
    if free_world() {
        let scratch = world.ctx.take_scratch();
        std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            let _s = trace::span("free the GPU scratch");
            drop(scratch);
        });
    }
    let t = Instant::now();
    // The program of a shared world starts from the macro host's lowering: its module (`concorde_lower::prior`).
    let (m, prior) = match host_lowered {
        Some((prior, m)) => (m, Some(prior)),
        None => match ahead.module.take() {
            Some(m) => (m, None),
            None => (ModuleBuf::new(&world.ctx, LOWER_CAPS)?, None),
        },
    };
    sc.stage("module alloc", ms(t));
    let t = Instant::now();
    let prov = Provider { ex: &world.ex, refs, dump: &dump, src: &src };
    let shards = lower_shards();
    // The macro host of a shared world: what the program's check takes. Its interner is the one its lowering keeps
    // (which extends the check's: `Stats::prior`), unless the lowering runs on this thread (it keeps none).
    let typed_out = keep.then(|| {
        // (Also when the program does not start from the host's lowering: the split leaves it out, `Handoff::lowering`.)
        let tcx = (shards <= 1 || host.is_some_and(|h| !h.lowering)).then_some(&p.tcx);
        HostTyped::of(tcx, &p.sworld, &sess, verdicts, dump.defs.len() as u32)
    });
    // (`CONCORDE_PM_SHARE_CHECK=1`: whether the host's lowering's interner extends its check's.)
    let check_copy = (keep && std::env::var_os("CONCORDE_PM_SHARE_CHECK").is_some()).then(|| p.tcx.clone());
    // The macro host of a shared world, its lowering in two parts (`Handoff::split`): what its `main` reaches, which
    // its executable is made from and started with (the program's front then goes on); then, beside the program's
    // front, everything else on top of it, for the program's lowering to start from.
    let flat_off = concorde_lower::flat::Mode::from_env() == concorde_lower::flat::Mode::Off;
    if let Some(ho) = host.filter(|ho| ho.split && shards > 1 && flat_off) {
        let mut typed = typed_out;
        let (pending_tx, pending_rx) = std::sync::mpsc::channel();
        if let Some(t) = typed.as_mut().filter(|_| ho.lowering) {
            t.pending = Some(pending_rx);
        }
        let env_a = concorde_lower::Env {
            facts: &p.facts,
            sworld: &p.sworld,
            dump: &dump,
            tcx: p.tcx,
            user_krate: user,
            libs: lib_krates.clone(),
            user_file: cfg.file.clone(),
            panic_abort: cfg.panic_abort,
            overflow_checks: cfg.overflow_checks,
            ctx: Some(&world.ctx),
            adts: Some(adts.0.clone()),
            prior: None,
            ahead: ahead.lower.take(),
        };
        let lo_a = concorde_lower::Opts {
            roots: vec![],
            keep_going: cfg.keep_going,
            shards,
            threads: cfg.threads,
            import_check: Some(crate::codegen::missing_of),
            keep: ho.lowering,
        };
        // The expander goes back to the program's front: the second part reads a copy of it (made beside the check, or
        // here beside the first part).
        let span = trace::span("lower (what the macro host's main reaches)");
        let (ra, ex_copy) = std::thread::scope(|s| {
            let ex = &world.ex;
            let copy = (ho.lowering && ex_copy.is_none()).then(|| {
                s.spawn(move || {
                    let _s = trace::span("the expander copied, for the host's lowering of everything");
                    ex.reading_copy()
                })
            });
            let r = concorde_lower::lower_all(env_a, sess.share(), prov, m, &lo_a);
            (r, copy.map(|h| h.join().expect("expander copy thread")).or(ex_copy))
        });
        drop(span);
        let (mut ma, mut lsa) = ra?;
        sc.stage("lower (what main reaches; the rest beside the program's front) [cpu, shards]", ms(t));
        sc.funcs = ma.n_funcs;
        sc.ops = ma.n_ops;
        sc.blocks = ma.n_blocks;
        let missing = lsa.missing_imports.take();
        let prior_a = lsa.prior.take();
        if let (Some(c), Some(pr)) = (&check_copy, &prior_a) {
            prior_extends(c, &pr.tcx);
        }
        // What code generation changes in the module is undone after it: the second part starts from it.
        let mut undo = prior_a.as_ref().map(|_| crate::codegen::Undo::default());
        let paths = &p.facts.paths;
        crate::generate::codegen(cfg, sc, cr, &mut ma, &lsa, paths, vec![], missing, &mut world.ctx, undo.as_mut())?;
        crate::codegen::join_unlinks();
        std::mem::forget(lsa);
        if let Some(u) = undo {
            u.apply(&mut ma);
        }
        // The program's front goes on with the context, the loader's output and the expander.
        if !ho.send(Ok(Handed { back: (world.ctx, world.ld, world.ex), typed })) {
            return Err("proc-macro host: its back end handed over twice".into());
        }
        // Everything else, on top of the first part and on a context of its own (its modules' buffers; the GPU is not
        // used), for the program's lowering to start from (`HostTyped::pending`).
        if let (Some(ex), Some(prior_a)) = (ex_copy, prior_a) {
            let t = Instant::now();
            // Half the shards: the program's front runs beside (its proc macros, the host's process and the splice
            // need cores; with as many shards as the first part the front lost more than this part gained:
            // docs/SPEED.md, "The macro host's lowering in two parts"). `CONCORDE_PM_REST_SHARDS` sets them.
            let shards =
                std::env::var("CONCORDE_PM_REST_SHARDS").ok().and_then(|v| v.parse().ok()).unwrap_or(shards / 2).max(2);
            let span = trace::span("lower (the macro host's, the rest: for the program's)");
            let r = (|| {
                let ctx = concorde_gpu::MetalContext::empty()?;
                let refs = WorldRefs {
                    corpus: &world.corpus,
                    resolved: &world.resolved,
                    ctx: &ctx,
                    bodies: world.bodies.as_ref(),
                    merged_old: &world.merged_old,
                };
                let prov = Provider { ex: &ex, refs, dump: &dump, src: &src };
                let tcx = prior_a.tcx.clone();
                let env = concorde_lower::Env {
                    facts: &p.facts,
                    sworld: &p.sworld,
                    dump: &dump,
                    tcx,
                    user_krate: user,
                    libs: lib_krates.clone(),
                    user_file: cfg.file.clone(),
                    panic_abort: cfg.panic_abort,
                    overflow_checks: cfg.overflow_checks,
                    ctx: Some(&ctx),
                    adts: Some(adts.0),
                    prior: Some(concorde_lower::prior::OnPrior::same_world(*prior_a)),
                    ahead: None,
                };
                let lo = concorde_lower::Opts {
                    roots,
                    keep_going: cfg.keep_going,
                    shards,
                    threads: cfg.threads,
                    import_check: None,
                    keep: true,
                };
                let (m, mut ls) = concorde_lower::lower_all(env, sess, prov, ma, &lo)?;
                let prior = ls.prior.take().ok_or("proc-macro host: its lowering kept nothing")?;
                if ls.prior_funcs == 0 {
                    return Err("proc-macro host: its lowering of the rest did not start from the first part".into());
                }
                std::mem::forget((ls, ctx));
                Ok((prior, m))
            })();
            drop(span);
            sc.notes.push(format!("lowering of the rest, beside the program's front: {:.1} ms", ms(t)));
            let _ = pending_tx.send(r.map(|(prior, m)| HostLowered(prior, m)));
            std::mem::forget(ex);
        }
        std::mem::forget(dump);
        return Ok(BackOut { user_files, keep: None, typed: None });
    }
    let env = concorde_lower::Env {
        facts: &p.facts,
        sworld: &p.sworld,
        dump: &dump,
        tcx: p.tcx,
        user_krate: user,
        libs: lib_krates.clone(),
        user_file: cfg.file.clone(),
        panic_abort: cfg.panic_abort,
        overflow_checks: cfg.overflow_checks,
        ctx: Some(&world.ctx),
        adts: Some(adts.0),
        prior,
        ahead: ahead.lower.take(),
    };
    let root_const: Vec<bool> = roots.iter().map(|&d| is_const(&p.sworld, d)).collect();
    let lo = concorde_lower::Opts {
        roots,
        keep_going: cfg.keep_going,
        shards,
        threads: cfg.threads,
        import_check: Some(crate::codegen::missing_of),
        keep,
    };
    crate::repeat::lower_repeat(&env, &sess, prov, &world.ctx, &lo);
    let span = trace::span("lower");
    let (m, mut ls) = concorde_lower::lower_all(env, sess, prov, m, &lo)?;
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
    if let (Some(c), Some(pr)) = (&check_copy, &ls.prior) {
        prior_extends(c, &pr.tcx);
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
    if ls.flat.0 > 0 {
        let (f, o, mode) = ls.flat;
        sc.notes.push(format!("lowering: flat path ({mode}) lowered {f} functions, {o} ops"));
    }
    sc.funcs = m.n_funcs;
    sc.ops = m.n_ops;
    sc.blocks = m.n_blocks;
    sc.code_bound_words = m.bound_words;
    if cfg.dump_ir {
        eprintln!("ops {} funcs {} blocks {}", m.n_ops, m.n_funcs, m.n_blocks);
    }

    // Nothing reads the front's world after lowering (codegen needs none of it; the dump borrowed it): it is freed on
    // a thread of its own while codegen runs, all but the Metal context, so that the kernel's teardown at exit has
    // about 1 GB less to walk (docs/SPEED.md, "Exit"). `CONCORDE_FREE_WORLD=0` leaves it to the exit.
    std::mem::forget(dump);
    generate(cfg, sc, cr, world, m, ls, (p.facts, p.sworld), root_const, missing, keep, typed_out, user_files)
}

/// The defs with a body to lower (`defs` checked, `host_defs` the macro host's, `fails` those that failed before the
/// check), each with whether it is a const, and of them the lowering roots in def order: the non-generic bodies
/// (failed ones too: they become counted stubs) but `#[rustc_comptime]` fns, which run only in const evaluation (rustc
/// emits no code for them: their intrinsics have none), and neither do we. `abits`: the attribute bits by node.
#[allow(clippy::type_complexity)]
fn roots_of(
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
    let mut roots: Vec<u32> =
        body_kind.iter().map(|x| x.0).filter(|&d| non_generic(sw, tcx, d) && !comptime(d)).collect();
    roots.sort_unstable();
    (body_kind, roots)
}
