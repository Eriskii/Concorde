//! Everything after the front: the tables, the bodies' preparation, the type check (or, in a world shared with the
//! macro host, the host's typed bodies taken), the session, lowering; then `generate.rs`.

use crate::bodies::{body_defs, is_const, linked_crates, non_generic};
use crate::check::*;
use crate::devaids::*;
use crate::generate::{Lowered, generate};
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
/// The host lowers in two parts: what its `main` reaches first, its executable made from that and handed over; then,
/// when the program's lowering starts from the host's (`lowering`), everything beside the program's front.
pub(crate) struct Handoff {
    tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<Result<Handed, String>>>>,
    /// The program's lowering starts from the host's (else the second part is left out).
    pub lowering: bool,
}

impl Handoff {
    pub(crate) fn new(tx: std::sync::mpsc::Sender<Result<Handed, String>>, lowering: bool) -> Handoff {
        Handoff { tx: std::sync::Mutex::new(Some(tx)), lowering }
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
    let lib_krates = lib_krates(cfg, cr, user, &lib_ids);
    // Libraries outside Cargo's registry fail the build on type errors like the user crate; registry crates are
    // counted like std (docs/TYPES.md, rule 514).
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
    // Elaborate param envs (`concorde_check::gpu::env`) beside the tables, body prep, and type check; run at utility
    // QoS until the tables finish so the tables' serial tail keeps full cores.
    let tables_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let env_thread = {
        let (early, later, threads, tables_done) = (early.clone(), later.clone(), cfg.threads, tables_done.clone());
        std::thread::spawn(move || env_table(&early, &later, threads, &tables_done))
    };
    let specs = &world.corpus.specs;
    // In a world shared with the macro host, the bodies the host's check typed are taken from it: only the others are
    // prepared and checked here, and get param envs.
    let host_typed = from_host.as_ref().map(|h| &*h.typed);
    let pick = |f: &concorde_check::facts::Facts, sw: &concorde_ty::solve_cpu::World| {
        let linked = linked_crates(specs, f, sw, user, &lib_ids, cfg.test.is_some());
        let mut defs = body_defs(f, sw, &linked);
        if let Some(h) = host_typed {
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
    drop(span_w);
    sc.stage("tables (solver world, facts) [cpu]", ms(t));
    drop(span);
    for (k, v) in &tables.stats.ms {
        sc.stage_sub(k, *v);
    }

    // Which crates, which bodies (picked by the tables' thread).
    let (sw, tcx, (linked, defs)) = early.get().expect("the tables put the solver world");
    // In a world shared with the macro host, the bodies the host's check typed are taken from it (`pick` left them
    // out of `defs`): only the others are prepared and checked here.
    let host_defs: Vec<u32> = match &from_host {
        Some(h) => body_defs(&tables.facts, sw, linked).into_iter().filter(|d| h.typed.contains_key(d)).collect(),
        None => vec![],
    };
    let (defs, host_defs) = (defs.as_slice(), host_defs.as_slice());
    // The signature consts of the host's world (its defs) are the host's too.
    let host_n_real = from_host.as_ref().map_or(0, |h| h.n_real);
    let from_host_def = |d: u32| d < host_n_real;
    sc.crates = world.corpus.specs.iter().zip(linked).filter(|(_, l)| **l).map(|(s, _)| s.name.clone()).collect();

    // Parse, expand, flatten, resolve: one batch.
    let t = Instant::now();
    let span_prep = trace::span("bodies prep");
    // With the records in already: the records indexed by leaf and the block traits added on threads of their own
    // beside the preparation (neither needs what it makes).
    let beside = world.bodies.is_some();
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
    if !beside {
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
    let facts = &tables.facts;
    // Anonymous consts of signatures (`[u8; size_of::<Self>()]`): prepared beside the check and handed to the check's
    // import thread (`SigBeside`).
    let mut sig = None;
    let beside = SigBeside::default();
    let mut ahead = Ahead::default();
    let mut pre_roots = None;
    let split_copy = host.is_some_and(|h| h.lowering);
    let mut ex_copy: Option<concorde_expand::driver::Expander> = None;
    let (batch, checked, env_ms) = {
        let mut batch = flat.and_then(|f| resolve_flat(f, &world.ex, &refs, &dump, &src, facts, sw, cfg.threads));
        drop(span_prep);
        let checked = batch.as_mut().ok().map(|b| {
            let prep_ms = ms(t);
            let tc = Instant::now();
            let span = trace::span("type check");
            let bodies = std::mem::take(&mut b.bodies);
            check_repeat_beside(facts, sw, tcx, &bodies, cfg.threads, &later);
            let defs: Vec<u32> = bodies.iter().map(|b| b.def).collect();
            let fails: Vec<u32> = b.fails.iter().map(|x| x.0).collect();
            // Run the check on a scoped thread so signature const prep (which uses the GPU) stays on the driver thread.
            let (later, inputs, threads) = (Some(&*later), AdtInputs(&dump, sw), cfg.threads);
            let after =
                |tcx: &mut concorde_ty::solve_cpu::Tcx, envs, next: &mut u32| beside.check(facts, sw, envs, tcx, next);
            let after: &AfterImport<'_> = &after;
            let (tr, adts) = std::thread::scope(|scope| {
                let h = scope.spawn(move || check_cpu(facts, inputs, tcx, bodies, threads, later, Some(after)));
                let give = SigGive(&beside);
                let span = trace::span("signature consts: prepare (beside the check)");
                let prepared = prepare_sig_consts(&mut world.ex, &refs, &dump, &mut src, facts, sw, &from_host_def);
                drop(span);
                sig = Some(prepared.map(|b| give.hand(b)));
                ahead = Ahead::make(&world.ctx, cfg.threads);
                let _sp = trace::span("lowering's roots (beside the check)");
                pre_roots = Some(roots_of(&defs, host_defs, &fails, sw, tcx, dump.l.abits.as_slice()));
                drop(_sp);
                if split_copy {
                    let _sp = trace::span("copy expander for host lowering (beside the check)");
                    ex_copy = Some(world.ex.reading_copy());
                }
                h.join().expect("type check thread")
            });
            drop(span);
            (tr, adts, defs.len(), prep_ms, ms(tc))
        });
        let _sp = trace::span("back: join the param envs");
        let env_ms = env_thread.join().expect("param env thread");
        (batch, checked, env_ms)
    };
    let (sworld, tcx, _) = Arc::into_inner(early).and_then(|e| e.into_inner()).expect("the solver world");
    let mut p = tables.with(Some((sworld, tcx)));
    let batch = batch?;
    let (((tr, shared, new_tcx), adts, prepared, prep_ms, check_ms), (body_kind, roots), sig) =
        (checked.unwrap(), pre_roots.unwrap(), sig.unwrap());
    p.tcx = new_tcx;
    if let Some(pre) = &src.pre {
        let (taken, missed) = (pre.taken.load(Relaxed), pre.missed.load(Relaxed));
        sc.notes.push(format!("bodies flattened ahead: {taken} taken, {missed} flattened during preparation"));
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
    sc.with_body_consts = body_kind.iter().filter(|x| x.1).count();
    for &(_, why) in &batch.fails {
        let stage = if why.starts_with("parse") { 0 } else { 1 };
        sc.fail(stage, why.to_string());
    }
    sc.roots = roots.len();
    sc.roots_consts = roots.iter().filter(|&&d| is_const(&p.sworld, d)).count();

    let later = Arc::into_inner(later).expect("the env table");
    if let Some((_, et)) = later.into_inner().flatten() {
        let _sp = trace::span("back: install the param envs");
        let st = concorde_check::gpu::env::install(&mut p.sworld, et);
        sc.notes.push(format!("param envs: {} for {} defs, {} clauses", st.envs, st.defs, st.clauses));
    }
    sc.stage(&format!("type check (T4) [cpu, {} threads]", cfg.threads), check_ms);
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
    let taken = match from_host {
        Some(h) => {
            let n_real = dump.defs.len() as u32;
            crate::pm::share::take_into(h, &mut p.tcx, &p.sworld, n_real, host_defs, &mut closures, sc)?
        }
        None => Default::default(),
    };
    let sig_done = beside.take();
    fingerprint("type check", &p.tcx, &p.sworld, ordered.iter().map(|tb| &**tb));
    if let Ok(pat) = std::env::var("CONCORDE_SHOW") {
        show(&p.facts, &p.tcx, ordered.iter().map(|tb| &**tb), &tr.verdicts, &pat);
    }
    // Type errors: those of the user crate and of its own libraries fail the build (docs/TYPES.md, rules 240-259), the
    // std graph's are the stubs and the scoreboard's counts above.
    let places = crate::errors::Places { ex: &world.ex, merged_old: &world.merged_old, user_file: &cfg.file };
    let own: Vec<u32> = std::iter::once(user).chain(own_libs).collect();
    let typed = ordered.iter().map(|tb| &**tb).zip(&tr.verdicts);
    let names = || world.corpus.specs.iter().map(|s| s.name.clone()).collect();
    let failing = crate::errors::of_build(&places, &p.facts, &p.sworld, &p.tcx, &batch.fails, typed, &own, names);
    if !failing.is_empty() {
        if !cfg.keep_going {
            return Err(crate::errors::report(&failing, &p.facts));
        }
        sc.notes.push(format!("{} type errors in the user crate (stubbed: --keep-going)", failing.len()));
    }
    drop(ordered);
    let t = Instant::now();
    let span_sess = trace::span("back: the session");
    let mut sess = Session::new(&p.facts, &p.sworld);
    sess.fill_shared(by_def, closures);
    sess.lazy = taken.lazy;
    sess.put_sig_consts(taken.sig_consts);
    let sig = sig?;
    drop(span_sess);
    let span = trace::span("signature consts: check");
    // Checked during the check (`SigBeside`), else here.
    let sig = match sig_done {
        Some(done) => {
            sess.put_sig_consts(done);
            vec![]
        }
        None if sig.is_empty() => beside.left().unwrap_or_default(),
        None => sig,
    };
    let n_sig = sig.len() + sess.sig_consts.len();
    sess.check_sig_consts(&mut p.tcx, sig);
    fingerprint("signature consts", &p.tcx, &p.sworld, std::iter::empty());
    sc.stage(&format!("session, signature consts' check ({n_sig}; prepared beside the check) [cpu]"), ms(t));
    drop(span);

    drop(world.ctx.take_scratch());
    let t = Instant::now();
    // The program of a shared world starts from the macro host's lowering: its module (`concorde_lower::prior`).
    let (m, prior) = match taken.lowered {
        Some((prior, m)) => (m, Some(prior)),
        None => match ahead.module.take() {
            Some(m) => (m, None),
            None => (ModuleBuf::new(&world.ctx, LOWER_CAPS)?, None),
        },
    };
    sc.stage("module alloc", ms(t));
    let t = Instant::now();
    let prov = Provider { ex: &world.ex, refs, dump: &dump, src: &src };
    let shards = LOWER_SHARDS;
    let lw = Lowering { cfg, facts: &p.facts, sworld: &p.sworld, dump: &dump, user, libs: lib_krates };
    let typed_out = keep.then(|| {
        let tcx = (shards <= 1 || host.is_some_and(|h| !h.lowering)).then_some(&p.tcx);
        HostTyped::of(tcx, &p.sworld, &sess, verdicts, dump.defs.len() as u32)
    });
    // The macro host of a shared world lowers in two parts (`Handoff`): first what its `main` reaches (its executable
    // is made and handed over so the program's front resumes), then everything else beside the program's front.
    if let Some(ho) = host.filter(|_| shards > 1) {
        let mut typed = typed_out;
        let (pending_tx, pending_rx) = std::sync::mpsc::channel();
        if let Some(t) = typed.as_mut().filter(|_| ho.lowering) {
            t.pending = Some(pending_rx);
        }
        let env_a = lw.env(p.tcx, &world.ctx, adts.0.clone(), None, ahead.lower.take());
        let lo_a = lw.opts(vec![], shards, ho.lowering);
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
        let (ma, mut lsa) = ra?;
        sc.stage("lower (what main reaches; the rest beside the program's front) [cpu, shards]", ms(t));
        sc.funcs = ma.n_funcs;
        sc.ops = ma.n_ops;
        sc.blocks = ma.n_blocks;
        let missing = lsa.missing_imports.take();
        let prior_a = lsa.prior.take();
        let mut undo = prior_a.as_ref().map(|_| crate::codegen::Undo::default());
        let mut a = Lowered { m: ma, ls: lsa, root_const: vec![], missing };
        crate::generate::codegen(cfg, sc, cr, &mut a, &p.facts.paths, &mut world.ctx, undo.as_mut())?;
        crate::codegen::join_unlinks();
        let Lowered { m: mut ma, .. } = a;
        if let Some(u) = undo {
            u.apply(&mut ma);
        }
        if !ho.send(Ok(Handed { back: (world.ctx, world.ld, world.ex), typed })) {
            return Err("proc-macro host: its back end handed over twice".into());
        }
        if let (Some(ex), Some(prior_a)) = (ex_copy, prior_a) {
            let t = Instant::now();
            let shards = (shards / 2).max(2);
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
                let prior = Some(concorde_lower::prior::OnPrior::same_world(*prior_a));
                let env = lw.env(tcx, &ctx, adts.0, prior, None);
                let lo = concorde_lower::Opts { import_check: None, ..lw.opts(roots, shards, true) };
                let (m, mut ls) = concorde_lower::lower_all(env, sess, prov, ma, &lo)?;
                let prior = ls.prior.take().ok_or("proc-macro host: its lowering kept nothing")?;
                if ls.prior_funcs == 0 {
                    return Err("proc-macro host: its lowering of the rest did not start from the first part".into());
                }
                Ok((prior, m))
            })();
            drop(span);
            sc.notes.push(format!("lowering of the rest, beside the program's front: {:.1} ms", ms(t)));
            let _ = pending_tx.send(r.map(|(prior, m)| HostLowered(prior, m)));
        }
        return Ok(BackOut { user_files, keep: None, typed: None });
    }
    let env = lw.env(p.tcx, &world.ctx, adts.0, prior, ahead.lower.take());
    let root_const: Vec<bool> = roots.iter().map(|&d| is_const(&p.sworld, d)).collect();
    let lo = lw.opts(roots, shards, keep);
    crate::devaids::lower_repeat(&env, &sess, prov, &world.ctx, &lo);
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
    sc.funcs = m.n_funcs;
    sc.ops = m.n_ops;
    sc.blocks = m.n_blocks;
    sc.code_bound_words = m.bound_words;
    if cfg.dump_ir {
        eprintln!("ops {} funcs {} blocks {}", m.n_ops, m.n_funcs, m.n_blocks);
    }

    drop(dump);
    let lowered = Lowered { m, ls, root_const, missing };
    let (keep, typed) = generate(cfg, sc, cr, world, lowered, (p.facts, p.sworld), typed_out)?;
    Ok(BackOut { user_files, keep, typed })
}

/// The files of the user crate (the loader's last crate): what its dep-info lists.
fn user_files(ld: &concorde_load::Loaded) -> Vec<std::path::PathBuf> {
    let last = ld.crates.len().saturating_sub(1);
    let files = ld.files.iter().filter(|f| f.crate_id as usize == last).map(|f| f.path.clone());
    let data =
        ld.data.iter().filter(|d| ld.files.get(d.includer as usize).is_some_and(|f| f.crate_id as usize == last));
    files.chain(data.map(|d| d.path.clone())).collect()
}

/// The crates lowering counts as the user's (`concorde_lower::Env::libs`): the user crate (`user`) first, for its
/// `Location` paths, then the libraries `cr.libs` that were loaded (`lib_ids`: their crate indices), each with the
/// user crate's optimization level.
fn lib_krates(cfg: &Cfg, cr: &Crates<'_>, user: u32, lib_ids: &[Option<u32>]) -> Arc<[concorde_lower::inst::LibKrate]> {
    let user_entry = concorde_lower::inst::LibKrate {
        krate: user,
        file: cr.shown.clone(),
        root: cr.abs.clone(),
        overflow_checks: cfg.overflow_checks,
        disambiguator: crate::libs::disambiguator(&cr.name, &cfg.metadata),
        optimize: cfg.optimize,
    };
    let libs = cr.libs.iter().zip(lib_ids).filter_map(|((_, m), id)| {
        Some(concorde_lower::inst::LibKrate {
            krate: (*id)?,
            file: m.given.clone(),
            root: m.root.clone(),
            overflow_checks: m.overflow_checks,
            disambiguator: crate::libs::disambiguator(&m.name, &m.metadata),
            optimize: cfg.optimize,
        })
    });
    std::iter::once(user_entry).chain(libs).collect()
}

/// The param env table of every def with a body (`concorde_check::gpu::env`), built as soon as the tables put the solver
/// world and the interner into `early`, and handed to the check through `later` as soon as it is made (none if that
/// fails); at the utility class until the tables are done (`tables_done`). Returns its wall ms.
fn env_table(
    early: &Early<(Vec<bool>, Vec<u32>)>,
    later: &EnvLater,
    threads: usize,
    tables_done: &std::sync::atomic::AtomicBool,
) -> f64 {
    let (sw, tcx, (_, defs)) = early.wait();
    let t = Instant::now();
    let _s = trace::span("param envs");
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let low = || !tables_done.load(Relaxed);
        concorde_check::gpu::env::build_beside_then(sw, tcx, defs, threads, &low, &|t, e| {
            let _ = later.set(Some((t, e)));
        })
    }));
    let _ = later.set(None);
    ms(t)
}

/// What every lowering of a build takes besides its interner, its Metal context and what it starts from (`env`), and
/// its roots (`opts`).
struct Lowering<'a> {
    cfg: &'a Cfg,
    facts: &'a concorde_check::facts::Facts,
    sworld: &'a concorde_ty::solve_cpu::World,
    dump: &'a concorde_ty::dump::Dump<'a>,
    user: u32,
    libs: Arc<[concorde_lower::inst::LibKrate]>,
}

impl<'a> Lowering<'a> {
    fn env(
        &self,
        tcx: concorde_ty::solve_cpu::Tcx,
        ctx: &'a concorde_gpu::MetalContext,
        adts: concorde_layout::AdtTable,
        prior: Option<concorde_lower::prior::OnPrior>,
        ahead: Option<concorde_lower::Ahead>,
    ) -> concorde_lower::Env<'a> {
        concorde_lower::Env {
            facts: self.facts,
            sworld: self.sworld,
            dump: self.dump,
            tcx,
            user_krate: self.user,
            libs: self.libs.clone(),
            user_file: self.cfg.file.clone(),
            panic_abort: self.cfg.panic_abort,
            overflow_checks: self.cfg.overflow_checks,
            ctx: Some(ctx),
            adts: Some(adts),
            prior,
            ahead,
        }
    }

    /// Lowering asks which imports libSystem lacks beside its merge (`codegen::missing_of`).
    fn opts(&self, roots: Vec<u32>, shards: usize, keep: bool) -> concorde_lower::Opts {
        let (keep_going, threads) = (self.cfg.keep_going, self.cfg.threads);
        let import_check = Some(crate::codegen::missing_of as _);
        concorde_lower::Opts { roots, keep_going, shards, threads, import_check, keep }
    }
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
