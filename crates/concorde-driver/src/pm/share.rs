//! A program and its macro host in one world (docs/ARCHITECTURE.md, "Proc macros"): one front for the std graph, the
//! host's crates and the program's (`concorde_front::run_shared`), so the std graph is loaded, expanded and parsed once.
//! The world's libraries are the host's first (its own libraries, the proc-macro crates among them, its generated
//! root), then the program's (its libraries and a stub crate per proc-macro crate, whose macros the front fills in
//! from the host's list); the user crate is the program's. The host's world is every crate up to its root: the front
//! hands it over once the host's crates are expanded and every body that cannot see a proc macro's output is parsed,
//! and its back end (`back.rs`, on a thread of its own) builds the host, which is started; the front then expands the
//! program's proc macros on it and returns the whole world, whose back end builds the program. The host's back end hands
//! the front its context, loader output and expander once the host's executable is written (`back::Handoff`), and
//! lowers the rest of the world beside the program's front for the program's lowering to start from. A library both
//! use is one crate of the host's part.
//!
//! What it does not take (the caller builds the two worlds of `mod.rs` instead): a host whose crates use proc macros
//! of their own (a host of the host), and `--test` builds.

use super::*;
use crate::back::{Handed, Handoff, back};
use crate::pipeline::{Crates, Side, front_options, ms, side_job};
use crate::score::Score;
use concorde_check::exec::Verdict;
use concorde_check::remap::{DefMap, LazyBodies, Remap};
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::ModuleBuf;
use concorde_lower::prior::{OnPrior, Prior};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::Arc;

/// The macro host's root file as the host's `Location`s and scoreboard name it (`build`).
const HOST_SHOWN: &str = "concorde_pm_host/host.rs";

/// A stub crate's root as loaded: a placeholder item (a root without an item is not loaded as a crate); its macros
/// come with the host's list (`Expander::pm_fill`).
const STUB: &str = "// The macros of a proc-macro crate, expanded by the macro host (concorde): the front adds them.\n\
                    #[doc(hidden)] pub mod __concorde_stub {}\n";

/// The crates of the shared world, by their index in the front's `Options::libs`.
struct World {
    /// Each library and its dependencies (`(extern name, index)`).
    libs: Vec<(Manifest, Vec<(String, usize)>)>,
    /// The host's root (the host's world is every library up to it).
    host_root: usize,
    /// The proc-macro crates, in the order the host's root lists them (`alias`).
    pms: Vec<usize>,
    /// Per stub crate: its index and the position of its proc-macro crate in `pms`.
    stubs: Vec<(usize, usize)>,
    /// The program's libraries (stubs and libraries of the host's part it uses included) and its dependencies.
    program: Vec<usize>,
    user: Vec<(String, usize)>,
}

/// The shared world's crates: the host's graph (`host`, whose user crate is the host's root `root`) first, then the
/// program's `graph` but the proc-macro crates `pms` (each a stub crate in `dir`) and the libraries the host's part has.
fn world(graph: &Graph, pms: &[usize], host: &Graph, root: Manifest, dir: &Path) -> Result<World, String> {
    let mut libs: Vec<(Manifest, Vec<(String, usize)>)> = host.libs.iter().cloned().zip(host.deps.clone()).collect();
    let host_root = libs.len();
    libs.push((root, host.user.clone()));
    let served = (0..pms.len())
        .map(|j| host.user.iter().find(|d| d.0 == alias(j)).map(|d| d.1))
        .collect::<Option<Vec<usize>>>()
        .ok_or("proc-macro host: a proc-macro crate is missing from its graph")?;
    // What the program reaches, not going into the proc-macro crates (their dependencies are the host's).
    let n = graph.libs.len();
    let mut reach = vec![false; n];
    let mut stack: Vec<usize> = graph.user.iter().map(|d| d.1).collect();
    while let Some(i) = stack.pop() {
        if std::mem::replace(&mut reach[i], true) || is_pm(&graph.libs[i]) {
            continue;
        }
        stack.extend(graph.deps[i].iter().map(|d| d.1));
    }
    let by_path: FxMap<&PathBuf, usize> = host.paths.iter().enumerate().map(|(i, p)| (p, i)).collect();
    let mut at: Vec<Option<usize>> = vec![None; n];
    let mut stubs = vec![];
    let mut fresh = vec![];
    for i in (0..n).filter(|&i| reach[i]) {
        if let Some(j) = pms.iter().position(|&p| p == i) {
            let stub = dir.join(format!("stub_{j}.rs"));
            write(&stub, STUB)?;
            let mut m = graph.libs[i].clone();
            m.root = stub;
            m.externs.clear();
            m.search.clear();
            m.link.clear();
            m.framework_search.clear();
            m.frameworks.clear();
            at[i] = Some(libs.len());
            stubs.push((libs.len(), j));
            libs.push((m, vec![]));
        } else if is_pm(&graph.libs[i]) {
            return Err(format!("proc-macro crate `{}`: not among the host's", graph.libs[i].name));
        } else if let Some(&h) = by_path.get(&graph.paths[i]) {
            at[i] = Some(h);
        } else {
            at[i] = Some(libs.len());
            fresh.push(i);
            libs.push((graph.libs[i].clone(), vec![]));
        }
    }
    let map = |deps: &[(String, usize)]| -> Vec<(String, usize)> {
        deps.iter().filter_map(|(name, d)| at[*d].map(|c| (name.clone(), c))).collect()
    };
    for &i in &fresh {
        libs[at[i].unwrap()].1 = map(&graph.deps[i]);
    }
    let mut program: Vec<usize> = at.iter().flatten().copied().collect();
    program.sort_unstable();
    program.dedup();
    Ok(World { libs, host_root, pms: served, stubs, program, user: map(&graph.user) })
}

/// Per library index `i` in `0..host_root`, whether crate `i` belongs solely to the proc-macro host (not transitively
/// linked by `program`). Host-only crates lower with `overflow_checks = false, optimize = true` while preserving
/// `prior::Settings` and `OnPrior` reuse for `std` and all shared crates via `Key::inh` isolation.
fn host_only_mask(host_root: usize, program: &[usize], libs: &[(Manifest, Vec<(String, usize)>)]) -> Vec<bool> {
    let mut prog_reach = vec![false; libs.len()];
    let mut stack: Vec<usize> = program.to_vec();
    while let Some(c) = stack.pop() {
        if c >= libs.len() || std::mem::replace(&mut prog_reach[c], true) {
            continue;
        }
        stack.extend(libs[c].1.iter().map(|d| d.1));
    }
    (0..host_root).map(|i| !prog_reach[i]).collect()
}

/// Builds the program `cfg` names and the macro host of its proc-macro crates `pms` (`used`) in one world; `None` when
/// the world cannot be shared (the caller builds the two worlds). Returns the user crate's source files.
pub fn build(
    cfg: &Cfg,
    t0: Instant,
    sc: &mut Score,
    cr: Crates<'_>,
    user_src: &str,
    graph: &Graph,
    pms: &[usize],
) -> Result<Option<Vec<PathBuf>>, String> {
    if cfg.test.is_some() {
        return Ok(None);
    }
    let t = Instant::now();
    let (scratch, root, mut host_cfg) = host_sources(cfg, graph, pms, None)?;
    let (dir, exe) = (scratch.0.clone(), PathBuf::from(&host_cfg.out));
    let root = std::fs::canonicalize(&root).map_err(|e| format!("{}: {e}", root.display()))?;
    let host_graph = crate::libs::graph(&root, &host_cfg)?;
    // A host whose crates use proc macros needs a host of its own: the two worlds of `mod.rs` build it.
    if !used(&host_graph, true)?.is_empty() {
        return Ok(None);
    }
    // The host's root as its panic locations name it (and those of its server's modules, beside it): not the scratch
    // directory, whose name changes from run to run. The program's lowering starts from the host's module (its
    // images included), and two builds of one program give one executable.
    host_cfg.file = HOST_SHOWN.into();
    // The program's lowering takes the host's only with the same settings (`concorde_lower::prior::Settings`):
    // with other overflow checks or `-C panic`, known now, the host lowers only what its `main` reaches and can
    // therefore use `OptPolicy::O1` (or `O2` for heavy proc-macro suites) without overflow checks.
    let share_lowering = cfg.overflow_checks == host_cfg.overflow_checks && cfg.panic_abort == host_cfg.panic_abort;
    if !share_lowering {
        configure_host_opt(&mut host_cfg, pm_debug_enabled(), needs_o2_host(graph, pms));
    }
    let host_name = "concorde_pm_host".to_string();
    let root_manifest = Manifest {
        name: host_name.clone(),
        crate_type: "bin".into(),
        edition: host_cfg.edition,
        root: root.clone(),
        given: host_cfg.file.clone(),
        cfgs: host_cfg.user_cfgs(),
        overflow_checks: host_cfg.overflow_checks,
        sysroot_externs: Some((false, true)),
        ..Default::default()
    };
    let w = world(graph, pms, &host_graph, root_manifest, &dir)?;
    let shared = Arc::new(Shared::new(false));
    let host: Box<dyn PmHost> = Box::new(Pending(shared.clone()));
    let setup =
        PmSetup { host: Arc::new(Mutex::new(host)), crates: w.stubs.iter().map(|&(s, _)| (s, vec![])).collect() };
    let libs: Vec<(&Manifest, Vec<(String, usize)>)> = w.libs.iter().map(|(m, d)| (m, d.clone())).collect();
    let Crates { abs, shown, name, strip, .. } = cr;
    let program = Crates {
        abs,
        shown,
        name,
        strip,
        libs: w.program.iter().map(|&i| (i, &w.libs[i].0)).collect(),
        host_only_libs: vec![],
    };
    let mut opts = front_options(cfg, &program, user_src, &libs, w.user.clone());
    let program_uses_proc_macro = opts.proc_macro;
    // The host's crates: `proc_macro` and its dependency, the proc-macro crates (which get their macro lists).
    opts.proc_macro = true;
    opts.pm = Some(setup);
    opts.pm_host_crates = w.pms.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    opts.pm_decls = Some(tx);

    opts.share =
        Some(concorde_front::run::ShareOpts { host_root: w.host_root, stubs: w.stubs.clone(), own_bodies_only: true });
    let host_only = host_only_mask(w.host_root, &w.program, &w.libs);
    let host_only_libs = if pm_debug_enabled() { vec![] } else { host_only.clone() };
    let host_cr = Crates {
        abs: root.clone(),
        shown: host_cfg.file.clone(),
        name: host_name,
        strip: program.strip.clone(),
        libs: (0..w.host_root).map(|i| (i, &w.libs[i].0)).collect(),
        host_only_libs,
    };
    sc.stage("proc-macro host: its sources and graph (one world with this build)", ms(t));
    let t = Instant::now();
    let span = trace::span("front");
    // Time of the front until the host's world was handed over, and the host's build and start.
    let mut host_at = (0.0, 0.0);
    let mut host_typed = None;
    let (host_cfg, host_cr) = (&host_cfg, &host_cr);
    // The host's back end runs on a thread of its own: it hands the program's front what it goes on with once the
    // host's executable is written (`back::Handoff`), and may lower on for the program's build meanwhile.
    std::thread::scope(|s| {
        let mut host_thread = None;
        let hook = |front: concorde_front::Front, side: Side| -> Result<concorde_front::run::HostBack, String> {
            host_at.0 = ms(t);
            let th = Instant::now();
            let _span = trace::span("proc-macro host (build and start, in the shared world)");
            let (tx, handed) = std::sync::mpsc::channel();
            let ho = Handoff::new(tx, share_lowering, host_only.clone(), program_uses_proc_macro);
            let job = HostJob(front, side);
            let threads = cfg.threads;
            let h = std::thread::Builder::new()
                .name("proc-macro host's back end".into())
                .stack_size(64 << 20)
                .spawn_scoped(s, move || {
                    let job = job;
                    let HostJob(front, side) = job;
                    let _span = trace::span("proc-macro host's back end (in the shared world)");
                    let mut hsc = Score { threads, ..Default::default() };
                    let out = back(host_cfg, &mut hsc, host_cr, front, side, Some(&ho), None);
                    crate::codegen::join_unlinks();
                    crate::pipeline::host_report(host_cfg, &hsc, out.as_ref().err());
                    // Handed over by now unless the back end ran whole (one shard) or failed.
                    match out {
                        Ok(o) => {
                            if let Some(back) = o.keep {
                                ho.send(Ok(Handed { back, typed: o.typed }));
                            }
                        }
                        Err(e) => {
                            ho.send(Err(e));
                        }
                    }
                })
                .map_err(|e| format!("proc-macro host: no thread: {e}"))?;
            // Build per-crate Cargo envs while `host_thread` runs the host's back end (0 ms critical path).
            let crate_envs = hosts::CrateEnvs::from_graph(cfg, &program.abs, graph);
            let r = handed.recv();
            let Handed { back: kept, typed } = match r {
                Ok(r) => r.map_err(|e| format!("building the proc-macro host: {e}"))?,
                Err(_) => {
                    let msg = h.join().err().map(|p| crate::panic_message(&p)).unwrap_or_default();
                    return Err(format!("building the proc-macro host: the compiler panicked: {msg}"));
                }
            };
            host_thread = Some(h);
            host_typed = typed;
            // The front listed the macros (`Options::pm_decls`) before it handed the host's world over.
            let listed: Vec<(u32, u8, String)> = rx
                .try_recv()
                .map_err(|_| "proc-macro host: its macro list was not made")?
                .into_iter()
                .map(|(k, d)| (k, d.kind, d.name))
                .collect();
            let h = hosts::Hosts::start(&exe, &cfg.env_set, crate_envs)?;
            let has: Vec<(u32, u8, String)> = h.decls().iter().map(|(k, d)| (*k, d.kind, d.name.clone())).collect();
            if has != listed {
                return Err("the proc-macro host lists other macros than its build".into());
            }
            *shared.state.lock().unwrap_or_else(|e| e.into_inner()) = State::Ready(Box::new(h));
            shared.ready.notify_all();
            host_at.1 = ms(th);
            Ok(kept)
        };
        let r = concorde_front::run::run_shared(&opts, t0, side_job(cfg.threads), hook);
        drop(span);
        let out = r.and_then(|(front, side)| {
            let total = ms(t);
            sc.stage(
                "front, the host's world (load..collect, one world: std graph, host, program) [cpu+gpu]",
                host_at.0,
            );
            sc.stage("proc-macro host: build (its back end) and start, in the shared world", host_at.1);
            sc.stage("front, the program's world (its proc macros..collect) [cpu+gpu]", total - host_at.0 - host_at.1);
            sc.stage_sub("the GPU lock's wait (another process held it)", concorde_gpu::lock_wait_ms());
            back(cfg, sc, &program, front, side, None, host_typed)
        });
        if let Err(e) = &out {
            // An invocation that would wait for a host that never comes up fails instead.
            *shared.state.lock().unwrap_or_else(|e| e.into_inner()) = State::Failed(e.clone());
            shared.ready.notify_all();
        }
        // The host's back end has ended by now (the program's lowering waited for its lowering), unless the program's
        // build failed before: it is waited for here (its own error after the hand-off went to the program's build).
        let joined = host_thread.map_or(Ok(()), |h| h.join());
        let out = out?;
        if joined.is_err() {
            return Err("proc-macro host: its back end panicked after its executable was made".into());
        }
        drop(scratch);
        Ok(Some(out.user_files))
    })
}

/// The host's world on its way to its back end's thread (`build`).
struct HostJob(concorde_front::Front, Side);

// SAFETY: the front's world moves whole to the host's back end: the front's thread keeps no reference to it or clone of
// its Metal context's `Rc`s (the front waits for the hand-over, `back::Handoff`, and gets the context back with it), and
// Metal objects may be used from any thread.
unsafe impl Send for HostJob {}

/// What the program's back end takes of the macro host's check (`take_typed`), in the program's interner, and of its
/// lowering: the module the program's lowering starts from, with what finds the host's functions in it.
#[derive(Default)]
pub(crate) struct Taken {
    /// The host's typed bodies of the program's crates (rewritten as lowering reads them: `lazy`), with their closures.
    pub typed: Vec<u32>,
    pub closures: Vec<(u32, (u32, u32))>,
    pub lazy: Option<Arc<LazyBodies>>,
    pub verdicts: Vec<Verdict>,
    pub sig_consts: Vec<((u32, u32), Arc<TypedBody>)>,
    pub note: String,
    pub lowered: Option<(OnPrior, ModuleBuf)>,
}

/// The host's typed bodies of `defs` and its signature consts, moved into the program's interner `tcx`
/// (`concorde_check::remap`): the program's world has the host's defs (`n_real` resolver defs in all; the opaque types
/// its preparation made are found by their parent and node), and the host's closures get numbers no checker gives out.
pub(crate) fn take_typed(
    h: HostTyped,
    tcx: &mut Tcx,
    sw: &concorde_ty::solve_cpu::World,
    n_real: u32,
    defs: &[u32],
) -> Result<Taken, String> {
    use concorde_ty::consts::{UNSET, tk};
    if h.n_real > n_real {
        return Err("shared world: the program's world has fewer defs than its macro host's".into());
    }
    // The host's interner: its lowering's when it kept one (the check's and what lowering added), else the check's.
    let HostTyped { tcx: check_tcx, typed: h_typed, sig_consts: h_sigs, verdicts: h_verdicts, lowered, .. } = &h;
    let src: &Tcx = match (lowered, check_tcx) {
        (Some((p, _)), _) => &p.tcx,
        (None, Some(t)) => t,
        (None, None) => return Err("shared world: the macro host's interner was not kept".into()),
    };
    let mut at: FxMap<(u32, u32), u32> =
        FxMap::with_capacity_and_hasher(sw.defs.len().saturating_sub(n_real as usize), Default::default());
    for d in n_real..sw.defs.len() as u32 {
        let x = &sw.defs[d as usize];
        at.insert((x.parent, x.node), d);
    }
    let synth: Vec<u32> = h.synth.iter().map(|k| at.get(k).copied().unwrap_or(UNSET)).collect();
    let (typed, sigs) = (&**h_typed, &**h_sigs);
    // The host's closures (in its bodies and in its interner's closure types) move to numbers reserved here.
    let in_types = (0..src.n_ents() as u32).map(|t| src.ent(t)).filter(|e| e[0] == tk::CLOSURE).map(|e| e[1]);
    let in_bodies = typed.values().chain(sigs.values()).flat_map(|tb| tb.closures.iter().map(|c| c.def));
    let top = in_types.chain(in_bodies).filter(|&c| c >= h.n_defs && c != UNSET).max();
    let span = top.map_or(0, |m| m + 1 - h.n_defs);
    let base = sw.defs.len() as u32 + concorde_check::closure::reserve_closures(span);
    let dm = DefMap { n_real: h.n_real, n_defs: h.n_defs, synth, closure_base: base };
    let mut rm = Remap::new(src, tcx, &dm);
    // Every type of the host's interner, in id order (on this thread: what is new to this interner is interned in a
    // fixed order); then the bodies are rewritten on pooled workers with lookups only.
    let t0 = Instant::now();
    rm.all_types();
    let types_ms = ms(t0);
    // The host's bodies stay shared with its lowering's sessions: each is copied while it is rewritten.
    let mut bodies: Vec<(u32, &TypedBody)> = Vec::with_capacity(defs.len());
    for &d in defs {
        if let Some(tb) = typed.get(&d) {
            bodies.push((d, &**tb));
        }
    }
    let mut sigs: Vec<((u32, u32), &TypedBody)> = sigs.iter().map(|(k, tb)| (*k, &**tb)).collect();
    sigs.sort_unstable_by_key(|x| x.0);
    // Tagged consts no type holds (rare): scanned on `shared_pool()` with zero fresh OS thread spawns.
    let t1 = Instant::now();
    let extra_lock = Mutex::new(Vec::<u32>::new());
    let scan_chunk = 256usize;
    let n_scan = bodies.len().div_ceil(scan_chunk);
    concorde_cpu::shared_pool().for_each_claimed(n_scan, 2, |ci| {
        let lo = ci * scan_chunk;
        let hi = (lo + scan_chunk).min(bodies.len());
        let mut local = Vec::new();
        for &(_, tb) in &bodies[lo..hi] {
            rm.unmapped_consts(tb, &mut local);
        }
        if !local.is_empty() {
            extra_lock.lock().unwrap_or_else(|e| e.into_inner()).extend(local);
        }
    });
    let mut extra = extra_lock.into_inner().unwrap_or_else(|e| e.into_inner());
    for (_, tb) in &sigs {
        rm.unmapped_consts(tb, &mut extra);
    }
    extra.sort_unstable();
    extra.dedup();
    for &c in &extra {
        rm.ty(c);
    }
    let scan_ms = ms(t1);
    let t2 = Instant::now();
    let sig_bodies: Vec<((u32, u32), Arc<TypedBody>)> = if sigs.len() < 64 {
        sigs.iter()
            .map(|&(k, tb)| {
                let mut tb = tb.clone();
                rm.body_mapped(&mut tb);
                (k, Arc::new(tb))
            })
            .collect()
    } else {
        let sig_chunk = 32usize;
        let n_sig = sigs.len().div_ceil(sig_chunk);
        let out_chunks: Vec<Mutex<Vec<((u32, u32), Arc<TypedBody>)>>> =
            (0..n_sig).map(|_| Mutex::new(Vec::new())).collect();
        concorde_cpu::shared_pool().for_each_claimed(n_sig, 2, |ci| {
            let lo = ci * sig_chunk;
            let hi = (lo + sig_chunk).min(sigs.len());
            let mut v = Vec::with_capacity(hi - lo);
            for &(k, tb) in &sigs[lo..hi] {
                let mut tb = tb.clone();
                rm.body_mapped(&mut tb);
                v.push((k, Arc::new(tb)));
            }
            *out_chunks[ci].lock().unwrap_or_else(|e| e.into_inner()) = v;
        });
        let mut res = Vec::with_capacity(sigs.len());
        for m in out_chunks {
            res.extend(m.into_inner().unwrap_or_else(|e| e.into_inner()));
        }
        res
    };
    if rm.missing > 0 {
        return Err(format!("shared world: {} opaque types of the macro host have no counterpart here", rm.missing));
    }
    let n_types = src.n_ents();
    let frozen = rm.freeze();
    // The bodies themselves are rewritten when lowering first reads one (`LazyBodies`): it reads few (generic fns,
    // consts, closures' owners), the host's lowering having the rest; the closures they define are listed now.
    let mut closures = Vec::with_capacity(bodies.len() / 8);
    let mut verdicts = Vec::with_capacity(bodies.len());
    let mut typed_defs = Vec::with_capacity(bodies.len());
    for &(d, tb) in &bodies {
        for c in &tb.closures {
            closures.push((frozen.defs.def(c.def), (d, c.node)));
        }
        verdicts.push(h_verdicts.get(&d).cloned().unwrap_or(Verdict::Clean));
        typed_defs.push(d);
    }
    let typed = typed_defs;
    let rewrite_ms = ms(t2);
    // The host's lowering, for the program's to start from (`concorde_lower::prior`).
    let tys = frozen.types().to_vec();
    let lazy = Arc::new(LazyBodies::new(h_typed.clone(), frozen, h.n_real as usize));
    let dm = lazy.map().defs.clone();
    let lowered = h.lowered.map(|(p, m)| (OnPrior::new(*p, tys, dm), m));
    Ok(Taken {
        verdicts,
        typed,
        closures,
        lazy: Some(lazy),
        sig_consts: sig_bodies,
        note: format!(
            "{n_types} host types mapped {types_ms:.1} ms, {} tagged consts {scan_ms:.1} ms, closures and signature \
             consts {rewrite_ms:.1} ms; bodies rewritten as lowering reads them",
            extra.len()
        ),
        lowered,
    })
}

/// What the macro host's back end of a shared world leaves for the program's (`pm/share.rs`): its final interner of the
/// check and its typed bodies, which the program's check takes instead of checking the std graph again
/// (`concorde_check::remap`), and what maps the defs its check made up (opaque types, closures) to the program's.
pub(crate) struct HostTyped {
    /// The check's interner, when the host's lowering did not keep its own (which extends it: `lowered`).
    pub tcx: Option<Tcx>,
    pub typed: Arc<FxMap<u32, Arc<TypedBody>>>,
    pub sig_consts: Arc<FxMap<(u32, u32), Arc<TypedBody>>>,
    pub verdicts: FxMap<u32, Verdict>,
    /// The resolver's defs (the same in the program's world), and all its solver world's defs (closures follow).
    pub n_real: u32,
    pub n_defs: u32,
    /// Per opaque type its preparation made (`n_real..n_defs`): its parent and node.
    pub synth: Vec<(u32, u32)>,
    /// The host's lowering and its merged module as lowering left it (`codegen::Undo`), which the program's lowering
    /// starts from (`concorde_lower::prior`).
    pub lowered: Option<(Box<Prior>, ModuleBuf)>,
    /// Or where it comes from, made beside the program's front (`back::Handoff`).
    pub pending: Option<std::sync::mpsc::Receiver<Result<crate::back::HostLowered, String>>>,
}

impl HostTyped {
    /// What the program's check will take of this build's (the macro host's) check: the interner (before lowering
    /// takes it), the session's typed bodies, the verdicts, the defs (`n_real` from the resolver) and opaque types.
    pub(crate) fn of(
        tcx: Option<&Tcx>,
        sw: &concorde_ty::solve_cpu::World,
        sess: &concorde_check::session::Session<'_>,
        verdicts: FxMap<u32, Verdict>,
        n_real: u32,
    ) -> HostTyped {
        let n_defs = sw.defs.len() as u32;
        let synth = (n_real..n_defs).map(|d| (sw.defs[d as usize].parent, sw.defs[d as usize].node)).collect();
        HostTyped {
            tcx: tcx.cloned(),
            typed: sess.typed.clone(),
            sig_consts: sess.sig_consts.clone(),
            verdicts,
            n_real,
            n_defs,
            synth,
            lowered: None,
            pending: None,
        }
    }
}

/// `take_typed`, after the host's lowering of the rest if it is still being made, its closures put where the
/// program's session reads them (`closures`) and its bodies counted on the scoreboard.
pub(crate) fn take_into(
    h: HostTyped,
    tcx: &mut Tcx,
    sw: &concorde_ty::solve_cpu::World,
    n_real: u32,
    defs: &[u32],
    closures: &mut FxMap<u32, (u32, u32)>,
    sc: &mut Score,
) -> Result<Taken, String> {
    let mut h = h;
    // The host's lowering of everything, made beside the program's front and check.
    if let Some(rx) = h.pending.take() {
        let t = Instant::now();
        let _span = trace::span("wait for the macro host's lowering");
        let crate::back::HostLowered(prior, m) =
            rx.recv().map_err(|_| "proc-macro host: its lowering did not finish")??;
        h.lowered = Some((prior, m));
        sc.stage("the macro host's lowering, waited for [made beside the front]", ms(t));
    }
    let t = Instant::now();
    let _span = trace::span("the macro host's typed bodies");
    let st = take_typed(h, tcx, sw, n_real, defs)?;
    let n = st.typed.len();
    closures.extend(st.closures.iter().copied());
    st.verdicts.iter().for_each(|v| sc.verdict(v));
    // The bodies the host typed are this build's too (its front parsed them).
    sc.checked += n;
    sc.with_body += n;
    sc.parsed += n;
    sc.prepared += n;
    sc.stage("the macro host's typed bodies, into this world's interner [cpu]", ms(t));
    let k = st.sig_consts.len();
    sc.notes.push(format!("from the macro host: {n} typed bodies, {k} signature consts ({})", st.note));
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_only_mask_excludes_program_and_transitive_shared_deps() {
        // 0: unicode_ident (shared dep of both syn and program's shared_util)
        // 1: shared_util (linked by both host and program, depends on 0)
        // 2: syn (host-only, depends on 0)
        // 3: logos_derive (host-only, depends on 2)
        // 4: host_root
        // 5: program_only (depends on 1)
        let m = |name: &str| Manifest { name: name.into(), ..Default::default() };
        let libs = vec![
            (m("unicode_ident"), vec![]),
            (m("shared_util"), vec![("unicode_ident".into(), 0)]),
            (m("syn"), vec![("unicode_ident".into(), 0)]),
            (m("logos_derive"), vec![("syn".into(), 2)]),
            (m("concorde_pm_host"), vec![("logos_derive".into(), 3), ("shared_util".into(), 1)]),
            (m("program_only"), vec![("shared_util".into(), 1)]),
        ];
        // Even if `program` only directly lists `[5]`, transitive dep closure catches `1` and `0`.
        assert_eq!(host_only_mask(4, &[5], &libs), vec![false, false, true, true]);
    }
}
