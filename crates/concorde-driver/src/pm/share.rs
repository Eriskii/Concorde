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
//! of their own (a host of the host), and `--test` builds. `CONCORDE_PM_SHARE=0` turns it off; `=front` shares the front
//! only, `=check` the front and the check (the program's lowering then lowers the std graph again instead of starting
//! from the host's, `concorde_lower::prior`).

use super::*;
use crate::back::{Handed, Handoff, back};
use crate::pipeline::{Crates, Side, front_options, side_job};
use crate::score::Score;
use concorde_check::exec::Verdict;
use concorde_check::remap::{DefMap, LazyBodies, Remap};
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::ModuleBuf;
use concorde_lower::prior::{OnPrior, Prior};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::collections::HashMap;
use std::sync::Arc;

/// Whether proc-macro programs share their world with their host (`CONCORDE_PM_SHARE` is not `0`).
pub fn enabled() -> bool {
    std::env::var_os("CONCORDE_PM_SHARE").is_none_or(|v| v != "0")
}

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
    let by_path: HashMap<&PathBuf, usize> = host.paths.iter().enumerate().map(|(i, p)| (p, i)).collect();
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
    let n = SCRATCH_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("concorde-pm-{}-{n}", std::process::id()));
    let scratch = Scratch(dir.clone());
    std::fs::create_dir_all(dir.join("server")).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (f, text) in SERVER {
        write(&dir.join(f), text)?;
    }
    let root = dir.join("host.rs");
    write(&root, &host_root(pms.len()))?;
    let root = std::fs::canonicalize(&root).map_err(|e| format!("{}: {e}", root.display()))?;
    let exe = dir.join("host");
    let externs = pms.iter().enumerate().map(|(j, &i)| (alias(j), Some(graph.paths[i].to_string_lossy().into_owned())));
    let ovf = pm_overflow_checks(graph, pms);
    let mut host_cfg = host_cfg(cfg, &root, &exe, externs.collect(), ovf, None);
    let host_graph = crate::libs::graph(&root, &host_cfg)?;
    // A host whose crates use proc macros needs a host of its own: the two worlds of `mod.rs` build it.
    if !used(&host_graph, true)?.is_empty() {
        return Ok(None);
    }
    // The host's root as its panic locations name it (and those of its server's modules, beside it): not the scratch
    // directory, whose name changes from run to run. The program's lowering starts from the host's module (its
    // images included), and two builds of one program give one executable.
    host_cfg.file = HOST_SHOWN.into();
    let host_name = "concorde_pm_host".to_string();
    let root_manifest = Manifest {
        name: host_name.clone(),
        crate_type: "bin".into(),
        edition: host_cfg.edition,
        root: root.clone(),
        given: host_cfg.file.clone(),
        cfgs: host_cfg.user_cfgs(),
        overflow_checks: host_cfg.overflow_checks,
        externs: vec![],
        search: vec![],
        env: vec![],
        link: vec![],
        metadata: vec![],
    };
    let w = world(graph, pms, &host_graph, root_manifest, &dir)?;
    let shared = Arc::new(Shared {
        state: Mutex::new(State::Building),
        ready: Condvar::new(),
        host_ms: Mutex::new(0.0),
        waited_us: Default::default(),
        listed: Default::default(),
        may_wait: false,
    });
    let host: Box<dyn PmHost> = Box::new(Pending(shared.clone()));
    let setup =
        PmSetup { host: Arc::new(Mutex::new(host)), crates: w.stubs.iter().map(|&(s, _)| (s, vec![])).collect() };
    let libs: Vec<(&Manifest, Vec<(String, usize)>)> = w.libs.iter().map(|(m, d)| (m, d.clone())).collect();
    let Crates { abs, shown, name, strip, .. } = cr;
    let program = Crates { abs, shown, name, strip, libs: w.program.iter().map(|&i| (i, &w.libs[i].0)).collect() };
    let mut opts = front_options(cfg, &program, user_src, &libs, w.user.clone());
    // The host's crates: `proc_macro` and its dependency, the proc-macro crates (which get their macro lists).
    opts.proc_macro = true;
    opts.pm = Some(setup);
    opts.pm_host_crates = w.pms.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    opts.pm_decls = Some(tx);

    // `CONCORDE_PM_SHARE=front`: the program's check checks the std graph's bodies again (only the front is shared).
    let take_typed = std::env::var_os("CONCORDE_PM_SHARE").is_none_or(|v| v != "front");
    opts.share = Some(concorde_front::run::ShareOpts {
        host_root: w.host_root,
        stubs: w.stubs.clone(),
        own_bodies_only: take_typed,
    });
    let host_cr = Crates {
        abs: root.clone(),
        shown: host_cfg.file.clone(),
        name: host_name,
        strip: program.strip.clone(),
        libs: (0..w.host_root).map(|i| (i, &w.libs[i].0)).collect(),
    };
    sc.stage("proc-macro host: its sources and graph (one world with this build)", ms(t));
    let t = Instant::now();
    let span = trace::span("front");
    // Time of the front until the host's world was handed over, and the host's build and start.
    let mut host_at = (0.0, 0.0);
    let mut host_typed = None;
    let check = std::env::var_os("CONCORDE_PM_SHARE_CHECK").is_some();
    let mut prefix = None;
    let (host_cfg, host_cr) = (&host_cfg, &host_cr);
    // The host's back end runs on a thread of its own: it hands the program's front what it goes on with once the
    // host's executable is written (`back::Handoff`), and may lower on for the program's build meanwhile.
    std::thread::scope(|s| {
        let mut host_thread = None;
        let hook = |front: concorde_front::Front, side: Side| -> Result<concorde_front::run::HostBack, String> {
            host_at.0 = ms(t);
            if check {
                prefix = Some(Prefix::of(&front));
            }
            let th = Instant::now();
            let _span = trace::span("proc-macro host (build and start, in the shared world)");
            let (tx, handed) = std::sync::mpsc::channel();
            // The program's lowering takes the host's only with the same settings (`concorde_lower::prior::Settings`):
            // with other overflow checks or `-C panic`, known now, the host lowers only what its `main` reaches.
            let same = cfg.overflow_checks == host_cfg.overflow_checks && cfg.panic_abort == host_cfg.panic_abort;
            let ho = Handoff::new(tx, take_typed && take_lowering() && same);
            let job = HostJob(front, side);
            let threads = cfg.threads;
            let h = std::thread::Builder::new()
                .name("proc-macro host's back end".into())
                .stack_size(1 << 30)
                .spawn_scoped(s, move || {
                    let job = job;
                    let HostJob(front, side) = job;
                    let _span = trace::span("proc-macro host's back end (in the shared world)");
                    let mut hsc = Score { threads, ..Default::default() };
                    let out = back(host_cfg, &mut hsc, host_cr, front, side, Some(&ho), None);
                    crate::codegen::join_unlinks();
                    if host_cfg.timings {
                        hsc.print(&host_cfg.file, out.as_ref().err());
                    } else if hsc.reach_stubs > 0 {
                        eprintln!(
                            "concorde: warning: {} functions the proc-macro host reaches failed to compile and abort if \
                             called",
                            hsc.reach_stubs
                        );
                    }
                    // Handed over by now unless the back end ran whole (no split) or failed.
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
            let r = handed.recv();
            let Handed { back: kept, typed } = match r {
                Ok(r) => r.map_err(|e| format!("building the proc-macro host: {e}"))?,
                Err(_) => {
                    let msg = h.join().err().and_then(|p| {
                        p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                    });
                    return Err(format!(
                        "building the proc-macro host: the compiler panicked: {}",
                        msg.unwrap_or_default()
                    ));
                }
            };
            host_thread = Some(h);
            if take_typed {
                host_typed = typed;
            }
            // The front listed the macros (`Options::pm_decls`) before it handed the host's world over.
            let listed: Vec<(u32, u8, String)> = rx
                .try_recv()
                .map_err(|_| "proc-macro host: its macro list was not made")?
                .into_iter()
                .map(|(k, d)| (k, d.kind, d.name))
                .collect();
            // The GPU idled through the host's back end: its clocks climb again while the host starts and the
            // program's proc macros run, before the program's world goes to the GPU (unless turned off, as in the
            // front).
            if std::env::var_os("CONCORDE_FRONT_PUMP").is_none_or(|v| v != "0") {
                concorde_gpu::boot::pump_start();
            }
            let h = host::Host::start(&exe, &cfg.env_set)?;
            let has: Vec<(u32, u8, String)> = h.decls.iter().map(|(k, d)| (*k, d.kind, d.name.clone())).collect();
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
            if let Some(p) = &prefix {
                eprintln!("[pm share] {}", p.compare(&front));
            }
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

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// A dev aid (`CONCORDE_PM_SHARE_CHECK=1`): the host's world, to compare with the start of the whole world, which ends
/// with the program's crates: whether they are an append-only extension of it (the same nodes, defs, collect's types).
struct Prefix {
    nodes: Vec<[u32; 6]>,
    defs: Vec<concorde_resolve::output::Def>,
    ents: Vec<[u32; 4]>,
    pool: Vec<u32>,
}

impl Prefix {
    fn cols(f: &concorde_front::Front) -> Vec<[u32; 6]> {
        let s = &f.staged;
        let c = [&s.head, &s.parent, &s.size, &s.tok_lo, &s.tok_hi, &s.payload].map(|b| b.as_slice());
        (0..s.n_nodes).map(|i| c.map(|x| x[i])).collect()
    }

    fn of(f: &concorde_front::Front) -> Prefix {
        let v = f.lowered.interner.view();
        let pool = v.pool[..f.lowered.interner.pool_words().min(v.pool.len())].to_vec();
        Prefix { nodes: Prefix::cols(f), defs: f.resolved.defs(), ents: v.ents[..v.n_types].to_vec(), pool }
    }

    /// The first index where `a` and the start of `b` differ, of `a.len()`.
    fn first_diff<T>(a: &[T], b: &[T], eq: impl Fn(&T, &T) -> bool) -> String {
        match (0..a.len()).find(|&i| b.get(i).is_none_or(|y| !eq(&a[i], y))) {
            None => format!("all {} equal", a.len()),
            Some(i) => format!("first difference at {i} of {} ({} in the whole world)", a.len(), b.len()),
        }
    }

    fn compare(&self, f: &concorde_front::Front) -> String {
        let whole = Prefix::of(f);
        let def_eq = |a: &concorde_resolve::output::Def, b: &concorde_resolve::output::Def| {
            (a.node, a.kind, a.attrs, a.name, a.parent, a.module, a.cidx, a.krate, a.vis)
                == (b.node, b.kind, b.attrs, b.name, b.parent, b.module, b.cidx, b.krate, b.vis)
        };
        // The flags word of a type is recomputed later (`Tcx::from_view`): only its content.
        let ty_eq = |a: &[u32; 4], b: &[u32; 4]| a[..3] == b[..3];
        format!(
            "host's world against the whole world's start: nodes {}; defs {}; collect's types {}; list pool {}",
            Prefix::first_diff(&self.nodes, &whole.nodes, |a, b| a == b),
            Prefix::first_diff(&self.defs, &whole.defs, def_eq),
            Prefix::first_diff(&self.ents, &whole.ents, ty_eq),
            Prefix::first_diff(&self.pool, &whole.pool, |a, b| a == b),
        )
    }
}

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

/// Whether the program's lowering starts from the macro host's (`CONCORDE_PM_SHARE=check` lowers everything again).
fn take_lowering() -> bool {
    std::env::var_os("CONCORDE_PM_SHARE").is_none_or(|v| v != "check")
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
    let at: FxMap<(u32, u32), u32> = (n_real..sw.defs.len() as u32)
        .map(|d| {
            let x = &sw.defs[d as usize];
            ((x.parent, x.node), d)
        })
        .collect();
    let synth: Vec<u32> = h.synth.iter().map(|k| at.get(k).copied().unwrap_or(UNSET)).collect();
    let (typed, sigs) = (&**h_typed, &**h_sigs);
    // The host's closures (in its bodies and in its interner's closure types) move to numbers reserved here.
    let in_types = src.ents.iter().filter(|e| e[0] == tk::CLOSURE).map(|e| e[1]);
    let in_bodies = typed.values().chain(sigs.values()).flat_map(|tb| tb.closures.iter().map(|c| c.def));
    let top = in_types.chain(in_bodies).filter(|&c| c >= h.n_defs && c != UNSET).max();
    let span = top.map_or(0, |m| m + 1 - h.n_defs);
    let base = sw.defs.len() as u32 + concorde_check::closure::reserve_closures(span);
    let dm = DefMap { n_real: h.n_real, n_defs: h.n_defs, synth, closure_base: base };
    let mut rm = Remap::new(src, tcx, &dm);
    // Every type of the host's interner, in id order (on this thread: what is new to this interner is interned in a
    // fixed order); then the bodies are rewritten on threads with lookups only.
    let t0 = Instant::now();
    rm.all_types();
    let types_ms = ms(t0);
    // The host's bodies stay shared with its lowering's sessions: each is copied while it is rewritten.
    let bodies: Vec<(u32, &TypedBody)> = defs.iter().filter_map(|&d| typed.get(&d).map(|tb| (d, &**tb))).collect();
    let mut sigs: Vec<((u32, u32), &TypedBody)> = sigs.iter().map(|(k, tb)| (*k, &**tb)).collect();
    sigs.sort_unstable_by_key(|x| x.0);
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).clamp(1, 16);
    let per = bodies.len().div_ceil(threads).max(1);
    // Tagged consts no type holds (rare): interned here first.
    let t1 = Instant::now();
    let mut extra: Vec<u32> = std::thread::scope(|s| {
        let rm = &rm;
        let hs: Vec<_> = bodies
            .chunks(per)
            .map(|c| {
                s.spawn(move || {
                    let mut out = vec![];
                    for (_, tb) in c {
                        rm.unmapped_consts(tb, &mut out);
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("remap scan thread")).collect()
    });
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
    let sig_bodies: Vec<((u32, u32), Arc<TypedBody>)> = sigs
        .iter()
        .map(|&(k, tb)| {
            let mut tb = tb.clone();
            rm.body_mapped(&mut tb);
            (k, Arc::new(tb))
        })
        .collect();
    if rm.missing > 0 {
        return Err(format!("shared world: {} opaque types of the macro host have no counterpart here", rm.missing));
    }
    let n_types = src.ents.len();
    let frozen = rm.freeze();
    // The bodies themselves are rewritten when lowering first reads one (`LazyBodies`): it reads few (generic fns,
    // consts, closures' owners), the host's lowering having the rest; the closures they define are listed now.
    let mut closures = vec![];
    for &(d, tb) in &bodies {
        closures.extend(tb.closures.iter().map(|c| (frozen.defs.def(c.def), (d, c.node))));
    }
    let verdicts = bodies.iter().map(|(d, _)| h_verdicts.get(d).cloned().unwrap_or(Verdict::Clean)).collect();
    let typed = bodies.iter().map(|x| x.0).collect();
    let rewrite_ms = ms(t2);
    // The host's lowering, for the program's to start from (`concorde_lower::prior`).
    let tys = frozen.types().to_vec();
    let lazy = Arc::new(LazyBodies::new(h_typed.clone(), frozen, h.n_real as usize));
    let dm = lazy.map().defs.clone();
    let lowered = h.lowered.filter(|_| take_lowering()).map(|(p, m)| (OnPrior::new(*p, tys, dm), m));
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
    /// Or where it comes from, made beside the program's front (`back::Handoff::split`).
    pub pending: Option<std::sync::mpsc::Receiver<Result<crate::back::HostLowered, String>>>,
}

/// Signature consts by (fn, header node), as the session holds them.
type SigConsts = Vec<((u32, u32), Arc<TypedBody>)>;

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

/// `take_typed`, its results put where the program's session reads them (`by_def`, `closures`) and counted on the
/// scoreboard; returns the signature consts.
pub(crate) fn take_into(
    h: HostTyped,
    tcx: &mut Tcx,
    sw: &concorde_ty::solve_cpu::World,
    n_real: u32,
    defs: &[u32],
    closures: &mut FxMap<u32, (u32, u32)>,
    sc: &mut Score,
) -> Result<HostTaken, String> {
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
    let mut st = take_typed(h, tcx, sw, n_real, defs)?;
    let lowered = st.lowered.take();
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
    Ok((st.sig_consts, lowered, st.lazy))
}

/// What the program's back end takes of its macro host: the signature consts, its lowering with its module, and its
/// typed bodies (rewritten as lowering reads them).
pub(crate) type HostTaken = (SigConsts, Option<(OnPrior, ModuleBuf)>, Option<Arc<LazyBodies>>);
