//! The stages of one build, each over everything at once: the front half over the full std graph, the bodies of every
//! linked crate parsed, expanded, flattened and resolved in one batch, type-checked in one parallel batch, every
//! non-generic function lowered with the generic instances they need, then the CPU code generator.

use crate::bodies::{body_defs, is_const, linked_crates, non_generic};
use crate::score::Score;
use crate::sig::{SigBeside, SigGive};
use concorde_check::exec::{AfterImport, EnvLater, Shared, Verdict, run_typed_shared};
use concorde_check::prep::{
    BodySrc, Early, WorldRefs, dump_with_items, prepare_flat, prepare_sig_consts, prepare_world_early,
    prepare_world_tables, prepare_world_tables_beside, resolve_flat,
};
use concorde_check::session::{Provider, Session};
use concorde_codegen::ir::{Caps, ModuleBuf};
use concorde_cpu::trace;
use concorde_front::{Options, run_with};
use concorde_load::{LibCrate, UserCrate};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

pub struct Cfg {
    pub file: String,
    pub out: String,
    pub timings: bool,
    pub dump_ir: bool,
    /// `-C panic=abort`: the user crate has `cfg(panic = "abort")` and a panic aborts (`panic_abort`).
    pub panic_abort: bool,
    /// `-C debug-assertions` (default: on at `opt-level=0`): the user crate's `debug_assertions` and `ub_checks` cfgs.
    pub debug_assertions: bool,
    /// `-C overflow-checks` (default: as debug assertions): the user crate's `overflow_checks` cfg, and whether the
    /// arithmetic of its functions and of std's `#[rustc_inherit_overflow_checks]` ones checks for overflow.
    pub overflow_checks: bool,
    /// `-Z ub-checks` (default: as debug assertions): the user crate's `ub_checks` cfg.
    pub ub_checks: bool,
    /// Stub user-crate failures too and always print the scoreboard (`concorde scoreboard`).
    pub keep_going: bool,
    /// The user crate's edition and extra `--cfg`s.
    pub edition: u16,
    pub cfgs: Vec<String>,
    /// `--test`: the user crate is built as rustc builds a test (cfg `test`, libtest's harness as the entry, libtest
    /// compiled with the std graph); with `-Z panic-abort-tests` too (`Some(true)`), under `-C panic=abort` the
    /// harness runs each test in a child process.
    pub test: Option<bool>,
    /// Native library search directories (`-L`) and libraries (`-l`, besides the user crate's `#[link]`s). The
    /// directories are also where `extern crate name;` finds a library's manifest (`libs.rs`).
    pub lib_dirs: Vec<String>,
    pub libs: Vec<String>,
    /// `--extern name[=path]`: library crates compiled from source with this one (`libs.rs`).
    pub externs: Vec<(String, Option<String>)>,
    /// `--crate-name`, `--crate-type`, `--out-dir` (where a library's manifest goes) and `--env-set` (`env!`).
    pub crate_name: Option<String>,
    pub crate_type: Option<String>,
    pub out_dir: Option<String>,
    pub env_set: Vec<(String, String)>,
    /// `--remap-path-prefix FROM=TO` (the last matching one applies) and `--remap-path-scope` (`macro` or `all`, the
    /// default, makes `file!` and panic locations show the remapped path).
    pub remap: Vec<(String, String)>,
    pub remap_scope: Option<String>,
    /// `-C metadata`: the user crate's disambiguator in symbols (`libs::disambiguator`).
    pub metadata: Vec<String>,
    pub threads: usize,
    /// This is the build of a proc-macro host (`pm.rs`): its proc-macro crates get their macro lists, and their
    /// macros are not run.
    pub pm_host: bool,
    /// A host's build: where the macro list goes once its front has made it (`concorde_front::Options::pm_decls`).
    pub pm_decls: Option<std::sync::mpsc::Sender<Vec<(u32, concorde_expand::procmacro::PmDecl)>>>,
}

impl Cfg {
    /// `path` (as named on the command line) as `file!` and panic locations show it: rustc's `--remap-path-prefix`
    /// applied to the path as given, when the scope includes macros.
    pub fn shown_path(&self, path: &str) -> String {
        let in_scope =
            self.remap_scope.as_deref().is_none_or(|s| s.split(',').any(|x| matches!(x.trim(), "macro" | "all")));
        if in_scope && let Some((from, to)) = self.remap.iter().rev().find(|(f, _)| path.starts_with(f.as_str())) {
            return format!("{to}{}", &path[from.len()..]);
        }
        path.to_string()
    }

    /// The crate's `--cfg`s plus the cfgs its codegen options imply (`panic="abort"`, `debug_assertions`,
    /// `overflow_checks`, `ub_checks`).
    pub fn user_cfgs(&self) -> Vec<String> {
        self.cfgs
            .iter()
            .cloned()
            .chain(self.panic_abort.then(|| "panic=abort".to_string()))
            .chain(self.debug_assertions.then(|| "debug_assertions".to_string()))
            .chain(self.overflow_checks.then(|| "overflow_checks".to_string()))
            .chain(self.ub_checks.then(|| "ub_checks".to_string()))
            .collect()
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Phase B of lowering runs in at most this many shards, one per thread (`CONCORDE_LOWER_SHARDS` overrides; 1 =
/// serial, a different path). The output does not depend on it (nor on the thread count): the merge places everything
/// by key (docs/LOWER.md).
const LOWER_SHARDS: usize = 16;

/// Chunk sizes of the type checker's waves (nodes, bodies). A body's results do not depend on the other bodies of its
/// chunk, so these only trade per-chunk overhead against balance; `CONCORDE_CHECK_CHUNK=nodes,bodies` overrides them.
const WAVE_NODES: usize = 4000;
const WAVE_BODIES: usize = 64;

fn wave_sizes() -> (usize, usize) {
    let v = std::env::var("CONCORDE_CHECK_CHUNK").unwrap_or_default();
    let mut it = v.split(',').map(|x| x.trim().parse::<usize>().ok());
    match (it.next().flatten(), it.next().flatten()) {
        (Some(n), Some(b)) if n > 0 && b > 0 => (n, b),
        _ => (WAVE_NODES, WAVE_BODIES),
    }
}

/// The front's world, handed to the thread that frees it.
struct SendWorld(concorde_front::WorldRest);
// SAFETY: only the freeing thread touches the world after the hand-over: the build thread keeps no reference to it or
// to its Metal context (the dump that borrowed it is forgotten first, the module's buffers hold Metal's own atomic
// reference counts, not the context's `Rc`s, and no batch of the context is in flight), and Metal objects may be
// released on any thread.
unsafe impl Send for SendWorld {}

impl SendWorld {
    /// Frees the world but its Metal context (its parts at once, `WorldRest::free`).
    fn free(self) {
        self.0.free();
    }
}

/// Whether the front's world and the GPU scratch are freed on threads of their own before the exit
/// (`CONCORDE_FREE_WORLD` is not `0`).
fn free_world() -> bool {
    std::env::var_os("CONCORDE_FREE_WORLD").is_none_or(|v| v != "0")
}

/// The front's wait for its Metal context in the last build of this process (us): the GPU lock's wait, if another
/// process held it (the macro host's build reports it).
pub static FRONT_CTX_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The uptime clock at the end of the stages (`CONCORDE_EXIT_STAMP`, `main.rs`).
pub static TOTAL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The build of a proc-macro host (`pm.rs`): its stages, with what failed to compile reported.
pub fn build_host(cfg: &Cfg, t0: Instant) -> Result<Vec<std::path::PathBuf>, String> {
    let mut sc = Score { threads: cfg.threads, ..Default::default() };
    let r = stages(cfg, t0, &mut sc);
    crate::codegen::join_unlinks();
    if cfg.timings {
        sc.print(&cfg.file, r.as_ref().err());
    } else if sc.reach_stubs > 0 {
        eprintln!(
            "concorde: warning: {} functions the proc-macro host reaches failed to compile and abort if called",
            sc.reach_stubs
        );
    }
    r
}

/// Builds the program `cfg` names; returns the source files its own crate read (its dep-info).
pub fn build(cfg: &Cfg, t0: Instant) -> Result<Vec<std::path::PathBuf>, String> {
    let mut sc = Score { threads: cfg.threads, ..Default::default() };
    let r = stages(cfg, t0, &mut sc);
    crate::codegen::join_unlinks();
    sc.total_ms = ms(t0);
    TOTAL_NS.store(trace::uptime_ns(), Relaxed);
    let lock = concorde_gpu::lock_wait_ms();
    if lock > 0.0 {
        sc.notes.push(format!("GPU lock: waited {lock:.1} ms for another process's GPU work (in the total)"));
    }
    if cfg.timings || (cfg.keep_going && r.is_err()) {
        sc.print(&cfg.file, r.as_ref().err());
    } else if sc.reach_stubs > 0 {
        eprintln!(
            "concorde: warning: {} functions reachable from main failed to compile and abort if called (--timings lists why)",
            sc.reach_stubs
        );
    }
    r
}

/// Whether the type checker's rounds run on the GPU. Off by default until the lockstep kernels implement the typing
/// rules the CPU checker gained for M2 (const inference variables, bindings from ambiguous answers, operator and probe
/// changes; docs/TYPES.md): on main they decide items with the old rules, so their results differ from `run_typed`
/// (std hello 93.6% clean against 97.5%, M2 12/18 against 16/18), and the CPU path is also faster (121 against
/// 213-296 ms on 8 threads). The GPU path comes back on when it equals the CPU path again.
fn check_on_gpu() -> bool {
    std::env::var_os("CONCORDE_CHECK_GPU").is_some_and(|v| v == "1")
}

/// What the stages of a build need of its crates besides `Cfg`: the user crate's root as found and as named, its
/// crate name, and the library crates the build links (by their index in the front's `Options::libs`).
pub(crate) struct Crates<'a> {
    pub abs: std::path::PathBuf,
    pub shown: String,
    pub name: String,
    /// `<sysroot>/lib/rustlib/src/rust/`, stripped from std's paths.
    pub strip: String,
    pub libs: Vec<(usize, &'a crate::libs::Manifest)>,
}

/// The front's options for the user crate `cr` and the libraries `libs` (with their dependencies, by index in
/// `libs`), and `user_externs` (the user crate's dependencies among them).
pub(crate) fn front_options(
    cfg: &Cfg,
    cr: &Crates<'_>,
    user_src: &str,
    libs: &[(&crate::libs::Manifest, Vec<(String, usize)>)],
    user_externs: Vec<(String, usize)>,
) -> Options {
    let library = format!("{}/lib/rustlib/src/rust/library", env!("CONCORDE_SYSROOT"));
    let mut opts = Options::new(&library);
    // Everything: `core_arch` and `core_simd` are compiled like the rest; every body is parsed, expanded and resolved
    // in the front (`Options::bodies`).
    opts.lazy = false;
    opts.bodies = true;

    // Every body's paths are made on this thread beside the tables (`prepare_world_beside`), not in the front, which
    // still resolves what collect needs (its header pass). `CONCORDE_DEFER_BODY_PATHS=0` makes them in the front.
    opts.defer_body_paths = std::env::var_os("CONCORDE_DEFER_BODY_PATHS").is_none_or(|v| v != "0");
    opts.user = Some(UserCrate {
        name: cr.name.clone(),
        root: cr.abs.clone(),
        edition: cfg.edition,
        // rustc's `debug_assertions`, `overflow_checks` and `ub_checks`, one by one.
        debug: false,
        features: vec![],
        // `--test` sets cfg `test` for the user crate only (not for the libraries it links).
        cfgs: cfg.user_cfgs().into_iter().chain(cfg.test.is_some().then(|| "test".to_string())).collect(),
    });
    // The root as `file!` and `Location`s show it: as named here, after `--remap-path-prefix`.
    opts.user_given = Some(cr.shown.clone());
    opts.libs = libs
        .iter()
        .map(|(m, deps)| LibCrate {
            krate: UserCrate {
                name: m.name.clone(),
                root: m.root.clone(),
                edition: m.edition,
                debug: false,
                features: vec![],
                cfgs: m.cfgs.clone(),
            },
            externs: deps.clone(),
            env: m.env.clone(),
        })
        .collect();
    opts.libs_given = libs.iter().map(|(m, _)| m.given.clone()).collect();
    opts.user_externs = user_externs;
    // A program that links libtest (`extern crate test;`, for `test::black_box`, or built with `--test`, which runs
    // it through libtest's harness) compiles it too.
    let lib_names = |name: &str| {
        libs.iter().any(|(m, _)| std::fs::read_to_string(&m.root).is_ok_and(|s| names_extern_crate(&s, name)))
    };
    opts.test = cfg.test.is_some() || names_extern_crate(user_src, "test") || lib_names("test");
    // `extern crate proc_macro;` (a program may link it; it panics outside of a proc macro) loads it too.
    opts.proc_macro = names_extern_crate(user_src, "proc_macro") || lib_names("proc_macro");
    opts.harness = cfg.test.map(|abort_tests| abort_tests && cfg.panic_abort);
    opts
}

fn stages(cfg: &Cfg, t0: Instant, sc: &mut Score) -> Result<Vec<std::path::PathBuf>, String> {
    if check_on_gpu() {
        // The type checker's kernels compile on the boot threads while the front half runs.
        concorde_gpu::boot::prewarm(&concorde_check::gpu::lockstep::specs());
    }
    let strip = format!("{}/lib/rustlib/src/rust/", env!("CONCORDE_SYSROOT"));
    let abs = std::fs::canonicalize(&cfg.file).map_err(|e| format!("{}: {e}", cfg.file))?;
    // rustc's default crate name: the file stem with `-` as `_` (`type_name`, `module_path!` show it), unless
    // `--crate-name` or `#![crate_name]` says otherwise.
    let user_src = std::fs::read_to_string(&abs).unwrap_or_default();
    let name = crate::libs::crate_name(&abs, &user_src, cfg.crate_name.as_deref());
    // The library crates it names, each compiled from source here like the std graph (`libs.rs`).
    let mut graph = crate::libs::graph(&abs, cfg)?;
    // Proc-macro crates whose macros this build uses (in a host's build, not the ones it serves): their macro host and
    // this build share one world (`pm/share.rs`), compiled in this process; or (`CONCORDE_PM_SHARE=0`, and what the
    // shared world does not support) the host is built on a thread of its own and started, each proc-macro crate
    // becomes a stub crate here as soon as the host's build has listed the macros, and this build runs beside the
    // host's (`pm/mod.rs`).
    let used = crate::pm::used(&graph, cfg.pm_host)?;
    let shown = cfg.shown_path(&cfg.file);
    if !used.is_empty() && !cfg.pm_host && crate::pm::share::enabled() {
        let cr =
            Crates { abs: abs.clone(), shown: shown.clone(), name: name.clone(), strip: strip.clone(), libs: vec![] };
        if let Some(files) = crate::pm::share::build(cfg, t0, sc, cr, &user_src, &graph, &used)? {
            return Ok(files);
        }
    }
    let pm = if !used.is_empty() {
        let span = trace::span("proc-macro host: wait for its macro list");
        let p = crate::pm::prepare(cfg, &mut graph, &used, t0)?;
        drop(span);
        sc.stage("proc-macro host: its build's macro list (then this build starts beside it)", p.list_ms);
        Some(p)
    } else {
        None
    };
    let libs: Vec<(&crate::libs::Manifest, Vec<(String, usize)>)> =
        graph.libs.iter().zip(&graph.deps).map(|(m, d)| (m, d.clone())).collect();
    let cr = Crates { abs, shown, name, strip, libs: graph.libs.iter().enumerate().collect() };
    let mut opts = front_options(cfg, &cr, &user_src, &libs, graph.user.clone());
    opts.pm = pm.as_ref().map(|p| p.setup.clone());
    if cfg.pm_host {
        opts.proc_macro = true;
        // The crates it serves, in the order its root lists them (the stubs of a host of its own are not).
        opts.pm_host_crates = graph.user.iter().map(|d| d.1).filter(|&i| crate::pm::is_pm(&graph.libs[i])).collect();
        opts.pm_decls = cfg.pm_decls.clone();
    }
    let t = Instant::now();
    let span = trace::span("front");
    let sj = side_job(cfg.threads);
    let (front, side) = run_with(&opts, t0, |ex| sj(ex, None))?;
    drop(span);
    sc.stage("front (load..collect, full graph) [cpu+gpu]", ms(t));
    // The program's back end runs once the host is up (its build's error fails this one).
    if let Some(p) = &pm {
        let (host_ms, waited) = p.wait()?;
        sc.stage("proc-macro host: build (std graph, proc_macro, the macro crates) and start, beside", host_ms);
        sc.stage_sub("of which the front's invocations waited for it", p.front_wait_ms());
        sc.stage_sub("of which this build waited for it after its front", waited);
        sc.stage_sub("the GPU lock's wait (another process held it), in both", concorde_gpu::lock_wait_ms());
    }
    back(cfg, sc, &cr, front, side, false, None).map(|b| b.user_files)
}

/// What the front's side job makes (`side_job`): the bodies flattened ahead, and the item nodes by token.
pub(crate) type Side = (Option<concorde_check::prep::preflat::PreFlat>, std::collections::HashMap<u32, u32>);

/// The front's side job: every body flattened while the front's last stages run (`concorde_check::prep::preflat`; with
/// `from`, those of the crates from that expander id on), and the item nodes by token on a thread of its own beside the
/// flattening (the side job must end before collect: the two one after the other ended 3-7 ms before it).
pub(crate) fn side_job(threads: usize) -> impl Fn(&concorde_expand::driver::Expander, Option<u16>) -> Side + Sync {
    move |ex, from| {
        std::thread::scope(|s| {
            let items = s.spawn(|| {
                let _s = trace::span("item nodes by token (beside the front)");
                concorde_check::prep::items_by_tok(ex)
            });
            let s = trace::span("flatten ahead (beside the front)");
            let pre = concorde_check::prep::preflat::enabled()
                .then(|| concorde_check::prep::preflat::PreFlat::build_from(ex, threads, from));
            drop(s);
            (pre, items.join().expect("item nodes thread"))
        })
    }
}

/// What `back` gives back: the user crate's source files (its dep-info) and, when asked (the macro host of a shared
/// world), the Metal context, the loader's output and the expander, which the program's front goes on with, and the
/// host's typed bodies, which the program's check takes.
pub(crate) struct BackOut {
    pub user_files: Vec<std::path::PathBuf>,
    pub keep: Option<concorde_front::run::HostBack>,
    pub typed: Option<HostTyped>,
}

/// What the macro host's back end of a shared world leaves for the program's (`pm/share.rs`): its final interner of the
/// check and its typed bodies, which the program's check takes instead of checking the std graph again
/// (`concorde_check::remap`), and what maps the defs its check made up (opaque types, closures) to the program's.
pub(crate) struct HostTyped {
    pub tcx: concorde_ty::solve_cpu::Tcx,
    pub typed: Arc<concorde_ty::solve_cpu::tcx::FxMap<u32, Arc<concorde_check::typed::TypedBody>>>,
    pub sig_consts: Arc<concorde_ty::solve_cpu::tcx::FxMap<(u32, u32), Arc<concorde_check::typed::TypedBody>>>,
    pub verdicts: concorde_ty::solve_cpu::tcx::FxMap<u32, Verdict>,
    /// The resolver's defs (the same in the program's world), and all its solver world's defs (closures follow).
    pub n_real: u32,
    pub n_defs: u32,
    /// Per opaque type its preparation made (`n_real..n_defs`): its parent and node.
    pub synth: Vec<(u32, u32)>,
}

/// Everything after the front: tables, bodies, the type check, lowering, code generation, for the crates `cr`.
pub(crate) fn back(
    cfg: &Cfg,
    sc: &mut Score,
    cr: &Crates<'_>,
    front: concorde_front::Front,
    side: Side,
    keep: bool,
    from_host: Option<HostTyped>,
) -> Result<BackOut, String> {
    let (pre, items) = side;
    let Crates { abs, shown, strip, .. } = cr;
    let (abs, shown, strip) = (abs.clone(), shown.clone(), strip.clone());
    // `CONCORDE_EXPAND_DIAGS=1` (a dev aid): every failed macro expansion of the front, with the crate it is in.
    if std::env::var_os("CONCORDE_EXPAND_DIAGS").is_some() {
        for d in &front.diags {
            let cr = if d.node == u32::MAX { 0 } else { front.ex.crate_of(d.node) as usize };
            eprintln!("expand: crate {cr}: {}", d.msg);
        }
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
    };
    let lib_krates: Arc<[concorde_lower::inst::LibKrate]> = std::iter::once(user_entry)
        .chain(cr.libs.iter().zip(&lib_ids).filter_map(|((_, m), id)| {
            let krate = (*id)?;
            let (file, root, overflow_checks) = (m.given.clone(), m.root.clone(), m.overflow_checks);
            let disambiguator = crate::libs::disambiguator(&m.name, &m.metadata);
            Some(concorde_lower::inst::LibKrate { krate, file, root, overflow_checks, disambiguator })
        }))
        .collect();
    let lib_ids: Vec<u32> = lib_ids.into_iter().flatten().collect();
    let early: Arc<Early<(Vec<bool>, Vec<u32>)>> = Arc::new(Early::new());
    let later = Arc::new(EnvLater::new());
    let env_thread = env_table.then(|| {
        let (early, later, threads) = (early.clone(), later.clone(), cfg.threads);
        std::thread::spawn(move || {
            let (sw, tcx, (_, defs)) = early.wait();
            let t = Instant::now();
            let _s = trace::span("param envs");
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                concorde_check::gpu::env::build_beside(sw, tcx, defs, threads)
            }));
            let _ = later.set(r.ok());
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
    // Every body's paths are still being made (`World::body_paths`: the GPU's share queued behind collect in the front,
    // the CPU twin's made beside collect): the tables go ahead without them, and this thread fetches them meanwhile, the
    // tables' solver world and serial tail running on a thread of their own (`prepare_world_tables_beside`; the GPU's
    // share ends during the tables). The traits of block `use`s, which need the records, are added beside the body
    // preparation, and the records waited for where preparation puts them onto the flat bodies (`prepare_flat`, then
    // `resolve_flat`). `CONCORDE_RECORDS_LATE=wait` waits for them only there (`prepare_world_tables`, the tables on
    // this thread); `=0` makes the tables wait for them (`prepare_world_early`).
    let late_mode = std::env::var("CONCORDE_RECORDS_LATE").unwrap_or_default();
    let records_late = late_mode != "0";
    // The body sources (the parsers and the item nodes by token), made on this thread before it fetches every body's
    // paths (the GPU's share is still running then), while the tables' thread is at work; without the records' leaf
    // index, which the body preparation makes beside itself.
    let mut made_src = None;
    let mut items = Some(items);
    let mut tables = if records_late && late_mode != "wait" {
        let fetch = || {
            let s = trace::span("tables: BodySrc (beside the tables)");
            made_src = Some(BodySrc::with_items(&world, items.take()));
            drop(s);
            world.body_paths()
        };
        let (tables, bodies) = prepare_world_tables_beside(&world, &dump, &strips, cfg.threads, fetch, &early, pick);
        if let Some(b) = bodies? {
            world.bodies = Some(b);
        }
        tables
    } else if records_late {
        prepare_world_tables(&world, &dump, &strips, cfg.threads, &early, pick)
    } else {
        let (tables, bodies) =
            prepare_world_early(&world, &dump, &strips, cfg.threads, || world.body_paths(), &early, pick);
        if let Some(b) = bodies? {
            world.bodies = Some(b);
        }
        tables
    };
    drop(span_w);
    let span_s = trace::span("tables: BodySrc");
    let mut src = match made_src {
        Some(src) => src?,
        None => BodySrc::with_items(&world, items.take())?,
    };
    drop(span_s);
    if let Some(pre) = &pre {
        sc.notes.push(format!(
            "flattened {} bodies ahead, beside the front's last stages: {:.1} ms",
            pre.len(),
            pre.ms
        ));
    }
    src.pre = pre;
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
        match br {
            Some(b) => std::thread::scope(|s| {
                let ix = s.spawn(move || concorde_check::prep::records::leaf_index(b, old));
                let flat = tables.add_body_records_beside(&dump, sw, b, || {
                    prepare_flat(&mut world.ex, &refs, &mut src, sw, defs, cfg.threads)
                });
                src.leaf_rec = ix.join().expect("leaf index thread");
                flat
            }),
            None => prepare_flat(&mut world.ex, &refs, &mut src, sw, defs, cfg.threads),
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
            let defs: Vec<u32> = bodies.iter().map(|b| b.def).collect();
            // The check (with its import) runs on a thread of its own: the signature consts' preparation, which uses
            // the GPU, stays on this thread with the Metal context.
            let (later, inputs, threads) = (overlap.then_some(&*later), AdtInputs(&dump, sw), cfg.threads);
            let after = |tcx: &mut concorde_ty::solve_cpu::Tcx, envs| beside.check(facts, sw, envs, tcx);
            let after: &AfterImport<'_> = &after;
            let (tr, adts) = std::thread::scope(|scope| {
                let h = scope.spawn(move || check_cpu(facts, inputs, tcx, bodies, threads, later, Some(after)));
                // (The import thread waits for the bodies: they are handed over however the preparation ends.)
                let give = SigGive(&beside);
                let span = trace::span("signature consts: prepare (beside the check)");
                let prepared = prepare_sig_consts(&mut world.ex, &refs, &dump, &mut src, facts, sw, &from_host_def);
                drop(span);
                sig = Some(prepared.map(|b| give.hand(b)));
                ahead = Ahead::make(&world.ctx);
                h.join().expect("type check thread")
            });
            drop(span);
            t_check = Some((prep_ms, ms(tc)));
            checked = Some((tr, adts, defs));
        }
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
    sc.with_body = batch.with_body;
    sc.no_body = batch.no_body;
    sc.parsed = batch.parsed;
    sc.invocations = batch.invocations;
    sc.expand_failed = batch.expand_failed;
    sc.queries = batch.queries;
    sc.unresolved = batch.unresolved;
    sc.notes.push(format!(
        "body paths: {} bodies from the front's GPU resolver, {} resolved on the CPU",
        batch.gpu_resolved, batch.cpu_resolved
    ));
    sc.inner_items = batch.inner_items;
    sc.bodies_with_items = batch.bodies_with_items;
    sc.unexpanded = batch.unexpanded;
    let mut body_defs: Vec<u32> = match &checked {
        Some((_, _, defs)) => defs.clone(),
        None => batch.bodies.iter().map(|b| b.def).collect(),
    };
    sc.prepared = body_defs.len();
    // The bodies the macro host's check typed are lowered here too (all of them are this build's roots).
    body_defs.extend_from_slice(host_defs);
    let mut body_kind: Vec<(u32, bool)> = body_defs.iter().map(|&d| (d, is_const(&p.sworld, d))).collect();
    body_kind.extend(batch.fails.iter().map(|&(d, _)| (d, is_const(&p.sworld, d))));
    sc.with_body_consts = body_kind.iter().filter(|x| x.1).count();
    for &(_, why) in &batch.fails {
        let stage = if why.starts_with("parse") { 0 } else { 1 };
        sc.fail(stage, why.to_string());
    }
    // Non-generic bodies are the lowering roots (failed ones too: they become counted stubs). A `#[rustc_comptime]`
    // fn runs only in const evaluation: rustc emits no code for it (its intrinsics have none), and neither do we.
    let abits = dump.l.abits.as_slice();
    let comptime = |d: u32| {
        let n = p.sworld.defs.get(d as usize).map_or(u32::MAX, |x| x.node);
        abits.get(n as usize).is_some_and(|&b| b & (1 << concorde_ty::consts::attr::COMPTIME) != 0)
    };
    let mut roots: Vec<u32> =
        body_kind.iter().map(|x| x.0).filter(|&d| non_generic(&p.sworld, &p.tcx, d) && !comptime(d)).collect();
    roots.sort_unstable();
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
    for v in &tr.verdicts {
        match v {
            Verdict::Clean => sc.clean += 1,
            Verdict::Unsupported(u) => sc.fail(2, format!("unsupported: {u}")),
            Verdict::ErrorType(k) => sc.fail(2, format!("error type at {k}")),
            Verdict::InferLeft(k) => sc.fail(2, format!("inference variable left at {k}")),
        }
    }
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
    let Shared { ordered, mut by_def, mut closures } = shared;
    // The program of a shared world: the host's typed bodies of the crates it links, into this world's interner.
    let mut host_sig = vec![];
    let mut taken = vec![];
    if let Some(h) = from_host {
        let t = Instant::now();
        let span = trace::span("the macro host's typed bodies");
        let st = crate::pm::share::take_typed(h, &mut p.tcx, &p.sworld, dump.defs.len() as u32, host_defs)?;
        by_def.reserve(st.typed.len());
        for (d, tb) in st.typed {
            for c in &tb.closures {
                closures.insert(c.def, (d, c.node));
            }
            taken.push(d);
            by_def.insert(d, tb);
        }
        for v in st.verdicts {
            match v {
                Verdict::Clean => sc.clean += 1,
                Verdict::Unsupported(u) => sc.fail(2, format!("unsupported: {u}")),
                Verdict::ErrorType(k) => sc.fail(2, format!("error type at {k}")),
                Verdict::InferLeft(k) => sc.fail(2, format!("inference variable left at {k}")),
            }
        }
        host_sig = st.sig_consts;
        let st_note = st.note;
        // The bodies the host typed are this build's too (its front parsed them).
        sc.checked += taken.len();
        sc.with_body += taken.len();
        sc.parsed += taken.len();
        sc.prepared += taken.len();
        sc.stage("the macro host's typed bodies, into this world's interner [cpu]", ms(t));
        sc.notes.push(format!(
            "from the macro host: {} typed bodies, {} signature consts ({})",
            taken.len(),
            host_sig.len(),
            st_note
        ));
        drop(span);
    }
    let sig_done = beside.take();
    fingerprint("type check", &p.tcx, &p.sworld, ordered.iter().map(|tb| &**tb));
    if let Ok(pat) = std::env::var("CONCORDE_SHOW") {
        show(&p.facts, &p.tcx, ordered.iter().map(|tb| &**tb), &tr.verdicts, &pat);
    }
    std::thread::spawn(move || drop(ordered));
    // The session takes the check's results as the check left them (in `Arc`s, by def); the signature consts were
    // prepared beside the check (else they are here) and are checked now, into the interner after the chunks' types.
    let t = Instant::now();
    let mut sess = Session::new(&p.facts, &p.sworld);
    sess.fill_shared(by_def, closures);
    sess.put_sig_consts(host_sig);
    let sig = match sig {
        Some(s) => s,
        None => {
            let _span = trace::span("signature consts: prepare");
            prepare_sig_consts(&mut world.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &from_host_def)
        }
    }?;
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
    let m = match ahead.module.take() {
        Some(m) => m,
        None => ModuleBuf::new(&world.ctx, LOWER_CAPS)?,
    };
    sc.stage("module alloc", ms(t));
    let t = Instant::now();
    let prov = Provider { ex: &world.ex, refs, dump: &dump, src: &src };
    // The macro host of a shared world: what the program's check takes (before lowering takes the interner).
    let typed_out = keep.then(|| {
        let n_real = dump.defs.len();
        let synth = (n_real..p.sworld.defs.len()).map(|d| (p.sworld.defs[d].parent, p.sworld.defs[d].node)).collect();
        HostTyped {
            tcx: p.tcx.clone(),
            typed: sess.typed.clone(),
            sig_consts: sess.sig_consts.clone(),
            verdicts,
            n_real: n_real as u32,
            n_defs: p.sworld.defs.len() as u32,
            synth,
        }
    });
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
    };
    let root_const: Vec<bool> = roots.iter().map(|&d| is_const(&p.sworld, d)).collect();
    let shards = std::env::var("CONCORDE_LOWER_SHARDS").ok().and_then(|v| v.parse().ok()).unwrap_or(LOWER_SHARDS);
    let lo = concorde_lower::Opts {
        roots,
        keep_going: cfg.keep_going,
        shards,
        threads: cfg.threads,
        import_check: Some(crate::codegen::missing_of),
    };
    crate::repeat::lower_repeat(&env, &sess, prov, &world.ctx, &lo);
    let span = trace::span("lower");
    let (m, mut ls) = concorde_lower::lower_all(env, sess, prov, m, &lo)?;
    let missing = ls.missing_imports.take();
    drop(span);
    sc.stage(&format!("lower (all roots + instances) [cpu, {shards} shards]"), ms(t));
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
    // The Metal context stays here (code generation may run on the GPU); it is forgotten at the end.
    let (mut gpu, rest) = world.into_parts();
    // The macro host of a shared world gives the expander and the loader's output back to the front (the rest of its
    // world is freed on a thread of its own).
    let mut kept = None;
    let world = if keep {
        kept = Some(rest.into_front());
        None
    } else if free_world() {
        Some(SendWorld(rest))
    } else {
        std::mem::forget(rest);
        None
    };
    // The large blocks' reservations are trimmed to what they hold on a thread of its own while codegen runs: the
    // kernel's teardown at exit walks the whole range of every mapping with touched pages (docs/SPEED.md, "Exit").
    // `CONCORDE_TRIM=0` leaves them.
    let trim = !keep && std::env::var_os("CONCORDE_TRIM").is_none_or(|v| v != "0");
    if trim {
        std::thread::spawn(|| {
            // At the pool workers' class (`Utility`): codegen is short (about 6 ms for std hello since dead-stripping),
            // and what this and the world's freeing have not done by the exit is left to the kernel's teardown (at
            // `Background` they ended after codegen and the teardown grew by 7 ms; docs/SPEED.md, "Dead-stripping").
            concorde_cpu::Qos::Utility.set_current();
            let _s = trace::span("trim the large blocks' reservations");
            concorde_cpu::big::trim()
        });
    }
    if let Some(w) = world {
        std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            let s = trace::span("free the front's world");
            w.free();
            drop(s);
            // The large blocks the world held went to the allocator's cache: unmapped too.
            if trim {
                let _s = trace::span("trim the blocks the world held");
                concorde_cpu::big::trim();
            }
        });
    }
    let mut m = m;
    let t = Instant::now();
    let span = trace::span("codegen");
    let paths = &p.facts.paths;
    // The scoreboard's account of lowering's stubs (about 2 ms for std hello's 3.7k: their reasons normalized, the roots
    // by function) is made on a thread of its own while codegen runs.
    let (cg, lowered) = std::thread::scope(|scope| {
        let h = scope.spawn(|| {
            let _s = trace::span("scoreboard: lowering's stubs");
            Score::of_lowering(&ls, root_const)
        });
        let cg = || {
            // The `-l`s and `-L`s of the library crates' manifests too.
            let names: Vec<String> =
                cfg.libs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.link)).chain(&ls.link_libs).cloned().collect();
            let dirs: Vec<String> =
                cfg.lib_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.search)).cloned().collect();
            let libs = crate::native::NativeLibs::find(&names, &dirs)?;
            let mut rejected = crate::codegen::check_imports(&mut m, &ls, paths, cfg.keep_going, missing, &libs)?;
            let t_imports = ms(t);
            let mut runs = vec![];
            rejected.extend(crate::codegen::compile(
                &mut m,
                &cfg.out,
                &ls,
                paths,
                cfg.keep_going,
                &mut runs,
                &mut gpu,
            )?);
            Ok::<_, String>((rejected, t_imports, runs))
        };
        (cg(), h.join().expect("scoreboard thread"))
    });
    sc.take_lowering(lowered);
    let (rejected, t_imports, runs) = cg?;
    sc.take_rejected(&rejected, &ls, paths);
    sc.stage("codegen + link + sign (cpu)", ms(t));
    drop(span);
    sc.stage_sub("imports libSystem lacks (stubs)", t_imports);
    for (i, r) in runs.iter().enumerate() {
        sc.stage_sub(&format!("back end run {} (then stubs what it rejected)", i + 1), *r);
    }
    sc.out_bytes = std::fs::metadata(&cfg.out).map_or(0, |m| m.len());
    // The process ends here: freeing the tables and the module would cost several ms (std hello world).
    std::mem::forget((m, p.facts, p.sworld));
    let keep = match kept {
        Some((ex, ld)) => Some((gpu, ld, ex)),
        None => {
            std::mem::forget(gpu);
            None
        }
    };
    Ok(BackOut { user_files, keep, typed: typed_out })
}

/// Development aid (`CONCORDE_BODY_HASH=1`, beside prep's hashes of the bodies): hashes of the interner, the installed
/// param envs and the typed results, to check that a change to the scheduling of the env table or the check leaves
/// them byte-identical.
fn fingerprint<'a>(
    at: &str,
    tcx: &concorde_ty::solve_cpu::Tcx,
    w: &concorde_ty::solve_cpu::World,
    typed: impl Iterator<Item = &'a concorde_check::typed::TypedBody>,
) {
    use std::hash::{Hash, Hasher};
    if std::env::var_os("CONCORDE_BODY_HASH").is_none() {
        return;
    }
    let h = |f: &dyn Fn(&mut std::collections::hash_map::DefaultHasher)| {
        let mut s = std::collections::hash_map::DefaultHasher::new();
        f(&mut s);
        s.finish()
    };
    let ents = h(&|s| tcx.ents.hash(s));
    let pool = h(&|s| tcx.pool.hash(s));
    let mut env_of: Vec<(u32, u32)> = w.env_of.iter().map(|(&k, &v)| (k, v)).collect();
    env_of.sort_unstable();
    let envs = h(&|s| (&w.envs, &env_of).hash(s));
    let (mut n, mut s) = (0, std::collections::hash_map::DefaultHasher::new());
    for tb in typed {
        n += 1;
        // Messages name closure stand-in defs by a process-wide counter (timing-dependent): only their presence.
        (tb.def, &tb.ty, &tb.pexp, &tb.bm, &tb.params, tb.ret, tb.unsupported.is_some()).hash(&mut s);
        let mut c: Vec<_> = tb.callee.iter().collect();
        c.sort_unstable();
        c.hash(&mut s);
        let mut c: Vec<_> = tb.coerce_to.iter().collect();
        c.sort_unstable();
        c.hash(&mut s);
    }
    let res = s.finish();
    eprintln!(
        "[hash] {at}: types {} {ents:016x} pool {} {pool:016x} envs {} {envs:016x} typed {} {res:016x}",
        tcx.ents.len(),
        tcx.pool.len(),
        w.envs.len(),
        n
    );
}

/// Development aid (`CONCORDE_CHECK_REPEAT=N[,threads..]` with `CONCORDE_ENV_TABLE=first`, so the check starts on the
/// final world): before the real check, checks copies of `bodies` N times per thread count (default the build's) and
/// prints each run's wall time and a hash of everything the results hold (every field of every typed body, the
/// interner they are in), so a change to the checker's machinery can be timed alone and shown to give the same results.
fn check_repeat(
    f: &concorde_check::facts::Facts,
    w: &concorde_ty::solve_cpu::World,
    tcx: &concorde_ty::solve_cpu::Tcx,
    bodies: &[concorde_check::ast::Body],
    threads: usize,
) {
    use std::hash::{Hash, Hasher};
    let Ok(v) = std::env::var("CONCORDE_CHECK_REPEAT") else { return };
    let mut it = v.split(',').map(|x| x.trim().parse::<usize>().unwrap_or(0));
    let n = it.next().unwrap_or(0);
    let mut ts: Vec<usize> = it.filter(|&t| t > 0).collect();
    if ts.is_empty() {
        ts.push(threads);
    }
    let (wn, wb) = wave_sizes();
    for &t in &ts {
        let (mut walls, mut cpus) = (vec![], vec![]);
        for i in 0..n {
            let copy = bodies.to_vec();
            let c0 = cpu_ms();
            let t0 = Instant::now();
            let (tr, sh, dst) = run_typed_shared(f, w, tcx, copy, t, wn, wb, None, None);
            let wall = ms(t0);
            let cpu = cpu_ms() - c0;
            walls.push(wall);
            cpus.push(cpu);
            let mut s = std::collections::hash_map::DefaultHasher::new();
            (&dst.ents, &dst.pool).hash(&mut s);
            for tb in &sh.ordered {
                (tb.def, &tb.ty, &tb.pexp, &tb.bm, &tb.params, tb.ret, tb.unsupported.is_some()).hash(&mut s);
                let mut c: Vec<_> = tb.callee.iter().collect();
                c.sort_unstable();
                c.hash(&mut s);
                let mut c: Vec<_> = tb.coerce_to.iter().collect();
                c.sort_unstable();
                c.hash(&mut s);
                let mut c: Vec<_> = tb.padj.iter().collect();
                c.sort_unstable();
                c.hash(&mut s);
                let mut c: Vec<_> = tb.pderef.iter().collect();
                c.sort_unstable();
                c.hash(&mut s);
                let mut c: Vec<(u32, String)> = tb.adj.iter().map(|(k, a)| (*k, format!("{a:?}"))).collect();
                c.sort_unstable();
                c.hash(&mut s);
                for cl in &tb.closures {
                    (cl.def, cl.node, cl.kind, cl.ty, &cl.params, cl.ret).hash(&mut s);
                    for cap in &cl.caps {
                        (cap.var, format!("{:?}", cap.projs), cap.kind, cap.place_ty, cap.field_ty).hash(&mut s);
                    }
                }
                tb.body.len().hash(&mut s);
            }
            for v in &tr.verdicts {
                format!("{v:?}").hash(&mut s);
            }
            eprintln!(
                "[repeat] threads {t} run {i}: {wall:.2} ms (check {:.2}, cpu {cpu:.1}), {} results, types {} pool {}, \
                 hash {:016x}",
                tr.check_ms,
                sh.ordered.len(),
                dst.ents.len(),
                dst.pool.len(),
                s.finish()
            );
            drop((tr, sh, dst));
            // The check's own leftovers (the interner it replaced, the emptied bodies) are freed on threads of their own.
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        cpus.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if !walls.is_empty() {
            eprintln!(
                "[repeat] threads {t}: wall min {:.2} median {:.2} max {:.2} ms, cpu min {:.1} median {:.1} ms, {} runs",
                walls[0],
                walls[walls.len() / 2],
                walls[walls.len() - 1],
                cpus[0],
                cpus[cpus.len() / 2],
                walls.len()
            );
        }
    }
}

/// The capacity of the module lowering merges into.
pub(crate) const LOWER_CAPS: Caps = Caps { ops: 1 << 25, funcs: 1 << 20, blocks: 1 << 23 };

/// Lowering's module, made on the driver thread (which holds the Metal context) while the check runs on its own.
/// Empty when the check did not run beside.
#[derive(Default)]
struct Ahead {
    module: Option<ModuleBuf>,
}

impl Ahead {
    fn make(ctx: &concorde_gpu::MetalContext) -> Ahead {
        let _span = trace::span("lowering's module (beside the check)");
        Ahead { module: ModuleBuf::new(ctx, LOWER_CAPS).ok() }
    }
}

/// User and system time of the process so far (ms).
pub(crate) fn cpu_ms() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `getrusage` fills the struct it is given.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 * 1e3 + t.tv_usec as f64 / 1e3;
    tv(ru.ru_utime) + tv(ru.ru_stime)
}

/// The CPU type check (`run_typed_shared`, the env table taken from `later` when given), with lowering's ADT table built
/// meanwhile on a thread of its own (from `inputs`: it needs only the dump and the solver world). Returns the check's results (shared,
/// as the session takes them) and interner, and the ADT table with the time it took.
fn check_cpu<'w>(
    f: &'w concorde_check::facts::Facts,
    inputs: AdtInputs<'w>,
    tcx: &'w concorde_ty::solve_cpu::Tcx,
    bodies: Vec<concorde_check::ast::Body>,
    threads: usize,
    later: Option<&'w EnvLater>,
    after: Option<&AfterImport<'w>>,
) -> ((concorde_check::exec::TypedRun, Shared, concorde_ty::solve_cpu::Tcx), (concorde_layout::AdtTable, f64)) {
    let w = inputs.1;
    std::thread::scope(|scope| {
        let adts = scope.spawn(move || {
            let t = Instant::now();
            let _s = trace::span("ADT table");
            (inputs.build(), ms(t))
        });
        let (wn, wb) = wave_sizes();
        let r = run_typed_shared(f, w, tcx, bodies, threads, wn, wb, later, after);
        (r, adts.join().expect("ADT table thread"))
    })
}

/// The type check with the item rules of every round on the GPU (`concorde_check::gpu::lockstep`): the results, or
/// the bodies back if the GPU cannot be set up (the CPU then checks everything).
fn check_gpu(
    f: &concorde_check::facts::Facts,
    w: &concorde_ty::solve_cpu::World,
    tcx: &mut concorde_ty::solve_cpu::Tcx,
    bodies: Vec<concorde_check::ast::Body>,
    threads: usize,
    sc: &mut Score,
) -> (Option<concorde_check::exec::TypedRun>, Vec<concorde_check::ast::Body>) {
    let opts = concorde_check::gpu::lockstep::Opts::from_env();
    let (wn, wb) = wave_sizes();
    match concorde_check::gpu::lockstep::run_typed_gpu(f, w, tcx, bodies, threads, wn, wb, opts) {
        Ok((r, rec, gs)) => {
            sc.notes.push(format!(
                "check on the GPU: {:.1} ms GPU in {} command buffers ({} submissions, {} items, {} chunk rounds), \
                 setup {:.1} ms, workers busy {:.1} ms and waiting {:.1} ms summed, {} chunks redone on the CPU{}",
                gs.gpu_ms,
                gs.cmd_buffers,
                gs.submits,
                gs.items,
                rec.rounds,
                gs.setup_ms,
                gs.cpu_ms,
                gs.wait_ms,
                gs.cpu_chunks,
                gs.error.map(|e| format!(", GPU error (rest decided on the CPU): {e}")).unwrap_or_default()
            ));
            if opts.verify {
                sc.notes.push(format!(
                    "check on the GPU, verified: {} item records, {} differ from the twin",
                    rec.verify[0], rec.verify[1]
                ));
            }
            (Some(r), vec![])
        }
        Err((b, e)) => {
            sc.notes.push(format!("check: no GPU ({e}), checked on the CPU"));
            (None, b)
        }
    }
}

/// What the ADT table is built from, sent to the thread that builds it (and with the type check to the thread that runs
/// it beside the signature consts' preparation).
#[derive(Clone, Copy)]
struct AdtInputs<'a>(&'a concorde_ty::dump::Dump<'a>, &'a concorde_ty::solve_cpu::World);

// SAFETY: the dump views Metal buffers (not `Sync`), but nothing writes them or the solver world while the type check
// runs; the ADT table's thread and the signature consts' preparation only read them (as the lowering shards do,
// `concorde-lower/src/shards.rs`), and the Metal context stays with the driver thread.
unsafe impl Send for AdtInputs<'_> {}

impl AdtInputs<'_> {
    fn build(self) -> concorde_layout::AdtTable {
        concorde_layout::AdtTable::build(self.0, self.1)
    }
}

/// The crate index of each of the library crates `libs` (by their index in `LoadOptions::libs`, after the std graph)
/// among the crates the front kept (those with a loaded root; an empty root file has none).
fn lib_crates(ld: &concorde_load::Loaded, libs: &[(usize, &crate::libs::Manifest)]) -> Vec<Option<u32>> {
    let loaded =
        |c: &concorde_load::output::CrateRow| c.root_file != u32::MAX && ld.file_node[c.root_file as usize] != u32::MAX;
    let n_std = concorde_load::graph::STD_GRAPH.len();
    libs.iter()
        .map(|&(i, _)| {
            let id = n_std + i;
            ld.crates.get(id).filter(|c| loaded(c)).map(|_| ld.crates[..id].iter().filter(|c| loaded(c)).count() as u32)
        })
        .collect()
}

/// The crate index of the user crate: the last one the loader added.
fn user_crate(dump: &concorde_ty::dump::Dump<'_>) -> Result<u32, String> {
    let n = dump.c.specs.len();
    if n == 0 {
        return Err("no crates".into());
    }
    Ok(n as u32 - 1)
}

/// Development aid (`CONCORDE_SHOW=path-substring`): the typed bodies whose def path contains the pattern, node by
/// node with their types.
fn show<'a>(
    f: &concorde_check::facts::Facts,
    tcx: &concorde_ty::solve_cpu::Tcx,
    typed: impl Iterator<Item = &'a concorde_check::typed::TypedBody>,
    verdicts: &[Verdict],
    pat: &str,
) {
    let pr = concorde_ty::print::Printer::new(tcx.view(), f);
    for (tb, v) in typed.zip(verdicts) {
        let path = f.paths.get(tb.def as usize).map_or("", |s| s.as_str());
        if !path.contains(pat) {
            continue;
        }
        eprintln!("== {path}: {v:?}");
        for n in 0..tb.body.len() {
            let mut depth = 0;
            let mut a = tb.body.parent[n];
            while a != u32::MAX && depth < 64 {
                depth += 1;
                a = tb.body.parent[a as usize];
            }
            let t = tb.ty.get(n).copied().unwrap_or(0);
            let ts = if t == 0 || t == u32::MAX { String::new() } else { pr.ty(t) };
            eprintln!("  {n:4} {:w$}{} : {ts}", "", concorde_syntax::ast::kind_name(tb.body.kind[n]), w = depth * 2);
        }
    }
}

/// Whether `src` has `extern crate <name>` (any whitespace between the words).
fn names_extern_crate(src: &str, name: &str) -> bool {
    let words: Vec<&str> = src.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|w| !w.is_empty()).collect();
    words.windows(3).any(|w| w == ["extern", "crate", name])
}
