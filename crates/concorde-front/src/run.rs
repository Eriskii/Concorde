//! The driver: every stage once, in order, with a wall-clock breakdown.

use crate::adapt::{self, CrateMap};
use crate::cfgattr::CfgAttrStats;
use crate::errors::{load_syntax_errors, missing_modules, syntax_errors};
use crate::inputs::Staged;
use crate::splice::{self, Merged};
use crate::upload;
pub use crate::world::{HostBack, ShareOpts};
use crate::world::{Tail, world_of};
use concorde_cpu::trace;
use concorde_expand::driver::{Diag, Expander};
use concorde_expand::syntax_glue::Syn;
use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_load::{LibCrate, LoadOptions, Loaded, Loader, TargetSpec, UserCrate};
use concorde_resolve::Resolved;
use concorde_ty::Lowered;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Options {
    /// `<sysroot>/lib/rustlib/src/rust/library`.
    pub library: PathBuf,
    pub user: Option<UserCrate>,
    /// The user crate's root file as named on the command line (`file!`), when it differs from `user`'s `root`.
    pub user_given: Option<String>,
    /// Library crates compiled from source with the user crate (`LoadOptions::libs`), the root file of each as named
    /// on its command line (`file!`), and the libraries the user crate names (`LoadOptions::user_externs`).
    pub libs: Vec<LibCrate>,
    pub libs_given: Vec<String>,
    pub user_externs: Vec<(String, usize)>,
    /// Load libtest too (`LoadOptions::test`): the user crate says `extern crate test`, or is built with `--test`.
    pub test: bool,
    /// Load `proc_macro` and `rustc_literal_escaper` too (`LoadOptions::proc_macro`): a crate says `extern crate
    /// proc_macro`, or the build is a proc-macro host (docs/ARCHITECTURE.md, "Proc macros").
    pub proc_macro: bool,
    /// The program's proc macros (`concorde_expand::procmacro`): the running host and the stub crate of each
    /// proc-macro crate (by its index in `libs`).
    pub pm: Option<concorde_expand::procmacro::PmSetup>,
    /// A macro host's build: the proc-macro crates among `libs` (indices), which get their macro lists.
    pub pm_host_crates: Vec<usize>,
    /// A macro host's build: where its macro list goes as soon as the item rounds made it (`(position in
    /// pm_host_crates, macro)`), so the program's build can start while the host is still being built.
    pub pm_decls: Option<std::sync::mpsc::Sender<Vec<(u32, concorde_expand::procmacro::PmDecl)>>>,
    /// `--test`: the user crate gets libtest's harness (`Expander::expand_test_harness`); `Some(abort)`, `abort` for
    /// `-C panic=abort` with `-Z panic-abort-tests` (libtest's `test_main_static_abort`).
    pub harness: Option<bool>,
    /// Leave `core_arch` / `core_simd` unread. Off by default: every build compiles the whole std graph; for tools and
    /// tests only.
    pub lazy: bool,
    /// Parse and expand every body here, put the bodies into the resolver's arena (`bodies.rs`), so items declared
    /// inside bodies get DefIds, and resolve every path of every body on the GPU (`Resolved::resolve_bodies`): the
    /// records go to `World::bodies`, and those of type paths into the header path table before collect, so the
    /// headers of items declared inside bodies resolve.
    pub bodies: bool,
    /// With `bodies`: skip eagerly parsing, macro-expanding, and splicing pure-expression, item-free `FN_BODY` (incl.
    /// `DeferKind::Rules`/`DeferKind::Derive`) and `CONST_INIT` leaves of std-graph and Cargo registry crates (leaving
    /// their token ranges intact in `Expander` for lock-free on-demand materialization via
    /// `Expander::parse_lazy_body_ro`). 100% of user and local library crates, nested items inside bodies, and
    /// item/use/macro/semantic-attr-bearing bodies stay eager.
    pub lazy_std_bodies: bool,
    /// With `bodies`: leave every body's paths to the caller (`World::body_paths`, on the thread that owns the Metal
    /// context, about 20 ms of GPU time with the CPU idle), which can build the solver world and its tables on other
    /// threads meanwhile (`concorde_check::prep::prepare_world_beside`). The front still runs the header pass, so
    /// collect's tables are final; `Front::body_paths` and `World::bodies` stay `None` until the caller fills them.
    pub defer_body_paths: bool,
    /// Worker threads of the loader and of the expansion parser (0: the loader's default, and the parser on the
    /// process-wide pool the expander uses).
    pub threads: usize,
    pub max_rounds: usize,
    /// Target triple / platform spec (`LoadOptions::target`). Defaults to `TargetSpec::HOST`.
    pub target: TargetSpec,
    /// A program's world shared with its macro host (`run_shared`; docs/ARCHITECTURE.md, "Proc macros").
    pub share: Option<ShareOpts>,
    /// Registers backend-specific GPU kernels (e.g. x86_64 codegen) before the front prewarms its pipelines.
    pub register_gpu: Option<fn(&mut concorde_gpu::MetalContext) -> Result<(), String>>,
}

impl Options {
    pub fn new(library: impl Into<PathBuf>) -> Options {
        Options {
            library: library.into(),
            user: None,
            user_given: None,
            libs: vec![],
            libs_given: vec![],
            user_externs: vec![],
            test: false,
            proc_macro: false,
            pm: None,
            pm_host_crates: vec![],
            pm_decls: None,
            harness: None,
            lazy: false,
            bodies: false,
            lazy_std_bodies: false,
            defer_body_paths: false,
            threads: 0,
            max_rounds: 200,
            target: TargetSpec::HOST,
            share: None,
            register_gpu: None,
        }
    }
}

/// Milliseconds since process start (`t0`) at the end of each stage, and the duration of each.
#[derive(Clone, Debug, Default)]
pub struct Timings {
    /// Waiting for the parser grammar for expansion outputs, which is built on a helper thread during the load.
    pub wait_helpers: f64,
    /// `MetalContext::empty` (blocks until the boot device exists) and declaring the libraries.
    pub ctx: f64,
    pub load: f64,
    pub adapt: f64,
    pub expand: f64,
    /// Parsing and expanding every body (`Options::bodies`).
    pub bodies: f64,
    /// The splice, `cfg_attr` included.
    pub splice: f64,
    pub stage: f64,
    /// Waiting for the token copies after the splice finished.
    pub overlap_wait: f64,
    pub resolve: f64,
    /// The body resolver's header pass and its merge into the header path table (`Options::defer_body_paths`).
    pub head_resolve: f64,
    /// Resolving the paths of every body and merging those of type paths into the header table (`Options::bodies`
    /// without the deferral).
    pub body_resolve: f64,
    pub collect: f64,
    /// Waiting for `run_with`'s side job after collect.
    pub side_wait: f64,
    /// A world shared with the macro host (`run_shared`): the host's build and start, between the two worlds.
    pub host: f64,
    pub total: f64,
}

impl Timings {
    pub fn report(&self) -> String {
        format!(
            "load {:.1} | adapt {:.1} | expand {:.1} | bodies {:.1} | splice {:.1} | upload {:.1} (+{:.1} wait) | resolve {:.1} | \
             header paths {:.1} | body paths {:.1} | collect {:.1} | side-wait {:.1} | ctx {:.1} | grammar-wait {:.1} | \
             host {:.1} | total {:.1} ms",
            self.load, self.adapt, self.expand, self.bodies, self.splice, self.stage, self.overlap_wait,
            self.resolve, self.head_resolve, self.body_resolve, self.collect, self.side_wait, self.ctx,
            self.wait_helpers, self.host, self.total
        )
    }
}

pub struct Front {
    pub ctx: MetalContext,
    pub ld: Loaded,
    pub map: CrateMap,
    pub ex: Expander,
    pub merged: Merged,
    pub staged: Staged,
    pub resolved: Resolved,
    pub lowered: Lowered,
    pub cfg_attr: CfgAttrStats,
    pub rounds: usize,
    /// The resolved paths of every body (`Options::bodies`), keyed by the leaves of `Merged::body_leaves`. `None` with
    /// `Options::defer_body_paths` (`World::body_paths` makes them).
    pub body_paths: Option<concorde_resolve::bodies::BodyRes>,
    /// `Options::defer_body_paths` left every body's paths to the caller.
    pub body_paths_deferred: bool,
    /// With the deferral, every body's paths queued behind collect (`chain.rs`): `World::body_paths` waits for them.
    pub body_paths_pending: Option<concorde_resolve::chained::BodiesBegun>,
    /// The body leaves whose paths `World::body_paths` makes when not all of `Merged::body_leaves`
    /// (`ShareOpts::own_bodies_only`).
    pub path_leaves: Option<Vec<u32>>,
    /// Calls the expander could not resolve (nothing found for their macro name).
    pub unresolved_calls: usize,
    pub diags: Vec<Diag>,
    pub timings: Timings,
}

/// Room for what expansion adds, in tenths of the loaded count: `(allocated, faulted in)`.
#[derive(Clone, Copy)]
pub(crate) struct Growth {
    pub(crate) nodes: (usize, usize),
    pub(crate) toks: (usize, usize),
}

pub(crate) fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Bytes of the CPU parser's buffers kept for reuse during the item rounds and the bodies, at most.
const RECYCLE_CAP: usize = 256 << 20;

/// `PageBuf` recycling while it lives (also when a stage fails in between).
pub(crate) struct Recycling;

impl Recycling {
    pub(crate) fn start() -> Recycling {
        concorde_cpu::recycle_start(RECYCLE_CAP);
        Recycling
    }
}

impl Drop for Recycling {
    fn drop(&mut self) {
        concorde_cpu::recycle_stop();
    }
}

/// Runs the whole front half. `t0` is the process start (for the total).
pub fn run(opts: &Options, t0: Instant) -> Result<Front, String> {
    run_with(opts, t0, |_| ()).map(|(f, ())| f)
}

/// `run`, and `side` over the final expander on a thread of its own, from the end of the splice until the end of collect:
/// resolve, body paths (or the header pass) and collect run meanwhile, mostly waiting for the GPU (`side.rs`).
pub fn run_with<R: Send>(
    opts: &Options,
    t0: Instant,
    side: impl Fn(&Expander) -> R + Sync,
) -> Result<(Front, R), String> {
    run_impl(opts, t0, &|ex: &Expander, _| side(ex), None::<fn(Front, R) -> Result<HostBack, String>>)
}

/// A program and its macro host in one world (`Options::share`, docs/ARCHITECTURE.md, "Proc macros"): one load and one
/// expander for the std graph, the host's crates and the program's. The host's crates expand first while the program's
/// wait; their macro lists fill the stub crates (`Expander::pm_fill`); the program's crates expand but their proc macros;
/// the bodies of every crate that cannot see a proc macro's output are parsed and expanded. Then `host` gets the host's
/// world (every crate up to the host's root: the same nodes and defs as in the whole world, which ends with the
/// program's crates) with `side`'s result over it, builds and starts the host, and gives back the context, the loader's
/// output and the expander. The program's proc macros then expand on the host, the remaining bodies are parsed, and
/// the whole world is returned as `run_with` returns it. `side`'s second argument is the first crate whose bodies the
/// world needs flat (`ShareOpts::own_bodies_only`), `None` for all.
pub fn run_shared<R: Send>(
    opts: &Options,
    t0: Instant,
    side: impl Fn(&Expander, Option<u16>) -> R + Sync,
    host: impl FnOnce(Front, R) -> Result<HostBack, String>,
) -> Result<(Front, R), String> {
    if opts.share.is_none() || opts.pm.is_none() {
        return Err("run_shared: no shared world in the options".into());
    }
    run_impl(opts, t0, &side, Some(host))
}

/// Loads the crates `opts` names, reusing the process-wide `Loader` pool when `opts.threads == 0`.
pub(crate) fn load(opts: &Options) -> Result<Loaded, String> {
    let mut lo = LoadOptions::new(&opts.library);
    lo.user = opts.user.clone();
    lo.libs = opts.libs.clone();
    lo.user_externs = opts.user_externs.clone();
    lo.lazy = opts.lazy;
    lo.test = opts.test;
    lo.proc_macro = opts.proc_macro;
    lo.target = opts.target;
    if opts.threads == 0 {
        Loader::shared().load(lo)
    } else {
        Loader::new(opts.threads)?.load(lo)
    }
}

/// What the expander takes from `opts` besides the loaded crates: the names the user's and the libraries' roots were
/// given, the libraries' sealed environments and the proc macros; beside a macro host's build (`beside`), a pool of its
/// own.
pub(crate) fn configure(opts: &Options, map: &CrateMap, ex: &mut Expander, beside: bool) {
    if beside {
        // Not the shared pool, which the host's build uses (one job at a time). Cached per process (no leak).
        static BESIDE_POOL: std::sync::OnceLock<concorde_cpu::Pool> = std::sync::OnceLock::new();
        let n = if opts.threads == 0 {
            concorde_cpu::Capabilities::global().cpu_threads.max(1)
        } else {
            opts.threads
        };
        ex.pool = BESIDE_POOL.get_or_init(|| concorde_cpu::Pool::new(n));
    }
    ex.user_root = opts.user.as_ref().zip(opts.user_given.clone()).map(|(u, g)| (u.root.clone(), g));
    ex.lib_roots = opts.libs.iter().zip(&opts.libs_given).map(|(l, g)| (l.krate.root.clone(), g.clone())).collect();
    // A library's `env!` reads the environment of its own build (its manifest), not this process's.
    ex.env_sealed = (0..opts.libs.len()).filter_map(|i| map.lib(i)).collect();
    // Proc macros: the stub crates' macros go to the host.
    if let Some(pm) = &opts.pm {
        let crates = pm.crates.iter().filter_map(|(i, d)| Some((map.lib(*i)?, d.clone()))).collect();
        ex.pm_setup(pm.host.clone(), crates);
    }
}

/// The macro lists of the proc-macro crates of a host build (`Options::pm_host_crates`).
pub(crate) fn host_decls(
    opts: &Options,
    map: &CrateMap,
    ex: &mut Expander,
    syn: &mut Syn,
) -> Result<Vec<(u32, concorde_expand::procmacro::PmDecl)>, String> {
    let krates: Vec<u16> = opts.pm_host_crates.iter().filter_map(|&i| map.lib(i)).collect();
    ex.expand_proc_macro_decls(syn, &krates)
}

/// A shared world (`run_shared`) once the host's crates are expanded: their macro lists fill the stub crates
/// (`Expander::pm_fill`), the program's files (crates from `lo` on) are scanned again for attribute macros, whose
/// names are known now, and the lists go to `Options::pm_decls`.
fn fill_stubs(
    opts: &Options,
    sh: &ShareOpts,
    ld: &Loaded,
    map: &CrateMap,
    ex: &mut Expander,
    syn: &mut Syn,
    lo: u16,
) -> Result<(), String> {
    let decls = host_decls(opts, map, ex, syn)?;
    let fills: Vec<(u16, Vec<concorde_expand::procmacro::PmDecl>)> = sh
        .stubs
        .iter()
        .filter_map(|&(lib, j)| {
            Some((map.lib(lib)?, decls.iter().filter(|d| d.0 == j as u32).map(|d| d.1.clone()).collect()))
        })
        .collect();
    let scan: Vec<(usize, usize)> = ld
        .files
        .iter()
        .enumerate()
        .filter(|(_, f)| map.to_ex.get(f.crate_id as usize).is_some_and(|&c| c != u32::MAX && c >= lo as u32))
        .map(|(i, _)| ld.file_node[i])
        .filter(|&r| r != u32::MAX && (r as usize) < ex.arena.len())
        .map(|r| (r as usize, ex.arena.end(r as usize)))
        .collect();
    ex.pm_fill(syn, fills, &scan)?;
    if let Some(tx) = &opts.pm_decls {
        let _ = tx.send(decls);
    }
    Ok(())
}

/// `--test`: the harness of the crate under test, the user crate (the last one loaded; the libraries before it are user
/// crates too, and an empty root file has a `FILE` node of its own, `adapt::empty_user_root`). Returns its expander id.
pub(crate) fn test_harness(ld: &Loaded, map: &CrateMap, ex: &mut Expander, syn: &mut Syn, abort: bool) -> Result<u16, String> {
    let _span = trace::span("front: test harness");
    let user =
        ld.crates.iter().rposition(|c| c.user).map(|c| map.to_ex[c]).filter(|&c| c != concorde_expand::arena::NONE);
    let krate = user.ok_or("--test: no crate under test")? as u16;
    ex.expand_test_harness(syn, concorde_expand::driver::HarnessCfg { krate, abort })?;
    Ok(krate)
}

/// Joins the background prefault threads (already finished during item expansion) and submits the non-blocking
/// residency batch for the spliced arena columns and token buffers so the GPU wires them while `bodies` runs.
pub(crate) fn finish_tail(
    ctx: &MetalContext,
    pending: &mut Option<(splice::Prefault, upload::PrefaultToks, Option<concorde_gpu::PendingBatch>)>,
    reserve: &mut Option<concorde_ty::Reserve>,
    tail: &mut Option<Tail>,
) -> Result<(), String> {
    let Some((prefault, prefault_toks, warm_tables)) = pending.take() else {
        return Ok(());
    };
    let (cols, tb) = (prefault.join(), prefault_toks.join());
    let warm = match warm_tables {
        Some(wt) => {
            let (tw, tbytes) = tb.columns();
            let words: Vec<&GpuBuffer<u32>> = cols.columns().into_iter().chain(tw).collect();
            let w = upload::make_resident(ctx, &words, &tbytes, &[])?;
            drop(words);
            Some((w, wt))
        }
        None => None,
    };
    *tail = Some(Tail { cols, tb, reserve: reserve.take(), warm });
    Ok(())
}

fn run_impl<R: Send, S: Fn(&Expander, Option<u16>) -> R + Sync, H: FnOnce(Front, R) -> Result<HostBack, String>>(
    opts: &Options,
    t0: Instant,
    side: &S,
    mut host: Option<H>,
) -> Result<(Front, R), String> {
    let mut tm = Timings::default();
    // Helper: the expansion parser's grammar (the Metal device is created by `concorde_gpu::boot_at_start!` in a binary
    // that opts in; otherwise `MetalContext::empty` creates it on first use, below).
    let threads = opts.threads;
    let syn_thread = std::thread::spawn(move || if threads == 0 { Syn::shared() } else { Syn::new(threads) });
    let defer_gpu_lock = std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1");
    // Pre-warm the loader's GPU co-lexer asynchronously when the GPU device is already ready so large files offload
    // immediately without stalling `load()`. Skip under burst-locked `CONCORDE_DEFER_GPU_LOCK=1` (concurrent `build.rs`).
    if concorde_cpu::Capabilities::global().has_gpu() && !defer_gpu_lock {
        concorde_load::prewarm_gpu_lexer();
    }
    // A program with proc macros runs its front beside its macro host's build, which it waits for: until its proc
    // macros' turn its threads take the cores the host's build leaves (`Utility`, pools of its own). In a world shared
    // with the host there is no other build: the host's is this front's first part.
    let beside = opts.pm.is_some() && opts.share.is_none();
    if beside {
        concorde_cpu::set_beside(true);
    }

    let t = Instant::now();
    let span = trace::span("front: load");
    let mut ld = load(opts)?;
    tm.load = ms(t);
    drop(span);
    if trace::front("")
        && let Some(st) = &ld.stats.stream
    {
        let th = st.threads.max(1) as f64;
        eprintln!(
            "[front] load {:.1} ms (job {:.1} files_done {:.1} | {th:.0}T avg: read {:.1} lex {:.1} trees {:.1} walk {:.1} kids {:.1} graph {:.1} parse {:.1} analyze {:.1} place {:.1} idle {:.1} | merge {:.1} tables {:.1} | gpu_lex_files {} | placed now/late {}/{})",
            tm.load,
            st.job_ms,
            st.files_done_ms,
            st.read_ms / th,
            st.lex_ms / th,
            st.trees_ms / th,
            st.walk_ms / th,
            st.kids_ms / th,
            st.graph_ms / th,
            st.parse_ms / th,
            st.analyze_ms / th,
            st.place_ms / th,
            st.idle_ms / th,
            st.merge_ms,
            st.tables_ms,
            concorde_load::gpu_lex_files_count(),
            st.placed_now,
            st.placed_late,
        );
    }
    load_syntax_errors(&ld)?;

    // The device exists by now (it was created while the loader ran). The splice's destination columns are allocated
    // at an upper bound and their pages faulted in on a helper thread during the expansion.
    let w = Instant::now();
    let span = trace::span("front: context");
    let mut ctx = MetalContext::empty()?;
    let caps = concorde_cpu::Capabilities::global();
    concorde_resolve::register(&mut ctx)?;
    concorde_ty::register(&mut ctx)?;
    if let Some(register) = opts.register_gpu {
        register(&mut ctx)?;
    }
    // WebGPU compiles pipelines lazily and serially on first bind; warm the registered stage kernels in parallel
    // while the front's CPU expansion still lies ahead. (Metal's boot constructor already prewarms its libraries.)
    #[cfg(not(target_vendor = "apple"))]
    ctx.prewarm_all()?;
    // Keep the GPU awake across the front's residency, body-parse, resolve, and collect commits unless
    // `CONCORDE_DEFER_GPU_LOCK=1` is set (concurrent Cargo `build_script_build` processes only hold the cross-process
    // GPU lock during short GPU bursts — `early` body parse and `resolve + collect` — releasing it immediately while
    // CPU expansion, body macros, and splice run).
    let mut awake =
        if caps.has_gpu() && !defer_gpu_lock { Some(concorde_gpu::awake::Awake::start(&mut ctx)?) } else { None };
    tm.ctx = ms(w);
    drop(span);
    // The Metal device is up: promote the shared worker pool (used by `adapt`, expansion, and codegen) out of
    // `Qos::Utility` right now so `adapt` runs on performance cores instead of throttled background cores.
    concorde_cpu::note_boot_done();
    if concorde_cpu::boot_done() && !beside {
        concorde_cpu::shared_pool().set_qos_others(concorde_cpu::after_boot());
    }
    // Compute non-std token/node counts once so `ex` virtual capacities, GPU early-body parsing, and Pass-2 body
    // prefaulting scale cleanly on large non-std graphs (e.g. `rustc-main`) without growing small/build.rs crates.
    let (non_std_toks, non_std_nodes): (usize, usize) = if opts.lazy_std_bodies {
        let std_n = concorde_load::graph::STD_GRAPH.len() as u16;
        let sizes = ld.size();
        ld.files.iter().enumerate().filter(|(_, f)| f.crate_id >= std_n).fold((0, 0), |(t, n), (fi, _)| {
            let ft = (ld.file_tok[fi + 1] - ld.file_tok[fi]) as usize;
            let root = ld.file_node[fi];
            let fnodes =
                if root != u32::MAX && (root as usize) < sizes.len() { sizes[root as usize] as usize } else { 0 };
            (t + ft, n + fnodes)
        })
    } else {
        (ld.n_tokens, ld.n_nodes)
    };
    // Room in tenths of the loaded nodes and tokens, and how much of it is faulted in: expansion adds about 0.55x
    // the loaded nodes and 0.4x the tokens; plain bodies stay zero-copy in place (`write_stage_deferred_only`), so
    // only deferred bodies and body macros append tokens while full eager bodies add ~2.1x nodes.
    let g = if opts.bodies && !opts.lazy_std_bodies {
        Growth { nodes: (40, 36), toks: (20, 16) }
    } else if opts.bodies {
        Growth { nodes: (36, 24), toks: (19, 14) }
    } else {
        Growth { nodes: (20, 18), toks: (20, 15) }
    };
    let est = ld.n_nodes * g.nodes.0 / 10 + (1 << 16);
    let has_pm = opts.pm.is_some();
    let tiny_lazy_build =
        opts.bodies && opts.lazy_std_bodies && !has_pm && non_std_toks * 8 < ld.n_tokens && ld.n_nodes > 100_000;
    // Size CPU `Expander` virtual capacities for non-std-heavy graphs (`lazy_std_bodies` still parses every non-std
    // body eagerly) while keeping tiny-non-std `build.rs` / single-file crates lean (all buffers grow on overflow).
    let (ex_tok_cap, ex_node_cap) = if tiny_lazy_build {
        (ld.n_tokens * 18 / 10 + (1 << 16), ld.n_nodes * 22 / 10 + (1 << 16))
    } else if opts.bodies && opts.lazy_std_bodies && non_std_toks * 2 >= ld.n_tokens {
        (
            (ld.n_tokens * g.toks.0 / 10).max(ld.n_tokens + non_std_toks * 2) + (1 << 16),
            est.max(ld.n_nodes + non_std_nodes * 5 + (1 << 16)),
        )
    } else {
        (ld.n_tokens * g.toks.0 / 10 + (1 << 16), est)
    };

    let t = Instant::now();
    let span = trace::span("front: adapt");
    let mut map = CrateMap::new(&ld);
    let mut ex = adapt::expander_with_cap(&ld, &map, ex_tok_cap, ex_node_cap);
    adapt::link_empty_roots(&mut ld, &map, &ex);
    configure(opts, &map, &mut ex, beside);
    // A world shared with the host: the program's crates start after the host's root (expander ids).
    let program_lo: Option<u16> = match &opts.share {
        Some(s) => match map.lib(s.host_root) {
            Some(c) => Some(c + 1),
            None => return Err("shared world: the proc-macro host's root was not loaded".into()),
        },
        None => None,
    };
    // The item rounds add about 0.45x the loaded tokens and 0.7x the nodes: their pages are faulted in on a thread
    // of their own until round 0 (round 0 on the CPU 19.0 -> 17.1 ms, `examples/expand_timing`; nothing appends to
    // the columns before it).
    let room = adapt::room(&mut ex, ld.n_tokens / 2, ld.n_nodes * 7 / 10);
    tm.adapt = ms(t);
    drop(span);

    // The splice destination columns, token columns, sources, and type-stage reserve buffers the GPU stages read.
    // Started after `adapt` so background page faults never contend with `adapt`'s column copies on XNU's `vm_map` lock.
    // On burst-locked `<= 2`-thread concurrent builds (`CONCORDE_DEFER_GPU_LOCK=1`, e.g. Cargo `build.rs`) without
    // shared-world host splits, both `prefault_async` and `make_resident` are skipped — so defer allocation to
    // `Tail::fresh(&ctx, &ex)` right before `splice`, allocating tight exact-sized Metal buffers once instead of
    // speculative oversized estimates.
    let (nt, ns) = (ld.n_tokens, ld.src_len);
    let defer_tail_alloc = defer_gpu_lock && caps.pinned && caps.cpu_threads <= 2 && opts.share.is_none();
    let (mut reserve, mut pending_tail) = if defer_tail_alloc {
        (None, None)
    } else {
        let mut mc = if tiny_lazy_build {
            let cols_cap = ld.n_nodes * 22 / 10 + (1 << 16);
            let tok_cap = nt * 2 + (1 << 16);
            let src_cap = ns + ns / 2 + (1 << 20);
            FrontMetalCaps {
                cols_cap,
                tok_cap,
                src_cap,
                cols_touch: (ld.n_nodes * 16 / 10).min(cols_cap),
                tok_touch: (nt * 13 / 10).min(tok_cap),
                src_touch: (ns + ns / 8).min(src_cap),
            }
        } else {
            front_metal_caps(ld.n_nodes, nt, ns, est, g, opts.bodies, has_pm, concorde_cpu::host_memory_bytes())
        };
        // WebGPU mirrors cover the whole backing allocation, so generous virtual capacities must stay within one
        // device buffer; a smaller than actual capacity still grows in `fit` with a clear error if needed.
        let max_buffer_bytes = ctx.gpu_caps().max_buffer_bytes;
        let max_words = (max_buffer_bytes / std::mem::size_of::<u32>()).max(1);
        mc.cols_cap = mc.cols_cap.min(max_words);
        mc.tok_cap = mc.tok_cap.min(max_words);
        mc.src_cap = mc.src_cap.min(max_buffer_bytes);
        mc.cols_touch = mc.cols_touch.min(mc.cols_cap);
        mc.tok_touch = mc.tok_touch.min(mc.tok_cap);
        mc.src_touch = mc.src_touch.min(mc.src_cap);
        let prefault = splice::Cols::alloc(&ctx, mc.cols_cap)?.prefault_async(mc.cols_touch);
        let prefault_toks =
            upload::TokBufs::alloc_cap(&ctx, mc.tok_cap, mc.src_cap)?.prefault_async(mc.tok_touch, mc.src_touch);
        let res_nodes = if tiny_lazy_build {
            ld.n_nodes * 18 / 10 + (1 << 16)
        } else {
            ld.n_nodes * (g.nodes.1 - 1) / 10 + (1 << 16)
        };
        let reserve = concorde_ty::Reserve::new(&ctx, res_nodes)?;
        let warm_tables =
            if defer_gpu_lock { None } else { Some(upload::make_resident(&ctx, &[], &[], reserve.buffers())?) };
        (Some(reserve), Some((prefault, prefault_toks, warm_tables)))
    };
    let mut tail: Option<Tail> = None;

    let t = Instant::now();
    let span = trace::span("front: expander start, early body batch");
    let ts = Instant::now();
    // Overlap `ex.start()` (CPU cfg+scan of loaded roots) with GPU syntax parser setup (`register` + `Parser::new`).
    // Under `lazy_std_bodies`, enable GPU+CPU early body pre-parsing whenever non-std crates have >= `GPU_MIN_TOKENS`
    // tokens (e.g. `concorde-driver`, `rustc-main`) while keeping small crates (`compute_bench`) at 0 GPU setup cost.
    let want_gpu_parser = opts.bodies
        && (!opts.lazy_std_bodies || non_std_toks >= crate::bodies::GPU_MIN_TOKENS)
        && caps.has_gpu()
        && !std::env::var("CONCORDE_BODY_PARSE").is_ok_and(|v| v == "cpu");
    let gpu_parser = if want_gpu_parser {
        std::thread::scope(|s| {
            let h = s.spawn(|| ex.start());
            let gp = concorde_syntax::register(&mut ctx)
                .and_then(|()| concorde_syntax::parse::Parser::new(&ctx).map(Some));
            h.join().expect("expander start thread panicked");
            gp
        })?
    } else {
        ex.start();
        None
    };
    if trace::front("") {
        eprintln!("[front] expander start (cfg + scan of the roots) {:.1} ms", ms(ts));
    }
    let mut early = match &gpu_parser {
        Some(p) => {
            let mut skip = lazy_std_crates(opts, &map, ex.crates.len());
            if opts.pm.is_some() {
                let pm_dep = ex.pm_dependent_crates();
                if skip.is_empty() {
                    skip = pm_dep;
                } else {
                    for (s, d) in skip.iter_mut().zip(pm_dep) {
                        *s |= d;
                    }
                }
            }
            if skip.is_empty() {
                crate::early::Early::start(&ex, (&ctx, p))?
            } else {
                crate::early::Early::start_filtered(&ex, (&ctx, p), &skip, None)?
            }
        }
        None => None,
    };
    if defer_gpu_lock && early.is_some() {
        concorde_gpu::release_lock_when_idle();
    }
    // After the first round the prefaulted buffers are taken back and made resident the same way (about 4 ms of
    // driver work for 150 MB, otherwise paid by the resolver's first command buffer) while the remaining rounds run.
    drop(span);
    let w = Instant::now();
    let span = trace::span("front: wait for the parser grammar");
    let mut syn = syn_thread.join().map_err(|_| "parser thread panicked")??;
    if concorde_cpu::boot_done() {
        syn.set_qos(concorde_cpu::after_boot());
    }
    tm.wait_helpers += ms(w);
    drop(span);
    let span = trace::span("front: item expansion round 0");
    // Round 0 parses about 0.4x the loaded tokens of macro output (the std graph: 1.4M tokens, 5,800 pieces): the
    // parser's buffers are faulted in on a thread of their own while the round expands (its parse 6.2 -> 3.9 ms on
    // the CPU, `examples/expand_timing.rs`).
    let tokens = nt * 2 / 5;
    if !(caps.pinned && caps.cpu_threads <= 2) {
        ex.push_bg_drop(std::thread::spawn(syn.prefault_job(tokens, tokens / 250, 1)));
    }
    room.join();
    // A program's proc macros are held back until the bodies that cannot depend on them are done (below): the
    // program's front runs while its macro host is still being built.
    let pm_split = opts.pm.is_some();
    ex.pm_hold(pm_split);
    // A shared world: the program's crates wait until the host's crates have listed their macros (below).
    ex.pm_hold_crates(program_lo);
    let first = opts.max_rounds > 0 && ex.round(&mut syn)?.is_some();
    drop(span);
    // From here to the end of the bodies, the CPU parser's dropped buffers are zeroed and kept for the next parse
    // (`concorde_cpu::recycle_start`): each round of macro outputs maps its buffers fresh otherwise, and faults them in
    // on every parser thread at once.
    let mut recycling = Some(Recycling::start());
    // Keep the background prefault threads running across item rounds 1..N instead of stalling here; they finish well
    // before `bodies` starts and `finish_tail` submits their residency batch right before `bodies` (or `world_of`).
    // Now that heavy Round 0 is finished, start the background CPU parse of the longest ~32% early bodies so it runs
    // across the lightly-loaded item rounds 1..N and `body::stage` instead of stalling on the GPU.
    if let Some(e) = early.as_mut() {
        e.start_cpu(&syn);
    }
    let span = trace::span("front: item expansion rounds 1..");
    let mut rounds = if first { 1 + ex.run(&mut syn, opts.max_rounds - 1)? } else { 0 };
    drop(span);
    let mut decls_made = false;
    if let (Some(sh), Some(lo)) = (&opts.share, program_lo) {
        // The host's crates are expanded: their macro lists (as a host build's front makes them) fill the stub crates,
        // and the program's crates expand but their proc macros.
        let _span = trace::span("front: proc-macro declarations, stub crates, the program's item rounds");
        fill_stubs(opts, sh, &ld, &map, &mut ex, &mut syn, lo)?;
        decls_made = true;
        ex.pm_hold_crates(None);
        rounds += ex.run(&mut syn, opts.max_rounds.saturating_sub(rounds))?;
    }
    let body_room = |opts: &Options, ld: &Loaded| {
        if opts.lazy_std_bodies {
            if !pm_split && non_std_toks * 2 >= ld.n_tokens {
                (
                    (non_std_toks / 2).clamp(ld.n_tokens / 6, ld.n_tokens / 2),
                    (non_std_nodes * 2).clamp(ld.n_nodes / 2, ld.n_nodes * 2),
                )
            } else {
                (ld.n_tokens / 6, ld.n_nodes / 2)
            }
        } else {
            (ld.n_tokens / 2, ld.n_nodes * 2)
        }
    };
    let mut pre_pm_done: Option<(usize, Vec<bool>)> = None;
    if pm_split {
        // Every body of the crates that cannot see a proc macro's output (the std graph, the libraries that do not use
        // the proc-macro crates), while the host is being built; then the proc macros (their invocations wait for the
        // host) and what their outputs hold. The order is the same whenever the host comes up.
        if opts.bodies {
            let tb = Instant::now();
            let _span = trace::span("front: bodies before the proc macros");
            let gpu = gpu_parser.as_ref().map(|p| (&ctx, p));
            let room = Some(body_room(opts, &ld));
            let skip = ex.pm_dependent_crates();
            let lazy = lazy_std_crates(opts, &map, ex.crates.len());
            crate::bodies::expand_all_with_hook(&mut ex, &mut syn, gpu, early.take(), room, 0, &skip, None, &lazy, &mut || {
                finish_tail(&ctx, &mut pending_tail, &mut reserve, &mut tail)
            })?;
            let done: Vec<bool> = skip.into_iter().map(|dep| !dep).collect();
            pre_pm_done = Some((ex.arena.len(), done));
            tm.bodies = ms(tb);
        }
        if let (Some(host), Some(lo)) = (host.take(), program_lo) {
            // A shared world: the host's crates are done. Their world (every crate up to the host's root) goes to the
            // host's build, which starts the host and gives back what the program's crates go on with.
            let span = trace::span("front: header type macros (the host's world)");
            ex.expand_header_types(&mut syn, 8)?;
            drop(span);
            syntax_errors(&ex)?;
            missing_modules(&ld, &ex, Some(lo))?;
            tm.expand = ms(t) - tm.bodies;
            // The parser's dropped buffers are not kept past the host's world.
            drop(recycling.take());
            finish_tail(&ctx, &mut pending_tail, &mut reserve, &mut tail)?;
            let first = tail.take().expect("the first world's buffers");
            let w = (Some(lo as usize), None);
            let ((mut n_cap, mut nt_cap, mut ns_cap, mut res_cap), (mut n_touch, mut nt_touch, mut ns_touch)) =
                crate::world::NextTail::size_after(&ex, &ld);
            let max_buffer_bytes = ctx.gpu_caps().max_buffer_bytes;
            let max_words = (max_buffer_bytes / std::mem::size_of::<u32>()).max(1);
            n_cap = n_cap.min(max_words);
            nt_cap = nt_cap.min(max_words);
            ns_cap = ns_cap.min(max_buffer_bytes);
            res_cap = res_cap.min(max_words);
            n_touch = n_touch.min(n_cap);
            nt_touch = nt_touch.min(nt_cap);
            ns_touch = ns_touch.min(ns_cap);
            let size = ((n_cap, nt_cap, ns_cap, res_cap), (n_touch, nt_touch, ns_touch));
            let (front, r) = world_of(opts, t0, ctx, ld, map, ex, tm.clone(), first, rounds, w, awake.take(), side)?;
            let tw = Instant::now();
            // The whole world's buffers, made while the host's back end runs (`NextTail`).
            let next = crate::world::NextTail::start(size);
            let (c, l, e) = {
                let _span = trace::span("front: the proc-macro host's build and start");
                host(front, r)?
            };
            (ctx, ld, ex) = (c, l, e);
            awake = if caps.has_gpu() && !defer_gpu_lock { Some(concorde_gpu::awake::Awake::start(&mut ctx)?) } else { None };
            tail = next.finish(&ctx);
            map = CrateMap::new(&ld);
            tm.host = ms(tw);
            // Restart `PageBuf` recycling for all post-host proc-macro rounds, item rounds, and body parses.
            recycling = Some(Recycling::start());
        }
        let _span = trace::span("front: proc macros and the rounds after them");
        // From here on the program's build is the one that matters.
        concorde_cpu::set_beside(false);
        let q = concorde_cpu::after_boot();
        syn.set_qos(q);
        ex.pool.set_qos_others(q);
        // Overlap Pass-2 GPU + background CPU pre-parsing of unparsed `pm_dependent` crate bodies (e.g. the 60+
        // `rustc_*` crates depending on `rustc_macros`) with the proc-macro host turn (`ex.run` below), keeping
        // Metal dispatches strictly <= `EARLY_GPU_MAX_TOKENS` (Rule-0 safe) and skipping std + Pass-1 crates.
        if opts.bodies
            && early.is_none()
            && let Some(p) = &gpu_parser
        {
            let mut skip2 = lazy_std_crates(opts, &map, ex.crates.len());
            if let Some((_, done)) = pre_pm_done.as_ref() {
                if skip2.is_empty() {
                    skip2 = done.clone();
                } else {
                    for (s, &d) in skip2.iter_mut().zip(done) {
                        *s |= d;
                    }
                }
            }
            let done_before = pre_pm_done.as_ref().map(|(n, d)| (*n, d.as_slice()));
            early = crate::early::Early::start_filtered_with_budget(&ex, (&ctx, p), &skip2, done_before, 82, 12_000_000)?;
            if defer_gpu_lock && early.is_some() {
                concorde_gpu::release_lock_when_idle();
            }
            if let Some(e) = early.as_mut() {
                let pm_cpu_threads = (caps.default_worker_threads() / 2).clamp(4, 8);
                e.start_cpu_with_threads(&syn, pm_cpu_threads);
            }
        }
        ex.pm_hold(false);
        rounds += ex.run(&mut syn, opts.max_rounds.saturating_sub(rounds))?;
    }
    let span = trace::span("front: header type macros");
    // The type macros of headers (no item round takes them: they are not items).
    ex.expand_header_types(&mut syn, 8)?;
    drop(span);
    if !opts.pm_host_crates.is_empty() && !decls_made {
        let _span = trace::span("front: proc-macro declarations");
        let decls = host_decls(opts, &map, &mut ex, &mut syn)?;
        if let Some(tx) = &opts.pm_decls {
            let _ = tx.send(decls);
        }
    }
    let harness_crate = match opts.harness {
        Some(abort) => Some(test_harness(&ld, &map, &mut ex, &mut syn, abort)?),
        None => None,
    };
    syntax_errors(&ex)?;
    tm.expand = ms(t) - tm.bodies - tm.host;
    if opts.bodies {
        let t = Instant::now();
        let _span = trace::span("front: bodies");
        let gpu = gpu_parser.as_ref().map(|p| (&ctx, p));
        let room = if !pm_split {
            Some(body_room(opts, &ld))
        } else if ld.n_tokens >= 32_768 {
            Some((
                (non_std_toks / 2).clamp(ld.n_tokens / 6, ld.n_tokens),
                (non_std_nodes * 2).clamp(ld.n_nodes / 2, ld.n_nodes * 2),
            ))
        } else {
            None
        };
        let lazy = lazy_std_crates(opts, &map, ex.crates.len());
        let done_before = pre_pm_done.as_ref().map(|(n, d)| (*n, d.as_slice()));
        crate::bodies::expand_all_with_hook(&mut ex, &mut syn, gpu, early, room, 0, &[], done_before, &lazy, &mut || {
            finish_tail(&ctx, &mut pending_tail, &mut reserve, &mut tail)
        })?;
        tm.bodies += ms(t);
        syntax_errors(&ex)?;
    }
    missing_modules(&ld, &ex, None)?;
    if let Some(krate) = harness_crate {
        ex.clean_entry_points(krate);
    }
    drop(recycling);
    finish_tail(&ctx, &mut pending_tail, &mut reserve, &mut tail)?;
    let tail = match tail.take() {
        Some(t) => t,
        None => Tail::fresh(&ctx, &ex)?,
    };
    // The program's world of a shared build may need only its own bodies' paths.
    let own = program_lo.filter(|_| opts.share.as_ref().is_some_and(|s| s.own_bodies_only));
    world_of(opts, t0, ctx, ld, map, ex, tm, tail, rounds, (None, own), awake.take(), side)
}

/// Whether `root` is under Cargo's registry source cache (same test as the driver's `libs::in_registry`): a published
/// crate whose non-own bodies are checked on demand like the std graph's.
fn in_registry(root: &std::path::Path) -> bool {
    let mut prev_registry = false;
    for c in root.components() {
        if let std::path::Component::Normal(s) = c {
            if prev_registry && s == "src" {
                return true;
            }
            prev_registry = s == "registry";
        } else {
            prev_registry = false;
        }
    }
    false
}

/// Mask of expander crates eligible for selective lazy body skipping (`Options::lazy_std_bodies`): std-graph crates
/// (`0..STD_GRAPH.len()` in the loader) and published registry crates (checked on demand like std), never the user crate
/// or local library crates.
pub(crate) fn lazy_std_crates(opts: &Options, map: &CrateMap, n_crates: usize) -> Vec<bool> {
    if !opts.lazy_std_bodies {
        return vec![];
    }
    let std_n = concorde_load::graph::STD_GRAPH.len();
    (0..n_crates)
        .map(|c| {
            map.to_load.get(c).is_some_and(|&ld_c| {
                let ld_c = ld_c as usize;
                ld_c < std_n
                    || opts
                        .libs
                        .get(ld_c - std_n)
                        .is_some_and(|l| in_registry(&l.krate.root))
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrontMetalCaps {
    pub(crate) cols_cap: usize,
    pub(crate) tok_cap: usize,
    pub(crate) src_cap: usize,
    pub(crate) cols_touch: usize,
    pub(crate) tok_touch: usize,
    pub(crate) src_touch: usize,
}

const COL_BYTES_PER_NODE: u64 = 28; // 7 × u32 (`Cols`)
const TOK_BYTES_PER_TOK: u64 = 18; // 4 × u32 + 2 × u8 (`TokBufs`)

#[inline]
pub(crate) fn front_metal_bytes(cols: usize, toks: usize, src: usize) -> u64 {
    (cols as u64)
        .saturating_mul(COL_BYTES_PER_NODE)
        .saturating_add((toks as u64).saturating_mul(TOK_BYTES_PER_TOK))
        .saturating_add(src as u64)
}

/// Computes pre-allocated Metal `Cols` / `TokBufs` / `src` capacities and background prefault touch counts.
///
/// Small proc-macro crates keep generous headroom (`7×`/`7×`/`5×`) to avoid `fit()` reallocations, while large
/// graphs (`n_nodes > 500K` or `n_tokens > 2.5M`) use Wave 55's lean multipliers (`4.5×`/`4.0×`/`2.0×`) and cap
/// total wired Metal reservation against physical RAM (`<= 20%` of `host_mem_bytes`, min 512 MiB) and prefault
/// touches (`<= 10%` of `host_mem_bytes`, `<= 1.6×`/`1.5×`/`1.125×`) so `prefault_async` + `make_resident` never
/// wire multi-GiB unused Metal buffers (`Cols::alloc` and `TokBufs::fit` grow on demand if macro expansion overflows).
pub(crate) fn front_metal_caps(
    n_nodes: usize,
    n_tokens: usize,
    src_len: usize,
    est: usize,
    g: Growth,
    bodies: bool,
    has_pm: bool,
    host_mem_bytes: u64,
) -> FrontMetalCaps {
    let small_pm = has_pm && n_nodes <= 500_000 && n_tokens <= 2_500_000;
    let mut cols_cap = if bodies && small_pm {
        est.max(n_nodes * 7 + (1 << 17))
    } else if bodies {
        est.max(n_nodes * 45 / 10 + (1 << 16))
    } else {
        est
    };
    let mut tok_cap = if bodies && small_pm {
        (n_tokens * 7 + (1 << 17)).max(n_tokens * g.toks.0 / 10 + (1 << 16))
    } else if bodies {
        (n_tokens * 4 + (1 << 16)).max(n_tokens * g.toks.0 / 10 + (1 << 16))
    } else {
        n_tokens * g.toks.0 / 10 + (1 << 16)
    };
    let mut src_cap = if bodies && small_pm {
        src_len * 5 + (8 << 20)
    } else if bodies {
        src_len * 2 + (2 << 20)
    } else {
        src_len + src_len / 4 + (1 << 20)
    };

    // Floor: loaded graph + modest headroom (`Cols::alloc` / `TokBufs::fit` grow cleanly on actual overflow).
    let min_cols = (n_nodes * 15 / 10 + (1 << 16)).min(cols_cap);
    let min_toks = (n_tokens * 15 / 10 + (1 << 16)).min(tok_cap);
    let min_src = (src_len + src_len / 4 + (1 << 20)).min(src_cap);

    let budget_bytes = if host_mem_bytes > 0 {
        (host_mem_bytes / 5).max(512u64 << 20)
    } else {
        3200u64 << 20
    };
    let want_bytes = front_metal_bytes(cols_cap, tok_cap, src_cap);
    if want_bytes > budget_bytes {
        let floor_bytes = front_metal_bytes(min_cols, min_toks, min_src);
        if floor_bytes >= budget_bytes {
            cols_cap = min_cols;
            tok_cap = min_toks;
            src_cap = min_src;
        } else {
            let extra_want = want_bytes - floor_bytes;
            let extra_allow = budget_bytes - floor_bytes;
            cols_cap = min_cols + (((cols_cap - min_cols) as u128 * extra_allow as u128) / extra_want as u128) as usize;
            tok_cap = min_toks + (((tok_cap - min_toks) as u128 * extra_allow as u128) / extra_want as u128) as usize;
            src_cap = min_src + (((src_cap - min_src) as u128 * extra_allow as u128) / extra_want as u128) as usize;
        }
    }

    let large_graph = n_nodes > 500_000 || n_tokens > 2_500_000;
    let (mut cols_touch, mut tok_touch, mut src_touch) = if bodies && small_pm {
        ((n_nodes * 25 / 10).min(cols_cap), (n_tokens * 2).min(tok_cap), (src_len * 3 / 2).min(src_cap))
    } else if large_graph {
        (
            (n_nodes * g.nodes.1.min(16) / 10).min(cols_cap),
            (n_tokens * g.toks.1.min(15) / 10).min(tok_cap),
            (src_len + src_len / 8).min(src_cap),
        )
    } else {
        (
            (n_nodes * g.nodes.1 / 10).min(cols_cap),
            (n_tokens * g.toks.1 / 10).min(tok_cap),
            (src_len + src_len / 8).min(src_cap),
        )
    };
    let touch_budget = budget_bytes / 2;
    let touch_bytes = front_metal_bytes(cols_touch, tok_touch, src_touch);
    if touch_bytes > touch_budget && touch_bytes > 0 {
        cols_touch = ((cols_touch as u128 * touch_budget as u128) / touch_bytes as u128) as usize;
        tok_touch = ((tok_touch as u128 * touch_budget as u128) / touch_bytes as u128) as usize;
        src_touch = ((src_touch as u128 * touch_budget as u128) / touch_bytes as u128) as usize;
    }

    FrontMetalCaps { cols_cap, tok_cap, src_cap, cols_touch, tok_touch, src_touch }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn front_metal_caps_bounds_large_pm_graphs_without_hurting_small_crates() {
        let g_lazy = Growth { nodes: (36, 24), toks: (24, 17) };
        let gib = 1u64 << 30;

        // 1. Giant proc-macro workspace (`makima`-scale: 12M nodes, 65M tokens, 180 MiB src) on a 16 GiB Mac:
        //    previously allocated ~11.0 GiB and touched ~5.0 GiB; now capped <= 3.2 GiB cap and <= 1.6 GiB touch!
        let n_nodes = 12_000_000;
        let n_tokens = 65_000_000;
        let src_len = 180 << 20;
        let est = n_nodes * g_lazy.nodes.0 / 10 + (1 << 16);
        let big = front_metal_caps(n_nodes, n_tokens, src_len, est, g_lazy, true, true, 16 * gib);
        let big_cap_bytes = front_metal_bytes(big.cols_cap, big.tok_cap, big.src_cap);
        let big_touch_bytes = front_metal_bytes(big.cols_touch, big.tok_touch, big.src_touch);
        assert!(
            big_cap_bytes <= 16 * gib / 5 + 64,
            "large PM Metal cap must stay <= 20% of 16 GiB RAM, got {} MiB",
            big_cap_bytes >> 20
        );
        assert!(
            big_touch_bytes <= 16 * gib / 10 + 64,
            "large PM prefault touch must stay <= 10% of 16 GiB RAM, got {} MiB",
            big_touch_bytes >> 20
        );
        assert!(big.cols_cap >= n_nodes * 15 / 10 && big.tok_cap >= n_tokens * 15 / 10);
        assert!(big.cols_touch <= big.cols_cap && big.tok_touch <= big.tok_cap && big.src_touch <= big.src_cap);

        // 2. Small proc-macro crate (200K nodes, 1M tokens, 4 MiB src) on 16 GiB Mac keeps generous 7×/7×/5× caps.
        let small = front_metal_caps(200_000, 1_000_000, 4 << 20, 720_000 + (1 << 16), g_lazy, true, true, 16 * gib);
        assert_eq!(small.cols_cap, 200_000 * 7 + (1 << 17));
        assert_eq!(small.tok_cap, 1_000_000 * 7 + (1 << 17));
        assert_eq!(small.src_cap, (4 << 20) * 5 + (8 << 20));
        assert_eq!(small.cols_touch, 200_000 * 25 / 10);
        assert_eq!(small.tok_touch, 1_000_000 * 2);

        // 3. Medium non-PM build (2M nodes, 10M tokens, 40 MiB src) on 32 GiB Mac keeps full 4.5×/4×/2× caps.
        let med = front_metal_caps(2_000_000, 10_000_000, 40 << 20, 7_200_000 + (1 << 16), g_lazy, true, false, 32 * gib);
        assert_eq!(med.cols_cap, 2_000_000 * 45 / 10 + (1 << 16));
        assert_eq!(med.tok_cap, 10_000_000 * 4 + (1 << 16));
        assert_eq!(med.src_cap, (40 << 20) * 2 + (2 << 20));
        assert_eq!(med.cols_touch, 2_000_000 * 16 / 10);
        assert_eq!(med.tok_touch, 10_000_000 * 15 / 10);

        // 4. Low-memory 8 GiB Mac (4M nodes, 20M tokens, 60 MiB src) stays bounded at <= 1.6 GiB cap, <= 800 MiB touch.
        let low = front_metal_caps(4_000_000, 20_000_000, 60 << 20, 14_400_000 + (1 << 16), g_lazy, true, true, 8 * gib);
        assert!(front_metal_bytes(low.cols_cap, low.tok_cap, low.src_cap) <= 8 * gib / 5 + 64);
        assert!(front_metal_bytes(low.cols_touch, low.tok_touch, low.src_touch) <= 8 * gib / 10 + 64);
    }
}
