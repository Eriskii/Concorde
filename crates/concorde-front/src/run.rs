//! The driver: every stage once, in order, with a wall-clock breakdown.

use crate::adapt::{self, CrateMap};
use crate::cfgattr::CfgAttrStats;
use crate::inputs::{self, Staged};
use crate::splice::{self, Merged};
use crate::upload;
use concorde_cpu::trace;
use concorde_expand::driver::{Diag, Expander};
use concorde_expand::syntax_glue::Syn;
use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_load::{LibCrate, LoadOptions, Loaded, Loader, UserCrate};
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
    /// With `bodies`: leave every body's paths to the caller (`World::body_paths`, on the thread that owns the Metal
    /// context, about 20 ms of GPU time with the CPU idle), which can build the solver world and its tables on other
    /// threads meanwhile (`concorde_check::prep::prepare_world_beside`). The front still runs the header pass, so
    /// collect's tables are final; `Front::body_paths` and `World::bodies` stay `None` until the caller fills them.
    pub defer_body_paths: bool,
    /// Worker threads of the loader and of the expansion parser (0: the loader's default, and the parser on the
    /// process-wide pool the expander uses).
    pub threads: usize,
    pub max_rounds: usize,
    /// A program's world shared with its macro host (`run_shared`; docs/ARCHITECTURE.md, "Proc macros").
    pub share: Option<ShareOpts>,
}

/// The crates of a world shared by a program and its macro host (`run_shared`), by their index in `Options::libs`.
/// The libraries are ordered so that the host's crates come first: the host's own libraries, its proc-macro crates
/// (`Options::pm_host_crates`) and its root, then the program's libraries and the stub crates; the user crate is the
/// program's. The host's world is every crate up to and including its root.
#[derive(Clone, Debug)]
pub struct ShareOpts {
    pub host_root: usize,
    /// Per stub crate: its library index and the position of the proc-macro crate it stands for in `pm_host_crates`.
    pub stubs: Vec<(usize, usize)>,
    /// The program's world needs the paths and flat bodies of its own crates' bodies only (its check takes the host's
    /// typed bodies of the others): `World::body_paths` and the side job's second argument say so.
    pub own_bodies_only: bool,
}

/// What a shared world's host build gives back to the front (`run_shared`): the Metal context, the loader's output and
/// the expander, which the program's crates go on with.
pub type HostBack = (MetalContext, Loaded, Expander);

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
            defer_body_paths: false,
            threads: 0,
            max_rounds: 200,
            share: None,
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
            self.load,
            self.adapt,
            self.expand,
            self.bodies,
            self.splice,
            self.stage,
            self.overlap_wait,
            self.resolve,
            self.head_resolve,
            self.body_resolve,
            self.collect,
            self.side_wait,
            self.ctx,
            self.wait_helpers,
            self.host,
            self.total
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
    /// What parsing and expanding every body did (`Options::bodies`).
    pub body_stats: Option<concorde_expand::driver::BodyStats>,
    /// The type macros of item headers expanded after the item rounds (`Expander::expand_header_types`).
    pub header_types: concorde_expand::driver::BodyStats,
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
struct Growth {
    nodes: (usize, usize),
    toks: (usize, usize),
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Bytes of the CPU parser's buffers kept for reuse during the item rounds and the bodies, at most.
const RECYCLE_CAP: usize = 256 << 20;

/// `PageBuf` recycling while it lives (also when a stage fails in between).
struct Recycling;

impl Recycling {
    fn start() -> Recycling {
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

fn run_impl<R: Send, S: Fn(&Expander, Option<u16>) -> R + Sync, H: FnOnce(Front, R) -> Result<HostBack, String>>(
    opts: &Options,
    t0: Instant,
    side: &S,
    mut host: Option<H>,
) -> Result<(Front, R), String> {
    let mut tm = Timings::default();
    // Keep the GPU clocks climbing during the long CPU stages; `CommandBatch::commit` hands over by itself.
    let pump = std::env::var_os("CONCORDE_FRONT_PUMP").is_none_or(|v| v != "0");
    if pump {
        concorde_gpu::boot::pump_start();
    }
    // Helper: the expansion parser's grammar (the Metal device is created by `concorde_gpu::boot_at_start!` in a binary
    // that opts in; otherwise `MetalContext::empty` creates it on first use, below).
    let threads = opts.threads;
    let syn_thread = std::thread::spawn(move || if threads == 0 { Syn::shared() } else { Syn::new(threads) });
    // A program with proc macros runs its front beside its macro host's build, which it waits for: until its proc
    // macros' turn its threads take the cores the host's build leaves (`Utility`, pools of its own). In a world shared
    // with the host there is no other build: the host's is this front's first part.
    let beside = opts.pm.is_some() && opts.share.is_none();
    if beside {
        concorde_cpu::set_beside(true);
    }

    let t = Instant::now();
    let span = trace::span("front: load");
    let loader = Loader::new(opts.threads)?;
    let mut lo = LoadOptions::new(&opts.library);
    lo.user = opts.user.clone();
    lo.libs = opts.libs.clone();
    lo.user_externs = opts.user_externs.clone();
    lo.lazy = opts.lazy;
    lo.test = opts.test;
    lo.proc_macro = opts.proc_macro;
    let mut ld = loader.load(lo)?;
    tm.load = ms(t);
    drop(span);
    load_syntax_errors(&ld)?;

    // The device exists by now (it was created while the loader ran). The splice's destination columns are allocated
    // at an upper bound and their pages faulted in on a helper thread during the expansion.
    let w = Instant::now();
    let span = trace::span("front: context");
    let mut ctx = MetalContext::empty()?;
    concorde_resolve::register(&mut ctx)?;
    concorde_ty::register(&mut ctx)?;
    tm.ctx = ms(w);
    drop(span);
    // Room in tenths of the loaded nodes and tokens, and how much of it is faulted in: expansion adds about 0.55x
    // the loaded nodes and 0.4x the tokens; bodies another 2.1x the nodes and 0.6x the tokens (the std graph).
    let g = if opts.bodies {
        Growth { nodes: (40, 36), toks: (25, 21) }
    } else {
        Growth { nodes: (20, 18), toks: (20, 15) }
    };
    let est = ld.n_nodes * g.nodes.0 / 10 + (1 << 16);
    let prefault = splice::Cols::alloc(&ctx, est)?.prefault_async(ld.n_nodes * g.nodes.1 / 10);

    let t = Instant::now();
    let span = trace::span("front: adapt");
    let mut map = CrateMap::new(&ld);
    let mut ex = adapt::expander(&mut ld, &map);
    if beside {
        // Not the shared pool, which the host's build uses (one job at a time).
        let n = if threads == 0 { std::thread::available_parallelism().map_or(4, |n| n.get()) } else { threads };
        ex.pool = Box::leak(Box::new(concorde_cpu::Pool::new(n)));
    }
    ex.user_root = opts.user.as_ref().zip(opts.user_given.clone()).map(|(u, g)| (u.root.clone(), g));
    ex.lib_roots = opts.libs.iter().zip(&opts.libs_given).map(|(l, g)| (l.krate.root.clone(), g.clone())).collect();
    // A library's `env!` reads the environment of its own build (its manifest), not this process's.
    let n_std = concorde_load::graph::STD_GRAPH.len();
    ex.env_sealed = (0..opts.libs.len())
        .filter_map(|i| map.to_ex.get(n_std + i))
        .filter(|&&c| c != u32::MAX)
        .map(|&c| c as u16)
        .collect();
    // Proc macros: the stub crates' macros go to the host.
    if let Some(pm) = &opts.pm {
        let crates = pm
            .crates
            .iter()
            .filter_map(|(i, d)| map.to_ex.get(n_std + i).filter(|&&c| c != u32::MAX).map(|&c| (c as u16, d.clone())))
            .collect();
        ex.pm_setup(pm.host.clone(), crates);
    }
    // A world shared with the host: the program's crates start after the host's root (expander ids).
    let program_lo: Option<u16> = match &opts.share {
        Some(s) => match map.to_ex.get(n_std + s.host_root) {
            Some(&c) if c != u32::MAX => Some(c as u16 + 1),
            _ => return Err("shared world: the proc-macro host's root was not loaded".into()),
        },
        None => None,
    };
    // The item rounds add about 0.45x the loaded tokens and 0.7x the nodes: their pages are faulted in on a thread
    // of their own until round 0 (round 0 on the CPU 19.0 -> 17.1 ms, `examples/expand_timing`; nothing appends to
    // the columns before it). `CONCORDE_FRONT_ROOM=0` leaves it out.
    let room = std::env::var_os("CONCORDE_FRONT_ROOM")
        .is_none_or(|v| v != "0")
        .then(|| adapt::room(&mut ex, ld.n_tokens / 2, ld.n_nodes * 7 / 10));
    tm.adapt = ms(t);
    drop(span);

    // The token columns and sources the type stages read, faulted in during the expansion (which adds about 0.4x
    // the tokens). Not earlier: the adapter's copies fault pages in on all cores.
    let (nt, ns) = (ld.n_tokens, ld.src_len);
    let prefault_toks = upload::TokBufs::alloc_cap(&ctx, nt * g.toks.0 / 10 + (1 << 16), ns + ns / 4 + (1 << 20))?
        .prefault_async(nt * g.toks.1 / 10, ns + ns / 8);

    // The type stage's tables, allocated now for an upper bound of the node count (expansion adds about 0.55x the
    // nodes) and handed to the GPU driver, which makes them resident (wires and maps them; several ms of kernel
    // work, otherwise paid by the type stage's command buffer) while the CPU expands.
    let reserve = concorde_ty::Reserve::new(&ctx, ld.n_nodes * (g.nodes.1 - 1) / 10 + (1 << 16))?;
    let warm_tables = upload::make_resident(&ctx, &[], &[], reserve.buffers())?;
    let mut reserve = Some(reserve);
    if pump {
        concorde_gpu::boot::pump_start();
    }

    let t = Instant::now();
    let w = Instant::now();
    let span = trace::span("front: wait for the parser grammar");
    let mut syn = syn_thread.join().map_err(|_| "parser thread panicked")??;
    // The Metal device is up: the expander's pool (the shared one, also codegen's) and the item parser's go from the
    // utility class, which kept them from delaying the device's creation, to the driver's level. At utility they lose
    // the cores to other processes' threads and run on the slower ones: item expansion 32.9 -> 29.3 ms, the bodies
    // 33.3 -> 31.1, codegen 10.4 -> 6.6, the build 228.8 -> 217.0 (11 interleaved runs, load 14-18).
    // `CONCORDE_POOL_QOS=utility` leaves them. Pools made from now on start at that class (`concorde_cpu::after_boot`).
    concorde_cpu::note_boot_done();
    if concorde_cpu::boot_done() {
        let q = concorde_cpu::after_boot();
        if !beside {
            concorde_cpu::shared_pool().set_qos_others(q);
        }
        syn.set_qos(q);
    }
    drop(span);
    let span = trace::span("front: expander start, early body batch");
    tm.wait_helpers += ms(w);
    let ts = Instant::now();
    ex.start();
    if std::env::var_os("CONCORDE_FRONT_ROUNDS").is_some() {
        eprintln!("[front] expander start (cfg + scan of the roots) {:.1} ms", ms(ts));
    }
    // The body parser (`CONCORDE_BODY_PARSE=cpu`: its CPU twin parses the bodies), and the bodies of the files linked
    // already, parsed on the GPU while the items expand (`early.rs`).
    let gpu_parser = if !opts.bodies || std::env::var("CONCORDE_BODY_PARSE").is_ok_and(|v| v == "cpu") {
        None
    } else {
        concorde_syntax::register(&mut ctx)?;
        Some(concorde_syntax::parse::Parser::new(&ctx)?)
    };
    let early = match &gpu_parser {
        Some(p) => crate::early::Early::start(&ex, (&ctx, p))?,
        None => None,
    };
    // After the first round the prefaulted buffers are taken back and made resident the same way (about 4 ms of
    // driver work for 150 MB, otherwise paid by the resolver's first command buffer) while the remaining rounds run.
    drop(span);
    let span = trace::span("front: item expansion round 0");
    // Round 0 parses about 0.4x the loaded tokens of macro output (the std graph: 1.4M tokens, 5,800 pieces): the
    // parser's buffers are faulted in on a thread of their own while the round expands (its parse 6.2 -> 3.9 ms on
    // the CPU, `examples/expand_timing.rs`). `CONCORDE_FRONT_PREFAULT_PARSE=0` leaves it out.
    if std::env::var_os("CONCORDE_FRONT_PREFAULT_PARSE").is_none_or(|v| v != "0") {
        let tokens = nt * 2 / 5;
        drop(std::thread::spawn(syn.prefault_job(tokens, tokens / 250, 1)));
    }
    if let Some(r) = room {
        r.join();
    }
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
    // on every parser thread at once. `CONCORDE_FRONT_RECYCLE=0` turns it off.
    let mut recycling = std::env::var_os("CONCORDE_FRONT_RECYCLE").is_none_or(|v| v != "0").then(Recycling::start);
    let (cols, tb) = (prefault.join(), prefault_toks.join());
    let (tw, tbytes) = tb.columns();
    let words: Vec<&GpuBuffer<u32>> = cols.columns().into_iter().chain(tw).collect();
    let warm = upload::make_resident(&ctx, &words, &tbytes, &[])?;
    drop(words);
    // What the splice and the GPU stages of the (first) world take: the columns, the token buffers, the type stage's
    // tables, and the batches that make them resident.
    let mut tail = Some(Tail { cols, tb, reserve: reserve.take(), warm: Some((warm, warm_tables)), est });
    // While the early body batch runs, the GPU is busy anyway.
    if pump && early.is_none() {
        concorde_gpu::boot::pump_start();
    }
    let span = trace::span("front: item expansion rounds 1..");
    let mut rounds = if first { 1 + ex.run(&mut syn, opts.max_rounds - 1)? } else { 0 };
    drop(span);
    let mut decls_made = false;
    if let (Some(sh), Some(lo)) = (&opts.share, program_lo) {
        // The host's crates are expanded: their macro lists (as a host build's front makes them) fill the stub crates,
        // and the program's crates expand but their proc macros.
        let _span = trace::span("front: proc-macro declarations, stub crates, the program's item rounds");
        let krates = ex_ids(&map, n_std, &opts.pm_host_crates);
        let decls = ex.expand_proc_macro_decls(&mut syn, &krates)?;
        let fills: Vec<(u16, Vec<concorde_expand::procmacro::PmDecl>)> = sh
            .stubs
            .iter()
            .filter_map(|&(lib, j)| {
                let c = *map.to_ex.get(n_std + lib).filter(|&&c| c != u32::MAX)?;
                Some((c as u16, decls.iter().filter(|d| d.0 == j as u32).map(|d| d.1.clone()).collect()))
            })
            .collect();
        // The program's files, scanned again for attribute macros (their names are known now).
        let scan: Vec<(usize, usize)> = ld
            .files
            .iter()
            .enumerate()
            .filter(|(_, f)| map.to_ex.get(f.crate_id as usize).is_some_and(|&c| c != u32::MAX && c >= lo as u32))
            .map(|(i, _)| ld.file_node[i])
            .filter(|&r| r != u32::MAX && (r as usize) < ex.arena.len())
            .map(|r| (r as usize, ex.arena.end(r as usize)))
            .collect();
        ex.pm_fill(&mut syn, fills, &scan)?;
        if let Some(tx) = &opts.pm_decls {
            let _ = tx.send(decls);
        }
        decls_made = true;
        ex.pm_hold_crates(None);
        rounds += ex.run(&mut syn, opts.max_rounds.saturating_sub(rounds))?;
    }
    let mut body_stats = None;
    let mut early = early;
    let mut header_types = concorde_expand::driver::BodyStats::default();
    if pm_split {
        // Every body of the crates that cannot see a proc macro's output (the std graph, the libraries that do not use
        // the proc-macro crates), while the host is being built; then the proc macros (their invocations wait for the
        // host) and what their outputs hold. The order is the same whenever the host comes up.
        if opts.bodies {
            let tb = Instant::now();
            let _span = trace::span("front: bodies before the proc macros");
            let gpu = gpu_parser.as_ref().map(|p| (&ctx, p));
            let room = std::env::var_os("CONCORDE_FRONT_BODY_ROOM")
                .is_none_or(|v| v != "0")
                .then_some((ld.n_tokens / 2, ld.n_nodes * 2));
            let skip = ex.pm_dependent_crates();
            body_stats = Some(crate::bodies::expand_all_but(&mut ex, &mut syn, gpu, early.take(), room, &skip)?);
            tm.bodies = ms(tb);
        }
        if let (Some(host), Some(lo)) = (host.take(), program_lo) {
            // A shared world: the host's crates are done. Their world (every crate up to the host's root) goes to the
            // host's build, which starts the host and gives back what the program's crates go on with.
            let span = trace::span("front: header type macros (the host's world)");
            header_types = ex.expand_header_types(&mut syn, 8)?;
            drop(span);
            syntax_errors(&ex)?;
            missing_modules(&ld, &ex, Some(lo))?;
            tm.expand = ms(t) - tm.bodies;
            // The parser's dropped buffers are not kept past the host's world.
            drop(recycling.take());
            let stats = Made { rounds, body_stats: body_stats.clone(), header_types: header_types.clone() };
            let first = tail.take().expect("the first world's buffers");
            let w = (Some(lo as usize), None);
            let (front, r) = world_of(opts, t0, ctx, ld, map, ex, tm.clone(), first, stats, w, side)?;
            let tw = Instant::now();
            let (c, l, e) = {
                let _span = trace::span("front: the proc-macro host's build and start");
                host(front, r)?
            };
            (ctx, ld, ex) = (c, l, e);
            map = CrateMap::new(&ld);
            tm.host = ms(tw);
            // The GPU idled while the host's back end ran on the CPU: its clocks climb again before the program's world.
            if pump {
                concorde_gpu::boot::pump_start();
            }
        }
        let _span = trace::span("front: proc macros and the rounds after them");
        // From here on the program's build is the one that matters.
        concorde_cpu::set_beside(false);
        let q = concorde_cpu::after_boot();
        syn.set_qos(q);
        ex.pool.set_qos_others(q);
        ex.pm_hold(false);
        rounds += ex.run(&mut syn, opts.max_rounds.saturating_sub(rounds))?;
    }
    let span = trace::span("front: header type macros");
    // The type macros of headers (no item round takes them: they are not items).
    let more = ex.expand_header_types(&mut syn, 8)?;
    header_types.add(&more);
    drop(span);
    if !opts.pm_host_crates.is_empty() && !decls_made {
        let _span = trace::span("front: proc-macro declarations");
        let krates: Vec<u16> = opts
            .pm_host_crates
            .iter()
            .filter_map(|&i| map.to_ex.get(n_std + i).filter(|&&c| c != u32::MAX).map(|&c| c as u16))
            .collect();
        let decls = ex.expand_proc_macro_decls(&mut syn, &krates)?;
        if let Some(tx) = &opts.pm_decls {
            let _ = tx.send(decls);
        }
    }
    let mut harness_crate = None;
    if let Some(abort) = opts.harness {
        let _span = trace::span("front: test harness");
        // The crate under test is the user crate, the last one loaded (the libraries before it are user crates too;
        // an empty root file has no nodes, so no crate: rustc's harness would still run its zero tests).
        let user =
            ld.crates.iter().rposition(|c| c.user).map(|c| map.to_ex[c]).filter(|&c| c != concorde_expand::arena::NONE);
        let krate = user.ok_or("--test: the crate under test is empty (no tokens), which is not supported")? as u16;
        ex.expand_test_harness(&mut syn, concorde_expand::driver::HarnessCfg { krate, abort })?;
        harness_crate = Some(krate);
    }
    syntax_errors(&ex)?;
    tm.expand = ms(t) - tm.bodies - tm.host;
    if opts.bodies {
        let t = Instant::now();
        let _span = trace::span("front: bodies");
        let gpu = gpu_parser.as_ref().map(|p| (&ctx, p));
        let room = std::env::var_os("CONCORDE_FRONT_BODY_ROOM")
            .is_none_or(|v| v != "0")
            .then_some((ld.n_tokens / 2, ld.n_nodes * 2))
            .filter(|_| !pm_split);
        let st = crate::bodies::expand_all(&mut ex, &mut syn, gpu, early, room)?;
        match body_stats.as_mut() {
            Some(b) => b.add(&st),
            None => body_stats = Some(st),
        }
        tm.bodies += ms(t);
        syntax_errors(&ex)?;
    }
    missing_modules(&ld, &ex, None)?;
    if let Some(krate) = harness_crate {
        ex.clean_entry_points(krate);
    }
    drop(recycling);
    let tail = match tail.take() {
        Some(t) => t,
        None => Tail::fresh(&ctx, &ex)?,
    };
    let stats = Made { rounds, body_stats, header_types };
    // The program's world of a shared build may need only its own bodies' paths.
    let own = program_lo.filter(|_| opts.share.as_ref().is_some_and(|s| s.own_bodies_only));
    world_of(opts, t0, ctx, ld, map, ex, tm, tail, stats, (None, own), side)
}

/// The buffers the splice and the GPU stages of a world take: the splice's columns, the token buffers, the type
/// stage's tables (made early and made resident during the expansion, for the first world) and the batches that make
/// them resident.
struct Tail {
    cols: splice::Cols,
    tb: upload::TokBufs,
    reserve: Option<concorde_ty::Reserve>,
    warm: Option<(concorde_gpu::PendingBatch, concorde_gpu::PendingBatch)>,
    /// The splice's room: an upper bound of the arena it makes.
    est: usize,
}

impl Tail {
    /// Buffers for the expander's arena and tokens as they are now (the second world of a shared build).
    fn fresh(ctx: &MetalContext, ex: &Expander) -> Result<Tail, String> {
        let n = ex.arena.len();
        Ok(Tail {
            cols: splice::Cols::alloc(ctx, n)?,
            tb: upload::TokBufs::alloc(ctx, ex)?,
            reserve: Some(concorde_ty::Reserve::new(ctx, n)?),
            warm: None,
            est: n,
        })
    }
}

/// What the expansion made, for `Front`.
struct Made {
    rounds: usize,
    body_stats: Option<concorde_expand::driver::BodyStats>,
    header_types: concorde_expand::driver::BodyStats,
}

/// Expander ids of the libraries `libs` (indices in `Options::libs`) that were loaded.
fn ex_ids(map: &CrateMap, n_std: usize, libs: &[usize]) -> Vec<u16> {
    libs.iter().filter_map(|&i| map.to_ex.get(n_std + i).filter(|&&c| c != u32::MAX).map(|&c| c as u16)).collect()
}

/// The rest of the front once the crates `..limit` (all with `None`) are expanded: the splice of those crates, the
/// inputs of the GPU stages, resolve, the header pass (or every body's paths) and collect, with `side` over the
/// expander beside them.
#[allow(clippy::too_many_arguments)]
fn world_of<R: Send, S: Fn(&Expander, Option<u16>) -> R + Sync>(
    opts: &Options,
    t0: Instant,
    ctx: MetalContext,
    ld: Loaded,
    map: CrateMap,
    mut ex: Expander,
    mut tm: Timings,
    tail: Tail,
    made: Made,
    crates: (Option<usize>, Option<u16>),
    side: &S,
) -> Result<(Front, R), String> {
    // The crates spliced (`..limit`, all with `None`), and the first crate whose bodies get their paths (all with `None`).
    let (limit, own) = crates;
    let Tail { cols, tb, reserve, warm, est } = tail;
    let mut reserve = reserve;
    let unresolved_calls = ex.pending_calls();
    // The token columns and the sources are final: copy them into Metal buffers on worker threads while this thread
    // splices.
    let t = Instant::now();
    let span = trace::span("front: names, upload prep");
    let nm = inputs::intern_names(&mut ex);
    if let Some((warm, warm_tables)) = warm {
        warm.wait()?;
        warm_tables.wait()?;
    }
    // The resolver's limit-sized tables, for an upper bound of the spliced arena (the splice's columns' room), made
    // resident while the CPU splices (the GPU is idle then): otherwise the resolver's first command buffer waits for
    // them. `CONCORDE_FRONT_RESOLVE_RESERVE=0` leaves them to the resolver.
    let resolve_reserve = if std::env::var_os("CONCORDE_FRONT_RESOLVE_RESERVE").is_none_or(|v| v != "0") {
        let r = concorde_resolve::reserve::Reserve::new(&ctx, est.max(ex.arena.len()), ex.crates.len() + 1)?;
        let warm = upload::make_resident(&ctx, &[], &[], r.buffers())?;
        Some((r, warm))
    } else {
        None
    };
    let mut tb = tb.fit(&ctx, &ex)?;
    let tasks = tb.tasks(&ex);
    let mut cols = cols;
    if cols.cap() < ex.arena.len() {
        cols = splice::Cols::alloc(&ctx, ex.arena.len())?;
    }
    tm.stage = ms(t);
    drop(span);
    let seq = std::env::var_os("CONCORDE_FRONT_SEQ").is_some();
    let (early, tasks) = if seq { (tasks, vec![]) } else { (vec![], tasks) };
    let (merged, cols) = upload::overlapped(tasks, || {
        let t = Instant::now();
        let _span = trace::span("front: splice");
        let r = splice::splice(&ex, &ld, &map, cols, limit);
        tm.splice = ms(t);
        r
    })?;
    let cfg_attr = merged.cfg_attr;
    let tw = Instant::now();
    upload::par(early);
    tm.overlap_wait = ms(tw) + ms(t) - tm.stage - tm.splice;
    let t = Instant::now();
    let span = trace::span("front: stage inputs");
    let staged = inputs::stage(&ctx, &ex, &nm, &merged, cols, tb)?;
    let resolve_reserve = match resolve_reserve {
        Some((r, warm)) => {
            warm.wait()?;
            Some(r)
        }
        None => None,
    };
    drop(span);
    // From here on the expander is only read until it moves into `Front`, after the side job is joined; resolve, body
    // paths and collect mostly wait for the GPU meanwhile. (Started before the splice, the job slowed the splice down
    // from about 11 to 17-21 ms: both allocate and fault in memory.)
    let side = crate::side::Side::start(&ex, move |e: &Expander| side(e, own));
    // The bodies whose paths are made (`World::body_paths`): with `own`, those of its crates on (the last ones).
    let path_leaves: Option<Vec<u32>> = own.and_then(|c| merged.range.get(c as usize)).map(|r| {
        let lo = r.0;
        merged.body_leaves.iter().copied().filter(|&l| l >= lo).collect()
    });
    tm.stage += ms(t);

    if std::env::var_os("CONCORDE_FRONT_CPU_RESOLVE").is_some() {
        // Measurement only: the single-threaded CPU twin on the same input, before the GPU run.
        let t = Instant::now();
        let c = concorde_resolve::cpu::resolve_cpu(&staged.resolve_input(), true);
        eprintln!("[front] CPU twin of resolve: {:.1} ms wall, {:?}", ms(t), c.times);
    }
    // Every body's paths, and the records of type paths merged into the header path table, so the headers of items
    // declared inside bodies resolve in collect. With `Options::defer_body_paths` the caller makes them after collect
    // (`World::body_paths`), and the front runs only the header pass here: the records of the type paths and trait
    // bounds outside item-free body subtrees (all collect reads of the bodies), merged; resolve, the header pass and
    // collect then run as one chain of command buffers (`chain.rs`). Without the deferral the header pass would only
    // add its own time, so the full pass runs here, before collect. `CONCORDE_FRONT_BODY_PATHS=0` leaves both out (the
    // first runs of a changed body kernel on small inputs).
    let body_on = opts.bodies && std::env::var_os("CONCORDE_FRONT_BODY_PATHS").is_none_or(|v| v != "0");
    let body_paths_deferred = body_on && opts.defer_body_paths;
    let twice = std::env::var_os("CONCORDE_FRONT_TWICE").is_some();
    let (mut chained, mut body_paths_pending) = (None, None);
    let resolved = if body_paths_deferred && !twice && crate::chain::enabled() {
        let reserves = (resolve_reserve, reserve.take().unwrap());
        let c = crate::chain::resolve_and_collect(&ctx, &staged, &merged, path_leaves.as_deref(), reserves, &mut tm)?;
        chained = Some(c.lowered);
        body_paths_pending = c.bodies;
        c.resolved
    } else {
        let t = Instant::now();
        let span = trace::span("front: resolve");
        let r = concorde_resolve::resolve_headers(&ctx, &staged.resolve_input())?;
        drop(span);
        tm.resolve = ms(t);
        r
    };
    if std::env::var_os("CONCORDE_FRONT_TRACE").is_some() {
        use concorde_resolve::consts::{slot, st};
        let (r, sa) = (&resolved, resolved.status.as_slice());
        eprintln!(
            "[front] {:.1} ms; nodes {}, defs {}, imports {}, paths {}, unresolved {}, ambiguous {}, duplicates {}, overflow {}",
            tm.resolve,
            merged.n,
            r.n(slot::DEFS),
            r.n(slot::IMPORTS),
            r.n(slot::PATHS),
            sa[st::UNRESOLVED],
            sa[st::AMBIGUOUS],
            sa[st::DUPLICATES],
            sa[st::OVERFLOW]
        );
    }

    let mut body_paths = None;
    if chained.is_some() {
        // Done in the chain.
    } else if body_paths_deferred {
        let t = Instant::now();
        let _span = trace::span("front: header paths");
        let arena = staged.arena();
        let hyg = staged.resolve_input().hygiene;
        resolved.resolve_body_heads(&ctx, &arena, hyg, &staged.node_flags, &merged.body_leaves)?;
        tm.head_resolve = ms(t);
    } else if body_on {
        let t = Instant::now();
        let _span = trace::span("front: body paths");
        let arena = staged.arena();
        let br = resolved.resolve_bodies(&ctx, &arena, staged.resolve_input().hygiene, &merged.body_leaves, true)?;
        tm.body_resolve = ms(t);
        body_paths = Some(br);
    }

    let lowered = match chained {
        Some(l) => l,
        None => {
            if twice {
                let t = Instant::now();
                let l = concorde_ty::lower_headers(&ctx, &staged.ty_input(&resolved))?;
                eprintln!("[front] first collect {:.1} ms: {:?}", ms(t), l.stats);
            }
            let t = Instant::now();
            let _span = trace::span("front: collect");
            let l = concorde_ty::lower_headers_reserved(&ctx, &staged.ty_input(&resolved), reserve.take().unwrap())?;
            tm.collect = ms(t);
            l
        }
    };
    let w = Instant::now();
    let side = {
        let _span = trace::span("front: wait for the side job");
        match side.join() {
            Ok(s) => s,
            Err(e) => {
                if let Some(b) = body_paths_pending {
                    b.abandon();
                }
                return Err(e);
            }
        }
    };
    tm.side_wait = ms(w);
    tm.total = ms(t0);
    let diags = ex.diags.clone();
    let front = Front {
        ctx,
        ld,
        map,
        ex,
        merged,
        staged,
        resolved,
        lowered,
        cfg_attr,
        rounds: made.rounds,
        body_stats: made.body_stats,
        header_types: made.header_types,
        body_paths,
        body_paths_deferred,
        body_paths_pending,
        path_leaves,
        unresolved_calls,
        diags,
        timings: tm,
    };
    Ok((front, side))
}

/// A `mod name;` whose file is not there (`Loaded::missing_mods`) fails the build if its declaration is still there after
/// expansion: rustc loads the file when expansion reaches the declaration, which an attribute macro consuming the module
/// around it (`#[attr] mod m { mod gone; }`) never lets happen.
/// With `limit`, only the crates before that expander id (the host's world of a shared build).
fn missing_modules(ld: &Loaded, ex: &Expander, limit: Option<u16>) -> Result<(), String> {
    let live = |node: u32| {
        let (mut n, mut steps) = (node, 0);
        // Up the parents (a forest: bounded by the arena's size).
        while n != concorde_expand::arena::NONE && (n as usize) < ex.arena.len() && steps <= ex.arena.len() {
            if ex.dead[n as usize] != 0 {
                return false;
            }
            n = ex.arena.parent[n as usize];
            steps += 1;
        }
        true
    };
    let kept: Vec<&str> = ld
        .missing_mods
        .iter()
        .filter(|(m, _)| ld.modules.get(*m as usize).is_none_or(|r| r.decl_node == u32::MAX || live(r.decl_node)))
        .filter(|(m, _)| {
            let Some(lim) = limit else { return true };
            let node = ld.modules.get(*m as usize).map_or(u32::MAX, |r| r.decl_node);
            node == u32::MAX || (node as usize) >= ex.arena.len() || ex.crate_of(node) < lim
        })
        .map(|(_, msg)| msg.as_str())
        .collect();
    match kept.is_empty() {
        true => Ok(()),
        false => Err(format!("{} file(s) not found: {}", kept.len(), kept.join("; "))),
    }
}

/// A parse error in a loaded file (`Loaded::diags`, none on the std graph) fails the build, as rustc's does: the file's
/// arena would be spliced without what the error cut off.
fn load_syntax_errors(ld: &Loaded) -> Result<(), String> {
    // A file brought in by `include!` is parsed by the loader as items, but the expander reads it again and parses it
    // as what its position takes (`include!("f.rs")` in a body may be an expression or statements: tests/ui
    // `macro-comma-support-rpass.rs`), reporting its own errors: the loader's are not the file's.
    let included = |d: &&concorde_load::output::Diag| {
        ld.files.get(d.file as usize).is_some_and(|r| r.kind == concorde_load::output::FileKind::Include)
    };
    let errs: Vec<_> = ld.diags.iter().filter(|d| !included(d)).collect();
    let Some(d) = errs.first() else { return Ok(()) };
    let f = d.file as usize;
    let path = ld.files.get(f).map_or_else(|| "<unknown file>".into(), |r| r.path.display().to_string());
    let at = match (ld.lo().get(d.token as usize), ld.file_start.get(f)) {
        (Some(&lo), Some(&start)) if start <= lo => {
            let text = &ld.src()[start as usize..lo as usize];
            let line = 1 + text.iter().filter(|&&b| b == b'\n').count();
            let col = 1 + text.iter().rev().take_while(|&&b| b != b'\n').count();
            format!("{path}:{line}:{col}")
        }
        _ => path,
    };
    Err(more(format!("parse error: {} at {at}", d.message), errs.len()))
}

/// A unit that fails to parse (an expansion's output or a body) leaves nodes whose subtree sizes are not consistent:
/// splicing them would copy nodes twice or drop them (`binding/pat-ranges.rs` wrote 4.29M rows into columns of 2.95M,
/// a body parsed as nothing ran an empty `main`), so any parse error fails the build, as rustc's does.
fn syntax_errors(ex: &Expander) -> Result<(), String> {
    // An expanded `compile_error!` fails the build (a proc macro's way of reporting an error, too).
    if let Some(d) = ex.diags.iter().find(|d| d.msg.starts_with("compile_error!: ")) {
        let at = match (d.node as usize) < ex.arena.len() {
            true => ex.locate(ex.arena.tok_lo[d.node as usize] as usize),
            false => None,
        };
        let at = at.map_or(String::new(), |(path, line, col)| format!(" at {}:{line}:{col}", path.display()));
        let n = ex.diags.iter().filter(|d| d.msg.starts_with("compile_error!: ")).count();
        return Err(more(format!("{}{at}", &d.msg["compile_error!: ".len()..]), n));
    }
    let Some(e) = ex.syntax_errors.first() else { return Ok(()) };
    let at = |tok: usize| match ex.locate(tok) {
        Some((path, line, col)) => format!(" at {}:{line}:{col}", path.display()),
        None => String::new(),
    };
    let first = match e.call {
        // An output's tokens are the macro's: name the call.
        c if c != concorde_expand::arena::NONE => {
            format!("parse error in a macro's output: {}{}", e.message, at(ex.arena.tok_lo[c as usize] as usize))
        }
        // A proc macro's error (its panic, an error it emitted, the host's failure): not a parse error.
        _ if e.message.starts_with("error: ") => format!("{}{}", &e.message[7..], at(e.token as usize)),
        _ => format!("parse error: {}{}", e.message, at(e.token as usize)),
    };
    Err(more(first, ex.syntax_errors.len()))
}

fn more(first: String, n: usize) -> String {
    if n > 1 { format!("{first} (and {} more)", n - 1) } else { first }
}

/// The world but its Metal context (`World::into_parts`): held to be freed, or (the host's world of a shared build,
/// `run_shared`) to give the expander and the loader's output back to the front.
pub struct WorldRest(Box<RestParts>);

type RestParts = (
    concorde_resolve::harness::Corpus,
    Resolved,
    Lowered,
    Expander,
    Loaded,
    Option<concorde_resolve::bodies::BodyRes>,
    Vec<u32>,
    Option<(Vec<u32>, crate::compat::HygieneCols)>,
);

impl WorldRest {
    /// Frees the world, its parts at once on threads of their own (the staged corpus, the resolver's tables and the
    /// type stage's tables are mostly Metal buffers, whose release is the kernel's work; the expander and the loader
    /// are heap), and returns when all are freed: 4.6-6.6 ms instead of 7.6-10.5 ms one after the other (std hello,
    /// beside code generation and the other freeing threads, load 15; docs/SPEED.md, "Exit").
    pub fn free(self) {
        /// A part on its way to the thread that frees it.
        struct Part<T>(T);
        // SAFETY: the world is held only to be freed (`World::into_parts`): each part is dropped by one thread and
        // touched by no other, and Metal objects may be released on any thread.
        unsafe impl<T> Send for Part<T> {}
        let (corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred) = *self.0;
        let parts = (Part(corpus), Part(resolved), Part(lowered), Part(ex), Part(ld));
        let rest = (bodies, merged_old, deferred);
        std::thread::scope(|s| {
            let (a, b, c, d, e) = parts;
            s.spawn(move || drop(a));
            s.spawn(move || drop(b));
            s.spawn(move || drop(c));
            s.spawn(move || drop(d));
            s.spawn(move || drop(e));
            drop(rest);
        });
    }

    /// The expander and the loader's output, which the front of a shared build goes on with (`run_shared`); the rest
    /// is freed on a thread of its own.
    pub fn into_front(self) -> (Expander, Loaded) {
        /// The rest on its way to the thread that frees it.
        struct Part<T>(T);
        // SAFETY: as in `free`: each part is dropped by one thread and touched by no other.
        unsafe impl<T> Send for Part<T> {}
        let (corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred) = *self.0;
        let rest = Part((corpus, resolved, lowered, bodies, merged_old, deferred));
        std::thread::spawn(move || {
            let rest = rest;
            drop(rest);
        });
        (ex, ld)
    }
}

pub struct World {
    pub ctx: MetalContext,
    pub corpus: concorde_resolve::harness::Corpus,
    pub resolved: Resolved,
    pub lowered: Lowered,
    pub ex: Expander,
    pub ld: Loaded,
    pub timings: Timings,
    /// Milliseconds spent moving the buffers into the `Corpus` (`compat`).
    pub compat_ms: f64,
    /// The resolved paths of every body (`Options::bodies`), and the expander node of every arena node
    /// (`Merged::old`), which maps the records' arena nodes back to the expander's.
    pub bodies: Option<concorde_resolve::bodies::BodyRes>,
    pub merged_old: Vec<u32>,
    /// What `body_paths` reads with `Options::defer_body_paths`: the body leaves and the hygiene columns.
    deferred: Option<(Vec<u32>, crate::compat::HygieneCols)>,
    /// Every body's paths started in the front (`Front::body_paths_pending`), taken by `body_paths`.
    pending: std::cell::RefCell<Option<concorde_resolve::chained::BodiesBegun>>,
}

impl Front {
    pub fn into_world(self) -> Result<World, String> {
        let t = Instant::now();
        let (corpus, hyg) = crate::compat::corpus(&self.ctx, &self.ex, &self.ld, self.staged)?;
        let leaves = self.path_leaves.unwrap_or(self.merged.body_leaves);
        let deferred = self.body_paths_deferred.then_some((leaves, hyg));
        Ok(World {
            ctx: self.ctx,
            corpus,
            resolved: self.resolved,
            lowered: self.lowered,
            ex: self.ex,
            ld: self.ld,
            timings: self.timings,
            compat_ms: ms(t),
            bodies: self.body_paths,
            merged_old: self.merged.old,
            deferred,
            pending: std::cell::RefCell::new(self.body_paths_pending),
        })
    }
}

impl World {
    /// Drops everything but the Metal context, which is returned (it outlives every buffer made on it). The caller
    /// may do this on a thread of its own once nothing reads the world any more: the expander's columns, the staged
    /// corpus and the resolver's and the type stage's tables are about 1 GB, which the kernel's teardown at exit would
    /// otherwise walk.
    pub fn into_ctx(self) -> MetalContext {
        let World { ctx, .. } = self;
        ctx
    }

    /// The Metal context, and the rest of the world to free (`into_ctx`'s split, for a caller that still uses the
    /// context while another thread frees the rest).
    pub fn into_parts(self) -> (MetalContext, WorldRest) {
        let World { ctx, corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred, .. } = self;
        (ctx, WorldRest(Box::new((corpus, resolved, lowered, ex, ld, bodies, merged_old, deferred))))
    }

    /// With `Options::defer_body_paths`: every body's paths (`Resolved::resolve_bodies`, about 20 ms of GPU time), for
    /// `World::bodies`; `None` otherwise. Call it on the thread that owns the Metal context. It only reads the arena,
    /// the hygiene columns and the resolver's tables (no merge: the header path table keeps its `IN_BODY`
    /// placeholders for the type paths of item-free body subtrees, which collect skipped and nothing after the front
    /// reads), so other threads may read the world meanwhile (`concorde_check::prep::prepare_world_beside`).
    pub fn body_paths(&self) -> Result<Option<concorde_resolve::bodies::BodyRes>, String> {
        let Some((leaves, h)) = &self.deferred else { return Ok(None) };
        let _span = trace::span("front: body paths (deferred)");
        let hyg = concorde_resolve::Hygiene { tok_ctx: &h.tok_ctx, ctx_crate: &h.ctx_crate, n_ctx: h.n_ctx };
        let arena = self.corpus.input().arena;
        if let Some(b) = self.pending.borrow_mut().take() {
            return b.finish(&self.resolved, &arena, Some(hyg), leaves).map(Some);
        }
        self.resolved.resolve_bodies(&self.ctx, &arena, Some(hyg), leaves, false).map(Some)
    }
}
