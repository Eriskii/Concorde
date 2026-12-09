//! The driver: every stage once, in order, with a wall-clock breakdown.

use crate::adapt::{self, CrateMap};
use crate::cfgattr::{self, CfgAttrStats};
use crate::inputs::{self, Staged};
use crate::splice::{self, Merged};
use crate::upload;
use concorde_expand::driver::{Diag, Expander};
use concorde_expand::syntax_glue::Syn;
use concorde_gpu::MetalContext;
use concorde_load::{LoadOptions, Loaded, Loader, UserCrate};
use concorde_resolve::Resolved;
use concorde_ty::Lowered;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Options {
    /// `<sysroot>/lib/rustlib/src/rust/library`.
    pub library: PathBuf,
    pub user: Option<UserCrate>,
    /// Leave `core_arch` / `core_simd` unread (the default of the loader and the metric).
    pub lazy: bool,
    /// Worker threads of the loader and of the expansion parser (0: the loader's default).
    pub threads: usize,
    pub max_rounds: usize,
}

impl Options {
    pub fn new(library: impl Into<PathBuf>) -> Options {
        Options { library: library.into(), user: None, lazy: true, threads: 0, max_rounds: 200 }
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
    pub splice: f64,
    pub cfg_attr: f64,
    pub stage: f64,
    /// Waiting for the token copies after the splice finished.
    pub overlap_wait: f64,
    pub resolve: f64,
    pub collect: f64,
    pub total: f64,
}

impl Timings {
    pub fn report(&self) -> String {
        format!(
            "load {:.1} | adapt {:.1} | expand {:.1} | splice {:.1} | cfg_attr {:.1} | upload {:.1} (+{:.1} wait) | resolve {:.1} | \
             collect {:.1} | ctx {:.1} | grammar-wait {:.1} | total {:.1} ms",
            self.load,
            self.adapt,
            self.expand,
            self.splice,
            self.cfg_attr,
            self.stage,
            self.overlap_wait,
            self.resolve,
            self.collect,
            self.ctx,
            self.wait_helpers,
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
    /// Calls the expander could not resolve (nothing found for their macro name).
    pub unresolved_calls: usize,
    pub diags: Vec<Diag>,
    pub timings: Timings,
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Runs the whole front half. `t0` is the process start (for the total).
pub fn run(opts: &Options, t0: Instant) -> Result<Front, String> {
    let mut tm = Timings::default();
    // Keep the GPU clocks climbing during the long CPU stages; `CommandBatch::commit` hands over by itself.
    if std::env::var_os("CONCORDE_FRONT_PUMP").is_none_or(|v| v != "0") {
        concorde_gpu::boot::pump_start();
    }
    // Helper: the expansion parser's grammar (the Metal device is created by `concorde_gpu::boot_at_start!` in a binary
    // that opts in; otherwise `MetalContext::empty` creates it on first use, below).
    let threads = opts.threads;
    let syn_thread = std::thread::spawn(move || Syn::new(if threads == 0 { 8 } else { threads }));

    let t = Instant::now();
    let loader = Loader::new(opts.threads)?;
    let mut lo = LoadOptions::new(&opts.library);
    lo.user = opts.user.clone();
    lo.lazy = opts.lazy;
    let ld = loader.load(lo)?;
    tm.load = ms(t);

    // The device exists by now (it was created while the loader ran). The splice's destination columns are allocated
    // at an upper bound and their pages faulted in on a helper thread during the expansion.
    let w = Instant::now();
    let mut ctx = MetalContext::empty()?;
    concorde_resolve::register(&mut ctx)?;
    concorde_ty::register(&mut ctx)?;
    tm.ctx = ms(w);
    let est = ld.n_nodes * 2 + (1 << 16);
    let prefault = splice::Cols::alloc(&ctx, est)?.prefault_async(ld.n_nodes * 9 / 5);

    let t = Instant::now();
    let map = CrateMap::new(&ld);
    let mut ex = adapt::expander(&ld, &map);
    tm.adapt = ms(t);

    let t = Instant::now();
    let w = Instant::now();
    let mut syn = syn_thread.join().map_err(|_| "parser thread panicked")??;
    tm.wait_helpers += ms(w);
    let ts = Instant::now();
    ex.start();
    if std::env::var_os("CONCORDE_FRONT_ROUNDS").is_some() {
        eprintln!("[front] expander start (cfg + scan of the roots) {:.1} ms", ms(ts));
    }
    let rounds = ex.run(&mut syn, opts.max_rounds)?;
    // Bodies with block-level items: parsed now, so their items are in the tree the header stages see.
    let tb = Instant::now();
    let block_bodies = ex.expand_block_item_bodies(&mut syn)?;
    if std::env::var_os("CONCORDE_FRONT_ROUNDS").is_some() {
        eprintln!("[front] bodies with block-level items: {block_bodies} ({:.1} ms)", ms(tb));
    }
    let unresolved_calls = ex.pending_calls();
    tm.expand = ms(t);

    // The token columns and the sources are final: copy them into Metal buffers on worker threads while this thread
    // splices.
    let t = Instant::now();
    let nm = inputs::intern_names(&mut ex);
    let mut tb = upload::TokBufs::alloc(&ctx, &ex)?;
    let tasks = tb.tasks(&ex);
    let mut cols = prefault.join();
    if cols.cap() < ex.arena.len() {
        cols = splice::Cols::alloc(&ctx, ex.arena.len())?;
    }
    tm.stage = ms(t);
    let seq = std::env::var_os("CONCORDE_FRONT_SEQ").is_some();
    let (early, tasks) = if seq { (tasks, vec![]) } else { (vec![], tasks) };
    let (merged, cols, cfg_attr) = upload::overlapped(tasks, || {
        let t = Instant::now();
        let (merged, mut cols) = splice::splice(&ex, &ld, &map, cols);
        tm.splice = ms(t);
        let t = Instant::now();
        let cfg_attr = cfgattr::apply(&ex, &merged, &mut cols);
        tm.cfg_attr = ms(t);
        (merged, cols, cfg_attr)
    });
    let tw = Instant::now();
    upload::par(early);
    tm.overlap_wait = ms(tw) + ms(t) - tm.stage - tm.splice - tm.cfg_attr;
    let t = Instant::now();
    let staged = inputs::stage(&ctx, &ex, &nm, &merged, cols, tb)?;
    tm.stage += ms(t);

    if std::env::var_os("CONCORDE_FRONT_CPU_RESOLVE").is_some() {
        // Measurement only: the single-threaded CPU twin on the same input, before the GPU run.
        let t = Instant::now();
        let c = concorde_resolve::cpu::resolve_cpu(&staged.resolve_input(), true);
        eprintln!("[front] CPU twin of resolve: {:.1} ms wall, {:?}", ms(t), c.times);
    }
    let t = Instant::now();
    let resolved = concorde_resolve::resolve_headers(&ctx, &staged.resolve_input())?;
    tm.resolve = ms(t);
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

    if std::env::var_os("CONCORDE_FRONT_TWICE").is_some() {
        let t = Instant::now();
        let l = concorde_ty::lower_headers(&ctx, &staged.ty_input(&resolved))?;
        eprintln!("[front] first collect {:.1} ms: {:?}", ms(t), l.stats);
    }
    let t = Instant::now();
    let lowered = concorde_ty::lower_headers(&ctx, &staged.ty_input(&resolved))?;
    tm.collect = ms(t);
    tm.total = ms(t0);
    let diags = ex.diags.clone();
    Ok(Front {
        ctx,
        ld,
        map,
        ex,
        merged,
        staged,
        resolved,
        lowered,
        cfg_attr,
        rounds,
        unresolved_calls,
        diags,
        timings: tm,
    })
}

/// Everything the oracle comparisons and the solver read, with the staged buffers moved into the harness' `Corpus`.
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
}

impl Front {
    pub fn into_world(self) -> Result<World, String> {
        let t = Instant::now();
        let corpus = crate::compat::corpus(&self.ctx, &self.ex, &self.ld, self.staged)?;
        Ok(World {
            ctx: self.ctx,
            corpus,
            resolved: self.resolved,
            lowered: self.lowered,
            ex: self.ex,
            ld: self.ld,
            timings: self.timings,
            compat_ms: ms(t),
        })
    }
}
