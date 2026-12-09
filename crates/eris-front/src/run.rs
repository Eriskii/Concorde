//! The driver: every stage once, in order, with a wall-clock breakdown.

use crate::adapt::{self, CrateMap};
use crate::cfgattr::{self, CfgAttrStats};
use crate::inputs::{self, Staged};
use crate::splice::{self, Merged};
use eris_expand::driver::{Diag, Expander};
use eris_expand::syntax_glue::Syn;
use eris_gpu::MetalContext;
use eris_load::{LoadOptions, Loaded, Loader, UserCrate};
use eris_resolve::Resolved;
use eris_ty::Lowered;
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
    pub resolve: f64,
    pub collect: f64,
    pub total: f64,
}

impl Timings {
    pub fn report(&self) -> String {
        format!(
            "load {:.1} | adapt {:.1} | expand {:.1} | splice {:.1} | cfg_attr {:.1} | upload {:.1} | resolve {:.1} | \
             collect {:.1} | ctx {:.1} | grammar-wait {:.1} | total {:.1} ms",
            self.load,
            self.adapt,
            self.expand,
            self.splice,
            self.cfg_attr,
            self.stage,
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
    // Helper: the expansion parser's grammar (the Metal device is created by `eris_gpu::boot_at_start!` in a binary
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

    let t = Instant::now();
    let map = CrateMap::new(&ld);
    let mut ex = adapt::expander(&ld, &map);
    tm.adapt = ms(t);

    let t = Instant::now();
    let w = Instant::now();
    let mut syn = syn_thread.join().map_err(|_| "parser thread panicked")??;
    tm.wait_helpers += ms(w);
    ex.start();
    let rounds = ex.run(&mut syn, opts.max_rounds)?;
    let unresolved_calls = ex.pending_calls();
    tm.expand = ms(t);

    let t = Instant::now();
    let merged = splice::splice(&ex, &ld, &map);
    tm.splice = ms(t);
    let mut merged = merged;
    let t = Instant::now();
    let cfg_attr = cfgattr::apply(&ex, &mut merged);
    tm.cfg_attr = ms(t);

    let w = Instant::now();
    let mut ctx = MetalContext::empty()?;
    eris_resolve::register(&mut ctx)?;
    eris_ty::register(&mut ctx)?;
    tm.ctx = ms(w);
    let t = Instant::now();
    let staged = inputs::stage(&ctx, &mut ex, &merged)?;
    tm.stage = ms(t);

    let t = Instant::now();
    let resolved = eris_resolve::resolve_headers(&ctx, &staged.resolve_input())?;
    tm.resolve = ms(t);
    if std::env::var_os("ERIS_FRONT_TRACE").is_some() {
        use eris_resolve::consts::{slot, st};
        let (r, sa) = (&resolved, resolved.status.as_slice());
        eprintln!(
            "[front] {:.1} ms; nodes {}, defs {}, imports {}, paths {}, unresolved {}, ambiguous {}, duplicates {}, overflow {}",
            tm.resolve,
            merged.head.len(),
            r.n(slot::DEFS),
            r.n(slot::IMPORTS),
            r.n(slot::PATHS),
            sa[st::UNRESOLVED],
            sa[st::AMBIGUOUS],
            sa[st::DUPLICATES],
            sa[st::OVERFLOW]
        );
    }

    let t = Instant::now();
    let lowered = eris_ty::lower_headers(&ctx, &staged.ty_input(&resolved))?;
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
    pub corpus: eris_resolve::harness::Corpus,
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
