//! The entry points: [`Loader`] owns the thread pools and the parser, `Loader::load` runs the levels.

use crate::cfgset::CfgSet;
use crate::graph::{self, CrateSpec, STD_GRAPH};
use crate::output::*;
use crate::parser::{CpuHeaderParser, HeaderParser};
use crate::pending::{PendKind, Pending};
use crate::symbols::SymTab;
use crate::toks::NONE;
use concorde_cpu::{Pool, PoolConfig};
use concorde_lex::cpu::{CpuLexer, SrcRegion};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// The loader's thread pool, created once per process (starting it overlaps file reading). The level-by-level
/// loader's own pools (a lexer and a header parser, each with its own spinning threads) are only started if that
/// loader runs (`LoadOptions::stream` off, a custom parser, `Loaded::load_lazy`, or the fallback).
pub struct Loader {
    pool: Pool,
    lex_threads: usize,
    parse_threads: usize,
    lexer: OnceLock<CpuLexer>,
    parser: OnceLock<Arc<dyn HeaderParser>>,
    /// A parser that is not the CPU one: the streaming loader cannot be used.
    custom_parser: bool,
    /// Reusable streaming-loader worker state (`LexWorker` + `LoadWorker` megabyte buffers), checked out for one
    /// `load_stream` run and returned on completion (zero reaper OS thread, warm mappings across runs).
    stream_workers: Mutex<Option<crate::stream::StreamWorkers>>,
}

/// `threads` as a pool size. 0 honors pinned `Capabilities::global().cpu_threads` directly, or leaves 2 cores of
/// headroom for Metal boot (clamped to `[2.min(cores), 16]`).
fn thread_count(threads: usize) -> usize {
    if threads != 0 {
        return threads;
    }
    let caps = concorde_cpu::Capabilities::global();
    if caps.pinned {
        caps.cpu_threads.max(1)
    } else {
        let cores = caps.cpu_threads.max(1);
        (cores.saturating_sub(2)).clamp(2.min(cores), 16)
    }
}

impl Loader {
    /// Process-wide loader with default thread count: reuses its worker pool across builds without spawning or joining
    /// OS threads per compile.
    pub fn shared() -> &'static Self {
        static SHARED: OnceLock<Loader> = OnceLock::new();
        SHARED.get_or_init(|| Self::new(0).expect("shared loader"))
    }

    /// `threads` threads in the pool, and in each of the level-by-level loader's two pools if they are started (0:
    /// `cores - 2` clamped to `2..=16`, or exact pinned count).
    pub fn new(threads: usize) -> Result<Self, String> {
        Ok(Self::build(thread_count(threads), thread_count(threads), None))
    }

    /// Different thread counts for the lexer pool (also used for the level-by-level loader's own passes) and the
    /// parser pool: their idle threads spin after a job, so a big parser pool competes with the lexer's threads
    /// between levels. The streaming loader's pool has `lex_threads`.
    pub fn with_threads(lex_threads: usize, parse_threads: usize) -> Result<Self, String> {
        Ok(Self::build(thread_count(lex_threads), thread_count(parse_threads), None))
    }

    /// With any header parser (the seam in `parser.rs`); loads level by level.
    pub fn with_parser(threads: usize, parser: Box<dyn HeaderParser>) -> Self {
        Self::build(thread_count(threads), thread_count(threads), Some(parser.into()))
    }

    fn build(lex_threads: usize, parse_threads: usize, parser: Option<Arc<dyn HeaderParser>>) -> Self {
        let custom_parser = parser.is_some();
        let cell = OnceLock::new();
        if let Some(p) = parser {
            let _ = cell.set(p);
        }
        Loader {
            // The streaming loader runs one job on the pool; its workers park right after it (the pool's default),
            // so they take no cores from the stages that follow the load.
            pool: Pool::with_config(PoolConfig::new(lex_threads)),
            lex_threads,
            parse_threads,
            lexer: OnceLock::new(),
            parser: cell,
            custom_parser,
            stream_workers: Mutex::new(None),
        }
    }

    /// The streaming loader's pool.
    pub(crate) fn stream_pool(&self) -> &Pool {
        &self.pool
    }

    /// Checks out a clean set of streaming-loader workers (reusing pooled warm buffers if available and matching
    /// `threads`; any mismatched set is dropped inline without spawning a detached OS thread).
    pub(crate) fn take_stream_workers(&self, threads: usize) -> crate::stream::StreamWorkers {
        let cached = self.stream_workers.lock().unwrap().take();
        match cached {
            Some(mut w) if w.matches_threads(threads) => {
                w.reset();
                w
            }
            Some(old) => {
                drop(old);
                crate::stream::StreamWorkers::new(threads)
            }
            None => crate::stream::StreamWorkers::new(threads),
        }
    }

    /// Returns streaming-loader workers to the pool (keeping one warm set per `Loader`; any extra set from a
    /// concurrent load is dropped cleanly inline).
    pub(crate) fn return_stream_workers(&self, mut workers: crate::stream::StreamWorkers) {
        workers.clear_transient();
        let mut slot = self.stream_workers.lock().unwrap();
        if slot.is_none() {
            *slot = Some(workers);
        } else {
            drop(slot);
            drop(workers);
        }
    }

    /// The CPU lexer of the level-by-level loader (started on first use).
    pub fn lexer(&self) -> &CpuLexer {
        self.lexer.get_or_init(|| CpuLexer::new(self.lex_threads))
    }

    pub fn parser(&self) -> &dyn HeaderParser {
        &**self.parser_cell()
    }

    fn parser_cell(&self) -> &Arc<dyn HeaderParser> {
        self.parser
            .get_or_init(|| Arc::new(CpuHeaderParser::new(self.parse_threads).expect("the grammar of the CPU parser")))
    }

    pub(crate) fn parser_arc(&self) -> Arc<dyn HeaderParser> {
        self.parser_cell().clone()
    }

    /// Loads the std graph (and the user crate, if any): every file, level by level, into one set of columns.
    pub fn load(&self, opts: LoadOptions) -> Result<Loaded, String> {
        let t0 = Instant::now();
        let n_std = STD_GRAPH.len();
        let total_crates = n_std + opts.libs.len() + usize::from(opts.user.is_some());
        let mut crates = Vec::with_capacity(total_crates);
        let mut crate_cfg = Vec::with_capacity(total_crates);
        let mut roots: Vec<(u16, std::path::PathBuf)> = Vec::with_capacity(total_crates);
        for (i, spec) in STD_GRAPH.iter().enumerate() {
            let cfg = CfgSet::for_std_crate(spec);
            crates.push(std_crate_row(spec, &cfg));
            crate_cfg.push(cfg);
            let wanted = if graph::PROC_MACRO_CRATES.contains(&spec.name) {
                opts.proc_macro
            } else if graph::TEST_CRATES.contains(&spec.name) {
                opts.test
            } else {
                spec.default
            };
            if opts.std && wanted {
                roots.push((i as u16, opts.library.join(spec.root)));
            }
        }
        // The libraries, then the user crate (always the last crate).
        for (i, lib) in opts.libs.iter().enumerate() {
            let id = (n_std + i) as u16;
            let deps = lib.externs.iter().map(|(n, l)| (n.clone(), (n_std + l) as u16));
            let cfg = CfgSet::for_user_crate(lib.krate.debug, &lib.krate.features, &lib.krate.cfgs);
            crates.push(user_crate_row(&lib.krate, deps, lib.env.clone(), &cfg));
            crate_cfg.push(cfg);
            roots.push((id, lib.krate.root.clone()));
        }
        let user_id = (n_std + opts.libs.len()) as u16;
        if let Some(u) = &opts.user {
            let deps = opts.user_externs.iter().map(|(n, l)| (n.clone(), (n_std + l) as u16));
            let cfg = CfgSet::for_user_crate(u.debug, &u.features, &u.cfgs);
            crates.push(user_crate_row(u, deps, Vec::new(), &cfg));
            crate_cfg.push(cfg);
            roots.push((user_id, u.root.clone()));
        }
        let mut cap = opts.capacity;
        // Scale virtual-memory reservations automatically on large multi-crate graphs (e.g. 76-400 crate Bevy
        // workspaces) while preserving caller-specified overrides and keeping default std graphs untouched.
        if opts.libs.len() > 32 && cap == Capacity::default() {
            let scale = (1 + opts.libs.len() / 64).min(8);
            cap.src_bytes *= scale;
            cap.tokens *= scale;
            cap.nodes *= scale;
            cap.symbols *= scale;
        }
        let mut ld = Loaded {
            src: SrcRegion::alloc(cap.src_bytes)?,
            src_len: 0,
            cols: Arc::new(Columns::new(&cap)?),
            syms: Arc::new(SymTab::new(cap.symbols)?),
            n_tokens: 0,
            n_nodes: 0,
            files: Vec::new(),
            file_start: vec![0],
            file_tok: vec![0],
            file_node: Vec::new(),
            file_err: Vec::new(),
            crates,
            modules: Vec::new(),
            branches: Vec::new(),
            data: Vec::new(),
            diags: Vec::new(),
            missing_mods: Vec::new(),
            stats: LoadStats::default(),
            st: State {
                opts,
                crate_cfg,
                file_cx: Vec::new(),
                lazy: Vec::new(),
                name_fixups: Vec::new(),
                inflight: None,
                syms_indexed: true,
            },
        };
        let stream = ld.st.opts.stream && !self.custom_parser;
        if !stream {
            ld.syms.prefault();
        }
        let mut pending = Vec::new();
        for (c, path) in roots {
            let module = ld.modules.len() as u32;
            ld.modules.push(ModuleRow {
                crate_id: c,
                parent: NONE,
                name: NONE,
                decl_file: NONE,
                decl_node: NONE,
                decl_tok: NONE,
                body_file: NONE,
                flags: 0,
            });
            ld.crates[c as usize].root_module = module;
            pending.push(Pending {
                crate_id: c,
                module,
                kind: PendKind::Root,
                cands: vec![(path, None)],
                includer: NONE,
                path: Vec::new(),
            });
        }
        ld.stats.setup_ms = t0.elapsed().as_secs_f64() * 1e3;
        if stream {
            match ld.load_stream(self, pending) {
                Ok(stats) => ld.stats.stream = Some(stats),
                Err(crate::stream::StreamError::Fail(e)) => return Err(e),
                Err(crate::stream::StreamError::Mismatch(why)) => {
                    // Token discovery and the arena disagree: do it the slow, exact way.
                    if concorde_cpu::trace::front("") {
                        eprintln!("concorde-load: streaming load dropped: {why}");
                    }
                    let mut o = ld.st.opts.clone();
                    o.stream = false;
                    return self.load(o);
                }
            }
        } else {
            ld.run_levels(self, pending)?;
        }
        ld.stats.total_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(ld)
    }
}

/// The row of a user crate or a library compiled from source with it: the sysroot crates an `extern crate` may name
/// (`libc` and `test` with `rustc_private` / `test`; a crate that is not loaded is left out later), then the libraries
/// it names (`deps`).
fn user_crate_row(
    u: &UserCrate,
    deps: impl Iterator<Item = (String, u16)>,
    env: Vec<(String, String)>,
    cfg: &CfgSet,
) -> CrateRow {
    let sysroot = ["alloc", "compiler_builtins", "core", "libc", "panic_unwind", "proc_macro", "std", "test"];
    CrateRow {
        name: u.name.clone(),
        edition: u.edition,
        user: true,
        root_file: NONE,
        root_module: NONE,
        deps: sysroot.iter().map(|n| (n.to_string(), graph::crate_id(n).unwrap())).chain(deps).collect(),
        env,
        cfgs: cfg.to_strings(),
    }
}

fn std_crate_row(spec: &CrateSpec, cfg: &CfgSet) -> CrateRow {
    CrateRow {
        name: spec.name.to_string(),
        edition: spec.edition,
        user: false,
        root_file: NONE,
        root_module: NONE,
        deps: spec.deps.iter().map(|(n, c)| (n.to_string(), graph::crate_id(c).expect("known crate"))).collect(),
        env: spec.env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        cfgs: cfg.to_strings(),
    }
}

/// What a `load_lazy` call added.
#[derive(Clone, Debug, Default)]
pub struct LazyStats {
    pub files: usize,
    pub tokens: usize,
    pub nodes: usize,
    pub ms: f64,
}

impl Loaded {
    fn run_levels(&mut self, lo: &Loader, mut pending: Vec<Pending>) -> Result<(), String> {
        while !pending.is_empty() {
            let level = self.stats.levels.len();
            pending = self.run_level(lo, pending, level)?;
        }
        self.finish_merge()?;
        self.resolve_names();
        Ok(())
    }

    /// Gives macro-declared modules their name symbols (the name is a token somewhere once the files are in).
    fn resolve_names(&mut self) {
        let src = self.src.bytes();
        let mut left = Vec::new();
        for (m, name) in std::mem::take(&mut self.st.name_fixups) {
            match self.syms.lookup(src, name.as_bytes()).0 {
                crate::symbols::NEW => left.push((m, name)),
                id => self.modules[m as usize].name = id,
            }
        }
        self.st.name_fixups = left;
    }

    /// Modules recorded as lazy and not read yet (`core_arch`, `core_simd`).
    pub fn lazy_modules(&self) -> Vec<u32> {
        self.st.lazy.iter().filter(|l| !l.done).map(|l| l.module).collect()
    }

    /// Reads a lazy module and everything below it, appending to the columns (earlier indices do not change).
    /// Does nothing if it was loaded already.
    pub fn load_lazy(&mut self, lo: &Loader, module: u32) -> Result<LazyStats, String> {
        let t0 = Instant::now();
        let Some(e) = self.st.lazy.iter_mut().find(|l| l.module == module && !l.done) else {
            return Ok(LazyStats::default());
        };
        if !self.st.syms_indexed {
            let src = &self.src.bytes()[..self.src_len];
            self.syms.rebuild_index(src);
            self.st.syms_indexed = true;
        }
        e.done = true;
        let (crate_id, cands, path) = (e.crate_id, e.cands.clone(), e.path.clone());
        let before = (self.files.len(), self.n_tokens, self.n_nodes);
        let pending = vec![Pending { crate_id, module, kind: PendKind::Module, cands, includer: NONE, path }];
        self.run_levels(lo, pending)?;
        Ok(LazyStats {
            files: self.files.len() - before.0,
            tokens: self.n_tokens - before.1,
            nodes: self.n_nodes - before.2,
            ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }
}
