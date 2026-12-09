//! The entry points: [`Loader`] owns the thread pools and the parser, `Loader::load` runs the levels.

use crate::cfgset::CfgSet;
use crate::graph::{self, CrateSpec, STD_GRAPH};
use crate::output::*;
use crate::parser::{CpuHeaderParser, HeaderParser};
use crate::pending::{PendKind, Pending};
use crate::symbols::SymTab;
use crate::toks::NONE;
use eris_lex::cpu::{CpuLexer, SrcRegion};
use std::sync::Arc;
use std::time::Instant;

/// Thread pools and the header parser, created once per process (starting them overlaps file reading).
pub struct Loader {
    lexer: CpuLexer,
    parser: Arc<dyn HeaderParser>,
}

impl Loader {
    /// `threads` threads in each of the two pools (0: one fewer than the cores, as `CpuLexer::new`).
    pub fn new(threads: usize) -> Result<Self, String> {
        let lexer = CpuLexer::new(threads);
        let parser = CpuHeaderParser::new(lexer.threads())?;
        Ok(Self { lexer, parser: Arc::new(parser) })
    }

    /// Different thread counts for the lexer pool (also used for this crate's own passes) and the parser pool: their
    /// idle threads spin after a job, so a big parser pool competes with the lexer's threads between levels.
    pub fn with_threads(lex_threads: usize, parse_threads: usize) -> Result<Self, String> {
        Ok(Self { lexer: CpuLexer::new(lex_threads), parser: Arc::new(CpuHeaderParser::new(parse_threads)?) })
    }

    /// With any header parser (the seam in `parser.rs`).
    pub fn with_parser(threads: usize, parser: Box<dyn HeaderParser>) -> Self {
        Self { lexer: CpuLexer::new(threads), parser: parser.into() }
    }

    pub fn lexer(&self) -> &CpuLexer {
        &self.lexer
    }

    pub fn parser(&self) -> &dyn HeaderParser {
        &*self.parser
    }

    pub(crate) fn parser_arc(&self) -> Arc<dyn HeaderParser> {
        self.parser.clone()
    }

    /// Loads the std graph (and the user crate, if any): every file, level by level, into one set of columns.
    pub fn load(&self, opts: LoadOptions) -> Result<Loaded, String> {
        let t0 = Instant::now();
        let n_std = STD_GRAPH.len();
        let user_id = n_std as u16;
        let mut crates = Vec::new();
        let mut crate_cfg = Vec::new();
        let mut roots: Vec<(u16, std::path::PathBuf)> = Vec::new();
        for (i, spec) in STD_GRAPH.iter().enumerate() {
            crates.push(std_crate_row(spec));
            crate_cfg.push(CfgSet::for_std_crate(spec));
            if opts.std && (spec.default || opts.proc_macro) {
                roots.push((i as u16, opts.library.join(spec.root)));
            }
        }
        if let Some(u) = &opts.user {
            crates.push(CrateRow {
                name: u.name.clone(),
                edition: u.edition,
                user: true,
                root_file: NONE,
                root_module: NONE,
                deps: ["alloc", "compiler_builtins", "core", "panic_unwind", "proc_macro", "std"]
                    .iter()
                    .map(|n| (n.to_string(), graph::crate_id(n).unwrap()))
                    .collect(),
                env: Vec::new(),
                cfgs: Vec::new(),
            });
            let set = CfgSet::for_user_crate(u.debug, &u.features, &u.cfgs);
            crates[user_id as usize].cfgs = set.to_strings();
            crate_cfg.push(set);
            roots.push((user_id, u.root.clone()));
        }
        let cap = opts.capacity;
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
            stats: LoadStats::default(),
            st: State {
                opts,
                crate_cfg,
                file_cx: Vec::new(),
                lazy: Vec::new(),
                name_fixups: Vec::new(),
                inflight: None,
            },
        };
        ld.syms.prefault();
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
        ld.run_levels(self, pending)?;
        ld.stats.total_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(ld)
    }
}

fn std_crate_row(spec: &CrateSpec) -> CrateRow {
    CrateRow {
        name: spec.name.to_string(),
        edition: spec.edition,
        user: false,
        root_file: NONE,
        root_module: NONE,
        deps: spec.deps.iter().map(|(n, c)| (n.to_string(), graph::crate_id(c).expect("known crate"))).collect(),
        env: spec.env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        cfgs: CfgSet::for_std_crate(spec).to_strings(),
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
