//! The only place that touches concorde-syntax: parsing produced tokens. A round's outputs are parsed in one call of the
//! CPU parser, one unit per expansion over its own token range: `ENTRY_FILE` for item lists (a `FILE` root per
//! expansion) and the fragment entry points (`CpuOptions::file_entry`) for expressions, statement lists, patterns,
//! types and bodies in bodies, with no wrapper tokens. The `lo` column handed to the parser is a counter (it only
//! uses it to find unit boundaries).

use crate::arena::Arena;
use crate::parse::{FragParser, Parsed, ParsedArena, SynError};
use crate::tok::Toks;
use concorde_syntax::cpu::{CpuOptions, CpuParser, Pool, Tokens};

/// Parses of at most this many tokens run on the calling thread via zero-`PageBuf` `FileParser`: avoids waking
/// `shared_pool()` and allocating/zeroing `PageBuf`s during small-to-medium body/host rounds (`<= 64K`, matching
/// `GPU_MIN_TOKENS` so host rounds overlapping with main-program expansion never contend on `shared_pool()`).
pub const SMALL_PARSE: usize = 1 << 16;

pub struct Syn {
    parser: CpuParser<'static>,
    program: &'static concorde_syntax::program::Program,
    /// Big parses run here: a pool of its own, or the process-wide one the expander also uses.
    pool: PoolRef,
    /// One thread, lazily created only on the rare syntax-error fallback for parses `<= SMALL_PARSE`.
    small: Option<Pool>,
    /// Reusable zero-`PageBuf` parser for single-thread parses (`<= SMALL_PARSE` tokens).
    fast: Option<concorde_syntax::cpu::FileParser>,
    opts: CpuOptions,
}

impl Syn {
    /// With a pool of `threads` threads of its own.
    pub fn new(threads: usize) -> Result<Syn, String> {
        Syn::with_pool(PoolRef::Own(Pool::new(threads)))
    }

    /// On the process-wide pool (`concorde_cpu::shared_pool`) that the expander's own phases use, so parses and
    /// expansion phases take turns on one set of threads instead of two pools spinning against each other. The pool
    /// is looked up at the first big parse (starting it earlier would spin its threads against the loader's).
    pub fn shared() -> Result<Syn, String> {
        Syn::with_pool(PoolRef::Shared)
    }

    /// On a caller-owned `'static` pool (e.g. a dedicated `beside` pool isolated from `shared_pool()` while a
    /// concurrent proc-macro host build runs on `shared_pool()`).
    pub fn with_static_pool(pool: &'static Pool) -> Result<Syn, String> {
        Syn::with_pool(PoolRef::Static(pool))
    }

    /// Switches subsequent large parses onto `concorde_cpu::shared_pool()` (e.g. once a concurrent host build finishes).
    pub fn use_shared_pool(&mut self) {
        self.pool = PoolRef::Shared;
    }

    fn with_pool(pool: PoolRef) -> Result<Syn, String> {
        // The grammar is built once per process and lives as long as it.
        static PROGRAM: std::sync::OnceLock<Result<&'static concorde_syntax::program::Program, String>> =
            std::sync::OnceLock::new();
        let program: &'static concorde_syntax::program::Program = *PROGRAM
            .get_or_init(|| Ok(Box::leak(Box::new(concorde_syntax::grammar::build()?))))
            .as_ref()
            .map_err(Clone::clone)?;
        // `ParsedArena::Cpu` reads only the 6 AST columns and errors (never `ast.rec` or `CpuSyntax::bodies`).
        let mut opts = CpuOptions::exact();
        opts.need_rec = false;
        opts.need_bodies = false;
        // Eagerly initialize `FileParser` here (runs on `h_syn` overlapped with `MetalContext::empty()` / `load()`
        // instead of stalling the first small body parse by ~7-9 ms on every `build.rs` snapshot build).
        let fast = Some(concorde_syntax::cpu::FileParser::new()?);
        Ok(Syn { parser: CpuParser::new(program)?, program, pool, small: None, fast, opts })
    }

    /// A job that faults in, on `threads` threads of a pool of its own, the memory a parse of about `tokens` tokens in
    /// `pieces` pieces takes (`CpuParser::prefault_plan`: the parse's buffers then come from those pages), to run on
    /// another thread while the expansion before that parse runs. An estimate that is too small leaves the rest to
    /// fault during the parse, as without it.
    pub fn prefault_job(&self, tokens: usize, pieces: usize, threads: usize) -> impl FnOnce() + Send + 'static {
        let opts = self.opts.clone();
        move || {
            let _ = CpuParser::prefault_plan(&Pool::new(threads), tokens, pieces, &opts);
        }
    }

    /// Spawns a background deep parse of token columns using this parser's grammar on `threads` dedicated worker
    /// threads, returning a handle that yields the `Parsed` result (`Early::start_cpu`).
    pub fn parse_cols_bg(
        &self,
        kind: Vec<u8>,
        flags: Vec<u8>,
        aux: Vec<u32>,
        starts: Vec<u32>,
        entries: Vec<u32>,
        threads: usize,
    ) -> std::thread::JoinHandle<Result<Parsed, String>> {
        self.parse_cols_bg_qos(kind, flags, aux, starts, entries, threads, None)
    }

    /// Like [`parse_cols_bg`](Self::parse_cols_bg), optionally pinning the background pool's QoS class (e.g.
    /// `Some(Qos::Utility)` during Pass-2 proc-macro overlap so the background parse runs on E-cores without
    /// stealing P-cores from a concurrent proc-macro host build).
    #[allow(clippy::too_many_arguments)]
    pub fn parse_cols_bg_qos(
        &self,
        kind: Vec<u8>,
        flags: Vec<u8>,
        aux: Vec<u32>,
        starts: Vec<u32>,
        entries: Vec<u32>,
        threads: usize,
        qos: Option<concorde_cpu::Qos>,
    ) -> std::thread::JoinHandle<Result<Parsed, String>> {
        let (program, mut opts) = (self.program, self.opts.clone());
        std::thread::spawn(move || {
            if let Some(q) = qos {
                q.set_current();
            }
            let _span = concorde_cpu::trace::span("early bodies on the CPU twin (bg)");
            let n = kind.len();
            let mut fs = starts;
            fs.push(n as u32);
            let toks = Tokens { kind: &kind, flags: &flags, lo: &[], aux: &aux, file_start: &fs };
            static BG_PARSER: std::sync::OnceLock<Result<CpuParser<'static>, String>> = std::sync::OnceLock::new();
            let parser = BG_PARSER.get_or_init(|| CpuParser::new(program)).as_ref().map_err(Clone::clone)?;
            opts.file_entry = entries;
            let out = if threads <= 1 {
                let pool = Pool::new(1);
                parser.parse_deep(&pool, &toks, &opts)?.0
            } else if threads <= 6 {
                static BG_POOL_NARROW: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
                let pool = BG_POOL_NARROW.get_or_init(|| Pool::new(threads));
                if let Some(q) = qos {
                    pool.set_qos_others(q);
                }
                parser.parse_deep(pool, &toks, &opts)?.0
            } else {
                // Separate wide pool so Pass-2 `EarlyCpu` (`pm_cpu_threads = 8`) is never pinned down to Pass-1's
                // narrower `BG_POOL_NARROW` (`5` threads on 16-core hosts).
                static BG_POOL_WIDE: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
                let pool = BG_POOL_WIDE.get_or_init(|| Pool::new(threads));
                if let Some(q) = qos {
                    pool.set_qos_others(q);
                }
                parser.parse_deep(pool, &toks, &opts)?.0
            };
            drop((kind, flags, aux, fs));
            let errors = out
                .errors
                .iter()
                .map(|e| SynError { file: e.file, token: e.token, message: e.message.clone() })
                .collect();
            Ok(Parsed { arena: ParsedArena::Cpu(Box::new(out)), errors })
        })
    }

    /// Puts the workers of this parser's pool in `qos` (the calling thread keeps its class).
    pub fn set_qos(&self, qos: concorde_cpu::Qos) {
        self.pool.get().set_qos_others(qos);
    }

    pub fn parse(&mut self, t: &Toks, lo: usize, hi: usize, starts: &[u32]) -> Result<Parsed, String> {
        self.parse_inner(t, lo, hi, starts, &[], false)
    }

    fn parse_inner(
        &mut self,
        t: &Toks,
        lo: usize,
        hi: usize,
        starts: &[u32],
        entries: &[u32],
        deep: bool,
    ) -> Result<Parsed, String> {
        let rel: Vec<u32> = starts.iter().map(|&s| s - lo as u32).collect();
        self.parse_cols(&t.kind[lo..hi], &t.flags[lo..hi], &t.aux[lo..hi], &rel, entries, deep)
    }

    /// Parses token columns cut at `starts` (relative, ascending), piece `i` with entry `entries[i]` (none: files);
    /// `deep` also parses every body below. Token indices in the result are relative. The CPU twin of
    /// `GpuSyn::parse_cols`.
    pub fn parse_cols(
        &mut self,
        kind: &[u8],
        flags: &[u8],
        aux: &[u32],
        starts: &[u32],
        entries: &[u32],
        deep: bool,
    ) -> Result<Parsed, String> {
        let n = kind.len();
        if n > 0 && n <= SMALL_PARSE {
            let fast = match self.fast.as_mut() {
                Some(f) => f,
                None => self.fast.insert(concorde_syntax::cpu::FileParser::new()?),
            };
            if let Some(n_nodes) = fast.parse_pieces(&self.parser, kind, flags, aux, starts, entries, deep)? {
                let mut arena = Arena {
                    head: vec![0; n_nodes],
                    parent: vec![0; n_nodes],
                    size: vec![0; n_nodes],
                    tok_lo: vec![0; n_nodes],
                    tok_hi: vec![0; n_nodes],
                    payload: vec![0; n_nodes],
                };
                let mut out = concorde_syntax::cpu::FileArena {
                    head: &mut arena.head,
                    parent: &mut arena.parent,
                    size: &mut arena.size,
                    tok_lo: &mut arena.tok_lo,
                    tok_hi: &mut arena.tok_hi,
                    payload: &mut arena.payload,
                };
                fast.write_arena(&mut out);
                return Ok(Parsed { arena: ParsedArena::Vecs(arena), errors: vec![] });
            }
        }
        let mut fs = Vec::with_capacity(starts.len() + 1);
        fs.extend_from_slice(starts);
        fs.push(n as u32);
        let toks = Tokens { kind, flags, lo: &[], aux, file_start: &fs };
        let pool = if n <= SMALL_PARSE { self.small.get_or_insert_with(|| Pool::new(1)) } else { self.pool.get() };
        let mut opts = self.opts.clone();
        opts.file_entry = entries.to_vec();
        let out =
            if deep { self.parser.parse_deep(pool, &toks, &opts)?.0 } else { self.parser.parse(pool, &toks, &opts)? };
        let errors =
            out.errors.iter().map(|e| SynError { file: e.file, token: e.token, message: e.message.clone() }).collect();
        // The nodes stay in the parser's buffers: the caller copies them once, into the expander's arena.
        Ok(Parsed { arena: ParsedArena::Cpu(Box::new(out)), errors })
    }
}

impl FragParser for Syn {
    fn parse_fragments(
        &mut self,
        t: &Toks,
        lo: usize,
        hi: usize,
        starts: &[u32],
        entries: &[u32],
    ) -> Result<Parsed, String> {
        self.parse_inner(t, lo, hi, starts, entries, true)
    }

    fn parse_items(&mut self, t: &Toks, lo: usize, hi: usize, starts: &[u32]) -> Result<Parsed, String> {
        self.parse(t, lo, hi, starts)
    }
}

enum PoolRef {
    Own(Pool),
    Shared,
    Static(&'static Pool),
}

impl PoolRef {
    fn get(&self) -> &Pool {
        match self {
            PoolRef::Own(p) => p,
            PoolRef::Shared => concorde_cpu::shared_pool(),
            PoolRef::Static(p) => p,
        }
    }
}

/// The batch parser on the GPU (`concorde_syntax::frags`), for the body leaves of `Expander::materialize_bodies`:
/// the same results as `Syn` (its CPU twin), from one upload and a few command buffers for any number of units.
pub struct GpuSyn<'a> {
    pub ctx: &'a concorde_gpu::MetalContext,
    pub parser: &'a concorde_syntax::parse::Parser,
    /// Timings of the last call.
    pub stats: concorde_syntax::frags::FragStats,
    /// Buffers allocated ahead for the next deep call (`Parser::frag_scratch`).
    pub scratch: Option<concorde_syntax::deep::FragScratch>,
}

impl<'a> GpuSyn<'a> {
    pub fn new(ctx: &'a concorde_gpu::MetalContext, parser: &'a concorde_syntax::parse::Parser) -> Self {
        GpuSyn { ctx, parser, stats: Default::default(), scratch: None }
    }

    fn run(
        &mut self,
        t: &Toks,
        lo: usize,
        hi: usize,
        starts: &[u32],
        entries: &[u32],
        deep: bool,
    ) -> Result<Parsed, String> {
        let rel: Vec<u32> = starts.iter().map(|&s| s.wrapping_sub(lo as u32)).collect();
        let hi = hi.max(lo);
        self.parse_cols(&t.kind[lo..hi], &t.flags[lo..hi], &t.aux[lo..hi], &rel, entries, deep)
    }

    /// Parses token columns (a copy of a staged range, say) cut at `starts` (relative, the first 0), piece `i` with
    /// entry `entries[i]`; `deep` also parses every body below. Token indices in the result are relative.
    pub fn parse_cols(
        &mut self,
        kind: &[u8],
        flags: &[u8],
        aux: &[u32],
        starts: &[u32],
        entries: &[u32],
        deep: bool,
    ) -> Result<Parsed, String> {
        let empty =
            Arena { head: vec![], parent: vec![], size: vec![], tok_lo: vec![], tok_hi: vec![], payload: vec![] };
        if kind.is_empty() || starts.is_empty() {
            return Ok(Parsed { arena: ParsedArena::Vecs(empty), errors: vec![] });
        }
        let inp = concorde_syntax::frags::FragInput { kind, flags, aux, starts, entries, deep };
        let scratch = if deep { self.scratch.take() } else { None };
        let (res, st) = self.parser.parse_frags_with(self.ctx, &inp, scratch)?;
        self.stats = st;
        Ok(parsed_of(&res))
    }
}

/// The arena and errors of a GPU parse result, copied out of shared memory (six columns, one thread each).
pub fn parsed_of(res: &concorde_syntax::parse::ParseResult) -> Parsed {
    let a = &res.ast;
    let n = a.n_nodes;
    // Six columns out of shared memory, one thread each.
    let srcs: [&[u32]; 6] = [
        &a.head.as_slice()[..n],
        &a.parent.as_slice()[..n],
        &a.size.as_slice()[..n],
        &a.tok_lo.as_slice()[..n],
        &a.tok_hi.as_slice()[..n],
        &a.payload.as_slice()[..n],
    ];
    let cols: Vec<Vec<u32>> = std::thread::scope(|s| {
        let hs: Vec<_> = srcs.into_iter().map(|c| s.spawn(move || c.to_vec())).collect();
        hs.into_iter().map(|h| h.join().expect("copy thread")).collect()
    });
    let mut it = cols.into_iter();
    let mut next = || it.next().unwrap_or_default();
    let arena = Arena { head: next(), parent: next(), size: next(), tok_lo: next(), tok_hi: next(), payload: next() };
    let errors =
        res.errors.iter().map(|e| SynError { file: e.file, token: e.token, message: e.message.clone() }).collect();
    Parsed { arena: ParsedArena::Vecs(arena), errors }
}

impl FragParser for GpuSyn<'_> {
    fn parse_fragments(
        &mut self,
        t: &Toks,
        lo: usize,
        hi: usize,
        starts: &[u32],
        entries: &[u32],
    ) -> Result<Parsed, String> {
        self.run(t, lo, hi, starts, entries, true)
    }

    fn parse_items(&mut self, t: &Toks, lo: usize, hi: usize, starts: &[u32]) -> Result<Parsed, String> {
        let entries = vec![crate::parse::ENTRY_FILE; starts.len()];
        self.run(t, lo, hi, starts, &entries, false)
    }
}
