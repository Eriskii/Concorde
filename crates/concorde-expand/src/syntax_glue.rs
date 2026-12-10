//! The only place that touches concorde-syntax: parsing produced tokens. A round's outputs are parsed in one call of the
//! CPU parser, one unit per expansion over its own token range: `ENTRY_FILE` for item lists (a `FILE` root per
//! expansion) and the fragment entry points (`CpuOptions::file_entry`) for expressions, statement lists, patterns,
//! types and bodies in bodies, with no wrapper tokens. The `lo` column handed to the parser is a counter (it only
//! uses it to find unit boundaries).

use crate::arena::Arena;
use crate::parse::{FragParser, Parsed, SynError};
use crate::tok::Toks;
use concorde_syntax::cpu::{CpuOptions, CpuParser, Pool, Tokens};

/// Parses of at most this many tokens run on the calling thread: waking the pool and its barriers cost more than
/// the parse (a 500-token round takes 40 us on one thread and 250 us on eight).
pub const SMALL_PARSE: usize = 24_000;

pub struct Syn {
    parser: CpuParser<'static>,
    /// Big parses run here: a pool of its own, or the process-wide one the expander also uses.
    pool: PoolRef,
    /// One thread, for small parses.
    small: Pool,
    opts: CpuOptions,
    iota: Vec<u32>,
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

    fn with_pool(pool: PoolRef) -> Result<Syn, String> {
        // The grammar is built once per process and lives as long as it.
        let program: &'static concorde_syntax::program::Program =
            Box::leak(Box::new(concorde_syntax::grammar::build()?));
        Ok(Syn { parser: CpuParser::new(program)?, pool, small: Pool::new(1), opts: CpuOptions::exact(), iota: vec![] })
    }

    fn iota(&mut self, n: usize) {
        if self.iota.len() < n + 1 {
            let from = self.iota.len() as u32;
            self.iota.extend(from..(n as u32 + 1));
        }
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
        self.iota(hi - lo);
        let mut fs: Vec<u32> = starts.iter().map(|&s| s - lo as u32).collect();
        fs.push((hi - lo) as u32);
        let toks = Tokens {
            kind: &t.kind[lo..hi],
            flags: &t.flags[lo..hi],
            lo: &self.iota[..hi - lo],
            aux: &t.aux[lo..hi],
            file_start: &fs,
        };
        let pool = if hi - lo <= SMALL_PARSE { &self.small } else { self.pool.get() };
        let mut opts = self.opts.clone();
        opts.file_entry = entries.to_vec();
        let mut out = self.parser.parse(pool, &toks, &opts)?;
        if deep {
            out = self.parser.parse_all_bodies(pool, &toks, out, &opts)?.0;
        }
        let a = &out.ast;
        let n = a.n_nodes;
        let arena = Arena {
            head: a.head.as_slice()[..n].to_vec(),
            parent: a.parent.as_slice()[..n].to_vec(),
            size: a.size.as_slice()[..n].to_vec(),
            tok_lo: a.tok_lo.as_slice()[..n].to_vec(),
            tok_hi: a.tok_hi.as_slice()[..n].to_vec(),
            payload: a.payload.as_slice()[..n].to_vec(),
        };
        let errors =
            out.errors.iter().map(|e| SynError { file: e.file, token: e.token, message: e.message.clone() }).collect();
        Ok(Parsed { arena, errors })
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
}

impl PoolRef {
    fn get(&self) -> &Pool {
        match self {
            PoolRef::Own(p) => p,
            PoolRef::Shared => concorde_cpu::shared_pool(),
        }
    }
}
