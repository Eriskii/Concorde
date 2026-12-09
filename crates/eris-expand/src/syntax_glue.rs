//! The only place that touches eris-syntax: parsing produced tokens. Produced tokens are parsed as pseudo-files so
//! that nothing but the public CPU parser is needed: each expansion's output is one "file" of a token slice whose
//! `lo` column is replaced by a counter (the parser only uses `lo` to find file boundaries).
//!
//! What I would rather have: parser entry points for an item list, a statement list, an expression, a pattern and
//! a type that start at a token range with a given parent, so that no wrapper tokens are needed (see
//! `wrap_expr` and friends in `fragment.rs`).

use crate::arena::Arena;
use crate::parse::{FragParser, Parsed, SynError};
use crate::tok::Toks;
use eris_syntax::cpu::{CpuOptions, CpuParser, Pool, Tokens};

pub struct Syn {
    parser: CpuParser<'static>,
    pool: Pool,
    opts: CpuOptions,
    iota: Vec<u32>,
}

impl Syn {
    pub fn new(threads: usize) -> Result<Syn, String> {
        // The grammar is built once per process and lives as long as it.
        let program: &'static eris_syntax::program::Program = Box::leak(Box::new(eris_syntax::grammar::build()?));
        Ok(Syn { parser: CpuParser::new(program)?, pool: Pool::new(threads), opts: CpuOptions::exact(), iota: vec![] })
    }

    fn iota(&mut self, n: usize) {
        if self.iota.len() < n + 1 {
            let from = self.iota.len() as u32;
            self.iota.extend(from..(n as u32 + 1));
        }
    }

    pub fn parse(&mut self, t: &Toks, lo: usize, hi: usize, starts: &[u32]) -> Result<Parsed, String> {
        self.parse_inner(t, lo, hi, starts, false)
    }

    fn parse_inner(&mut self, t: &Toks, lo: usize, hi: usize, starts: &[u32], deep: bool) -> Result<Parsed, String> {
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
        let mut out = self.parser.parse(&self.pool, &toks, &self.opts)?;
        if deep {
            out = self.parser.parse_all_bodies(&self.pool, &toks, out, &self.opts)?.0;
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
    fn parse_deep(&mut self, t: &Toks, lo: usize, hi: usize, starts: &[u32]) -> Result<Parsed, String> {
        self.parse_inner(t, lo, hi, starts, true)
    }

    fn parse_items(&mut self, t: &Toks, lo: usize, hi: usize, starts: &[u32]) -> Result<Parsed, String> {
        self.parse(t, lo, hi, starts)
    }
}
