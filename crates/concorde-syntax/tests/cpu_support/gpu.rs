//! The GPU side of the exactness tests: lexing with the GPU lexer, the token-tree and header-parse stages, and body
//! passes on top, with the results copied out to host vectors.

use super::Host;
use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_lex::Lexer;
use concorde_syntax::bodies::{BodyTable, Select, build_body_table};
use concorde_syntax::parse::{ParseError, ParseLimits, ParseResult, Parser};
use concorde_syntax::tree::{self, TokenInput, TokenTrees};
use std::path::PathBuf;

pub struct Gpu {
    pub ctx: MetalContext,
    pub lexer: Lexer,
    pub parser: Parser,
}

/// Everything the GPU path produced, copied to host vectors (arena arrays trimmed to `n_nodes`).
pub struct GpuOut {
    pub class: Vec<u8>,
    pub tree_match: Vec<u32>,
    pub file_tok: Vec<u32>,
    pub file_err: Vec<u32>,
    pub n_nodes: usize,
    pub arena: [Vec<u32>; 6],
    /// Pool record of each node (the owner a body unit names).
    pub rec: Vec<u32>,
    pub errors: Vec<ParseError>,
    pub unit_steps: Vec<(u32, u32, u32)>,
    pub max_stack_words: u32,
    pub units: usize,
    pub body_nodes: Vec<u32>,
    pub body_units: Vec<[u32; 4]>,
}

impl Gpu {
    pub fn new() -> Gpu {
        let mut ctx = MetalContext::empty().unwrap();
        concorde_syntax::register(&mut ctx).unwrap();
        let lexer = Lexer::new(&mut ctx).unwrap();
        let parser = Parser::new(&ctx).unwrap();
        Gpu { ctx, lexer, parser }
    }

    fn read_back(&self, out: &concorde_lex::LexOutput, file_start: Vec<u32>) -> Host {
        let n = out.token_count();
        Host {
            kind: out.kind.as_slice()[..n].to_vec(),
            flags: out.flags.as_slice()[..n].to_vec(),
            lo: out.lo.as_slice()[..n].to_vec(),
            aux: out.aux.as_slice()[..n].to_vec(),
            file_start,
        }
    }

    /// Lexes in-memory files on the GPU.
    pub fn lex_sources(&self, files: &[&[u8]]) -> Host {
        let mut src = Vec::new();
        let mut file_start = vec![0u32];
        for f in files {
            src.extend_from_slice(f);
            file_start.push(src.len() as u32);
        }
        self.lex_bytes(&src, file_start)
    }

    /// Lexes files from disk (one shared buffer, as the driver does).
    pub fn lex_paths(&self, paths: &[PathBuf]) -> Host {
        let loaded = self.ctx.load_files(paths, 4).unwrap();
        self.lex_bytes(loaded.bytes.as_slice(), loaded.file_start)
    }

    /// The GPU lexer with `CONCORDE_GPU_UNBOUNDED=1` (it is not bounded in time, docs/GPU-SAFETY.md), else the CPU
    /// lexer, its twin (the same tokens and symbol ids).
    fn lex_bytes(&self, src: &[u8], file_start: Vec<u32>) -> Host {
        if concorde_gpu::safety::unbounded("the GPU lexer").is_ok() {
            let buf = self.ctx.upload_slice(src).unwrap();
            let (out, _) = self.lexer.lex_blocking(&self.ctx, &buf, &file_start).unwrap();
            return self.read_back(&out, file_start);
        }
        let out = concorde_lex::cpu::CpuLexer::new(8).lex_blocking(src, &file_start).unwrap();
        Host {
            kind: out.kind().to_vec(),
            flags: out.flags().to_vec(),
            lo: out.lo().to_vec(),
            aux: out.aux().to_vec(),
            file_start,
        }
    }

    /// Uploads `h` and runs the token-tree stage; header and body passes run on the session.
    pub fn session<'a>(&'a self, h: &'a Host) -> Session<'a> {
        let ctx = &self.ctx;
        let up = |v: &Vec<u32>| ctx.upload_slice(v).unwrap();
        let (kind, flags) = (ctx.upload_slice(&h.kind).unwrap(), ctx.upload_slice(&h.flags).unwrap());
        let (lo, aux, file_start) = (up(&h.lo), up(&h.aux), up(&h.file_start));
        let mut s = Session { gpu: self, h, kind, flags, lo, aux, file_start, trees: None };
        let batch = ctx.begin_batch().unwrap();
        let trees = tree::encode_token_trees(ctx, &batch, &s.input()).unwrap();
        batch.commit_and_wait().unwrap();
        s.trees = Some(trees);
        s
    }

    /// Token trees and the header parse of `h`, as a snapshot.
    pub fn parse(&self, h: &Host, lim: Option<ParseLimits>) -> GpuOut {
        let s = self.session(h);
        let res = s.headers(lim);
        s.out(&res)
    }
}

impl Default for Gpu {
    fn default() -> Self {
        Self::new()
    }
}

/// One token stream on the GPU: its token trees, and the passes run over it.
pub struct Session<'a> {
    pub gpu: &'a Gpu,
    pub h: &'a Host,
    kind: GpuBuffer<u8>,
    flags: GpuBuffer<u8>,
    lo: GpuBuffer<u32>,
    aux: GpuBuffer<u32>,
    file_start: GpuBuffer<u32>,
    trees: Option<TokenTrees>,
}

impl Session<'_> {
    pub fn input(&self) -> TokenInput<'_> {
        TokenInput {
            kind: &self.kind,
            flags: &self.flags,
            lo: &self.lo,
            aux: &self.aux,
            n: self.h.n(),
            file_start: &self.file_start,
            n_files: self.h.n_files(),
        }
    }

    pub fn trees(&self) -> &TokenTrees {
        self.trees.as_ref().unwrap()
    }

    /// The header pass.
    pub fn headers(&self, lim: Option<ParseLimits>) -> ParseResult {
        let lim = lim.unwrap_or_else(|| ParseLimits::for_tokens(self.h.n(), self.h.n_files()));
        self.gpu.parser.parse(&self.gpu.ctx, self.trees(), &self.input(), lim).unwrap()
    }

    /// The body table of `res`.
    pub fn table(&self, res: &ParseResult) -> BodyTable {
        build_body_table(&self.gpu.ctx, &res.ast).unwrap().0
    }

    /// One body pass over `select` of `table` (built from `res`).
    pub fn bodies(&self, res: ParseResult, table: &BodyTable, select: Select, lim: Option<ParseLimits>) -> ParseResult {
        self.gpu.parser.parse_bodies(&self.gpu.ctx, self.trees(), &self.input(), res, table, select, lim).unwrap()
    }

    /// Body limits with the cut parameters of `split` (`(split_big, chunk)`), as the GPU would pick them otherwise.
    pub fn body_limits(&self, res: &ParseResult, table: &BodyTable, split: Option<(u32, u32)>) -> Option<ParseLimits> {
        split.map(|(split_big, chunk)| {
            let k = table.len();
            let tokens: usize = table.units.as_slice()[..k].iter().map(|u| (u[1] - u[0]) as usize).sum();
            let mut lim = ParseLimits::for_bodies(tokens, k, res.stats.pool_used);
            lim.split_big = split_big;
            lim.chunk = chunk;
            lim
        })
    }

    /// Copies the arena, token trees and statistics of `res` (and the body table of its arena) out.
    pub fn out(&self, res: &ParseResult) -> GpuOut {
        let table = self.table(res);
        let nb = table.len();
        let n = res.ast.n_nodes;
        let (a, trees, hn) = (&res.ast, self.trees(), self.h.n());
        GpuOut {
            class: trees.class.as_slice()[..hn].to_vec(),
            tree_match: trees.tree_match.as_slice()[..hn].to_vec(),
            file_tok: trees.file_tok.as_slice().to_vec(),
            file_err: trees.file_err.as_slice().to_vec(),
            n_nodes: n,
            arena: [
                a.head.as_slice()[..n].to_vec(),
                a.parent.as_slice()[..n].to_vec(),
                a.size.as_slice()[..n].to_vec(),
                a.tok_lo.as_slice()[..n].to_vec(),
                a.tok_hi.as_slice()[..n].to_vec(),
                a.payload.as_slice()[..n].to_vec(),
            ],
            rec: a.rec.as_slice()[..n].to_vec(),
            errors: res.errors.clone(),
            unit_steps: res.stats.unit_steps.clone(),
            max_stack_words: res.stats.max_stack_words,
            units: res.stats.units,
            body_nodes: table.nodes.as_slice()[..nb].to_vec(),
            body_units: table.units.as_slice()[..nb].to_vec(),
        }
    }
}
