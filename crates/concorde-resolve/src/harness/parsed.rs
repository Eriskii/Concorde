//! Lex and parse a list of files with the CPU lexer and the GPU header parser (the stand-in for `concorde-load`'s
//! boot-window CPU path). The result keeps host-readable views of the tokens for cfg evaluation and symbol text. The GPU
//! lexer is not bounded in time (docs/GPU-SAFETY.md: a 300 KB line of 4,096 structs took it 151 ms in one command
//! buffer), so it lexes only with `CONCORDE_GPU_UNBOUNDED=1`; the CPU lexer is its twin (same tokens and symbol ids).

use super::cfg::Toks;
use concorde_gpu::{GpuBuffer, MetalContext};
use concorde_lex::{LexOutput, Lexer, TokenKind};
use concorde_syntax::parse::{Ast, ParseLimits, Parser};
use concorde_syntax::tree::{self, TokenInput};
use std::path::PathBuf;

/// A context with every library registered, plus the lexer and parser.
pub struct Stack {
    pub ctx: MetalContext,
    pub lexer: Lexer,
    pub parser: Parser,
}

impl Stack {
    pub fn new() -> Result<Stack, String> {
        let mut ctx = MetalContext::empty()?;
        concorde_syntax::register(&mut ctx)?;
        crate::register(&mut ctx)?;
        let lexer = Lexer::new(&mut ctx)?;
        let parser = Parser::new(&ctx)?;
        Ok(Stack { ctx, lexer, parser })
    }

    /// Reads, lexes and header-parses `paths` (each its own file of one shared buffer).
    pub fn parse_files(&self, paths: &[PathBuf]) -> Result<Parsed, String> {
        self.parse_files_editions(paths, &[], false)
    }

    /// `bodies`: also parse every function body, constant initialiser, ... (and those of items inside them).
    pub fn parse_files_opts(&self, paths: &[PathBuf], bodies: bool) -> Result<Parsed, String> {
        self.parse_files_editions(paths, &[], bodies)
    }

    /// Reads, lexes (marking per-file edition keywords via [`concorde_lex::mark_edition`]) and parses `paths`.
    pub fn parse_files_editions(&self, paths: &[PathBuf], editions: &[u16], bodies: bool) -> Result<Parsed, String> {
        let ctx = &self.ctx;
        let loaded = ctx.load_files(paths, 4)?;
        let lex = self.lex(&loaded.bytes, &loaded.file_start, editions)?;
        let n = lex.token_count();
        let file_start = ctx.upload_slice(&loaded.file_start)?;
        let input = TokenInput {
            kind: &lex.kind,
            flags: &lex.flags,
            lo: &lex.lo,
            aux: &lex.aux,
            n,
            file_start: &file_start,
            n_files: paths.len(),
        };
        let batch = ctx.begin_batch()?;
        let trees = tree::encode_token_trees(ctx, &batch, &input)?;
        batch.commit_and_wait()?;
        let lim = ParseLimits::for_tokens(n, paths.len());
        let mut res = self.parser.parse(ctx, &trees, &input, lim)?;
        if bodies {
            res = self.parser.parse_all_bodies(ctx, &trees, &input, res)?.0;
        }
        if !res.errors.is_empty() {
            let e = &res.errors[0];
            return Err(format!(
                "{} parse errors, first in {}: {}",
                res.errors.len(),
                paths.get(e.file).map(|p| p.display().to_string()).unwrap_or_default(),
                e.message
            ));
        }
        let file_tok: Vec<u32> = trees.file_tok.as_slice().to_vec();
        Ok(Parsed {
            paths: paths.to_vec(),
            bytes: loaded.bytes,
            file_start: loaded.file_start,
            lex,
            ast: res.ast,
            file_tok,
        })
    }
}

impl Stack {
    /// Lexes on the CPU (`concorde_lex::cpu::CpuLexer`), or on the GPU with `CONCORDE_GPU_UNBOUNDED=1`.
    fn lex(&self, bytes: &GpuBuffer<u8>, file_start: &[u32], editions: &[u16]) -> Result<LexOutput, String> {
        let ctx = &self.ctx;
        if concorde_gpu::safety::unbounded("the GPU lexer").is_ok() {
            let mut out = self.lexer.lex_blocking(ctx, bytes, file_start)?.0;
            if editions.iter().any(|&ed| ed < 2024) {
                let n = out.token_count();
                let lo = out.lo.as_slice();
                let kind = out.kind.as_slice();
                let aux = out.aux.as_slice();
                let mut flags = out.flags.as_slice()[..n].to_vec();
                for (f, &ed) in editions.iter().enumerate() {
                    if ed < 2024 && f + 1 < file_start.len() {
                        let a = lo[..n].partition_point(|&b| b < file_start[f]);
                        let b = lo[..n].partition_point(|&b| b < file_start[f + 1]);
                        concorde_lex::mark_edition(&kind[a..b], &mut flags[a..b], &aux[a..b], ed);
                    }
                }
                out.flags = ctx.upload_slice(&flags)?;
            }
            return Ok(out);
        }
        let mut out = concorde_lex::cpu::CpuLexer::new(8).lex_blocking(bytes.as_slice(), file_start)?;
        for (f, &ed) in editions.iter().enumerate() {
            if ed < 2024 && f + 1 < out.file_token_start.len() {
                let (a, b) = (out.file_token_start[f] as usize, out.file_token_start[f + 1] as usize);
                out.mark_edition(a, b, ed);
            }
        }
        Ok(LexOutput::from_columns(
            ctx.upload_slice(out.kind())?,
            ctx.upload_slice(out.flags())?,
            ctx.upload_slice(out.lo())?,
            ctx.upload_slice(out.hi())?,
            ctx.upload_slice(out.aux())?,
            ctx.upload_slice(&[out.token_count() as u32])?,
            ctx.upload_slice(out.sym_lo())?,
            ctx.upload_slice(out.sym_hi())?,
            ctx.upload_slice(&out.status())?,
        ))
    }
}

/// Lexed and parsed files.
pub struct Parsed {
    pub paths: Vec<PathBuf>,
    pub bytes: GpuBuffer<u8>,
    pub file_start: Vec<u32>,
    pub lex: LexOutput,
    pub ast: Ast,
    /// First token index of each file, then the token count.
    pub file_tok: Vec<u32>,
}

impl Parsed {
    pub fn src(&self) -> &[u8] {
        self.bytes.as_slice()
    }

    pub fn n_tokens(&self) -> usize {
        self.lex.token_count()
    }

    pub fn head(&self, i: usize) -> u32 {
        self.ast.head.as_slice()[i]
    }

    pub fn kind(&self, i: usize) -> u16 {
        concorde_syntax::ast::kind_of(self.head(i))
    }

    pub fn flags(&self, i: usize) -> u32 {
        concorde_syntax::ast::flags_of(self.head(i))
    }

    /// Text of symbol `id`.
    pub fn sym_text(&self, id: u32) -> String {
        String::from_utf8_lossy(self.lex.symbol_text(self.src(), id)).into_owned()
    }

    /// Source text of token `t`.
    pub fn tok_text(&self, t: usize) -> String {
        let (lo, hi) = (self.lex.lo.as_slice()[t] as usize, self.lex.hi.as_slice()[t] as usize);
        String::from_utf8_lossy(&self.src()[lo..hi]).into_owned()
    }

    /// Children of node `i`.
    pub fn children(&self, i: usize) -> Vec<usize> {
        let size = self.ast.size.as_slice();
        let mut v = Vec::new();
        let mut c = i + 1;
        while c < i + size[i] as usize {
            v.push(c);
            c = c.saturating_add((size[c] as usize).max(1));
        }
        v
    }

    /// Symbol ids by text, for the symbols of this lex (a hash map over the whole table).
    pub fn symbol_map(&self) -> concorde_cpu::FxMap<Vec<u8>, u32> {
        let mut m = concorde_cpu::FxMap::default();
        for id in 0..self.lex.symbol_count() as u32 {
            m.insert(self.lex.symbol_text(self.src(), id).to_vec(), id);
        }
        m
    }
}

impl Toks for Parsed {
    fn n(&self) -> usize {
        self.n_tokens()
    }

    fn class(&self, i: usize) -> (u8, String) {
        let kind = self.lex.kind.as_slice()[i];
        match TokenKind::from_u8(kind) {
            Some(TokenKind::Ident) => (0, self.tok_text(i)),
            Some(TokenKind::LitStr) => {
                let t = self.tok_text(i);
                (1, t.trim_matches('"').to_string())
            }
            Some(TokenKind::Punct) => (2, char::from(self.lex.aux.as_slice()[i] as u8).to_string()),
            Some(TokenKind::OpenParen) => (3, String::new()),
            Some(TokenKind::CloseParen) => (4, String::new()),
            _ => (5, String::new()),
        }
    }
}
