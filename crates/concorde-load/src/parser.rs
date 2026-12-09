//! The seam to the header parser. concorde-load needs, per batch of lexed files, the arena arrays, the delimiter
//! matches and per-token classes, and the per-file token cuts and delimiter errors. Everything else about the
//! parser (pools, grammar, options) stays behind [`HeaderParser`], so a change to `concorde_syntax::cpu` touches only
//! this file, and a GPU-backed implementation (parse on the device, read back) can be dropped in.

use concorde_syntax::cpu::{CpuOptions, CpuParser, CpuSyntax, Pool, Tokens};
use concorde_syntax::grammar;

/// Token contract buffers of one batch (`file_start` holds byte offsets into the shared source).
pub struct Batch<'a> {
    pub kind: &'a [u8],
    pub flags: &'a [u8],
    pub lo: &'a [u32],
    pub aux: &'a [u32],
    pub file_start: &'a [u32],
}

/// A parse error as the loader reports it: batch-local file index and token.
pub struct ParseDiag {
    pub file: usize,
    pub token: u32,
    pub message: String,
}

/// The parsed batch: struct-of-arrays arena (pre-order, `AST.md`) and the token trees.
pub trait Parsed: Send + Sync {
    fn n_nodes(&self) -> usize;
    fn head(&self) -> &[u32];
    fn parent(&self) -> &[u32];
    fn size(&self) -> &[u32];
    fn tok_lo(&self) -> &[u32];
    fn tok_hi(&self) -> &[u32];
    fn payload(&self) -> &[u32];
    /// Terminal class per token.
    fn class(&self) -> &[u8];
    /// Matching delimiter token (batch-local) per delimiter token, `NONE` otherwise.
    fn tree_match(&self) -> &[u32];
    /// Per file: `NONE`, or the first delimiter error token (bit 31: unbalanced).
    fn file_err(&self) -> &[u32];
    fn errors(&self) -> Vec<ParseDiag>;
}

pub trait HeaderParser: Send + Sync {
    fn threads(&self) -> usize;
    /// Runs `f(id)` on every thread of the parser's own pool (idle between parses): this crate places a level's
    /// output there while the next level is being lexed on the lexer's pool.
    fn run(&self, f: &(dyn Fn(usize) + Sync));
    fn parse(&self, batch: &Batch) -> Result<Box<dyn Parsed>, String>;
}

impl Parsed for CpuSyntax {
    fn n_nodes(&self) -> usize {
        self.ast.n_nodes
    }
    fn head(&self) -> &[u32] {
        self.ast.head.as_slice()
    }
    fn parent(&self) -> &[u32] {
        self.ast.parent.as_slice()
    }
    fn size(&self) -> &[u32] {
        self.ast.size.as_slice()
    }
    fn tok_lo(&self) -> &[u32] {
        self.ast.tok_lo.as_slice()
    }
    fn tok_hi(&self) -> &[u32] {
        self.ast.tok_hi.as_slice()
    }
    fn payload(&self) -> &[u32] {
        self.ast.payload.as_slice()
    }
    fn class(&self) -> &[u8] {
        self.trees.class.as_slice()
    }
    fn tree_match(&self) -> &[u32] {
        self.trees.tree_match.as_slice()
    }
    fn file_err(&self) -> &[u32] {
        self.trees.file_err.as_slice()
    }
    fn errors(&self) -> Vec<ParseDiag> {
        self.errors.iter().map(|e| ParseDiag { file: e.file, token: e.token, message: e.message.clone() }).collect()
    }
}

/// `concorde_syntax::cpu` as a [`HeaderParser`]: its own spinning pool, the grammar built once.
pub struct CpuHeaderParser {
    parser: CpuParser<'static>,
    pool: Pool,
    opts: CpuOptions,
}

impl CpuHeaderParser {
    /// Builds the grammar (leaked: one per process, like the pool) and starts `threads` threads. Units are cut
    /// coarsely (`CpuOptions::coarse`: 17x fewer units, about 1 ms less on std, identical arena for valid input;
    /// `tests/merge.rs` compares with an exact-cut parse). Only the errors reported for invalid input can differ
    /// from the GPU parser's; use [`CpuHeaderParser::with_options`] with `CpuOptions::exact()` to match those too.
    pub fn new(threads: usize) -> Result<Self, String> {
        Self::with_options(threads, CpuOptions::coarse())
    }

    /// With explicit parser options.
    pub fn with_options(threads: usize, opts: CpuOptions) -> Result<Self, String> {
        let program: &'static _ = Box::leak(Box::new(grammar::build()?));
        Ok(Self { parser: CpuParser::new(program)?, pool: Pool::new(threads), opts })
    }
}

impl HeaderParser for CpuHeaderParser {
    fn threads(&self) -> usize {
        self.pool.threads()
    }

    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        self.pool.broadcast(f).expect("worker panicked");
    }

    fn parse(&self, b: &Batch) -> Result<Box<dyn Parsed>, String> {
        let toks = Tokens { kind: b.kind, flags: b.flags, lo: b.lo, aux: b.aux, file_start: b.file_start };
        Ok(Box::new(self.parser.parse(&self.pool, &toks, &self.opts)?))
    }
}
