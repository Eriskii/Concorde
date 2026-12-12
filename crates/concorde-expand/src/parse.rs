//! What the driver needs from a parser: token ranges in, an arena out. `syntax_glue` implements it with concorde-syntax.

use crate::arena::{Arena, Seg};
use crate::tok::Toks;

#[derive(Clone, Debug)]
pub struct SynError {
    /// Index of the pseudo-file in the call.
    pub file: usize,
    /// Token index relative to the slice that was parsed.
    pub token: u32,
    pub message: String,
}

pub struct Parsed {
    pub arena: ParsedArena,
    pub errors: Vec<SynError>,
}

/// A parse's nodes: in vectors, or where the CPU parser left them (read in place; its buffers go back to the
/// parser's recycling when this is dropped).
pub enum ParsedArena {
    Vecs(Arena),
    Cpu(Box<concorde_syntax::cpu::CpuSyntax>),
}

impl ParsedArena {
    /// The nodes' columns.
    pub fn seg(&self) -> Seg<'_> {
        match self {
            ParsedArena::Vecs(a) => a.seg(),
            ParsedArena::Cpu(c) => {
                let (a, n) = (&c.ast, c.ast.n_nodes);
                Seg {
                    head: &a.head.as_slice()[..n],
                    parent: &a.parent.as_slice()[..n],
                    size: &a.size.as_slice()[..n],
                    tok_lo: &a.tok_lo.as_slice()[..n],
                    tok_hi: &a.tok_hi.as_slice()[..n],
                    payload: &a.payload.as_slice()[..n],
                }
            }
        }
    }

    pub fn len(&self) -> usize {
        self.seg().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The nodes as an `Arena` (a copy unless they are in vectors already).
    pub fn into_arena(self) -> Arena {
        match self {
            ParsedArena::Vecs(a) => a,
            ParsedArena::Cpu(_) => self.seg().to_arena(),
        }
    }
}

/// Entry points of `FragParser::parse_fragments`: the numbers of `concorde_syntax::isa::ENTRY_*` (checked against them
/// by `tests/kinds.rs`).
pub const ENTRY_FILE: u32 = 0;
/// A function body: one `E_BLOCK` root.
pub const ENTRY_BLOCK: u32 = 2;
/// An expression (also a constant initializer): one root.
pub const ENTRY_EXPR: u32 = 3;
/// A statement list: statements as roots.
pub const ENTRY_STMTS: u32 = 7;
pub const ENTRY_PAT: u32 = 12;
pub const ENTRY_TYPE: u32 = 13;

pub trait FragParser {
    /// Parses tokens `lo..hi` of `t`, cut at the (global) token indices `starts` (ascending, the first equal to
    /// `lo`), one fragment per piece, the piece `i` with entry point `entries[i]` (`ENTRY_*` above), and also
    /// parses every function body, initializer and nested body below (statements, expressions, patterns, types
    /// inside bodies become nodes). The roots of the result are what the entry produces; for `ENTRY_FILE` one root
    /// `FILE` node per non-empty piece. Node token indices are relative to `lo`.
    fn parse_fragments(
        &mut self,
        t: &Toks,
        lo: usize,
        hi: usize,
        starts: &[u32],
        entries: &[u32],
    ) -> Result<Parsed, String>;

    /// Parses tokens `lo..hi` of `t` as one item list per pseudo-file, cut at the (global) token indices `starts`
    /// (ascending, the first equal to `lo`). Node token indices in the result are relative to `lo`; each pseudo-file
    /// with at least one token yields one root `FILE` node.
    fn parse_items(&mut self, t: &Toks, lo: usize, hi: usize, starts: &[u32]) -> Result<Parsed, String>;
}
