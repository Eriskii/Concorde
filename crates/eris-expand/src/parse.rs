//! What the driver needs from a parser: token ranges in, an arena out. `syntax_glue` implements it with eris-syntax.

use crate::arena::Arena;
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
    pub arena: Arena,
    pub errors: Vec<SynError>,
}

pub trait FragParser {
    /// Like `parse_items`, and also parses every function body, initializer and nested body below (statements,
    /// expressions, patterns, types inside bodies become nodes).
    fn parse_deep(&mut self, t: &Toks, lo: usize, hi: usize, starts: &[u32]) -> Result<Parsed, String>;

    /// Parses tokens `lo..hi` of `t` as one item list per pseudo-file, cut at the (global) token indices `starts`
    /// (ascending, the first equal to `lo`). Node token indices in the result are relative to `lo`; each pseudo-file
    /// with at least one token yields one root `FILE` node.
    fn parse_items(&mut self, t: &Toks, lo: usize, hi: usize, starts: &[u32]) -> Result<Parsed, String>;
}
