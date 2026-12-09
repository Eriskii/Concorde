//! The per-file pieces of the CPU lexer, for callers that schedule files themselves.
//!
//! [`CpuLexer`](super::CpuLexer) lexes one batch of files per call: it reads or lexes every file of the batch, places
//! the tokens, merges the symbols of the batch and returns. `concorde-load` instead lexes files as it discovers them,
//! level after level, on one pool, and wants one symbol numbering for the whole run. So it keeps one [`Worker`] per
//! thread for the whole run (symbol table included), lexes each file with [`lex_file_into`] into memory of its own,
//! and merges the tables once at the end with the steps of the `merge` module (`scatter`, `merge_part`, ...), then
//! rewrites the tokens' local ids with `remap`. The numbering is the one a single lex of all files in file order
//! gives (the tables keep the smallest source offset of every text, offsets being global).

use super::cls::Src;
use super::file::lex_file;

pub use super::file::Out as TokenOut;
pub use super::merge::{
    LOCAL_TAG, MergeEnv, RankEnt, alloc_ranked, assign, distinct_symbols, fill_maps, merge_part, place_ranked,
    preseeded_spans, remap, scatter,
};
pub use super::shared::{Owned, Worker};
pub use super::symtab::{Key, NONE as SYM_NONE, SymTab};

impl Worker {
    /// A worker whose table holds the pre-seeded symbols and then `reserved` (see `SymTab::init_reserved`).
    pub fn with_reserved(reserved: &[&'static str]) -> Worker {
        let mut w = Worker::new();
        w.tab.init_reserved(reserved);
        w
    }
}

/// Lexes the file `src[a..fe]` (`src` is the whole source buffer, offsets are global), writing its tokens to `out`
/// (arrays with room for `fe - a + 1` tokens) and interning names in the worker's table; returns the token count.
/// Identifier and literal-suffix symbols in `aux` are worker-local ids, dynamic ones tagged with [`LOCAL_TAG`].
pub fn lex_file_into(w: &mut Worker, src: &[u8], a: usize, fe: usize, out: &mut TokenOut) -> usize {
    assert!(fe <= src.len() && a <= fe);
    out.n = 0;
    lex_file(Src { b: src, fe }, a, out, &mut w.tab);
    out.n
}
