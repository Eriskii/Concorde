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
use super::file::{lex_file, lex_units};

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

/// Lexes the units of the file `src[..fe]` that start in `a..stop` (`a` a unit boundary, not the file's start: no
/// byte-order mark or shebang is looked for), writing their tokens to `out` (room for `stop - a + 1`) and interning
/// names in `w`. Returns the token count and where the last unit ended (see [`lex_units`]: a chunk of a file lexed
/// on its own gives the file's tokens when the chunk before it ended exactly where it starts).
pub fn lex_chunk_into(
    w: &mut Worker,
    src: &[u8],
    a: usize,
    stop: usize,
    fe: usize,
    out: &mut TokenOut,
) -> (usize, usize) {
    assert!(fe <= src.len() && a <= stop && stop <= fe);
    out.n = 0;
    let end = lex_units(Src { b: src, fe }, a, stop, out, &mut w.tab);
    (out.n, end)
}

/// `lex_chunk_into` for the first chunk of a file (from its start, with the byte-order mark and shebang handled).
pub fn lex_head_into(
    w: &mut Worker,
    src: &[u8],
    a: usize,
    stop: usize,
    fe: usize,
    out: &mut TokenOut,
) -> (usize, usize) {
    assert!(fe <= src.len() && a <= stop && stop <= fe);
    out.n = 0;
    let s = Src { b: src, fe };
    let end = lex_units(s, s.file_prologue(a), stop, out, &mut w.tab);
    (out.n, end)
}

/// Rewrites the local symbol ids in `aux` (tokens lexed with another table) through `map`, the ids
/// [`SymTab::absorb`] gave that table's symbols.
pub fn rename_ids(aux: &mut [u32], map: &[u32]) {
    let first = crate::sym::FIRST_DYNAMIC;
    let n = map.len().saturating_sub(first as usize) as u32;
    for a in aux {
        let k = a.wrapping_sub(LOCAL_TAG + first);
        if k < n {
            *a = LOCAL_TAG | map[(first + k) as usize];
        }
    }
}
