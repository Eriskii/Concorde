//! Chains of nested invocations in one round. A `tt`-muncher's expansion ends with the call that continues it
//! (`array_impl_default! { 31, T T .. }`, `tuple_impls!`), and every link would cost a round: parse, merge, scan,
//! resolve. The output of a `macro_rules!` expansion is searched at the token level for item-position calls, and
//! the ones that resolve are expanded right away, in the same round, after the expansion that holds them; one
//! parse then covers the whole chain. Afterwards each such call is found in the parsed tree and gets its expansion
//! attached exactly as if a later round had made it (`Exp::node`, `exp_of`, the parent of the root `FILE`).
//!
//! Only calls that are certain are taken: at the top level of the output, at the start of an item (after `;` or
//! `}`), with a plain path and no attribute in front (an attribute could strip it), in an output that defines no
//! macros itself (the call would resolve against definitions that are not registered yet). A call that is not
//! taken is expanded by a later round. The call resolves at the node that was expanded: its text sits
//! at that position in document order.

use super::*;
use concorde_lex::sym::{KW_MACRO, MACRO_RULES};

/// An item-position macro call found in output tokens.
pub(crate) struct TokCall {
    /// `(name, token)` of the path segments.
    pub segs: Vec<(u32, u32)>,
    /// Argument tokens, inside the delimiters.
    pub args: (usize, usize),
    /// First token of the path.
    pub path_tok: u32,
}

impl Expander {
    /// The calls of output tokens `lo..hi` that can be expanded without parsing them (see the module comment).
    pub(crate) fn item_calls(&self, lo: usize, hi: usize) -> Vec<TokCall> {
        item_calls_in(&self.toks, lo, hi)
    }
}

/// `Expander::item_calls` over tokens `lo..hi` of `t` (the expander's buffer, or a worker's scratch: `dfs.rs`).
pub(crate) fn item_calls_in(t: &Toks, lo: usize, hi: usize) -> Vec<TokCall> {
    let v = t.view();
    let punct = |j: usize, c: u8| t.kind[j] == kind::PUNCT && t.aux[j] == c as u32;
    let mut calls = vec![];
    let mut i = lo;
    let (mut item_start, mut attr) = (true, false);
    while i < hi {
        let k = t.kind[i];
        if kind::is_open(k) {
            let c = group_end(&v, i, hi);
            if c >= hi {
                return vec![];
            }
            // `#[..]` keeps the state; a brace group ends an item.
            let is_attr = k == kind::OPEN_BRACKET && i > lo && punct(i - 1, b'#');
            if !is_attr {
                item_start = k == kind::OPEN_BRACE;
                if item_start {
                    attr = false;
                }
            }
            i = c + 1;
            continue;
        }
        if k == kind::DOC {
            i += 1;
            continue;
        }
        if k == kind::IDENT && t.aux[i] != DOLLAR_CRATE && matches!(t.aux[i], MACRO_RULES | KW_MACRO) {
            return vec![];
        }
        if punct(i, b'#') {
            // An attribute (outer `#[..]` or inner `#![..]`).
            attr |= item_start;
            i += 1;
            continue;
        }
        if item_start && k == kind::IDENT {
            // Scan path segments without allocating until `path!{..}` is confirmed (skips allocating on every
            // `pub`/`fn`/`struct`/`impl`/`use`/`const` item keyword).
            let mut j = i;
            let mut n_segs = 0usize;
            while j < hi && t.kind[j] == kind::IDENT {
                n_segs += 1;
                j += 1;
                if j + 1 < hi && punct(j, b':') && punct(j + 1, b':') {
                    j += 2;
                    continue;
                }
                break;
            }
            if n_segs > 0 && j + 1 < hi && punct(j, b'!') && kind::is_open(t.kind[j + 1]) {
                let close = group_end(&v, j + 1, hi);
                if close >= hi {
                    return vec![];
                }
                if !attr {
                    let mut segs = Vec::with_capacity(n_segs);
                    let mut p = i;
                    for _ in 0..n_segs {
                        segs.push((t.aux[p], p as u32));
                        p += 3;
                    }
                    calls.push(TokCall { segs, args: (j + 2, close), path_tok: i as u32 });
                }
                i = close + 1;
                if i < hi && punct(i, b';') {
                    i += 1;
                }
                attr = false;
                continue;
            }
        }
        item_start = punct(i, b';');
        if item_start {
            attr = false;
        }
        i += 1;
    }
    calls
}
