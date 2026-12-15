//! The parallel passes over one level: cfg stripping of the arena, the token `strip` marks, and include sites.
//!
//! Order (barriers between): `dead_pass` over arena nodes -> module walk per file (`walk.rs`, which also marks the
//! branches of `cfg_if!` / `cfg_select!` that do not hold) -> `strip_pass` over tokens, which reads the finished
//! dead marks to skip `include!` sites in dead code.

use crate::arena::{ArenaView, mark};
use crate::attrs;
use crate::cfgset::CfgSet;
use crate::found::{IncludeKind, IncludeSite};
use crate::known::{K, Known};
use crate::toks::{NONE, Toks};
use concorde_lex::TokenKind;
use concorde_syntax::ast;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::Relaxed};

pub struct PassCx<'a> {
    pub t: Toks<'a>,
    pub a: ArenaView<'a>,
    pub known: &'a Known,
    pub strip: &'a [AtomicU8],
    /// `n_files + 1` batch-local token starts of the files.
    pub file_tok: &'a [u32],
    /// End (exclusive) of each file's subtree in the arena; equals the previous end for an empty file.
    pub file_node_end: &'a [u32],
    /// Cfg set of the crate of each file.
    pub sets: &'a [&'a CfgSet],
    /// Per file: its parse failed, so its arena is partial (sizes may be anything); the passes leave its nodes alone.
    pub broken: &'a [bool],
    pub cfg_errors: &'a AtomicU32,
}

/// End of every file's arena subtree: roots tile the arena and every non-empty file has exactly one. A `broken` file
/// (its parse failed) may have a root whose size was never written: its nodes are the ones whose first token is in it
/// (a node's place in the arena follows its first token).
pub fn file_node_ends(a: &ArenaView, file_tok: &[u32], broken: &[bool]) -> Vec<u32> {
    let n_files = file_tok.len() - 1;
    let mut ends = Vec::with_capacity(n_files);
    let mut next = 0usize;
    for f in 0..n_files {
        if broken[f] {
            next += a.tok_lo[next..].partition_point(|&t| t < file_tok[f + 1]);
        } else if next < a.len() && a.tok_lo[next] < file_tok[f + 1] && file_tok[f] < file_tok[f + 1] {
            next = a.end(next);
        }
        ends.push(next as u32);
    }
    ends
}

fn kill(cx: &PassCx, node: usize) {
    if cx.a.is_dead(node) {
        return;
    }
    for m in &cx.a.mark[node..cx.a.end(node)] {
        m.fetch_or(mark::DEAD, Relaxed);
    }
    for s in &cx.strip[cx.a.tok_lo[node] as usize..cx.a.tok_hi[node] as usize] {
        s.fetch_or(mark::DEAD, Relaxed);
    }
}

/// Whether an outer attribute on an `ast::FN` produces a bare `#[test]` or `#[bench]` (including via `#[cfg_attr]`),
/// matching `macro_items::is_test_fn_item` and `concorde-expand`'s `test_attr_strips`.
fn test_attr_kills(t: &Toks, set: &CfgSet, c: attrs::Attr) -> bool {
    let mut is_test = false;
    let _ = attrs::effective(t, set, c, &mut |e| {
        if e.lo + 1 == e.hi && (e.name(t) == b"test" || e.name(t) == b"bench") {
            is_test = true;
        }
    });
    is_test
}

/// Evaluates the `cfg` and `cfg_attr` attributes (and bare outer `#[test]`/`#[bench]` on `fn` outside `cfg(test)`) of
/// the nodes `lo..hi` and marks what they strip.
pub fn dead_pass(cx: &PassCx, lo: usize, hi: usize) {
    let (a, t) = (&cx.a, &cx.t);
    let (cfg, cfg_attr) = (cx.known.id(K::Cfg), cx.known.id(K::CfgAttr));
    if lo >= hi {
        return;
    }
    let mut f = cx.file_node_end.partition_point(|&e| e as usize <= lo);
    for i in lo..hi {
        if a.kind(i) != ast::ATTR {
            continue;
        }
        let p = a.payload[i];
        if p != NONE && (p == cfg || p == cfg_attr) {
            while f < cx.file_node_end.len() && i >= cx.file_node_end[f] as usize {
                f += 1;
            }
            if f == cx.file_node_end.len() || cx.broken[f] {
                continue;
            }
            let set = cx.sets[f];
            let Some(c) = attrs::content(t, a.tok_lo[i] as usize, a.tok_hi[i] as usize) else { continue };
            let keep = attrs::cfg_holds(t, set, c);
            let m = if p == cfg {
                mark::INERT
            } else {
                match attrs::cfg_attr_holds(t, set, c) {
                    Ok(true) => mark::EXPAND,
                    _ => mark::INERT,
                }
            };
            a.mark[i].fetch_or(m, Relaxed);
            match keep {
                Ok(true) => {
                    if p == cfg_attr && a.flags(i) & ast::F_INNER == 0 {
                        let par = a.parent[i];
                        if par != NONE
                            && a.kind(par as usize) == ast::FN
                            && !set.contains(b"test", None)
                            && test_attr_kills(t, set, c)
                        {
                            kill(cx, par as usize);
                        }
                    }
                }
                Ok(false) => {
                    let par = a.parent[i];
                    if par == NONE {
                        continue;
                    }
                    let mut owner = par as usize;
                    if a.flags(i) & ast::F_INNER != 0 && a.kind(owner) == ast::ITEM_LIST && a.parent[owner] != NONE {
                        owner = a.parent[owner] as usize;
                    }
                    kill(cx, owner);
                }
                Err(_) => {
                    cx.cfg_errors.fetch_add(1, Relaxed);
                }
            }
        } else if p != NONE && cx.known.is_inert(p) {
            a.mark[i].fetch_or(mark::INERT, Relaxed);
        } else if a.flags(i) & ast::F_INNER == 0 && a.tok_hi[i].saturating_sub(a.tok_lo[i]) == 4 {
            let par = a.parent[i];
            let nm_tok = a.tok_lo[i] as usize + 2;
            if par != NONE
                && a.kind(par as usize) == ast::FN
                && t.is(nm_tok, TokenKind::Ident)
                && matches!(t.text(nm_tok), b"test" | b"bench")
            {
                while f < cx.file_node_end.len() && i >= cx.file_node_end[f] as usize {
                    f += 1;
                }
                if f < cx.file_node_end.len() && !cx.broken[f] && !cx.sets[f].contains(b"test", None) {
                    kill(cx, par as usize);
                }
            }
        }
    }
}

/// Marks doc comments and inert attributes in tokens `lo..hi` and returns the positions of `include!`-family
/// names followed by `! ( "literal" )`.
pub fn strip_pass(cx: &PassCx, lo: usize, hi: usize) -> Vec<u32> {
    let t = &cx.t;
    let k = cx.known;
    let incl = [k.id(K::Include), k.id(K::IncludeStr), k.id(K::IncludeBytes)];
    let any_incl = incl.iter().any(|&s| s != NONE);
    let mut found = Vec::new();
    let (ident, punct, doc) = (TokenKind::Ident as u8, TokenKind::Punct as u8, TokenKind::DocComment as u8);
    for i in lo..hi {
        let kd = t.kind[i];
        if kd == doc {
            cx.strip[i].fetch_or(mark::DOC, Relaxed);
        } else if kd == punct && t.aux[i] == b'#' as u32 {
            let j = if t.is_punct(i + 1, b'!') { i + 2 } else { i + 1 };
            if t.is(j, TokenKind::OpenBracket) && t.is(j + 1, TokenKind::Ident) && k.is_inert(t.aux[j + 1]) {
                for s in &cx.strip[i..=t.close(j)] {
                    s.fetch_or(mark::INERT, Relaxed);
                }
            }
        } else if kd == ident && any_incl && incl.contains(&t.aux[i]) && t.is_punct(i + 1, b'!') && t.is_open(i + 2) {
            let lit = i + 3;
            if t.str_value(lit).is_some() && t.close(i + 2) == lit + 1 {
                found.push(i as u32);
            }
        }
    }
    found
}

/// Calls `f(i)` for every token `i` whose class is a doc comment or `#` (the only tokens `strip_marks` looks at),
/// 16 tokens per step on aarch64.
fn marker_tokens(class: &[u8], mut f: impl FnMut(usize)) {
    use concorde_syntax::classes as c;
    let is_marker = |cl: u8| cl == c::DOC_OUTER || cl == c::DOC_INNER || cl == c::HASH;
    let n = class.len();
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        // SAFETY: loads read `class[i..i + 16]`, inside the slice by the loop condition.
        unsafe {
            let (a, b, h) = (vdupq_n_u8(c::DOC_OUTER), vdupq_n_u8(c::DOC_INNER), vdupq_n_u8(c::HASH));
            while i + 16 <= n {
                let v = vld1q_u8(class.as_ptr().add(i));
                let m = vorrq_u8(vorrq_u8(vceqq_u8(v, a), vceqq_u8(v, b)), vceqq_u8(v, h));
                if vmaxvq_u8(m) != 0 {
                    for (k, &cl) in class[i..i + 16].iter().enumerate() {
                        if is_marker(cl) {
                            f(i + k);
                        }
                    }
                }
                i += 16;
            }
        }
    }
    while i < n {
        if is_marker(class[i]) {
            f(i);
        }
        i += 1;
    }
}

/// `strip_pass`'s marks, for one thread working on a whole file with the parser's classes at hand: only the doc
/// comments and `#` tokens are visited (a vector scan finds them), and bytes are updated without atomic operations
/// (`cx.strip` must not be written by anyone else meanwhile).
pub fn strip_marks(cx: &PassCx, class: &[u8]) {
    use concorde_syntax::classes as c;
    let (t, k) = (&cx.t, cx.known);
    marker_tokens(class, |i| {
        if class[i] != c::HASH {
            let s = &cx.strip[i];
            s.store(s.load(Relaxed) | mark::DOC, Relaxed);
            return;
        }
        let j = if t.is_punct(i + 1, b'!') { i + 2 } else { i + 1 };
        if t.is(j, TokenKind::OpenBracket) && t.is(j + 1, TokenKind::Ident) && k.is_inert(t.aux[j + 1]) {
            for s in &cx.strip[i..=t.close(j)] {
                s.store(s.load(Relaxed) | mark::INERT, Relaxed);
            }
        }
    });
}

/// The positions in tokens `lo..hi` of `include!`-family names followed by `! ( "literal" )` (what `strip_pass` also
/// finds), without marking anything. The streaming loader looks for them on a file's tokens before it is parsed.
pub fn include_candidates(t: &Toks, known: &Known, lo: usize, hi: usize) -> Vec<u32> {
    let raw = [known.id(K::Include), known.id(K::IncludeStr), known.id(K::IncludeBytes)];
    let mut found = Vec::new();
    let Some(&first) = raw.iter().find(|&&s| s != NONE) else {
        return found;
    };
    let i0 = if raw[0] != NONE { raw[0] } else { first };
    let i1 = if raw[1] != NONE { raw[1] } else { first };
    let i2 = if raw[2] != NONE { raw[2] } else { first };
    let ident = TokenKind::Ident as u8;
    let hi = hi.min(t.aux.len());
    let mut i = lo;
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        // SAFETY: loads read `t.aux[i..i + 4]`, inside `lo..hi <= t.aux.len()`.
        unsafe {
            let (v0, v1, v2) = (vdupq_n_u32(i0), vdupq_n_u32(i1), vdupq_n_u32(i2));
            let ptr = t.aux.as_ptr();
            while i + 4 <= hi {
                let v = vld1q_u32(ptr.add(i));
                let m = vorrq_u32(vorrq_u32(vceqq_u32(v, v0), vceqq_u32(v, v1)), vceqq_u32(v, v2));
                if vmaxvq_u32(m) != 0 {
                    for idx in i..i + 4 {
                        let a = t.aux[idx];
                        if (a == i0 || a == i1 || a == i2)
                            && t.kind[idx] == ident
                            && t.is_punct(idx + 1, b'!')
                            && t.is_open(idx + 2)
                        {
                            let lit = idx + 3;
                            if t.str_value(lit).is_some() && t.close(idx + 2) == lit + 1 {
                                found.push(idx as u32);
                            }
                        }
                    }
                }
                i += 4;
            }
        }
    }
    while i < hi {
        let a = t.aux[i];
        if (a == i0 || a == i1 || a == i2) && t.kind[i] == ident && t.is_punct(i + 1, b'!') && t.is_open(i + 2) {
            let lit = i + 3;
            if t.str_value(lit).is_some() && t.close(i + 2) == lit + 1 {
                found.push(i as u32);
            }
        }
        i += 1;
    }
    found
}

/// Turns candidate positions into include sites: drops those in dead code, resolves the literal against the
/// including file (`includer_path(file index)`), and flags documentation includes.
pub fn include_sites(
    cx: &PassCx,
    cands: &[u32],
    includer_path: &dyn Fn(usize) -> std::path::PathBuf,
) -> Vec<(usize, IncludeSite)> {
    let t = &cx.t;
    let mut out = Vec::new();
    for &i in cands {
        let i = i as usize;
        if cx.strip[i].load(Relaxed) & mark::DEAD != 0 {
            continue;
        }
        let file = cx.file_tok.partition_point(|&s| s as usize <= i) - 1;
        let id = t.aux[i];
        let kind = if id == cx.known.id(K::Include) { IncludeKind::Rust } else { IncludeKind::Data };
        let lit = t.str_unescaped(i + 3).unwrap_or_default();
        let doc = kind == IncludeKind::Data && i >= 2 && t.is_punct(i - 1, b'=') && t.is_ident(i - 2, b"doc");
        let path = crate::modpath::DirCtx::include_path(&includer_path(file), &lit);
        out.push((file, IncludeSite { kind, tok: i as u32, path, doc }));
    }
    out
}
