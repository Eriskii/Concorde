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
use eris_lex::TokenKind;
use eris_syntax::ast;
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
    pub cfg_errors: &'a AtomicU32,
}

/// End of every file's arena subtree: roots tile the arena and every non-empty file has exactly one.
pub fn file_node_ends(a: &ArenaView, file_tok: &[u32]) -> Vec<u32> {
    let n_files = file_tok.len() - 1;
    let mut ends = Vec::with_capacity(n_files);
    let mut next = 0usize;
    for f in 0..n_files {
        if next < a.len() && a.tok_lo[next] < file_tok[f + 1] && file_tok[f] < file_tok[f + 1] {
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

/// Evaluates the `cfg` and `cfg_attr` attributes of the nodes `lo..hi` and marks what they strip.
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
            while i >= cx.file_node_end[f] as usize {
                f += 1;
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
                Ok(true) => {}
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
        let lit = String::from_utf8_lossy(t.str_value(i + 3).unwrap_or(b"")).into_owned();
        let doc = kind == IncludeKind::Data && i >= 2 && t.is_punct(i - 1, b'=') && t.is_ident(i - 2, b"doc");
        let path = crate::modpath::DirCtx::include_path(&includer_path(file), &lit);
        out.push((file, IncludeSite { kind, tok: i as u32, path, doc }));
    }
    out
}
