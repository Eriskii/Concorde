//! The parallel passes over one level: cfg stripping of the arena, the token `strip` marks, and include sites.
//!
//! Order (barriers between): `dead_pass` over arena nodes -> module walk per file (`walk.rs`, which also marks the
//! branches of `cfg_if!` / `cfg_select!` that do not hold) -> `strip_pass` over tokens, which reads the finished
//! dead marks to skip `include!` sites in dead code.

use crate::arena::{ArenaView, mark};
use crate::attrs;
use crate::cfgeval::{self, CfgError};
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

/// ORs `bit` into every byte of `s`: atomic when `ATOMIC` is true, non-atomic NEON-accelerated when the caller has
/// exclusive access to the slice (`ATOMIC == false`).
#[inline]
fn or_slice<const ATOMIC: bool>(s: &[AtomicU8], bit: u8) {
    if ATOMIC {
        for b in s {
            b.fetch_or(bit, Relaxed);
        }
        return;
    }
    let len = s.len();
    let ptr = s.as_ptr().cast::<u8>().cast_mut();
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    if len >= 16 && concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        // SAFETY: caller guarantees exclusive access to `s` when `!ATOMIC`; `i + 16 <= len`.
        unsafe {
            let mask = vdupq_n_u8(bit);
            while i + 16 <= len {
                let p = ptr.add(i);
                vst1q_u8(p, vorrq_u8(vld1q_u8(p), mask));
                i += 16;
            }
        }
    }
    while i < len {
        // SAFETY: caller guarantees exclusive access to `s` when `!ATOMIC`; `i < len`.
        unsafe {
            let p = ptr.add(i);
            *p |= bit;
        }
        i += 1;
    }
}

#[inline]
fn or_one<const ATOMIC: bool>(b: &AtomicU8, bit: u8) {
    if ATOMIC {
        b.fetch_or(bit, Relaxed);
    } else {
        b.store(b.load(Relaxed) | bit, Relaxed);
    }
}

fn kill<const ATOMIC: bool>(cx: &PassCx, node: usize) {
    if cx.a.is_dead(node) {
        return;
    }
    or_slice::<ATOMIC>(&cx.a.mark[node..cx.a.end(node)], mark::DEAD);
    or_slice::<ATOMIC>(&cx.strip[cx.a.tok_lo[node] as usize..cx.a.tok_hi[node] as usize], mark::DEAD);
}

#[derive(Clone, Copy)]
struct AttrSyms {
    cfg: u32,
    cfg_attr: u32,
    test: u32,
    bench: u32,
    core: u32,
    std: u32,
}

#[inline]
fn handle_attr<const ATOMIC: bool>(cx: &PassCx, i: usize, f: &mut usize, syms: AttrSyms) {
    let (a, t) = (&cx.a, &cx.t);
    let p = a.payload[i];
    if p != NONE && (p == syms.cfg || p == syms.cfg_attr) {
        while *f < cx.file_node_end.len() && i >= cx.file_node_end[*f] as usize {
            *f += 1;
        }
        if *f == cx.file_node_end.len() || cx.broken[*f] {
            return;
        }
        let set = cx.sets[*f];
        let Some(c) = attrs::content(t, a.tok_lo[i] as usize, a.tok_hi[i] as usize) else { return };
        let par = a.parent[i];
        let (keep, is_test) = if p == syms.cfg {
            or_one::<ATOMIC>(&a.mark[i], mark::INERT);
            let keep = match c.delimited_args(t) {
                Some((lo, hi)) => cfgeval::eval(t, set, lo, hi),
                None => Err(CfgError::ExpectedPredicate(c.lo as u32)),
            };
            (keep, false)
        } else {
            let check_test = a.flags(i) & ast::F_INNER == 0
                && par != NONE
                && a.kind(par as usize) == ast::FN
                && !set.contains(b"test", None);
            let (keep, expands, is_test) = attrs::eval_cfg_attr_once(t, set, c, check_test);
            or_one::<ATOMIC>(&a.mark[i], if expands { mark::EXPAND } else { mark::INERT });
            (keep, is_test)
        };
        match keep {
            Ok(true) if is_test => kill::<ATOMIC>(cx, par as usize),
            Ok(true) => {}
            Ok(false) if par != NONE => {
                let mut owner = par as usize;
                if a.flags(i) & ast::F_INNER != 0 && a.kind(owner) == ast::ITEM_LIST && a.parent[owner] != NONE {
                    owner = a.parent[owner] as usize;
                }
                kill::<ATOMIC>(cx, owner);
            }
            Ok(false) => {}
            Err(_) => {
                cx.cfg_errors.fetch_add(1, Relaxed);
            }
        }
    } else if p != NONE && cx.known.is_inert(p) {
        or_one::<ATOMIC>(&a.mark[i], mark::INERT);
    } else if a.flags(i) & ast::F_INNER == 0 {
        let tlen = a.tok_hi[i].saturating_sub(a.tok_lo[i]);
        let maybe_test = match tlen {
            4 => p == syms.test || p == syms.bench,
            13 | 15 => p == NONE || p == syms.core || p == syms.std,
            _ => false,
        };
        if maybe_test {
            let par = a.parent[i];
            if par != NONE
                && a.kind(par as usize) == ast::FN
                && attrs::content(t, a.tok_lo[i] as usize, a.tok_hi[i] as usize).is_some_and(|c| c.is_test_or_bench(t))
            {
                while *f < cx.file_node_end.len() && i >= cx.file_node_end[*f] as usize {
                    *f += 1;
                }
                if *f < cx.file_node_end.len() && !cx.broken[*f] && !cx.sets[*f].contains(b"test", None) {
                    kill::<ATOMIC>(cx, par as usize);
                }
            }
        }
    }
}

fn dead_pass_impl<const ATOMIC: bool>(cx: &PassCx, lo: usize, hi: usize) {
    let a = &cx.a;
    if lo >= hi {
        return;
    }
    let syms = AttrSyms {
        cfg: cx.known.id(K::Cfg),
        cfg_attr: cx.known.id(K::CfgAttr),
        test: cx.known.id(K::Test),
        bench: cx.known.id(K::Bench),
        core: cx.known.id(K::Core),
        std: cx.known.id(K::Std),
    };
    let mut f = cx.file_node_end.partition_point(|&e| e as usize <= lo);
    let heads = &a.head[lo..hi];
    let len = heads.len();
    let mut off = 0usize;
    #[cfg(target_arch = "aarch64")]
    if len >= 16 && concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        // SAFETY: `off + 16 <= len` keeps all 4-lane loads in bounds and NEON is verified.
        unsafe {
            let p = heads.as_ptr();
            let v_mask = vdupq_n_u32(0xFFFF);
            let v_attr = vdupq_n_u32(ast::ATTR as u32);
            while off + 16 <= len {
                let m0 = vceqq_u32(vandq_u32(vld1q_u32(p.add(off)), v_mask), v_attr);
                let m1 = vceqq_u32(vandq_u32(vld1q_u32(p.add(off + 4)), v_mask), v_attr);
                let m2 = vceqq_u32(vandq_u32(vld1q_u32(p.add(off + 8)), v_mask), v_attr);
                let m3 = vceqq_u32(vandq_u32(vld1q_u32(p.add(off + 12)), v_mask), v_attr);
                if vmaxvq_u32(vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3))) != 0 {
                    for k in off..off + 16 {
                        if ast::kind_of(heads[k]) == ast::ATTR {
                            handle_attr::<ATOMIC>(cx, lo + k, &mut f, syms);
                        }
                    }
                }
                off += 16;
            }
        }
    }
    while off < len {
        if ast::kind_of(heads[off]) == ast::ATTR {
            handle_attr::<ATOMIC>(cx, lo + off, &mut f, syms);
        }
        off += 1;
    }
}

/// Evaluates the `cfg` and `cfg_attr` attributes (and bare outer `#[test]`/`#[bench]` on `fn` outside `cfg(test)`) of
/// the nodes `lo..hi` and marks what they strip.
pub fn dead_pass(cx: &PassCx, lo: usize, hi: usize) {
    dead_pass_impl::<true>(cx, lo, hi);
}

/// Single-threaded version of [`dead_pass`] for a file whose `mark` and `strip` arrays are exclusively owned by the
/// calling thread (avoids atomic RMWs and vectorizes dead-subtree marking).
pub(crate) fn dead_pass_local(cx: &PassCx, lo: usize, hi: usize) {
    dead_pass_impl::<false>(cx, lo, hi);
}

/// Whether token `i` (known to be an `include!`-family identifier) is followed by `! ( "literal" )`.
#[inline]
fn is_include_call(t: &Toks, i: usize) -> bool {
    t.is_punct(i + 1, b'!') && t.is_open(i + 2) && {
        let lit = i + 3;
        t.str_value(lit).is_some() && t.close(i + 2) == lit + 1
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
        } else if kd == ident && any_incl && incl.contains(&t.aux[i]) && is_include_call(t, i) {
            found.push(i as u32);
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
        // SAFETY: loads read `class[i..i + 64]` / `class[i..i + 16]`, inside the slice by the loop conditions.
        unsafe {
            let ptr = class.as_ptr();
            let (a, b, h) = (vdupq_n_u8(c::DOC_OUTER), vdupq_n_u8(c::DOC_INNER), vdupq_n_u8(c::HASH));
            while i + 64 <= n {
                let v0 = vld1q_u8(ptr.add(i));
                let v1 = vld1q_u8(ptr.add(i + 16));
                let v2 = vld1q_u8(ptr.add(i + 32));
                let v3 = vld1q_u8(ptr.add(i + 48));
                let m0 = vorrq_u8(vorrq_u8(vceqq_u8(v0, a), vceqq_u8(v0, b)), vceqq_u8(v0, h));
                let m1 = vorrq_u8(vorrq_u8(vceqq_u8(v1, a), vceqq_u8(v1, b)), vceqq_u8(v1, h));
                let m2 = vorrq_u8(vorrq_u8(vceqq_u8(v2, a), vceqq_u8(v2, b)), vceqq_u8(v2, h));
                let m3 = vorrq_u8(vorrq_u8(vceqq_u8(v3, a), vceqq_u8(v3, b)), vceqq_u8(v3, h));
                if vmaxvq_u8(vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3))) != 0 {
                    for (k, &cl) in class[i..i + 64].iter().enumerate() {
                        if is_marker(cl) {
                            f(i + k);
                        }
                    }
                }
                i += 64;
            }
            while i + 16 <= n {
                let v = vld1q_u8(ptr.add(i));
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
            or_slice::<false>(&cx.strip[i..=t.close(j)], mark::INERT);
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
        // SAFETY: loads read `t.aux[i..i + 16]` / `t.aux[i..i + 4]`, inside `lo..hi <= t.aux.len()`.
        unsafe {
            let (v0, v1, v2) = (vdupq_n_u32(i0), vdupq_n_u32(i1), vdupq_n_u32(i2));
            let ptr = t.aux.as_ptr();
            while i + 16 <= hi {
                let a0 = vld1q_u32(ptr.add(i));
                let a1 = vld1q_u32(ptr.add(i + 4));
                let a2 = vld1q_u32(ptr.add(i + 8));
                let a3 = vld1q_u32(ptr.add(i + 12));
                let m0 = vorrq_u32(vorrq_u32(vceqq_u32(a0, v0), vceqq_u32(a0, v1)), vceqq_u32(a0, v2));
                let m1 = vorrq_u32(vorrq_u32(vceqq_u32(a1, v0), vceqq_u32(a1, v1)), vceqq_u32(a1, v2));
                let m2 = vorrq_u32(vorrq_u32(vceqq_u32(a2, v0), vceqq_u32(a2, v1)), vceqq_u32(a2, v2));
                let m3 = vorrq_u32(vorrq_u32(vceqq_u32(a3, v0), vceqq_u32(a3, v1)), vceqq_u32(a3, v2));
                if vmaxvq_u32(vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3))) != 0 {
                    for idx in i..i + 16 {
                        let a = t.aux[idx];
                        if (a == i0 || a == i1 || a == i2) && t.kind[idx] == ident && is_include_call(t, idx) {
                            found.push(idx as u32);
                        }
                    }
                }
                i += 16;
            }
            while i + 4 <= hi {
                let v = vld1q_u32(ptr.add(i));
                let m = vorrq_u32(vorrq_u32(vceqq_u32(v, v0), vceqq_u32(v, v1)), vceqq_u32(v, v2));
                if vmaxvq_u32(m) != 0 {
                    for idx in i..i + 4 {
                        let a = t.aux[idx];
                        if (a == i0 || a == i1 || a == i2) && t.kind[idx] == ident && is_include_call(t, idx) {
                            found.push(idx as u32);
                        }
                    }
                }
                i += 4;
            }
        }
    }
    while i < hi {
        let a = t.aux[i];
        if (a == i0 || a == i1 || a == i2) && t.kind[i] == ident && is_include_call(t, i) {
            found.push(i as u32);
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
