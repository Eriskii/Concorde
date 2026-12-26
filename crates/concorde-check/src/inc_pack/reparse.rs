//! Single-function `ReparsedBody` -> flat `Body` -> local/path resolution -> incremental typecheck bridge
//! (`CheckedPack::recheck_reparsed_body`).
//!
//! Converts `@front-lex`'s standalone [`concorde_front::inc_diff::ReparsedBody`] directly into a flat [`Body`]
//! reusing the cached unchanged `FN`+`PARAMS` header from [`CheckedPack`], resolves locals via `prep::locals::Walker`
//! and global/module/prelude/type-relative paths purely against [`CheckedPack`]'s frozen `Facts`+`World`, and runs
//! single-body typechecking in `< 0.1 ms` with zero front-end or Metal GPU involvement.
//!
//! Soundness guarantee: any construct that cannot be faithfully expanded or resolved without the full front-end
//! (macro invocations, nested items, or brand-new `use`-imported paths absent from `Facts`/prelude/previous body)
//! returns [`RecheckError::NeedFallback`] so the driver falls back cleanly to `FromPrefix` or `Full`.

use super::{CheckedPack, RecheckError};
use crate::ast::{Body, NONE, k, lit};
use crate::cx::{Chk, Lang};
use crate::errors::{TypeErr, ek};
use crate::exec::Verdict;
use crate::facts::Facts;
use crate::merge::{Base, Export, Import};
use crate::prep::flatten::{label_hygiene, mark_async_closures, parse_float_lit, parse_int_lit, unescape_one};
use crate::prep::locals::{self, Walker};
use crate::typed::{ClosT, TypedBody};
use concorde_expand::arena::k as xk;
use concorde_front::inc_diff::ReparsedBody;
use concorde_lex::sym::PRESEEDED;
use concorde_resolve::consts::{NS_TYPE, NS_VALUE, QUERY_GENERIC_ARG, dk, res, seg};
use concorde_ty::consts::UNSET;
use concorde_ty::solve_cpu::{Solver, World};
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::Arc;

/// Computes a position-independent semantic 64-bit hash over a closure AST subtree `node..b.end(node)` in `b`.
///
/// Invariant under line/statement edits outside the closure (ignores absolute spans, token indices, absolute node
/// indices, and `b.lits` byte offsets), while hashing `kind`, `flags`, relative subtree shape, resolved symbols,
/// literals, and path/local resolutions. Used by `CheckedPack::recheck_reparsed_body` (and compacted `CheckedPack`
/// 1-node `E_CLOSURE` markers) to soundly reuse prior closure stand-in DefIds when an outer function is edited
/// without modifying its inner closure.
pub fn closure_subtree_hash(b: &Body, node: u32, facts: &Facts) -> u64 {
    let start = node as usize;
    if start >= b.len() {
        return 0;
    }
    let end = b.end(node) as usize;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix_u64 = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    let mix_bytes = |h: &mut u64, bytes: &[u8]| {
        mix_u64(h, bytes.len() as u64);
        for &byte in bytes {
            *h ^= byte as u64;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    let mix_sym = |h: &mut u64, sym: u32| {
        if let Some(s) = facts.syms.get(sym as usize) {
            mix_bytes(h, s.as_bytes());
        } else {
            mix_u64(h, 0x8000_0000_0000_0000 | sym as u64);
        }
    };
    for i in start..end.min(b.len()) {
        let kd = b.kind[i];
        let fl = b.flags[i];
        let sz = b.size[i];
        let rel_p = if i == start || b.parent[i] == NONE {
            NONE
        } else {
            b.parent[i].wrapping_sub(node)
        };
        mix_u64(
            &mut h,
            (kd as u64) | ((fl as u64) << 16) | ((sz as u64) << 32) | ((rel_p as u64) << 48),
        );
        // Hash semantic payload (symbol text for identifier-bearing nodes; skip token indices on `E_LIT`/`E_TUPLE_FIELD`).
        match kd {
            k::PATH_SEG
            | k::E_FIELD
            | k::E_METHOD
            | k::PAT_IDENT
            | k::PAT_FIELD
            | k::LIFETIME
            | k::E_LOOP
            | k::E_WHILE
            | k::E_FOR
            | k::E_BLOCK
            | k::E_BREAK
            | k::E_CONTINUE
            | k::ASSOC_BINDING => mix_sym(&mut h, b.payload[i]),
            k::E_FIELD_INIT if fl & k::F_FI_NUMERIC == 0 => mix_sym(&mut h, b.payload[i]),
            k::E_FIELD_INIT | k::E_TUPLE_FIELD | k::ABI => mix_u64(&mut h, b.litval[i]),
            k::E_LIT | k::PAT_LIT => {
                let lc = b.lit[i];
                mix_u64(&mut h, lc as u64);
                if b.suffix[i] != NONE {
                    mix_sym(&mut h, b.suffix[i]);
                }
                if matches!(lc, lit::STR | lit::BYTESTR | lit::CSTR) {
                    let off = (b.litval[i] >> 32) as usize;
                    let len = (b.litval[i] & 0xFFFF_FFFF) as usize;
                    mix_bytes(&mut h, b.lits.get(off..off.saturating_add(len)).unwrap_or_default());
                } else {
                    mix_u64(&mut h, b.litval[i]);
                }
            }
            _ => {}
        }
        // Hash path/local resolution (relative offset for closure-internal locals; symbol name for captured outer locals).
        let r = b.res[i];
        if r != 0 {
            if res::class(r) == res::LOCAL {
                let target = res::payload(r) as usize;
                if target >= start && target < end {
                    mix_u64(&mut h, 0x1_0000_0000 | (target - start) as u64);
                } else if target < b.len() {
                    mix_u64(&mut h, 0x2_0000_0000);
                    mix_sym(&mut h, b.payload[target]);
                } else {
                    mix_u64(&mut h, 0x3_0000_0000 | target as u64);
                }
            } else {
                mix_u64(&mut h, (r as u64) | ((b.rest[i] as u64) << 32));
            }
        }
    }
    h
}

/// Extracts the semantic subtree hash of closure `cl` from a cached `CheckedEntry::typed.body`: reads the stored
/// `litval` from compacted 1-node `E_CLOSURE` hash markers (`size == 1 && payload == cl.def`), or hashes the live
/// closure subtree when `body` is uncompacted.
fn cached_closure_hash(body: &Body, cl: &ClosT, facts: &Facts) -> Option<u64> {
    if (cl.node as usize) < body.len()
        && body.kind[cl.node as usize] == k::E_CLOSURE
        && body.size[cl.node as usize] > 1
    {
        return Some(closure_subtree_hash(body, cl.node, facts));
    }
    for i in 0..body.len() {
        if body.kind[i] == k::E_CLOSURE && body.size[i] == 1 && body.payload[i] == cl.def {
            return Some(body.litval[i]);
        }
    }
    None
}

/// Returns true iff `new_cl` has the exact same closure kind, signature (`params`, `ret`), capture kinds/projections/types,
/// and semantic closure subtree hash as `old_cl`.
fn closure_matches(old_cl: &ClosT, old_hash: u64, new_cl: &ClosT, new_body: &Body, facts: &Facts) -> bool {
    if new_cl.kind != old_cl.kind
        || new_cl.params != old_cl.params
        || new_cl.ret != old_cl.ret
        || new_cl.caps.len() != old_cl.caps.len()
    {
        return false;
    }
    for (nc, oc) in new_cl.caps.iter().zip(&old_cl.caps) {
        if nc.kind != oc.kind || nc.projs != oc.projs || nc.place_ty != oc.place_ty || nc.field_ty != oc.field_ty {
            return false;
        }
    }
    closure_subtree_hash(new_body, new_cl.node, facts) == old_hash
}

/// Maps standalone [`ReparsedBody`] symbol IDs into [`Facts::syms`] IDs (plus fresh non-colliding IDs for
/// brand-new local variable names).
struct SymMap {
    /// Local `ReparsedBody` sym ID -> global `Facts` (or fresh local-only) sym ID.
    to_global: Vec<u32>,
    /// Extra brand-new identifier names for IDs `>= facts.syms.len()`.
    extra_names: Vec<String>,
    facts_len: u32,
}

impl SymMap {
    fn build(facts: &Facts, sym_by_name: &FxMap<String, u32>, rep: &ReparsedBody) -> Self {
        let n_pre = PRESEEDED.len();
        let n_local = rep.sym_lo.len();
        let facts_len = facts.syms.len() as u32;
        let mut to_global = Vec::with_capacity(n_local);
        let mut extra_names = Vec::new();
        for s in 0..n_local {
            if s < n_pre {
                // Pre-seeded symbols share identical IDs between standalone `Worker` and `Facts::syms`.
                to_global.push(s as u32);
                continue;
            }
            let (lo, hi) = (rep.sym_lo[s], rep.sym_hi[s]);
            if lo == u32::MAX || hi == u32::MAX || (hi as usize) > rep.src.len() || lo > hi {
                to_global.push(NONE);
                continue;
            }
            let text = std::str::from_utf8(&rep.src[lo as usize..hi as usize]).unwrap_or("");
            if let Some(&gid) = sym_by_name.get(text) {
                to_global.push(gid);
            } else {
                let id = facts_len + extra_names.len() as u32;
                extra_names.push(text.to_owned());
                to_global.push(id);
            }
        }
        Self { to_global, extra_names, facts_len }
    }

    #[inline]
    fn map(&self, local_sym: u32) -> u32 {
        if local_sym == NONE {
            return NONE;
        }
        self.to_global.get(local_sym as usize).copied().unwrap_or(local_sym)
    }

    fn text<'a>(&'a self, facts: &'a Facts, sym: u32) -> Option<&'a str> {
        if sym < self.facts_len {
            facts.syms.get(sym as usize).map(String::as_str)
        } else {
            self.extra_names.get((sym - self.facts_len) as usize).map(String::as_str)
        }
    }
}

fn is_macro_or_item(kd: u16) -> bool {
    matches!(kd, xk::E_MACRO | k::STMT_MACRO | k::PAT_MACRO | k::TY_MACRO | k::REUSE)
        || ((k::MOD..=k::MACRO2).contains(&kd) && kd != k::FILE)
}

/// Returns true if `payload` of AST node kind `kd` with `flags` holds a symbol ID (as opposed to a token index or count).
#[inline]
fn payload_is_sym(kd: u16, fl: u32) -> bool {
    match kd {
        k::E_LIT | k::E_TUPLE_FIELD | k::ABI => false,
        k::E_FIELD_INIT => fl & k::F_FI_NUMERIC == 0,
        k::E_PATH | k::TY_PATH | k::PAT_PATH => fl & k::F_QSELF == 0,
        k::PATH_SEG
        | k::E_FIELD
        | k::E_METHOD
        | k::PAT_IDENT
        | k::PAT_FIELD
        | k::LIFETIME
        | k::E_LOOP
        | k::E_WHILE
        | k::E_FOR
        | k::E_BLOCK
        | k::E_BREAK
        | k::E_CONTINUE
        | k::ASSOC_BINDING => true,
        _ => false,
    }
}

struct BodyFlattener<'a> {
    rep: &'a ReparsedBody,
    syms: &'a SymMap,
    facts: &'a Facts,
    b: Body,
}

impl<'a> BodyFlattener<'a> {
    #[inline]
    fn src_text(&self, lo: u32, hi: u32) -> &'a [u8] {
        self.rep.src.get(lo as usize..hi as usize).unwrap_or_default()
    }

    fn span(&self, i: usize) -> [u32; 2] {
        let a = &self.rep.arena;
        let t = &self.rep.toks;
        let (lo, hi) = (a.tok_lo[i] as usize, a.tok_hi[i] as usize);
        let base = self.rep.span.0;
        match (t.lo.get(lo), hi.checked_sub(1).and_then(|h| t.hi.get(h))) {
            (Some(&l), Some(&h)) => [base.saturating_add(l), base.saturating_add(h)],
            _ => [NONE, NONE],
        }
    }

    fn lit_class(&self, tok: u32) -> (u8, u32) {
        let t = &self.rep.toks;
        let Some(&kd) = t.kind.get(tok as usize) else { return (0, NONE) };
        let aux = t.aux[tok as usize];
        let raw_suffix = if matches!(kd, 2..=7) && aux != NONE { aux } else { NONE };
        let suffix = self.syms.map(raw_suffix);
        let c = match kd {
            0 => lit::BOOL,
            2 if suffix != NONE
                && self.syms.text(self.facts, suffix).is_some_and(|s| matches!(s, "f16" | "f32" | "f64" | "f128")) =>
            {
                lit::FLOAT
            }
            2 => lit::INT,
            3 => lit::FLOAT,
            4 => lit::CHAR,
            5 => lit::BYTE,
            6 | 9 => lit::STR,
            7 | 10 => lit::BYTESTR,
            8 | 11 => lit::CSTR,
            _ => 0,
        };
        (c, suffix)
    }

    fn lit_value(&mut self, tok: u32, c: u8) -> u64 {
        let t = &self.rep.toks;
        let text = self.src_text(t.lo[tok as usize], t.hi[tok as usize]);
        match c {
            lit::INT => parse_int_lit(text),
            lit::BOOL => u64::from(t.aux[tok as usize] == concorde_lex::sym::KW_TRUE || text == b"true"),
            lit::FLOAT => parse_float_lit(text),
            lit::CHAR | lit::BYTE => {
                let inner = text.get(if c == lit::BYTE { 2 } else { 1 }..).unwrap_or_default();
                let (v, _) = unescape_one(inner);
                v as u64
            }
            lit::STR | lit::BYTESTR | lit::CSTR => {
                let raw = text.first() == Some(&b'r') || text.starts_with(b"br") || text.starts_with(b"cr");
                let q = text.iter().position(|&b| b == b'"').unwrap_or(0);
                let hashes = if raw { q.saturating_sub(text.iter().position(|&b| b == b'r').unwrap_or(0) + 1) } else { 0 };
                let end = text.len().saturating_sub(1 + hashes).max(q + 1).min(text.len());
                let inner = text.get(q + 1..end).unwrap_or_default();
                let off = self.b.lits.len() as u64;
                let crlf = |i: usize| inner[i] == b'\r' && inner.get(i + 1) == Some(&b'\n');
                if raw {
                    if !inner.contains(&b'\r') {
                        self.b.lits.extend_from_slice(inner);
                    } else {
                        let lits = &mut self.b.lits;
                        lits.extend((0..inner.len()).filter(|&i| !crlf(i)).map(|i| inner[i]));
                    }
                } else if inner.iter().all(|&b| b < 0x80 && b != b'\\' && b != b'\r') {
                    self.b.lits.extend_from_slice(inner);
                } else {
                    let mut p = 0;
                    while p < inner.len() {
                        if crlf(p) {
                            p += 1;
                            continue;
                        }
                        if inner[p] == b'\\' && p + 1 < inner.len() && matches!(inner[p + 1], b'\n' | b'\r') {
                            p += 1;
                            while p < inner.len() && matches!(inner[p], b' ' | b'\t' | b'\n' | b'\r') {
                                p += 1;
                            }
                            continue;
                        }
                        let (ch, n) = unescape_one(&inner[p..]);
                        if c == lit::BYTESTR {
                            self.b.lits.push(ch as u8);
                        } else if let Some(ch) = char::from_u32(ch) {
                            let mut buf = [0u8; 4];
                            self.b.lits.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        p += n.max(1);
                    }
                }
                if c == lit::CSTR {
                    self.b.lits.push(0);
                }
                let len = self.b.lits.len() as u64 - off;
                off << 32 | len
            }
            _ => 0,
        }
    }

    fn emit(&mut self, i: usize, parent: u32) -> Result<(), String> {
        let a = &self.rep.arena;
        let kd = a.kind(i);
        if kd == k::ATTR {
            return Ok(());
        }
        if is_macro_or_item(kd) {
            return Err(format!("reparsed body contains macro or nested item ({})", k::kind_name(kd)));
        }
        let fl = a.flags(i);
        let sp = self.span(i);
        let raw_pl = a.payload[i];
        let pl = if payload_is_sym(kd, fl) { self.syms.map(raw_pl) } else { raw_pl };
        let me = self.b.push(kd, fl, pl, parent, sp);
        self.b.tok[me as usize] = a.tok_lo[i];
        self.b.old[me as usize] = NONE;

        let toks = &self.rep.toks;
        if kd == k::E_TUPLE_FIELD {
            let tok = raw_pl;
            let bytes = self.src_text(toks.lo[tok as usize], toks.hi[tok as usize]);
            let part = match bytes.iter().position(|&b| b == b'.') {
                Some(dot) => if fl & k::F_TF_SECOND != 0 { &bytes[dot + 1..] } else { &bytes[..dot] },
                None => bytes,
            };
            let end = part.iter().rposition(|b| b.is_ascii_digit()).map_or(0, |p| p + 1);
            self.b.litval[me as usize] =
                std::str::from_utf8(&part[..end]).ok().and_then(|s| s.parse().ok()).unwrap_or(u64::MAX);
        }
        let num_tok = match kd {
            k::E_FIELD_INIT if fl & k::F_FI_NUMERIC != 0 => Some(raw_pl),
            k::PAT_FIELD if fl & k::F_SHORTHAND == 0 => Some(a.tok_lo[i]),
            _ => None,
        };
        if let Some(t) = num_tok
            && toks.kind.get(t as usize) == Some(&2)
        {
            let txt = self.src_text(toks.lo[t as usize], toks.hi[t as usize]);
            if let Ok(v) = std::str::from_utf8(txt).unwrap_or("").parse::<u64>() {
                self.b.litval[me as usize] = v + 1;
            }
        }
        if kd == k::PAT_LIT {
            let mut t = a.tok_lo[i];
            let mut neg = false;
            if toks.kind.get(t as usize) == Some(&12) {
                t += 1;
                neg = true;
            }
            let (c, s) = self.lit_class(t);
            self.b.lit[me as usize] = c;
            self.b.suffix[me as usize] = s;
            let v = self.lit_value(t, c);
            self.b.litval[me as usize] = match (neg, c) {
                (true, lit::FLOAT) => v ^ (1 << 63),
                (true, _) => v.wrapping_neg(),
                (false, _) => v,
            };
        }
        if kd == k::ABI && raw_pl != NONE {
            let t = raw_pl as usize;
            let txt = self.src_text(toks.lo[t], toks.hi[t]);
            let inner = txt.get(1..txt.len().saturating_sub(1)).unwrap_or_default();
            let names = &concorde_ty::consts::ABI_NAMES;
            let code = names[..names.len() - 1].iter().position(|n| n.as_bytes() == inner).unwrap_or(names.len() - 1);
            self.b.litval[me as usize] = code as u64 + 1;
        }
        if kd == k::E_LIT {
            let (c, s) = self.lit_class(raw_pl);
            self.b.lit[me as usize] = c;
            self.b.suffix[me as usize] = s;
            self.b.litval[me as usize] = self.lit_value(raw_pl, c);
        }

        let wrap = (kd == k::E_CLOSURE && fl & k::F_ASYNC != 0)
            .then(|| a.children(i).filter(|&c| a.kind(c) != k::ATTR).last())
            .flatten()
            .filter(|&c| a.kind(c) != k::E_BLOCK);
        for c in a.children(i) {
            if Some(c) == wrap {
                let csp = self.span(c);
                let blk = self.b.push(k::E_BLOCK, k::F_ASYNC, NONE, me, csp);
                let st = self.b.push(k::STMT_EXPR, 0, NONE, blk, csp);
                self.emit(c, st)?;
                self.b.size[st as usize] = self.b.len() as u32 - st;
                self.b.size[blk as usize] = self.b.len() as u32 - blk;
                continue;
            }
            self.emit(c, me)?;
        }
        self.b.size[me as usize] = self.b.len() as u32 - me;
        Ok(())
    }
}

/// Copies the unchanged `FN` root + `PARAMS` header from a previously checked `old` body into `dst`.
fn copy_fn_header(old: &Body, dst: &mut Body) -> Result<(), String> {
    if old.is_empty() || old.kind[0] != k::FN {
        return Err("cached body does not start with FN root".into());
    }
    let header_end = if old.len() > 1 && old.kind[1] == k::PARAMS {
        (1 + old.size[1] as usize).min(old.len())
    } else {
        1
    };
    dst.kind.extend_from_slice(&old.kind[..header_end]);
    dst.flags.extend_from_slice(&old.flags[..header_end]);
    dst.payload.extend_from_slice(&old.payload[..header_end]);
    dst.size.extend_from_slice(&old.size[..header_end]);
    dst.parent.extend_from_slice(&old.parent[..header_end]);
    dst.span.extend_from_slice(&old.span[..header_end]);
    dst.tok.extend_from_slice(&old.tok[..header_end]);
    dst.res.extend_from_slice(&old.res[..header_end]);
    dst.rest.extend_from_slice(&old.rest[..header_end]);
    dst.lit.extend_from_slice(&old.lit[..header_end]);
    dst.suffix.extend_from_slice(&old.suffix[..header_end]);
    dst.litval.extend_from_slice(&old.litval[..header_end]);
    dst.alias.extend_from_slice(&old.alias[..header_end]);
    dst.old.extend_from_slice(&old.old[..header_end]);
    Ok(())
}

/// Maps primitive type name to `concorde_resolve::consts::res::PRIM` payload (matching `lower_ty::prim_ty`).
fn prim_code(name: &str) -> Option<u32> {
    Some(match name {
        "i8" => 0,
        "i16" => 1,
        "i32" => 2,
        "i64" => 3,
        "i128" => 4,
        "isize" => 5,
        "u8" => 6,
        "u16" => 7,
        "u32" => 8,
        "u64" => 9,
        "u128" => 10,
        "usize" => 11,
        "f16" => 12,
        "f32" => 13,
        "f64" => 14,
        "f128" => 15,
        "bool" => 16,
        "char" => 17,
        "str" => 18,
        _ => return None,
    })
}

/// Standard Rust 2021/2024 prelude short-name expansions (used when resolving unqualified prelude items in a
/// standalone reparsed body without running the full resolver).
const PRELUDE_ITEMS: &[(&str, &str)] = &[
    ("Option", "core::option::Option"),
    ("Some", "core::option::Option::Some"),
    ("None", "core::option::Option::None"),
    ("Result", "core::result::Result"),
    ("Ok", "core::result::Result::Ok"),
    ("Err", "core::result::Result::Err"),
    ("Vec", "alloc::vec::Vec"),
    ("String", "alloc::string::String"),
    ("Box", "alloc::boxed::Box"),
    ("Copy", "core::marker::Copy"),
    ("Send", "core::marker::Send"),
    ("Sized", "core::marker::Sized"),
    ("Sync", "core::marker::Sync"),
    ("Unpin", "core::marker::Unpin"),
    ("Drop", "core::ops::drop::Drop"),
    ("Fn", "core::ops::function::Fn"),
    ("FnMut", "core::ops::function::FnMut"),
    ("FnOnce", "core::ops::function::FnOnce"),
    ("Clone", "core::clone::Clone"),
    ("Default", "core::default::Default"),
    ("PartialEq", "core::cmp::PartialEq"),
    ("Eq", "core::cmp::Eq"),
    ("PartialOrd", "core::cmp::PartialOrd"),
    ("Ord", "core::cmp::Ord"),
    ("Iterator", "core::iter::traits::iterator::Iterator"),
    ("IntoIterator", "core::iter::traits::collect::IntoIterator"),
    ("FromIterator", "core::iter::traits::collect::FromIterator"),
    ("Extend", "core::iter::traits::collect::Extend"),
    ("DoubleEndedIterator", "core::iter::traits::double_ended::DoubleEndedIterator"),
    ("ExactSizeIterator", "core::iter::traits::exact_size::ExactSizeIterator"),
    ("From", "core::convert::From"),
    ("Into", "core::convert::Into"),
    ("TryFrom", "core::convert::TryFrom"),
    ("TryInto", "core::convert::TryInto"),
    ("AsRef", "core::convert::AsRef"),
    ("AsMut", "core::convert::AsMut"),
    ("ToOwned", "alloc::borrow::ToOwned"),
    ("ToString", "alloc::string::ToString"),
    ("drop", "core::mem::drop"),
    ("size_of", "core::mem::size_of"),
];

fn def_matches_ns(w: &World, f: &Facts, d: u32, ns: u32) -> bool {
    let kd = w.kind(d);
    if ns == NS_TYPE {
        matches!(kd, dk::STRUCT | dk::ENUM | dk::UNION | dk::TRAIT | dk::TY_ALIAS | dk::MOD | dk::TY_PARAM | dk::ASSOC_TY)
    } else {
        match kd {
            dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::VARIANT | dk::CONST_PARAM => true,
            // Unit/tuple structs also inhabit the value namespace.
            dk::STRUCT => f.ctor.get(d as usize).copied().unwrap_or(2) < 2,
            _ => false,
        }
    }
}

fn find_def_by_path(w: &World, f: &Facts, path: &str, ns: u32) -> Option<u32> {
    f.paths.find(path).find(|&d| def_matches_ns(w, f, d, ns))
}

fn find_type_prefix_def(w: &World, f: &Facts, path: &str) -> Option<u32> {
    f.paths.find(path).find(|&d| {
        matches!(w.kind(d), dk::STRUCT | dk::ENUM | dk::UNION | dk::TRAIT | dk::TY_ALIAS | dk::TY_PARAM | dk::ASSOC_TY)
    })
}

/// Separate query-mode buckets prevent const-arg resolutions from leaking into plain type lookups; retries reborrow segments.
type OldPaths = [FxMap<Vec<u32>, (u32, u32)>; QUERY_GENERIC_ARG as usize + 1];

/// Collects previously resolved non-local `(segs, ns) -> (res, rest)` mappings from an earlier checked `Body`.
fn collect_old_paths(old: &Body) -> OldPaths {
    let mut map = OldPaths::default();
    for n in 0..old.len() as u32 {
        let r = old.res[n as usize];
        if r == 0 || res::class(r) == res::LOCAL {
            continue;
        }
        let kd = old.kind[n as usize];
        let ns = match kd {
            k::TY_PATH => locals::type_query_mode(old, n),
            k::E_PATH | k::PAT_PATH => {
                if old.fl(n) & k::F_QSELF != 0 {
                    NS_TYPE
                } else {
                    let par = old.parent[n as usize];
                    if par != NONE && matches!(old.kind[par as usize], k::E_STRUCT | k::PAT_STRUCT) && par + 1 == n {
                        NS_TYPE
                    } else {
                        NS_VALUE
                    }
                }
            }
            k::PAT_IDENT => NS_VALUE,
            _ => continue,
        };
        if kd == k::PAT_IDENT {
            map[ns as usize].entry(vec![old.payload[n as usize]]).or_insert((r, old.rest[n as usize]));
        } else if let Some(segs) = locals::path_words(old, n) {
            map[ns as usize].entry(segs).or_insert((r, old.rest[n as usize]));
        }
    }
    map
}

/// Resolves a single non-local path query purely from `CheckedPack`'s frozen tables + previous body paths.
fn resolve_query(
    facts: &Facts,
    world: &World,
    syms: &SymMap,
    def_id: u32,
    old_paths: &OldPaths,
    segs: &[u32],
    ns: u32,
) -> Option<(u32, u32)> {
    if segs.is_empty() {
        return None;
    }
    // 1. Exact reuse from the previous body's resolutions (covers all `use`-imported short names in the old body).
    if let Some(&hit) = old_paths[ns as usize].get(segs) {
        return Some(hit);
    }
    if ns == QUERY_GENERIC_ARG {
        return resolve_query(facts, world, syms, def_id, old_paths, segs, NS_TYPE)
            .or_else(|| resolve_query(facts, world, syms, def_id, old_paths, segs, NS_VALUE));
    }

    // Helper: turn non-special segment symbols into strings.
    let seg_name = |w: u32| -> Option<&str> {
        match w {
            seg::ROOT | seg::CRATE | seg::SELF_MOD | seg::SUPER | seg::SELF_TY => None,
            x => syms.text(facts, x),
        }
    };

    // 2. `Self` / `Self::...` inside an `impl` or `trait`.
    if segs[0] == seg::SELF_TY {
        let mut p = world.parent(def_id);
        while p != NONE {
            let pk = world.kind(p);
            if matches!(pk, dk::IMPL | dk::TRAIT) {
                let r = if ns == NS_VALUE && segs.len() == 1 {
                    res::make(res::SELF_CTOR, p)
                } else if pk == dk::TRAIT {
                    res::make(res::SELF_TY_PARAM, p)
                } else {
                    res::make(res::SELF_TY_ALIAS, p)
                };
                return Some((r, (segs.len() - 1) as u32));
            }
            p = world.parent(p);
        }
        return None;
    }

    // 3. Single-segment generic type/const parameter of `def_id` or its enclosing generics parent.
    if segs.len() == 1
        && let Some(name) = seg_name(segs[0])
    {
        if let Some(pc) = prim_code(name)
            && ns == NS_TYPE
        {
            return Some((res::make(res::PRIM, pc), 0));
        }
        let mut owner = def_id;
        for _ in 0..4 {
            if owner == NONE {
                break;
            }
            if let Some(pdefs) = facts.param_defs.get(&owner) {
                for &pd in pdefs {
                    let sym = facts.names.get(pd as usize).copied().unwrap_or(NONE);
                    if sym == segs[0] && def_matches_ns(world, facts, pd, ns) {
                        return Some((res::make(res::DEF, pd), 0));
                    }
                }
            }
            owner = world.generics_parent(owner);
        }
    }

    // 4. Primitive type-relative path (`u32::MAX`, `usize::from_ne_bytes`, `str::len`).
    if segs.len() >= 2
        && let Some(first) = seg_name(segs[0])
        && let Some(pc) = prim_code(first)
    {
        return Some((res::make(res::PRIM, pc), (segs.len() - 1) as u32));
    }

    // 5. Build candidate full path prefixes from `def_id`'s module, crate root, `super`, absolute, and prelude.
    let mod_def = facts.module_of.get(def_id as usize).copied().unwrap_or(NONE);
    let mod_path = if mod_def != NONE { facts.paths.get(mod_def as usize).map(String::as_str).unwrap_or("") } else { "" };
    let crate_root = mod_path.split("::").next().unwrap_or("");

    let mut base_prefix: Option<String> = None;
    let mut start_idx = 0usize;
    match segs[0] {
        seg::ROOT => {
            start_idx = 1;
            base_prefix = Some(String::new());
        }
        seg::CRATE => {
            start_idx = 1;
            base_prefix = Some(crate_root.to_owned());
        }
        seg::SELF_MOD => {
            start_idx = 1;
            base_prefix = Some(mod_path.to_owned());
        }
        seg::SUPER => {
            let mut cur = mod_def;
            while start_idx < segs.len() && segs[start_idx] == seg::SUPER {
                cur = facts.parents.get(cur as usize).copied().unwrap_or(NONE);
                start_idx += 1;
            }
            let p = if cur != NONE { facts.paths.get(cur as usize).map(String::as_str).unwrap_or("") } else { "" };
            base_prefix = Some(p.to_owned());
        }
        _ => {}
    }

    let mut tail_names = Vec::with_capacity(segs.len() - start_idx);
    for &w in &segs[start_idx..] {
        tail_names.push(seg_name(w)?);
    }
    if tail_names.is_empty() {
        return None;
    }

    // Try candidate root prefixes in priority order: explicit (`crate::`/`self::`/`super::`/`::`), current module,
    // crate root, absolute (`core::...`, `alloc::...`, `std::...`), then Rust prelude.
    let mut candidates: Vec<String> = Vec::with_capacity(6);
    let tail_joined = tail_names.join("::");
    let std_reexport_ok = base_prefix.is_none() || segs[0] == seg::ROOT;
    if let Some(pfx) = &base_prefix {
        if pfx.is_empty() {
            candidates.push(tail_joined.clone());
        } else {
            candidates.push(format!("{pfx}::{tail_joined}"));
        }
    } else {
        if !mod_path.is_empty() {
            candidates.push(format!("{mod_path}::{tail_joined}"));
        }
        if !crate_root.is_empty() && crate_root != mod_path {
            candidates.push(format!("{crate_root}::{tail_joined}"));
        }
        candidates.push(tail_joined.clone());
        if let Some(&(_, full)) = PRELUDE_ITEMS.iter().find(|&&(short, _)| short == tail_names[0]) {
            if tail_names.len() == 1 {
                candidates.push(full.to_owned());
            } else {
                candidates.push(format!("{full}::{}", tail_names[1..].join("::")));
            }
        }
    }
    if std_reexport_ok && tail_names[0] == "std" && tail_names.len() >= 2 {
        let rest_tail = tail_names[1..].join("::");
        candidates.push(format!("core::{rest_tail}"));
        candidates.push(format!("alloc::{rest_tail}"));
    }

    // First try exact full-path resolution (`rest = 0`).
    for cand in &candidates {
        if let Some(d) = find_def_by_path(world, facts, cand, ns) {
            return Some((res::make(res::DEF, d), 0));
        }
    }

    // Next try peeling trailing type-relative segments (`rest = 1..tail_names.len()`, e.g. `Vec::new`, `Foo::bar`).
    if tail_names.len() >= 2 {
        for rest in 1..tail_names.len() {
            let prefix_len = tail_names.len() - rest;
            let pfx_tail = tail_names[..prefix_len].join("::");
            let mut pfx_cands = Vec::with_capacity(6);
            if !mod_path.is_empty() && segs[0] != seg::ROOT {
                pfx_cands.push(format!("{mod_path}::{pfx_tail}"));
            }
            if !crate_root.is_empty() && crate_root != mod_path && segs[0] != seg::ROOT {
                pfx_cands.push(format!("{crate_root}::{pfx_tail}"));
            }
            pfx_cands.push(pfx_tail.clone());
            if let Some(&(_, full)) = PRELUDE_ITEMS.iter().find(|&&(short, _)| short == tail_names[0]) {
                if prefix_len == 1 {
                    pfx_cands.push(full.to_owned());
                } else {
                    pfx_cands.push(format!("{full}::{}", tail_names[1..prefix_len].join("::")));
                }
            }
            if std_reexport_ok && tail_names[0] == "std" && prefix_len >= 2 {
                let rest_pfx = tail_names[1..prefix_len].join("::");
                pfx_cands.push(format!("core::{rest_pfx}"));
                pfx_cands.push(format!("alloc::{rest_pfx}"));
            }
            for cand in &pfx_cands {
                if let Some(d) = find_type_prefix_def(world, facts, cand) {
                    return Some((res::make(res::DEF, d), rest as u32));
                }
            }
            // Also check if the prefix is a cached `use`-imported type from the old body (`rest = rest`).
            if let Some(&(r, old_rest)) = old_paths[NS_TYPE as usize].get(&segs[..segs.len() - rest])
                && old_rest == 0
            {
                return Some((r, rest as u32));
            }
        }
    }

    None
}

impl CheckedPack {
    /// Flattens, locally/path-resolves, and typechecks a single [`ReparsedBody`] (`BodyOnly` incremental edit)
    /// directly against this pack's cached frozen `Facts` + `World` + `Tcx` in `< 0.2 ms`.
    ///
    /// - Returns `Ok(Arc<TypedBody>)` when the edited body checks [`Verdict::Clean`] (also updating `self.entries`
    ///   and any new types in `self.tcx`).
    /// - Returns `Err(RecheckError::TypeErrors(errs))` when the edited body has genuine type error(s).
    /// - Returns `Err(RecheckError::NeedFallback(reason))` if the edited body uses a macro, nested item, or newly
    ///   referenced `use`-imported path not resolvable from the cached pack alone.
    pub fn recheck_reparsed_body(
        &mut self,
        def_id: u32,
        reparsed: &ReparsedBody,
    ) -> Result<Arc<TypedBody>, RecheckError> {
        if reparsed.arena.is_empty() {
            return Err(RecheckError::NeedFallback("empty reparsed body".into()));
        }
        if (def_id as usize) >= self.world.defs.len() {
            return Err(RecheckError::NeedFallback(format!("def_id {def_id} out of range")));
        }

        // Build/reuse `sym_by_name` lookup once per `CheckedPack`.
        let sym_by_name = self.sym_by_name.get_or_init(|| {
            let mut m = FxMap::default();
            m.reserve(self.facts.syms.len());
            for (i, s) in self.facts.syms.iter().enumerate() {
                m.entry(s.clone()).or_insert(i as u32);
            }
            m
        });
        let syms = SymMap::build(&self.facts, sym_by_name, reparsed);

        // Assemble flat `Body`: unchanged `FN`+`PARAMS` header + newly flattened `reparsed.arena` block.
        let mut body = Body { def: def_id, ..Default::default() };
        let old_paths = if let Some(ent) = self.get(def_id) {
            copy_fn_header(&ent.typed.body, &mut body).map_err(RecheckError::NeedFallback)?;
            collect_old_paths(&ent.typed.body)
        } else {
            let fn_sym = self.facts.names.get(def_id as usize).copied().unwrap_or(NONE);
            body.push(k::FN, 0, fn_sym, NONE, [reparsed.span.0, reparsed.span.1]);
            OldPaths::default()
        };

        {
            let mut fl = BodyFlattener { rep: reparsed, syms: &syms, facts: &self.facts, b: body };
            fl.emit(0, 0).map_err(RecheckError::NeedFallback)?;
            body = fl.b;
        }
        body.size[0] = body.len() as u32;
        mark_async_closures(&mut body);
        label_hygiene(&reparsed.toks, &mut body);

        // Pre-resolve bare `PAT_IDENT` nodes that name unit variants / constants (e.g. `None => 0`) so `Walker`
        // treats them as constant/variant patterns instead of variable bindings.
        let mut pat_ident_defs: FxMap<u32, u32> = FxMap::default();
        for n in 0..body.len() as u32 {
            if body.kind[n as usize] == k::PAT_IDENT
                && body.fl(n) & (k::F_PAT_REF | k::F_PAT_MUT | k::F_HAS_SUB) == 0
                && let Some((r, 0)) =
                    resolve_query(&self.facts, &self.world, &syms, def_id, &old_paths, &[body.payload[n as usize]], NS_VALUE)
                && res::class(r) == res::DEF
                && matches!(self.world.kind(res::payload(r)), dk::VARIANT | dk::CONST | dk::ASSOC_CONST | dk::STRUCT)
            {
                body.res[n as usize] = r;
                pat_ident_defs.insert(n, r);
            }
        }

        // Resolve locals and collect non-local path queries.
        let is_pat_def = |n: u32| pat_ident_defs.contains_key(&n);
        let queries = {
            let mut w = Walker::new(&mut body, &is_pat_def);
            w.run();
            w.queries
        };

        // Resolve every non-local path query against `CheckedPack` (or fall back cleanly).
        for q in queries {
            match resolve_query(&self.facts, &self.world, &syms, def_id, &old_paths, &q.segs, q.ns) {
                Some((r, rest)) => {
                    body.res[q.node as usize] = r;
                    body.rest[q.node as usize] = rest;
                }
                None => {
                    let pretty: Vec<&str> = q
                        .segs
                        .iter()
                        .map(|&s| match s {
                            seg::ROOT => "",
                            seg::CRATE => "crate",
                            seg::SELF_MOD => "self",
                            seg::SUPER => "super",
                            seg::SELF_TY => "Self",
                            x => syms.text(&self.facts, x).unwrap_or("?"),
                        })
                        .collect();
                    return Err(RecheckError::NeedFallback(format!(
                        "unresolved path `{}` in reparsed body",
                        pretty.join("::")
                    )));
                }
            }
        }

        // Snapshot prior closures (and their semantic hashes) before re-checking so unchanged closures inside an edited
        // outer function reuse their prior stand-in DefIds cleanly (`Import::chunk_with_closure_reuse`).
        let old_closures: Vec<(ClosT, u64)> = self
            .get(def_id)
            .map(|ent| {
                ent.typed
                    .closures
                    .iter()
                    .filter_map(|cl| cached_closure_hash(&ent.typed.body, cl, &self.facts).map(|h| (cl.clone(), h)))
                    .collect()
            })
            .unwrap_or_default();
        let all_old_hashed = self.get(def_id).is_some_and(|e| e.typed.closures.len() == old_closures.len());

        // Single-body incremental typecheck against frozen `Facts` + `World` + `Tcx`, reusing unchanged closure DefIds.
        let (verdict, typed) = if all_old_hashed && !old_closures.is_empty() {
            self.tcx.freeze();
            let _ = self.lang.get_or_init(|| Lang::new(&self.facts));
            let lang = self.lang.get().expect("initialized above");
            let n_defs = self.world.defs.len() as u32;
            self.next_closure_def = self.next_closure_def.max(n_defs);
            let base = Base::of(&self.tcx);
            let before_ents = self.tcx.n_ents();
            let facts = &self.facts;
            let world = &self.world;
            let worker_tcx = self.tcx.clone();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let solver = Solver::new(world, worker_tcx);
                let mut chk = Chk::new(facts, world, solver, lang, vec![&body]);
                chk.run();
                let (mut typed, verdicts) = chk.typed_with_verdicts(false);
                let mut reuse: FxMap<u32, u32> = FxMap::default();
                if typed[0].closures.len() == old_closures.len()
                    && typed[0]
                        .closures
                        .iter()
                        .zip(&old_closures)
                        .all(|(nc, (oc, oh))| closure_matches(oc, *oh, nc, &body, facts))
                {
                    for (nc, (oc, _)) in typed[0].closures.iter().zip(&old_closures) {
                        reuse.insert(nc.def, oc.def);
                    }
                }
                let mut exp = Export::new(&chk.s.tcx, base);
                exp.closure_min = n_defs;
                exp.body(&mut typed[0]);
                let delta = exp.finish();
                (typed.remove(0), verdicts.into_iter().next().unwrap(), delta, reuse)
            }));
            let Ok((mut tb, verdict, delta, reuse)) = res else {
                return Err(RecheckError::NeedFallback("solver panic during incremental recheck".into()));
            };
            if !delta.is_empty() {
                let mut imp = Import::new(&mut self.tcx, base, self.next_closure_def);
                let map = if reuse.is_empty() {
                    imp.chunk(&delta)
                } else {
                    imp.chunk_with_closure_reuse(&delta, &reuse)
                };
                self.next_closure_def = *imp.state().next_closure_mut();
                map.body_at(0, &mut tb);
            }
            if self.tcx.n_ents() > before_ents {
                self.tcx.freeze();
            }
            if self.next_closure_def > n_defs {
                crate::closure::note_closures_used(self.next_closure_def - n_defs);
            }
            tb.body = body;
            self.upsert_entry(def_id, verdict.clone(), tb.clone());
            (verdict, tb)
        } else {
            let out = self.check_dirty_bodies(vec![body]);
            if out.panics > 0 {
                return Err(RecheckError::NeedFallback("solver panic during incremental recheck".into()));
            }
            let delta = out.deltas.into_iter().next().expect("1 dirty body -> 1 delta");
            (delta.verdict, delta.typed)
        };
        match verdict {
            Verdict::Clean => Ok(Arc::new(typed)),
            Verdict::Unsupported(reason) => Err(RecheckError::NeedFallback(reason)),
            Verdict::TypeError(msg) => {
                let mut errs = typed.errors;
                if errs.is_empty() {
                    errs.push(TypeErr { kind: ek::MISMATCH, node: UNSET, msg });
                }
                Err(RecheckError::TypeErrors(errs))
            }
            Verdict::ErrorType(kd) => {
                let mut errs = typed.errors;
                if errs.is_empty() {
                    errs.push(TypeErr { kind: ek::ERROR_TYPE, node: UNSET, msg: format!("error type on {kd}") });
                }
                Err(RecheckError::TypeErrors(errs))
            }
            Verdict::InferLeft(kd) => {
                let mut errs = typed.errors;
                if errs.is_empty() {
                    errs.push(TypeErr {
                        kind: ek::INFER_LEFT,
                        node: UNSET,
                        msg: format!("type annotations needed for {kd}"),
                    });
                }
                Err(RecheckError::TypeErrors(errs))
            }
        }
    }
}
