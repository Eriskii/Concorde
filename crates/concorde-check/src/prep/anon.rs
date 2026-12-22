//! Anonymous consts in item types: array lengths and const generic arguments that the header lowering left as
//! `ERROR(const-expr)` (`[u8; size_of::<Self>()]`, `[u64; TBLSIZE * 2]`, `Simd<u8, { size_of::<T>() / 2 }>`) become
//! `[UNEVAL, def, 0, 3 | node << 2]`, an anonymous const owned by the def whose syntax has the expression at the
//! `ARRAY_LEN` / `CONST_ARG` header node `node`. `prepare_sig_consts` makes each a body `fn() -> usize { expr }` in the
//! def's scope, the checker checks it (`Session::sig_consts`) and lowering evaluates it (`Cx::eval_consts`). A const
//! item written as a bare generic argument (`Lru<T, MAPPINGS_CACHE_SIZE>`; the parser cannot tell it from a type, so
//! the header lowering made it an error type) becomes `[UNEVAL, item, 0, CONST_ITEM]`.
//!
//! The type is rewritten in step with the syntax that wrote it (`Rw::walk`), per component: a fn's inputs with its
//! `PARAM`s' types and its result with its return type, any other def's type with its type node. Defs: fns, fields,
//! type aliases and associated types, consts, statics.

use super::synth::PathRes;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{ABSENT, NS_VALUE, dk, imp, res, slot};
use concorde_syntax::ast as k;
use concorde_ty::consts::{CONST_TAG, ck, err, tk};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World};

/// `concorde_lower::ceval::CONST_ITEM`: the fourth word of an `UNEVAL` const naming a const item.
const CONST_ITEM: u32 = 1;

fn is_expr(tcx: &Tcx, c: u32) -> bool {
    if c == concorde_ty::consts::UNSET {
        return false;
    }
    let id = c & !CONST_TAG;
    id != 0 && (id as usize) <= tcx.pool_len() && tcx.list(id) == [ck::ERROR, err::CONST_EXPR, 0, 0]
}

#[inline]
fn valid_list(tcx: &Tcx, id: u32) -> bool {
    id != 0 && id != concorde_ty::consts::UNSET && (id as usize) <= tcx.pool_len()
}

fn is_type(kind: u16) -> bool {
    (k::TY_PATH..=k::TY_TYPEOF).contains(&kind)
}

#[inline(always)]
fn ty_kids_have_candidate(tcx: &Tcx, kd: u32, a: u32, b: u32, mut check: impl FnMut(u32) -> bool) -> bool {
    match kd {
        tk::ERROR => true,
        tk::TUPLE => valid_list(tcx, a) && tcx.list(a).iter().any(|&c| check(c)),
        tk::ARRAY => check(a) || is_expr(tcx, CONST_TAG | b),
        tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => check(a),
        tk::FN_DEF
        | tk::CLOSURE
        | tk::ADT
        | tk::ALIAS_PROJ
        | tk::ALIAS_OPAQUE
        | tk::ALIAS_INHERENT
        | tk::ALIAS_FREE => valid_list(tcx, b) && tcx.list(b).iter().any(|&c| check(c)),
        tk::FN_PTR => valid_list(tcx, a) && tcx.list(a).get(1..).is_some_and(|s| s.iter().any(|&c| check(c))),
        tk::DYN => {
            if !valid_list(tcx, a) {
                return false;
            }
            let l = tcx.list(a);
            let p = concorde_ty::solve_cpu::tcx::dyn_parts(l);
            l[p.args].iter().any(|&c| check(c)) || l[p.binds].chunks(2).any(|pair| check(pair[1]))
        }
        _ => false,
    }
}

#[inline]
fn is_cand_arg(tcx: &Tcx, x: u32) -> bool {
    if x & CONST_TAG != 0 { is_expr(tcx, x) } else { has_candidate(tcx, x) }
}

#[inline]
fn has_candidate_with_memo(tcx: &Tcx, t: u32, memo: &[u8]) -> bool {
    if let Some(&m) = memo.get(t as usize) {
        m == 2
    } else {
        has_candidate(tcx, t)
    }
}

#[inline]
fn is_cand_arg_memo(tcx: &Tcx, x: u32, memo: &[u8]) -> bool {
    if x & CONST_TAG != 0 { is_expr(tcx, x) } else { has_candidate_with_memo(tcx, x, memo) }
}

/// Whether `t` has a const of the header lowering's `ERROR(const-expr)` or an error type (a candidate for `Rw`),
/// inspected directly without per-node `Vec` allocations.
fn has_candidate(tcx: &Tcx, t: u32) -> bool {
    if t == 0 || t as usize >= tcx.n_ents() {
        return false;
    }
    let [kd, a, b, _] = tcx.ent(t);
    ty_kids_have_candidate(tcx, kd, a, b, |c| is_cand_arg(tcx, c))
}

fn has_candidate_memo(tcx: &Tcx, t: u32, memo: &mut [u8]) -> bool {
    if t == 0 || t as usize >= memo.len() {
        return false;
    }
    let m = memo[t as usize];
    if m != 0 {
        return m == 2;
    }
    // Mark in-progress as false to guard against any unexpected cycle.
    memo[t as usize] = 1;
    let [kd, a, b, _] = tcx.ent(t);
    let hit = ty_kids_have_candidate(tcx, kd, a, b, |c| {
        if c & CONST_TAG != 0 { is_expr(tcx, c) } else { has_candidate_memo(tcx, c, memo) }
    });
    memo[t as usize] = if hit { 2 } else { 1 };
    hit
}

struct Rw<'a, 'b> {
    d: &'a Dump<'b>,
    paths: &'a PathRes<'a>,
    w: &'a World,
    def: u32,
    sites: Vec<(u32, u32)>,
    /// Only lengths that evaluate here are rewritten (an impl header: it has no body for an anonymous const).
    values_only: bool,
    /// The def's identity arguments (a generic fn's), carried by its anonymous consts so that substituting the
    /// signature gives them the caller's arguments (`Foo<{ N > 10 }>` of `test::<12>` is evaluated with `N = 12`);
    /// 0 for none.
    args: u32,
    /// The self types of the impls rewritten so far, `impl -> (before, after)`: `Self` in their items' signatures.
    impl_self: &'a concorde_cpu::FxMap<u32, (u32, u32)>,
    facts: &'a crate::facts::Facts,
    /// Precomputed per-type candidate memo (`1` = no candidate, `2` = has candidate) for `t < memo.len()`.
    memo: &'a [u8],
}

/// Collects token text for `[t0..t1)` with invisible paren groups mapped to `(` / `)`, stripping outer `{ ... }`.
/// When `idents` is provided, also records unique `(text, sym)` identifier pairs seen in the span.
fn span_tokens(d: &Dump<'_>, t0: usize, t1: usize, mut idents: Option<&mut Vec<(String, u32)>>) -> Vec<String> {
    let p = &d.c.parsed;
    let kind = p.lex.kind.as_slice();
    let aux = p.lex.aux.as_slice();
    let mut toks: Vec<String> = Vec::with_capacity(t1 - t0);
    for t in t0..t1 {
        let s = match kind[t] {
            k if k == concorde_lex::TokenKind::OpenParen as u8 => "(".into(),
            k if k == concorde_lex::TokenKind::CloseParen as u8 => ")".into(),
            _ => p.tok_text(t),
        };
        if let Some(ids) = idents.as_deref_mut()
            && kind[t] == concorde_lex::TokenKind::Ident as u8
        {
            let sym = aux[t];
            if !ids.iter().any(|(_, x)| *x == sym) {
                ids.push((s.clone(), sym));
            }
        }
        toks.push(s);
    }
    if toks.len() >= 2 && toks.first().is_some_and(|x| x == "{") && toks.last().is_some_and(|x| x == "}") {
        toks.pop();
        toks.remove(0);
    }
    toks
}

/// The value of an array length or const argument written as an integer expression of literals (`(32 - 1) - 1` from
/// `array_impl_default!`, `{ 4 * 3 }`) and of the sizes and alignments of primitive types (`{ size_of::<u16>() }`,
/// `mem::align_of::<u64>()`), from its tokens.
fn literal_len(d: &Dump<'_>, n: u32) -> Option<u64> {
    let p = &d.c.parsed;
    let (t0, t1) = (p.ast.tok_lo.as_slice()[n as usize] as usize, p.ast.tok_hi.as_slice()[n as usize] as usize);
    if t1 <= t0 || t1 - t0 > 512 {
        return None;
    }
    let toks = span_tokens(d, t0, t1, None);
    let v = concorde_ty::const_expr::eval(&fold_prim_layout(&toks))?;
    u64::try_from(v).ok()
}

/// Size and alignment of a primitive type on all 64-bit 1.0 targets (`aarch64` and `x86_64`; `u128` is 16-aligned).
fn prim_layout(name: &str) -> Option<(u64, u64)> {
    let s = match name {
        "u8" | "i8" | "bool" => 1,
        "u16" | "i16" | "f16" => 2,
        "u32" | "i32" | "f32" | "char" => 4,
        "u64" | "i64" | "f64" | "usize" | "isize" => 8,
        "u128" | "i128" | "f128" => 16,
        _ => return None,
    };
    Some((s, s))
}

/// `toks` with every `size_of::<T>()` and `align_of::<T>()` of a primitive `T` (bare, `mem::`, `core::mem::`,
/// `std::mem::`, or with a leading `::`, and `T` in a group) replaced by its value: zerovec's
/// `impl RawBytesULE<{ size_of::<$unsigned>() }>`, a header that has no body to evaluate an anonymous const in.
fn fold_prim_layout(toks: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        let f = toks[i].as_str();
        if matches!(f, "size_of" | "align_of") {
            let rest: Vec<&str> = toks[i + 1..].iter().take(9).map(|s| s.as_str()).collect();
            let (ty, len) = match rest.as_slice() {
                [":", ":", "<", t, ">", "(", ")", ..] => (*t, 7),
                [":", ":", "<", "(", t, ")", ">", "(", ")", ..] => (*t, 9),
                _ => ("", 0),
            };
            if let Some((size, align)) = prim_layout(ty) {
                // Only fold bare `size_of`/`align_of`, `mem::`, `[::]core::mem::`, or `[::]std::mem::` (never
                // arbitrary user paths like `my_mod::size_of::<u32>()` or method calls `x.size_of::<u32>()`).
                let is_sep = |s: &str| s == ":" || s == ".";
                let n = out.len();
                let tail: Vec<&str> = out[n.saturating_sub(9)..].iter().map(String::as_str).collect();
                let strip = match tail.as_slice() {
                    [.., p, ":", ":", "core" | "std", ":", ":", "mem", ":", ":"]
                        if !is_sep(p) && !p.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') =>
                    {
                        Some(8)
                    }
                    [":", ":", "core" | "std", ":", ":", "mem", ":", ":"] => Some(8),
                    [.., p, "core" | "std", ":", ":", "mem", ":", ":"] if !is_sep(p) => Some(6),
                    ["core" | "std", ":", ":", "mem", ":", ":"] => Some(6),
                    [.., p, "mem", ":", ":"] if !is_sep(p) => Some(3),
                    ["mem", ":", ":"] => Some(3),
                    [.., p] if !is_sep(p) => Some(0),
                    [] => Some(0),
                    _ => None,
                };
                if let Some(k) = strip {
                    out.truncate(n - k);
                    out.push((if f == "size_of" { size } else { align }).to_string());
                    i += 1 + len;
                    continue;
                }
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    out
}

/// Evaluates a token span of integer arithmetic + `size_of`/`align_of` + `T::{MAX,MIN,BITS}` + module-local
/// `dk::CONST` items (recursing up to `depth` 4) via `concorde_ty::const_expr::eval_with`.
fn eval_const_span_in_mod(
    d: &Dump<'_>,
    w: &World,
    tcx: &Tcx,
    module: u32,
    t0: usize,
    t1: usize,
    skip_syms: &[u32],
    depth: u8,
) -> Option<i128> {
    if depth > 4 || t1 <= t0 || t1 - t0 > 512 {
        return None;
    }
    let mut idents: Vec<(String, u32)> = Vec::new();
    let toks = span_tokens(d, t0, t1, Some(&mut idents));
    let folded = fold_prim_layout(&toks);
    let mut resolved: Vec<(String, i128)> = Vec::new();
    if module != u32::MAX {
        for (name, sym) in idents {
            if skip_syms.contains(&sym) {
                continue;
            }
            if let Some(it) = find_const_sym_in_mod(d.r, w, module, sym)
                && let Some(v) = const_item_value_depth(d, w, tcx, it, depth + 1)
            {
                resolved.push((name, v as i128));
            }
        }
    }
    concorde_ty::const_expr::eval_with(&folded, &|name| {
        resolved.iter().find(|(k, _)| k == name).map(|&(_, v)| v)
    })
}

/// The value of const item `it` of an integer type whose initializer is an expression of literals, primitive
/// `MAX`/`MIN`/`BITS`, casts, or module-local const items (`u8::MAX as usize + 1`, `RADIX + 1`), as the bits of its
/// type (`!0` of a `u64` is `u64::MAX`); `None` for a negative value of a signed type and anything else.
fn const_item_value(d: &Dump<'_>, w: &World, tcx: &Tcx, it: u32) -> Option<u64> {
    const_item_value_depth(d, w, tcx, it, 0)
}

fn const_item_value_depth(d: &Dump<'_>, w: &World, tcx: &Tcx, it: u32, depth: u8) -> Option<u64> {
    if depth > 4 {
        return None;
    }
    let t = w.ty_of[it as usize];
    if t == 0 || t as usize >= tcx.n_ents() {
        return None;
    }
    let [kind, width, ..] = tcx.ent(t);
    // Widths 0-5: 8, 16, 32, 64, 128 bits and the pointer's.
    let bits = match (kind, width) {
        (tk::INT | tk::UINT, 0..=3) => 8u32 << width,
        (tk::INT | tk::UINT, 5) => 64,
        _ => return None,
    };
    let node = w.defs[it as usize].node;
    if node == u32::MAX {
        return None;
    }
    let init = d.children(node).into_iter().find(|&c| d.kind(c) == k::CONST_INIT)?;
    let p = &d.c.parsed;
    let (t0, t1) = (p.ast.tok_lo.as_slice()[init as usize] as usize, p.ast.tok_hi.as_slice()[init as usize] as usize);
    let module = d.defs.get(it as usize).map_or(u32::MAX, |def| def.module);
    let v = eval_const_span_in_mod(d, w, tcx, module, t0, t1, &[], depth)?;
    let mask = if bits == 64 { u64::MAX as i128 } else { (1i128 << bits) - 1 };
    match kind {
        tk::UINT if v >= 0 && v <= mask => Some(v as u64),
        tk::UINT if v < 0 && v >= -(mask + 1) => Some((v & mask) as u64),
        tk::INT if v >= 0 && v <= mask >> 1 => Some(v as u64),
        _ => None,
    }
}

/// The value of the const item `it` when its initializer is an integer expression of literals (`pub const OUT_LEN: usize
/// = 32;`).
fn item_value(d: &Dump<'_>, it: u32) -> Option<u64> {
    let node = d.defs.get(it as usize).filter(|def| def.id == it)?.node;
    if node == u32::MAX {
        return None;
    }
    let init = d.children(node).into_iter().last().filter(|&c| !is_type(d.kind(c)))?;
    literal_len(d, init)
}

/// A `usize` value const.
fn usize_value(tcx: &mut Tcx, v: u64) -> u32 {
    CONST_TAG | tcx.intern_list(&[ck::VALUE, concorde_ty::consts::ty::UINT0 + 5, v as u32, (v >> 32) as u32])
}

fn lookup_mod_def(r: &Resolved, cidx: u32, ns: u32, name: u32, ok: impl Fn(u32) -> bool) -> Option<u32> {
    if cidx == u32::MAX {
        return None;
    }
    let sh = r.params.sym_bits;
    let key = ((cidx as u64) << (sh + 2)) | ((ns as u64) << sh) | name as u64;
    let keys = &r.ekey.as_slice()[..r.n(slot::ENTRIES)];
    let vals = r.eval.as_slice();
    let first = keys.partition_point(|&k| k < key);
    (first..keys.len())
        .take_while(|&e| keys[e] == key)
        .map(|e| vals[e])
        .find_map(|rs| {
            (rs != 0 && rs != ABSENT && res::class(rs) == res::DEF && ok(res::payload(rs))).then(|| res::payload(rs))
        })
}

fn find_const_in_mod(r: &Resolved, w: &World, cidx: u32, name: u32) -> Option<u32> {
    lookup_mod_def(r, cidx, NS_VALUE, name, |d| w.kind(d) == dk::CONST)
}

fn eval_const_item(d: &Dump<'_>, w: &World, tcx: &mut Tcx, it: u32, try_item_val: bool) -> u32 {
    let val = if try_item_val { item_value(d, it) } else { None }.or_else(|| const_item_value(d, w, tcx, it));
    match val {
        Some(v) => usize_value(tcx, v),
        None => CONST_TAG | tcx.intern_list(&[ck::UNEVAL, it, 0, CONST_ITEM]),
    }
}

fn last_path_seg(d: &Dump<'_>, n: u32) -> Option<u32> {
    d.children(n).into_iter().rev().find(|&c| d.kind(c) == k::PATH_SEG)
}

fn seg_type_args(d: &Dump<'_>, n: u32) -> Vec<u32> {
    last_path_seg(d, n)
        .map(|s| d.children(s))
        .unwrap_or_default()
        .into_iter()
        .filter(|&c| !matches!(d.kind(c), k::LIFETIME | k::ASSOC_BINDING))
        .collect()
}

fn paren_bound_arg_tys(d: &Dump<'_>, seg: u32) -> Vec<u32> {
    let mut tys: Vec<u32> = d.children(seg).into_iter().filter(|&c| is_type(d.kind(c))).collect();
    if d.flags(seg) & k::F_HAS_RET != 0 && !tys.is_empty() {
        tys.pop();
    }
    tys
}

fn identity_args(facts: &crate::facts::Facts, w: &World, tcx: &mut Tcx, def: u32) -> u32 {
    if w.gen_total[def as usize] > 0 {
        let id = super::synth::identity(facts, w, tcx, def, facts.impl_sym);
        tcx.intern_list(&id)
    } else {
        0
    }
}

fn param_default_of(facts: &crate::facts::Facts, owner: u32, idx: u32) -> Option<u32> {
    facts
        .param_defs
        .get(&owner)?
        .iter()
        .find(|&&d| facts.param_index.get(&d) == Some(&idx))
        .and_then(|d| facts.param_default.get(d).copied())
}

fn find_const_sym_in_mod(r: &Resolved, w: &World, module: u32, name: u32) -> Option<u32> {
    if module == u32::MAX {
        return None;
    }
    if let Some(it) = find_const_in_mod(r, w, module, name) {
        return Some(it);
    }
    let n_imp = r.n(slot::IMPORTS);
    let n_globs = r.n(slot::GLOBS);
    let (imp0, gp_of_imp, gtarget) = (r.imp0.as_slice(), r.gp_of_imp.as_slice(), r.gtarget.as_slice());
    let mut queue = [0u32; 16];
    queue[0] = module;
    let (mut head, mut qlen) = (0usize, 1usize);
    while head < qlen {
        let cur = queue[head];
        head += 1;
        for k in 0..n_imp {
            let a = imp0[k];
            if a[0] & imp::GLOB == 0 || a[0] & imp::PRELUDE != 0 || a[1] != cur {
                continue;
            }
            let gp = gp_of_imp[k] as usize;
            let res0 = if gp < n_globs { gtarget[gp] } else { 0 };
            if res0 == 0 || res0 == ABSENT {
                continue;
            }
            let target = res0 - 1;
            if queue[..qlen].contains(&target) {
                continue;
            }
            if let Some(it) = find_const_in_mod(r, w, target, name) {
                return Some(it);
            }
            if qlen < queue.len() {
                queue[qlen] = target;
                qlen += 1;
            }
        }
    }
    None
}

/// The const item a single-identifier `ARRAY_LEN` / `CONST_ARG` leaf names in `module` (the header resolver has no
/// `Res` for the leaf's tokens): checks `module`'s own entries and explicit `use`s first, then follows glob imports
/// (e.g. `use super::*; impl SecretBuffer<&'static [u8; DEFAULT_SECRET_LENGTH]>` in `twox-hash`).
fn len_item_in_mod(d: &Dump<'_>, w: &World, module: u32, n: u32) -> Option<u32> {
    let p = &d.c.parsed;
    let (t0, t1) = (p.ast.tok_lo.as_slice()[n as usize] as usize, p.ast.tok_hi.as_slice()[n as usize] as usize);
    if t1 != t0 + 1 || p.lex.kind.as_slice()[t0] != concorde_lex::TokenKind::Ident as u8 {
        return None;
    }
    find_const_sym_in_mod(d.r, w, module, p.lex.aux.as_slice()[t0])
}

/// Rewrites `ERROR(const-expr)` const-parameter defaults in `facts.param_default` (e.g.
/// `struct ObjectIdentifier<const MAX_SIZE: usize = DEFAULT_MAX_SIZE>`) to concrete values, `CONST_ITEM`s, or
/// anonymous consts so omitted default arguments resolve cleanly in both headers and bodies.
fn rewrite_param_defaults(
    dump: &Dump<'_>,
    paths: &PathRes<'_>,
    facts: &mut crate::facts::Facts,
    w: &World,
    tcx: &mut Tcx,
    sites: &mut Vec<(u32, u32)>,
) {
    let mut todo: Vec<u32> = facts
        .param_default
        .iter()
        .filter_map(|(&id, &val)| (val & CONST_TAG != 0 && is_expr(tcx, val)).then_some(id))
        .collect();
    if todo.is_empty() {
        return;
    }
    todo.sort_unstable();
    for id in todo {
        let Some(def) = dump.defs.get(id as usize).filter(|d| d.id == id) else { continue };
        if def.kind != dk::CONST_PARAM || def.node == u32::MAX {
            continue;
        }
        let Some(last) = dump.children(def.node).into_iter().rev().find(|&c| dump.kind(c) == k::CONST_ARG) else {
            continue;
        };
        let module = if def.module != u32::MAX {
            def.module
        } else {
            dump.defs.get(def.parent as usize).map_or(u32::MAX, |p| p.module)
        };
        let item = paths
            .get(last)
            .and_then(|rs| (res::class(rs) == res::DEF && w.kind(res::payload(rs)) == dk::CONST).then(|| res::payload(rs)))
            .or_else(|| len_item_in_mod(dump, w, module, last));
        let rewritten = if let Some(v) = literal_len(dump, last) {
            Some(usize_value(tcx, v))
        } else if let Some(it) = item {
            Some(eval_const_item(dump, w, tcx, it, false))
        } else if def.parent != u32::MAX {
            sites.push((def.parent, last));
            Some(CONST_TAG | tcx.intern_list(&[ck::UNEVAL, def.parent, 0, 3 | last << 2]))
        } else {
            None
        };
        if let Some(new_val) = rewritten {
            facts.param_default.insert(id, new_val);
        }
    }
}

/// Evaluates a `typenum`-style binary type-level unsigned integer (`UTerm`, `UInt<U, B0 | B1>`) to its `u64` value.
fn typenum_uint_value(w: &World, facts: &crate::facts::Facts, tcx: &Tcx, t: u32, depth: u32) -> Option<u64> {
    if depth > 64 || t == 0 || t & CONST_TAG != 0 || tcx.kind(t) != tk::ADT {
        return None;
    }
    let e = tcx.ent(t);
    let name = facts.syms.get(w.defs.get(e[1] as usize)?.name as usize)?.as_str();
    match name {
        "UTerm" => Some(0),
        "UInt" => {
            let args = tcx.list(e[2]);
            let (hi, bit_ty) = (*args.first()?, *args.get(1)?);
            if bit_ty & CONST_TAG != 0 || tcx.kind(bit_ty) != tk::ADT {
                return None;
            }
            let bit_name = facts.syms.get(w.defs.get(tcx.ent(bit_ty)[1] as usize)?.name as usize)?.as_str();
            let bit = match bit_name {
                "B0" => 0u64,
                "B1" => 1u64,
                _ => return None,
            };
            typenum_uint_value(w, facts, tcx, hi, depth + 1)?.checked_mul(2)?.checked_add(bit)
        }
        _ => None,
    }
}

impl Rw<'_, '_> {
    /// The const item a bare path node names, if any.
    fn const_item(&self, n: u32) -> Option<u32> {
        let rs = self.paths.get(n)?;
        (res::class(rs) == res::DEF && self.w.kind(res::payload(rs)) == dk::CONST).then(|| res::payload(rs))
    }

    /// The const item an impl header's `ARRAY_LEN` leaf names when its text is one identifier.
    fn len_item(&self, n: u32) -> Option<u32> {
        let module = self.d.defs.get(self.def as usize)?.module;
        len_item_in_mod(self.d, self.w, module, n)
    }

    fn inherent_assoc_const(&self, tcx: &Tcx, ty: u32, sym: u32) -> Option<u32> {
        let simp = concorde_ty::solve_cpu::simp_of(tcx, ty);
        let recs = self.facts.inherent.get(&simp)?;
        let key = concorde_ty::solve_cpu::world::NS_VALUE | (sym & 0x7FFF_FFFF);
        recs.iter().find_map(|&ri| self.w.assoc.get(&(self.w.impls[ri as usize].def, key)).copied())
    }

    /// Resolves a path-shaped `ARRAY_LEN` / `CONST_ARG` in an impl header (`OUT_LEN`, `foo::LEN`,
    /// `sizes::U4::USIZE`).
    fn impl_len_const(&self, tcx: &mut Tcx, n: u32) -> Option<u32> {
        if let Some(it) = self.len_item(n) {
            return Some(eval_const_item(self.d, self.w, tcx, it, true));
        }
        let (p, r) = (&self.d.c.parsed, self.d.r);
        let (t0, t1) = (p.ast.tok_lo.as_slice()[n as usize] as usize, p.ast.tok_hi.as_slice()[n as usize] as usize);
        if t1 <= t0 + 1 {
            return None;
        }
        let kinds = p.lex.kind.as_slice();
        let aux = p.lex.aux.as_slice();
        let is_colon_colon = |pos: usize| {
            pos + 1 < t1
                && kinds[pos] == concorde_lex::TokenKind::Punct as u8
                && aux[pos] == b':' as u32
                && kinds[pos + 1] == concorde_lex::TokenKind::Punct as u8
                && aux[pos + 1] == b':' as u32
        };
        let mut pos = t0;
        let global = if is_colon_colon(pos) {
            pos += 2;
            true
        } else {
            false
        };
        let mut segs: Vec<u32> = Vec::with_capacity(4);
        while pos < t1 {
            if kinds[pos] != concorde_lex::TokenKind::Ident as u8 {
                return None;
            }
            segs.push(aux[pos]);
            pos += 1;
            if pos < t1 {
                if !is_colon_colon(pos) {
                    return None;
                }
                pos += 2;
                if pos >= t1 {
                    return None;
                }
            }
        }
        if segs.len() < 2 {
            return None;
        }
        let find_root_mod = |name: u32| {
            self.d
                .defs
                .iter()
                .find(|d| d.parent == u32::MAX && d.kind == dk::MOD && d.name == name && d.cidx != u32::MAX)
        };
        let def_rec = self.d.defs.get(self.def as usize)?;
        let mut cur_cidx = def_rec.module;
        let mut start = 0usize;
        if !global && segs.len() == 2 && segs[0] == concorde_lex::sym::KW_SELF_UPPER {
            let ty = self.w.ty_of[self.def as usize];
            if ty != 0
                && let Some(item) = self.inherent_assoc_const(tcx, ty, segs[1])
            {
                return Some(eval_const_item(self.d, self.w, tcx, item, false));
            }
            return None;
        }
        if global {
            cur_cidx = find_root_mod(segs[0])?.cidx;
            start = 1;
        } else if segs[0] == concorde_lex::sym::KW_CRATE {
            cur_cidx = self
                .d
                .defs
                .iter()
                .find(|d| d.krate == def_rec.krate && d.parent == u32::MAX && d.kind == dk::MOD && d.cidx != u32::MAX)?
                .cidx;
            start = 1;
        } else if segs[0] == concorde_lex::sym::KW_SELF_LOWER {
            start = 1;
        } else {
            while start + 1 < segs.len() && segs[start] == concorde_lex::sym::KW_SUPER {
                let cur_def = self.d.defs.iter().find(|d| d.cidx == cur_cidx)?;
                cur_cidx = self.d.defs.get(cur_def.parent as usize)?.cidx;
                start += 1;
            }
        }
        for idx in start..segs.len() - 1 {
            let mut found = lookup_mod_def(r, cur_cidx, concorde_resolve::consts::NS_TYPE, segs[idx], |_| true);
            if found.is_none() && idx == 0 && !global {
                found = find_root_mod(segs[0]).map(|d| d.id);
            }
            let d = found?;
            let dk_ = self.w.kind(d);
            if dk_ == dk::MOD {
                cur_cidx = self.d.defs.get(d as usize)?.cidx;
                continue;
            }
            if idx + 2 == segs.len() && matches!(dk_, dk::TY_ALIAS | dk::STRUCT | dk::ENUM) {
                let ty = if dk_ == dk::TY_ALIAS { self.w.ty_of[d as usize] } else { tcx.adt(d, &[]) };
                let last_sym = segs[segs.len() - 1];
                let last_name = self.facts.syms.get(last_sym as usize).map(String::as_str).unwrap_or("");
                if matches!(
                    last_name,
                    "USIZE" | "U8" | "U16" | "U32" | "U64" | "U128" | "ISIZE" | "I8" | "I16" | "I32" | "I64" | "I128"
                ) && let Some(v) = typenum_uint_value(self.w, self.facts, tcx, ty, 0)
                {
                    return Some(usize_value(tcx, v));
                }
                if let Some(item) = self.inherent_assoc_const(tcx, ty, last_sym)
                    && let Some(v) = const_item_value(self.d, self.w, tcx, item)
                {
                    return Some(usize_value(tcx, v));
                }
            }
            return None;
        }
        let it = find_const_in_mod(r, self.w, cur_cidx, *segs.last()?)?;
        Some(eval_const_item(self.d, self.w, tcx, it, true))
    }

    /// Generic arguments carried by an anonymous const `[ck::UNEVAL, def, args, 3 | n << 2]`: omits unmentioned type
    /// parameters (returning `0` for a closed const expression, or replacing unmentioned type parameters with `()`),
    /// preventing self-referential occurs-check cycles when e.g. `fn new<F>(f: F) where F: FnOnce(&mut [u8; MAX + 1])`
    /// instantiates `F` with a closure whose parameter type mentions the const.
    fn const_args_for(&self, tcx: &mut Tcx, n: u32) -> u32 {
        if self.args == 0 {
            return 0;
        }
        let p = &self.d.c.parsed;
        let (t0, t1) = (p.ast.tok_lo.as_slice()[n as usize] as usize, p.ast.tok_hi.as_slice()[n as usize] as usize);
        let kinds = p.lex.kind.as_slice();
        let aux = p.lex.aux.as_slice();
        let mut idents: Vec<u32> = Vec::new();
        for t in t0..t1 {
            if kinds[t] == concorde_lex::TokenKind::Ident as u8 {
                let sym = aux[t];
                if sym == concorde_lex::sym::KW_SELF_UPPER {
                    return self.args;
                }
                if !idents.contains(&sym) {
                    idents.push(sym);
                }
            }
        }
        if idents.is_empty() {
            return 0;
        }
        let orig = tcx.list(self.args).to_vec();
        let mut mentioned = vec![false; orig.len()];
        let mut any_mentioned = false;
        let mut cur = self.def;
        for _ in 0..4 {
            if cur == u32::MAX {
                break;
            }
            if let Some(pds) = self.facts.param_defs.get(&cur) {
                for &pd in pds {
                    if let Some(&idx) = self.facts.param_index.get(&pd)
                        && (idx as usize) < orig.len()
                        && idents.contains(&self.w.defs[pd as usize].name)
                    {
                        mentioned[idx as usize] = true;
                        any_mentioned = true;
                    }
                }
            }
            cur = self.w.generics_parent(cur);
        }
        if !any_mentioned {
            return 0;
        }
        if mentioned.iter().all(|&m| m) {
            return self.args;
        }
        let filtered: Vec<u32> = orig
            .into_iter()
            .enumerate()
            .map(|(i, a)| if mentioned[i] || a & CONST_TAG != 0 { a } else { concorde_ty::consts::ty::UNIT })
            .collect();
        tcx.intern_list(&filtered)
    }

    /// Evaluates a closed `ARRAY_LEN` expression involving module-local `dk::CONST` items (e.g. `[u32; RADIX + 1]`
    /// where `const RADIX: usize = u8::MAX as usize + 1`), skipping any identifier shadowed by an in-scope const param.
    fn mod_array_len(&self, tcx: &Tcx, n: u32) -> Option<u64> {
        let module = self.d.defs.get(self.def as usize)?.module;
        if module == u32::MAX {
            return None;
        }
        let mut skip_syms: Vec<u32> = Vec::new();
        let mut cur = self.def;
        for _ in 0..4 {
            if cur == u32::MAX {
                break;
            }
            if let Some(pds) = self.facts.param_defs.get(&cur) {
                for &pd in pds {
                    if self.w.kind(pd) == dk::CONST_PARAM {
                        skip_syms.push(self.w.defs[pd as usize].name);
                    }
                }
            }
            cur = self.w.generics_parent(cur);
        }
        let p = &self.d.c.parsed;
        let (t0, t1) = (p.ast.tok_lo.as_slice()[n as usize] as usize, p.ast.tok_hi.as_slice()[n as usize] as usize);
        let v = eval_const_span_in_mod(self.d, self.w, tcx, module, t0, t1, &skip_syms, 0)?;
        u64::try_from(v).ok()
    }

    /// The replacement of the kid `c` (a const, or an error type in a const's place) written by node `n`.
    fn leaf(&mut self, tcx: &mut Tcx, c: u32, n: u32) -> Option<u32> {
        // In an impl's header the value itself where its tokens give it (`const L: usize = 4`): selection compares
        // the impls' const arguments (`impl Print<L> for Deep` and `impl Print<DEPTH> for Deep` are two impls), and
        // matches an unevaluated one with anything.
        let item = |s: &Self, tcx: &mut Tcx| {
            let it = s.const_item(n)?;
            if s.values_only
                && let Some(v) = const_item_value(s.d, s.w, tcx, it)
            {
                return Some(usize_value(tcx, v));
            }
            Some(CONST_TAG | tcx.intern_list(&[ck::UNEVAL, it, 0, CONST_ITEM]))
        };
        if c & CONST_TAG == 0 {
            return (tcx.kind(c) == tk::ERROR && self.d.kind(n) == k::TY_PATH).then(|| item(self, tcx)).flatten();
        }
        if !is_expr(tcx, c) {
            return None;
        }
        match self.d.kind(n) {
            k::TY_PATH => item(self, tcx),
            k::ARRAY_LEN | k::CONST_ARG => {
                if let Some(v) = literal_len(self.d, n) {
                    return Some(usize_value(tcx, v));
                }
                if self.d.kind(n) == k::ARRAY_LEN
                    && let Some(v) = self.mod_array_len(tcx, n)
                {
                    return Some(usize_value(tcx, v));
                }
                if (self.values_only || self.d.kind(n) == k::ARRAY_LEN)
                    && let Some(v) = self.impl_len_const(tcx, n)
                {
                    return Some(v);
                }
                if self.values_only {
                    return None;
                }
                let args = self.const_args_for(tcx, n);
                self.sites.push((self.def, n));
                Some(CONST_TAG | tcx.intern_list(&[ck::UNEVAL, self.def, args, 3 | n << 2]))
            }
            _ => None,
        }
    }

    /// `<P>::Name` (a qualified path without a trait, `P` a type parameter or `Self`: zerovec's `type ULE =
    /// Tuple2ULE<<A>::ULE, <B>::ULE>`), which the header lowering leaves an error type: the projection `<P as
    /// Tr>::Name` of the bound of `P` whose trait (or a supertrait) has the associated type, as for `P::Name`.
    fn qself_shorthand(&self, tcx: &mut Tcx, n: u32) -> Option<u32> {
        let d = self.d;
        if d.kind(n) != k::TY_PATH || d.flags(n) & k::F_QSELF == 0 || d.payload(n) != 0 {
            return None;
        }
        let kids = d.children(n);
        let (&q, segs) = kids.split_first()?;
        let [seg] = segs else { return None };
        if d.kind(*seg) != k::PATH_SEG || !d.children(*seg).is_empty() || d.kind(q) != k::TY_PATH {
            return None;
        }
        let rs = self.paths.get(q)?;
        let base = match res::class(rs) {
            res::SELF_TY_PARAM => concorde_ty::consts::ty::SELF_PARAM,
            res::DEF if self.w.kind(res::payload(rs)) == dk::TY_PARAM => {
                let p = res::payload(rs);
                tcx.mk(tk::PARAM, *self.facts.param_index.get(&p)?, self.w.defs[p as usize].name)
            }
            _ => return None,
        };
        let name = d.payload(*seg);
        let mut owners = vec![];
        let mut o = self.def;
        while o != u32::MAX && owners.len() < 6 {
            owners.push(o);
            o = self.w.generics_parent(o);
        }
        let mut cands: Vec<(u32, Vec<u32>)> = vec![];
        for &o in &owners {
            if self.w.kind(o) == dk::TRAIT && base == concorde_ty::consts::ty::SELF_PARAM {
                let mut a: Vec<u32> = (0..self.w.gen_total[o as usize]).map(|i| tcx.mk(tk::PARAM, i, 0)).collect();
                if let Some(s) = a.first_mut() {
                    *s = base;
                }
                cands.push((o, a));
            }
            for pr in self.w.preds_of(o) {
                if pr.kind == concorde_ty::consts::pk::TRAIT && pr.a != 0 && !pr.neg {
                    let l = tcx.list(pr.a).to_vec();
                    if l.first() == Some(&base) {
                        cands.push((pr.b, l));
                    }
                }
            }
        }
        // The first bound whose trait or a supertrait has the item (rustc reports two as ambiguous).
        for (tr, a) in cands {
            if let Some((item, targs)) = trait_item(self.w, tcx, tr, &a, name, 0) {
                return Some(tcx.alias(item, &targs));
            }
        }
        None
    }

    fn walk_kid(&mut self, tcx: &mut Tcx, c: u32, m: u32) -> u32 {
        match self.leaf(tcx, c, m) {
            Some(x) => x,
            None if c & CONST_TAG == 0 => self.walk(tcx, c, m),
            None => c,
        }
    }

    fn walk(&mut self, tcx: &mut Tcx, t: u32, n: u32) -> u32 {
        if t == 0 || t & CONST_TAG != 0 || t as usize >= tcx.n_ents() {
            return t;
        }
        if self.memo.get(t as usize) == Some(&1) {
            return t;
        }
        let d = self.d;
        let mut n = n;
        while d.kind(n) == k::TY_PAREN {
            let Some(c) = d.children(n).into_iter().next() else { break };
            n = c;
        }
        if tcx.kind(t) == tk::ERROR
            && let Some(p) = self.qself_shorthand(tcx, n)
        {
            return p;
        }
        if d.kind(n) == k::TY_PATH
            && let Some(rs) = self.paths.get(n)
        {
            match res::class(rs) {
                res::SELF_TY_ALIAS => {
                    if let Some(&(old, new)) = self.impl_self.get(&res::payload(rs))
                        && old == t
                    {
                        return new;
                    }
                }
                res::DEF if self.w.kind(res::payload(rs)) == dk::TY_ALIAS => {
                    let alias = res::payload(rs);
                    let at = self.w.ty_of[alias as usize];
                    if at != 0 && !has_candidate_with_memo(tcx, at, self.memo) {
                        let ng = self.w.gen_total[alias as usize] as usize;
                        if ng == 0 {
                            if at != t {
                                return at;
                            }
                        } else if let Some(sub) = self.subst_alias_node(tcx, alias, at, n, ng)
                            && sub != t
                            && !has_candidate_with_memo(tcx, sub, self.memo)
                        {
                            return sub;
                        }
                    }
                }
                _ => {}
            }
        }
        let syn: Vec<u32> = match (tcx.kind(t), d.kind(n)) {
            (tk::ARRAY, k::TY_ARRAY)
            | (tk::TUPLE, k::TY_TUPLE)
            | (tk::SLICE, k::TY_SLICE)
            | (tk::PTR_CONST | tk::PTR_MUT, k::TY_PTR) => d.children(n),
            (tk::REF | tk::REF_MUT, k::TY_REF) => {
                d.children(n).into_iter().filter(|&c| d.kind(c) != k::LIFETIME).collect()
            }
            (tk::ADT | tk::ALIAS_FREE, k::TY_PATH) => seg_type_args(d, n),
            (tk::ALIAS_PROJ, k::TY_PATH) if d.flags(n) & k::F_QSELF != 0 => {
                let kids = d.children(n);
                let Some((&qself, rest)) = kids.split_first() else { return t };
                let segs: Vec<u32> = rest.iter().copied().filter(|&c| d.kind(c) == k::PATH_SEG).collect();
                let mut syn = vec![qself];
                let n_trait = d.payload(n) as usize;
                let push_seg = |seg: u32, syn: &mut Vec<u32>| {
                    for c in d.children(seg) {
                        if !matches!(d.kind(c), k::LIFETIME | k::ASSOC_BINDING) {
                            syn.push(c);
                        }
                    }
                };
                if n_trait > 0 && let Some(&tseg) = segs.get(n_trait - 1) {
                    push_seg(tseg, &mut syn);
                }
                if let Some(&aseg) = segs.last()
                    && (n_trait == 0 || segs.len() > n_trait)
                {
                    push_seg(aseg, &mut syn);
                }
                syn
            }
            (tk::DYN, k::TY_DYN) => {
                let l = tcx.list(tcx.ent(t)[1]).to_vec();
                let parts = concorde_ty::solve_cpu::tcx::dyn_parts(&l);
                let bound = d.children(n).into_iter().find(|&c| d.kind(c) == k::TRAIT_BOUND);
                let written = bound.and_then(|b| last_path_seg(d, b)).map(|s| d.children(s)).unwrap_or_default();
                let mut syn: Vec<u32> =
                    written.iter().copied().filter(|&c| !matches!(d.kind(c), k::LIFETIME | k::ASSOC_BINDING)).collect();
                if syn.len() != parts.args.len() {
                    return t;
                }
                for pair in l[parts.binds].chunks(2) {
                    let name = self.w.defs.get(pair[0] as usize).map_or(u32::MAX, |x| x.name);
                    let ab = written.iter().copied().find(|&c| d.kind(c) == k::ASSOC_BINDING && d.payload(c) == name);
                    syn.push(ab.and_then(|ab| d.children(ab).into_iter().last()).unwrap_or(u32::MAX));
                }
                syn
            }
            _ => return t,
        };
        let mut kids = vec![];
        tcx.kids(t, &mut kids);
        let mut new = kids.clone();
        for (i, &c) in kids.iter().enumerate() {
            if let Some(&m) = syn.get(i) {
                if m != u32::MAX {
                    new[i] = self.walk_kid(tcx, c, m);
                }
            } else if tcx.kind(t) == tk::ADT
                && c & CONST_TAG != 0
                && is_expr(tcx, c)
                && let Some(dt) = param_default_of(self.facts, tcx.ent(t)[1], i as u32)
                && dt & CONST_TAG != 0
                && !is_expr(tcx, dt)
            {
                new[i] = tcx.subst(dt, &new[..i]);
            }
        }
        if new == kids { t } else { tcx.rebuild(t, &new) }
    }

    fn subst_alias_node(&mut self, tcx: &mut Tcx, alias: u32, at: u32, n: u32, ng: usize) -> Option<u32> {
        let written = seg_type_args(self.d, n);
        if written.len() > ng {
            return None;
        }
        let mut explicit = Vec::with_capacity(written.len());
        for m in written {
            let c = self.d.out_of(m)?;
            explicit.push(self.walk_kid(tcx, c, m));
        }
        subst_alias(tcx, self.facts, alias, at, ng, &explicit)
    }

    fn walk_trait_args(&mut self, tcx: &mut Tcx, args: &[u32], n: u32) -> Vec<u32> {
        let syn = seg_type_args(self.d, n);
        let mut new = args.to_vec();
        for (i, &c) in args.iter().enumerate().skip(1) {
            let Some(&m) = syn.get(i - 1) else { break };
            new[i] = self.walk_kid(tcx, c, m);
        }
        new
    }

    fn walk_paren_trait_args(&mut self, tcx: &mut Tcx, args: &[u32], b: u32) -> Vec<u32> {
        let mut new = args.to_vec();
        let Some(&tup) = args.get(1) else { return new };
        let Some(seg) = last_path_seg(self.d, b) else { return new };
        let tys = paren_bound_arg_tys(self.d, seg);
        if tup & CONST_TAG == 0 && tcx.kind(tup) == tk::TUPLE {
            let elems = tcx.list(tcx.ent(tup)[1]).to_vec();
            if elems.len() == tys.len() {
                let mut ne = elems.clone();
                for (j, (&e, &m)) in elems.iter().zip(tys.iter()).enumerate() {
                    ne[j] = self.walk_kid(tcx, e, m);
                }
                if ne != elems {
                    new[1] = tcx.tuple(&ne);
                }
            }
        }
        new
    }

    fn walk_bound_args(&mut self, tcx: &mut Tcx, args: &[u32], b: u32, ws: Option<u32>) -> Vec<u32> {
        let mut out = if is_paren_bound(self.d, b) {
            self.walk_paren_trait_args(tcx, args, b)
        } else {
            self.walk_trait_args(tcx, args, b)
        };
        if let Some(ws_node) = ws
            && !out.is_empty()
            && is_cand_arg(tcx, out[0])
        {
            out[0] = self.walk_kid(tcx, out[0], ws_node);
        }
        out
    }
}

/// Completes omitted default parameters of `alias` (`ng` total) after `explicit` and substitutes into `at`.
fn subst_alias(
    tcx: &mut Tcx,
    facts: &crate::facts::Facts,
    alias: u32,
    at: u32,
    ng: usize,
    explicit: &[u32],
) -> Option<u32> {
    if explicit.len() > ng {
        return None;
    }
    let mut args = Vec::with_capacity(ng);
    args.extend_from_slice(explicit);
    for i in explicit.len()..ng {
        let dt = param_default_of(facts, alias, i as u32)?;
        if is_cand_arg(tcx, dt) {
            return None;
        }
        args.push(tcx.subst(dt, &args));
    }
    Some(tcx.subst(at, &args))
}

/// The associated type `name` of trait `tr` (arguments `targs`) or of one of its supertraits: the item and its trait's
/// arguments.
fn trait_item(w: &World, tcx: &mut Tcx, tr: u32, targs: &[u32], name: u32, depth: u32) -> Option<(u32, Vec<u32>)> {
    use concorde_ty::solve_cpu::world::NS_TYPE;
    if let Some(&i) = w.assoc.get(&(tr, NS_TYPE | (name & 0x7FFF_FFFF))) {
        return Some((i, targs.to_vec()));
    }
    if depth > 6 {
        return None;
    }
    for pr in w.preds_of(tr) {
        if pr.kind == concorde_ty::consts::pk::TRAIT && pr.tags & concorde_ty::consts::pk::TAG_SUPER != 0 && pr.a != 0 {
            let el = tcx.list(pr.a).to_vec();
            let sa = tcx.subst_all(&el, targs);
            if let Some(x) = trait_item(w, tcx, pr.b, &sa, name, depth + 1) {
                return Some(x);
            }
        }
    }
    None
}

/// The trait path of an impl's syntax (its type child before the self type), if it implements a trait.
fn impl_trait_path(d: &Dump<'_>, node: u32) -> Option<u32> {
    let tys: Vec<u32> = d.children(node).into_iter().filter(|&c| is_type(d.kind(c))).collect();
    (tys.len() >= 2).then(|| tys[tys.len() - 2])
}

/// The components of a def's type and their syntax: `(type, type node)`.
fn components(d: &Dump<'_>, tcx: &Tcx, kind: u32, node: u32, t: u32) -> Vec<(u32, Option<u32>)> {
    let kids = d.children(node);
    if matches!(kind, dk::FN | dk::ASSOC_FN) {
        let ins = tcx.list(tcx.ent(t)[1]).to_vec();
        let (ins, ret) = (&ins[1..ins.len() - 1], ins[ins.len() - 1]);
        let mut v = vec![];
        let params = kids.iter().copied().find(|&c| d.kind(c) == k::PARAMS);
        let ps: Vec<u32> = params.map(|p| d.children(p)).unwrap_or_default();
        for (i, &it) in ins.iter().enumerate() {
            let tn = ps.get(i).and_then(|&p| d.children(p).into_iter().rev().find(|&c| is_type(d.kind(c))));
            v.push((it, tn));
        }
        v.push((ret, kids.iter().copied().find(|&c| is_type(d.kind(c)))));
        return v;
    }
    // An impl's type is its self type, its last type child (after the trait's path).
    if kind == dk::IMPL {
        return vec![(t, kids.iter().copied().rev().find(|&c| is_type(d.kind(c))))];
    }
    // Tuple struct / tuple variant fields have the type node directly as `def.node`.
    if is_type(d.kind(node)) {
        return vec![(t, Some(node))];
    }
    vec![(t, kids.iter().copied().find(|&c| is_type(d.kind(c))))]
}

/// Enum discriminants given by a non-literal expression (`Bar = { let x = 1; 3 }`): scans only the arena and tokens
/// in `dump`, so it runs on a beside thread while `SWorld::build` runs.
pub(super) fn discriminant_sites(dump: &Dump<'_>) -> Vec<(u32, u32)> {
    let p = &dump.c.parsed;
    let (head, size, tok_lo, tok_hi) = (
        p.ast.head.as_slice(),
        p.ast.size.as_slice(),
        p.ast.tok_lo.as_slice(),
        p.ast.tok_hi.as_slice(),
    );
    let mut sites = Vec::new();
    let mut toks = Vec::new();
    for def in dump.defs.iter().filter(|d| d.kind == dk::VARIANT && d.node != u32::MAX) {
        let node = def.node as usize;
        let end = node + size[node].max(1) as usize;
        let mut c = node + 1;
        while c < end {
            if k::kind_of(head[c]) == k::DISCR {
                let (t0, t1) = (tok_lo[c] as usize, tok_hi[c] as usize);
                toks.clear();
                toks.extend((t0..t1).map(|t| p.tok_text(t)));
                if concorde_ty::const_expr::eval(&toks).is_none() {
                    sites.push((def.id, c as u32));
                }
            }
            c += size[c].max(1) as usize;
        }
    }
    sites
}

/// Rewrites the types of every def with such a const (module docs), taking pre-scanned [`discriminant_sites`]
/// (built beside `SWorld::build`); returns the `(def, node)` sites.
pub(super) fn anon_consts(
    dump: &Dump<'_>,
    r: &Resolved,
    facts: &mut crate::facts::Facts,
    w: &mut World,
    tcx: &mut Tcx,
    discr_sites: &[(u32, u32)],
    threads: usize,
) -> Vec<(u32, u32)> {
    let n_paths = r.n(concorde_resolve::consts::slot::PATHS);
    let paths = PathRes { nodes: &r.pnode.as_slice()[..n_paths], res: &r.pres.as_slice()[..n_paths] };
    let mut sites = vec![];
    rewrite_param_defaults(dump, &paths, facts, w, tcx, &mut sites);
    let facts: &crate::facts::Facts = facts;
    let kinds =
        [dk::FIELD, dk::FN, dk::ASSOC_FN, dk::TY_ALIAS, dk::ASSOC_TY, dk::CONST, dk::ASSOC_CONST, dk::STATIC, dk::IMPL];
    let sp = concorde_cpu::trace::span("anon consts: candidates");
    let n_ents = tcx.n_ents();
    let mut cand_memo = vec![0u8; n_ents];
    for t in 1..n_ents {
        if cand_memo[t] != 0 {
            continue;
        }
        let [kd, a, b, _] = tcx.ent(t as u32);
        let hit = ty_kids_have_candidate(tcx, kd, a, b, |c| {
            if c & CONST_TAG != 0 {
                is_expr(tcx, c)
            } else if (c as usize) < t {
                cand_memo[c as usize] == 2
            } else {
                has_candidate_memo(tcx, c, &mut cand_memo)
            }
        });
        cand_memo[t] = if hit { 2 } else { 1 };
    }
    let memo = cand_memo.as_slice();
    let tcx_ref: &Tcx = &*tcx;
    let ty_of = w.ty_of.as_slice();
    let impls_slice = w.impls.as_slice();
    let defs_slice = dump.defs.as_slice();
    let pred_first = w.pred_first.as_slice();
    let pred_count = w.pred_count.as_slice();
    let preds = w.preds.as_slice();
    let scan_impls = || {
        let mut tref_recs: concorde_cpu::FxMap<u32, Vec<usize>> = concorde_cpu::FxMap::default();
        let mut self_recs: concorde_cpu::FxMap<u32, Vec<usize>> = concorde_cpu::FxMap::default();
        for (ri, r) in impls_slice.iter().enumerate() {
            if r.def != u32::MAX {
                let st = ty_of.get(r.def as usize).copied().unwrap_or(0);
                if st != 0 && memo.get(st as usize) == Some(&2) {
                    self_recs.entry(r.def).or_default().push(ri);
                }
            }
            if r.tref != 0
                && r.tref != u32::MAX
                && tcx_ref.list(r.tref).iter().skip(1).any(|&a| {
                    if a & CONST_TAG != 0 { is_expr(tcx_ref, a) } else { memo.get(a as usize) == Some(&2) }
                })
            {
                tref_recs.entry(r.def).or_default().push(ri);
            }
        }
        (tref_recs, self_recs)
    };
    #[allow(clippy::too_many_arguments)]
    fn filter_defs<'a>(
        slice: &'a [concorde_resolve::output::Def],
        kinds: &[u32; 9],
        ty_of: &[u32],
        pred_first: &[u32],
        pred_count: &[u32],
        preds: &[concorde_ty::solve_cpu::world::Pred],
        tcx_ref: &Tcx,
        memo: &[u8],
    ) -> (Vec<&'a concorde_resolve::output::Def>, Vec<&'a concorde_resolve::output::Def>) {
        let mut cands = Vec::new();
        let mut pred_cands = Vec::new();
        for def in slice {
            if def.node == u32::MAX {
                continue;
            }
            let id = def.id as usize;
            if kinds.contains(&def.kind) && id < ty_of.len() {
                let t = ty_of[id];
                if t != 0
                    && (t as usize) < tcx_ref.n_ents()
                    && (!matches!(def.kind, dk::FN | dk::ASSOC_FN) || tcx_ref.kind(t) == tk::FN_PTR)
                    && memo.get(t as usize) == Some(&2)
                {
                    cands.push(def);
                }
            }
            if id < pred_count.len() && id < pred_first.len() {
                let n = pred_count[id] as usize;
                let first = pred_first[id] as usize;
                if n > 0 && first.saturating_add(n) <= preds.len() {
                    let any = (first..first + n).any(|i| {
                        let p = preds[i];
                        match p.kind {
                            concorde_ty::consts::pk::TRAIT if valid_list(tcx_ref, p.a) => {
                                tcx_ref.list(p.a).iter().any(|&x| is_cand_arg_memo(tcx_ref, x, memo))
                            }
                            concorde_ty::consts::pk::PROJ => {
                                is_cand_arg_memo(tcx_ref, p.a, memo) || is_cand_arg_memo(tcx_ref, p.b, memo)
                            }
                            _ => false,
                        }
                    });
                    if any {
                        pred_cands.push(def);
                    }
                }
            }
        }
        (cands, pred_cands)
    }
    let ((tref_recs, self_recs), (mut cands, pred_cands)) = if threads > 1 && defs_slice.len() >= 32_768 {
        let parts = threads.min(8);
        let per = defs_slice.len().div_ceil(parts);
        let kinds_ref = &kinds;
        std::thread::scope(|sc| {
            let th_impls = sc.spawn(scan_impls);
            let mut it = defs_slice.chunks(per);
            let first = it.next().unwrap();
            let hs: Vec<_> = it
                .map(|ch| {
                    sc.spawn(move || {
                        filter_defs(ch, kinds_ref, ty_of, pred_first, pred_count, preds, tcx_ref, memo)
                    })
                })
                .collect();
            let (mut cands, mut pred_cands) =
                filter_defs(first, kinds_ref, ty_of, pred_first, pred_count, preds, tcx_ref, memo);
            for h in hs {
                let (c, pc) = h.join().expect("anon cands chunk");
                cands.extend(c);
                pred_cands.extend(pc);
            }
            let impl_maps = th_impls.join().expect("anon impl_maps");
            (impl_maps, (cands, pred_cands))
        })
    } else {
        (scan_impls(), filter_defs(defs_slice, &kinds, ty_of, pred_first, pred_count, preds, tcx_ref, memo))
    };
    if !tref_recs.is_empty() {
        let mut extra_impls: Vec<&concorde_resolve::output::Def> = Vec::new();
        for &id in tref_recs.keys() {
            let def = defs_slice
                .get(id as usize)
                .filter(|d| d.id == id)
                .or_else(|| defs_slice.iter().find(|d| d.id == id));
            if let Some(def) = def
                && def.kind == dk::IMPL
                && def.node != u32::MAX
            {
                let t = ty_of[def.id as usize];
                if t == 0 || memo.get(t as usize) != Some(&2) {
                    extra_impls.push(def);
                }
            }
        }
        if !extra_impls.is_empty() {
            cands.extend(extra_impls);
        }
    }
    drop(sp);
    let sp = concorde_cpu::trace::span("anon consts: rewrite");
    // Impl records whose trait ref was rewritten: (record, new trait ref).
    let mut trefs: Vec<(usize, u32)> = vec![];
    // Type aliases first (an alias naming another one is rewritten in a later round, at most four deep): a field or
    // signature that names one takes its rewritten type (`Rw::walk`).
    let aliases: Vec<&concorde_resolve::output::Def> =
        cands.iter().copied().filter(|d| d.kind == dk::TY_ALIAS).collect();
    // Then impls in def order, whose rewritten self types their items' `Self` takes.
    let mut impl_cands: Vec<&concorde_resolve::output::Def> =
        cands.iter().copied().filter(|d| d.kind == dk::IMPL).collect();
    impl_cands.sort_unstable_by_key(|d| d.id);
    let mut impl_self = concorde_cpu::FxMap::default();
    let rewrite_one = |def: &concorde_resolve::output::Def,
                           w: &mut World,
                           tcx: &mut Tcx,
                           impl_self: &mut concorde_cpu::FxMap<u32, (u32, u32)>,
                           sites: &mut Vec<(u32, u32)>,
                           trefs: &mut Vec<(usize, u32)>|
     -> bool {
        let t = w.ty_of[def.id as usize];
        let fnlike = matches!(def.kind, dk::FN | dk::ASSOC_FN);
        let comps = components(dump, tcx, def.kind, def.node, t);
        // A generic fn's own parameters; a field's are its ADT's (its type is substituted with the ADT's arguments).
        let generics = match def.kind {
            dk::FN | dk::ASSOC_FN => Some(def.id),
            dk::FIELD => {
                let mut o = w.parent(def.id);
                if w.kind(o) == dk::VARIANT {
                    o = w.parent(o);
                }
                Some(o)
            }
            _ => None,
        };
        let args = generics.map_or(0, |g| identity_args(facts, w, tcx, g));
        let values_only = def.kind == dk::IMPL;
        let mut rw = Rw {
            d: dump,
            paths: &paths,
            w,
            def: def.id,
            sites: vec![],
            values_only,
            args,
            impl_self,
            facts,
            memo,
        };
        // `self`, `&self`, `&mut self` of an item of a rewritten impl (no type node to walk).
        let self_ty = (def.kind == dk::ASSOC_FN).then(|| impl_self.get(&w.parent(def.id)).copied()).flatten();
        let mut new_parts = vec![];
        for (ct, node) in comps {
            new_parts.push(match (node, self_ty) {
                (Some(n), _) => rw.walk(tcx, ct, n),
                (None, Some((old, new))) if ct == old => new,
                (None, Some((old, new))) if matches!(tcx.kind(ct), tk::REF | tk::REF_MUT) && tcx.ent(ct)[1] == old => {
                    let mut kids = vec![];
                    tcx.kids(ct, &mut kids);
                    let kids: Vec<u32> = kids.into_iter().map(|c| if c == old { new } else { c }).collect();
                    tcx.rebuild(ct, &kids)
                }
                _ => ct,
            });
        }
        // An impl's trait arguments (`impl Print<L> for Printer` with `const L: usize = 4`: the const item).
        if def.kind == dk::IMPL
            && let Some(tp) = impl_trait_path(dump, def.node)
        {
            for &ri in tref_recs.get(&def.id).map(|v| &v[..]).unwrap_or_default() {
                let l = tcx.list(rw.w.impls[ri].tref).to_vec();
                let nl = rw.walk_trait_args(tcx, &l, tp);
                if nl != l {
                    trefs.push((ri, tcx.intern_list(&nl)));
                }
            }
        }
        sites.append(&mut rw.sites);
        for (ri, l) in trefs.drain(..) {
            let rec = &mut w.impls[ri];
            rec.tref = l;
            if tcx.list(l).iter().all(|&x| !is_cand_arg_memo(tcx, x, memo)) {
                rec.flags &= !concorde_ty::index::iflag::ERROR;
            }
        }
        // A fn pointer type's kids are its inputs and its result (`Tcx::kids`).
        let nt = if fnlike { tcx.rebuild(t, &new_parts) } else { new_parts[0] };
        if nt != t {
            w.ty_of[def.id as usize] = nt;
            // An impl's self type is also its record's, and the first argument of its trait ref.
            if def.kind == dk::IMPL {
                impl_self.insert(def.id, (t, nt));
                let update_rec = |rec: &mut concorde_ty::solve_cpu::world::ImplRec, tcx: &mut Tcx| {
                    if rec.self_ty == t {
                        rec.self_ty = nt;
                    }
                    if rec.tref != 0 && rec.tref != u32::MAX {
                        if tcx.list(rec.tref).first() == Some(&t) {
                            let mut l = tcx.list(rec.tref).to_vec();
                            l[0] = nt;
                            rec.tref = tcx.intern_list(&l);
                        }
                        if tcx.list(rec.tref).iter().all(|&x| !is_cand_arg_memo(tcx, x, memo)) {
                            rec.flags &= !concorde_ty::index::iflag::ERROR;
                        }
                    } else if !has_candidate_with_memo(tcx, nt, memo) {
                        rec.flags &= !concorde_ty::index::iflag::ERROR;
                    }
                };
                if let Some(ris) = self_recs.get(&def.id) {
                    for &ri in ris {
                        update_rec(&mut w.impls[ri], tcx);
                    }
                } else {
                    for rec in w.impls.iter_mut().filter(|r| r.def == def.id) {
                        update_rec(rec, tcx);
                    }
                }
            }
            return true;
        }
        false
    };
    for _ in 0..4 {
        let mut changed = false;
        for &def in &aliases {
            if !has_candidate_with_memo(tcx, w.ty_of[def.id as usize], memo) {
                continue;
            }
            if rewrite_one(def, w, tcx, &mut impl_self, &mut sites, &mut trefs) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for &def in &impl_cands {
        rewrite_one(def, w, tcx, &mut impl_self, &mut sites, &mut trefs);
    }
    for &def in cands.iter().filter(|d| !matches!(d.kind, dk::TY_ALIAS | dk::IMPL)) {
        rewrite_one(def, w, tcx, &mut impl_self, &mut sites, &mut trefs);
    }
    pred_bound_consts(dump, &paths, facts, w, tcx, &impl_self, memo, &pred_cands, &mut sites);
    opaque_bound_consts(dump, &paths, facts, w, tcx, memo, &mut sites);
    drop(sp);
    sites.extend_from_slice(discr_sites);
    sites
}

fn is_paren_bound(dump: &Dump<'_>, b: u32) -> bool {
    last_path_seg(dump, b).is_some_and(|s| dump.flags(s) & k::F_PAREN_ARGS != 0)
}

/// Collects `(trait_bound_node, optional_where_self_ty_node)` from the header of item `root` (generics, fn params /
/// APIT `impl Trait`, `where` clauses, and supertrait bounds), skipping bodies, fields, `dyn Trait`, and fn return
/// types (RPIT opaques are handled by `opaque_bound_consts`).
fn header_trait_bounds(dump: &Dump<'_>, root: u32, is_fn: bool) -> Vec<(u32, Option<u32>)> {
    let mut out = Vec::new();
    let mut stack: Vec<(u32, Option<u32>)> = Vec::new();
    for c in dump.children(root).into_iter().rev() {
        if is_fn && is_type(dump.kind(c)) {
            continue;
        }
        stack.push((c, None));
    }
    while let Some((n, ws)) = stack.pop() {
        match dump.kind(n) {
            k::FN_BODY
            | k::E_BLOCK
            | k::CONST_INIT
            | k::ITEM_LIST
            | k::FIELDS
            | k::VARIANT
            | k::TY_DYN
            | k::FN
            | k::STRUCT
            | k::ENUM
            | k::UNION
            | k::TRAIT
            | k::IMPL
            | k::MOD
            | k::TYPE_ALIAS
            | k::CONST
            | k::STATIC => continue,
            k::TRAIT_BOUND => {
                out.push((n, ws));
                for c in dump.children(n).into_iter().rev() {
                    stack.push((c, None));
                }
            }
            k::WHERE_TYPE => {
                let kids = dump.children(n);
                let pred_self = kids.iter().copied().find(|&c| is_type(dump.kind(c)));
                for c in kids.into_iter().rev() {
                    if Some(c) != pred_self {
                        stack.push((c, pred_self));
                    }
                }
            }
            _ => {
                for c in dump.children(n).into_iter().rev() {
                    stack.push((c, ws));
                }
            }
        }
    }
    out
}

fn node_matches_arg(dump: &Dump<'_>, node: u32, arg: u32) -> bool {
    let Some(out) = dump.out_of(node) else { return true };
    let expected = if arg & CONST_TAG != 0 { arg & !CONST_TAG } else { arg };
    out == expected
}

fn find_matching_trait_bound(
    dump: &Dump<'_>,
    paths: &PathRes<'_>,
    tcx: &Tcx,
    bounds: &[(u32, Option<u32>)],
    trait_def: u32,
    l: &[u32],
) -> Option<(u32, Option<u32>)> {
    let mut same_trait: Option<(u32, Option<u32>)> = None;
    let mut same_count = 0usize;
    for &(b, ws) in bounds {
        if !paths.get(b).is_some_and(|r| res::class(r) == res::DEF && res::payload(r) == trait_def) {
            continue;
        }
        same_trait = Some((b, ws));
        same_count += 1;
        if let Some(ws_node) = ws
            && let Some(&self_ty) = l.first()
            && !node_matches_arg(dump, ws_node, self_ty)
        {
            continue;
        }
        let ok = if is_paren_bound(dump, b) {
            let Some(seg) = last_path_seg(dump, b) else { continue };
            let tys = paren_bound_arg_tys(dump, seg);
            match l.get(1).copied() {
                Some(tup) if tup & CONST_TAG == 0 && tcx.kind(tup) == tk::TUPLE => {
                    let elems = tcx.list(tcx.ent(tup)[1]);
                    elems.len() == tys.len()
                        && elems.iter().zip(tys.iter()).all(|(&e, &m)| node_matches_arg(dump, m, e))
                }
                _ => false,
            }
        } else {
            let syn = seg_type_args(dump, b);
            syn.len() <= l.len().saturating_sub(1)
                && syn.iter().enumerate().all(|(i, &m)| node_matches_arg(dump, m, l[i + 1]))
        };
        if ok {
            return Some((b, ws));
        }
    }
    (same_count == 1).then_some(same_trait).flatten()
}

fn find_matching_proj_bound(
    dump: &Dump<'_>,
    bounds: &[(u32, Option<u32>)],
    assoc_name: u32,
    alias_args: &[u32],
    rhs: u32,
) -> Option<(u32, Option<u32>, Option<u32>)> {
    for &(b, ws) in bounds {
        if let Some(ws_node) = ws
            && let Some(&self_ty) = alias_args.first()
            && !node_matches_arg(dump, ws_node, self_ty)
        {
            continue;
        }
        let Some(seg) = last_path_seg(dump, b) else { continue };
        if dump.flags(seg) & k::F_PAREN_ARGS != 0 {
            if dump.flags(seg) & k::F_HAS_RET == 0 {
                continue;
            }
            let Some(ret_node) = dump.children(seg).into_iter().filter(|&c| is_type(dump.kind(c))).last() else {
                continue;
            };
            if node_matches_arg(dump, ret_node, rhs) {
                return Some((b, ws, Some(ret_node)));
            }
            continue;
        }
        let binding = dump
            .children(seg)
            .into_iter()
            .find(|&c| dump.kind(c) == k::ASSOC_BINDING && dump.payload(c) == assoc_name);
        if let Some(ab) = binding
            && let Some(term) = dump.children(ab).into_iter().last()
            && node_matches_arg(dump, term, rhs)
            && seg_type_args(dump, b)
                .iter()
                .enumerate()
                .all(|(i, &m)| alias_args.get(i + 1).is_none_or(|&a| node_matches_arg(dump, m, a)))
        {
            return Some((b, ws, Some(term)));
        }
    }
    None
}

/// Rewrites `ERROR(const-expr)` and const-item `ERROR` arguments inside item predicates (`where` clauses, generic
/// parameter bounds, supertraits, and argument-position `impl Trait` bounds such as `jiff`'s
/// `seconds: impl RInto<t::SpanZoneOffset>`).
#[allow(clippy::too_many_arguments)]
fn pred_bound_consts(
    dump: &Dump<'_>,
    paths: &PathRes<'_>,
    facts: &crate::facts::Facts,
    w: &mut World,
    tcx: &mut Tcx,
    impl_self: &concorde_cpu::FxMap<u32, (u32, u32)>,
    memo: &[u8],
    pred_cands: &[&concorde_resolve::output::Def],
    sites: &mut Vec<(u32, u32)>,
) {
    for &def in pred_cands {
        let (first, n) = (w.pred_first[def.id as usize] as usize, w.pred_count[def.id as usize] as usize);
        let is_fn = matches!(def.kind, dk::FN | dk::ASSOC_FN);
        let bounds = header_trait_bounds(dump, def.node, is_fn);
        if bounds.is_empty() {
            continue;
        }
        let args = identity_args(facts, w, tcx, def.id);
        let mut rw = Rw {
            d: dump,
            paths,
            w: &*w,
            facts,
            def: def.id,
            sites: vec![],
            values_only: def.kind == dk::IMPL,
            args,
            impl_self,
            memo,
        };
        let mut new_rows = vec![];
        for i in first..first + n {
            let p = rw.w.preds[i];
            match p.kind {
                concorde_ty::consts::pk::TRAIT if valid_list(tcx, p.a) => {
                    let l = tcx.list(p.a).to_vec();
                    if !l.iter().any(|&x| is_cand_arg_memo(tcx, x, memo)) {
                        continue;
                    }
                    let Some((b, ws)) = find_matching_trait_bound(dump, paths, tcx, &bounds, p.b, &l) else {
                        continue;
                    };
                    let nl = rw.walk_bound_args(tcx, &l, b, ws);
                    if nl != l {
                        new_rows.push((i, tcx.intern_list(&nl), p.b));
                    }
                }
                concorde_ty::consts::pk::PROJ if tcx.kind(p.a) == tk::ALIAS_PROJ => {
                    if !is_cand_arg_memo(tcx, p.a, memo) && !is_cand_arg_memo(tcx, p.b, memo) {
                        continue;
                    }
                    let item = tcx.ent(p.a)[1];
                    let name = rw.w.defs[item as usize].name;
                    let alias_args = tcx.list(tcx.ent(p.a)[2]).to_vec();
                    let Some((b, ws, term_node)) =
                        find_matching_proj_bound(dump, &bounds, name, &alias_args, p.b)
                    else {
                        continue;
                    };
                    let mut na = p.a;
                    let mut nb = p.b;
                    if let Some(tn) = term_node
                        && is_cand_arg_memo(tcx, nb, memo)
                    {
                        nb = rw.walk_kid(tcx, nb, tn);
                    }
                    if is_cand_arg_memo(tcx, na, memo) {
                        let new_a = rw.walk_bound_args(tcx, &alias_args, b, ws);
                        if new_a != alias_args {
                            na = tcx.alias(item, &new_a);
                        }
                    }
                    if na != p.a || nb != p.b {
                        new_rows.push((i, na, nb));
                    }
                }
                _ => {}
            }
        }
        sites.append(&mut rw.sites);
        for (i, a, b) in new_rows {
            w.preds[i].a = a;
            w.preds[i].b = b;
        }
    }
}

fn opaque_bound_consts(
    dump: &Dump<'_>,
    paths: &PathRes<'_>,
    facts: &crate::facts::Facts,
    w: &mut World,
    tcx: &mut Tcx,
    memo: &[u8],
    sites: &mut Vec<(u32, u32)>,
) {
    for od in dump.defs.len()..w.defs.len() {
        let info = &w.defs[od];
        let (node, fd) = (info.node, info.parent);
        if info.kind != 0 || node == u32::MAX || dump.kind(node) != k::TY_IMPL || fd as usize >= w.defs.len() {
            continue;
        }
        if !matches!(w.kind(fd), dk::FN | dk::ASSOC_FN) {
            continue;
        }
        let (first, n) = (w.pred_first[od] as usize, w.pred_count[od] as usize);
        let any = (first..first + n).any(|i| {
            let p = w.preds[i];
            match p.kind {
                concorde_ty::consts::pk::TRAIT if valid_list(tcx, p.a) => {
                    tcx.list(p.a).iter().skip(1).any(|&x| is_cand_arg_memo(tcx, x, memo))
                }
                concorde_ty::consts::pk::PROJ => is_cand_arg_memo(tcx, p.b, memo),
                _ => false,
            }
        });
        if !any {
            continue;
        }
        let args = identity_args(facts, w, tcx, fd);
        let bounds: Vec<u32> = dump.children(node).into_iter().filter(|&c| dump.kind(c) == k::TRAIT_BOUND).collect();
        // (No impl's `Self` in a fn's opaque bounds.)
        let no_impls = concorde_cpu::FxMap::default();
        let mut rw = Rw {
            d: dump,
            paths,
            w: &*w,
            facts,
            def: fd,
            sites: vec![],
            values_only: false,
            args,
            impl_self: &no_impls,
            memo,
        };
        let mut new_rows = vec![];
        for i in first..first + n {
            let p = rw.w.preds[i];
            match p.kind {
                concorde_ty::consts::pk::TRAIT if valid_list(tcx, p.a) => {
                    let Some(&b) = bounds
                        .iter()
                        .find(|&&b| paths.get(b).is_some_and(|r| res::class(r) == res::DEF && res::payload(r) == p.b))
                    else {
                        continue;
                    };
                    let l = tcx.list(p.a).to_vec();
                    let nl = rw.walk_trait_args(tcx, &l, b);
                    if nl != l {
                        new_rows.push((i, tcx.intern_list(&nl), p.b));
                    }
                }
                concorde_ty::consts::pk::PROJ if tcx.kind(p.a) == tk::ALIAS_PROJ => {
                    let name = rw.w.defs[tcx.ent(p.a)[1] as usize].name;
                    let binding = bounds.iter().find_map(|&b| {
                        let seg = last_path_seg(dump, b)?;
                        dump.children(seg)
                            .into_iter()
                            .find(|&c| dump.kind(c) == k::ASSOC_BINDING && dump.payload(c) == name)
                    });
                    let Some(term) = binding.and_then(|ab| dump.children(ab).into_iter().last()) else { continue };
                    let nt = rw.walk(tcx, p.b, term);
                    if nt != p.b {
                        new_rows.push((i, p.a, nt));
                    }
                }
                _ => {}
            }
        }
        sites.append(&mut rw.sites);
        for (i, a, b) in new_rows {
            w.preds[i].a = a;
            w.preds[i].b = b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::base_tcx;
    use concorde_ty::consts::ty;

    /// Regression for `wgpu_core::command::render` (`type AttachmentDataVec<T> = ArrayVec<T, MAX_TOTAL_ATTACHMENTS>`):
    /// generic type aliases whose body was rewritten to hold `ck::UNEVAL` must substitute use-site arguments (and any
    /// omitted default parameters) cleanly into the rewritten alias body.
    #[test]
    fn generic_type_alias_substitutes_rewritten_const_and_default() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let attach_ty = tcx.mk(tk::ADT, 1, empty); // RenderAttachment
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let p1 = tcx.mk(tk::PARAM, 1, 1);
        let max_const = CONST_TAG | tcx.intern_list(&[ck::UNEVAL, 10, 0, CONST_ITEM]);
        // `type AttachmentDataVec<T> = ArrayVec<T, MAX_TOTAL_ATTACHMENTS>`
        let av_body_args = tcx.intern_list(&[p0, max_const]);
        let av_body = tcx.mk(tk::ADT, 2, av_body_args);
        let expected_args = tcx.intern_list(&[attach_ty, max_const]);
        let expected = tcx.mk(tk::ADT, 2, expected_args);

        let mut facts = crate::facts::Facts::default();
        let got = subst_alias(&mut tcx, &facts, 3, av_body, 1, &[attach_ty]);
        assert_eq!(got, Some(expected));
        assert!(!has_candidate(&tcx, got.unwrap()));

        // Generic alias with an omitted trailing default parameter: `type WithDefault<T, U = ()> = Pair<T, U, MAX>`
        let pair_body_args = tcx.intern_list(&[p0, p1, max_const]);
        let pair_body = tcx.mk(tk::ADT, 4, pair_body_args);
        let expected_pair_args = tcx.intern_list(&[attach_ty, ty::UNIT, max_const]);
        let expected_pair = tcx.mk(tk::ADT, 4, expected_pair_args);
        facts.param_defs.insert(5, vec![6, 7]);
        facts.param_index.insert(6, 0);
        facts.param_index.insert(7, 1);
        facts.param_default.insert(7, ty::UNIT);

        let got_def = subst_alias(&mut tcx, &facts, 5, pair_body, 2, &[attach_ty]);
        assert_eq!(got_def, Some(expected_pair));
        assert!(!has_candidate(&tcx, got_def.unwrap()));
    }

    fn run_temp_front(name: &str, src: &str, bodies: bool) -> concorde_front::World {
        let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
        let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
        let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
        let path = std::env::temp_dir().join(format!("concorde_{name}_{}.rs", std::process::id()));
        std::fs::write(&path, src).expect("write temp crate");
        let mut opts = concorde_front::Options::new(library);
        opts.lazy = true;
        opts.bodies = bodies;
        opts.lazy_std_bodies = bodies;
        opts.user = Some(concorde_load::UserCrate {
            name: name.into(),
            root: path.clone(),
            edition: 2021,
            debug: true,
            features: vec![],
            cfgs: vec![],
        });
        let world = concorde_front::run(&opts, std::time::Instant::now())
            .expect("front")
            .into_world()
            .expect("world");
        let _ = std::fs::remove_file(&path);
        world
    }

    /// `type SpanZoneOffset = Ri32<{ -MAX_SEC }, MAX_SEC>;` used inside argument-position `impl Trait`
    /// (`seconds: impl RInto<SpanZoneOffset>`) and `where` clauses (`where T: RInto<SpanZoneOffset>`) must have its
    /// `{unsupported:const-expr}` and `{error}` const arguments rewritten in `w.preds`.
    #[test]
    fn pred_bound_consts_rewrites_apit_and_where_const_expr_aliases() {
        let src = r#"#![no_std]
pub struct Ri32<const MIN: i128, const MAX: i128>(pub i32);
pub trait RInto<T> { fn rinto(self) -> T; }
const MAX_SEC: i128 = 93599;
pub type SpanZoneOffset = Ri32<{ -MAX_SEC }, MAX_SEC>;
pub type OtherRange = Ri32<0, { MAX_SEC - 1 }>;
pub fn from_seconds_ranged(
    _other: impl RInto<OtherRange>,
    seconds: impl RInto<SpanZoneOffset>,
) -> SpanZoneOffset {
    seconds.rinto()
}
pub fn where_ranged<T: RInto<SpanZoneOffset>>(seconds: T) -> SpanZoneOffset {
    seconds.rinto()
}
"#;
        let world = run_temp_front("anon_pred_test", src, false);
        let dump = crate::prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
        let prep = crate::prep::prepare_world(&world, &dump, &[], 1);

        for fn_name in ["anon_pred_test::from_seconds_ranged", "anon_pred_test::where_ranged"] {
            let d = prep.facts.def(fn_name).unwrap_or_else(|| panic!("missing def {fn_name}"));
            let preds = prep.sworld.preds_of(d);
            assert!(!preds.is_empty(), "{fn_name} must have trait predicates");
            for pr in preds {
                if pr.kind == concorde_ty::consts::pk::TRAIT {
                    for &arg in prep.tcx.list(pr.a) {
                        assert!(
                            !is_cand_arg(&prep.tcx, arg),
                            "{fn_name} predicate arg still holds unrewritten const-expr/error: {arg}"
                        );
                    }
                } else if pr.kind == concorde_ty::consts::pk::PROJ {
                    assert!(!is_cand_arg(&prep.tcx, pr.a), "{fn_name} proj LHS unrewritten");
                    assert!(!is_cand_arg(&prep.tcx, pr.b), "{fn_name} proj RHS unrewritten");
                }
            }
        }
    }

    /// `fn new<F>(fill: F) where F: FnOnce(&mut [u8; MAX_LEN]) -> usize` (and `MAX_LEN + 1`) must NOT capture the
    /// unmentioned closure type parameter `F` in the array-length `UNEVAL` args (avoiding occurs-check failure).
    #[test]
    fn fn_once_const_array_len_bound_infers_closure_param_without_occurs_cycle() {
        let src = r#"#![no_std]
pub const MAX_LEN: usize = 4627;
pub fn new_const<F>(fill: F) -> usize
where
    F: FnOnce(&mut [u8; MAX_LEN]) -> usize,
{
    let mut buf = [0u8; MAX_LEN];
    fill(&mut buf)
}
pub fn new_expr<F>(fill: F) -> usize
where
    F: FnOnce(&mut [u8; MAX_LEN + 1]) -> usize,
{
    let mut buf = [0u8; MAX_LEN + 1];
    fill(&mut buf)
}
pub fn caller_const() -> usize {
    new_const(|slice| {
        slice[0] = 1;
        slice.len()
    })
}
pub fn caller_expr() -> usize {
    new_expr(|slice| {
        slice[0] = 1;
        slice.len()
    })
}
"#;
        let mut world = run_temp_front("anon_fnonce_test", src, true);
        let want = vec!["anon_fnonce_test::caller_const".to_string(), "anon_fnonce_test::caller_expr".to_string()];
        let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
        drop(world);

        let lang = crate::cx::Lang::new(&prep.facts);
        let body_refs: Vec<&crate::ast::Body> = prep.bodies.iter().collect();
        let mut chk = crate::cx::Chk::new(
            &prep.facts,
            &prep.sworld,
            concorde_ty::solve_cpu::Solver::new(&prep.sworld, prep.tcx),
            &lang,
            body_refs,
        );
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts.len(), 2);
        for (i, (v, tb)) in verdicts.iter().zip(typed.iter()).enumerate() {
            assert_eq!(v, &crate::exec::Verdict::Clean, "body {} must be Clean: {v:?}", prep.body_paths[i]);
            for (ni, &t) in tb.ty.iter().enumerate() {
                if t != 0 && t != concorde_ty::consts::UNSET {
                    assert_eq!(
                        chk.s.tcx.flags(t) & concorde_ty::consts::tf::HAS_INFER,
                        0,
                        "body {} node {ni} left unbound infer var",
                        prep.body_paths[i]
                    );
                }
            }
        }
    }

    #[test]
    fn fold_prim_layout_only_folds_std_core_mem_paths() {
        let s = |xs: &[&str]| xs.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();
        assert_eq!(fold_prim_layout(&s(&["size_of", ":", ":", "<", "u32", ">", "(", ")"])), s(&["4"]));
        assert_eq!(
            fold_prim_layout(&s(&["mem", ":", ":", "align_of", ":", ":", "<", "u64", ">", "(", ")"])),
            s(&["8"])
        );
        assert_eq!(
            fold_prim_layout(&s(&[":", ":", "core", ":", ":", "mem", ":", ":", "size_of", ":", ":", "<", "u16", ">", "(", ")"])),
            s(&["2"])
        );
        assert_eq!(
            fold_prim_layout(&s(&["1", "+", "std", ":", ":", "mem", ":", ":", "size_of", ":", ":", "<", "u128", ">", "(", ")"])),
            s(&["1", "+", "16"])
        );
        // Arbitrary user module paths and method calls must NOT be folded or stripped.
        let user_mod = s(&["my_mod", ":", ":", "size_of", ":", ":", "<", "u32", ">", "(", ")"]);
        assert_eq!(fold_prim_layout(&user_mod), user_mod);
        let user_mem = s(&["my_crate", ":", ":", "mem", ":", ":", "size_of", ":", ":", "<", "u32", ">", "(", ")"]);
        assert_eq!(fold_prim_layout(&user_mem), user_mem);
        let method_call = s(&["x", ".", "size_of", ":", ":", "<", "u32", ">", "(", ")"]);
        assert_eq!(fold_prim_layout(&method_call), method_call);
    }
}
