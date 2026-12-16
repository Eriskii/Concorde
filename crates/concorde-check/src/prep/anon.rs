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
    tcx.list(c & !CONST_TAG) == [ck::ERROR, err::CONST_EXPR, 0, 0]
}

fn is_type(kind: u16) -> bool {
    (k::TY_PATH..=k::TY_TYPEOF).contains(&kind)
}

#[inline(always)]
fn ty_kids_have_candidate(tcx: &Tcx, kd: u32, a: u32, b: u32, mut check: impl FnMut(u32) -> bool) -> bool {
    match kd {
        tk::ERROR => true,
        tk::TUPLE => tcx.list(a).iter().any(|&c| check(c)),
        tk::ARRAY => check(a) || is_expr(tcx, CONST_TAG | b),
        tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => check(a),
        tk::FN_DEF
        | tk::CLOSURE
        | tk::ADT
        | tk::ALIAS_PROJ
        | tk::ALIAS_OPAQUE
        | tk::ALIAS_INHERENT
        | tk::ALIAS_FREE => b != 0 && b != concorde_ty::consts::UNSET && tcx.list(b).iter().any(|&c| check(c)),
        tk::FN_PTR => tcx.list(a)[1..].iter().any(|&c| check(c)),
        tk::DYN => {
            let l = tcx.list(a);
            let p = concorde_ty::solve_cpu::tcx::dyn_parts(l);
            l[p.args].iter().any(|&c| check(c)) || l[p.binds].chunks(2).any(|pair| check(pair[1]))
        }
        _ => false,
    }
}

/// Whether `t` has a const of the header lowering's `ERROR(const-expr)` or an error type (a candidate for `Rw`),
/// inspected directly without per-node `Vec` allocations.
fn has_candidate(tcx: &Tcx, t: u32) -> bool {
    if t == 0 || t as usize >= tcx.n_ents() {
        return false;
    }
    let [kd, a, b, _] = tcx.ent(t);
    ty_kids_have_candidate(tcx, kd, a, b, |c| if c & CONST_TAG != 0 { is_expr(tcx, c) } else { has_candidate(tcx, c) })
}

fn has_candidate_memo(tcx: &Tcx, t: u32, memo: &mut [u8]) -> bool {
    if t == 0 || t as usize >= memo.len() {
        return false;
    }
    let m = memo[t as usize];
    if m != 0 {
        return m == 2;
    }
    let [kd, a, b, _] = tcx.ent(t);
    if matches!(
        kd,
        tk::BOOL
            | tk::CHAR
            | tk::STR
            | tk::NEVER
            | tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::FOREIGN
            | tk::PARAM
            | tk::INFER
    ) {
        memo[t as usize] = 1;
        return false;
    }
    // Mark in-progress as false to guard against any unexpected cycle.
    memo[t as usize] = 1;
    if matches!(kd, tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT) {
        let hit = if a == 0 || a as usize >= memo.len() {
            false
        } else {
            let ma = memo[a as usize];
            if ma != 0 { ma == 2 } else { has_candidate_memo(tcx, a, memo) }
        };
        memo[t as usize] = if hit { 2 } else { 1 };
        return hit;
    }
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
    // An invisible group (an interpolated `expr` fragment: rand's `impl_fill_arrays!` writes `[T; $n - 1]` with `$n`
    // one, 32 deep) has no text: it groups as parentheses.
    let kind = p.lex.kind.as_slice();
    let mut toks: Vec<String> = (t0..t1)
        .map(|t| match kind[t] {
            k if k == concorde_lex::TokenKind::OpenParen as u8 => "(".into(),
            k if k == concorde_lex::TokenKind::CloseParen as u8 => ")".into(),
            _ => p.tok_text(t),
        })
        .collect();
    if toks.first().is_some_and(|x| x == "{") && toks.last().is_some_and(|x| x == "}") {
        toks = toks[1..toks.len() - 1].to_vec();
    }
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

/// `toks` with every `size_of::<T>()` and `align_of::<T>()` of a primitive `T` (also as `mem::`, `core::mem::`,
/// `std::mem::`, with a leading `::`, and `T` in a group) replaced by its value: zerovec's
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
                // The path before the name: `mem::`, `core::mem::`, `::std::mem::`.
                while out.len() >= 2 && out[out.len() - 1] == ":" && out[out.len() - 2] == ":" {
                    out.truncate(out.len() - 2);
                    if out.last().is_some_and(|s| matches!(s.as_str(), "mem" | "core" | "std")) {
                        out.pop();
                    } else {
                        break;
                    }
                }
                out.push((if f == "size_of" { size } else { align }).to_string());
                i += 1 + len;
                continue;
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    out
}

/// The value of const item `it` of an integer type whose initializer is an expression of literals (`4`, `1 << 3`),
/// as the bits of its type (`!0` of a `u64` is `u64::MAX`); `None` for a negative value of a signed type and anything
/// else.
fn const_item_value(d: &Dump<'_>, w: &World, tcx: &Tcx, it: u32) -> Option<u64> {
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
    if t1 <= t0 || t1 - t0 > 64 {
        return None;
    }
    let toks: Vec<String> = (t0..t1).map(|t| p.tok_text(t)).collect();
    let v = concorde_ty::const_expr::eval(&toks)?;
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

fn find_const_in_mod(r: &Resolved, w: &World, cidx: u32, name: u32) -> Option<u32> {
    let sh = r.params.sym_bits;
    let key = ((cidx as u64) << (sh + 2)) | ((NS_VALUE as u64) << sh) | name as u64;
    let keys = &r.ekey.as_slice()[..r.n(slot::ENTRIES)];
    let vals = r.eval.as_slice();
    let first = keys.partition_point(|&k| k < key);
    (first..keys.len()).take_while(|&e| keys[e] == key).map(|e| vals[e]).find_map(|rs| {
        (rs != 0 && rs != ABSENT && res::class(rs) == res::DEF && w.kind(res::payload(rs)) == dk::CONST)
            .then(|| res::payload(rs))
    })
}

/// The const item a single-identifier `ARRAY_LEN` / `CONST_ARG` leaf names in `module` (the header resolver has no
/// `Res` for the leaf's tokens): checks `module`'s own entries and explicit `use`s first, then follows glob imports
/// (e.g. `use super::*; impl SecretBuffer<&'static [u8; DEFAULT_SECRET_LENGTH]>` in `twox-hash`).
fn len_item_in_mod(d: &Dump<'_>, w: &World, module: u32, n: u32) -> Option<u32> {
    if module == u32::MAX {
        return None;
    }
    let (p, r) = (&d.c.parsed, d.r);
    let (t0, t1) = (p.ast.tok_lo.as_slice()[n as usize] as usize, p.ast.tok_hi.as_slice()[n as usize] as usize);
    if t1 != t0 + 1 || p.lex.kind.as_slice()[t0] != concorde_lex::TokenKind::Ident as u8 {
        return None;
    }
    let name = p.lex.aux.as_slice()[t0];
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
            Some(match const_item_value(dump, w, tcx, it) {
                Some(v) => usize_value(tcx, v),
                None => CONST_TAG | tcx.intern_list(&[ck::UNEVAL, it, 0, CONST_ITEM]),
            })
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

fn lookup_mod_def(r: &Resolved, cidx: u32, ns: u32, name: u32) -> Option<u32> {
    if cidx == u32::MAX {
        return None;
    }
    let sh = r.params.sym_bits;
    let key = ((cidx as u64) << (sh + 2)) | ((ns as u64) << sh) | name as u64;
    let keys = &r.ekey.as_slice()[..r.n(concorde_resolve::consts::slot::ENTRIES)];
    let vals = r.eval.as_slice();
    let first = keys.partition_point(|&k| k < key);
    (first..keys.len())
        .take_while(|&e| keys[e] == key)
        .map(|e| vals[e])
        .find_map(|rs| (res::class(rs) == res::DEF).then(|| res::payload(rs)))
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

    /// Resolves a path-shaped `ARRAY_LEN` / `CONST_ARG` in an impl header (`OUT_LEN`, `foo::LEN`,
    /// `sizes::U4::USIZE` in `crypto-common`'s `impl SerializableState for [$ty; sizes::$n::USIZE]`).
    fn impl_len_const(&self, tcx: &mut Tcx, n: u32) -> Option<u32> {
        if let Some(it) = self.len_item(n) {
            return Some(match item_value(self.d, it).or_else(|| const_item_value(self.d, self.w, tcx, it)) {
                Some(v) => usize_value(tcx, v),
                None => CONST_TAG | tcx.intern_list(&[ck::UNEVAL, it, 0, CONST_ITEM]),
            });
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
        let def_rec = self.d.defs.get(self.def as usize)?;
        let mut cur_cidx = def_rec.module;
        let mut start = 0usize;
        if global {
            let root = self
                .d
                .defs
                .iter()
                .find(|d| d.parent == u32::MAX && d.kind == dk::MOD && d.name == segs[0] && d.cidx != u32::MAX)?;
            cur_cidx = root.cidx;
            start = 1;
        } else if segs[0] == concorde_lex::sym::KW_CRATE {
            let root = self
                .d
                .defs
                .iter()
                .find(|d| d.krate == def_rec.krate && d.parent == u32::MAX && d.kind == dk::MOD && d.cidx != u32::MAX)?;
            cur_cidx = root.cidx;
            start = 1;
        } else if segs[0] == concorde_lex::sym::KW_SELF_LOWER {
            start = 1;
        } else {
            while start + 1 < segs.len() && segs[start] == concorde_lex::sym::KW_SUPER {
                let cur_def = self.d.defs.iter().find(|d| d.cidx == cur_cidx)?;
                let par = self.d.defs.get(cur_def.parent as usize)?;
                cur_cidx = par.cidx;
                start += 1;
            }
        }
        for idx in start..segs.len() - 1 {
            let mut found = lookup_mod_def(r, cur_cidx, concorde_resolve::consts::NS_TYPE, segs[idx]);
            if found.is_none() && idx == 0 && !global {
                found = self
                    .d
                    .defs
                    .iter()
                    .find(|d| d.parent == u32::MAX && d.kind == dk::MOD && d.name == segs[0] && d.cidx != u32::MAX)
                    .map(|d| d.id);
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
                let simp = concorde_ty::solve_cpu::simp_of(tcx, ty);
                if let Some(recs) = self.facts.inherent.get(&simp) {
                    let key = concorde_ty::solve_cpu::world::NS_VALUE | (last_sym & 0x7FFF_FFFF);
                    for &ri in recs {
                        let imp = self.w.impls[ri as usize].def;
                        if let Some(&item) = self.w.assoc.get(&(imp, key))
                            && let Some(v) = const_item_value(self.d, self.w, tcx, item)
                        {
                            return Some(usize_value(tcx, v));
                        }
                    }
                }
            }
            return None;
        }
        let last_sym = *segs.last()?;
        let it = lookup_mod_def(r, cur_cidx, concorde_resolve::consts::NS_VALUE, last_sym)?;
        if self.w.kind(it) != dk::CONST {
            return None;
        }
        Some(match item_value(self.d, it).or_else(|| const_item_value(self.d, self.w, tcx, it)) {
            Some(v) => usize_value(tcx, v),
            None => CONST_TAG | tcx.intern_list(&[ck::UNEVAL, it, 0, CONST_ITEM]),
        })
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
            // A const argument's value is a `usize` one, as the header lowering writes a literal argument.
            k::ARRAY_LEN | k::CONST_ARG if literal_len(self.d, n).is_some() => {
                Some(usize_value(tcx, literal_len(self.d, n).unwrap_or(0)))
            }
            // (A const item needs no body of its own: also in an impl's header. A braced one there, `{ L }`, is not
            // done: the header arena has only its tokens, and an impl has no scope for an anonymous const's body.)
            k::TY_PATH => item(self, tcx),
            // A const item or associated const path as an impl header's array length / const arg (blake3's `impl
            // From<Hash> for [u8; OUT_LEN]`, crypto-common's `impl SerializableState for [$ty; sizes::$n::USIZE]`):
            // evaluate to a concrete `usize` value when possible, else the const item.
            k::ARRAY_LEN | k::CONST_ARG if self.values_only => self.impl_len_const(tcx, n),
            _ if self.values_only => None,
            k::ARRAY_LEN | k::CONST_ARG => {
                self.sites.push((self.def, n));
                Some(CONST_TAG | tcx.intern_list(&[ck::UNEVAL, self.def, self.args, 3 | n << 2]))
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

    /// `t` rewritten in step with its syntax node `n`: an array's length with its `ARRAY_LEN`, an ADT's (or alias's)
    /// generic arguments with the last path segment's arguments in order (lifetimes and associated bindings
    /// skipped), tuples, references, pointers and slices with their parts. Where the shapes differ (a type alias the
    /// header lowering expanded, defaults left out) nothing more is rewritten there.
    fn walk(&mut self, tcx: &mut Tcx, t: u32, n: u32) -> u32 {
        if t == 0 || t & CONST_TAG != 0 || t as usize >= tcx.n_ents() {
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
        // `Self` of an impl whose self type was rewritten (`fn from(hash: Hash) -> Self` in `impl From<Hash> for [u8;
        // OUT_LEN]`): the header lowering wrote the impl's type before.
        if d.kind(n) == k::TY_PATH
            && let Some(rs) = self.paths.get(n)
            && res::class(rs) == res::SELF_TY_ALIAS
            && let Some(&(old, new)) = self.impl_self.get(&res::payload(rs))
            && old == t
        {
            return new;
        }
        // A type alias the header lowering expanded (`type State512 = [u64; STATE_LEN]` or generic
        // `type AttachmentDataVec<T> = ArrayVec<T, MAX_TOTAL_ATTACHMENTS>`): the alias's own type, whose anonymous
        // consts were rewritten first (`anon_consts`), instantiated with the use site's arguments and defaults.
        if d.kind(n) == k::TY_PATH
            && let Some(rs) = self.paths.get(n)
            && res::class(rs) == res::DEF
            && self.w.kind(res::payload(rs)) == dk::TY_ALIAS
        {
            let alias = res::payload(rs);
            let at = self.w.ty_of[alias as usize];
            if at != 0 && !has_candidate(tcx, at) {
                let ng = self.w.gen_total[alias as usize] as usize;
                if ng == 0 {
                    if at != t {
                        return at;
                    }
                } else if let Some(sub) = self.subst_alias_node(tcx, alias, at, n, ng)
                    && sub != t
                    && !has_candidate(tcx, sub)
                {
                    return sub;
                }
            }
        }
        let syn: Vec<u32> = match (tcx.kind(t), d.kind(n)) {
            (tk::ARRAY, k::TY_ARRAY) | (tk::TUPLE, k::TY_TUPLE) | (tk::SLICE, k::TY_SLICE) => d.children(n),
            (tk::PTR_CONST | tk::PTR_MUT, k::TY_PTR) => d.children(n),
            (tk::REF | tk::REF_MUT, k::TY_REF) => {
                d.children(n).into_iter().filter(|&c| d.kind(c) != k::LIFETIME).collect()
            }
            (tk::ADT | tk::ALIAS_FREE, k::TY_PATH) => {
                let seg = d.children(n).into_iter().rev().find(|&c| d.kind(c) == k::PATH_SEG);
                let args = seg.map(|s| d.children(s)).unwrap_or_default();
                args.into_iter().filter(|&c| !matches!(d.kind(c), k::LIFETIME | k::ASSOC_BINDING)).collect()
            }
            // `dyn Iterator<Item = [(); { 4 }]>`: the principal's arguments, then each binding's term with the binding
            // of its item's name (`u32::MAX`: none written).
            (tk::DYN, k::TY_DYN) => {
                let l = tcx.list(tcx.ent(t)[1]).to_vec();
                let parts = concorde_ty::solve_cpu::tcx::dyn_parts(&l);
                let bound = d.children(n).into_iter().find(|&c| d.kind(c) == k::TRAIT_BOUND);
                let seg = bound.and_then(|b| d.children(b).into_iter().rev().find(|&c| d.kind(c) == k::PATH_SEG));
                let written = seg.map(|s| d.children(s)).unwrap_or_default();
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
                if m == u32::MAX {
                    continue;
                }
                new[i] = match self.leaf(tcx, c, m) {
                    Some(x) => x,
                    None if c & CONST_TAG == 0 => self.walk(tcx, c, m),
                    None => c,
                };
            } else if tcx.kind(t) == tk::ADT && c & CONST_TAG != 0 && is_expr(tcx, c) {
                let adt = tcx.ent(t)[1];
                let dt = self
                    .facts
                    .param_defs
                    .get(&adt)
                    .and_then(|v| v.iter().find(|&&d| self.facts.param_index.get(&d) == Some(&(i as u32))).copied())
                    .and_then(|d| self.facts.param_default.get(&d).copied());
                if let Some(dt) = dt
                    && dt & CONST_TAG != 0
                    && !is_expr(tcx, dt)
                {
                    let sub = tcx.subst(dt, &new[..i]);
                    new[i] = sub;
                }
            }
        }
        if new == kids { t } else { tcx.rebuild(t, &new) }
    }

    /// Instantiates a rewritten generic type alias `alias` (`ty_of == at`, `ng > 0` params) at use-site path `n` by
    /// rewriting its explicit type/const arguments and completing any omitted trailing default parameters.
    fn subst_alias_node(&mut self, tcx: &mut Tcx, alias: u32, at: u32, n: u32, ng: usize) -> Option<u32> {
        let d = self.d;
        let seg = d.children(n).into_iter().rev().find(|&c| d.kind(c) == k::PATH_SEG)?;
        let written: Vec<u32> = d
            .children(seg)
            .into_iter()
            .filter(|&c| !matches!(d.kind(c), k::LIFETIME | k::ASSOC_BINDING))
            .collect();
        if written.len() > ng {
            return None;
        }
        let mut explicit = Vec::with_capacity(written.len());
        for m in written {
            let c = d.out_of(m)?;
            let v = match self.leaf(tcx, c, m) {
                Some(x) => x,
                None if c & CONST_TAG == 0 => self.walk(tcx, c, m),
                None => c,
            };
            explicit.push(v);
        }
        subst_alias(tcx, self.facts, alias, at, ng, &explicit)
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
        let pd = facts.param_defs.get(&alias).and_then(|v| {
            v.iter().find(|&&d| facts.param_index.get(&d) == Some(&(i as u32))).copied()
        });
        let dt = pd.and_then(|d| facts.param_default.get(&d).copied())?;
        if dt & CONST_TAG != 0 {
            if is_expr(tcx, dt) {
                return None;
            }
        } else if has_candidate(tcx, dt) {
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

impl Rw<'_, '_> {
    /// A trait ref's arguments after `Self` rewritten in step with the trait path `n`'s last segment (the arguments
    /// written there, lifetimes and bindings skipped; defaults left out are not walked).
    fn walk_trait_args(&mut self, tcx: &mut Tcx, args: &[u32], n: u32) -> Vec<u32> {
        let d = self.d;
        let seg = d.children(n).into_iter().rev().find(|&c| d.kind(c) == k::PATH_SEG);
        let syn: Vec<u32> = seg
            .map(|s| d.children(s))
            .unwrap_or_default()
            .into_iter()
            .filter(|&c| !matches!(d.kind(c), k::LIFETIME | k::ASSOC_BINDING))
            .collect();
        let mut new = args.to_vec();
        for (i, &c) in args.iter().enumerate().skip(1) {
            let Some(&m) = syn.get(i - 1) else { break };
            new[i] = match self.leaf(tcx, c, m) {
                Some(x) => x,
                None if c & CONST_TAG == 0 => self.walk(tcx, c, m),
                None => c,
            };
        }
        new
    }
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
    for t in 1..n_ents as u32 {
        if cand_memo[t as usize] == 0 {
            has_candidate_memo(tcx, t, &mut cand_memo);
        }
    }
    let memo = cand_memo.as_slice();
    let tcx_ref: &Tcx = &*tcx;
    let ty_of = w.ty_of.as_slice();
    let impls_slice = w.impls.as_slice();
    let defs_slice = dump.defs.as_slice();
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
    fn filter_defs<'a>(
        slice: &'a [concorde_resolve::output::Def],
        kinds: &[u32; 9],
        ty_of: &[u32],
        tcx_ref: &Tcx,
        memo: &[u8],
    ) -> Vec<&'a concorde_resolve::output::Def> {
        slice
            .iter()
            .filter(|def| {
                if !kinds.contains(&def.kind) || def.node == u32::MAX {
                    return false;
                }
                let t = ty_of[def.id as usize];
                if t == 0 || (matches!(def.kind, dk::FN | dk::ASSOC_FN) && tcx_ref.kind(t) != tk::FN_PTR) {
                    return false;
                }
                memo.get(t as usize) == Some(&2)
            })
            .collect()
    }
    let ((tref_recs, self_recs), mut cands) = if threads > 1 && defs_slice.len() >= 32_768 {
        let parts = threads.min(8);
        let per = defs_slice.len().div_ceil(parts);
        let kinds_ref = &kinds;
        std::thread::scope(|sc| {
            let th_impls = sc.spawn(scan_impls);
            let mut it = defs_slice.chunks(per);
            let first = it.next().unwrap();
            let hs: Vec<_> =
                it.map(|ch| sc.spawn(move || filter_defs(ch, kinds_ref, ty_of, tcx_ref, memo))).collect();
            let mut cands = filter_defs(first, kinds_ref, ty_of, tcx_ref, memo);
            for h in hs {
                cands.extend(h.join().expect("anon cands chunk"));
            }
            let impl_maps = th_impls.join().expect("anon impl_maps");
            (impl_maps, cands)
        })
    } else {
        (scan_impls(), filter_defs(defs_slice, &kinds, ty_of, tcx_ref, memo))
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
    let order = (0..4)
        .flat_map(|_| aliases.iter().copied())
        .chain(impl_cands)
        .chain(cands.iter().copied().filter(|d| !matches!(d.kind, dk::TY_ALIAS | dk::IMPL)));
    let mut impl_self = concorde_cpu::FxMap::default();
    for def in order {
        if def.kind == dk::TY_ALIAS && !has_candidate(tcx, w.ty_of[def.id as usize]) {
            continue;
        }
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
        let args = match generics {
            Some(g) if w.gen_total[g as usize] > 0 => {
                let id = super::synth::identity(facts, w, tcx, g, facts.impl_sym);
                tcx.intern_list(&id)
            }
            _ => 0,
        };
        let values_only = def.kind == dk::IMPL;
        let mut rw = Rw {
            d: dump,
            paths: &paths,
            w,
            def: def.id,
            sites: vec![],
            values_only,
            args,
            impl_self: &impl_self,
            facts,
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
            let l = tcx.list(l).to_vec();
            if l.iter().all(|&x| if x & CONST_TAG != 0 { !is_expr(tcx, x) } else { !has_candidate(tcx, x) }) {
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
                        let replaced = tcx.list(rec.tref).first() == Some(&t);
                        if replaced {
                            let mut l = tcx.list(rec.tref).to_vec();
                            l[0] = nt;
                            rec.tref = tcx.intern_list(&l);
                        }
                        // A header without errors now takes part in selection.
                        if tcx.list(rec.tref).iter().all(|&x| {
                            if x & CONST_TAG != 0 { !is_expr(tcx, x) } else { !has_candidate(tcx, x) }
                        }) {
                            rec.flags &= !concorde_ty::index::iflag::ERROR;
                        }
                    } else if !has_candidate(tcx, nt) {
                        // An inherent impl's header without errors (`impl RawBytesULE<{ size_of::<u16>() }>`): no
                        // error left for the user crate's header check (`errors::of_headers`).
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
        }
    }
    opaque_bound_consts(dump, &paths, facts, w, tcx, &mut sites);
    drop(sp);
    sites.extend_from_slice(discr_sites);
    sites
}

/// The bounds of a return-position `impl Trait` (`-> impl Iterator<Item = [(); { |x: u32| x; 4 }]>`, `-> impl
/// Into<[T; { const FOO: usize = 1; FOO }]>`): `synth_params` made its opaque type's rows from the header lowering's
/// types, so their array lengths and const arguments are rewritten here as anonymous consts of the fn, with the fn's
/// identity arguments (the opaque type's: its arguments are the fn's). A trait row is walked with its bound's path, a
/// projection row's term with the binding of the same name.
fn opaque_bound_consts(
    dump: &Dump<'_>,
    paths: &PathRes<'_>,
    facts: &crate::facts::Facts,
    w: &mut World,
    tcx: &mut Tcx,
    sites: &mut Vec<(u32, u32)>,
) {
    let cand = |tcx: &Tcx, x: u32| if x & CONST_TAG != 0 { is_expr(tcx, x) } else { has_candidate(tcx, x) };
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
                concorde_ty::consts::pk::TRAIT => tcx.list(p.a).iter().skip(1).any(|&x| cand(tcx, x)),
                concorde_ty::consts::pk::PROJ => cand(tcx, p.b),
                _ => false,
            }
        });
        if !any {
            continue;
        }
        let args = if w.gen_total[fd as usize] > 0 {
            let id = super::synth::identity(facts, w, tcx, fd, facts.impl_sym);
            tcx.intern_list(&id)
        } else {
            0
        };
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
        };
        let mut new_rows = vec![];
        for i in first..first + n {
            let p = rw.w.preds[i];
            match p.kind {
                concorde_ty::consts::pk::TRAIT => {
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
                        let seg = dump.children(b).into_iter().rev().find(|&c| dump.kind(c) == k::PATH_SEG)?;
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
}
