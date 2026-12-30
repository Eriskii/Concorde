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
use concorde_resolve::consts::{dk, res};
use concorde_syntax::ast as k;
use concorde_ty::consts::{CONST_TAG, ck, err, tk};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World};


mod bounds;
mod const_eval;
#[cfg(test)]
mod tests;

use bounds::{opaque_bound_consts, paren_bound_seg, pred_bound_consts};
pub(super) use const_eval::check_variant_discriminants;
use const_eval::{
    const_item_value, eval_const_item, eval_const_span, find_const_in_mod, find_root_mod, identity_args,
    last_path_seg, len_item_in_scope, literal_len, lookup_mod_def, param_default_of, paren_bound_tys,
    rewrite_param_defaults, seg_type_args, typenum_uint_value, usize_value,
};
/// `concorde_lower::ceval::CONST_ITEM`: the fourth word of an `UNEVAL` const naming a const item.
pub(super) const CONST_ITEM: u32 = 1;

pub(super) fn is_expr(tcx: &Tcx, c: u32) -> bool {
    if c == concorde_ty::consts::UNSET {
        return false;
    }
    let id = c & !CONST_TAG;
    id != 0 && (id as usize) <= tcx.pool_len() && tcx.list(id) == [ck::ERROR, err::CONST_EXPR, 0, 0]
}

#[inline]
pub(super) fn is_const_item_uneval(tcx: &Tcx, c: u32) -> bool {
    if c == concorde_ty::consts::UNSET {
        return false;
    }
    let id = c & !CONST_TAG;
    id != 0 && (id as usize) <= tcx.pool_len() && {
        let l = tcx.list(id);
        l.len() == 4 && l[0] == ck::UNEVAL && l[2] == 0 && l[3] == CONST_ITEM
    }
}

#[inline]
pub(super) fn valid_list(tcx: &Tcx, id: u32) -> bool {
    id != 0 && id != concorde_ty::consts::UNSET && (id as usize) <= tcx.pool_len()
}

pub(super) fn is_type(kind: u16) -> bool {
    (k::TY_PATH..=k::TY_TYPEOF).contains(&kind)
}

#[inline]
fn kids_iter<'a>(d: &'a Dump<'_>, n: u32) -> impl Iterator<Item = u32> + 'a {
    let size = d.c.parsed.ast.size.as_slice();
    let mut c = n as usize + 1;
    let end = n as usize + size[n as usize] as usize;
    std::iter::from_fn(move || {
        (c < end).then(|| {
            let at = c;
            c = c.saturating_add((size[c] as usize).max(1));
            at as u32
        })
    })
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
pub(super) fn has_candidate_with_memo(tcx: &Tcx, t: u32, memo: &mut Vec<u8>) -> bool {
    if t == 0 || t as usize >= tcx.n_ents() {
        return false;
    }
    if (t as usize) >= memo.len() {
        memo.resize(tcx.n_ents(), 0);
    }
    let m = memo[t as usize];
    if m != 0 {
        return m == 2;
    }
    has_candidate_memo(tcx, t, memo)
}

#[inline]
pub(super) fn is_cand_arg_memo(tcx: &Tcx, x: u32, memo: &mut Vec<u8>) -> bool {
    if x & CONST_TAG != 0 { is_expr(tcx, x) } else { has_candidate_with_memo(tcx, x, memo) }
}

#[inline]
fn is_cand_arg_ro(tcx: &Tcx, x: u32, memo: &[u8]) -> bool {
    if x & CONST_TAG != 0 {
        is_expr(tcx, x)
    } else if let Some(&m) = memo.get(x as usize) {
        m == 2
    } else {
        false
    }
}

fn has_const_item_uneval(tcx: &Tcx, t: u32, depth: u8) -> bool {
    if depth > 6 || t == 0 || t as usize >= tcx.n_ents() {
        return false;
    }
    let [kd, a, b, _] = tcx.ent(t);
    match kd {
        tk::ARRAY => is_const_item_uneval(tcx, CONST_TAG | b) || has_const_item_uneval(tcx, a, depth + 1),
        tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => has_const_item_uneval(tcx, a, depth + 1),
        tk::TUPLE => valid_list(tcx, a) && tcx.list(a).iter().any(|&c| has_const_item_uneval(tcx, c, depth + 1)),
        tk::ADT | tk::ALIAS_FREE | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT => {
            valid_list(tcx, b)
                && tcx.list(b).iter().any(|&c| {
                    if c & CONST_TAG != 0 {
                        is_const_item_uneval(tcx, c)
                    } else {
                        has_const_item_uneval(tcx, c, depth + 1)
                    }
                })
        }
        _ => false,
    }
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

pub(super) struct Rw<'a, 'b> {
    pub(super) d: &'a Dump<'b>,
    pub(super) paths: &'a PathRes<'a>,
    pub(super) w: &'a World,
    pub(super) def: u32,
    pub(super) sites: Vec<(u32, u32)>,
    /// Only lengths that evaluate here are rewritten (an impl header: it has no body for an anonymous const).
    pub(super) values_only: bool,
    /// The def whose identity arguments should be computed lazily when an anonymous const is actually emitted
    /// (`Foo<{ N > 10 }>` of `test::<12>` is evaluated with `N = 12`); `None` for none.
    pub(super) args_def: Option<u32>,
    /// Cached interned identity arguments for `args_def` (`None` until first `const_args_for` call).
    pub(super) args_cache: Option<u32>,
    /// The self types of the impls rewritten so far, `impl -> (before, after)`: `Self` in their items' signatures.
    pub(super) impl_self: &'a concorde_cpu::FxMap<u32, (u32, u32)>,
    pub(super) facts: &'a crate::facts::Facts,
    /// Precomputed (and lazily extended) per-type candidate memo (`1` = no candidate, `2` = has candidate).
    pub(super) memo: &'a mut Vec<u8>,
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
        len_item_in_scope(self.d, self.w, self.def, module, n)
    }

    fn inherent_assoc_const(&self, tcx: &Tcx, ty: u32, sym: u32) -> Option<u32> {
        let simp = concorde_ty::solve_cpu::simp_of(tcx, ty);
        let recs = self.facts.inherent.get(&simp)?;
        let key = concorde_ty::solve_cpu::world::NS_VALUE | (sym & 0x7FFF_FFFF);
        recs.iter().find_map(|&ri| self.w.assoc.get(&(self.w.impls[ri as usize].def, key)).copied())
    }

    /// Checks that an explicit integer cast target matches the expected const-param or array-length type so a
    /// mismatched cast is never folded into a bare integer and matched against the wrong specialization.
    fn cast_target_matches(&self, tcx: &Tcx, n: u32, target: &str) -> bool {
        use concorde_ty::consts::{INT_NAMES, UINT_NAMES};
        if self.d.kind(n) == k::ARRAY_LEN {
            return target == "usize";
        }
        let parent = self.d.c.parsed.ast.parent.as_slice();
        let seg = parent[n as usize];
        let Some(r) = self.paths.get(parent[seg as usize]) else { return false };
        if res::class(r) != res::DEF {
            return false;
        }
        let i = self.d.children(seg).into_iter().take_while(|&c| c != n).filter(|&c| self.d.kind(c) != k::LIFETIME).count();
        let Some(t) = self.facts.const_arg_ty(res::payload(r), i) else { return false };
        let [kind, width, ..] = tcx.ent(t);
        let names = match kind {
            tk::INT => &INT_NAMES,
            tk::UINT => &UINT_NAMES,
            _ => return false,
        };
        names.get(width as usize) == Some(&target)
    }

    /// Resolves a path-shaped `ARRAY_LEN` / `CONST_ARG` in an impl header (`OUT_LEN`, `foo::LEN`,
    /// `sizes::U4::USIZE`, `{ Lang::A as u8 }`).
    fn impl_len_const(&self, tcx: &mut Tcx, n: u32) -> Option<u32> {
        self.impl_len_const_node(tcx, n).or_else(|| {
            let inner = const_eval::unwrap_const_expr_node(self.d, n);
            (inner != n).then(|| self.impl_len_const_node(tcx, inner)).flatten()
        })
    }

    fn impl_len_const_node(&self, tcx: &mut Tcx, n: u32) -> Option<u32> {
        if let Some(it) = self.len_item(n) {
            return Some(eval_const_item(self.d, self.w, self.facts, tcx, it, true));
        }
        let (p, r) = (&self.d.c.parsed, self.d.r);
        let (t0, t1) = (p.ast.tok_lo.as_slice()[n as usize] as usize, p.ast.tok_hi.as_slice()[n as usize] as usize);
        if t1 <= t0 + 1 {
            return None;
        }
        let kinds = p.lex.kind.as_slice();
        let aux = p.lex.aux.as_slice();
        let braced = kinds[t0] == concorde_lex::TokenKind::OpenBrace as u8
            && kinds[t1 - 1] == concorde_lex::TokenKind::CloseBrace as u8;
        let (t0, t1) = (t0 + usize::from(braced), t1 - usize::from(braced));
        let (t1, cast) = if t1 >= t0 + 3
            && kinds[t1 - 2] == concorde_lex::TokenKind::Ident as u8
            && aux[t1 - 2] == concorde_lex::sym::KW_AS
            && kinds[t1 - 1] == concorde_lex::TokenKind::Ident as u8
        {
            let target = self.facts.syms.get(aux[t1 - 1] as usize)?.as_str();
            if !self.cast_target_matches(tcx, n, target) {
                return None;
            }
            (t1 - 2, Some(target))
        } else {
            (t1, None)
        };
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
        if !global && segs.len() == 2 && segs[0] == concorde_lex::sym::KW_SELF_UPPER {
            if cast.is_some() {
                return None;
            }
            let ty = self.w.ty_of[self.def as usize];
            if ty != 0
                && let Some(item) = self.inherent_assoc_const(tcx, ty, segs[1])
            {
                return Some(eval_const_item(self.d, self.w, self.facts, tcx, item, false));
            }
            return None;
        }
        if global {
            cur_cidx = find_root_mod(self.d, segs[0])?.cidx;
            start = 1;
        } else if segs[0] == concorde_lex::sym::KW_CRATE {
            let croot = r.croot.as_slice().get(def_rec.krate as usize).copied().unwrap_or(u32::MAX);
            if croot == u32::MAX {
                return None;
            }
            cur_cidx = croot;
            start = 1;
        } else if segs[0] == concorde_lex::sym::KW_SELF_LOWER {
            start = 1;
        } else {
            while start + 1 < segs.len() && segs[start] == concorde_lex::sym::KW_SUPER {
                let def_id = r.cont_def.as_slice().get(cur_cidx as usize).copied().unwrap_or(u32::MAX);
                let cur_def = self.d.defs.get(def_id as usize)?;
                cur_cidx = self.d.defs.get(cur_def.parent as usize)?.cidx;
                start += 1;
            }
        }
        for idx in start..segs.len() - 1 {
            let mut found = lookup_mod_def(r, cur_cidx, concorde_resolve::consts::NS_TYPE, segs[idx], |_| true);
            if found.is_none() && idx == 0 && !global && !braced && (cast.is_none() || segs.len() > 2) {
                found = find_root_mod(self.d, segs[0]).map(|d| d.id);
            }
            let d = found?;
            let dk_ = self.w.kind(d);
            if dk_ == dk::MOD {
                cur_cidx = self.d.defs.get(d as usize)?.cidx;
                continue;
            }
            if idx + 2 == segs.len() && matches!(dk_, dk::TY_ALIAS | dk::STRUCT | dk::ENUM) {
                if let Some(target) = cast {
                    let v = self.facts.variant_cast(d, segs[idx + 1], target)?;
                    return Some(usize_value(tcx, v));
                }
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
                    && let Some(v) = const_item_value(self.d, self.w, self.facts, tcx, item)
                {
                    return Some(usize_value(tcx, v));
                }
            }
            return None;
        }
        if cast.is_some() {
            return None;
        }
        let it = find_const_in_mod(r, self.w, cur_cidx, *segs.last()?)?;
        Some(eval_const_item(self.d, self.w, self.facts, tcx, it, true))
    }

    /// Generic arguments carried by an anonymous const `[ck::UNEVAL, def, args, 3 | n << 2]`: omits unmentioned type
    /// parameters (returning `0` for a closed const expression, or replacing unmentioned type parameters with `()`),
    /// preventing self-referential occurs-check cycles when e.g. `fn new<F>(f: F) where F: FnOnce(&mut [u8; MAX + 1])`
    /// instantiates `F` with a closure whose parameter type mentions the const.
    fn const_args_for(&mut self, tcx: &mut Tcx, n: u32) -> u32 {
        let args = match self.args_cache {
            Some(a) => a,
            None => {
                let a = self.args_def.map_or(0, |g| identity_args(self.facts, self.w, tcx, g));
                self.args_cache = Some(a);
                a
            }
        };
        if args == 0 {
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
                    return args;
                }
                if !idents.contains(&sym) {
                    idents.push(sym);
                }
            }
        }
        if idents.is_empty() {
            return 0;
        }
        let orig = tcx.list(args).to_vec();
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
            return args;
        }
        let filtered: Vec<u32> = orig
            .into_iter()
            .enumerate()
            .map(|(i, a)| if mentioned[i] || a & CONST_TAG != 0 { a } else { concorde_ty::consts::ty::UNIT })
            .collect();
        tcx.intern_list(&filtered)
    }

    /// Evaluates a closed `ARRAY_LEN` expression involving visible `dk::CONST` items (e.g. `[u32; RADIX + 1]`
    /// where `const RADIX: usize = u8::MAX as usize + 1`), skipping any identifier shadowed by an in-scope const param.
    fn array_len(&self, tcx: &Tcx, n: u32) -> Option<u64> {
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
        let v = eval_const_span(self.d, self.w, self.facts, tcx, self.def, t0, t1, &skip_syms, 0)?;
        u64::try_from(v).ok()
    }

    /// Expected `usize` type check for a `k::CONST_ARG` node so `array_len` only folds integer `usize` const args
    /// (e.g. `pub type U256 = Uint<{ nlimbs!(256) }>;` in `crypto-bigint`).
    fn const_arg_is_usize(&self, n: u32) -> bool {
        let parent = self.d.c.parsed.ast.parent.as_slice();
        let seg = parent[n as usize];
        let Some(r) = self.paths.get(parent[seg as usize]) else { return false };
        if res::class(r) != res::DEF {
            return false;
        }
        let i = self.d.children(seg).into_iter().take_while(|&c| c != n).filter(|&c| self.d.kind(c) != k::LIFETIME).count();
        self.facts.const_arg_ty(res::payload(r), i) == Some(concorde_ty::consts::ty::UINT0 + 5)
    }

    /// The replacement of the kid `c` (a const, or an error type in a const's place) written by node `n`.
    fn leaf(&mut self, tcx: &mut Tcx, c: u32, n: u32) -> Option<u32> {
        // In an impl's header the value itself where its tokens give it (`const L: usize = 4`): selection compares
        // the impls' const arguments (`impl Print<L> for Deep` and `impl Print<DEPTH> for Deep` are two impls), and
        // matches an unevaluated one with anything.
        let item = |s: &Self, tcx: &mut Tcx| {
            let it = s.const_item(n)?;
            if s.values_only
                && let Some(v) = const_item_value(s.d, s.w, s.facts, tcx, it)
            {
                return Some(usize_value(tcx, v));
            }
            Some(CONST_TAG | tcx.intern_list(&[ck::UNEVAL, it, 0, CONST_ITEM]))
        };
        if c & CONST_TAG == 0 {
            return (tcx.kind(c) == tk::ERROR && self.d.kind(n) == k::TY_PATH).then(|| item(self, tcx)).flatten();
        }
        if is_const_item_uneval(tcx, c) {
            if self.values_only {
                let it = tcx.list(c & !CONST_TAG)[1];
                if let Some(v) = const_item_value(self.d, self.w, self.facts, tcx, it) {
                    return Some(usize_value(tcx, v));
                }
            }
            return None;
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
                if (self.d.kind(n) == k::ARRAY_LEN || self.const_arg_is_usize(n))
                    && let Some(v) = self.array_len(tcx, n)
                {
                    return Some(usize_value(tcx, v));
                }
                if let Some(v) = self.impl_len_const(tcx, n) {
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

    pub(super) fn walk_kid(&mut self, tcx: &mut Tcx, c: u32, m: u32) -> u32 {
        match self.leaf(tcx, c, m) {
            Some(x) => x,
            None if c & CONST_TAG == 0 => self.walk(tcx, c, m),
            None => c,
        }
    }

    pub(super) fn walk(&mut self, tcx: &mut Tcx, t: u32, n: u32) -> u32 {
        if t == 0 || t & CONST_TAG != 0 || t as usize >= tcx.n_ents() {
            return t;
        }
        if !has_candidate_with_memo(tcx, t, self.memo) && !(self.values_only && has_const_item_uneval(tcx, t, 0)) {
            return t;
        }
        let d = self.d;
        let mut n = n;
        while d.kind(n) == k::TY_PAREN {
            let Some(c) = kids_iter(d, n).next() else { break };
            n = c;
        }
        if tcx.kind(t) == tk::ERROR
            && let Some(p) = self.qself_shorthand(tcx, n)
        {
            return p;
        }
        let path_res = (d.kind(n) == k::TY_PATH).then(|| self.paths.get(n)).flatten();
        if let Some(rs) = path_res {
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
        match (tcx.kind(t), d.kind(n)) {
            (tk::SLICE, k::TY_SLICE) | (tk::PTR_CONST | tk::PTR_MUT, k::TY_PTR) => {
                let Some(m) = kids_iter(d, n).next() else { return t };
                let c = tcx.ent(t)[1];
                let nc = self.walk_kid(tcx, c, m);
                return if nc == c { t } else { tcx.rebuild(t, &[nc]) };
            }
            (tk::REF | tk::REF_MUT, k::TY_REF) => {
                let Some(m) = kids_iter(d, n).find(|&c| d.kind(c) != k::LIFETIME) else { return t };
                let c = tcx.ent(t)[1];
                let nc = self.walk_kid(tcx, c, m);
                return if nc == c { t } else { tcx.rebuild(t, &[nc]) };
            }
            _ => {}
        }
        let syn: Vec<u32> = match (tcx.kind(t), d.kind(n)) {
            (tk::ARRAY, k::TY_ARRAY) | (tk::TUPLE, k::TY_TUPLE) => d.children(n),
            (tk::FN_PTR, k::TY_FN) => d
                .children(n)
                .into_iter()
                .filter(|&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&d.kind(c)))
                .collect(),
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
            (tk::DYN, k::TY_DYN | k::TY_PATH) => {
                let l = tcx.list(tcx.ent(t)[1]);
                let parts = concorde_ty::solve_cpu::tcx::dyn_parts(l);
                // The principal trait need not be first (`dyn Send + Fn(..)`), and a bare trait path is itself the bound.
                let principal = |c| {
                    self.paths
                        .get(c)
                        .is_some_and(|r| res::class(r) == res::DEF && res::payload(r) == parts.principal)
                };
                let bound = if d.kind(n) == k::TY_PATH {
                    principal(n).then_some(n)
                } else {
                    d.children(n).into_iter().find(|&c| d.kind(c) == k::TRAIT_BOUND && principal(c))
                };
                let Some(seg) = bound.and_then(|b| last_path_seg(d, b)) else { return t };
                if d.flags(seg) & k::F_PAREN_ARGS != 0 {
                    // `Fn(A, B) -> R` stores one tuple arg `(A, B)` plus `Output = R` (defaulting to `()`).
                    let (&[args], &[_, ret]) = (&l[parts.args], &l[parts.binds]) else { return t };
                    let (inputs, output) = paren_bound_tys(d, seg);
                    let new_args = self.walk_paren_inputs(tcx, args, inputs);
                    let new_ret = output.map_or(ret, |m| self.walk_kid(tcx, ret, m));
                    return if (new_args, new_ret) == (args, ret) {
                        t
                    } else {
                        tcx.rebuild(t, &[new_args, new_ret])
                    };
                }
                let l = l.to_vec();
                let written = d.children(seg);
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
        let mut new: Option<Vec<u32>> = None;
        let is_adt = tcx.kind(t) == tk::ADT;
        for (i, &c) in kids.iter().enumerate() {
            if let Some(&m) = syn.get(i) {
                if m != u32::MAX {
                    let nc = self.walk_kid(tcx, c, m);
                    if nc != c {
                        new.get_or_insert_with(|| kids.clone())[i] = nc;
                    }
                }
            } else if is_adt {
                let prefix_changed = new.is_some();
                let cand = if c & CONST_TAG != 0 {
                    is_expr(tcx, c)
                } else {
                    prefix_changed || has_candidate_with_memo(tcx, c, self.memo)
                };
                if cand
                    && path_res.is_none_or(|rs| res::class(rs) == res::DEF && res::payload(rs) == tcx.ent(t)[1])
                    && let Some(dt) = param_default_of(self.facts, tcx.ent(t)[1], i as u32)
                    && if c & CONST_TAG != 0 {
                        dt & CONST_TAG != 0 && !is_expr(tcx, dt)
                    } else {
                        dt & CONST_TAG == 0 && !has_candidate_with_memo(tcx, dt, self.memo)
                    }
                {
                    let args_before = new.as_deref().unwrap_or(&kids);
                    let nc = tcx.subst(dt, &args_before[..i]);
                    if nc != c {
                        new.get_or_insert_with(|| kids.clone())[i] = nc;
                    }
                }
            }
        }
        match new {
            Some(ref new) => tcx.rebuild(t, new),
            None => t,
        }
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
        subst_alias(tcx, self.facts, alias, at, ng, &explicit, self.memo)
    }

    pub(super) fn walk_trait_args(&mut self, tcx: &mut Tcx, args: &[u32], n: u32) -> Vec<u32> {
        let syn = seg_type_args(self.d, n);
        let mut new = args.to_vec();
        for (i, &c) in args.iter().enumerate().skip(1) {
            let Some(&m) = syn.get(i - 1) else { break };
            new[i] = self.walk_kid(tcx, c, m);
        }
        new
    }

    /// Pairs tuple elements with written paren-bound input types, reusing the syntax buffer for rewritten types.
    fn walk_paren_inputs(&mut self, tcx: &mut Tcx, tup: u32, mut inputs: Vec<u32>) -> u32 {
        if tup & CONST_TAG != 0 || tcx.kind(tup) != tk::TUPLE {
            return tup;
        }
        let list = tcx.ent(tup)[1];
        if tcx.list(list).len() != inputs.len() {
            return tup;
        }
        for (i, node) in inputs.iter_mut().enumerate() {
            let elem = tcx.list(list)[i];
            *node = self.walk_kid(tcx, elem, *node);
        }
        if tcx.list(list) == inputs { tup } else { tcx.tuple(&inputs) }
    }

    pub(super) fn walk_bound_args(&mut self, tcx: &mut Tcx, args: &[u32], b: u32, ws: Option<u32>) -> Vec<u32> {
        let old_self = args.first().copied();
        let (mut out, explicit_end) = if let Some(seg) = paren_bound_seg(self.d, b) {
            let mut args = args.to_vec();
            if let Some(tup) = args.get_mut(1) {
                let (inputs, _) = paren_bound_tys(self.d, seg);
                *tup = self.walk_paren_inputs(tcx, *tup, inputs);
            }
            let len = args.len();
            (args, len)
        } else {
            let syn_len = seg_type_args(self.d, b).len();
            (self.walk_trait_args(tcx, args, b), 1 + syn_len)
        };
        if let Some(ws_node) = ws
            && !out.is_empty()
            && is_cand_arg_memo(tcx, out[0], self.memo)
        {
            let new_self = self.walk_kid(tcx, out[0], ws_node);
            out[0] = new_self;
            if Some(new_self) != old_self {
                for arg in out.iter_mut().skip(explicit_end) {
                    if Some(*arg) == old_self {
                        *arg = new_self;
                    }
                }
            }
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
    memo: &mut Vec<u8>,
) -> Option<u32> {
    if explicit.len() > ng {
        return None;
    }
    let mut args = Vec::with_capacity(ng);
    args.extend_from_slice(explicit);
    for i in explicit.len()..ng {
        let dt = param_default_of(facts, alias, i as u32)?;
        if is_cand_arg_memo(tcx, dt, memo) {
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

/// The components of a def's type and their syntax: `(type, type node)`. Skips walking fn parameter syntax for
/// non-candidate parameter types (`memo[t] == 1`) when no rewritten impl `Self` replacement is active.
fn components(
    d: &Dump<'_>,
    tcx: &Tcx,
    kind: u32,
    node: u32,
    t: u32,
    memo: &[u8],
    has_self_ty: bool,
) -> Vec<(u32, Option<u32>)> {
    if matches!(kind, dk::FN | dk::ASSOC_FN) {
        let ins = tcx.list(tcx.ent(t)[1]);
        let (ins, ret) = (&ins[1..ins.len() - 1], ins[ins.len() - 1]);
        let mut v = Vec::with_capacity(ins.len() + 1);
        let any_in_cand = has_self_ty || ins.iter().any(|&it| memo.get(it as usize) != Some(&1));
        if any_in_cand {
            let params = kids_iter(d, node).find(|&c| d.kind(c) == k::PARAMS);
            let mut ps = params.into_iter().flat_map(|p| kids_iter(d, p));
            for &it in ins {
                let p = ps.next();
                let tn = if !has_self_ty && memo.get(it as usize) == Some(&1) {
                    None
                } else {
                    p.and_then(|p| kids_iter(d, p).filter(|&c| is_type(d.kind(c))).last())
                };
                v.push((it, tn));
            }
        } else {
            for &it in ins {
                v.push((it, None));
            }
        }
        let ret_node = if !has_self_ty && memo.get(ret as usize) == Some(&1) {
            None
        } else {
            kids_iter(d, node).find(|&c| is_type(d.kind(c)))
        };
        v.push((ret, ret_node));
        return v;
    }
    // An impl's type is its self type, its last type child (after the trait's path).
    if kind == dk::IMPL {
        return vec![(t, kids_iter(d, node).filter(|&c| is_type(d.kind(c))).last())];
    }
    // Tuple struct / tuple variant fields have the type node directly as `def.node`.
    if is_type(d.kind(node)) {
        return vec![(t, Some(node))];
    }
    vec![(t, kids_iter(d, node).find(|&c| is_type(d.kind(c))))]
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
    const KINDS: [u32; 9] =
        [dk::FIELD, dk::FN, dk::ASSOC_FN, dk::TY_ALIAS, dk::ASSOC_TY, dk::CONST, dk::ASSOC_CONST, dk::STATIC, dk::IMPL];
    const KINDS_MASK: u32 = {
        let mut m = 0u32;
        let mut i = 0;
        while i < KINDS.len() {
            assert!(KINDS[i] < 32);
            m |= 1u32 << KINDS[i];
            i += 1;
        }
        m
    };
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
                if st != 0 && (memo.get(st as usize) == Some(&2) || has_const_item_uneval(tcx_ref, st, 0)) {
                    self_recs.entry(r.def).or_default().push(ri);
                }
            }
            if r.tref != 0
                && r.tref != u32::MAX
                && tcx_ref.list(r.tref).iter().skip(1).any(|&a| {
                    if a & CONST_TAG != 0 {
                        is_expr(tcx_ref, a) || is_const_item_uneval(tcx_ref, a)
                    } else {
                        memo.get(a as usize) == Some(&2) || has_const_item_uneval(tcx_ref, a, 0)
                    }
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
            if def.kind < 32 && (KINDS_MASK >> def.kind) & 1 != 0 && id < ty_of.len() {
                let t = ty_of[id];
                if t != 0
                    && (t as usize) < tcx_ref.n_ents()
                    && (!matches!(def.kind, dk::FN | dk::ASSOC_FN) || tcx_ref.kind(t) == tk::FN_PTR)
                    && (memo.get(t as usize) == Some(&2) || (def.kind == dk::IMPL && has_const_item_uneval(tcx_ref, t, 0)))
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
                                tcx_ref.list(p.a).iter().any(|&x| is_cand_arg_ro(tcx_ref, x, memo))
                            }
                            concorde_ty::consts::pk::PROJ => {
                                is_cand_arg_ro(tcx_ref, p.a, memo) || is_cand_arg_ro(tcx_ref, p.b, memo)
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
        std::thread::scope(|sc| {
            let th_impls = sc.spawn(scan_impls);
            let mut it = defs_slice.chunks(per);
            let first = it.next().unwrap();
            let hs: Vec<_> = it
                .map(|ch| {
                    sc.spawn(move || filter_defs(ch, ty_of, pred_first, pred_count, preds, tcx_ref, memo))
                })
                .collect();
            let (mut cands, mut pred_cands) =
                filter_defs(first, ty_of, pred_first, pred_count, preds, tcx_ref, memo);
            for h in hs {
                let (c, pc) = h.join().expect("anon cands chunk");
                cands.extend(c);
                pred_cands.extend(pc);
            }
            let impl_maps = th_impls.join().expect("anon impl_maps");
            (impl_maps, (cands, pred_cands))
        })
    } else {
        (scan_impls(), filter_defs(defs_slice, ty_of, pred_first, pred_count, preds, tcx_ref, memo))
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
                           memo: &mut Vec<u8>,
                           impl_self: &mut concorde_cpu::FxMap<u32, (u32, u32)>,
                           sites: &mut Vec<(u32, u32)>,
                           trefs: &mut Vec<(usize, u32)>|
     -> bool {
        let t = w.ty_of[def.id as usize];
        let fnlike = matches!(def.kind, dk::FN | dk::ASSOC_FN);
        // `self`, `&self`, `&mut self` of an item of a rewritten impl (no type node to walk).
        let self_ty = (def.kind == dk::ASSOC_FN).then(|| impl_self.get(&w.parent(def.id)).copied()).flatten();
        let comps = components(dump, tcx, def.kind, def.node, t, memo.as_slice(), self_ty.is_some());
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
        let values_only = def.kind == dk::IMPL;
        let mut rw = Rw {
            d: dump,
            paths: &paths,
            w,
            def: def.id,
            sites: vec![],
            values_only,
            args_def: generics,
            args_cache: None,
            impl_self,
            facts,
            memo,
        };
        let mut new_parts = Vec::with_capacity(comps.len());
        let mut changed_part = false;
        for (ct, node) in comps {
            let nct = match (node, self_ty) {
                (Some(n), _) => rw.walk(tcx, ct, n),
                (None, Some((old, new))) if ct == old => new,
                (None, Some((old, new))) if matches!(tcx.kind(ct), tk::REF | tk::REF_MUT) && tcx.ent(ct)[1] == old => {
                    let mut kids = vec![];
                    tcx.kids(ct, &mut kids);
                    let kids: Vec<u32> = kids.into_iter().map(|c| if c == old { new } else { c }).collect();
                    tcx.rebuild(ct, &kids)
                }
                _ => ct,
            };
            changed_part |= nct != ct;
            new_parts.push(nct);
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
        let nt = if !changed_part {
            t
        } else if fnlike {
            tcx.rebuild(t, &new_parts)
        } else {
            new_parts[0]
        };
        if nt != t {
            w.ty_of[def.id as usize] = nt;
            // An impl's self type is also its record's, and the first argument of its trait ref.
            if def.kind == dk::IMPL {
                impl_self.insert(def.id, (t, nt));
                let update_rec = |rec: &mut concorde_ty::solve_cpu::world::ImplRec, tcx: &mut Tcx, memo: &mut Vec<u8>| {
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
                        update_rec(&mut w.impls[ri], tcx, memo);
                    }
                } else if let Some(ris) = tref_recs.get(&def.id) {
                    for &ri in ris {
                        update_rec(&mut w.impls[ri], tcx, memo);
                    }
                } else {
                    for rec in w.impls.iter_mut().filter(|r| r.def == def.id) {
                        update_rec(rec, tcx, memo);
                    }
                }
            }
            return true;
        }
        false
    };
    {
        let _s = concorde_cpu::trace::span("anon rewrite: aliases");
        for _ in 0..4 {
            let mut changed = false;
            for &def in &aliases {
                if !has_candidate_with_memo(tcx, w.ty_of[def.id as usize], &mut cand_memo) {
                    continue;
                }
                if rewrite_one(def, w, tcx, &mut cand_memo, &mut impl_self, &mut sites, &mut trefs) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
    {
        let _s = concorde_cpu::trace::span("anon rewrite: impl_cands");
        for &def in &impl_cands {
            rewrite_one(def, w, tcx, &mut cand_memo, &mut impl_self, &mut sites, &mut trefs);
        }
    }
    {
        let _s = concorde_cpu::trace::span("anon rewrite: cands");
        for &def in cands.iter().filter(|d| !matches!(d.kind, dk::TY_ALIAS | dk::IMPL)) {
            rewrite_one(def, w, tcx, &mut cand_memo, &mut impl_self, &mut sites, &mut trefs);
        }
    }
    {
        let _s = concorde_cpu::trace::span("anon rewrite: pred_bound_consts");
        pred_bound_consts(dump, &paths, facts, w, tcx, &impl_self, &mut cand_memo, &pred_cands, &mut sites);
    }
    {
        let _s = concorde_cpu::trace::span("anon rewrite: shorthand_proj_trefs");
        rewrite_shorthand_proj_trefs(w, tcx, &mut cand_memo, &tref_recs);
    }
    {
        let _s = concorde_cpu::trace::span("anon rewrite: opaque_bound_consts");
        opaque_bound_consts(dump, &paths, facts, w, tcx, &mut cand_memo, &mut sites);
    }
    drop(sp);
    sites.extend_from_slice(discr_sites);
    sites
}

/// Rewrites `tk::ALIAS_PROJ` shorthand projections (`T::Type`) in impl trait refs whose trait arguments came from a
/// `where` clause rewritten by `pred_bound_consts` (e.g. `impl<T> Cast<T, T::Type> for Proj<{ crate::C }> where T: HasField<{ crate::C }>`),
/// clearing `iflag::ERROR` once no unevaluated `CK_UNEVAL(EXPR)` arguments remain.
fn rewrite_shorthand_proj_trefs(
    w: &mut World,
    tcx: &mut Tcx,
    memo: &mut Vec<u8>,
    tref_recs: &concorde_cpu::FxMap<u32, Vec<usize>>,
) {
    fn subst_proj(w: &World, def: u32, tcx: &mut Tcx, memo: &mut Vec<u8>, t: u32, depth: u8) -> u32 {
        if depth > 8 || t == 0 || t & CONST_TAG != 0 || !has_candidate_with_memo(tcx, t, memo) {
            return t;
        }
        if tcx.kind(t) == tk::ALIAS_PROJ {
            let assoc = tcx.ent(t)[1];
            let tr = w.parent(assoc);
            let mut kids = vec![];
            tcx.kids(t, &mut kids);
            for k in &mut kids {
                *k = subst_proj(w, def, tcx, memo, *k, depth + 1);
            }
            if kids.iter().any(|&k| is_cand_arg_memo(tcx, k, memo))
                && let Some(matched) = w.preds_of(def).iter().find_map(|p| {
                    if p.kind != concorde_ty::consts::pk::TRAIT || p.b != tr || !valid_list(tcx, p.a) {
                        return None;
                    }
                    let pa = tcx.list(p.a);
                    if pa.len() != kids.len() || pa.iter().any(|&x| is_cand_arg_memo(tcx, x, memo)) {
                        return None;
                    }
                    kids.iter()
                        .zip(pa)
                        .all(|(&k, &a)| is_cand_arg_memo(tcx, k, memo) || k == a)
                        .then(|| pa.to_vec())
                })
            {
                return tcx.rebuild(t, &matched);
            }
            return tcx.rebuild(t, &kids);
        }
        let mut kids = vec![];
        tcx.kids(t, &mut kids);
        if kids.is_empty() {
            return t;
        }
        let mut changed = false;
        for k in &mut kids {
            let nk = subst_proj(w, def, tcx, memo, *k, depth + 1);
            if nk != *k {
                *k = nk;
                changed = true;
            }
        }
        if changed { tcx.rebuild(t, &kids) } else { t }
    }
    for (&def, ris) in tref_recs {
        for &ri in ris {
            let tref = w.impls[ri].tref;
            if tref == 0 || tref == u32::MAX || !valid_list(tcx, tref) {
                continue;
            }
            let l = tcx.list(tref).to_vec();
            if !l.iter().any(|&x| is_cand_arg_memo(tcx, x, memo)) {
                continue;
            }
            let nl: Vec<u32> = l.iter().map(|&x| subst_proj(w, def, tcx, memo, x, 0)).collect();
            if nl != l {
                let rec = &mut w.impls[ri];
                rec.tref = tcx.intern_list(&nl);
                if nl.iter().all(|&x| !is_cand_arg_memo(tcx, x, memo)) {
                    rec.flags &= !concorde_ty::index::iflag::ERROR;
                }
            }
        }
    }
}

