//! What a call does with loans, read off the callee's signature as written: which inputs' regions reach the output,
//! and which reach the contents of a `&mut` input (its invariant part). Types in the interner have their regions
//! erased, so the relation comes from the header's syntax: lifetimes by name, elided ones by rustc's elision rules,
//! type parameters by name (`fn id<T>(x: T) -> T` passes `x`'s loans on), `Self`, outlives bounds (`'a: 'b`,
//! `T: 'a`), and `impl Trait` outputs capturing by edition.
//!
//! A value's loans sit in two buckets (`TOP`: the regions of its outermost reference; `INNER`: everything else, or all
//! of them for a value that is not a reference). An input written `&'a X` matches the argument's `TOP` with `'a` and
//! its `INNER` with what `X` names; any other input matches the argument's two buckets with all it names.

use crate::cache::SmallU32;
use concorde_syntax::ast as k;
use concorde_ty::solve_cpu::World;

pub use crate::sig_adt::{
    AssocForward, Sigs, assoc_impl_forward_step, assoc_ty_impl_inner_only, assoc_ty_param_index,
    future_adt_output_only_assoc, pin_shared_self_of, self_ref_of, struct_field_buckets, trait_ref_impl_drops_lt,
    trait_tuple_impl_assoc_only,
};
pub(crate) use crate::sig_out::adt_leading_lt_split;
use crate::sig_out::{
    is_impl_future_ret, output_atoms, ref_only_self_lt_split, ref_wrapper_arg_with_extras, single_arg_wrapper_ty,
    single_ref_in_wrapper, tuple_lt_split,
};

pub const TOP: u8 = 0;
pub const INNER: u8 = 1;
/// Both buckets (an input that is not a reference).
pub const ALL: u8 = 2;
/// Callback return-value / iterator-item projection for a by-value `F` parameter (`impl Fn*`, `impl IntoIterator`),
/// kept distinct from `TOP` so passing `&closure` by value reads its return loans without conflating `&collection`.
pub(crate) const CB_VALUE: u8 = 3;
/// Callback return-value / iterator-item projection for a borrowed `&F` / `&mut F` parameter, keeping the callback's
/// return loans distinct from the outer `&F` borrow itself (`fn alias<'a, F: Fn() -> T>(&'a F) -> (&'a F, T)`).
pub(crate) const CB_REF: u8 = 4;
/// The destination "the call's result".
pub const OUT: u8 = 255;

/// `Sig::conds`' entry for a trait's `Self`.
pub const SELF_COND: u32 = u32::MAX - 1;

/// The symbol of `Self`.
pub const SYM_SELF: u32 = concorde_lex::sym::KW_SELF_UPPER;

/// `[source input, source bucket, destination (input or OUT), destination bucket]`.
pub type Flow = [u8; 4];

/// A callee's flows; `known` is false when the signature could not be read (no flows then).
#[derive(Clone, Default, Debug)]
pub struct Sig {
    pub flows: Vec<Flow>,
    /// Per flow: type-parameter symbols (`SELF_COND` for trait `Self`) gating the flow; empty = unconditional.
    pub conds: Vec<Vec<u32>>,
    pub known: bool,
    /// Receiver: 0 none/by-value, 1 `&self`, 2 `&mut self`.
    pub self_ref: u8,
    /// `&[mut] self` on `Adt<'a, Rest...>` does not flow `'a` (`TOP`), only `Rest...` (`INNER`).
    pub self_adt_inner_only: bool,
    /// Dual of `self_adt_inner_only`: only leading `'tcx` (`TOP`) flows, never `INNER`.
    pub self_adt_top_only: bool,
    /// `&[mut] self` lifetime appears only inside `TY_REF` return components (`OUT.TOP` = `&self`, `OUT.INNER` = rest).
    pub self_ref_in_ref_only: bool,
    /// Input bitmask (`0..32`) for `&[mut] Adt<'a, Rest...>` whose leading `'a` never participates in any flow.
    pub arg_adt_inner_only: u32,
    /// Input bitmask (`0..32`) with `cb_out` atoms (`impl Fn*`, `F: Fn*`, or `impl IntoIterator<Item = T>`).
    pub cb_out_inputs: u32,
    /// Flow bitmask (`0..64`) justified strictly by a `F: Fn*(Args) -> Ret` bound (narrowable via closure `param_mask`).
    pub cb_arg_flows: u64,
    /// Return type is `impl Trait<Assoc = T> + 'a`, split into `OUT.TOP = Assoc` and `OUT.INNER = + 'a`.
    pub returns_split_iter: bool,
    /// Bitmask of tuple return elements (`0..8`) that never mention the receiver's leading lifetime (`OUT.INNER` only).
    pub tuple_inner_only_mask: u8,
    /// Input bitmask (`0..32`) whose type requires `'static`.
    pub static_inputs: u32,
    /// `&[mut] self` on `Adt<'a, Rest...>` cleanly splits `'a` (`OUT.TOP`) from `Rest...` (`OUT.INNER`).
    pub self_adt_split_out: bool,
    /// Signature populates both `OUT.TOP` and `OUT.INNER` separately.
    pub returns_split_out: bool,
    /// For `&[mut] self` on `impl<P> Adt<P>` returning `P::Assoc`, the symbol of `Assoc`.
    pub ret_self_assoc_sym: Option<u32>,
    /// Pure polymorphic pass-through with no `&mut` inputs (`TOP -> OUT.TOP`, `INNER -> OUT.INNER`).
    pub is_passthrough: bool,
    /// `async fn` whose `Output` sits strictly in `OUT.TOP` while captures sit in `OUT.INNER`.
    pub returns_split_future: bool,
    /// `&[mut] self` trait method whose return type does not mention the `&self` lifetime and only mentions `Self`
    /// via associated-type projections (`Self::Assoc`), e.g. `Parser::parse(&mut self, i: I) -> IResult<I, Self::Output, Self::Error>`.
    pub self_assoc_only_in_out: bool,
    /// Stronger than `self_assoc_only_in_out`: BOTH the return type AND every `&mut` parameter (`state: &mut Self::PartialState`)
    /// never mention the `&self` lifetime and only mention `Self` via associated-type projections (`Self::Assoc`).
    pub self_assoc_only_everywhere: bool,
    /// `&mut self` method on `impl<'a, 'b, ...> Adt<'a, 'b, ...>` whose impl lifetimes are all pairwise distinct and
    /// unrelated (no outlives bounds between them) and whose non-`self` inputs carry zero regions, so the call cannot
    /// flow loans from one disjoint-lifetime field into another.
    pub self_mut_disjoint_lts: bool,
}

/// The header arena (the merged tree `World::defs[..].node` indexes).
#[derive(Clone, Copy)]
pub struct Arena<'a> {
    pub head: &'a [u32],
    pub size: &'a [u32],
    pub payload: &'a [u32],
    pub sym_static: u32,
    pub sym_anon: u32,
    pub sym_self: u32,
}

#[inline]
pub(crate) fn is_ty(kd: u16) -> bool {
    (k::TY_PATH..=k::TY_TYPEOF).contains(&kd)
}

fn retain_from(out: &mut Vec<u64>, base: usize, keep: impl Fn(u64) -> bool) {
    let mut write = base;
    for read in base..out.len() {
        let a = out[read];
        if keep(a) {
            out[write] = a;
            write += 1;
        }
    }
    out.truncate(write);
}

impl Arena<'_> {
    #[inline]
    pub(crate) fn kind(&self, n: u32) -> u16 {
        self.head.get(n as usize).map_or(0, |h| (h & 0xFFFF) as u16)
    }
    #[inline]
    pub(crate) fn flags(&self, n: u32) -> u32 {
        self.head.get(n as usize).map_or(0, |h| h >> 16)
    }
    #[inline]
    pub(crate) fn payload(&self, n: u32) -> u32 {
        self.payload.get(n as usize).copied().unwrap_or(u32::MAX)
    }
    /// Whether item `node` has a direct `k::ATTR` child whose payload symbol equals `sym`.
    pub fn has_attr(&self, node: u32, sym: u32) -> bool {
        self.kids(node).any(|c| self.kind(c) == k::ATTR && self.payload(c) == sym)
    }
    pub(crate) fn kids(&self, n: u32) -> impl Iterator<Item = u32> + '_ {
        let end = n.saturating_add(self.size.get(n as usize).copied().unwrap_or(1));
        let mut c = n + 1;
        std::iter::from_fn(move || {
            if c >= end || c as usize >= self.size.len() {
                return None;
            }
            let x = c;
            c += self.size[c as usize].max(1);
            Some(x)
        })
    }

    pub(crate) fn strip_parens(&self, mut t: u32) -> u32 {
        while self.kind(t) == k::TY_PAREN {
            match self.kids(t).next() {
                Some(c) => t = c,
                None => break,
            }
        }
        t
    }

    #[inline]
    pub(crate) fn is_plain_ref(&self, t: u32) -> bool {
        self.kind(t) == k::TY_REF && self.flags(t) & k::F_TY_PIN == 0
    }

    /// `(lifetime_node, pointee_node)` of a `k::TY_REF` node.
    pub(crate) fn ref_parts(&self, t: u32) -> (Option<u32>, Option<u32>) {
        let (mut lt, mut inner) = (None, None);
        for c in self.kids(t) {
            if self.kind(c) == k::LIFETIME {
                lt.get_or_insert(c);
            } else {
                inner.get_or_insert(c);
            }
        }
        (lt, inner)
    }

    /// Last `PATH_SEG` of a plain (non-`F_QSELF`, non-`F_PAREN_ARGS`) `TY_PATH` whose earlier segments carry no args.
    pub(crate) fn last_plain_seg(&self, t: u32) -> Option<u32> {
        let t = self.strip_parens(t);
        if self.kind(t) != k::TY_PATH || self.flags(t) & k::F_QSELF != 0 {
            return None;
        }
        let mut last = None;
        for s in self.kids(t).filter(|&c| self.kind(c) == k::PATH_SEG) {
            if let Some(prev) = last
                && self.kids(prev).next().is_some()
            {
                return None;
            }
            last = Some(s);
        }
        let seg = last?;
        (self.flags(seg) & k::F_PAREN_ARGS == 0).then_some(seg)
    }

    /// Calls `f` on every direct generic/assoc argument of `PATH_SEG` `seg`, unwrapping `k::GENERIC_ARGS`.
    pub(crate) fn for_seg_args(&self, seg: u32, mut f: impl FnMut(u32)) {
        for a in self.kids(seg) {
            if self.kind(a) == k::GENERIC_ARGS {
                for c in self.kids(a) {
                    f(c);
                }
            } else {
                f(a);
            }
        }
    }

    pub(crate) fn seg_has_args(&self, seg: u32) -> bool {
        let mut has = false;
        self.for_seg_args(seg, |_| has = true);
        has
    }

    /// Symbol of a single-segment non-`F_QSELF` `TY_PATH` (when `!allow_args`, rejects paren/generic args).
    pub(crate) fn single_seg_sym(&self, t: u32, allow_args: bool) -> Option<u32> {
        let t = self.strip_parens(t);
        if self.kind(t) != k::TY_PATH || self.flags(t) & k::F_QSELF != 0 {
            return None;
        }
        let mut s = self.kids(t).filter(|&c| self.kind(c) == k::PATH_SEG);
        match (s.next(), s.next()) {
            (Some(s0), None) if allow_args || (self.flags(s0) & k::F_PAREN_ARGS == 0 && !self.seg_has_args(s0)) => {
                Some(self.payload(s0))
            }
            _ => None,
        }
    }

    /// `(impl_self_ty, assoc_rhs_ty)` for a trait `IMPL` + `TYPE_ALIAS` associated type item.
    pub(crate) fn trait_impl_assoc_tys(&self, impl_node: u32, assoc_node: u32) -> Option<(u32, u32)> {
        if self.kind(impl_node) != k::IMPL
            || self.flags(impl_node) & k::F_TRAIT == 0
            || self.kind(assoc_node) != k::TYPE_ALIAS
        {
            return None;
        }
        let st = self.kids(impl_node).filter(|&c| is_ty(self.kind(c))).nth(1)?;
        let rhs = self.kids(assoc_node).filter(|&c| is_ty(self.kind(c))).last()?;
        Some((st, rhs))
    }

    /// The `SELF_PARAM` node of function def `def`, if any.
    pub(crate) fn fn_self_param(&self, w: &World, def: u32) -> Option<u32> {
        let node = w.defs.get(def as usize).map_or(u32::MAX, |d| d.node);
        if self.kind(node) != k::FN {
            return None;
        }
        let params = self.kids(node).find(|&c| self.kind(c) == k::PARAMS)?;
        self.kids(params).next().filter(|&p| self.kind(p) == k::SELF_PARAM)
    }

    /// Lifetime and type argument nodes of `PATH_SEG` `seg` (stack-inline for up to 8 each).
    pub(crate) fn seg_lts_tys(&self, seg: u32) -> (SmallU32, SmallU32) {
        let (mut lts, mut tys) = (SmallU32::default(), SmallU32::default());
        self.for_seg_args(seg, |a| match self.kind(a) {
            k::LIFETIME => lts.push(a),
            kd if is_ty(kd) => tys.push(a),
            _ => {}
        });
        (lts, tys)
    }

    /// Higher-ranked lifetime parameter symbols bound by `for<'a, ...>` on a `TRAIT_BOUND`.
    fn bound_lts(&self, b: u32) -> ([u32; 8], usize) {
        let mut out = [0u32; 8];
        let mut n = 0usize;
        for s in self.kids(b) {
            if self.kind(s) == k::BINDER {
                for g in self.kids(s) {
                    if self.kind(g) == k::LIFETIME_PARAM && n < out.len() {
                        out[n] = self.payload(g);
                        n += 1;
                    }
                }
            }
        }
        (out, n)
    }

    /// Visits every `k::TY_IMPL` node in subtree `t` without heap allocation.
    pub(crate) fn for_impls_in(&self, t: u32, mut f: impl FnMut(u32)) {
        let end = t.saturating_add(self.size.get(t as usize).copied().unwrap_or(1)).min(self.head.len() as u32);
        for n in t..end {
            if self.kind(n) == k::TY_IMPL {
                f(n);
            }
        }
    }
}

pub(crate) const A_NAMED: u64 = 1 << 32;
pub(crate) const A_STATIC: u64 = 2 << 32;
pub(crate) const A_ELIDED: u64 = 3 << 32;
pub(crate) const A_PARAM: u64 = 4 << 32;
pub(crate) const A_SELF: u64 = 5 << 32;
/// An output `impl Trait` that captures every input.
pub(crate) const A_ANY: u64 = 6 << 32;

#[inline]
pub(crate) fn is_elided(a: u64) -> bool {
    a & !0xFFFF_FFFF == A_ELIDED
}
#[inline]
pub(crate) fn is_param(a: u64) -> bool {
    a & !0xFFFF_FFFF == A_PARAM
}
#[inline]
pub(crate) fn is_named(a: u64) -> bool {
    a & !0xFFFF_FFFF == A_NAMED
}
#[inline]
fn strip_bound_lts(out: &mut Vec<u64>, base: usize, bound_lts: &[u32]) {
    if !bound_lts.is_empty() {
        retain_from(out, base, |a| !(is_named(a) && bound_lts.contains(&((a & 0xFFFF_FFFF) as u32))));
    }
}

/// The generic scope of a signature: type params, outlives bounds, callback bounds, `Self` atoms.
#[derive(Default)]
pub(crate) struct Scope {
    pub params: Vec<u32>,
    pub outlives: Vec<(u64, u64)>,
    pub cb_outlives: Vec<(u64, u64)>,
    pub static_params: Vec<u64>,
    pub param_trait_bounds: Vec<(u32, u32)>,
    pub self_atoms: Vec<u64>,
    pub self_wrapper: Option<(u64, Vec<u64>, bool)>,
}

/// The walk over one signature.
pub(crate) struct W<'a, 'b> {
    pub ar: Arena<'a>,
    pub sc: &'b Scope,
    pub fresh: u32,
    pub budget: u32,
    pub expanding: [u32; 8],
    pub n_expanding: usize,
}

impl<'a, 'b> W<'a, 'b> {
    pub(crate) fn new(ar: Arena<'a>, sc: &'b Scope, fresh: u32, budget: u32) -> Self {
        Self { ar, sc, fresh, budget, expanding: [0; 8], n_expanding: 0 }
    }

    pub(crate) fn ref_atoms(&mut self, ty_ref: u32) -> (u64, Vec<u64>, bool) {
        let (lt, x) = self.ar.ref_parts(ty_ref);
        let top = self.lifetime(lt);
        let mut inner = vec![];
        if let Some(x) = x {
            self.atoms(x, &mut inner);
        }
        (top, inner, self.ar.flags(ty_ref) & k::F_PTR_MUT != 0)
    }

    pub(crate) fn lifetime(&mut self, lt: Option<u32>) -> u64 {
        match lt.map(|l| self.ar.payload(l)) {
            Some(s) if s == self.ar.sym_static => A_STATIC,
            Some(s) if s != self.ar.sym_anon && s != u32::MAX => A_NAMED | s as u64,
            _ => {
                self.fresh += 1;
                A_ELIDED | self.fresh as u64
            }
        }
    }

    pub(crate) fn use_bound_atoms(&mut self, ub: u32, out: &mut Vec<u64>) {
        let ar = self.ar;
        for c in ar.kids(ub) {
            match ar.kind(c) {
                k::LIFETIME => out.push(self.lifetime(Some(c))),
                k::PATH_SEG => {
                    let s = ar.payload(c);
                    if s == ar.sym_self {
                        out.extend_from_slice(&self.sc.self_atoms);
                    } else if self.sc.params.contains(&s) {
                        out.push(A_PARAM | s as u64);
                    }
                }
                _ => {}
            }
        }
    }

    pub(crate) fn assoc_binding_atoms(&mut self, ab: u32, out: &mut Vec<u64>) {
        let ar = self.ar;
        for c in ar.kids(ab) {
            match ar.kind(c) {
                k::LIFETIME => out.push(self.lifetime(Some(c))),
                kd if is_ty(kd) => self.atoms(c, out),
                _ => {}
            }
        }
    }

    fn trait_bound_atoms(&mut self, b: u32, out: &mut Vec<u64>) {
        let ar = self.ar;
        let (bound_lts, n_bound) = ar.bound_lts(b);
        let base = out.len();
        for s in ar.kids(b).filter(|&s| ar.kind(s) == k::PATH_SEG) {
            self.seg_args(s, out);
        }
        strip_bound_lts(out, base, &bound_lts[..n_bound]);
    }

    /// The atoms type syntax `t` names (lifetimes, type parameters, `Self`'s), into `out`.
    pub(crate) fn atoms(&mut self, t: u32, out: &mut Vec<u64>) {
        if self.budget == 0 {
            return;
        }
        self.budget -= 1;
        let ar = self.ar;
        match ar.kind(t) {
            k::TY_REF => {
                let (lt, inner) = ar.ref_parts(t);
                out.push(self.lifetime(lt));
                if let Some(inner) = inner {
                    self.atoms(inner, out);
                }
            }
            k::TY_PATH => self.path_atoms(t, out),
            k::TY_IMPL | k::TY_DYN => {
                if ar.kind(t) == k::TY_IMPL
                    && let Some(ub) = ar.kids(t).find(|&b| ar.kind(b) == k::USE_BOUND)
                {
                    self.use_bound_atoms(ub, out);
                    return;
                }
                for b in ar.kids(t) {
                    match ar.kind(b) {
                        k::LIFETIME_BOUND => out.push(self.lifetime(Some(b))),
                        k::TRAIT_BOUND => self.trait_bound_atoms(b, out),
                        _ => {}
                    }
                }
            }
            // A fn pointer binds its own regions; what it names of the scope's type parameters still counts.
            k::TY_FN => {
                for c in ar.kids(t).filter(|&c| !matches!(ar.kind(c), k::BINDER | k::ABI)) {
                    let base = out.len();
                    self.atoms(c, out);
                    retain_from(out, base, |a| is_param(a) || a == A_SELF);
                }
            }
            k::TY_SLICE | k::TY_ARRAY | k::TY_TUPLE | k::TY_PAREN => {
                for c in ar.kids(t).filter(|&c| is_ty(ar.kind(c))) {
                    self.atoms(c, out);
                }
            }
            _ => {}
        }
    }

    fn path_atoms(&mut self, t: u32, out: &mut Vec<u64>) {
        let ar = self.ar;
        let fl = ar.flags(t);
        if fl & k::F_QSELF != 0 {
            // `<X as Tr>::Assoc`: what `X` names (a projection's regions come from its self type).
            let mut kids = ar.kids(t);
            if let Some(q) = kids.next() {
                self.atoms(q, out);
            }
            for s in kids {
                if ar.kind(s) == k::PATH_SEG {
                    self.seg_args(s, out);
                }
            }
            return;
        }
        let mut first_param: Option<u32> = None;
        let mut n_segs = 0usize;
        for c in ar.kids(t) {
            if ar.kind(c) != k::PATH_SEG {
                continue;
            }
            if n_segs == 0 {
                let s = ar.payload(c);
                // `T`, `T::Assoc`: the parameter; `Self`, `Self::Item`: what `Self` names.
                if s == ar.sym_self && fl & k::F_GLOBAL == 0 {
                    out.extend_from_slice(&self.sc.self_atoms);
                } else if self.sc.params.contains(&s) && fl & k::F_GLOBAL == 0 {
                    out.push(A_PARAM | s as u64);
                    first_param = Some(s);
                }
            }
            n_segs += 1;
            self.seg_args(c, out);
        }
        // Associated type projection `P::Assoc` (e.g. `I::Output` where `I: SliceIndex<Self>`):
        // its regions may come from `P`'s trait-bound arguments (mirroring `<P as Trait<Args>>::Assoc`).
        if n_segs >= 2
            && let Some(s) = first_param
            && self.n_expanding < self.expanding.len()
            && !self.expanding[..self.n_expanding].contains(&s)
        {
            self.expanding[self.n_expanding] = s;
            self.n_expanding += 1;
            let base = out.len();
            for &(ps, b) in &self.sc.param_trait_bounds {
                if ps == s {
                    self.trait_bound_atoms(b, out);
                }
            }
            retain_from(out, base, |a| !is_elided(a));
            self.n_expanding -= 1;
        }
    }

    fn seg_args(&mut self, s: u32, out: &mut Vec<u64>) {
        let ar = self.ar;
        let fl = ar.flags(s);
        // `Fn(A) -> R`: the inputs are the closure's arguments, not what it holds; only the output counts, and elided
        // lifetimes in `Fn(..) -> &..` are higher-ranked (bound by the `Fn` trait, not free lifetimes of the outer fn).
        if fl & k::F_PAREN_ARGS != 0 {
            if fl & k::F_HAS_RET != 0
                && let Some(r) = ar.kids(s).filter(|&c| is_ty(ar.kind(c))).last()
            {
                let base = out.len();
                self.atoms(r, out);
                retain_from(out, base, |a| !is_elided(a));
            }
            return;
        }
        ar.for_seg_args(s, |a| match ar.kind(a) {
            k::LIFETIME => {
                let x = self.lifetime(Some(a));
                out.push(x);
            }
            k::ASSOC_BINDING => self.assoc_binding_atoms(a, out),
            kd if is_ty(kd) => self.atoms(a, out),
            _ => {}
        });
    }
}

/// One input as written: the atoms its outermost reference's region stands for (`Some` for `&'a X` and `&self`),
/// the atoms of the rest, and whether it is a `&mut`.
#[derive(Default)]
struct Input {
    top: Option<u64>,
    inner: Vec<u64>,
    /// Output/item atoms of an argument-position callback or iterator (`impl Fn*(...) -> R`, `impl IntoIterator<Item = T>`):
    /// only the input's `TOP` bucket (the closure's return-value loans or the iterator's item loans) flows into these
    /// atoms, unless the target is `A_ANY` (opaque `impl Trait` capturing the value itself).
    cb_out: Vec<u64>,
    mutable: bool,
    /// `&self` / `&mut self` / `self: &Self`: the receiver elision picks.
    self_ref: bool,
    /// Bare `self` / `mut self` by value (not `&self`, not `self: Type`): Rust lifetime elision ignores impl
    /// lifetimes on bare by-value `self` when finding the unique input lifetime for elided output lifetimes.
    bare_self: bool,
    /// Argument-position `impl Trait + 'static`.
    is_static: bool,
    /// For `&Adt<'a, Rest...>` / `&mut Adt<'a, Rest...>`, the leading lifetime `'a` of the inner ADT.
    adt_top_in_ref: Option<u64>,
}

impl Input {
    #[inline]
    fn any_atom(&self, f: impl Fn(u64) -> bool) -> bool {
        self.top.is_some_and(&f) || self.inner.iter().any(|&a| f(a)) || self.cb_out.iter().any(|&a| f(a))
    }
}

/// Reads the signature of fn def `def`.
pub fn read(ar: Arena<'_>, w: &World, def: u32, edition_2024: bool) -> Sig {
    read_with_future_syms(ar, w, def, edition_2024, [u32::MAX; 3], [0; 32])
}

/// Reads the signature of fn def `def`, recognizing RPIT/RPITIT `impl [Into]Future<Output = T>` via `future_syms`
/// and omitted leading lifetimes on single-lifetime multi-region ADT parameters (`Import<&'s str, P>`) via
/// `omitted_lt_adt_ntys` (per-parameter expected count of explicit type arguments, or `0`).
pub(crate) fn read_with_future_syms(
    ar: Arena<'_>,
    w: &World,
    def: u32,
    edition_2024: bool,
    future_syms: [u32; 3],
    omitted_lt_adt_ntys: [u8; 32],
) -> Sig {
    let node = w.defs.get(def as usize).map_or(u32::MAX, |d| d.node);
    if ar.kind(node) != k::FN {
        return Sig::default();
    }
    let mut sc = Scope::default();
    gather_generics(ar, node, &mut sc);
    let parent = w.parent(def);
    let pnode = w.defs.get(parent as usize).map_or(u32::MAX, |d| d.node);
    let mut impl_disjoint_lts = false;
    match ar.kind(pnode) {
        k::IMPL => {
            gather_generics(ar, pnode, &mut sc);
            // The self type: the type child after the trait (if any).
            let skip = usize::from(ar.flags(pnode) & k::F_TRAIT != 0);
            if let Some(st) = ar.kids(pnode).filter(|&c| is_ty(ar.kind(c))).nth(skip) {
                let st = ar.strip_parens(st);
                let mut wk = W::new(ar, &sc, 1 << 20, 4096);
                let split = if ar.kind(st) == k::TY_PATH
                    && ar.flags(st) & k::F_QSELF == 0
                    && let Some((ft, extra)) = ref_wrapper_arg_with_extras(ar, st)
                {
                    let (top, mut inner, mutable) = wk.ref_atoms(ft);
                    for ex in extra {
                        wk.atoms(ex, &mut inner);
                    }
                    Some((top, inner, mutable))
                } else {
                    adt_leading_lt_split(&mut wk, st).map(|(top, inner)| (top, inner, false))
                };
                // Anonymous lifetimes (`'_`) in an `impl` header (`impl<'tree> QueryMatch<'_, 'tree>`) desugar to
                // distinct impl-level named lifetime parameters, never fn-level elided output lifetimes.
                let promote_impl_lt = |a: u64| {
                    if is_elided(a) { A_NAMED | (1 << 31) | (a & 0xFFFF_FFFF) } else { a }
                };
                if let Some(seg) = ar.last_plain_seg(st) {
                    let (impl_lts, impl_tys) = ar.seg_lts_tys(seg);
                    if impl_lts.len() >= 2 && impl_tys.is_empty() {
                        let mut promoted: Vec<u64> = Vec::with_capacity(impl_lts.len());
                        let mut ok = true;
                        for &lt in impl_lts.as_slice() {
                            let a = promote_impl_lt(wk.lifetime(Some(lt)));
                            if !is_named(a) || promoted.contains(&a) {
                                ok = false;
                                break;
                            }
                            promoted.push(a);
                        }
                        if ok {
                            impl_disjoint_lts = (0..promoted.len()).all(|i| {
                                (0..promoted.len()).all(|j| i == j || !reaches(&sc, promoted[i], promoted[j]))
                            });
                        }
                    }
                }
                if let Some((top, mut inner, mutable)) = split {
                    let top = promote_impl_lt(top);
                    for a in &mut inner {
                        *a = promote_impl_lt(*a);
                    }
                    let mut all = Vec::with_capacity(1 + inner.len());
                    all.push(top);
                    all.extend_from_slice(&inner);
                    sc.self_atoms = all;
                    sc.self_wrapper = Some((top, inner, mutable));
                } else {
                    let mut v = vec![];
                    wk.atoms(st, &mut v);
                    for a in &mut v {
                        *a = promote_impl_lt(*a);
                    }
                    sc.self_atoms = v;
                }
            }
        }
        k::TRAIT => {
            gather_generics(ar, pnode, &mut sc);
            sc.self_atoms = vec![A_SELF];
        }
        _ => {}
    }
    let ret = if ar.flags(node) & k::F_HAS_RET != 0 {
        let mut seen_params = false;
        ar.kids(node).find(|&c| {
            if ar.kind(c) == k::PARAMS {
                seen_params = true;
                false
            } else {
                seen_params && is_ty(ar.kind(c))
            }
        })
    } else {
        None
    };
    // Extract `F: Fn*(Args...) -> Ret` bounds on generic type parameters:
    // - skip any `F` that appears in the return type (stored callback adapters like `PollFn<F>`, `Map<I, F>`)
    // - `Args -> Ret` edges go into `sc.cb_outlives` (e.g. `Option::map`, `Ref::map`, `RefMut::map_split`)
    // - `Ret` atoms per `F` populate `inp.cb_out` for `f: F` / `f: &mut F` inputs.
    let mut fn_param_rets: Vec<(u32, Vec<u64>)> = vec![];
    let mut cb_outlives: Vec<(u64, u64)> = vec![];
    if !sc.param_trait_bounds.is_empty() {
        let mut wk_cb = W::new(ar, &sc, 1 << 21, 4096);
        let mut ret_raw = vec![];
        if let Some(rt) = ret {
            wk_cb.atoms(rt, &mut ret_raw);
        }
        let mut arg_atoms = vec![];
        for &(ps, b) in &sc.param_trait_bounds {
            if ret_raw.contains(&(A_PARAM | ps as u64)) {
                continue;
            }
            let (bound_lts, n_bound) = ar.bound_lts(b);
            let keep = |a: u64| {
                a != A_STATIC && !is_elided(a) && !(is_named(a) && bound_lts[..n_bound].contains(&((a & 0xFFFF_FFFF) as u32)))
            };
            for s in ar.kids(b) {
                if ar.kind(s) != k::PATH_SEG
                    || ar.flags(s) & (k::F_PAREN_ARGS | k::F_HAS_RET) != (k::F_PAREN_ARGS | k::F_HAS_RET)
                {
                    continue;
                }
                let mut tys = SmallU32::default();
                for c in ar.kids(s).filter(|&c| is_ty(ar.kind(c))) {
                    tys.push(c);
                }
                let Some(&ret_ty) = tys.last() else { continue };
                let mut ret_atoms = vec![];
                wk_cb.atoms(ret_ty, &mut ret_atoms);
                retain_from(&mut ret_atoms, 0, keep);
                if ret_atoms.is_empty() {
                    continue;
                }
                arg_atoms.clear();
                for &ty in &tys[..tys.len() - 1] {
                    wk_cb.atoms(ty, &mut arg_atoms);
                }
                retain_from(&mut arg_atoms, 0, keep);
                for &ra in &ret_atoms {
                    if is_param(ra) {
                        for &aa in &arg_atoms {
                            if aa != ra && !cb_outlives.contains(&(aa, ra)) {
                                cb_outlives.push((aa, ra));
                            }
                        }
                    }
                }
                if let Some(entry) = fn_param_rets.iter_mut().find(|(p, _)| *p == ps) {
                    entry.1.extend_from_slice(&ret_atoms);
                } else {
                    fn_param_rets.push((ps, ret_atoms));
                }
            }
        }
    }
    sc.cb_outlives = cb_outlives;
    let mut wk = W::new(ar, &sc, 0, 8192);
    let mut inputs: Vec<Input> = vec![];
    let mut param_tys = SmallU32::default();
    if let Some(params) = ar.kids(node).find(|&c| ar.kind(c) == k::PARAMS) {
        for p in ar.kids(params) {
            match ar.kind(p) {
                k::SELF_PARAM => {
                    inputs.push(self_input(&mut wk, p));
                    param_tys.push(u32::MAX);
                }
                k::PARAM => {
                    let ty = ar.kids(p).filter(|&x| is_ty(ar.kind(x))).last();
                    let mut inp = ty.map_or_else(Input::default, |t| input_of(&mut wk, t));
                    if let Some(t) = ty
                        && let Some(&expected_ntys) = omitted_lt_adt_ntys.get(inputs.len())
                        && expected_ntys > 0
                    {
                        let st = ar.strip_parens(t);
                        let is_omitted_lt_adt = |node_t: u32| {
                            ar.last_plain_seg(node_t).is_some_and(|seg| {
                                let (lts, tys) = ar.seg_lts_tys(seg);
                                lts.is_empty() && tys.len() == expected_ntys as usize
                            })
                        };
                        if inp.top.is_none() && is_omitted_lt_adt(st) {
                            inp.top = Some(wk.lifetime(None));
                        } else if inp.top.is_some()
                            && inp.adt_top_in_ref.is_none()
                            && ar.is_plain_ref(st)
                            && ar.ref_parts(st).1.is_some_and(is_omitted_lt_adt)
                        {
                            inp.adt_top_in_ref = Some(wk.lifetime(None));
                        }
                    }
                    if inp.cb_out.is_empty()
                        && inp.inner.len() == 1
                        && is_param(inp.inner[0])
                        && let Some((_, rets)) =
                            fn_param_rets.iter().find(|(ps, _)| *ps == (inp.inner[0] & 0xFFFF_FFFF) as u32)
                    {
                        inp.cb_out.extend_from_slice(rets);
                    }
                    inputs.push(inp);
                    param_tys.push(ty.unwrap_or(u32::MAX));
                }
                _ => {}
            }
        }
    }
    if wk.budget == 0 || inputs.len() >= OUT as usize {
        return Sig::default();
    }
    let self_ref = match inputs.first() {
        Some(i) if i.self_ref => 1 + i.mutable as u8,
        _ => 0,
    };
    let mut static_inputs = 0u32;
    let mut cb_out_inputs = 0u32;
    for (i, inp) in inputs.iter().enumerate().take(32) {
        let req_static = inp.top == Some(A_STATIC)
            || inp.is_static
            || (inp.top.is_none()
                && !inp.inner.is_empty()
                && inp.inner.iter().all(|&a| a == A_STATIC || sc.static_params.contains(&a)));
        if req_static {
            static_inputs |= 1u32 << i;
        }
        if !inp.cb_out.is_empty() {
            cb_out_inputs |= 1u32 << i;
        }
    }
    let is_async_fn = ar.flags(node) & k::F_ASYNC != 0;
    let has_mut_in = inputs.iter().any(|i| i.mutable);
    if (!is_async_fn && ret.is_none() && !has_mut_in)
        || inputs.iter().all(|i| i.top.is_none() && i.inner.is_empty() && i.cb_out.is_empty())
    {
        return Sig {
            known: true,
            self_ref,
            cb_out_inputs,
            static_inputs,
            returns_split_future: is_async_fn || ret.is_some_and(|rt| is_impl_future_ret(ar, rt, future_syms)),
            ..Sig::default()
        };
    }
    // The elided output lifetime: the receiver's, else the unique lifetime of non-`self` inputs,
    // else the unique lifetime of all inputs, else `A_ANY`.
    let unique_lt = |skip_bare_self: bool| -> Option<u64> {
        let mut found = None;
        for inp in inputs.iter().filter(|i| !(skip_bare_self && i.bare_self)) {
            for &a in inp.top.iter().chain(&inp.inner).chain(&inp.cb_out) {
                if matches!(a & !0xFFFF_FFFF, A_NAMED | A_ELIDED) {
                    match found {
                        None => found = Some(a),
                        Some(prev) if prev != a => return None,
                        _ => {}
                    }
                }
            }
        }
        found
    };
    let elided_to: u64 = inputs
        .iter()
        .find(|i| i.self_ref)
        .and_then(|i| i.top)
        .or_else(|| unique_lt(true))
        .or_else(|| unique_lt(false))
        .unwrap_or(A_ANY);
    // Each flow with what justifies it: `(flow, via_atom, cb_only)` where `via_atom` is a type parameter (or `Self`)
    // it goes through (or 0 = always) and `cb_only` is true when it required a `sc.cb_outlives` callback edge.
    let mut raw: Vec<(Flow, u64, bool)> = vec![];
    let via = |x: u64| if is_param(x) || x == A_SELF { x } else { 0 };
    let push_atom = |raw: &mut Vec<(Flow, u64, bool)>, i: usize, sb: u8, x: u64, a: u64, dst: u8, db: u8| {
        if reaches(&sc, x, a) {
            raw.push(([i as u8, sb, dst, db], via(x), false));
        } else if reaches_cb(&sc, x, a) {
            raw.push(([i as u8, sb, dst, db], via(x), true));
        }
    };
    let push_one_input = |raw: &mut Vec<(Flow, u64, bool)>, i: usize, inp: &Input, a: u64, dst: u8, db: u8| {
        if let Some(t) = inp.top {
            push_atom(raw, i, TOP, t, a, dst, db);
        }
        let sb = if inp.top.is_some() { INNER } else { ALL };
        for &x in &inp.inner {
            push_atom(raw, i, sb, x, a, dst, db);
        }
        let cb_sb = if a == A_ANY {
            ALL
        } else if inp.top.is_some() {
            CB_REF
        } else {
            CB_VALUE
        };
        for &x in &inp.cb_out {
            if reaches(&sc, x, a) {
                raw.push(([i as u8, cb_sb, dst, db], via(x), false));
            }
        }
    };
    let push_flows = |raw: &mut Vec<(Flow, u64, bool)>, a: u64, dst: u8, db: u8, skip: Option<usize>| {
        for (i, inp) in inputs.iter().enumerate() {
            if skip != Some(i) {
                push_one_input(raw, i, inp, a, dst, db);
            }
        }
    };
    let adt_top = if self_ref != 0 { sc.self_wrapper.as_ref().map(|w| w.0) } else { None };
    let adt_inner: Option<&[u64]> = if self_ref != 0 {
        sc.self_wrapper.as_ref().filter(|w| !w.1.is_empty()).map(|w| w.1.as_slice())
    } else {
        None
    };
    let (mut adt_top_used, mut adt_inner_used) = (adt_top.is_none(), adt_inner.is_none());
    let mut arg_adt_used = [false; 32];
    for (i, inp) in inputs.iter().enumerate().take(32) {
        arg_adt_used[i] = inp.adt_top_in_ref.is_none();
    }
    let (mut self_ref_in_ref_only, mut returns_split_iter, mut returns_split_impl_future, mut tuple_inner_only_mask) =
        (false, false, false, 0u8);
    let (mut self_adt_split_out, mut returns_split_out, mut ret_self_assoc_sym, mut is_passthrough) =
        (false, false, None, false);
    let mut self_assoc_only_in_out = false;
    if let Some(rt) = ret {
        let self_lt = if self_ref != 0 { inputs.first().and_then(|i| i.top) } else { None };
        let lead_lt = inputs.first().and_then(|i| i.top);
        let mut_arg_lt = {
            let mut found = None;
            for inp in inputs.iter().skip(1) {
                if inp.mutable && let Some(t) = inp.top {
                    if found.is_none() {
                        found = Some(t);
                    } else {
                        found = None;
                        break;
                    }
                }
            }
            found
        };
        let (otop, oinner) = if let Some((ot, oi, tmask)) = lead_lt
            .and_then(|llt| tuple_lt_split(&mut wk, rt, llt, elided_to))
            .or_else(|| mut_arg_lt.and_then(|mlt| tuple_lt_split(&mut wk, rt, mlt, elided_to)))
        {
            tuple_inner_only_mask = tmask;
            if let Some(slt) = self_lt
                && ref_only_self_lt_split(&mut wk, rt, slt, elided_to).is_some()
            {
                self_ref_in_ref_only = true;
            }
            (ot, oi)
        } else if let Some(slt) = self_lt
            && let Some(split) = ref_only_self_lt_split(&mut wk, rt, slt, elided_to)
        {
            self_ref_in_ref_only = true;
            split
        } else {
            let (ot, oi, split_kind) = output_atoms(&mut wk, rt, elided_to, &sc, edition_2024, future_syms);
            returns_split_iter = split_kind == 1;
            returns_split_impl_future = split_kind == 2;
            (ot, oi)
        };
        if !otop.is_empty() && !oinner.is_empty() {
            returns_split_out = true;
        }
        let in_out = |x: u64| otop.iter().any(|&a| reaches(&sc, x, a)) || oinner.iter().any(|&a| reaches(&sc, x, a));
        if self_ref != 0
            && ar.kind(pnode) == k::TRAIT
            && !self_lt.is_some_and(&in_out)
            && self_only_in_assoc(ar, rt, 0)
        {
            self_assoc_only_in_out = true;
        }
        if let (Some(at), Some(ai)) = (adt_top, adt_inner)
            && !otop.is_empty()
            && !oinner.is_empty()
            && !oinner.iter().any(|&a| reaches(&sc, at, a))
            && !self_lt.is_some_and(|slt| oinner.iter().any(|&a| reaches(&sc, slt, a)))
            && !ai.iter().any(|&x| otop.iter().any(|&a| reaches(&sc, x, a)))
        {
            self_adt_split_out = true;
        }
        if self_ref != 0 && inputs.first().is_some_and(|i| i.inner.len() == 1 && is_param(i.inner[0])) {
            let p_sym = (inputs[0].inner[0] & 0xFFFF_FFFF) as u32;
            let srt = ar.strip_parens(rt);
            if ar.kind(srt) == k::TY_PATH && ar.flags(srt) & k::F_QSELF == 0 {
                let mut segs = ar.kids(srt).filter(|&c| ar.kind(c) == k::PATH_SEG);
                if let (Some(s0), Some(s1), None) = (segs.next(), segs.next(), segs.next())
                    && ar.payload(s0) == p_sym
                {
                    ret_self_assoc_sym = Some(ar.payload(s1));
                }
            }
        }
        adt_top_used |= adt_top.is_some_and(&in_out);
        adt_inner_used |= adt_inner.is_some_and(|ai| ai.iter().any(|&x| in_out(x)));
        for (i, inp) in inputs.iter().enumerate().take(32) {
            arg_adt_used[i] |= inp.adt_top_in_ref.is_some_and(&in_out);
        }
        let push_same = |raw: &mut Vec<(Flow, u64, bool)>, i: u8, a: u64| {
            raw.push(([i, TOP, OUT, TOP], via(a), false));
            raw.push(([i, INNER, OUT, INNER], via(a), false));
        };
        if !returns_split_impl_future
            && oinner.is_empty()
            && !otop.is_empty()
            && otop.iter().all(|&a| is_param(a) || a == A_SELF)
            && inputs.iter().any(|inp| inp.top.is_none() && inp.inner.len() == 1 && otop.contains(&inp.inner[0]))
        {
            is_passthrough = !has_mut_in
                && inputs.iter().all(|inp| {
                    inp.top.is_none()
                        && inp.cb_out.is_empty()
                        && (inp.inner.is_empty() || (inp.inner.len() == 1 && otop.contains(&inp.inner[0])))
                });
            for (i, inp) in inputs.iter().enumerate() {
                if inp.top.is_none() && inp.inner.len() == 1 && otop.contains(&inp.inner[0]) {
                    push_same(&mut raw, i as u8, inp.inner[0]);
                } else {
                    for &a in &otop {
                        push_one_input(&mut raw, i, inp, a, OUT, TOP);
                    }
                }
            }
        } else if !returns_split_impl_future
            && self_ref == 0
            && inputs.first().is_some_and(|i| i.bare_self && i.top.is_none() && i.inner == [A_SELF])
            && otop.len() == 1
            && (is_named(otop[0]) || is_elided(otop[0]))
            && oinner == [A_SELF]
        {
            push_same(&mut raw, 0, A_SELF);
            push_flows(&mut raw, otop[0], OUT, INNER, None);
        } else if !returns_split_impl_future
            && self_ref == 0
            && inputs.first().is_some_and(|i| i.bare_self && i.top.is_some() && i.inner.len() == 1 && is_param(i.inner[0]))
            && otop.len() == 1
            && (is_named(otop[0]) || is_elided(otop[0]))
            && oinner.len() == 2
            && oinner.contains(&inputs[0].inner[0])
            && inputs[0].top.is_some_and(|t0| oinner.contains(&t0))
        {
            push_same(&mut raw, 0, inputs[0].inner[0]);
            for (bucket, atoms) in [(TOP, otop), (INNER, oinner)] {
                for a in atoms {
                    push_flows(&mut raw, a, OUT, bucket, Some(0));
                }
            }
        } else {
            for (bucket, atoms) in [(TOP, otop), (INNER, oinner)] {
                for a in atoms {
                    push_flows(&mut raw, a, OUT, bucket, None);
                }
            }
        }
    }
    if is_async_fn && !returns_split_out {
        // An `async fn` future captures all inputs in `OUT.INNER` until `.await` completes,
        // while `OUT.TOP` holds only the `Output` regions above.
        push_flows(&mut raw, A_ANY, OUT, INNER, None);
    }
    // Into the contents of a `&mut` input: what another input names that the contents name too.
    for (j, inp) in inputs.iter().enumerate() {
        if !inp.mutable {
            continue;
        }
        if let Some(at) = adt_top
            && ((j != 0 && inp.inner.iter().any(|&a| reaches(&sc, at, a)))
                || (j == 0 && inputs.iter().skip(1).any(|o| o.any_atom(|x| reaches(&sc, x, at)))))
        {
            adt_top_used = true;
        }
        if let Some(ai) = adt_inner
            && ((j != 0 && ai.iter().any(|&x| inp.inner.iter().any(|&a| reaches(&sc, x, a))))
                || (j == 0 && inputs.iter().skip(1).any(|o| ai.iter().any(|&y| o.any_atom(|x| reaches(&sc, x, y))))))
        {
            adt_inner_used = true;
        }
        for (idx, inp_k) in inputs.iter().enumerate().take(32) {
            if let Some(at) = inp_k.adt_top_in_ref {
                if (j != idx && inp.inner.iter().any(|&a| reaches(&sc, at, a)))
                    || (j == idx
                        && inputs.iter().enumerate().any(|(i, other)| {
                            i != idx
                                && other.any_atom(|x| {
                                    reaches(&sc, x, at) && !inp_k.inner.iter().any(|&y| y != at && reaches(&sc, x, y))
                                })
                        }))
                {
                    arg_adt_used[idx] = true;
                }
            }
        }
        for &a in &inp.inner {
            let db = if inp.adt_top_in_ref == Some(a) { TOP } else { INNER };
            push_flows(&mut raw, a, j as u8, db, Some(j));
        }
    }
    let self_adt_inner_only = !adt_top_used;
    let self_adt_top_only = !adt_inner_used && !self_adt_inner_only;
    let arg_adt_inner_only =
        arg_adt_used.iter().enumerate().fold(0u32, |m, (i, &used)| if used { m } else { m | (1u32 << i) });
    // Keep direct (`cb_only == false`) and callback-mediated (`cb_only == true`) flows with the same endpoints
    // separate so e.g. `Result::map(self: Result<T, E>, op: F) -> Result<U, E>` checks `carries(E)` independently
    // of `cb_param_mask` on `T -> U` (`rustls::conn::first_handshake_message`).
    raw.sort_unstable_by_key(|&(f, via, cb)| (f, cb, via));
    let mut flows: Vec<Flow> = vec![];
    let mut conds: Vec<Vec<u32>> = vec![];
    let mut cb_arg_flows = 0u64;
    let mut i = 0;
    while i < raw.len() {
        let f = raw[i].0;
        let cb_only = raw[i].2;
        let mut c: Vec<u32> = vec![];
        let mut always = false;
        while i < raw.len() && raw[i].0 == f && raw[i].2 == cb_only {
            match raw[i].1 {
                0 => always = true,
                A_SELF => c.push(SELF_COND),
                x => c.push((x & 0xFFFF_FFFF) as u32),
            }
            i += 1;
        }
        if always {
            c = Vec::new();
        } else {
            c.sort_unstable();
            c.dedup();
        }
        if cb_only && flows.len() < 64 {
            cb_arg_flows |= 1u64 << flows.len();
        }
        flows.push(f);
        conds.push(c);
    }
    if ret_self_assoc_sym.is_some() && flows.iter().any(|f| f[0] == 0 && f[2] != OUT) {
        ret_self_assoc_sym = None;
    }
    let self_assoc_only_everywhere = self_ref != 0
        && ar.kind(pnode) == k::TRAIT
        && (ret.is_none() || self_assoc_only_in_out)
        && {
            let self_lt = inputs.first().and_then(|i| i.top);
            inputs.iter().enumerate().skip(1).all(|(j, inp)| {
                !inp.mutable
                    || (!self_lt.is_some_and(|slt| inp.inner.iter().any(|&a| reaches(&sc, slt, a)))
                        && param_tys
                            .as_slice()
                            .get(j)
                            .copied()
                            .is_some_and(|pt| pt != u32::MAX && self_only_in_assoc(ar, pt, 0)))
            })
        };
    let self_mut_disjoint_lts = self_ref == 2
        && impl_disjoint_lts
        && (static_inputs & 1) == 0
        && inputs.iter().skip(1).all(|inp| inp.top.is_none() && inp.inner.is_empty());
    Sig {
        flows,
        conds,
        known: true,
        self_ref,
        self_adt_inner_only,
        self_adt_top_only,
        self_ref_in_ref_only,
        arg_adt_inner_only,
        cb_out_inputs,
        cb_arg_flows,
        returns_split_iter,
        tuple_inner_only_mask,
        static_inputs,
        self_adt_split_out,
        returns_split_out,
        ret_self_assoc_sym,
        is_passthrough,
        returns_split_future: (is_async_fn && !returns_split_out) || returns_split_impl_future,
        self_assoc_only_in_out,
        self_assoc_only_everywhere,
        self_mut_disjoint_lts,
    }
}

/// True if every occurrence of `Self` inside type AST node `t` is projected through an associated type
/// (`Self::Assoc` or `<Self as Trait>::Assoc`), never bare `Self`.
fn self_only_in_assoc(ar: Arena<'_>, t: u32, depth: u32) -> bool {
    params_only_in_assoc(ar, t, &[ar.sym_self], depth)
}

/// True if every occurrence of any symbol in `syms` inside type AST node `t` is projected through an associated type
/// (`P::Assoc` or `<P as Trait>::Assoc`), never bare `P`.
pub(crate) fn params_only_in_assoc(ar: Arena<'_>, t: u32, syms: &[u32], depth: u32) -> bool {
    if depth > 16 {
        return false;
    }
    let t = ar.strip_parens(t);
    match ar.kind(t) {
        k::TY_PATH => {
            if ar.flags(t) & k::F_QSELF != 0 {
                let mut kids = ar.kids(t);
                let Some(qself) = kids.next() else { return false };
                let qself_is_bare_sym = ar.single_seg_sym(qself, false).is_some_and(|s| syms.contains(&s));
                if !qself_is_bare_sym && !params_only_in_assoc(ar, qself, syms, depth + 1) {
                    return false;
                }
                for seg in kids.filter(|&c| ar.kind(c) == k::PATH_SEG) {
                    let (_, tys) = ar.seg_lts_tys(seg);
                    if !tys.as_slice().iter().all(|&a| params_only_in_assoc(ar, a, syms, depth + 1)) {
                        return false;
                    }
                }
                true
            } else {
                let mut segs = ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG);
                let Some(s0) = segs.next() else { return true };
                let s1 = segs.next();
                if syms.contains(&ar.payload(s0)) && s1.is_none() {
                    return false;
                }
                for seg in std::iter::once(s0).chain(s1).chain(segs) {
                    let (_, tys) = ar.seg_lts_tys(seg);
                    if !tys.as_slice().iter().all(|&a| params_only_in_assoc(ar, a, syms, depth + 1)) {
                        return false;
                    }
                }
                true
            }
        }
        k::TY_TUPLE | k::TY_SLICE | k::TY_ARRAY | k::TY_REF | k::TY_PTR | k::TY_FN | k::TY_PAREN => {
            ar.kids(t).filter(|&c| is_ty(ar.kind(c))).all(|c| params_only_in_assoc(ar, c, syms, depth + 1))
        }
        _ => false,
    }
}

/// Whether `from` reaches `to` using a callback-mediated `Fn*(Args) -> Ret` edge in `sc.cb_outlives`.
fn reaches_cb(sc: &Scope, from: u64, to: u64) -> bool {
    if from == A_STATIC || to == A_STATIC || sc.cb_outlives.is_empty() {
        return false;
    }
    sc.cb_outlives.iter().any(|&(a, b)| reaches(sc, from, a) && reaches(sc, b, to))
}

/// Whether loans in atom `from` reach atom `to`: the same atom, `ANY`, or an outlives chain `from: .. : to`.
pub(crate) fn reaches(sc: &Scope, from: u64, to: u64) -> bool {
    if from == A_STATIC || to == A_STATIC {
        return false;
    }
    if from == to || to == A_ANY {
        return true;
    }
    if sc.outlives.is_empty() {
        return false;
    }
    // Outlives edges, a few steps (stack-inline for <= 16 frontier atoms).
    let mut cur_buf = [0u64; 16];
    let mut next_buf = [0u64; 16];
    cur_buf[0] = from;
    let mut cur_len = 1usize;
    for _ in 0..4 {
        let mut next_len = 0usize;
        for &(a, b) in &sc.outlives {
            if cur_buf[..cur_len].contains(&a) {
                if b == to {
                    return true;
                }
                if next_len < next_buf.len() && !next_buf[..next_len].contains(&b) {
                    next_buf[next_len] = b;
                    next_len += 1;
                }
            }
        }
        if next_len == 0 {
            break;
        }
        cur_buf[..next_len].copy_from_slice(&next_buf[..next_len]);
        cur_len = next_len;
    }
    false
}

fn self_input(wk: &mut W<'_, '_>, p: u32) -> Input {
    let ar = wk.ar;
    let fl = ar.flags(p);
    if fl & k::F_TYPED != 0 {
        return ar.kids(p).filter(|&x| is_ty(ar.kind(x))).last().map_or_else(Input::default, |t| {
            let st = ar.strip_parens(t);
            let mut i = input_of(wk, t);
            i.self_ref = ar.is_plain_ref(st) || single_ref_in_wrapper(wk, st, 0).is_some();
            i
        });
    }
    let inner = wk.sc.self_atoms.clone();
    if fl & k::F_REF != 0 {
        let lt = ar.kids(p).find(|&c| ar.kind(c) == k::LIFETIME);
        Input {
            top: Some(wk.lifetime(lt)),
            inner,
            mutable: fl & k::F_SELF_MUT != 0,
            self_ref: true,
            ..Input::default()
        }
    } else if let Some((top, ref w_inner, mutable)) = wk.sc.self_wrapper {
        Input { top: Some(top), inner: w_inner.clone(), mutable, bare_self: true, ..Input::default() }
    } else {
        Input { inner, bare_self: true, ..Input::default() }
    }
}

fn input_of(wk: &mut W<'_, '_>, t: u32) -> Input {
    let ar = wk.ar;
    let t = ar.strip_parens(t);
    if ar.is_plain_ref(t) {
        let (lt, x) = ar.ref_parts(t);
        let top = wk.lifetime(lt);
        let mut inner = vec![];
        let mut adt_top_in_ref = None;
        if let Some(x) = x {
            let sx = ar.strip_parens(x);
            if let Some((at, _)) = adt_leading_lt_split(wk, sx) {
                adt_top_in_ref = Some(at);
            } else if ar.kind(sx) == k::TY_IMPL {
                'find_lt: for b in ar.kids(sx).filter(|&b| ar.kind(b) == k::TRAIT_BOUND) {
                    for s in ar.kids(b).filter(|&s| ar.kind(s) == k::PATH_SEG && ar.flags(s) & k::F_PAREN_ARGS == 0) {
                        ar.for_seg_args(s, |a| {
                            if adt_top_in_ref.is_none() && ar.kind(a) == k::LIFETIME {
                                adt_top_in_ref = Some(wk.lifetime(Some(a)));
                            }
                        });
                        if adt_top_in_ref.is_some() {
                            break 'find_lt;
                        }
                    }
                }
            } else if matches!(ar.kind(sx), k::TY_SLICE | k::TY_ARRAY)
                && let Some(elem) = ar.kids(sx).find(|&c| is_ty(ar.kind(c))).map(|c| ar.strip_parens(c))
            {
                let ref_node = if ar.is_plain_ref(elem) { Some(elem) } else { single_ref_in_wrapper(wk, elem, 0) };
                if let Some(rn) = ref_node {
                    adt_top_in_ref = Some(wk.lifetime(ar.ref_parts(rn).0));
                }
            }
            wk.atoms(x, &mut inner);
        }
        return Input {
            top: Some(top),
            inner,
            mutable: ar.flags(t) & k::F_PTR_MUT != 0,
            adt_top_in_ref,
            ..Input::default()
        };
    }
    if let Some(ft) = single_ref_in_wrapper(wk, t, 0) {
        let (top, inner, mutable) = wk.ref_atoms(ft);
        return Input { top: Some(top), inner, mutable, ..Input::default() };
    }
    if let Some((top, inner)) = adt_leading_lt_split(wk, t)
        .or_else(|| single_arg_wrapper_ty(ar, t).and_then(|u| adt_leading_lt_split(wk, ar.strip_parens(u))))
    {
        return Input { top: Some(top), inner, ..Input::default() };
    }
    if ar.kind(t) == k::TY_IMPL {
        let (mut inner, mut cb_out, mut is_static) = (vec![], vec![], false);
        for b in ar.kids(t) {
            match ar.kind(b) {
                k::LIFETIME_BOUND => {
                    is_static |= ar.payload(b) == ar.sym_static;
                    inner.push(wk.lifetime(Some(b)));
                }
                k::TRAIT_BOUND => {
                    let (bound_lts, n_bound) = ar.bound_lts(b);
                    let (base_inner, base_cb) = (inner.len(), cb_out.len());
                    for s in ar.kids(b).filter(|&s| ar.kind(s) == k::PATH_SEG) {
                        if ar.flags(s) & k::F_PAREN_ARGS != 0 {
                            wk.seg_args(s, &mut cb_out);
                        } else {
                            ar.for_seg_args(s, |a| match ar.kind(a) {
                                k::ASSOC_BINDING => wk.assoc_binding_atoms(a, &mut cb_out),
                                kd if is_ty(kd) => wk.atoms(a, &mut inner),
                                _ => {}
                            });
                        }
                    }
                    strip_bound_lts(&mut inner, base_inner, &bound_lts[..n_bound]);
                    strip_bound_lts(&mut cb_out, base_cb, &bound_lts[..n_bound]);
                }
                _ => {}
            }
        }
        wk.fresh += 1;
        inner.push(A_PARAM | (1 << 31) | wk.fresh as u64);
        return Input { inner, cb_out, is_static, ..Input::default() };
    }
    let mut inner = vec![];
    wk.atoms(t, &mut inner);
    Input { inner, ..Input::default() }
}

/// Type parameters, lifetime parameters' bounds and where-clauses of item node `item`.
pub(crate) fn gather_generics(ar: Arena<'_>, item: u32, sc: &mut Scope) {
    let mut push_lt_bounds = |lhs: u64, kids: &mut dyn Iterator<Item = u32>, bound_kind: u16| {
        for b in kids {
            if ar.kind(b) == bound_kind {
                let sym = ar.payload(b);
                if sym == ar.sym_static {
                    if lhs & !0xFFFF_FFFF == A_PARAM && !sc.static_params.contains(&lhs) {
                        sc.static_params.push(lhs);
                    }
                } else {
                    sc.outlives.push((lhs, A_NAMED | sym as u64));
                }
            }
        }
    };
    for c in ar.kids(item) {
        if ar.kind(c) == k::GENERICS || ar.kind(c) == k::WHERE {
            for g in ar.kids(c) {
                match ar.kind(g) {
                    k::LIFETIME_PARAM | k::WHERE_LIFETIME => {
                        push_lt_bounds(A_NAMED | ar.payload(g) as u64, &mut ar.kids(g), k::LIFETIME);
                    }
                    k::TYPE_PARAM => {
                        let s = ar.payload(g);
                        sc.params.push(s);
                        sc.param_trait_bounds.extend(ar.kids(g).filter(|&b| ar.kind(b) == k::TRAIT_BOUND).map(|b| (s, b)));
                        push_lt_bounds(A_PARAM | s as u64, &mut ar.kids(g), k::LIFETIME_BOUND);
                    }
                    k::WHERE_TYPE => {
                        let mut kids = ar.kids(g).filter(|&x| ar.kind(x) != k::BINDER);
                        let Some(s) = kids.next().and_then(|bt| ar.single_seg_sym(bt, true)) else { continue };
                        sc.param_trait_bounds.extend(ar.kids(g).filter(|&b| ar.kind(b) == k::TRAIT_BOUND).map(|b| (s, b)));
                        push_lt_bounds(A_PARAM | s as u64, &mut kids, k::LIFETIME_BOUND);
                    }
                    _ => {}
                }
            }
        }
    }
}
