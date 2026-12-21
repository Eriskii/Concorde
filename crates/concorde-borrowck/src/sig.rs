//! What a call does with loans, read off the callee's signature as written: which inputs' regions reach the output,
//! and which reach the contents of a `&mut` input (its invariant part). Types in the interner have their regions
//! erased, so the relation comes from the header's syntax: lifetimes by name, elided ones by rustc's elision rules,
//! type parameters by name (`fn id<T>(x: T) -> T` passes `x`'s loans on), `Self`, outlives bounds (`'a: 'b`,
//! `T: 'a`), and `impl Trait` outputs capturing by edition.
//!
//! A value's loans sit in two buckets (`TOP`: the regions of its outermost reference; `INNER`: everything else, or all
//! of them for a value that is not a reference). An input written `&'a X` matches the argument's `TOP` with `'a` and
//! its `INNER` with what `X` names; any other input matches the argument's two buckets with all it names.

use concorde_syntax::ast as k;
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::FxMap;

pub const TOP: u8 = 0;
pub const INNER: u8 = 1;
/// Both buckets (an input that is not a reference).
pub const ALL: u8 = 2;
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
    /// Per flow: the type parameters (symbols; `SELF_COND` for a trait's `Self`) it goes through when it goes only
    /// through type parameters: it carries loans only if one of them is instantiated with a type that can hold one.
    /// Empty: always.
    pub conds: Vec<Vec<u32>>,
    pub known: bool,
    /// The receiver: 0 none or by value, 1 `&self`, 2 `&mut self`.
    pub self_ref: u8,
    /// True for a `&self`/`&mut self` method on a multi-region ADT `Adt<'a, Rest...>` (e.g. `At<'a, 'tcx>`,
    /// `TypeVariableTable<'a, 'tcx>`, `OccupiedEntry<'a, T>`) whose signature does not flow the leading
    /// borrow lifetime `'a` into its output or any `&mut` argument (only `Rest...` from `INNER`).
    pub self_adt_inner_only: bool,
    /// Dual of `self_adt_inner_only` for `<'tcx, 'a>` ADTs (`SimplifyMatch<'tcx, 'a>`, `ReplacementVisitor<'tcx, 'll>`):
    /// true when the signature never flows the `INNER` region group (`'a`), only the leading lifetime (`'tcx` in `TOP`).
    pub self_adt_top_only: bool,
    /// True for a `&self`/`&mut self` method whose return type only uses `&self`'s outer lifetime inside
    /// `TY_REF` components (e.g. `InterpResult<'tcx, Either<MPlaceTy<'tcx>, (&mut Immediate, TyAndLayout<'tcx>, Local)>>`),
    /// with `&self` placed in `OUT.TOP` and all other regions (`'tcx`) in `OUT.INNER`.
    pub self_ref_in_ref_only: bool,
    /// Bitmask of input indices `0..32` that appear as a flow source (`flow[0]`) in `flows`.
    pub reads_inputs: u32,
    /// Bitmask of input indices `0..32` that are `&Adt<'a, Rest...>` or `&mut Adt<'a, Rest...>` whose leading
    /// borrow lifetime `'a` never participates in any flow (so borrowing the argument uses `BorrowRead::InnerOnly`).
    pub arg_adt_inner_only: u32,
    /// Bitmask of input indices `0..32` with `cb_out` atoms (`impl Fn*(...) -> R` or `impl IntoIterator<Item = T>`).
    pub cb_out_inputs: u32,
    /// True when the return type is `impl Iterator<Item = T> + 'a` (or similar `TY_IMPL` with `ASSOC_BINDING`),
    /// split into `OUT.TOP = Item` and `OUT.INNER = + 'a`.
    pub returns_split_iter: bool,
    /// For a tuple return type `(E_0, ..., E_{m-1})` whose leading receiver lifetime `'a` (`OUT.TOP`) appears in
    /// some elements but not others (e.g. `OccupiedEntry::remove(self) -> (T, VacantEntry<'a, T, A>)`), bit `k`
    /// is set when element `k` only mentions `OUT.INNER` (never `'a`).
    pub tuple_inner_only_mask: u8,
    /// Bitmask of input indices `0..32` whose type requires `'static` (e.g. `f: F where F: 'static`, `x: &'static T`).
    pub static_inputs: u32,
    /// True for a `&self`/`&mut self` method on `Adt<'a, Rest...>` whose return type cleanly separates `'a`
    /// (`OUT.TOP`) from `Rest...` (`OUT.INNER`), e.g. `LocalTableInContext<'a, V>::get(&self, id) -> Option<&'a V>`.
    pub self_adt_split_out: bool,
    /// True when the signature populates both `OUT.TOP` and `OUT.INNER` separately (so the returned value holds
    /// a split-bucket representation, e.g. a type alias `UnificationTable<'_, 'tcx, K>`).
    pub returns_split_out: bool,
    /// For a `&self`/`&mut self` method on `impl<P> Adt<P>` returning `P::Assoc` (e.g. `UnificationTable::new_key -> S::Key`),
    /// the symbol of `Assoc` so the call site can check whether `P::Assoc` drops `&`/`&mut` args of `P`.
    pub ret_self_assoc_sym: Option<u32>,
    /// True for a pure polymorphic pass-through with no `&mut` inputs (`race`, `or`, `zip`, `FutureExt::or`, `Pin::new_unchecked`)
    /// where every loan-carrying input passes `TOP -> OUT.TOP` and `INNER -> OUT.INNER` unchanged.
    pub is_passthrough: bool,
    /// True for an `async fn` whose `Output` does not split into `OUT.INNER`, so 100% of `Output` loans sit in `OUT.TOP`.
    pub returns_split_future: bool,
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
fn is_ty(kd: u16) -> bool {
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
    fn kind(&self, n: u32) -> u16 {
        self.head.get(n as usize).map_or(0, |h| (h & 0xFFFF) as u16)
    }
    #[inline]
    fn flags(&self, n: u32) -> u32 {
        self.head.get(n as usize).map_or(0, |h| h >> 16)
    }
    #[inline]
    fn payload(&self, n: u32) -> u32 {
        self.payload.get(n as usize).copied().unwrap_or(u32::MAX)
    }
    /// Whether item `node` has a direct `k::ATTR` child whose payload symbol equals `sym`.
    pub fn has_attr(&self, node: u32, sym: u32) -> bool {
        self.kids(node).any(|c| self.kind(c) == k::ATTR && self.payload(c) == sym)
    }
    fn kids(&self, n: u32) -> impl Iterator<Item = u32> + '_ {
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

    fn strip_parens(&self, mut t: u32) -> u32 {
        while self.kind(t) == k::TY_PAREN {
            match self.kids(t).next() {
                Some(c) => t = c,
                None => break,
            }
        }
        t
    }

    /// `(lifetime_node, pointee_node)` of a `k::TY_REF` node.
    fn ref_parts(&self, t: u32) -> (Option<u32>, Option<u32>) {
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
}

const A_NAMED: u64 = 1 << 32;
const A_STATIC: u64 = 2 << 32;
const A_ELIDED: u64 = 3 << 32;
const A_PARAM: u64 = 4 << 32;
const A_SELF: u64 = 5 << 32;
/// An output `impl Trait` that captures every input.
const A_ANY: u64 = 6 << 32;

/// The generic scope of a signature: type parameter names, lifetime outlives edges, what `Self` names.
#[derive(Default)]
struct Scope {
    params: Vec<u32>,
    /// `a: b` edges (atoms).
    outlives: Vec<(u64, u64)>,
    /// Type-parameter atoms (`A_PARAM | sym`) bounded by `'static` (e.g. `F: Send + 'static`).
    static_params: Vec<u64>,
    /// `(param_sym, trait_bound_node)` from generic params and `where P: Trait<Args>` bounds,
    /// used when expanding associated type projections like `I::Output` (e.g. `I: SliceIndex<Self>`).
    param_trait_bounds: Vec<(u32, u32)>,
    /// The atoms `Self` stands for (an impl's self type), or `[A_SELF]` (a trait).
    self_atoms: Vec<u64>,
    /// If an impl's self type is a single-reference wrapper (e.g. `impl<T> Option<&T>` or `impl<T> Option<&mut T>`),
    /// `(top_lt, inner_atoms, mutable)` so by-value `self` splits `TOP` (the outer `&`) from `INNER` (`T`).
    self_wrapper: Option<(u64, Vec<u64>, bool)>,
}

/// The walk over one signature.
struct W<'a, 'b> {
    ar: Arena<'a>,
    sc: &'b Scope,
    fresh: u32,
    budget: u32,
    expanding: [u32; 8],
    n_expanding: usize,
}

impl W<'_, '_> {
    fn lifetime(&mut self, lt: Option<u32>) -> u64 {
        match lt.map(|l| self.ar.payload(l)) {
            Some(s) if s == self.ar.sym_static => A_STATIC,
            Some(s) if s != self.ar.sym_anon && s != u32::MAX => A_NAMED | s as u64,
            _ => {
                self.fresh += 1;
                A_ELIDED | self.fresh as u64
            }
        }
    }

    fn use_bound_atoms(&mut self, ub: u32, out: &mut Vec<u64>) {
        let ar = self.ar;
        for c in ar.kids(ub) {
            match ar.kind(c) {
                k::LIFETIME => {
                    let a = self.lifetime(Some(c));
                    out.push(a);
                }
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

    fn trait_bound_atoms(&mut self, b: u32, out: &mut Vec<u64>) {
        let ar = self.ar;
        let mut bound_lts = [0u32; 8];
        let mut n_bound = 0usize;
        for s in ar.kids(b) {
            if ar.kind(s) == k::BINDER {
                for g in ar.kids(s) {
                    if ar.kind(g) == k::LIFETIME_PARAM && n_bound < bound_lts.len() {
                        bound_lts[n_bound] = ar.payload(g);
                        n_bound += 1;
                    }
                }
            }
        }
        let base = out.len();
        for s in ar.kids(b) {
            if ar.kind(s) == k::PATH_SEG {
                self.seg_args(s, out);
            }
        }
        if n_bound > 0 {
            retain_from(out, base, |a| {
                !(a & !0xFFFF_FFFF == A_NAMED && bound_lts[..n_bound].contains(&((a & 0xFFFF_FFFF) as u32)))
            });
        }
    }

    /// The atoms type syntax `t` names (lifetimes, type parameters, `Self`'s), into `out`.
    fn atoms(&mut self, t: u32, out: &mut Vec<u64>) {
        if self.budget == 0 {
            return;
        }
        self.budget -= 1;
        let ar = self.ar;
        match ar.kind(t) {
            k::TY_REF => {
                let (lt, inner) = ar.ref_parts(t);
                let a = self.lifetime(lt);
                out.push(a);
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
                        k::LIFETIME_BOUND => {
                            let a = self.lifetime(Some(b));
                            out.push(a);
                        }
                        k::TRAIT_BOUND => self.trait_bound_atoms(b, out),
                        _ => {}
                    }
                }
            }
            // A fn pointer binds its own regions; what it names of the scope's type parameters still counts.
            k::TY_FN => {
                for c in ar.kids(t) {
                    let kd = ar.kind(c);
                    if kd != k::BINDER && kd != k::ABI {
                        let base = out.len();
                        self.atoms(c, out);
                        retain_from(out, base, |a| a & !0xFFFF_FFFF == A_PARAM || a == A_SELF);
                    }
                }
            }
            // A raw pointer holds no region a loan is tracked through.
            k::TY_PTR => {}
            k::TY_SLICE | k::TY_ARRAY | k::TY_TUPLE | k::TY_PAREN => {
                for c in ar.kids(t) {
                    if is_ty(ar.kind(c)) {
                        self.atoms(c, out);
                    }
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
            retain_from(out, base, |a| a & !0xFFFF_FFFF != A_ELIDED);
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
                retain_from(out, base, |a| a & !0xFFFF_FFFF != A_ELIDED);
            }
            return;
        }
        for a in ar.kids(s) {
            match ar.kind(a) {
                k::LIFETIME => {
                    let x = self.lifetime(Some(a));
                    out.push(x);
                }
                k::ASSOC_BINDING | k::GENERIC_ARGS => {
                    for c in ar.kids(a) {
                        match ar.kind(c) {
                            k::LIFETIME => {
                                let x = self.lifetime(Some(c));
                                out.push(x);
                            }
                            kd if is_ty(kd) => self.atoms(c, out),
                            _ => {}
                        }
                    }
                }
                kd if is_ty(kd) => self.atoms(a, out),
                _ => {}
            }
        }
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

/// Reads the signature of fn def `def`.
pub fn read(ar: Arena<'_>, w: &World, def: u32, edition_2024: bool) -> Sig {
    let node = w.defs.get(def as usize).map_or(u32::MAX, |d| d.node);
    if ar.kind(node) != k::FN {
        return Sig::default();
    }
    let mut sc = Scope::default();
    gather_generics(ar, node, &mut sc);
    let parent = w.parent(def);
    let pnode = w.defs.get(parent as usize).map_or(u32::MAX, |d| d.node);
    match ar.kind(pnode) {
        k::IMPL => {
            gather_generics(ar, pnode, &mut sc);
            // The self type: the type child after the trait (if any).
            let skip = usize::from(ar.flags(pnode) & k::F_TRAIT != 0);
            if let Some(st) = ar.kids(pnode).filter(|&c| is_ty(ar.kind(c))).nth(skip) {
                let st = ar.strip_parens(st);
                let mut wk = W { ar, sc: &sc, fresh: 1 << 20, budget: 4096, expanding: [0; 8], n_expanding: 0 };
                if ar.kind(st) == k::TY_PATH
                    && ar.flags(st) & k::F_QSELF == 0
                    && let Some(ft) = single_ref_wrapper_arg(ar, st)
                {
                    let (lt, x) = ar.ref_parts(ft);
                    let top = wk.lifetime(lt);
                    let mut inner = vec![];
                    if let Some(x) = x {
                        wk.atoms(x, &mut inner);
                    }
                    let mut all = Vec::with_capacity(1 + inner.len());
                    all.push(top);
                    all.extend_from_slice(&inner);
                    sc.self_atoms = all;
                    sc.self_wrapper = Some((top, inner, ar.flags(ft) & k::F_PTR_MUT != 0));
                } else if let Some((top, inner)) = adt_leading_lt_split(&mut wk, st) {
                    let mut all = Vec::with_capacity(1 + inner.len());
                    all.push(top);
                    all.extend_from_slice(&inner);
                    sc.self_atoms = all;
                    sc.self_wrapper = Some((top, inner, false));
                } else {
                    let mut v = vec![];
                    wk.atoms(st, &mut v);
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
    let mut wk = W { ar, sc: &sc, fresh: 0, budget: 8192, expanding: [0; 8], n_expanding: 0 };
    let mut inputs: Vec<Input> = vec![];
    let mut ret = None;
    let mut seen_params = false;
    for c in ar.kids(node) {
        match ar.kind(c) {
            k::PARAMS => {
                seen_params = true;
                for p in ar.kids(c) {
                    match ar.kind(p) {
                        k::SELF_PARAM => inputs.push(self_input(&mut wk, p)),
                        k::PARAM => {
                            let ty = ar.kids(p).filter(|&x| is_ty(ar.kind(x))).last();
                            inputs.push(ty.map_or_else(Input::default, |t| input_of(&mut wk, t)));
                        }
                        _ => {}
                    }
                }
            }
            kd if seen_params && ret.is_none() && is_ty(kd) && ar.flags(node) & k::F_HAS_RET != 0 => ret = Some(c),
            _ => {}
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
    for (i, inp) in inputs.iter().enumerate() {
        if i >= 32 {
            break;
        }
        let req_static = inp.top == Some(A_STATIC)
            || inp.is_static
            || (inp.top.is_none()
                && !inp.inner.is_empty()
                && inp.inner.iter().all(|&a| a == A_STATIC || sc.static_params.contains(&a)));
        if req_static {
            static_inputs |= 1u32 << i;
        }
    }
    let mut cb_out_inputs = 0u32;
    for (i, inp) in inputs.iter().enumerate() {
        if i >= 32 {
            break;
        }
        if !inp.cb_out.is_empty() {
            cb_out_inputs |= 1u32 << i;
        }
    }
    let is_async_fn = ar.flags(node) & k::F_ASYNC != 0;
    let has_mut_in = inputs.iter().any(|i| i.mutable);
    if (ret.is_none() && !has_mut_in)
        || inputs.iter().all(|i| i.top.is_none() && i.inner.is_empty() && i.cb_out.is_empty())
    {
        return Sig {
            flows: vec![],
            conds: vec![],
            known: true,
            self_ref,
            self_adt_inner_only: false,
            self_adt_top_only: false,
            self_ref_in_ref_only: false,
            reads_inputs: 0,
            arg_adt_inner_only: 0,
            cb_out_inputs,
            returns_split_iter: false,
            tuple_inner_only_mask: 0,
            static_inputs,
            self_adt_split_out: false,
            returns_split_out: false,
            ret_self_assoc_sym: None,
            is_passthrough: false,
            returns_split_future: is_async_fn,
        };
    }
    // The elided output lifetime: the receiver's, else the only lifetime of the inputs, else any input's.
    // For bare by-value `self` (e.g. `Diag<'a, G>::with_dcx(mut self, dcx: DiagCtxtHandle<'_>) -> Diag<'_, G>`),
    // Rust lifetime elision picks the unique non-`self` input lifetime when one exists.
    let elided_to: Vec<u64> = match inputs.iter().find(|i| i.self_ref).and_then(|i| i.top) {
        Some(a) => vec![a],
        None => {
            let mut non_self: Vec<u64> = inputs
                .iter()
                .filter(|i| !i.bare_self)
                .flat_map(|i| i.top.iter().chain(i.inner.iter()).chain(i.cb_out.iter()))
                .copied()
                .filter(|&a| matches!(a & !0xFFFF_FFFF, A_NAMED | A_ELIDED))
                .collect();
            non_self.sort_unstable();
            non_self.dedup();
            if non_self.len() == 1 {
                non_self
            } else {
                let mut lts: Vec<u64> = inputs
                    .iter()
                    .flat_map(|i| i.top.iter().chain(i.inner.iter()).chain(i.cb_out.iter()))
                    .copied()
                    .filter(|&a| matches!(a & !0xFFFF_FFFF, A_NAMED | A_ELIDED))
                    .collect();
                lts.sort_unstable();
                lts.dedup();
                if lts.len() == 1 { lts } else { vec![A_ANY] }
            }
        }
    };
    // Each flow with what justifies it: a type parameter (or `Self`) it goes through, or 0 (a lifetime: always).
    let mut raw: Vec<(Flow, u64)> = vec![];
    let via = |x: u64| if x & !0xFFFF_FFFF == A_PARAM || x == A_SELF { x } else { 0 };
    let push_flows = |raw: &mut Vec<(Flow, u64)>, a: u64, dst: u8, db: u8, skip: Option<usize>| {
        for (i, inp) in inputs.iter().enumerate() {
            if skip == Some(i) {
                continue;
            }
            if let Some(t) = inp.top
                && reaches(&sc, t, a)
            {
                raw.push(([i as u8, TOP, dst, db], via(t)));
            }
            let sb = if inp.top.is_some() { INNER } else { ALL };
            for &x in &inp.inner {
                if reaches(&sc, x, a) {
                    raw.push(([i as u8, sb, dst, db], via(x)));
                }
            }
            let cb_sb = if a == A_ANY { ALL } else { TOP };
            for &x in &inp.cb_out {
                if reaches(&sc, x, a) {
                    raw.push(([i as u8, cb_sb, dst, db], via(x)));
                }
            }
        }
    };
    let adt_top = if self_ref != 0 { sc.self_wrapper.as_ref().map(|w| w.0) } else { None };
    let adt_inner: Option<&[u64]> = if self_ref != 0 {
        sc.self_wrapper.as_ref().filter(|w| !w.1.is_empty()).map(|w| w.1.as_slice())
    } else {
        None
    };
    let mut adt_top_used = adt_top.is_none();
    let mut adt_inner_used = adt_inner.is_none();
    let mut arg_adt_used = [false; 32];
    for (i, inp) in inputs.iter().enumerate().take(32) {
        if inp.adt_top_in_ref.is_none() {
            arg_adt_used[i] = true;
        }
    }
    let mut self_ref_in_ref_only = false;
    let mut returns_split_iter = false;
    let mut tuple_inner_only_mask = 0u8;
    let mut self_adt_split_out = false;
    let mut returns_split_out = false;
    let mut ret_self_assoc_sym = None;
    let mut is_passthrough = false;
    if let Some(rt) = ret {
        let self_lt = if self_ref != 0 { inputs.first().and_then(|i| i.top) } else { None };
        let lead_lt = inputs.first().and_then(|i| i.top);
        let (otop, oinner) = if let Some(slt) = self_lt
            && let Some(split) = ref_only_self_lt_split(&mut wk, rt, slt, &elided_to)
        {
            self_ref_in_ref_only = true;
            split
        } else if let Some(llt) = lead_lt
            && let Some((ot, oi, tmask)) = tuple_lt_split(&mut wk, rt, llt, &elided_to)
        {
            tuple_inner_only_mask = tmask;
            (ot, oi)
        } else {
            let (ot, oi, split_iter) = output_atoms(&mut wk, rt, &elided_to, &sc, edition_2024);
            returns_split_iter = split_iter;
            (ot, oi)
        };
        if !otop.is_empty() && !oinner.is_empty() {
            returns_split_out = true;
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
        // Detect `fn m(&[mut] self, ...) -> P::Assoc` on `impl<P> Adt<P>` where `P` is the sole atom of `self.inner`.
        if self_ref != 0
            && inputs.first().is_some_and(|i| i.inner.len() == 1 && i.inner[0] & !0xFFFF_FFFF == A_PARAM)
        {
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
        if let Some(at) = adt_top
            && (otop.iter().any(|&a| reaches(&sc, at, a)) || oinner.iter().any(|&a| reaches(&sc, at, a)))
        {
            adt_top_used = true;
        }
        if let Some(ai) = adt_inner
            && ai.iter().any(|&x| {
                otop.iter().any(|&a| reaches(&sc, x, a)) || oinner.iter().any(|&a| reaches(&sc, x, a))
            })
        {
            adt_inner_used = true;
        }
        for (i, inp) in inputs.iter().enumerate().take(32) {
            if let Some(at) = inp.adt_top_in_ref
                && (otop.iter().any(|&a| reaches(&sc, at, a)) || oinner.iter().any(|&a| reaches(&sc, at, a)))
            {
                arg_adt_used[i] = true;
            }
        }
        if oinner.is_empty()
            && !otop.is_empty()
            && otop.iter().all(|&a| a & !0xFFFF_FFFF == A_PARAM || a == A_SELF)
            && inputs.iter().any(|inp| inp.top.is_none() && inp.inner.len() == 1 && otop.contains(&inp.inner[0]))
        {
            // Pure polymorphic pass-through (`fn id<T>(x: T) -> T`, `Pin::new_unchecked(p: Ptr) -> Pin<Ptr>`,
            // `poll_fn(f: F) -> PollFn<F>`, `iter::zip(a: A, b: B) -> Zip<A, B>`): preserve `TOP -> TOP` and
            // `INNER -> INNER` separately for each passed-through type parameter.
            is_passthrough = !has_mut_in
                && inputs.iter().all(|inp| {
                    (inp.top.is_none() && inp.inner.is_empty() && inp.cb_out.is_empty())
                        || (inp.top.is_none() && inp.inner.len() == 1 && inp.cb_out.is_empty() && otop.contains(&inp.inner[0]))
                });
            for (i, inp) in inputs.iter().enumerate() {
                if inp.top.is_none() && inp.inner.len() == 1 && otop.contains(&inp.inner[0]) {
                    let a = inp.inner[0];
                    raw.push(([i as u8, TOP, OUT, TOP], via(a)));
                    raw.push(([i as u8, INNER, OUT, INNER], via(a)));
                } else {
                    for &a in &otop {
                        if let Some(t) = inp.top
                            && reaches(&sc, t, a)
                        {
                            raw.push(([i as u8, TOP, OUT, TOP], via(t)));
                        }
                        let sb = if inp.top.is_some() { INNER } else { ALL };
                        for &x in &inp.inner {
                            if reaches(&sc, x, a) {
                                raw.push(([i as u8, sb, OUT, TOP], via(x)));
                            }
                        }
                        let cb_sb = if a == A_ANY { ALL } else { TOP };
                        for &x in &inp.cb_out {
                            if reaches(&sc, x, a) {
                                raw.push(([i as u8, cb_sb, OUT, TOP], via(x)));
                            }
                        }
                    }
                }
            }
        } else if self_ref == 0
            && inputs.first().is_some_and(|i| i.bare_self && i.top.is_none() && i.inner == [A_SELF])
            && otop.len() == 1
            && matches!(otop[0] & !0xFFFF_FFFF, A_NAMED | A_ELIDED)
            && oinner == [A_SELF]
        {
            // By-value wrapper constructor `fn f(self, ...) -> Results<'tcx, Self>`: preserve `self.TOP -> OUT.TOP`
            // and `self.INNER -> OUT.INNER` while placing `'tcx` in `OUT.INNER`.
            raw.push(([0, TOP, OUT, TOP], via(A_SELF)));
            raw.push(([0, INNER, OUT, INNER], via(A_SELF)));
            push_flows(&mut raw, otop[0], OUT, INNER, None);
        } else if self_ref == 0
            && inputs.first().is_some_and(|i| i.bare_self && i.top.is_some() && i.inner.len() == 1 && i.inner[0] & !0xFFFF_FFFF == A_PARAM)
            && otop.len() == 1
            && matches!(otop[0] & !0xFFFF_FFFF, A_NAMED | A_ELIDED)
            && oinner.len() == 2
            && oinner.contains(&inputs[0].inner[0])
            && inputs[0].top.is_some_and(|t0| oinner.contains(&t0))
        {
            // By-value wrapper adapter `Results<'tcx, A>::into_results_cursor<'mir>(self, body: &'mir Body<'tcx>) -> ResultsCursor<'mir, 'tcx, A>`:
            // preserve `self`'s `TOP`/`INNER` split into `OUT.TOP`/`OUT.INNER` alongside `'mir` (`TOP`) and `'tcx` (`INNER`).
            let p = inputs[0].inner[0];
            raw.push(([0, TOP, OUT, TOP], via(p)));
            raw.push(([0, INNER, OUT, INNER], via(p)));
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
    // Into the contents of a `&mut` input: what another input names that the contents name too.
    for (j, inp) in inputs.iter().enumerate() {
        if inp.mutable {
            if let Some(at) = adt_top {
                if j != 0 && inp.inner.iter().any(|&a| reaches(&sc, at, a)) {
                    adt_top_used = true;
                }
                if j == 0
                    && inputs.iter().enumerate().any(|(i, other)| {
                        i != 0
                            && (other.top.is_some_and(|x| reaches(&sc, x, at))
                                || other.inner.iter().any(|&x| reaches(&sc, x, at))
                                || other.cb_out.iter().any(|&x| reaches(&sc, x, at)))
                    })
                {
                    adt_top_used = true;
                }
            }
            if let Some(ai) = adt_inner {
                if j != 0 && ai.iter().any(|&x| inp.inner.iter().any(|&a| reaches(&sc, x, a))) {
                    adt_inner_used = true;
                }
                if j == 0
                    && inputs.iter().enumerate().any(|(i, other)| {
                        i != 0
                            && ai.iter().any(|&y| {
                                other.top.is_some_and(|x| reaches(&sc, x, y))
                                    || other.inner.iter().any(|&x| reaches(&sc, x, y))
                                    || other.cb_out.iter().any(|&x| reaches(&sc, x, y))
                            })
                    })
                {
                    adt_inner_used = true;
                }
            }
            for (idx, inp_k) in inputs.iter().enumerate().take(32) {
                if let Some(at) = inp_k.adt_top_in_ref {
                    if j != idx && inp.inner.iter().any(|&a| reaches(&sc, at, a)) {
                        arg_adt_used[idx] = true;
                    }
                    if j == idx
                        && inputs.iter().enumerate().any(|(i, other)| {
                            let reaches_at_only = |x: u64| {
                                reaches(&sc, x, at)
                                    && !inp_k
                                        .inner
                                        .iter()
                                        .any(|&y| y != at && reaches(&sc, x, y))
                            };
                            i != idx
                                && (other.top.is_some_and(reaches_at_only)
                                    || other.inner.iter().any(|&x| reaches_at_only(x))
                                    || other.cb_out.iter().any(|&x| reaches_at_only(x)))
                        })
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
    }
    let self_adt_inner_only = !adt_top_used;
    let self_adt_top_only = !adt_inner_used && !self_adt_inner_only;
    let mut arg_adt_inner_only = 0u32;
    for (i, &used) in arg_adt_used.iter().enumerate() {
        if !used {
            arg_adt_inner_only |= 1u32 << i;
        }
    }
    raw.sort_unstable();
    let mut flows: Vec<Flow> = vec![];
    let mut conds: Vec<Vec<u32>> = vec![];
    let mut i = 0;
    while i < raw.len() {
        let f = raw[i].0;
        let mut c: Vec<u32> = vec![];
        let mut always = false;
        while i < raw.len() && raw[i].0 == f {
            match raw[i].1 {
                0 => always = true,
                A_SELF => c.push(SELF_COND),
                x => c.push((x & 0xFFFF_FFFF) as u32),
            }
            i += 1;
        }
        if always {
            c.clear();
        }
        c.sort_unstable();
        c.dedup();
        flows.push(f);
        conds.push(c);
    }
    let mut reads_inputs = 0u32;
    for f in &flows {
        if f[0] < 32 {
            reads_inputs |= 1u32 << f[0];
        }
        if f[0] == 0 && f[2] != OUT {
            ret_self_assoc_sym = None;
        }
    }
    Sig {
        flows,
        conds,
        known: true,
        self_ref,
        self_adt_inner_only,
        self_adt_top_only,
        self_ref_in_ref_only,
        reads_inputs,
        arg_adt_inner_only,
        cb_out_inputs,
        returns_split_iter,
        tuple_inner_only_mask,
        static_inputs,
        self_adt_split_out,
        returns_split_out,
        ret_self_assoc_sym,
        is_passthrough,
        returns_split_future: is_async_fn && !returns_split_out,
    }
}

/// Whether loans in atom `from` reach atom `to`: the same atom, `ANY`, or an outlives chain `from: .. : to`.
fn reaches(sc: &Scope, from: u64, to: u64) -> bool {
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
            i.self_ref = ar.kind(st) == k::TY_REF && ar.flags(st) & k::F_TY_PIN == 0;
            i
        });
    }
    let inner = wk.sc.self_atoms.clone();
    if fl & k::F_REF != 0 {
        let lt = ar.kids(p).find(|&c| ar.kind(c) == k::LIFETIME);
        let top = wk.lifetime(lt);
        Input {
            top: Some(top),
            inner,
            cb_out: vec![],
            mutable: fl & k::F_SELF_MUT != 0,
            self_ref: true,
            bare_self: false,
            is_static: false,
            adt_top_in_ref: None,
        }
    } else if let Some((top, ref w_inner, mutable)) = wk.sc.self_wrapper {
        Input {
            top: Some(top),
            inner: w_inner.clone(),
            cb_out: vec![],
            mutable,
            self_ref: false,
            bare_self: true,
            is_static: false,
            adt_top_in_ref: None,
        }
    } else {
        Input { inner, bare_self: true, ..Input::default() }
    }
}

fn input_of(wk: &mut W<'_, '_>, t: u32) -> Input {
    let ar = wk.ar;
    let t = ar.strip_parens(t);
    if ar.kind(t) == k::TY_REF && ar.flags(t) & k::F_TY_PIN == 0 {
        let (lt, x) = ar.ref_parts(t);
        let top = wk.lifetime(lt);
        let mut inner = vec![];
        let mut adt_top_in_ref = None;
        if let Some(x) = x {
            let sx = ar.strip_parens(x);
            if let Some((at, _)) = adt_leading_lt_split(wk, sx) {
                adt_top_in_ref = Some(at);
            } else if ar.kind(sx) == k::TY_IMPL {
                // `&mut impl Trait<'a, 'tcx>`: extract the leading trait lifetime `'a` so if `'a` never
                // participates in output/mut-arg flows, borrowing the concrete `Adt<'a, 'tcx>` uses `InnerOnly`.
                for b in ar.kids(sx) {
                    if ar.kind(b) != k::TRAIT_BOUND {
                        continue;
                    }
                    for s in ar.kids(b) {
                        if ar.kind(s) != k::PATH_SEG || ar.flags(s) & k::F_PAREN_ARGS != 0 {
                            continue;
                        }
                        for a in ar.kids(s) {
                            match ar.kind(a) {
                                k::LIFETIME => {
                                    adt_top_in_ref = Some(wk.lifetime(Some(a)));
                                    break;
                                }
                                k::GENERIC_ARGS => {
                                    if let Some(l) = ar.kids(a).find(|&c| ar.kind(c) == k::LIFETIME) {
                                        adt_top_in_ref = Some(wk.lifetime(Some(l)));
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                        if adt_top_in_ref.is_some() {
                            break;
                        }
                    }
                    if adt_top_in_ref.is_some() {
                        break;
                    }
                }
            } else if matches!(ar.kind(sx), k::TY_SLICE | k::TY_ARRAY)
                && let Some(elem) = ar.kids(sx).find(|&c| is_ty(ar.kind(c))).map(|c| ar.strip_parens(c))
            {
                if ar.kind(elem) == k::TY_REF && ar.flags(elem) & k::F_TY_PIN == 0 {
                    let (elt, _) = ar.ref_parts(elem);
                    adt_top_in_ref = Some(wk.lifetime(elt));
                } else if let Some(ft) = single_ref_in_wrapper(wk, elem, 0) {
                    let (elt, _) = ar.ref_parts(ft);
                    adt_top_in_ref = Some(wk.lifetime(elt));
                }
            }
            wk.atoms(x, &mut inner);
        }
        return Input {
            top: Some(top),
            inner,
            cb_out: vec![],
            mutable: ar.flags(t) & k::F_PTR_MUT != 0,
            self_ref: false,
            bare_self: false,
            is_static: false,
            adt_top_in_ref,
        };
    }
    // Single-reference wrapper input (e.g. `self: Pin<&mut Self>`, `Option<&T>`, `(Abi, Option<&FnAbi<'tcx>>)`,
    // `Option<(Option<&Place<'tcx>>, Span)>`): split the wrapped reference's outer lifetime into `TOP` and its
    // pointee's regions into `INNER`, matching `output_atoms`.
    if let Some(ft) = single_ref_in_wrapper(wk, t, 0) {
        let (lt, x) = ar.ref_parts(ft);
        let top = wk.lifetime(lt);
        let mut inner = vec![];
        if let Some(x) = x {
            wk.atoms(x, &mut inner);
        }
        return Input {
            top: Some(top),
            inner,
            cb_out: vec![],
            mutable: ar.flags(ft) & k::F_PTR_MUT != 0,
            self_ref: false,
            bare_self: false,
            is_static: false,
            adt_top_in_ref: None,
        };
    }
    // Multi-region ADT input (`CmResolver<'r, 'ra, 'tcx>`, `EnumFinder<'a, 'tcx>`, `OccupiedEntry<'a, T>`):
    // split the leading borrow lifetime into `TOP` and the remaining args into `INNER`, matching `output_atoms`.
    if let Some((top, inner)) = adt_leading_lt_split(wk, t) {
        return Input {
            top: Some(top),
            inner,
            cb_out: vec![],
            mutable: false,
            self_ref: false,
            bare_self: false,
            is_static: false,
            adt_top_in_ref: None,
        };
    }
    // Argument-position `impl Trait`: a fresh type parameter of its own.
    // - `+ 'a` / `+ 'static` lifetime bounds constrain all of the input (`inner`, `ALL`).
    // - `Fn*(...) -> R` return atoms and `ASSOC_BINDING` (`Item = T`) go to `cb_out` so only the closure's
    //   return-value loans or the iterator's item loans (`TOP`) flow out, not non-escaping captures in `INNER`.
    // - Type args (`impl Into<&'a str>`) go to `inner`; bare lifetime args (`impl Diagnostic<'a>`) are trait
    //   parameters (matching `<D: Diagnostic<'a>>`) and do not equate the input's own regions with `'a`.
    if ar.kind(t) == k::TY_IMPL {
        let mut inner = vec![];
        let mut cb_out = vec![];
        let mut is_static = false;
        for b in ar.kids(t) {
            match ar.kind(b) {
                k::LIFETIME_BOUND => {
                    if ar.payload(b) == ar.sym_static {
                        is_static = true;
                    }
                    let a = wk.lifetime(Some(b));
                    inner.push(a);
                }
                k::TRAIT_BOUND => {
                    let mut bound_lts = [0u32; 8];
                    let mut n_bound = 0usize;
                    for s in ar.kids(b) {
                        if ar.kind(s) == k::BINDER {
                            for g in ar.kids(s) {
                                if ar.kind(g) == k::LIFETIME_PARAM && n_bound < bound_lts.len() {
                                    bound_lts[n_bound] = ar.payload(g);
                                    n_bound += 1;
                                }
                            }
                        }
                    }
                    let base_inner = inner.len();
                    let base_cb = cb_out.len();
                    for s in ar.kids(b) {
                        if ar.kind(s) != k::PATH_SEG {
                            continue;
                        }
                        if ar.flags(s) & k::F_PAREN_ARGS != 0 {
                            wk.seg_args(s, &mut cb_out);
                            continue;
                        }
                        for a in ar.kids(s) {
                            match ar.kind(a) {
                                k::ASSOC_BINDING => {
                                    for c in ar.kids(a) {
                                        match ar.kind(c) {
                                            k::LIFETIME => {
                                                let x = wk.lifetime(Some(c));
                                                cb_out.push(x);
                                            }
                                            kd if is_ty(kd) => wk.atoms(c, &mut cb_out),
                                            _ => {}
                                        }
                                    }
                                }
                                k::GENERIC_ARGS => {
                                    for c in ar.kids(a) {
                                        match ar.kind(c) {
                                            k::ASSOC_BINDING => {
                                                for g in ar.kids(c) {
                                                    match ar.kind(g) {
                                                        k::LIFETIME => {
                                                            let x = wk.lifetime(Some(g));
                                                            cb_out.push(x);
                                                        }
                                                        kd if is_ty(kd) => wk.atoms(g, &mut cb_out),
                                                        _ => {}
                                                    }
                                                }
                                            }
                                            kd if is_ty(kd) => wk.atoms(c, &mut inner),
                                            _ => {}
                                        }
                                    }
                                }
                                kd if is_ty(kd) => wk.atoms(a, &mut inner),
                                _ => {}
                            }
                        }
                    }
                    if n_bound > 0 {
                        let strip = |a: u64| {
                            !(a & !0xFFFF_FFFF == A_NAMED
                                && bound_lts[..n_bound].contains(&((a & 0xFFFF_FFFF) as u32)))
                        };
                        retain_from(&mut inner, base_inner, strip);
                        retain_from(&mut cb_out, base_cb, strip);
                    }
                }
                _ => {}
            }
        }
        wk.fresh += 1;
        inner.push(A_PARAM | (1 << 31) | wk.fresh as u64);
        return Input {
            top: None,
            inner,
            cb_out,
            mutable: false,
            self_ref: false,
            bare_self: false,
            is_static,
            adt_top_in_ref: None,
        };
    }
    let mut inner = vec![];
    wk.atoms(t, &mut inner);
    Input {
        top: None,
        inner,
        cb_out: vec![],
        mutable: false,
        self_ref: false,
        bare_self: false,
        is_static: false,
        adt_top_in_ref: None,
    }
}

/// Recursively unwraps single-arg wrapper ADTs (`Pin`, `Option`) and tuples whose other elements carry zero
/// region atoms (e.g. `(ExternAbi, Option<&FnAbi<'tcx>>)`, `Option<(Option<&Place<'tcx>>, Span)>`) to find a
/// unique inner non-pin `TY_REF`.
fn single_ref_in_wrapper(wk: &mut W<'_, '_>, t: u32, depth: u32) -> Option<u32> {
    if depth > 4 {
        return None;
    }
    let ar = wk.ar;
    let t = ar.strip_parens(t);
    if ar.kind(t) == k::TY_PATH && ar.flags(t) & k::F_QSELF == 0 {
        if let Some(ft) = single_ref_wrapper_arg(ar, t) {
            return Some(ft);
        }
        if let Some(inner) = single_arg_wrapper_ty(ar, t) {
            return single_ref_in_wrapper(wk, inner, depth + 1);
        }
        return None;
    }
    if ar.kind(t) == k::TY_TUPLE {
        let mut only_carrying = None;
        let mut probe = vec![];
        for c in ar.kids(t) {
            if !is_ty(ar.kind(c)) {
                continue;
            }
            probe.clear();
            wk.atoms(c, &mut probe);
            if !probe.is_empty() {
                if only_carrying.is_some() {
                    return None;
                }
                only_carrying = Some(c);
            }
        }
        let elem = ar.strip_parens(only_carrying?);
        if ar.kind(elem) == k::TY_REF && ar.flags(elem) & k::F_TY_PIN == 0 {
            return Some(elem);
        }
        return single_ref_in_wrapper(wk, elem, depth + 1);
    }
    None
}

/// If `TY_PATH` `t` has no lifetime args and exactly one type arg, returns that type arg.
fn single_arg_wrapper_ty(ar: Arena<'_>, t: u32) -> Option<u32> {
    let mut last_seg = None;
    for s in ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG) {
        if let Some(prev) = last_seg
            && ar.kids(prev).next().is_some()
        {
            return None;
        }
        last_seg = Some(s);
    }
    let seg = last_seg?;
    if ar.flags(seg) & k::F_PAREN_ARGS != 0 {
        return None;
    }
    let mut only_ty = None;
    for a in ar.kids(seg) {
        match ar.kind(a) {
            k::LIFETIME => return None,
            k::GENERIC_ARGS => {
                for c in ar.kids(a) {
                    match ar.kind(c) {
                        k::LIFETIME => return None,
                        kd if is_ty(kd) => {
                            if only_ty.is_some() {
                                return None;
                            }
                            only_ty = Some(c);
                        }
                        _ => {}
                    }
                }
            }
            kd if is_ty(kd) => {
                if only_ty.is_some() {
                    return None;
                }
                only_ty = Some(a);
            }
            _ => {}
        }
    }
    only_ty
}

/// If `TY_PATH` `t` has no lifetime args and exactly one type arg which is a non-pin `TY_REF` (e.g. `Pin<&mut Self>`,
/// `Option<&mut T>`), returns that `TY_REF` node.
fn single_ref_wrapper_arg(ar: Arena<'_>, t: u32) -> Option<u32> {
    let ft = ar.strip_parens(single_arg_wrapper_ty(ar, t)?);
    (ar.kind(ft) == k::TY_REF && ar.flags(ft) & k::F_TY_PIN == 0).then_some(ft)
}

/// If `t` is a multi-region ADT path `Adt<'a, Rest...>` (no `F_QSELF`, no `F_PAREN_ARGS`, at least one leading
/// lifetime `'a` and at least one additional lifetime/type arg with region atoms), returns `Some((top_lt, inner_atoms))`.
fn adt_leading_lt_split(wk: &mut W<'_, '_>, t: u32) -> Option<(u64, Vec<u64>)> {
    let ar = wk.ar;
    let t = ar.strip_parens(t);
    if ar.kind(t) != k::TY_PATH || ar.flags(t) & k::F_QSELF != 0 {
        return None;
    }
    let mut last_seg = None;
    for s in ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG) {
        if let Some(prev) = last_seg
            && ar.kids(prev).next().is_some()
        {
            return None;
        }
        last_seg = Some(s);
    }
    let seg = last_seg?;
    if ar.flags(seg) & k::F_PAREN_ARGS != 0 {
        return None;
    }
    let mut lts = vec![];
    let mut tys = vec![];
    for a in ar.kids(seg) {
        match ar.kind(a) {
            k::LIFETIME => lts.push(a),
            k::GENERIC_ARGS => {
                for c in ar.kids(a) {
                    match ar.kind(c) {
                        k::LIFETIME => lts.push(c),
                        kd if is_ty(kd) => tys.push(c),
                        _ => {}
                    }
                }
            }
            kd if is_ty(kd) => tys.push(a),
            _ => {}
        }
    }
    if lts.is_empty() || (lts.len() < 2 && tys.is_empty()) {
        return None;
    }
    let top = wk.lifetime(Some(lts[0]));
    let mut inner = vec![];
    for &lt in &lts[1..] {
        inner.push(wk.lifetime(Some(lt)));
    }
    for &ty in &tys {
        wk.atoms(ty, &mut inner);
    }
    (!inner.is_empty()).then_some((top, inner))
}

/// If compound return type `rt` (neither a bare `&T` nor a single-ref wrapper `Option<&T>`) uses `&self`'s
/// outer lifetime `slt` *only* on `TY_REF` nodes (never as an ADT/opaque lifetime argument) alongside other
/// regions (`'tcx`), returns `Some(([slt], other_atoms))` so non-ref bindings extracted from `rt` do not
/// inherit `&self`/`&mut self`.
fn ref_only_self_lt_split(
    wk: &mut W<'_, '_>,
    rt: u32,
    slt: u64,
    elided_to: &[u64],
) -> Option<(Vec<u64>, Vec<u64>)> {
    if elided_to != [slt] {
        return None;
    }
    let ar = wk.ar;
    let t = ar.strip_parens(rt);
    if matches!(ar.kind(t), k::TY_REF | k::TY_IMPL | k::TY_DYN) {
        return None;
    }
    if ar.kind(t) == k::TY_PATH
        && ar.flags(t) & k::F_QSELF == 0
        && single_ref_wrapper_arg(ar, t).is_some()
    {
        return None;
    }
    let mut saw_ref_slt = false;
    let mut other = vec![];
    fn walk(
        wk: &mut W<'_, '_>,
        t: u32,
        slt: u64,
        saw_ref_slt: &mut bool,
        other: &mut Vec<u64>,
        depth: u32,
    ) -> bool {
        if depth > 16 || wk.budget == 0 {
            return false;
        }
        wk.budget -= 1;
        let ar = wk.ar;
        let t = ar.strip_parens(t);
        match ar.kind(t) {
            k::TY_REF => {
                let (lt, inner) = ar.ref_parts(t);
                let a = wk.lifetime(lt);
                if a == slt || a & !0xFFFF_FFFF == A_ELIDED {
                    *saw_ref_slt = true;
                } else if a != A_STATIC {
                    other.push(a);
                }
                if let Some(x) = inner {
                    return walk(wk, x, slt, saw_ref_slt, other, depth + 1);
                }
                true
            }
            k::TY_PATH => {
                let fl = ar.flags(t);
                if fl & k::F_QSELF != 0 {
                    return false;
                }
                let mut first = true;
                for c in ar.kids(t) {
                    if ar.kind(c) != k::PATH_SEG {
                        continue;
                    }
                    if ar.flags(c) & k::F_PAREN_ARGS != 0 {
                        return false;
                    }
                    if first {
                        first = false;
                        let s = ar.payload(c);
                        if s == ar.sym_self && fl & k::F_GLOBAL == 0 {
                            return false;
                        }
                        if wk.sc.params.contains(&s) && fl & k::F_GLOBAL == 0 {
                            other.push(A_PARAM | s as u64);
                        }
                    }
                    for a in ar.kids(c) {
                        match ar.kind(a) {
                            k::LIFETIME => {
                                let x = wk.lifetime(Some(a));
                                if x == slt || x & !0xFFFF_FFFF == A_ELIDED {
                                    return false;
                                }
                                if x != A_STATIC {
                                    other.push(x);
                                }
                            }
                            k::GENERIC_ARGS => {
                                for g in ar.kids(a) {
                                    match ar.kind(g) {
                                        k::LIFETIME => {
                                            let x = wk.lifetime(Some(g));
                                            if x == slt || x & !0xFFFF_FFFF == A_ELIDED {
                                                return false;
                                            }
                                            if x != A_STATIC {
                                                other.push(x);
                                            }
                                        }
                                        kd if is_ty(kd) => {
                                            if !walk(wk, g, slt, saw_ref_slt, other, depth + 1) {
                                                return false;
                                            }
                                        }
                                        _ => return false,
                                    }
                                }
                            }
                            kd if is_ty(kd) => {
                                if !walk(wk, a, slt, saw_ref_slt, other, depth + 1) {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    }
                }
                true
            }
            k::TY_TUPLE | k::TY_SLICE | k::TY_ARRAY | k::TY_PAREN => {
                for c in ar.kids(t) {
                    if is_ty(ar.kind(c)) && !walk(wk, c, slt, saw_ref_slt, other, depth + 1) {
                        return false;
                    }
                }
                true
            }
            k::TY_PTR | k::TY_NEVER => true,
            _ => false,
        }
    }
    if walk(wk, t, slt, &mut saw_ref_slt, &mut other, 0) && saw_ref_slt && !other.is_empty() {
        Some((vec![slt], other))
    } else {
        None
    }
}

/// If tuple return type `rt` (`(E_0, ..., E_{m-1})`, `2..=8` elements) uses the receiver's leading borrow
/// lifetime `llt` in some elements (e.g. `VacantEntry<'a, T, A>`) but not others (e.g. `T`), returns
/// `Some(([llt], other_atoms, inner_only_mask))` where bit `k` is set for elements that never mention `llt`.
fn tuple_lt_split(
    wk: &mut W<'_, '_>,
    rt: u32,
    llt: u64,
    elided_to: &[u64],
) -> Option<(Vec<u64>, Vec<u64>, u8)> {
    let ar = wk.ar;
    let t = ar.strip_parens(rt);
    if ar.kind(t) != k::TY_TUPLE {
        return None;
    }
    let mut elems = [0u32; 8];
    let mut n = 0usize;
    for c in ar.kids(t) {
        if is_ty(ar.kind(c)) {
            if n >= 8 {
                return None;
            }
            elems[n] = c;
            n += 1;
        }
    }
    if n < 2 {
        return None;
    }
    let mut mask = 0u8;
    let mut saw_with = false;
    let mut other = vec![];
    for (k, &el) in elems[..n].iter().enumerate() {
        let mut raw = vec![];
        wk.atoms(el, &mut raw);
        let mut has_llt = false;
        for a in raw {
            if a & !0xFFFF_FFFF == A_ELIDED {
                if elided_to.iter().any(|&e| e == llt || e == A_ANY || reaches(wk.sc, llt, e)) {
                    has_llt = true;
                } else {
                    other.extend_from_slice(elided_to);
                }
            } else if a == llt || a == A_ANY || reaches(wk.sc, llt, a) {
                has_llt = true;
            } else if a != A_STATIC {
                other.push(a);
            }
        }
        if has_llt {
            saw_with = true;
        } else {
            mask |= 1u8 << k;
        }
    }
    if saw_with && mask != 0 && !other.is_empty() {
        Some((vec![llt], other, mask))
    } else {
        None
    }
}

/// The output's atoms by bucket `(top, inner, returns_split_iter)`, elided lifetimes replaced by `elided_to`.
fn output_atoms(
    wk: &mut W<'_, '_>,
    rt: u32,
    elided_to: &[u64],
    sc: &Scope,
    edition_2024: bool,
) -> (Vec<u64>, Vec<u64>, bool) {
    let ar = wk.ar;
    let fix = |v: Vec<u64>| -> Vec<u64> {
        let mut o = vec![];
        for a in v {
            if a & !0xFFFF_FFFF == A_ELIDED {
                o.extend_from_slice(elided_to);
            } else {
                o.push(a);
            }
        }
        o
    };
    let t = ar.strip_parens(rt);
    // An `impl Trait` output captures every input in edition 2024 (all lifetimes in scope); before, the type
    // parameters in scope and the lifetimes its bounds name.
    let opaque = |wk: &mut W<'_, '_>, x: u32| -> Vec<u64> {
        if ar.kind(x) == k::TY_IMPL {
            // Precise capturing `impl Tr + use<'a, T>`: only the listed lifetimes and type parameters are captured.
            if let Some(ub) = ar.kids(x).find(|&b| ar.kind(b) == k::USE_BOUND) {
                let mut v = vec![];
                wk.use_bound_atoms(ub, &mut v);
                return v;
            }
            // With a lifetime bound (`impl Tr + 'a`), only that lifetime is what the value needs live (rustc's liveness
            // of opaque types by their item bounds).
            let mut lts = vec![];
            for b in ar.kids(x) {
                if ar.kind(b) == k::LIFETIME_BOUND {
                    lts.push(wk.lifetime(Some(b)));
                }
            }
            if !lts.is_empty() {
                return lts;
            }
        }
        if edition_2024 {
            return vec![A_ANY];
        }
        let mut v = vec![];
        wk.atoms(x, &mut v);
        v.extend(sc.params.iter().map(|&p| A_PARAM | p as u64));
        v.extend_from_slice(&sc.self_atoms);
        v
    };
    if ar.kind(t) == k::TY_IMPL {
        // `impl Iterator<Item = T> + 'a`: keep `Item`'s atoms in `TOP` and the opaque capture bounds in `INNER`
        // so `for x in iter` / `iter.next()` / `alloc_from_iter(iter)` extract `Item` without `'a`.
        let mut assoc_atoms = vec![];
        let mut has_assoc = false;
        for b in ar.kids(t) {
            if ar.kind(b) != k::TRAIT_BOUND {
                continue;
            }
            for s in ar.kids(b) {
                if ar.kind(s) != k::PATH_SEG {
                    continue;
                }
                for a in ar.kids(s) {
                    match ar.kind(a) {
                        k::ASSOC_BINDING => {
                            has_assoc = true;
                            for c in ar.kids(a) {
                                match ar.kind(c) {
                                    k::LIFETIME => assoc_atoms.push(wk.lifetime(Some(c))),
                                    kd if is_ty(kd) => wk.atoms(c, &mut assoc_atoms),
                                    _ => {}
                                }
                            }
                        }
                        k::GENERIC_ARGS => {
                            for c in ar.kids(a) {
                                if ar.kind(c) == k::ASSOC_BINDING {
                                    has_assoc = true;
                                    for g in ar.kids(c) {
                                        match ar.kind(g) {
                                            k::LIFETIME => assoc_atoms.push(wk.lifetime(Some(g))),
                                            kd if is_ty(kd) => wk.atoms(g, &mut assoc_atoms),
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        let v = opaque(wk, t);
        if has_assoc {
            return (fix(assoc_atoms), fix(v), true);
        }
        return (fix(v), vec![], false);
    }
    if ar.kind(t) == k::TY_REF {
        let (lt, x) = ar.ref_parts(t);
        let top = wk.lifetime(lt);
        let mut inner = vec![];
        if let Some(x) = x {
            if ar.kind(x) == k::TY_IMPL {
                inner = opaque(wk, x);
            } else {
                wk.atoms(x, &mut inner);
            }
        }
        return (fix(vec![top]), fix(inner), false);
    }
    // A wrapper like `Option<&'a [mut] T>` or `Result<&'a [mut] T, E>`: keep the wrapped reference's outer lifetime
    // in `TOP` and its pointee's regions in `INNER`, so unwrapping via `?` or `if let Some(r)` preserves `TOP` vs
    // `INNER` (e.g. `self.opt.as_mut()?.next()` does not tie `Iterator::next`'s output to `&mut self.opt`).
    if ar.kind(t) == k::TY_PATH && ar.flags(t) & k::F_QSELF == 0 {
        let mut segs = ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG);
        let mut last_seg = None;
        let mut prev_has_args = false;
        while let Some(s) = segs.next() {
            if let Some(prev) = last_seg {
                if ar.kids(prev).next().is_some() {
                    prev_has_args = true;
                }
            }
            last_seg = Some(s);
        }
        if !prev_has_args
            && let Some(seg) = last_seg
            && ar.flags(seg) & k::F_PAREN_ARGS == 0
        {
            let mut first_ty = None;
            let mut rest_tys = vec![];
            let mut has_lt = false;
            for a in ar.kids(seg) {
                match ar.kind(a) {
                    k::LIFETIME => has_lt = true,
                    k::GENERIC_ARGS => {
                        for c in ar.kids(a) {
                            match ar.kind(c) {
                                k::LIFETIME => has_lt = true,
                                kd if is_ty(kd) => {
                                    if first_ty.is_none() {
                                        first_ty = Some(c);
                                    } else {
                                        rest_tys.push(c);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    kd if is_ty(kd) => {
                        if first_ty.is_none() {
                            first_ty = Some(a);
                        } else {
                            rest_tys.push(a);
                        }
                    }
                    _ => {}
                }
            }
            if !has_lt
                && let Some(ft) = first_ty.map(|x| ar.strip_parens(x))
                && ar.kind(ft) == k::TY_REF
                && ar.flags(ft) & k::F_TY_PIN == 0
            {
                let (lt, x) = ar.ref_parts(ft);
                let mut top = vec![wk.lifetime(lt)];
                let mut inner = vec![];
                if let Some(x) = x {
                    if ar.kind(x) == k::TY_IMPL {
                        inner = opaque(wk, x);
                    } else {
                        wk.atoms(x, &mut inner);
                        for imp in impls_in(ar, x) {
                            inner.extend(opaque(wk, imp));
                        }
                    }
                }
                for rt in rest_tys {
                    wk.atoms(rt, &mut top);
                    for imp in impls_in(ar, rt) {
                        top.extend(opaque(wk, imp));
                    }
                }
                return (fix(top), fix(inner), false);
            }
        }
    }
    // Borrowed-view / iterator outputs like `Iter<'_, T>`, `Enumerated<slice::Iter<'_, T>>`, `Ref<'_, T>`,
    // `Entry<'_, K, V>`, `At<'a, 'tcx>`: keep the leading borrow lifetime in `TOP` and the inner element/context
    // args in `INNER`, so `for` loops (`flow_same`) preserve outer borrow vs element regions separately.
    let mut cur = t;
    for _ in 0..4 {
        cur = ar.strip_parens(cur);
        if ar.kind(cur) != k::TY_PATH || ar.flags(cur) & k::F_QSELF != 0 {
            break;
        }
        let mut last_seg = None;
        let mut prev_has_args = false;
        for s in ar.kids(cur).filter(|&c| ar.kind(c) == k::PATH_SEG) {
            if let Some(prev) = last_seg
                && ar.kids(prev).next().is_some()
            {
                prev_has_args = true;
            }
            last_seg = Some(s);
        }
        let Some(seg) = (!prev_has_args).then_some(last_seg).flatten() else { break };
        if ar.flags(seg) & k::F_PAREN_ARGS != 0 {
            break;
        }
        let mut lts = vec![];
        let mut tys = vec![];
        for a in ar.kids(seg) {
            match ar.kind(a) {
                k::LIFETIME => lts.push(a),
                k::GENERIC_ARGS => {
                    for c in ar.kids(a) {
                        match ar.kind(c) {
                            k::LIFETIME => lts.push(c),
                            kd if is_ty(kd) => tys.push(c),
                            _ => {}
                        }
                    }
                }
                kd if is_ty(kd) => tys.push(a),
                _ => {}
            }
        }
        if lts.is_empty() && tys.len() == 1 {
            cur = tys[0];
            continue;
        }
        if lts.len() == 1 && tys.len() == 1 {
            let outer_lt = wk.lifetime(Some(lts[0]));
            if let Some((inner_top, mut inner_rest)) = adt_leading_lt_split(wk, tys[0])
                && inner_top != outer_lt
                && inner_rest.contains(&outer_lt)
            {
                // Result-alias wrapper like `InterpResult<'tcx, ArrayIterator<'a, 'tcx, ...>>`: keep the inner
                // ADT's leading borrow lifetime `'a` in `TOP` and `'tcx` in `INNER` so `?` preserves the split.
                inner_rest.push(outer_lt);
                return (fix(vec![inner_top]), fix(inner_rest), false);
            }
        }
        if !lts.is_empty() && (lts.len() >= 2 || !tys.is_empty()) {
            let top = vec![wk.lifetime(Some(lts[0]))];
            let mut inner = vec![];
            for &lt in &lts[1..] {
                inner.push(wk.lifetime(Some(lt)));
            }
            for &ty in &tys {
                wk.atoms(ty, &mut inner);
                for imp in impls_in(ar, ty) {
                    inner.extend(opaque(wk, imp));
                }
            }
            if !inner.is_empty() {
                return (fix(top), fix(inner), false);
            }
        }
        break;
    }
    let mut v = vec![];
    wk.atoms(t, &mut v);
    // Nested `impl Trait` (`Option<impl Iterator>`): each as an output `impl`.
    for x in impls_in(ar, t) {
        v.extend(opaque(wk, x));
    }
    (fix(v), vec![], false)
}

/// The `impl Trait` nodes inside type `t`.
fn impls_in(ar: Arena<'_>, t: u32) -> Vec<u32> {
    let end = t + ar.size.get(t as usize).copied().unwrap_or(1);
    (t..end.min(ar.head.len() as u32)).filter(|&n| ar.kind(n) == k::TY_IMPL).collect()
}

/// Type parameters, lifetime parameters' bounds and where-clauses of item node `item`.
fn gather_generics(ar: Arena<'_>, item: u32, sc: &mut Scope) {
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
        match ar.kind(c) {
            k::GENERICS | k::WHERE => {
                for g in ar.kids(c) {
                    match ar.kind(g) {
                        k::LIFETIME_PARAM | k::WHERE_LIFETIME => {
                            push_lt_bounds(A_NAMED | ar.payload(g) as u64, &mut ar.kids(g), k::LIFETIME);
                        }
                        k::TYPE_PARAM => {
                            let s = ar.payload(g);
                            sc.params.push(s);
                            for b in ar.kids(g) {
                                if ar.kind(b) == k::TRAIT_BOUND {
                                    sc.param_trait_bounds.push((s, b));
                                }
                            }
                            push_lt_bounds(A_PARAM | s as u64, &mut ar.kids(g), k::LIFETIME_BOUND);
                        }
                        k::WHERE_TYPE => {
                            let mut kids = ar.kids(g).filter(|&x| ar.kind(x) != k::BINDER);
                            let Some(bt) = kids.next().filter(|&n| ar.kind(n) == k::TY_PATH) else { continue };
                            let mut segs = ar.kids(bt);
                            let (Some(seg0), None) = (segs.next(), segs.next()) else { continue };
                            let s = ar.payload(seg0);
                            for b in ar.kids(g).filter(|&x| ar.kind(x) == k::TRAIT_BOUND) {
                                sc.param_trait_bounds.push((s, b));
                            }
                            push_lt_bounds(A_PARAM | s as u64, &mut kids, k::LIFETIME_BOUND);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
}

/// Per-field region bucket mask for a multi-region struct `S<'a, Rest...>`:
/// - bit 0 (`1`): field mentions the leading borrow group (`'a`, plus any type param that only co-occurs with `'a`)
/// - bit 1 (`2`): field mentions the remaining group (`'tcx` / other lifetimes & type params)
/// - bit 2 (`4`): field is an outer `&'a [mut] T` whose pointee `T` does not mention `'a` (`flow_same` splits `TOP`/`INNER`)
///
/// Returns `None` if `adt` is not a multi-region struct or any field's AST type is unavailable.
pub fn struct_field_buckets(ar: Arena<'_>, w: &World, fields: &[u32], adt: u32) -> Option<Vec<u8>> {
    if fields.is_empty() {
        return None;
    }
    let def_kind = w.kind(adt);
    let owner = if def_kind == concorde_resolve::consts::dk::VARIANT { w.parent(adt) } else { adt };
    let node = w.defs.get(owner as usize).map_or(u32::MAX, |d| d.node);
    if !matches!(ar.kind(node), k::STRUCT | k::ENUM) {
        return None;
    }
    let mut lts: Vec<u32> = vec![];
    for c in ar.kids(node) {
        if ar.kind(c) == k::GENERICS {
            for g in ar.kids(c) {
                if ar.kind(g) == k::LIFETIME_PARAM {
                    lts.push(ar.payload(g));
                }
            }
        }
    }
    let mut sc = Scope::default();
    gather_generics(ar, node, &mut sc);
    if lts.is_empty() || (lts.len() < 2 && sc.params.is_empty()) {
        return None;
    }
    let top_lt = A_NAMED | lts[0] as u64;
    let mut wk = W { ar, sc: &sc, fresh: 0, budget: 4096, expanding: [0; 8], n_expanding: 0 };
    let mut field_tys = Vec::with_capacity(fields.len());
    let mut field_atoms: Vec<Vec<u64>> = Vec::with_capacity(fields.len());
    for &fd in fields {
        let fnode = w.defs.get(fd as usize).map_or(u32::MAX, |d| d.node);
        let fty = ar.strip_parens(ar.kids(fnode).filter(|&c| is_ty(ar.kind(c))).last()?);
        let mut atoms = vec![];
        wk.atoms(fty, &mut atoms);
        field_tys.push(fty);
        field_atoms.push(atoms);
    }
    // When the struct has >= 2 lifetimes (`S<'a, 'tcx, F>`), any type parameter `F` that only ever appears
    // alongside `'a` (e.g. `name: &'a mut F` in `RegionFolder<'a, 'tcx, F>`) belongs to the `TOP` borrow group
    // so `'tcx`-only fields (`region_map: UnordMap<BoundRegion<'tcx>, ...>`) stay cleanly isolated in `INNER`.
    let mut top_atoms = vec![top_lt];
    if lts.len() >= 2 {
        for &p in &sc.params {
            let pa = A_PARAM | p as u64;
            let mut seen = false;
            let mut only_with_top = true;
            for atoms in &field_atoms {
                if atoms.contains(&pa) {
                    seen = true;
                    if !atoms.iter().any(|&a| a == top_lt || reaches(&sc, top_lt, a)) {
                        only_with_top = false;
                        break;
                    }
                }
            }
            if seen && only_with_top {
                top_atoms.push(pa);
            }
        }
    }
    let is_top = |a: u64| top_atoms.iter().any(|&t| a == t || reaches(&sc, t, a));
    let mut out = Vec::with_capacity(fields.len());
    for (fty, atoms) in field_tys.into_iter().zip(field_atoms) {
        let has_top = atoms.iter().any(|&a| is_top(a));
        let has_inner = atoms
            .iter()
            .any(|&a| !is_top(a) && a != A_STATIC && matches!(a & !0xFFFF_FFFF, A_NAMED | A_PARAM | A_SELF));
        let mut outer_ref_top = false;
        let mut dyn_fn_top = false;
        let mut outer_ref_inner = false;
        if has_top && has_inner && ar.kind(fty) == k::TY_REF && ar.flags(fty) & k::F_TY_PIN == 0 {
            let (lt, x) = ar.ref_parts(fty);
            if lt.is_some_and(|l| ar.payload(l) == lts[0]) {
                let mut inner_atoms = vec![];
                if let Some(x) = x {
                    let sx = ar.strip_parens(x);
                    if ar.kind(sx) == k::TY_DYN
                        && ar.kids(sx).any(|b| ar.kind(b) == k::LIFETIME_BOUND && ar.payload(b) == lts[0])
                        && ar.kids(sx).any(|b| {
                            ar.kind(b) == k::TRAIT_BOUND
                                && ar.kids(b).any(|s| ar.kind(s) == k::PATH_SEG && ar.flags(s) & k::F_PAREN_ARGS != 0)
                        })
                    {
                        dyn_fn_top = true;
                    } else {
                        wk.atoms(x, &mut inner_atoms);
                        if !inner_atoms.iter().any(|&a| is_top(a)) {
                            outer_ref_top = true;
                        }
                    }
                }
            } else if let Some(l) = lt
                && ar.payload(l) != ar.sym_static
                && let Some(x) = x
            {
                // `&'inner T<'top>` (e.g. `ReplacementVisitor<'tcx, 'll>` where `'tcx` is `TOP` and `'ll` is `INNER`):
                // the outer borrow lifetime is in `INNER`, while the pointee only mentions `TOP`.
                let la = wk.lifetime(Some(l));
                if !is_top(la) {
                    let mut pointee_atoms = vec![];
                    wk.atoms(x, &mut pointee_atoms);
                    if !pointee_atoms.iter().any(|&a| {
                        !is_top(a) && a != A_STATIC && matches!(a & !0xFFFF_FFFF, A_NAMED | A_PARAM | A_SELF)
                    }) {
                        outer_ref_inner = true;
                    }
                }
            }
        } else if has_top && has_inner && adt_top_aligned(&mut wk, fty, &is_top, 0) {
            // Multi-region ADT field whose own `TOP`/`INNER` split aligns with the struct's
            // (e.g. `ElaborateDropsCtxt::init_data: InitializationData<'a, 'tcx>`,
            // `InitializationData::inits: ResultsCursor<'a, 'tcx, MaybeInitializedPlaces<'a, 'tcx>>`).
            outer_ref_top = true;
        }
        out.push(
            (has_top as u8)
                | ((has_inner as u8) << 1)
                | ((outer_ref_top as u8) << 2)
                | ((dyn_fn_top as u8) << 3)
                | ((outer_ref_inner as u8) << 4),
        );
    }
    Some(out)
}

/// Whether `fty` is a multi-region ADT `Adt<'a, Rest...>` whose leading lifetime `'a` belongs to `TOP` and
/// whose remaining args either carry no `TOP` atoms or are themselves `adt_top_aligned` (e.g.
/// `ResultsCursor<'a, 'tcx, MaybeInitializedPlaces<'a, 'tcx>>`).
fn adt_top_aligned(wk: &mut W<'_, '_>, fty: u32, is_top: &dyn Fn(u64) -> bool, depth: u32) -> bool {
    if depth > 4 {
        return false;
    }
    let ar = wk.ar;
    let t = ar.strip_parens(fty);
    if ar.kind(t) != k::TY_PATH || ar.flags(t) & k::F_QSELF != 0 {
        return false;
    }
    let mut last_seg = None;
    for s in ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG) {
        if let Some(prev) = last_seg
            && ar.kids(prev).next().is_some()
        {
            return false;
        }
        last_seg = Some(s);
    }
    let Some(seg) = last_seg else { return false };
    if ar.flags(seg) & k::F_PAREN_ARGS != 0 {
        return false;
    }
    let mut lts = vec![];
    let mut tys = vec![];
    for a in ar.kids(seg) {
        match ar.kind(a) {
            k::LIFETIME => lts.push(a),
            k::GENERIC_ARGS => {
                for c in ar.kids(a) {
                    match ar.kind(c) {
                        k::LIFETIME => lts.push(c),
                        kd if is_ty(kd) => tys.push(c),
                        _ => {}
                    }
                }
            }
            kd if is_ty(kd) => tys.push(a),
            _ => {}
        }
    }
    if lts.is_empty() || !is_top(wk.lifetime(Some(lts[0]))) {
        return false;
    }
    for &lt in &lts[1..] {
        if is_top(wk.lifetime(Some(lt))) {
            return false;
        }
    }
    for &ty in &tys {
        let mut atoms = vec![];
        wk.atoms(ty, &mut atoms);
        if atoms.iter().any(|&a| is_top(a)) && !adt_top_aligned(wk, ty, is_top, depth + 1) {
            return false;
        }
    }
    true
}

/// Whether `impl<...> Trait for Adt<'a, Rest...>` has an associated type `assoc_node` (`type Target = ...`
/// for `Deref`, or `type Item = ...` for `Iterator`) that does NOT mention the leading borrow lifetime `'a`
/// (e.g. `Ref<'a, T>`, `MutexGuard<'a, T>`, `LockGuard<'a, T>`, `Builder<'a, 'll, 'tcx>`, `Drain<'a, T>`).
pub fn assoc_ty_impl_inner_only(ar: Arena<'_>, impl_node: u32, assoc_node: u32) -> bool {
    if ar.kind(impl_node) != k::IMPL || ar.flags(impl_node) & k::F_TRAIT == 0 {
        return false;
    }
    if ar.kind(assoc_node) != k::TYPE_ALIAS {
        return false;
    }
    let Some(st) = ar.kids(impl_node).filter(|&c| is_ty(ar.kind(c))).nth(1) else {
        return false;
    };
    let mut sc = Scope::default();
    gather_generics(ar, impl_node, &mut sc);
    let mut wk = W { ar, sc: &sc, fresh: 0, budget: 2048, expanding: [0; 8], n_expanding: 0 };
    let Some((top_lt, _)) = adt_leading_lt_split(&mut wk, st) else {
        return false;
    };
    if !matches!(top_lt & !0xFFFF_FFFF, A_NAMED | A_ELIDED) {
        return false;
    }
    let Some(target_ty) = ar.kids(assoc_node).filter(|&c| is_ty(ar.kind(c))).last() else {
        return false;
    };
    let mut atoms = vec![];
    wk.atoms(target_ty, &mut atoms);
    if top_lt & !0xFFFF_FFFF == A_ELIDED {
        !atoms.iter().any(|&a| a & !0xFFFF_FFFF == A_ELIDED)
    } else {
        !atoms.iter().any(|&a| a == top_lt || reaches(&sc, top_lt, a))
    }
}

/// If `impl<T0, ...> Trait for Adt<A0, A1, ...>` defines `type Assoc = Tk;` where `Tk` is the `pos`-th
/// type argument of `Adt<...>`, returns `Some(pos)` (e.g. `impl<K, V, L> UnificationStoreBase for InPlace<K, V, L>`
/// with `type Key = K;` -> `Some(0)`).
pub fn assoc_ty_param_index(ar: Arena<'_>, impl_node: u32, assoc_node: u32) -> Option<usize> {
    if ar.kind(impl_node) != k::IMPL || ar.flags(impl_node) & k::F_TRAIT == 0 || ar.kind(assoc_node) != k::TYPE_ALIAS {
        return None;
    }
    let rhs = ar.strip_parens(ar.kids(assoc_node).filter(|&c| is_ty(ar.kind(c))).last()?);
    if ar.kind(rhs) != k::TY_PATH || ar.flags(rhs) & k::F_QSELF != 0 {
        return None;
    }
    let mut rsegs = ar.kids(rhs).filter(|&c| ar.kind(c) == k::PATH_SEG);
    let (Some(rseg), None) = (rsegs.next(), rsegs.next()) else { return None };
    let sym = ar.payload(rseg);
    let st = ar.strip_parens(ar.kids(impl_node).filter(|&c| is_ty(ar.kind(c))).nth(1)?);
    if ar.kind(st) != k::TY_PATH || ar.flags(st) & k::F_QSELF != 0 {
        return None;
    }
    let last_seg = ar.kids(st).filter(|&c| ar.kind(c) == k::PATH_SEG).last()?;
    let mut ty_idx = 0usize;
    let check_ty = |t: u32| -> bool {
        let t = ar.strip_parens(t);
        if ar.kind(t) == k::TY_PATH && ar.flags(t) & k::F_QSELF == 0 {
            let mut s = ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG);
            if let (Some(s0), None) = (s.next(), s.next()) {
                return ar.payload(s0) == sym;
            }
        }
        false
    };
    for a in ar.kids(last_seg) {
        match ar.kind(a) {
            k::GENERIC_ARGS => {
                for c in ar.kids(a) {
                    if is_ty(ar.kind(c)) {
                        if check_ty(c) {
                            return Some(ty_idx);
                        }
                        ty_idx += 1;
                    }
                }
            }
            kd if is_ty(kd) => {
                if check_ty(a) {
                    return Some(ty_idx);
                }
                ty_idx += 1;
            }
            _ => {}
        }
    }
    None
}

/// Fast receiver-reference check without parsing the full signature: 0 none or by value, 1 `&self`, 2 `&mut self`.
pub fn self_ref_of(ar: Arena<'_>, w: &World, def: u32) -> u8 {
    let node = w.defs.get(def as usize).map_or(u32::MAX, |d| d.node);
    if ar.kind(node) != k::FN {
        return 0;
    }
    let Some(params) = ar.kids(node).find(|&c| ar.kind(c) == k::PARAMS) else { return 0 };
    let Some(p) = ar.kids(params).next().filter(|&p| ar.kind(p) == k::SELF_PARAM) else { return 0 };
    let fl = ar.flags(p);
    if fl & k::F_TYPED != 0 {
        let Some(t) = ar.kids(p).filter(|&x| is_ty(ar.kind(x))).last().map(|t| ar.strip_parens(t)) else {
            return 0;
        };
        if ar.kind(t) == k::TY_REF && ar.flags(t) & k::F_TY_PIN == 0 {
            return 1 + (ar.flags(t) & k::F_PTR_MUT != 0) as u8;
        }
        return 0;
    }
    if fl & k::F_REF != 0 { 1 + (fl & k::F_SELF_MUT != 0) as u8 } else { 0 }
}

/// For a `Pin<&mut T>` receiver under `pin_ergonomics`, returns `true` for `&pin const self` / `self: Pin<&Self>`
/// (rustc's `ReborrowPin`, which reborrows `Pin<&mut T>` as `Pin<&T>` rather than moving it; `self: Pin<&mut Self>`
/// takes `Pin<&mut T>` by value and must not borrow the `Pin` local itself).
pub fn pin_shared_self_of(ar: Arena<'_>, w: &World, def: u32) -> bool {
    let node = w.defs.get(def as usize).map_or(u32::MAX, |d| d.node);
    if ar.kind(node) != k::FN {
        return false;
    }
    let Some(params) = ar.kids(node).find(|&c| ar.kind(c) == k::PARAMS) else { return false };
    let Some(p) = ar.kids(params).next().filter(|&p| ar.kind(p) == k::SELF_PARAM) else { return false };
    if ar.flags(p) & k::F_TYPED == 0 {
        return false;
    }
    let Some(t) = ar.kids(p).filter(|&x| is_ty(ar.kind(x))).last().map(|t| ar.strip_parens(t)) else { return false };
    if ar.kind(t) == k::TY_REF && ar.flags(t) & k::F_TY_PIN != 0 {
        return ar.flags(t) & k::F_PTR_MUT == 0;
    }
    if ar.kind(t) == k::TY_PATH
        && ar.flags(t) & k::F_QSELF == 0
        && let Some(last_seg) = ar.kids(t).filter(|&c| ar.kind(c) == k::PATH_SEG).last()
    {
        let is_shared_ref = |c: u32| {
            let c = ar.strip_parens(c);
            ar.kind(c) == k::TY_REF && ar.flags(c) & (k::F_TY_PIN | k::F_PTR_MUT) == 0
        };
        for a in ar.kids(last_seg) {
            if ar.kind(a) == k::GENERIC_ARGS {
                if ar.kids(a).any(is_shared_ref) {
                    return true;
                }
            } else if is_shared_ref(a) {
                return true;
            }
        }
    }
    false
}

/// Signatures read so far (L1 cache per worker thread, backed by `SharedCache` across threads).
#[derive(Default)]
pub struct Sigs {
    pub map: FxMap<u32, std::sync::Arc<Sig>>,
}

impl Sigs {
    #[inline]
    pub fn get_shared_ref(
        &mut self,
        shared: &crate::build::SharedCache,
        cx: &crate::Cx<'_>,
        def: u32,
        edition_2024: bool,
    ) -> &Sig {
        &**self.map.entry(def).or_insert_with(|| shared.sig_cached(cx, def, edition_2024))
    }
}
