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
    /// Bitmask of input indices `0..32` whose type requires `'static` (e.g. `f: F where F: 'static`, `x: &'static T`).
    pub static_inputs: u32,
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
    /// The atoms `Self` stands for (an impl's self type), or `[A_SELF]` (a trait).
    self_atoms: Vec<u64>,
}

/// The walk over one signature.
struct W<'a, 'b> {
    ar: Arena<'a>,
    sc: &'b Scope,
    fresh: u32,
    budget: u32,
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
                            let base = out.len();
                            for s in ar.kids(b) {
                                if ar.kind(s) == k::PATH_SEG {
                                    self.seg_args(s, out);
                                }
                            }
                            if n_bound > 0 {
                                retain_from(out, base, |a| {
                                    !(a & !0xFFFF_FFFF == A_NAMED
                                        && bound_lts[..n_bound].contains(&((a & 0xFFFF_FFFF) as u32)))
                                });
                            }
                        }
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
        let mut first = true;
        for c in ar.kids(t) {
            if ar.kind(c) != k::PATH_SEG {
                continue;
            }
            if first {
                first = false;
                let s = ar.payload(c);
                // `T`, `T::Assoc`: the parameter; `Self`, `Self::Item`: what `Self` names.
                if s == ar.sym_self && fl & k::F_GLOBAL == 0 {
                    out.extend_from_slice(&self.sc.self_atoms);
                } else if self.sc.params.contains(&s) && fl & k::F_GLOBAL == 0 {
                    out.push(A_PARAM | s as u64);
                }
            }
            self.seg_args(c, out);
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
    mutable: bool,
    /// `&self` / `&mut self` / `self: &Self`: the receiver elision picks.
    self_ref: bool,
    /// Argument-position `impl Trait + 'static`.
    is_static: bool,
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
                let mut wk = W { ar, sc: &sc, fresh: 1 << 20, budget: 4096 };
                let mut v = vec![];
                wk.atoms(st, &mut v);
                sc.self_atoms = v;
            }
        }
        k::TRAIT => {
            gather_generics(ar, pnode, &mut sc);
            sc.self_atoms = vec![A_SELF];
        }
        _ => {}
    }
    let mut wk = W { ar, sc: &sc, fresh: 0, budget: 8192 };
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
    let has_mut_in = inputs.iter().any(|i| i.mutable);
    if (ret.is_none() && !has_mut_in) || inputs.iter().all(|i| i.top.is_none() && i.inner.is_empty()) {
        return Sig { flows: vec![], conds: vec![], known: true, self_ref, static_inputs };
    }
    // The elided output lifetime: the receiver's, else the only lifetime of the inputs, else any input's.
    let elided_to: Vec<u64> = match inputs.iter().find(|i| i.self_ref).and_then(|i| i.top) {
        Some(a) => vec![a],
        None => {
            let mut lts: Vec<u64> = inputs
                .iter()
                .flat_map(|i| i.top.iter().chain(i.inner.iter()))
                .copied()
                .filter(|&a| matches!(a & !0xFFFF_FFFF, A_NAMED | A_ELIDED))
                .collect();
            lts.sort_unstable();
            lts.dedup();
            if lts.len() == 1 { lts } else { vec![A_ANY] }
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
        }
    };
    if let Some(rt) = ret {
        let (otop, oinner) = output_atoms(&mut wk, rt, &elided_to, &sc, edition_2024);
        if oinner.is_empty()
            && otop.len() == 1
            && otop[0] & !0xFFFF_FFFF == A_PARAM
            && inputs.iter().any(|inp| inp.top.is_none() && inp.inner.len() == 1 && inp.inner[0] == otop[0])
        {
            // Pure polymorphic pass-through (`fn id<T>(x: T) -> T`, `Pin::new_unchecked(p: Ptr) -> Pin<Ptr>`,
            // `poll_fn(f: F) -> PollFn<F>`): preserve `TOP -> TOP` and `INNER -> INNER` separately.
            let a = otop[0];
            for (i, inp) in inputs.iter().enumerate() {
                if inp.top.is_none() && inp.inner.len() == 1 && inp.inner[0] == a {
                    raw.push(([i as u8, TOP, OUT, TOP], via(a)));
                    raw.push(([i as u8, INNER, OUT, INNER], via(a)));
                } else {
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
            for &a in &inp.inner {
                push_flows(&mut raw, a, j as u8, INNER, Some(j));
            }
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
    Sig { flows, conds, known: true, self_ref, static_inputs }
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
            let mut i = input_of(wk, t);
            i.self_ref = i.top.is_some();
            i
        });
    }
    let inner = wk.sc.self_atoms.clone();
    if fl & k::F_REF != 0 {
        let lt = ar.kids(p).find(|&c| ar.kind(c) == k::LIFETIME);
        let top = wk.lifetime(lt);
        Input { top: Some(top), inner, mutable: fl & k::F_SELF_MUT != 0, self_ref: true, is_static: false }
    } else {
        Input { inner, ..Input::default() }
    }
}

fn input_of(wk: &mut W<'_, '_>, t: u32) -> Input {
    let ar = wk.ar;
    let t = ar.strip_parens(t);
    if ar.kind(t) == k::TY_REF && ar.flags(t) & k::F_TY_PIN == 0 {
        let (lt, x) = ar.ref_parts(t);
        let top = wk.lifetime(lt);
        let mut inner = vec![];
        if let Some(x) = x {
            wk.atoms(x, &mut inner);
        }
        return Input { top: Some(top), inner, mutable: ar.flags(t) & k::F_PTR_MUT != 0, self_ref: false, is_static: false };
    }
    // Single-reference wrapper input (e.g. `self: Pin<&mut Self>`): split the wrapped reference's outer lifetime
    // into `TOP` and its pointee's regions into `INNER`, matching `output_atoms` (so `Pin<&mut MaybeDone<F>>::take_output`
    // flows `F`'s regions from `INNER` to `Option<F::Output>` without pulling in the outer `&mut` loan from `TOP`).
    if ar.kind(t) == k::TY_PATH
        && ar.flags(t) & k::F_QSELF == 0
        && let Some(ft) = single_ref_wrapper_arg(ar, t)
    {
        let (lt, x) = ar.ref_parts(ft);
        let top = wk.lifetime(lt);
        let mut inner = vec![];
        if let Some(x) = x {
            wk.atoms(x, &mut inner);
        }
        return Input { top: Some(top), inner, mutable: ar.flags(ft) & k::F_PTR_MUT != 0, self_ref: false, is_static: false };
    }
    let mut inner = vec![];
    wk.atoms(t, &mut inner);
    let mut is_static = false;
    // An argument-position `impl Trait` is a type parameter of its own.
    if ar.kind(t) == k::TY_IMPL {
        wk.fresh += 1;
        inner.push(A_PARAM | (1 << 31) | wk.fresh as u64);
        is_static = ar.kids(t).any(|b| ar.kind(b) == k::LIFETIME_BOUND && ar.payload(b) == ar.sym_static);
    }
    Input { top: None, inner, mutable: false, self_ref: false, is_static }
}

/// If `TY_PATH` `t` has no lifetime args and exactly one type arg which is a non-pin `TY_REF` (e.g. `Pin<&mut Self>`,
/// `Option<&mut T>`), returns that `TY_REF` node.
fn single_ref_wrapper_arg(ar: Arena<'_>, t: u32) -> Option<u32> {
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
    let ft = ar.strip_parens(only_ty?);
    (ar.kind(ft) == k::TY_REF && ar.flags(ft) & k::F_TY_PIN == 0).then_some(ft)
}

/// The output's atoms by bucket, elided lifetimes replaced by `elided_to`.
fn output_atoms(
    wk: &mut W<'_, '_>,
    rt: u32,
    elided_to: &[u64],
    sc: &Scope,
    edition_2024: bool,
) -> (Vec<u64>, Vec<u64>) {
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
        let v = opaque(wk, t);
        return (fix(v), vec![]);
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
        return (fix(vec![top]), fix(inner));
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
                return (fix(top), fix(inner));
            }
        }
    }
    let mut v = vec![];
    wk.atoms(t, &mut v);
    // Nested `impl Trait` (`Option<impl Iterator>`): each as an output `impl`.
    for x in impls_in(ar, t) {
        v.extend(opaque(wk, x));
    }
    (fix(v), vec![])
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
                            push_lt_bounds(A_PARAM | s as u64, &mut ar.kids(g), k::LIFETIME_BOUND);
                        }
                        k::WHERE_TYPE => {
                            let mut kids = ar.kids(g).filter(|&x| ar.kind(x) != k::BINDER);
                            let Some(bt) = kids.next().filter(|&n| ar.kind(n) == k::TY_PATH) else { continue };
                            let mut segs = ar.kids(bt);
                            let (Some(seg0), None) = (segs.next(), segs.next()) else { continue };
                            push_lt_bounds(A_PARAM | ar.payload(seg0) as u64, &mut kids, k::LIFETIME_BOUND);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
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
