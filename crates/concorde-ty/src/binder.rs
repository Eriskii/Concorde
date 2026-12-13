//! Binder signatures of fn pointer and trait object types (`FORMAT.md` "Binder signatures", `docs/TYPES.md` rules
//! 441-449): the `b` word of a `FN_PTR` or `DYN` type says which region positions of the type are late-bound regions of
//! its own binder, so `for<'a> fn(&'a u8)` and `fn(&'static u8)` are two types (rustc's `TypeId`, selection with the
//! leak check, `type_name`), while everything that erases regions (unification in bodies, layout, codegen) ignores it.
//!
//! One walk over the type's syntax computes it, in the shape of a kernel (no recursion, every loop bounded and counted):
//! the header lowering runs it on the GPU (`shaders/binder.metal`, one thread per holder W node) with this as its CPU
//! twin (`ArenaSyntax`), and the body checker runs it on the types written in bodies (`concorde-check` `lower_ty.rs`),
//! so a type written in a signature and in a body gets the same signature.
//!
//! The list: entries `[len << 8 | var, step_1, .., step_len]` sorted by their steps (as `u32` sequences, a prefix
//! first), `var` numbered from 0 by first occurrence in that order (rustc anonymizes a binder's variables by first
//! occurrence too; any fixed order gives the same equality). A child step is the index of a kid in `Tcx::kids` order of
//! the type reached so far; the last step `R | s` names region slot `s` of the type reached: a reference's region
//! (`s = 0`), an ADT's lifetime parameter `s`, the principal trait's lifetime argument `s` of a trait object, or its
//! region bound (`s = 0xFFFF`). Paths never go through a parameter, an inference variable, a projection or an alias,
//! so substitution, inference and normalization keep the list valid.

use concorde_syntax::ast as k;

/// A region step (the last step of an entry).
pub const R: u32 = 1 << 31;
/// The region bound of a trait object (`dyn Tr + 'a`).
pub const R_BOUND: u32 = R | 0xFFFF;
/// Entries one signature may have, and steps one entry may have; a longer signature is the list `[OVERFLOW]`.
pub const MAX_ENTRIES: usize = 12;
pub const MAX_STEPS: usize = 10;
pub const OVERFLOW: u32 = u32::MAX;
/// The longest list (words).
pub const MAX_WORDS: usize = MAX_ENTRIES * (1 + MAX_STEPS);

/// Loop budgets (steps of one loop; the walk ends a loop past it and the signature counts as overflowing).
pub const BUDGET: u32 = 1 << 16;
/// The walk's own cap: all its loops together (`fuel::KERNELS`' `ty_binder` cap is about 4x the std graph's maximum).
pub const CAP: u32 = 1 << 20;

/// What a type path or a trait bound names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathKind {
    /// A struct, enum or union with `lts` lifetime parameters.
    Adt {
        lts: u32,
    },
    /// A type alias with `lts` lifetime parameters (its positions are not recorded; its lifetimes count for elision).
    Alias {
        lts: u32,
    },
    /// A trait with `lts` lifetime parameters and `nargs` type and const parameters (`Self` not counted).
    Trait {
        lts: u32,
        nargs: u32,
        auto: bool,
    },
    Other,
}

/// What the walk reads: the syntax tree (pre-order, `size` the subtree size) and a few resolutions.
pub trait Syntax {
    fn kind(&self, n: u32) -> u16;
    fn flags(&self, n: u32) -> u32;
    fn payload(&self, n: u32) -> u32;
    fn parent(&self, n: u32) -> u32;
    fn size(&self, n: u32) -> u32;
    /// What a `TY_PATH` names (`Other` for a qualified or type-relative path, a parameter, `Self`, a primitive).
    fn path(&self, n: u32) -> PathKind;
    /// What a `TRAIT_BOUND` names.
    fn bound(&self, n: u32) -> PathKind;
    /// The rank, by associated item, of the binding whose term is `term` (the type of an `ASSOC_BINDING`, or the return
    /// type of a `Fn(..)` sugar) among the bindings of the trait object `obj` (a `TY_DYN`, or a bare trait's `TY_PATH`):
    /// the object type's list sorts them by item.
    fn binding_rank(&self, obj: u32, term: u32) -> u32;
    fn sym_static(&self) -> u32;
    fn sym_anon(&self) -> u32;
}

const NONE: u32 = u32::MAX;
/// Region identities (64-bit keys): a parameter of a `for<..>` (its `LIFETIME_PARAM` node), a fresh elided lifetime
/// (its position), `'static`, a lifetime of the enclosing item (its symbol). 0 is "not a variable of the root".
const KEY_NAMED: u64 = 1 << 60;
const KEY_FRESH: u64 = 2 << 60;
const KEY_STATIC: u64 = 3 << 60;
const KEY_FREE: u64 = 4 << 60;
const KEY_ERR: u64 = 5 << 60;
/// The object lifetime default of a trait object without a region bound (`DEFAULT` as a lifetime node).
const DEFAULT: u32 = NONE - 1;

/// Steps the walk took (all loops) and whether a loop ran past its budget.
#[derive(Clone, Copy, Debug, Default)]
pub struct Meter {
    pub steps: u32,
    pub out: bool,
}

impl Meter {
    #[inline]
    fn step(&mut self, f: &mut u32) -> bool {
        *f += 1;
        self.steps += 1;
        if *f > BUDGET || self.steps > CAP {
            self.out = true;
            return false;
        }
        true
    }
}

fn is_ty(kind: u16) -> bool {
    (k::TY_PATH..=k::TY_TYPEOF).contains(&kind)
}

/// Whether `n` is an elision scope: a fn pointer type or the `Fn(..)` sugar of a trait path.
fn is_scope<S: Syntax>(sx: &S, n: u32) -> bool {
    let kd = sx.kind(n);
    kd == k::TY_FN || (kd == k::PATH_SEG && sx.flags(n) & k::F_PAREN_ARGS != 0)
}

/// Adds a candidate to an input's distinct lifetimes (`nd`: none, one (`d0`), or more).
fn add_ident(id: u64, d0: &mut u64, nd: &mut u32) {
    if *nd == 0 {
        *d0 = id;
        *nd = 1;
    } else if id != *d0 {
        *nd = 2;
    }
}

struct Walk<'a, S: Syntax> {
    sx: &'a S,
    root: u32,
    m: Meter,
}

impl<S: Syntax> Walk<'_, S> {
    /// The index of `c` among the children of `p` that satisfy `pred` (NONE if `c` is not one).
    fn index_of(&mut self, p: u32, c: u32, pred: impl Fn(u16) -> bool) -> u32 {
        let (mut x, end, mut i, mut f) = (p + 1, p + self.sx.size(p), 0, 0);
        while x < end {
            if !self.m.step(&mut f) {
                return NONE;
            }
            let kd = self.sx.kind(x);
            if x == c {
                return if pred(kd) { i } else { NONE };
            }
            if pred(kd) {
                i += 1;
            }
            x += self.sx.size(x);
        }
        NONE
    }

    /// The last child of `p` of a type kind (NONE if none).
    fn last_type_child(&mut self, p: u32) -> u32 {
        let (mut x, end, mut last, mut f) = (p + 1, p + self.sx.size(p), NONE, 0);
        while x < end {
            if !self.m.step(&mut f) {
                return NONE;
            }
            if is_ty(self.sx.kind(x)) {
                last = x;
            }
            x += self.sx.size(x);
        }
        last
    }

    /// The last child of kind `kind` (NONE if none).
    fn last_child_of(&mut self, p: u32, kind: u16) -> u32 {
        let (mut x, end, mut last, mut f) = (p + 1, p + self.sx.size(p), NONE, 0);
        while x < end {
            if !self.m.step(&mut f) {
                return NONE;
            }
            if self.sx.kind(x) == kind {
                last = x;
            }
            x += self.sx.size(x);
        }
        last
    }

    /// The `i`-th `LIFETIME` child of a path segment: NONE (elided) when the segment writes no lifetime.
    fn nth_lifetime(&mut self, seg: u32, i: u32) -> u32 {
        if seg == NONE {
            return NONE;
        }
        let (mut x, end, mut j, mut f) = (seg + 1, seg + self.sx.size(seg), 0, 0);
        while x < end {
            if !self.m.step(&mut f) {
                return NONE;
            }
            if self.sx.kind(x) == k::LIFETIME {
                if j == i {
                    return x;
                }
                j += 1;
            }
            x += self.sx.size(x);
        }
        NONE
    }

    /// The principal (first non-auto trait) bound of a `TY_DYN` and what it names.
    fn principal(&mut self, d: u32) -> (u32, PathKind) {
        let (mut x, end, mut f) = (d + 1, d + self.sx.size(d), 0);
        while x < end {
            if !self.m.step(&mut f) {
                break;
            }
            if self.sx.kind(x) == k::TRAIT_BOUND && self.sx.flags(x) & k::F_MAYBE == 0 {
                let pk = self.sx.bound(x);
                if let PathKind::Trait { auto: false, .. } = pk {
                    return (x, pk);
                }
            }
            x += self.sx.size(x);
        }
        (NONE, PathKind::Other)
    }

    /// The `for<..>` parameter named `sym` that a lifetime at `from` refers to, and the node whose binder declares it:
    /// the innermost fn pointer or trait bound from `from` up to the root that declares it.
    fn find_param(&mut self, sym: u32, from: u32) -> (u32, u32) {
        let (mut a, mut fu) = (from, 0);
        loop {
            if !self.m.step(&mut fu) {
                return (NONE, NONE);
            }
            let ka = self.sx.kind(a);
            if ka == k::TY_FN || ka == k::TRAIT_BOUND {
                let b = a + 1;
                if b < a + self.sx.size(a) && self.sx.kind(b) == k::BINDER {
                    let (mut x, end, mut f) = (b + 1, b + self.sx.size(b), 0);
                    while x < end {
                        if !self.m.step(&mut f) {
                            return (NONE, NONE);
                        }
                        if self.sx.kind(x) == k::LIFETIME_PARAM && self.sx.payload(x) == sym {
                            return (x, a);
                        }
                        x += self.sx.size(x);
                    }
                }
            }
            if a == self.root {
                return (NONE, NONE);
            }
            a = self.sx.parent(a);
        }
    }

    /// Whether the binder of `h` (a fn pointer type or a trait bound) is the root's.
    fn owner_is_root(&self, h: u32) -> bool {
        h == self.root || (self.sx.kind(h) == k::TRAIT_BOUND && self.sx.parent(h) == self.root)
    }

    /// Whether elision scope `s` binds its fresh lifetimes in the root's binder.
    fn scope_is_root(&self, s: u32) -> bool {
        if s == self.root {
            return true;
        }
        if self.sx.kind(s) != k::PATH_SEG {
            return false;
        }
        let q = self.sx.parent(s);
        q == self.root || (self.sx.kind(q) == k::TRAIT_BOUND && self.sx.parent(q) == self.root)
    }

    /// The identity of a lifetime written at `lt` (a `LIFETIME` or `LIFETIME_BOUND` node, not `'_`).
    fn named_ident(&mut self, lt: u32) -> u64 {
        let sym = self.sx.payload(lt);
        if sym == self.sx.sym_static() {
            return KEY_STATIC;
        }
        let (lp, _) = self.find_param(sym, lt);
        if lp == NONE { KEY_FREE | sym as u64 } else { KEY_NAMED | lp as u64 }
    }

    /// Whether `lt` is an elided lifetime (`NONE`, or `'_`).
    fn elided(&self, lt: u32) -> bool {
        lt == NONE || self.sx.payload(lt) == self.sx.sym_anon()
    }

    /// The root's variable a named identity is, or 0.
    fn root_named(&mut self, id: u64) -> u64 {
        if id & (0xF << 60) != KEY_NAMED {
            return 0;
        }
        let lp = id as u32;
        // `LIFETIME_PARAM` -> `BINDER` -> its holder.
        let h = self.sx.parent(self.sx.parent(lp));
        if self.owner_is_root(h) { id } else { 0 }
    }

    /// The key of the region at slot `slot` of structural node `x` written as `lt` (a lifetime node, NONE for elided,
    /// `DEFAULT` for an object lifetime default): the root's variable, or 0.
    fn region_key(&mut self, x: u32, slot: u32, lt: u32) -> u64 {
        if lt == DEFAULT {
            // `&'r dyn Tr` (through parentheses): `'r`; otherwise `'static`. (Not done: an ADT parameter's `T: 'a`.)
            if x == self.root {
                return 0;
            }
            let (mut p, mut f) = (self.sx.parent(x), 0);
            while p != self.root && self.sx.kind(p) == k::TY_PAREN {
                if !self.m.step(&mut f) {
                    return 0;
                }
                p = self.sx.parent(p);
            }
            if self.sx.kind(p) != k::TY_REF {
                return 0;
            }
            let rl = self.ref_lifetime(p);
            return self.region_key(p, 0, rl);
        }
        if !self.elided(lt) {
            let id = self.named_ident(lt);
            return self.root_named(id);
        }
        self.elided_key(x, slot)
    }

    fn ref_lifetime(&self, r: u32) -> u32 {
        let c = r + 1;
        if c < r + self.sx.size(r) && self.sx.kind(c) == k::LIFETIME { c } else { NONE }
    }

    /// An elided lifetime at slot `slot` of `x`: a fresh variable of the innermost elision scope (fn pointer or `Fn(..)`
    /// sugar) when it is an input there, the scope's elision lifetime when it is in the output.
    fn elided_key(&mut self, x: u32, slot: u32) -> u64 {
        let (mut cur, mut f) = (x, 0);
        let scope = loop {
            if cur == self.root || !self.m.step(&mut f) {
                return 0;
            }
            let p = self.sx.parent(cur);
            if is_scope(self.sx, p) {
                break p;
            }
            cur = p;
        };
        if !self.scope_is_root(scope) {
            return 0;
        }
        let out = self.sx.flags(scope) & k::F_HAS_RET != 0 && cur == self.last_type_child(scope);
        if !out {
            return KEY_FRESH | (x as u64) << 16 | (slot & 0xFFFF) as u64;
        }
        let e = self.elision(scope);
        if e & (0xF << 60) == KEY_FRESH { e } else { self.root_named(e) }
    }

    /// The candidates of one position for output elision: its identity (lifetimes inside nested scopes are skipped by
    /// the caller; an object lifetime default is none).
    fn ident(&mut self, x: u32, slot: u32, lt: u32) -> u64 {
        if self.elided(lt) { KEY_FRESH | (x as u64) << 16 | (slot & 0xFFFF) as u64 } else { self.named_ident(lt) }
    }

    /// rustc's elision lifetime of a scope's output: the one lifetime of the one input that has lifetimes, else none.
    fn elision(&mut self, scope: u32) -> u64 {
        let ret = if self.sx.flags(scope) & k::F_HAS_RET != 0 { self.last_type_child(scope) } else { NONE };
        let (mut found, mut nparams) = (0u64, 0u32);
        let (mut c, end, mut fc) = (scope + 1, scope + self.sx.size(scope), 0);
        while c < end {
            if !self.m.step(&mut fc) {
                return 0;
            }
            if c != ret && is_ty(self.sx.kind(c)) {
                let (mut d0, mut nd) = (0u64, 0u32);
                let (mut m, mend, mut fm) = (c, c + self.sx.size(c), 0);
                while m < mend {
                    if !self.m.step(&mut fm) {
                        return 0;
                    }
                    if is_scope(self.sx, m) {
                        m += self.sx.size(m);
                        continue;
                    }
                    let (mut ids, mut ni) = ([0u64; 3], 0usize);
                    match self.sx.kind(m) {
                        k::TY_REF => {
                            let lt = self.ref_lifetime(m);
                            ids[0] = self.ident(m, 0, lt);
                            ni = 1;
                        }
                        k::TY_PATH => {
                            let lts = match self.sx.path(m) {
                                PathKind::Adt { lts } | PathKind::Alias { lts } | PathKind::Trait { lts, .. } => lts,
                                PathKind::Other => 0,
                            };
                            let seg = if lts > 0 { self.last_child_of(m, k::PATH_SEG) } else { NONE };
                            for i in 0..lts.min(64) {
                                let lt = self.nth_lifetime(seg, i);
                                let id = self.ident(m, i, lt);
                                add_ident(id, &mut d0, &mut nd);
                            }
                        }
                        k::TY_DYN => {
                            let (tb, pk) = self.principal(m);
                            if let PathKind::Trait { lts, .. } = pk {
                                let seg = self.last_child_of(tb, k::PATH_SEG);
                                for i in 0..lts.min(64) {
                                    let lt = self.nth_lifetime(seg, i);
                                    let id = self.ident(m, i, lt);
                                    add_ident(id, &mut d0, &mut nd);
                                }
                            }
                            let lb = self.last_child_of(m, k::LIFETIME_BOUND);
                            if lb != NONE {
                                ids[0] = self.ident(m, 0xFFFF, lb);
                                ni = 1;
                            }
                        }
                        _ => {}
                    }
                    for &id in &ids[..ni] {
                        add_ident(id, &mut d0, &mut nd);
                    }
                    m += 1;
                }
                if nd > 0 {
                    nparams += 1;
                    found = if nparams == 1 && nd == 1 { d0 } else { KEY_ERR };
                }
            }
            c += self.sx.size(c);
        }
        if nparams == 1 && found != KEY_ERR { found } else { 0 }
    }

    /// The trait object a path segment or binding belongs to (a `TY_DYN` or a bare trait's `TY_PATH`) and its
    /// argument count; NONE when it is not one.
    fn object_of(&mut self, q: u32) -> (u32, u32) {
        match self.sx.kind(q) {
            k::TY_PATH => match self.sx.path(q) {
                PathKind::Trait { nargs, .. } => (q, nargs),
                _ => (NONE, 0),
            },
            k::TRAIT_BOUND => {
                let d = self.sx.parent(q);
                if d == NONE || self.sx.kind(d) != k::TY_DYN {
                    return (NONE, 0);
                }
                match self.sx.bound(q) {
                    PathKind::Trait { nargs, auto: false, .. } => (d, nargs),
                    _ => (NONE, 0),
                }
            }
            _ => (NONE, 0),
        }
    }

    /// The steps from the root to structural node `x` (reversed into `out`), or false when the path goes through
    /// something that is not recorded (an alias, a projection, a generic argument of a non-last segment).
    fn path_of(&mut self, x: u32, out: &mut Vec<u32>) -> bool {
        out.clear();
        let (mut cur, mut f) = (x, 0);
        while cur != self.root {
            if !self.m.step(&mut f) {
                return false;
            }
            let p = self.sx.parent(cur);
            if p == NONE {
                return false;
            }
            match self.sx.kind(p) {
                k::TY_PAREN | k::TRAIT_BOUND | k::TY_DYN => {}
                k::TY_REF | k::TY_PTR | k::TY_SLICE | k::TY_ARRAY => out.push(0),
                k::TY_TUPLE | k::TY_FN => {
                    let i = self.index_of(p, cur, is_ty);
                    if i == NONE {
                        return false;
                    }
                    out.push(i);
                }
                k::TY_PATH => {
                    if self.sx.kind(cur) != k::PATH_SEG || cur != self.last_child_of(p, k::PATH_SEG) {
                        return false;
                    }
                    if !matches!(self.sx.path(p), PathKind::Adt { .. } | PathKind::Trait { .. }) {
                        return false;
                    }
                }
                k::PATH_SEG => {
                    let q = self.sx.parent(p);
                    if p != self.last_child_of(q, k::PATH_SEG) {
                        return false;
                    }
                    if self.sx.flags(p) & k::F_PAREN_ARGS != 0 {
                        let (obj, _) = self.object_of(q);
                        if obj == NONE {
                            return false;
                        }
                        if self.sx.flags(p) & k::F_HAS_RET != 0 && cur == self.last_type_child(p) {
                            out.push(1 + self.sx.binding_rank(obj, cur));
                        } else {
                            let i = self.index_of(p, cur, is_ty);
                            if i == NONE {
                                return false;
                            }
                            out.push(i);
                            out.push(0);
                        }
                    } else if self.sx.kind(cur) != k::ASSOC_BINDING {
                        let i = self.index_of(p, cur, |kd| is_ty(kd) || kd == k::CONST_ARG);
                        if i == NONE {
                            return false;
                        }
                        out.push(i);
                    }
                }
                k::ASSOC_BINDING => {
                    if self.sx.flags(p) & (k::F_ASSOC_BOUND | k::F_HAS_ARGS) != 0 {
                        return false;
                    }
                    let seg = self.sx.parent(p);
                    let (obj, nargs) = self.object_of(self.sx.parent(seg));
                    if obj == NONE {
                        return false;
                    }
                    out.push(nargs + self.sx.binding_rank(obj, cur));
                }
                _ => return false,
            }
            if out.len() > MAX_STEPS {
                return false;
            }
            cur = p;
        }
        out.reverse();
        true
    }
}

/// One entry being collected: its steps (the last is the region step) and its region's key.
struct Ent {
    steps: Vec<u32>,
    key: u64,
}

/// The binder signature of the fn pointer or trait object type written at `root` (a `TY_FN`, a `TY_DYN` or a bare
/// trait's `TY_PATH`): the list's words (empty when no region is bound by the type's own binder, `[OVERFLOW]` when it
/// is too long to record), and the walk's meter.
pub fn signature<S: Syntax>(sx: &S, root: u32) -> (Vec<u32>, Meter) {
    let mut w = Walk { sx, root, m: Meter::default() };
    let mut ents: Vec<Ent> = Vec::new();
    let mut overflow = false;
    let mut path = Vec::with_capacity(MAX_STEPS + 1);
    let end = root + sx.size(root);
    let (mut n, mut f) = (root, 0);
    // One region position: its key, and its entry if the key is a variable of the root.
    let mut pos = |w: &mut Walk<'_, S>, ents: &mut Vec<Ent>, x: u32, slot: u32, lt: u32, overflow: &mut bool| {
        let key = w.region_key(x, slot, lt);
        if key == 0 {
            return;
        }
        if !w.path_of(x, &mut path) {
            *overflow |= path.len() > MAX_STEPS;
            return;
        }
        if path.len() >= MAX_STEPS || ents.len() == MAX_ENTRIES {
            *overflow = true;
            return;
        }
        let mut steps = path.clone();
        steps.push(R | slot);
        ents.push(Ent { steps, key });
    };
    while n < end {
        if !w.m.step(&mut f) {
            break;
        }
        match sx.kind(n) {
            k::TY_REF => {
                let lt = w.ref_lifetime(n);
                pos(&mut w, &mut ents, n, 0, lt, &mut overflow);
            }
            k::TY_PATH => match sx.path(n) {
                PathKind::Adt { lts } => {
                    let seg = if lts > 0 { w.last_child_of(n, k::PATH_SEG) } else { NONE };
                    for i in 0..lts.min(64) {
                        let lt = w.nth_lifetime(seg, i);
                        pos(&mut w, &mut ents, n, i, lt, &mut overflow);
                    }
                }
                PathKind::Trait { lts, .. } => {
                    let seg = w.last_child_of(n, k::PATH_SEG);
                    for i in 0..lts.min(64) {
                        let lt = w.nth_lifetime(seg, i);
                        pos(&mut w, &mut ents, n, i, lt, &mut overflow);
                    }
                    pos(&mut w, &mut ents, n, 0xFFFF, DEFAULT, &mut overflow);
                }
                _ => {}
            },
            k::TY_DYN => {
                let (tb, pk) = w.principal(n);
                if let PathKind::Trait { lts, .. } = pk {
                    let seg = w.last_child_of(tb, k::PATH_SEG);
                    for i in 0..lts.min(64) {
                        let lt = w.nth_lifetime(seg, i);
                        pos(&mut w, &mut ents, n, i, lt, &mut overflow);
                    }
                }
                let lb = w.last_child_of(n, k::LIFETIME_BOUND);
                pos(&mut w, &mut ents, n, 0xFFFF, if lb == NONE { DEFAULT } else { lb }, &mut overflow);
            }
            _ => {}
        }
        n += 1;
    }
    if w.m.out || overflow {
        return (vec![OVERFLOW], w.m);
    }
    (encode(&mut ents), w.m)
}

/// Sorts the entries by their steps, numbers the keys by first occurrence and writes the list.
fn encode(ents: &mut [Ent]) -> Vec<u32> {
    // Insertion sort (at most `MAX_ENTRIES`): stable, so equal paths (none in valid input) keep their order.
    for i in 1..ents.len() {
        let mut j = i;
        while j > 0 && ents[j - 1].steps > ents[j].steps {
            ents.swap(j - 1, j);
            j -= 1;
        }
    }
    let mut keys: Vec<u64> = Vec::with_capacity(ents.len());
    let mut out = Vec::new();
    for e in ents.iter() {
        let var = match keys.iter().position(|&k| k == e.key) {
            Some(v) => v,
            None => {
                keys.push(e.key);
                keys.len() - 1
            }
        };
        out.push((e.steps.len() as u32) << 8 | var as u32);
        out.extend_from_slice(&e.steps);
    }
    out
}

/// The entries of a signature list: `(var, steps)`.
pub fn entries(list: &[u32]) -> Vec<(u32, &[u32])> {
    let mut out = vec![];
    let mut i = 0;
    while i < list.len() {
        if list[i] == OVERFLOW {
            break;
        }
        let n = (list[i] >> 8) as usize;
        if i + 1 + n > list.len() {
            break;
        }
        out.push((list[i] & 0xFF, &list[i + 1..i + 1 + n]));
        i += 1 + n;
    }
    out
}

/// The header arena's side of the walk (the CPU twin of `shaders/binder.metal`): the arena columns, the resolver's
/// header paths and defs, the generics info and the W tables of the kids stage (a trait object's binding items are the
/// aux words of its W node's kids).
pub struct ArenaSyntax<'a> {
    pub head: &'a [u32],
    pub parent: &'a [u32],
    pub size: &'a [u32],
    pub payload: &'a [u32],
    pub ppos: &'a [u32],
    pub pres: &'a [u32],
    pub pflags: &'a [u32],
    pub d0: &'a [[u32; 4]],
    pub ginfo: &'a [[u32; 4]],
    pub wpos: &'a [u32],
    pub wrec: &'a [[u32; 4]],
    pub wkids: &'a [u32],
    pub wkaux: &'a [u32],
    pub sym_static: u32,
    pub sym_anon: u32,
}

impl ArenaSyntax<'_> {
    /// Lifetime parameters of the item at arena node `item`.
    fn lifetimes(&self, item: u32) -> u32 {
        let (mut c, end) = (item + 1, item + self.size[item as usize]);
        while c < end {
            if self.kind(c) == k::GENERICS {
                let (mut x, xend, mut n) = (c + 1, c + self.size[c as usize], 0);
                while x < xend {
                    n += (self.kind(x) == k::LIFETIME_PARAM) as u32;
                    x += self.size[x as usize];
                }
                return n;
            }
            c += self.size[c as usize];
        }
        0
    }

    /// What the header path at node `n` names.
    fn named(&self, n: u32) -> PathKind {
        use concorde_resolve::consts::{dk, pf, res};
        let p = self.ppos[n as usize];
        if p == NONE {
            return PathKind::Other;
        }
        let f = self.pflags[p as usize];
        let r = self.pres[p as usize];
        if f & (pf::REST_MASK | pf::UNRESOLVED | pf::QSELF) != 0 || res::class(r) != res::DEF {
            return PathKind::Other;
        }
        let d = self.d0[res::payload(r) as usize];
        let item = d[0];
        match d[1] & 0xFF {
            dk::STRUCT | dk::ENUM | dk::UNION => PathKind::Adt { lts: self.lifetimes(item) },
            dk::TY_ALIAS => PathKind::Alias { lts: self.lifetimes(item) },
            dk::TRAIT => PathKind::Trait {
                lts: self.lifetimes(item),
                nargs: self.ginfo[item as usize][0].saturating_sub(1),
                auto: (self.head[item as usize] >> 16) & k::F_AUTO != 0,
            },
            _ => PathKind::Other,
        }
    }
}

impl Syntax for ArenaSyntax<'_> {
    fn kind(&self, n: u32) -> u16 {
        (self.head[n as usize] & 0xFFFF) as u16
    }
    fn flags(&self, n: u32) -> u32 {
        self.head[n as usize] >> 16
    }
    fn payload(&self, n: u32) -> u32 {
        self.payload[n as usize]
    }
    fn parent(&self, n: u32) -> u32 {
        self.parent[n as usize]
    }
    fn size(&self, n: u32) -> u32 {
        self.size[n as usize]
    }
    fn path(&self, n: u32) -> PathKind {
        if self.flags(n) & k::F_QSELF != 0 { PathKind::Other } else { self.named(n) }
    }
    fn bound(&self, n: u32) -> PathKind {
        match self.named(n) {
            t @ PathKind::Trait { .. } => t,
            _ => PathKind::Other,
        }
    }
    fn binding_rank(&self, obj: u32, term: u32) -> u32 {
        let w = self.wpos[obj as usize];
        if w == NONE {
            return 0;
        }
        let r = self.wrec[w as usize];
        let (kid0, nk) = (r[1], r[2]);
        let bind = |i: u32| {
            let ax = self.wkaux[(kid0 + i) as usize];
            matches!(ax >> 28, 2 | 3).then_some(ax & 0x07FF_FFFF)
        };
        let mut item = NONE;
        for i in 0..nk {
            if let Some(it) = bind(i) {
                let kw = w.wrapping_add(self.wkids[(kid0 + i) as usize]);
                if self.wrec[kw as usize][0] == term {
                    item = it;
                }
            }
        }
        (0..nk).filter(|&i| bind(i).is_some_and(|it| it < item)).count() as u32
    }
    fn sym_static(&self) -> u32 {
        self.sym_static
    }
    fn sym_anon(&self) -> u32 {
        self.sym_anon
    }
}

/// Whether W node `w` (op, info) holds a binder: a fn pointer type, a trait object, a bare trait object.
pub fn is_holder(op: u32, info_z: u32) -> bool {
    op == crate::consts::op::FN_PTR || op == crate::consts::op::DYN || (op == crate::consts::op::PATH && info_z == 8)
}

impl<'a> ArenaSyntax<'a> {
    /// The twin's view of a finished lowering's tables (host copies of the GPU buffers).
    pub fn of(input: &'a crate::input::TyInput<'a>, l: &'a crate::tables::Lowered) -> ArenaSyntax<'a> {
        let (a, r, n) = (input.arena, input.res, input.n_nodes);
        let nwt = l.lim.nwt();
        ArenaSyntax {
            head: &a.head.as_slice()[..n],
            parent: &a.parent.as_slice()[..n],
            size: &a.size.as_slice()[..n],
            payload: &a.payload.as_slice()[..n],
            ppos: &l.ppos.as_slice()[..n],
            pres: r.pres.as_slice(),
            pflags: r.pflags.as_slice(),
            d0: r.d0.as_slice(),
            ginfo: &l.ginfo.as_slice()[..n],
            wpos: &l.wpos.as_slice()[..n],
            wrec: &l.wrec.as_slice()[..nwt],
            wkids: l.wkids.as_slice(),
            wkaux: l.wkaux.as_slice(),
            sym_static: input.wk.attrs[crate::consts::attr::SYM_STATIC],
            sym_anon: input.wk.attrs[crate::consts::attr::SYM_ANON],
        }
    }
}

/// The twin over every holder W node of a finished lowering (static and copies): `(w, signature words)` for those with
/// a non-empty signature, and the largest meter.
pub fn twin(input: &crate::input::TyInput<'_>, l: &crate::tables::Lowered) -> (Vec<(u32, Vec<u32>)>, Meter, usize) {
    let sx = ArenaSyntax::of(input, l);
    let cw = l.cw.as_slice()[0] as usize;
    let (wrec, winfo) = (l.wrec.as_slice(), l.winfo.as_slice());
    let (mut out, mut most, mut holders) = (vec![], Meter::default(), 0);
    for w in 0..cw {
        let (r, info) = (wrec[w], winfo[w]);
        if !is_holder(r[3], info[2]) {
            continue;
        }
        holders += 1;
        let (words, m) = signature(&sx, r[0]);
        if m.steps > most.steps {
            most = m;
        }
        if !words.is_empty() {
            out.push((w as u32, words));
        }
    }
    (out, most, holders)
}
