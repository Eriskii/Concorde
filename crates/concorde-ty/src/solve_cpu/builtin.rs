//! Builtin impls (the lang-item traits rustc implements itself) and builtin projections.

use super::consts::lk;
use super::solver::Solver;
use super::step_cand::Obl;
use super::tcx::dyn_parts;
use crate::consts::{fnh, tk, ty};
use concorde_resolve::consts::dk;

/// A signature: input types, output, header word (`fnh`).
pub(crate) struct Sig {
    pub inputs: Vec<u32>,
    pub output: u32,
    pub header: u32,
    /// Closure kind (0 Fn, 1 FnMut, 2 FnOnce), `None` for fn defs and fn pointers.
    pub closure_kind: Option<u32>,
}

pub(crate) enum BiProj {
    Term(u32),
    Rigid,
    Unsupported,
}

impl Solver<'_> {
    pub(crate) fn fn_sig(&mut self, t: u32) -> Option<Sig> {
        let e = self.tcx.ent(t);
        let (fnptr, kind) = match e[0] {
            tk::FN_PTR => (t, None),
            tk::FN_DEF => {
                let sig = *self.w.ty_of.get(e[1] as usize)?;
                if sig == 0 || self.tcx.kind(sig) != tk::FN_PTR {
                    return None;
                }
                let args = self.tcx.list(e[2]).to_vec();
                (self.tcx.subst(sig, &args), None)
            }
            tk::CLOSURE => {
                // A coroutine is not callable.
                if self.tcx.coro_of(t).is_some() {
                    return None;
                }
                let a = self.tcx.list(e[2]);
                if a.len() < 3 {
                    return None;
                }
                let (k, sig) = (a[a.len() - 3], a[a.len() - 2]);
                (sig, Some(k.wrapping_sub(ty::INT0)))
            }
            _ => return None,
        };
        if self.tcx.kind(fnptr) != tk::FN_PTR {
            return None;
        }
        let l = self.tcx.list(self.tcx.ent(fnptr)[1]);
        Some(Sig { inputs: l[1..l.len() - 1].to_vec(), output: l[l.len() - 1], header: l[0], closure_kind: kind })
    }

    /// The last field type of a struct, instantiated, if `adt` is a struct with fields.
    fn struct_tail(&mut self, adt: u32, args: &[u32]) -> Option<u32> {
        if self.w.kind(adt) != dk::STRUCT {
            return None;
        }
        let f = *self.w.fields.get(&adt)?.last()?;
        let t = self.w.ty_of[f as usize];
        (t != 0).then(|| self.tcx.subst(t, args))
    }

    /// A field representing type `FieldRepresentingType<T, VARIANT, FIELD>` whose field exists: `(T, the field's
    /// type)` (rustc's builtin `Field` impl; `T` a struct, union, enum or tuple).
    fn frt_field(&mut self, me: u32) -> Option<(u32, u32)> {
        let e = self.tcx.ent(me);
        let frt = self.w.lang_def[lk::FRT as usize - 1];
        if e[0] != tk::ADT || frt == crate::consts::NONE || e[1] != frt {
            return None;
        }
        let a = self.tcx.list(e[2]).to_vec();
        let [base, v, f] = a[..] else { return None };
        let value = |s: &Self, c: u32| {
            let l = s.tcx.list(c & !crate::consts::CONST_TAG);
            (c & crate::consts::CONST_TAG != 0 && l.first() == Some(&crate::consts::ck::VALUE)).then(|| l[2] as usize)
        };
        let (v, f) = (value(self, v)?, value(self, f)?);
        let be = self.tcx.ent(base);
        match be[0] {
            tk::TUPLE => self.tcx.list(be[1]).get(f).map(|&t| (base, t)),
            tk::ADT => {
                let def = be[1];
                let args = self.tcx.list(be[2]).to_vec();
                let holder = if self.w.kind(def) == dk::ENUM { *self.w.fields.get(&def)?.get(v)? } else { def };
                let fd = *self.w.fields.get(&holder)?.get(f)?;
                let t = self.w.ty_of[fd as usize];
                (t != 0).then(|| (base, self.tcx.subst(t, &args)))
            }
            _ => None,
        }
    }

    /// Whether `t` mentions something that may be unsized (a type argument of a struct that could be `?Sized`).
    fn maybe_unsized(&self, t: u32) -> bool {
        self.tcx.any_node(t, u32::MAX, &|tcx, x| {
            matches!(tcx.kind(x), tk::STR | tk::SLICE | tk::DYN | tk::FOREIGN | tk::PARAM | tk::ALIAS_PROJ | tk::INFER)
        })
    }

    /// Whether the type `t` (a struct's last field) is or may be unsized: a slice, `str`, `dyn`, an extern type, a
    /// parameter or projection, or a struct or tuple whose own tail is. (`maybe_unsized` only looks at nodes with
    /// flags: a concrete `dyn Tr` or `[u8]` has none.)
    fn tail_maybe_unsized(&mut self, t: u32) -> bool {
        let mut t = t;
        for _ in 0..16 {
            if t == 0 || t == crate::consts::UNSET || t & crate::consts::CONST_TAG != 0 {
                return false;
            }
            let e = self.tcx.ent(t);
            match e[0] {
                tk::STR | tk::SLICE | tk::DYN | tk::FOREIGN | tk::PARAM | tk::ALIAS_PROJ | tk::INFER => return true,
                tk::TUPLE => match self.tcx.list(e[1]).last().copied() {
                    Some(l) => t = l,
                    None => return false,
                },
                tk::ADT => {
                    let a = self.tcx.list(e[2]).to_vec();
                    match self.struct_tail(e[1], &a) {
                        Some(n) => t = n,
                        None => return false,
                    }
                }
                _ => return false,
            }
        }
        false
    }

    /// The builtin impl of lang trait `lkind` for `goal = [Self, args..]`: `Some(nested obligations)` if one exists.
    pub(crate) fn builtin_cand(&mut self, lkind: u32, goal: &[u32]) -> Option<Vec<Obl>> {
        let me = goal[0];
        let e = self.tcx.ent(me);
        let kind = e[0];
        let trait_of = |s: &Self, l: u32| s.w.lang_def[l as usize - 1];
        let yes = Some(Vec::new());
        if let Some(c) = self.tcx.coro_of(me) {
            return self.coro_cand(lkind, goal, c);
        }
        match lkind {
            lk::POINTEE_SIZED | lk::POINTEE | lk::DISCR_KIND | lk::DESTRUCT => yes,
            // `FnPtr` (its `addr` is a compiler-made body): fn pointers only, not fn items.
            lk::FN_PTR_TRAIT => (kind == tk::FN_PTR).then(Vec::new),
            lk::META_SIZED | lk::SIZED => {
                let unsized_ok = lkind == lk::META_SIZED;
                match kind {
                    tk::INT
                    | tk::UINT
                    | tk::FLOAT
                    | tk::BOOL
                    | tk::CHAR
                    | tk::NEVER
                    | tk::REF
                    | tk::REF_MUT
                    | tk::PTR_CONST
                    | tk::PTR_MUT
                    | tk::FN_DEF
                    | tk::FN_PTR
                    | tk::CLOSURE
                    | tk::ARRAY
                    | tk::ERROR => yes,
                    // `impl Trait` has an implicit `Sized` item bound (`?Sized` opaques are not in std's signatures).
                    tk::ALIAS_OPAQUE => yes,
                    tk::STR | tk::SLICE | tk::DYN => unsized_ok.then(Vec::new),
                    tk::TUPLE => {
                        let l = self.tcx.list(e[1]);
                        match l.last() {
                            Some(&last) if self.maybe_unsized(last) => {
                                Some(vec![Obl::Trait { def: trait_of(self, lkind), args: vec![last] }])
                            }
                            _ => yes,
                        }
                    }
                    tk::ADT => {
                        let args = self.tcx.list(e[2]).to_vec();
                        if !args.iter().any(|&a| a & crate::consts::CONST_TAG == 0 && self.maybe_unsized(a)) {
                            return yes;
                        }
                        match self.struct_tail(e[1], &args) {
                            Some(tail) => Some(vec![Obl::Trait { def: trait_of(self, lkind), args: vec![tail] }]),
                            None => yes,
                        }
                    }
                    _ => None,
                }
            }
            lk::COPY | lk::CLONE => {
                // rustc 1.99: scalars, references, pointers and arrays have library impls; only fn items, fn
                // pointers, tuples and closures are builtin.
                let me_trait = trait_of(self, lkind);
                match kind {
                    tk::FN_DEF | tk::FN_PTR | tk::ERROR => yes,
                    tk::TUPLE => {
                        Some(self.tcx.list(e[1]).iter().map(|&x| Obl::Trait { def: me_trait, args: vec![x] }).collect())
                    }
                    tk::CLOSURE => {
                        let up = *self.tcx.list(e[2]).last()?;
                        Some(vec![Obl::Trait { def: me_trait, args: vec![up] }])
                    }
                    _ => None,
                }
            }
            lk::TUPLE => (kind == tk::TUPLE).then(Vec::new),
            // A struct's, union's or tuple's field (not an enum variant's: rustc gives those no impl).
            lk::FIELD => self
                .frt_field(me)
                .filter(|&(base, _)| {
                    !(self.tcx.kind(base) == tk::ADT && self.w.kind(self.tcx.ent(base)[1]) == dk::ENUM)
                })
                .map(|_| Vec::new()),
            lk::FN | lk::FN_MUT | lk::FN_ONCE | lk::ASYNC_FN | lk::ASYNC_FN_MUT | lk::ASYNC_FN_ONCE => {
                let sig = self.fn_sig(me)?;
                if sig.header & fnh::UNSAFE != 0 || sig.header >> fnh::ABI_SHIFT != 0 {
                    return None;
                }
                if let Some(k) = sig.closure_kind {
                    let want = match lkind {
                        lk::FN | lk::ASYNC_FN => 0,
                        lk::FN_MUT | lk::ASYNC_FN_MUT => 1,
                        _ => 2,
                    };
                    if k > want {
                        return None;
                    }
                }
                let tup = self.tcx.tuple(&sig.inputs);
                let mut v = vec![Obl::Eq(goal[1], tup)];
                // `AsyncFn*` of a callable whose output is a future (rustc's `AsyncClosureCandidate`). A closure's
                // output may still be open while its body is checked: an `async` closure's always is one.
                // (An opaque output's bounds are known in the environment of a goal that mentions it, not here: an
                // `async fn` item's future is one.)
                if matches!(lkind, lk::ASYNC_FN | lk::ASYNC_FN_MUT | lk::ASYNC_FN_ONCE)
                    && kind != tk::CLOSURE
                    && self.tcx.flags(sig.output) & crate::consts::tf::HAS_OPAQUE == 0
                {
                    v.push(Obl::Trait { def: trait_of(self, lk::FUTURE), args: vec![sig.output] });
                }
                Some(v)
            }
            lk::UNSIZE => {
                let tgt = goal[1];
                let (se, te) = (e, self.tcx.ent(tgt));
                match (se[0], te[0]) {
                    (tk::ARRAY, tk::SLICE) => Some(vec![Obl::Eq(se[1], te[1])]),
                    (tk::DYN, tk::DYN) => yes,
                    (_, tk::DYN) if !matches!(se[0], tk::SLICE | tk::STR) => {
                        let l = self.tcx.list(te[1]).to_vec();
                        let p = dyn_parts(&l);
                        let mut args = vec![me];
                        args.extend_from_slice(&l[p.args]);
                        // The object's projection bounds hold for the source too (`Closure: Unsize<dyn Fn(A) -> R>`
                        // needs `<Closure as FnOnce<A>>::Output == R`, which gives a closure its return type).
                        let mut v = vec![];
                        for pair in l[p.binds.clone()].chunks(2) {
                            let alias = self.tcx.alias(pair[0], &args);
                            v.push(Obl::Proj { alias, term: pair[1] });
                        }
                        if p.principal != u32::MAX {
                            v.insert(0, Obl::Trait { def: p.principal, args });
                        }
                        let sized = self.w.lang_def[lk::SIZED as usize - 1];
                        v.push(Obl::Trait { def: sized, args: vec![me] });
                        Some(v)
                    }
                    (tk::ADT, tk::ADT) if se[1] == te[1] => yes,
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The future an `FnOnce` / `AsyncFnOnce` call of the `async` closure `me` (signature `s`) returns: the body's
    /// coroutine type with the `CL_MOVE` marker and the upvars `(closure, args)` (`consts::coro`). `None` for another
    /// callable.
    pub(crate) fn by_move_future(&mut self, me: u32, s: &Sig) -> Option<u32> {
        use crate::consts::coro;
        if self.tcx.kind(me) != tk::CLOSURE || self.tcx.coro_of(s.output)?.cl != coro::CL_BODY {
            return None;
        }
        let e = self.tcx.ent(s.output);
        let mut a = self.tcx.list(e[2]).to_vec();
        let n = a.len();
        a[n - 3] = self.tcx.tuple(&[ty::UINT0 + coro::ASYNC, ty::UNIT, ty::INT0 + coro::CL_MOVE]);
        let ins = self.tcx.tuple(&s.inputs);
        a[n - 1] = self.tcx.tuple(&[me, ins]);
        let l = self.tcx.intern_list(&a);
        Some(self.tcx.mk(tk::CLOSURE, e[1], l))
    }

    /// The term the opaque type `o` binds its projection `item` to among its bounds (`<o as Future>::Output == T` of an
    /// `async fn`'s future), substituted with its arguments.
    fn opaque_bound_term(&mut self, o: u32, item: u32) -> Option<u32> {
        if self.tcx.kind(o) != tk::ALIAS_OPAQUE {
            return None;
        }
        let e = self.tcx.ent(o);
        let args = self.tcx.list(e[2]).to_vec();
        let pr = self.w.preds_of(e[1]).iter().copied().find(|p| {
            p.kind == crate::consts::pk::PROJ && !p.neg && p.a != 0 && {
                let al = self.tcx.ent(p.a);
                al[0] == tk::ALIAS_PROJ && al[1] == item
            }
        })?;
        Some(self.tcx.subst(pr.b, &args))
    }

    /// `by_move_future` of the closure type `me`.
    pub fn by_move_of(&mut self, me: u32) -> Option<u32> {
        let s = self.fn_sig(me)?;
        self.by_move_future(me, &s)
    }

    /// The builtin impls of a coroutine (`consts::coro`): its flavor's trait, `Sized`, the marker traits. Not `Fn*`,
    /// `Copy` or `Clone` (rustc's `coroutine_clone` is not modelled).
    fn coro_cand(&mut self, lkind: u32, goal: &[u32], c: crate::solve_cpu::tcx::Coro) -> Option<Vec<Obl>> {
        use crate::consts::coro;
        let yes = Some(Vec::new());
        match lkind {
            lk::POINTEE_SIZED | lk::POINTEE | lk::DISCR_KIND | lk::DESTRUCT | lk::META_SIZED | lk::SIZED => yes,
            lk::COROUTINE if c.flavor == coro::PLAIN => {
                let r = *goal.get(1)?;
                Some(vec![Obl::Eq(r, c.resume)])
            }
            lk::FUTURE if c.flavor == coro::ASYNC => yes,
            lk::ITERATOR if c.flavor == coro::GEN => yes,
            lk::ASYNC_ITERATOR if c.flavor == coro::ASYNC_GEN => yes,
            _ => None,
        }
    }

    /// Normalization of an assoc type of a builtin trait.
    pub(crate) fn builtin_proj(&mut self, item: u32, args: &[u32]) -> BiProj {
        let me = args[0];
        let e = self.tcx.ent(me);
        if let Some(c) = self.tcx.coro_of(me) {
            // `Coroutine::{Yield, Return}`, `Future::Output`, `Iterator::Item`, `AsyncIterator::Item`; the
            // discriminant is the state, a `u32`.
            let parent = self.w.lk(self.w.parent(item));
            match self.w.lk(item) {
                lk::COROUTINE_YIELD => return BiProj::Term(c.yield_),
                lk::COROUTINE_RETURN | lk::FUTURE_OUTPUT => return BiProj::Term(c.ret),
                lk::DISCRIMINANT_TYPE => return BiProj::Term(ty::UINT0 + 2),
                _ if matches!(parent, lk::ITERATOR | lk::ASYNC_ITERATOR) => return BiProj::Term(c.yield_),
                _ => {}
            }
        }
        match self.w.lk(item) {
            // `FnOnce::Output`, `AsyncFnOnce::CallOnceFuture`: the output, or the by-move future of an `async`
            // closure; `AsyncFnMut::CallRefFuture`: the output; `AsyncFnOnce::Output`: the output's `Future::Output`.
            l @ (lk::FN_ONCE_OUTPUT | lk::CALL_ONCE_FUTURE | lk::CALL_REF_FUTURE | lk::ASYNC_FN_ONCE_OUTPUT) => {
                match self.fn_sig(me) {
                    Some(s) => BiProj::Term(match l {
                        lk::CALL_REF_FUTURE => s.output,
                        lk::ASYNC_FN_ONCE_OUTPUT => {
                            let out = self.w.lang_def[lk::FUTURE_OUTPUT as usize - 1];
                            match self.opaque_bound_term(s.output, out) {
                                Some(t) => t,
                                None => self.tcx.alias(out, &[s.output]),
                            }
                        }
                        _ => self.by_move_future(me, &s).unwrap_or(s.output),
                    }),
                    None if matches!(e[0], tk::PARAM | tk::ALIAS_PROJ) => BiProj::Rigid,
                    None => BiProj::Unsupported,
                }
            }
            l @ (lk::FIELD_BASE | lk::FIELD_TYPE) => match self.frt_field(me) {
                Some((base, ft)) => BiProj::Term(if l == lk::FIELD_BASE { base } else { ft }),
                None if matches!(e[0], tk::PARAM | tk::ALIAS_PROJ | tk::INFER) => BiProj::Rigid,
                None => BiProj::Unsupported,
            },
            lk::DISCRIMINANT_TYPE => match e[0] {
                tk::PARAM | tk::ALIAS_PROJ | tk::INFER => BiProj::Rigid,
                // `repr(int)`'s type, else `isize` (rustc's `ReprOptions::discr_type`).
                tk::ADT if self.w.kind(e[1]) == dk::ENUM => {
                    BiProj::Term(self.w.discr_ty.get(&e[1]).copied().unwrap_or(ty::INT0 + 5))
                }
                _ => BiProj::Term(ty::UINT0),
            },
            lk::METADATA_TYPE => match e[0] {
                tk::PARAM | tk::ALIAS_PROJ | tk::INFER => BiProj::Rigid,
                tk::STR | tk::SLICE => BiProj::Term(ty::UINT0 + 5),
                tk::DYN => {
                    let d = self.w.lang_def[lk::DYN_METADATA as usize - 1];
                    if d == crate::consts::NONE { BiProj::Unsupported } else { BiProj::Term(self.tcx.adt(d, &[me])) }
                }
                tk::TUPLE => match self.tcx.list(e[1]).last().copied() {
                    Some(l) if self.maybe_unsized(l) => BiProj::Term(self.tcx.alias(item, &[l])),
                    _ => BiProj::Term(ty::UNIT),
                },
                // A struct's is its tail's: through a generic argument (`Foo<[T]>`) or written in the struct
                // (`struct Qux { f: dyn Tr }`, `CStr`'s `[c_char]`).
                tk::ADT => {
                    let a = self.tcx.list(e[2]).to_vec();
                    match self.struct_tail(e[1], &a) {
                        Some(t)
                            if self.tail_maybe_unsized(t)
                                || a.iter().any(|&x| x & crate::consts::CONST_TAG == 0 && self.maybe_unsized(x)) =>
                        {
                            BiProj::Term(self.tcx.alias(item, &[t]))
                        }
                        _ => BiProj::Term(ty::UNIT),
                    }
                }
                tk::FOREIGN => BiProj::Term(ty::UNIT),
                _ => BiProj::Term(ty::UNIT),
            },
            _ => BiProj::Unsupported,
        }
    }
}
