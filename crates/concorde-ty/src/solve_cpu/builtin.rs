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

    /// The last field type of a struct, instantiated with `args_list`, if `adt` is a struct with fields and its tail
    /// could be unsized (`None` for non-structs, empty structs, or always-sized outer field kinds).
    fn struct_tail(&mut self, adt: u32, args_list: u32) -> Option<u32> {
        if self.w.kind(adt) != dk::STRUCT {
            return None;
        }
        let f = *self.w.fields.get(&adt)?.last()?;
        let t = self.w.ty_of[f as usize];
        if t == 0 || t == crate::consts::UNSET {
            return None;
        }
        let te = self.tcx.ent(t);
        if !matches!(
            te[0],
            tk::STR | tk::SLICE | tk::DYN | tk::FOREIGN | tk::PARAM | tk::ALIAS_PROJ | tk::INFER | tk::TUPLE | tk::ADT
        ) {
            return None;
        }
        let args = self.tcx.list(args_list);
        if args.is_empty() || self.tcx.flags(t) & crate::consts::tf::HAS_PARAM == 0 {
            return Some(t);
        }
        if te[0] == tk::PARAM {
            return Some(args.get(te[1] as usize).copied().unwrap_or(t));
        }
        let args = args.to_vec();
        Some(self.tcx.subst(t, &args))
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

    /// Whether the type `t` (a struct's or tuple's last field) is or may be unsized: a slice, `str`, `dyn`, an extern
    /// type, a parameter, projection or infer var, or a struct or tuple whose own tail is.
    fn tail_maybe_unsized(&mut self, t: u32) -> bool {
        let mut t = t;
        for _ in 0..32 {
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
                tk::ADT => match self.struct_tail(e[1], e[2]) {
                    Some(n) => t = n,
                    None => return false,
                },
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
                    tk::TUPLE => match self.tcx.list(e[1]).last().copied() {
                        Some(last) if self.tail_maybe_unsized(last) => {
                            Some(vec![Obl::Trait { def: trait_of(self, lkind), args: vec![last] }])
                        }
                        _ => yes,
                    },
                    tk::ADT => match self.struct_tail(e[1], e[2]) {
                        Some(tail) if self.tail_maybe_unsized(tail) => {
                            Some(vec![Obl::Trait { def: trait_of(self, lkind), args: vec![tail] }])
                        }
                        _ => yes,
                    },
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
                    Some(l) if self.tail_maybe_unsized(l) => BiProj::Term(self.tcx.alias(item, &[l])),
                    _ => BiProj::Term(ty::UNIT),
                },
                // A struct's is its tail's: through a generic argument (`Foo<[T]>`) or written in the struct
                // (`struct Qux { f: dyn Tr }`, `CStr`'s `[c_char]`, `OsStr`'s `Slice`).
                tk::ADT => match self.struct_tail(e[1], e[2]) {
                    Some(t) if self.tail_maybe_unsized(t) => BiProj::Term(self.tcx.alias(item, &[t])),
                    _ => BiProj::Term(ty::UNIT),
                },
                _ => BiProj::Term(ty::UNIT),
            },
            _ => BiProj::Unsupported,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::goal::Status;
    use super::super::world::{DefInfo, World};
    use super::super::{Solver, Tcx};
    use super::*;
    use crate::consts::{EMPTY_LIST, NONE};
    use crate::interner::TyView;

    /// Concrete DST structs without generic parameters (`OsStr` -> `Slice` -> `[u8]`), tuples ending in them
    /// (`(u8, OsStr)`), extern-type wrappers (`ExternWrap` -> `FOREIGN`), and sized wrappers over `?Sized` params
    /// (`PtrWrap<T: ?Sized>(*const T)`).
    #[test]
    fn concrete_dst_sized_and_metadata() {
        let mut ents = [[0u32; 4]; ty::N_PRESEEDED as usize];
        ents[ty::UINT0 as usize] = [tk::UINT, 0, 0, 0];
        ents[(ty::UINT0 + 5) as usize] = [tk::UINT, 5, 0, 0];
        ents[ty::UNIT as usize] = [tk::TUPLE, EMPTY_LIST, 0, 0];
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let u8_ty = ty::UINT0;
        let usize_ty = ty::UINT0 + 5;
        let slice_u8 = tcx.mk(tk::SLICE, u8_ty, 0);
        let t_param = tcx.mk(tk::PARAM, 0, 0);
        let ptr_t = tcx.mk(tk::PTR_CONST, t_param, 0);

        // Defs:
        // 0 mod, 1 Sized, 2 MetaSized, 3 Pointee, 4 Pointee::Metadata,
        // 5 Slice { 6: [u8] }, 7 OsStr { 8: Slice },
        // 9 ExternTy (foreign), 10 ExternWrap { 11: ExternTy },
        // 12 PtrWrap<T> { 13: *const T }.
        let slice_adt = tcx.adt(5, &[]);
        let os_str_adt = tcx.adt(7, &[]);
        let tup_os_str = tcx.tuple(&[u8_ty, os_str_adt]);
        let extern_ty = tcx.mk(tk::FOREIGN, 9, 0);
        let extern_wrap = tcx.adt(10, &[]);
        let ptr_wrap_os_str = tcx.adt(12, &[os_str_adt]);

        let def = |kind, parent| DefInfo { kind, parent, ..Default::default() };
        let defs = vec![
            def(dk::MOD, NONE),
            def(dk::TRAIT, 0),
            def(dk::TRAIT, 0),
            def(dk::TRAIT, 0),
            def(dk::ASSOC_TY, 3),
            def(dk::STRUCT, 0),
            def(dk::FIELD, 5),
            def(dk::STRUCT, 0),
            def(dk::FIELD, 7),
            def(dk::FOREIGN_TY, 0),
            def(dk::STRUCT, 0),
            def(dk::FIELD, 10),
            def(dk::STRUCT, 0),
            def(dk::FIELD, 12),
        ];
        let n = defs.len();
        let mut lang = vec![0u8; n];
        lang[1] = lk::SIZED as u8;
        lang[2] = lk::META_SIZED as u8;
        lang[3] = lk::POINTEE as u8;
        lang[4] = lk::METADATA_TYPE as u8;
        let mut ty_of = vec![0u32; n];
        ty_of[6] = slice_u8;
        ty_of[8] = slice_adt;
        ty_of[11] = extern_ty;
        ty_of[13] = ptr_t;
        let mut gen_total = vec![0u32; n];
        gen_total[1] = 1;
        gen_total[2] = 1;
        gen_total[3] = 1;
        gen_total[4] = 1;
        gen_total[12] = 1;
        let mut w = World {
            defs,
            gen_total,
            gen_own: vec![0; n],
            lang,
            ty_of,
            pred_first: vec![0; n],
            pred_count: vec![0; n],
            ..Default::default()
        };
        w.lang_def[lk::SIZED as usize - 1] = 1;
        w.lang_def[lk::META_SIZED as usize - 1] = 2;
        w.lang_def[lk::POINTEE as usize - 1] = 3;
        w.lang_def[lk::METADATA_TYPE as usize - 1] = 4;
        w.fields.insert(5, vec![6]);
        w.fields.insert(7, vec![8]);
        w.fields.insert(10, vec![11]);
        w.fields.insert(12, vec![13]);

        let mut s = Solver::new(&w, tcx);
        assert_eq!(s.eval(1, &[os_str_adt], 0).ans.status, Status::No);
        assert_eq!(s.eval(2, &[os_str_adt], 0).ans.status, Status::Ok);
        let meta = s.project(4, &[os_str_adt], 0);
        assert_eq!(meta.ans.status, Status::Ok);
        assert_eq!(s.term(&meta), usize_ty);

        assert_eq!(s.eval(1, &[tup_os_str], 0).ans.status, Status::No);
        assert_eq!(s.eval(2, &[tup_os_str], 0).ans.status, Status::Ok);
        let tmeta = s.project(4, &[tup_os_str], 0);
        assert_eq!(tmeta.ans.status, Status::Ok);
        assert_eq!(s.term(&tmeta), usize_ty);

        assert_eq!(s.eval(1, &[extern_wrap], 0).ans.status, Status::No);
        assert_eq!(s.eval(2, &[extern_wrap], 0).ans.status, Status::No);

        assert_eq!(s.eval(1, &[ptr_wrap_os_str], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(2, &[ptr_wrap_os_str], 0).ans.status, Status::Ok);
        let pmeta = s.project(4, &[ptr_wrap_os_str], 0);
        assert_eq!(pmeta.ans.status, Status::Ok);
        assert_eq!(s.term(&pmeta), ty::UNIT);
    }
}
