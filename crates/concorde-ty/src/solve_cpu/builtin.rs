//! Builtin impls (the lang-item traits rustc implements itself) and builtin projections.

use super::consts::lk;
use super::solver::Solver;
use super::step_cand::{Obl, OblArgs};
use super::tcx::dyn_parts;
use super::unify::{unify_args, with_ustate};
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
    /// Zero-allocation callable metadata `(header, closure_kind)` for `builtin_cand_has_nested`: succeeds iff `fn_sig`
    /// would succeed, without substituting inputs, interning a `FN_PTR`, or allocating `Vec<u32>`.
    fn fn_sig_call_check(&self, t: u32) -> Option<(u32, Option<u32>)> {
        let e = self.tcx.ent(t);
        let (fnptr, kind) = match e[0] {
            tk::FN_PTR => (t, None),
            tk::FN_DEF => {
                let def = e[1];
                let sig = self.w.ty_of.get(def as usize).copied().unwrap_or(0);
                if sig != 0 && self.tcx.kind(sig) == tk::FN_PTR {
                    (sig, None)
                } else if matches!(self.w.kind(def), dk::VARIANT | dk::STRUCT) {
                    if let Some(fields) = self.w.fields.get(&def) {
                        for &f in fields {
                            let ft = *self.w.ty_of.get(f as usize)?;
                            if ft == 0 || ft == crate::consts::UNSET {
                                return None;
                            }
                        }
                    }
                    let adt = if self.w.kind(def) == dk::VARIANT { self.w.parent(def) } else { def };
                    if adt == crate::consts::NONE {
                        return None;
                    }
                    return Some((0, None));
                } else {
                    return None;
                }
            }
            tk::CLOSURE => {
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
        Some((l[0], kind))
    }

    /// Output type of a callable (`FN_PTR`, `FN_DEF`, or non-coroutine `CLOSURE`) without allocating `inputs: Vec<u32>`
    /// or substituting/interning the full `FN_PTR` signature.
    fn fn_sig_output(&mut self, t: u32) -> Option<u32> {
        let e = self.tcx.ent(t);
        match e[0] {
            tk::FN_PTR => {
                let l = self.tcx.list(e[1]);
                Some(l[l.len() - 1])
            }
            tk::FN_DEF => {
                let def = e[1];
                let sig = self.w.ty_of.get(def as usize).copied().unwrap_or(0);
                if sig != 0 && self.tcx.kind(sig) == tk::FN_PTR {
                    let l = self.tcx.list(self.tcx.ent(sig)[1]);
                    let raw_out = l[l.len() - 1];
                    let al = self.tcx.list(e[2]);
                    if al.is_empty()
                        || raw_out == 0
                        || raw_out == crate::consts::UNSET
                        || (raw_out & crate::consts::CONST_TAG == 0
                            && self.tcx.flags(raw_out) & crate::consts::tf::HAS_PARAM == 0)
                    {
                        return Some(raw_out);
                    }
                    if al.len() <= 8 {
                        let mut buf = [0u32; 8];
                        buf[..al.len()].copy_from_slice(al);
                        Some(self.tcx.subst(raw_out, &buf[..al.len()]))
                    } else {
                        let args = al.to_vec();
                        Some(self.tcx.subst(raw_out, &args))
                    }
                } else if matches!(self.w.kind(def), dk::VARIANT | dk::STRUCT) {
                    if let Some(fields) = self.w.fields.get(&def) {
                        for &f in fields {
                            let ft = *self.w.ty_of.get(f as usize)?;
                            if ft == 0 || ft == crate::consts::UNSET {
                                return None;
                            }
                        }
                    }
                    let adt = if self.w.kind(def) == dk::VARIANT { self.w.parent(def) } else { def };
                    if adt == crate::consts::NONE {
                        return None;
                    }
                    let al = self.tcx.list(e[2]);
                    if al.len() <= 8 {
                        let mut buf = [0u32; 8];
                        buf[..al.len()].copy_from_slice(al);
                        Some(self.tcx.adt(adt, &buf[..al.len()]))
                    } else {
                        let args = al.to_vec();
                        Some(self.tcx.adt(adt, &args))
                    }
                } else {
                    None
                }
            }
            tk::CLOSURE => {
                if self.tcx.coro_of(t).is_some() {
                    return None;
                }
                let a = self.tcx.list(e[2]);
                if a.len() < 3 {
                    return None;
                }
                let sig = a[a.len() - 2];
                if self.tcx.kind(sig) != tk::FN_PTR {
                    return None;
                }
                let l = self.tcx.list(self.tcx.ent(sig)[1]);
                Some(l[l.len() - 1])
            }
            _ => None,
        }
    }

    pub(crate) fn fn_sig(&mut self, t: u32) -> Option<Sig> {
        let e = self.tcx.ent(t);
        let (fnptr, kind) = match e[0] {
            tk::FN_PTR => (t, None),
            tk::FN_DEF => {
                let def = e[1];
                let sig = self.w.ty_of.get(def as usize).copied().unwrap_or(0);
                if sig != 0 && self.tcx.kind(sig) == tk::FN_PTR {
                    let al = self.tcx.list(e[2]);
                    if al.is_empty() || self.tcx.flags(sig) & crate::consts::tf::HAS_PARAM == 0 {
                        (sig, None)
                    } else if al.len() <= 8 {
                        let mut buf = [0u32; 8];
                        buf[..al.len()].copy_from_slice(al);
                        (self.tcx.subst(sig, &buf[..al.len()]), None)
                    } else {
                        let args = al.to_vec();
                        (self.tcx.subst(sig, &args), None)
                    }
                } else if matches!(self.w.kind(def), dk::VARIANT | dk::STRUCT) {
                    let mut args_stack = [0u32; 8];
                    let args_heap: Vec<u32>;
                    let args: &[u32] = {
                        let al = self.tcx.list(e[2]);
                        if al.len() <= 8 {
                            args_stack[..al.len()].copy_from_slice(al);
                            &args_stack[..al.len()]
                        } else {
                            args_heap = al.to_vec();
                            &args_heap
                        }
                    };
                    // Tuple variant (`ConcreteInt::U32`) or tuple struct constructor used as a callable `FN_DEF`.
                    let mut inputs = Vec::new();
                    if let Some(fields) = self.w.fields.get(&def) {
                        inputs.reserve(fields.len());
                        for &f in fields {
                            let ft = *self.w.ty_of.get(f as usize)?;
                            if ft == 0 || ft == crate::consts::UNSET {
                                return None;
                            }
                            inputs.push(self.tcx.subst(ft, args));
                        }
                    }
                    let adt = if self.w.kind(def) == dk::VARIANT { self.w.parent(def) } else { def };
                    if adt == crate::consts::NONE {
                        return None;
                    }
                    let output = self.tcx.adt(adt, args);
                    return Some(Sig { inputs, output, header: 0, closure_kind: None });
                } else {
                    return None;
                }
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

    /// `(inputs, output)` of a callable type (`FN_PTR`, `FN_DEF` including tuple variant/struct constructors, or
    /// non-coroutine `CLOSURE`).
    pub fn fn_sig_io(&mut self, t: u32) -> Option<(Vec<u32>, u32)> {
        let s = self.fn_sig(t)?;
        Some((s.inputs, s.output))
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
        if args.len() <= 8 {
            let mut buf = [0u32; 8];
            buf[..args.len()].copy_from_slice(args);
            Some(self.tcx.subst(t, &buf[..args.len()]))
        } else {
            let args = args.to_vec();
            Some(self.tcx.subst(t, &args))
        }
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

    /// The possibly-unsized tail field of a tuple or struct entry, if any.
    fn unsized_tail(&mut self, e: [u32; 4]) -> Option<u32> {
        let tail = match e[0] {
            tk::TUPLE => self.tcx.list(e[1]).last().copied()?,
            tk::ADT => self.struct_tail(e[1], e[2])?,
            _ => return None,
        };
        self.tail_maybe_unsized(tail).then_some(tail)
    }

    /// Fast predicate for `assemble`: equivalent to `self.auto_cand(tr, me).map(|obls| !obls.is_empty())`,
    /// short-circuiting on the first non-trivial field with zero `Vec<Obl>` allocations.
    pub(crate) fn auto_cand_has_nested(&mut self, tr: u32, me: u32) -> Option<bool> {
        if me == 0 || me == crate::consts::UNSET || me & crate::consts::CONST_TAG != 0 {
            return None;
        }
        let e = self.tcx.ent(me);
        let needs_obl = |s: &Self, ft: u32| -> bool {
            if ft == 0 || ft == crate::consts::UNSET || ft & crate::consts::CONST_TAG != 0 {
                return false;
            }
            let fk = s.tcx.kind(ft);
            !(matches!(
                fk,
                tk::INT
                    | tk::UINT
                    | tk::FLOAT
                    | tk::BOOL
                    | tk::CHAR
                    | tk::NEVER
                    | tk::STR
                    | tk::FN_DEF
                    | tk::FN_PTR
                    | tk::ERROR
            ) && s.w.impls_for(tr, super::assemble::simp_of(&s.tcx, ft)).0.next().is_none())
        };
        match e[0] {
            tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::BOOL
            | tk::CHAR
            | tk::NEVER
            | tk::STR
            | tk::FN_DEF
            | tk::FN_PTR
            | tk::FOREIGN
            | tk::ERROR
            | tk::ALIAS_OPAQUE => Some(false),
            tk::INFER if matches!(e[2], 1 | 2) => Some(false),
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::ARRAY | tk::SLICE => Some(needs_obl(self, e[1])),
            tk::TUPLE => Some(self.tcx.list(e[1]).iter().any(|&ft| needs_obl(self, ft))),
            tk::CLOSURE => {
                let up = *self.tcx.list(e[2]).last()?;
                Some(needs_obl(self, up))
            }
            tk::ADT => {
                let adt = e[1];
                let phantom = self.w.lang_def[lk::PHANTOM_DATA as usize - 1];
                if phantom != crate::consts::NONE && adt == phantom {
                    return Some(self.tcx.list(e[2]).first().is_some_and(|&t| needs_obl(self, t)));
                }
                let mut args_stack = [0u32; 8];
                let args_heap: Vec<u32>;
                let args: &[u32] = {
                    let l = self.tcx.list(e[2]);
                    if l.len() <= 8 {
                        args_stack[..l.len()].copy_from_slice(l);
                        &args_stack[..l.len()]
                    } else {
                        args_heap = l.to_vec();
                        &args_heap
                    }
                };
                let check_fields = |s: &mut Self, fs: &[u32]| -> bool {
                    for &f in fs {
                        let ft = s.w.ty_of.get(f as usize).copied().unwrap_or(0);
                        if ft == 0 || ft == crate::consts::UNSET {
                            continue;
                        }
                        let inst = if args.is_empty() || s.tcx.flags(ft) & crate::consts::tf::HAS_PARAM == 0 {
                            ft
                        } else {
                            s.tcx.subst(ft, args)
                        };
                        if needs_obl(s, inst) {
                            return true;
                        }
                    }
                    false
                };
                match self.w.kind(adt) {
                    dk::STRUCT | dk::UNION => {
                        if let Some(fs) = self.w.fields.get(&adt)
                            && check_fields(self, fs)
                        {
                            return Some(true);
                        }
                    }
                    dk::ENUM => {
                        if let Some(vars) = self.w.fields.get(&adt) {
                            for &v in vars {
                                if let Some(fs) = self.w.fields.get(&v)
                                    && check_fields(self, fs)
                                {
                                    return Some(true);
                                }
                            }
                        }
                    }
                    _ => {}
                }
                Some(false)
            }
            _ => None,
        }
    }

    /// Default structural obligations of an auto trait (`Send`, `Sync`, `Unpin`, `Freeze`, etc.) for `me` when no
    /// explicit positive/negative impl, env clause, alias bound, or `dyn` object candidate applies.
    /// `None` means `me` does not structurally implement `tr` (`PARAM`, `DYN`, unnormalized aliases, open infer vars).
    pub(crate) fn auto_cand(&mut self, tr: u32, me: u32) -> Option<Vec<Obl>> {
        if me == 0 || me == crate::consts::UNSET || me & crate::consts::CONST_TAG != 0 {
            return None;
        }
        let e = self.tcx.ent(me);
        let yes = Some(Vec::new());
        let mut obls = Vec::new();
        let mut seen_stack = [0u32; 8];
        let mut seen_n = 0usize;
        let mut seen_heap: Vec<u32> = Vec::new();
        let mut push_ty = |s: &Self, ft: u32| {
            if ft == 0 || ft == crate::consts::UNSET || ft & crate::consts::CONST_TAG != 0 {
                return;
            }
            let fk = s.tcx.kind(ft);
            if matches!(
                fk,
                tk::INT
                    | tk::UINT
                    | tk::FLOAT
                    | tk::BOOL
                    | tk::CHAR
                    | tk::NEVER
                    | tk::STR
                    | tk::FN_DEF
                    | tk::FN_PTR
                    | tk::ERROR
            ) && s.w.impls_for(tr, super::assemble::simp_of(&s.tcx, ft)).0.next().is_none()
            {
                return;
            }
            let dup = if seen_heap.is_empty() {
                seen_stack[..seen_n].contains(&ft)
            } else {
                seen_stack.contains(&ft) || seen_heap.contains(&ft)
            };
            if !dup {
                if seen_n < 8 {
                    seen_stack[seen_n] = ft;
                    seen_n += 1;
                } else {
                    seen_heap.push(ft);
                }
                obls.push(Obl::Trait { def: tr, args: OblArgs::one(ft) });
            }
        };
        match e[0] {
            tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::BOOL
            | tk::CHAR
            | tk::NEVER
            | tk::STR
            | tk::FN_DEF
            | tk::FN_PTR
            | tk::FOREIGN
            | tk::ERROR
            // Opaque `impl Trait` / `async fn` futures leak auto traits from their hidden type in rustc; during
            // type-checking (before hidden types are revealed) assume structurally satisfied unless negatively impl'd.
            | tk::ALIAS_OPAQUE => yes,
            // Integer / float class inference vars (`{integer}`, `{float}`) can only resolve to scalar primitives.
            tk::INFER if matches!(e[2], 1 | 2) => yes,
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::ARRAY | tk::SLICE => {
                push_ty(self, e[1]);
                Some(obls)
            }
            tk::TUPLE => {
                for &ft in self.tcx.list(e[1]) {
                    push_ty(self, ft);
                }
                Some(obls)
            }
            tk::CLOSURE => {
                let up = *self.tcx.list(e[2]).last()?;
                push_ty(self, up);
                Some(obls)
            }
            tk::ADT => {
                let adt = e[1];
                let mut args_stack = [0u32; 8];
                let args_heap: Vec<u32>;
                let args: &[u32] = {
                    let l = self.tcx.list(e[2]);
                    if l.len() <= 8 {
                        args_stack[..l.len()].copy_from_slice(l);
                        &args_stack[..l.len()]
                    } else {
                        args_heap = l.to_vec();
                        &args_heap
                    }
                };
                let phantom = self.w.lang_def[lk::PHANTOM_DATA as usize - 1];
                if phantom != crate::consts::NONE && adt == phantom {
                    if let Some(&t) = args.first() {
                        push_ty(self, t);
                    }
                    return Some(obls);
                }
                match self.w.kind(adt) {
                    dk::STRUCT | dk::UNION => {
                        if let Some(fs) = self.w.fields.get(&adt) {
                            for &f in fs {
                                let ft = self.w.ty_of.get(f as usize).copied().unwrap_or(0);
                                if ft == 0 || ft == crate::consts::UNSET {
                                    continue;
                                }
                                let inst = if args.is_empty() || self.tcx.flags(ft) & crate::consts::tf::HAS_PARAM == 0
                                {
                                    ft
                                } else {
                                    self.tcx.subst(ft, args)
                                };
                                push_ty(self, inst);
                            }
                        }
                    }
                    dk::ENUM => {
                        if let Some(vars) = self.w.fields.get(&adt) {
                            for &v in vars {
                                if let Some(fs) = self.w.fields.get(&v) {
                                    for &f in fs {
                                        let ft = self.w.ty_of.get(f as usize).copied().unwrap_or(0);
                                        if ft == 0 || ft == crate::consts::UNSET {
                                            continue;
                                        }
                                        let inst = if args.is_empty()
                                            || self.tcx.flags(ft) & crate::consts::tf::HAS_PARAM == 0
                                        {
                                            ft
                                        } else {
                                            self.tcx.subst(ft, args)
                                        };
                                        push_ty(self, inst);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                Some(obls)
            }
            _ => None,
        }
    }

    /// Whether trait alias `tr` (`pub trait Alias<..> = Foo + Bar;`) has any constituent trait/projection obligations.
    pub(crate) fn trait_alias_has_obls(&self, tr: u32) -> bool {
        self.preds(tr).iter().any(|pr| {
            !pr.neg
                && pr.tags & (crate::consts::pk::TAG_PRED | crate::consts::pk::TAG_SUPER) != 0
                && ((pr.kind == crate::consts::pk::TRAIT && pr.a != 0 && pr.a != crate::consts::UNSET)
                    || pr.kind == crate::consts::pk::PROJ)
        })
    }

    /// Constituent obligations of trait alias `tr` (`pub trait Alias<..> = Foo + Bar where ..;`) for `goal = [Self, args..]`.
    pub(crate) fn trait_alias_obls(&mut self, tr: u32, goal: &[u32]) -> Vec<Obl> {
        let mut obls = Vec::new();
        for &pr in self.preds(tr) {
            if pr.neg || pr.tags & (crate::consts::pk::TAG_PRED | crate::consts::pk::TAG_SUPER) == 0 {
                continue;
            }
            match pr.kind {
                crate::consts::pk::TRAIT if pr.a != 0 && pr.a != crate::consts::UNSET => {
                    let mut el_stack = [0u32; 8];
                    let el_heap: Vec<u32>;
                    let el: &[u32] = {
                        let l = self.tcx.list(pr.a);
                        if l.len() <= 8 {
                            el_stack[..l.len()].copy_from_slice(l);
                            &el_stack[..l.len()]
                        } else {
                            el_heap = l.to_vec();
                            &el_heap
                        }
                    };
                    let args = OblArgs::from_subst(&mut self.tcx, el, goal);
                    obls.push(Obl::Trait { def: pr.b, args });
                }
                crate::consts::pk::PROJ => {
                    let (alias, term) = (self.tcx.subst(pr.a, goal), self.tcx.subst(pr.b, goal));
                    obls.push(Obl::Proj { alias, term });
                }
                _ => {}
            }
        }
        obls
    }

    /// Fast predicate for `assemble`: equivalent to `self.builtin_cand(lkind, goal).map(|o| !o.is_empty())`,
    /// avoiding `Vec<Obl>` allocations for the hot `Sized`/`MetaSized`/`Copy`/`Clone`/`Unsize`/coroutine cases.
    pub(crate) fn builtin_cand_has_nested(&mut self, lkind: u32, goal: &[u32]) -> Option<bool> {
        let me = goal[0];
        let e = self.tcx.ent(me);
        let kind = e[0];
        if let Some(c) = self.tcx.coro_of(me) {
            use crate::consts::coro;
            return match lkind {
                lk::POINTEE_SIZED | lk::POINTEE | lk::DISCR_KIND | lk::DESTRUCT | lk::META_SIZED | lk::SIZED => {
                    Some(false)
                }
                lk::COROUTINE if c.flavor == coro::PLAIN => goal.get(1).map(|_| true),
                lk::FUTURE if c.flavor == coro::ASYNC => Some(false),
                lk::ITERATOR if c.flavor == coro::GEN => Some(false),
                lk::ASYNC_ITERATOR if c.flavor == coro::ASYNC_GEN => Some(false),
                _ => None,
            };
        }
        match lkind {
            lk::POINTEE_SIZED | lk::POINTEE | lk::DISCR_KIND | lk::DESTRUCT => Some(false),
            lk::FN_PTR_TRAIT => (kind == tk::FN_PTR).then_some(false),
            lk::TRY_AS_DYN => (kind == tk::DYN).then_some(false),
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
                    | tk::ERROR
                    | tk::ALIAS_OPAQUE => Some(false),
                    tk::INFER if matches!(e[2], 1 | 2) => Some(false),
                    tk::STR | tk::SLICE | tk::DYN => unsized_ok.then_some(false),
                    tk::TUPLE | tk::ADT => Some(self.unsized_tail(e).is_some()),
                    _ => None,
                }
            }
            lk::COPY | lk::CLONE => match kind {
                tk::FN_DEF | tk::FN_PTR | tk::ERROR => Some(false),
                tk::TUPLE => Some(!self.tcx.list(e[1]).is_empty()),
                tk::CLOSURE => self.tcx.list(e[2]).last().map(|_| true),
                _ => None,
            },
            lk::TUPLE => (kind == tk::TUPLE).then_some(false),
            lk::FN | lk::FN_MUT | lk::FN_ONCE | lk::ASYNC_FN | lk::ASYNC_FN_MUT | lk::ASYNC_FN_ONCE => {
                let (header, closure_kind) = self.fn_sig_call_check(me)?;
                if header & fnh::UNSAFE != 0 || header >> fnh::ABI_SHIFT != 0 {
                    return None;
                }
                if let Some(k) = closure_kind {
                    let want = match lkind {
                        lk::FN | lk::ASYNC_FN => 0,
                        lk::FN_MUT | lk::ASYNC_FN_MUT => 1,
                        _ => 2,
                    };
                    if k > want {
                        return None;
                    }
                }
                Some(true)
            }
            lk::UNSIZE => {
                let te = self.tcx.ent(goal[1]);
                match (kind, te[0]) {
                    (tk::ARRAY, tk::SLICE) => Some(true),
                    (tk::DYN, tk::DYN) => self.builtin_cand(lkind, goal).map(|o| !o.is_empty()),
                    (_, tk::DYN) if !matches!(kind, tk::SLICE | tk::STR) => Some(true),
                    (tk::ADT, tk::ADT) if e[1] == te[1] => Some(false),
                    _ => None,
                }
            }
            _ => self.builtin_cand(lkind, goal).map(|o| !o.is_empty()),
        }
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
            // `core::any::TryAsDynCompatible`: builtin for `dyn Trait` trait objects only.
            lk::TRY_AS_DYN => (kind == tk::DYN).then(Vec::new),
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
                    | tk::ERROR
                    // `impl Trait` has an implicit `Sized` item bound (`?Sized` opaques are not in std's signatures).
                    | tk::ALIAS_OPAQUE => yes,
                    // Integer / float class inference vars (`{integer}`, `{float}`) can only resolve to sized scalars.
                    tk::INFER if matches!(e[2], 1 | 2) => yes,
                    tk::STR | tk::SLICE | tk::DYN => unsized_ok.then(Vec::new),
                    tk::TUPLE | tk::ADT => match self.unsized_tail(e) {
                        Some(tail) => Some(vec![Obl::Trait { def: trait_of(self, lkind), args: OblArgs::one(tail) }]),
                        None => yes,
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
                        Some(self.tcx.list(e[1]).iter().map(|&x| Obl::Trait { def: me_trait, args: OblArgs::one(x) }).collect())
                    }
                    tk::CLOSURE => {
                        let up = *self.tcx.list(e[2]).last()?;
                        Some(vec![Obl::Trait { def: me_trait, args: OblArgs::one(up) }])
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
                    v.push(Obl::Trait { def: trait_of(self, lk::FUTURE), args: OblArgs::one(sig.output) });
                }
                Some(v)
            }
            lk::UNSIZE => {
                let tgt = goal[1];
                let (se, te) = (e, self.tcx.ent(tgt));
                match (se[0], te[0]) {
                    (tk::ARRAY, tk::SLICE) => Some(vec![Obl::Eq(se[1], te[1])]),
                    (tk::DYN, tk::DYN) => {
                        let sl = self.tcx.list(se[1]).to_vec();
                        let tl = self.tcx.list(te[1]).to_vec();
                        let (sp, tp) = (dyn_parts(&sl), dyn_parts(&tl));
                        let mut v = vec![];
                        if tp.principal != u32::MAX {
                            if sp.principal == u32::MAX {
                                return None;
                            }
                            let tgt_args = &tl[tp.args.clone()];
                            let mut matches = self
                                .object_traits(me)
                                .into_iter()
                                .filter(|(tr, sa)| *tr == tp.principal && sa.len() == 1 + tgt_args.len());
                            let picked = if let Some(first) = matches.next() {
                                let rest: Vec<_> = matches.collect();
                                if rest.is_empty() {
                                    Some(first)
                                } else {
                                    std::iter::once(first).chain(rest).find(|(_, sa)| {
                                        with_ustate(0, |st| unify_args(&self.tcx, &sa[1..], tgt_args, st, false))
                                    })
                                }
                            } else {
                                None
                            };
                            let (_, s_args) = picked?;
                            for (&a, &b) in s_args[1..].iter().zip(tgt_args) {
                                v.push(Obl::Eq(a, b));
                            }
                            let mut t_args = vec![me];
                            t_args.extend_from_slice(tgt_args);
                            for pair in tl[tp.binds.clone()].chunks(2) {
                                let alias = self.tcx.alias(pair[0], &t_args);
                                v.push(Obl::Proj { alias, term: pair[1] });
                            }
                        }
                        for &auto_tr in &tl[tp.autos] {
                            v.push(Obl::Trait { def: auto_tr, args: OblArgs::one(me) });
                        }
                        Some(v)
                    }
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
                            v.insert(0, Obl::Trait { def: p.principal, args: OblArgs::from_vec(args) });
                        }
                        for &auto_tr in &l[p.autos] {
                            v.push(Obl::Trait { def: auto_tr, args: OblArgs::one(me) });
                        }
                        let sized = self.w.lang_def[lk::SIZED as usize - 1];
                        v.push(Obl::Trait { def: sized, args: OblArgs::one(me) });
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
        let pr = self.w.preds_of(e[1]).iter().copied().find(|p| {
            p.kind == crate::consts::pk::PROJ && !p.neg && p.a != 0 && {
                let al = self.tcx.ent(p.a);
                al[0] == tk::ALIAS_PROJ && al[1] == item
            }
        })?;
        let al = self.tcx.list(e[2]);
        if al.is_empty()
            || pr.b == 0
            || pr.b == crate::consts::UNSET
            || (pr.b & crate::consts::CONST_TAG == 0 && self.tcx.flags(pr.b) & crate::consts::tf::HAS_PARAM == 0)
        {
            return Some(pr.b);
        }
        if al.len() <= 8 {
            let mut buf = [0u32; 8];
            buf[..al.len()].copy_from_slice(al);
            Some(self.tcx.subst(pr.b, &buf[..al.len()]))
        } else {
            let args = al.to_vec();
            Some(self.tcx.subst(pr.b, &args))
        }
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
                match self.fn_sig_output(me) {
                    Some(output) => BiProj::Term(match l {
                        lk::CALL_REF_FUTURE => output,
                        lk::ASYNC_FN_ONCE_OUTPUT => {
                            let out = self.w.lang_def[lk::FUTURE_OUTPUT as usize - 1];
                            match self.opaque_bound_term(output, out) {
                                Some(t) => t,
                                None => self.tcx.alias(out, &[output]),
                            }
                        }
                        _ => {
                            if e[0] == tk::CLOSURE
                                && self.tcx.coro_of(output).is_some_and(|c| c.cl == crate::consts::coro::CL_BODY)
                                && let Some(s) = self.fn_sig(me)
                                && let Some(bm) = self.by_move_future(me, &s)
                            {
                                bm
                            } else {
                                output
                            }
                        }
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
                tk::TUPLE | tk::ADT => BiProj::Term(match self.unsized_tail(e) {
                    Some(t) => self.tcx.alias(item, &[t]),
                    None => ty::UNIT,
                }),
                _ => BiProj::Term(ty::UNIT),
            },
            _ => BiProj::Unsupported,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Solver;
    use super::super::goal::Status;
    use super::super::test_util::{WorldB, tcx};
    use super::*;
    use crate::consts::NONE;

    #[test]
    fn concrete_dst_sized_and_metadata() {
        let mut tcx = tcx();
        let (u8_ty, usize_ty) = (ty::UINT0, ty::UINT0 + 5);
        let (slice_u8, t_param) = (tcx.mk(tk::SLICE, u8_ty, 0), tcx.mk(tk::PARAM, 0, 0));
        let ptr_t = tcx.mk(tk::PTR_CONST, t_param, 0);
        let (slice_adt, os_str_adt, extern_ty, extern_wrap) =
            (tcx.adt(5, &[]), tcx.adt(7, &[]), tcx.mk(tk::FOREIGN, 9, 0), tcx.adt(10, &[]));
        let (tup_os_str, ptr_wrap_os_str) = (tcx.tuple(&[u8_ty, os_str_adt]), tcx.adt(12, &[os_str_adt]));
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),
                (dk::TRAIT, 0, 0),
                (dk::TRAIT, 0, 0),
                (dk::ASSOC_TY, 3, 0),
                (dk::STRUCT, 0, 0),
                (dk::FIELD, 5, 0),
                (dk::STRUCT, 0, 0),
                (dk::FIELD, 7, 0),
                (dk::FOREIGN_TY, 0, 0),
                (dk::STRUCT, 0, 0),
                (dk::FIELD, 10, 0),
                (dk::STRUCT, 0, 0),
                (dk::FIELD, 12, 0),
            ],
            &[0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        );
        for (i, l) in [(1, lk::SIZED), (2, lk::META_SIZED), (3, lk::POINTEE), (4, lk::METADATA_TYPE)] {
            wb.lang(i, l);
        }
        (wb.w.ty_of[6], wb.w.ty_of[8], wb.w.ty_of[11], wb.w.ty_of[13]) = (slice_u8, slice_adt, extern_ty, ptr_t);
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);
        for (t, sized, meta_sized, meta_ty) in [
            (os_str_adt, Status::No, Status::Ok, Some(usize_ty)),
            (tup_os_str, Status::No, Status::Ok, Some(usize_ty)),
            (extern_wrap, Status::No, Status::No, None),
            (ptr_wrap_os_str, Status::Ok, Status::Ok, Some(ty::UNIT)),
        ] {
            assert_eq!(s.eval(1, &[t], 0).ans.status, sized);
            assert_eq!(s.eval(2, &[t], 0).ans.status, meta_sized);
            if let Some(expect) = meta_ty {
                let m = s.project(4, &[t], 0);
                assert_eq!(m.ans.status, Status::Ok);
                assert_eq!(s.term(&m), expect);
            }
        }
    }

    #[test]
    fn tuple_variant_and_struct_ctor_fn_sig_and_fnonce() {
        use crate::consts::{CONST_TAG, ck};
        let mut tcx = tcx();
        let (u32_ty, usize_ty) = (ty::UINT0 + 2, ty::UINT0 + 5);
        let n_param_const = CONST_TAG | tcx.intern_list(&[ck::PARAM, 0, 0, 0]);
        let c1_raw = tcx.intern_list(&[ck::VALUE, usize_ty, 1, 0]);
        let c1_const = CONST_TAG | c1_raw;
        let (arr_u32_n, arr_u32_1, t_param) =
            (tcx.mk(tk::ARRAY, u32_ty, n_param_const & !CONST_TAG), tcx.mk(tk::ARRAY, u32_ty, c1_raw), tcx.mk(tk::PARAM, 0, 0));
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),
                (dk::ASSOC_TY, 1, 0),
                (dk::ENUM, 0, 0),
                (dk::VARIANT, 3, 0),
                (dk::FIELD, 4, 0),
                (dk::STRUCT, 0, 0),
                (dk::FIELD, 6, 0),
            ],
            &[0, 2, 2, 1, 1, 0, 1, 0],
        );
        wb.lang(1, lk::FN_ONCE);
        wb.lang(2, lk::FN_ONCE_OUTPUT);
        (wb.w.ty_of[5], wb.w.ty_of[7]) = (arr_u32_n, t_param);
        let w = wb.build();
        let u32_ctor_args = tcx.intern_list(&[c1_const]);
        let (fn_def_variant, concrete_int_1) = (tcx.mk(tk::FN_DEF, 4, u32_ctor_args), tcx.adt(3, &[c1_const]));
        let wrap_args = tcx.intern_list(&[u32_ty]);
        let (fn_def_struct, wrap_u32) = (tcx.mk(tk::FN_DEF, 6, wrap_args), tcx.adt(6, &[u32_ty]));

        let mut s = Solver::new(&w, tcx);
        assert_eq!(s.fn_sig_io(fn_def_variant), Some((vec![arr_u32_1], concrete_int_1)));
        assert_eq!(s.fn_sig_io(fn_def_struct), Some((vec![u32_ty], wrap_u32)));
        let elem_v = s.tcx.infer(10, 0);
        let arr_v_1 = s.tcx.mk(tk::ARRAY, elem_v, c1_raw);
        let arg_tup = s.tcx.tuple(&[arr_v_1]);
        let sol = s.eval(1, &[fn_def_variant, arg_tup], 0);
        assert_eq!(sol.ans.status, Status::Ok);
        assert_eq!(s.bindings(&sol), vec![(10, u32_ty)]);
        for (callee, args, expect) in [(fn_def_variant, arg_tup, concrete_int_1), (fn_def_struct, s.tcx.tuple(&[u32_ty]), wrap_u32)] {
            let out = s.project(2, &[callee, args], 0);
            assert_eq!(out.ans.status, Status::Ok);
            assert_eq!(s.term(&out), expect);
        }
    }

    #[test]
    fn class_var_meta_sized_try_as_dyn_and_open_unsize_target() {
        use crate::consts::{CONST_TAG, ck};
        let mut tcx = tcx();
        let u16_ty = ty::UINT0 + 1;
        let u32_ty = ty::UINT0 + 2;
        let usize_ty = ty::UINT0 + 5;
        let c4 = tcx.intern_list(&[ck::VALUE, usize_ty, 4, 0]);
        let arr_u16_4 = tcx.mk(tk::ARRAY, u16_ty, c4);
        let slice_u16 = tcx.mk(tk::SLICE, u16_ty, 0);
        let fn_u32_u32 = {
            let sig = tcx.intern_list(&[0, u32_ty, u32_ty]);
            tcx.mk(tk::FN_PTR, sig, 0)
        };
        // `dyn Fn<(u32,), Output = u32>`: [principal(4), nauto(0), nargs(1), (u32,), nbinds(1), assoc(5), u32]
        let arg_tup = tcx.tuple(&[u32_ty]);
        let dyn_fn = {
            let l = tcx.intern_list(&[4, 0, 1, arg_tup, 1, 5, u32_ty]);
            tcx.mk(tk::DYN, l, 0)
        };
        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0), // 1: Sized
                (dk::TRAIT, 0, 0), // 2: MetaSized
                (dk::TRAIT, 0, 0), // 3: TryAsDynCompatible
                (dk::TRAIT, 0, 0), // 4: Fn
                (dk::ASSOC_TY, 4, 0), // 5: FnOnce::Output
                (dk::TRAIT, 0, 0), // 6: Unsize
            ],
            &[0, 1, 1, 1, 2, 2, 2],
        );
        wb.lang(1, lk::SIZED);
        wb.lang(2, lk::META_SIZED);
        wb.lang(3, lk::TRY_AS_DYN);
        wb.lang(4, lk::FN);
        wb.lang(5, lk::FN_ONCE_OUTPUT);
        wb.lang(6, lk::UNSIZE);
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        // 1. `{integer}` and `{float}` class vars satisfy `Sized` and `MetaSized`.
        let int_v = s.tcx.infer(1, 1);
        let float_v = s.tcx.infer(2, 2);
        for v in [int_v, float_v] {
            assert_eq!(s.select(1, &[v], 0).ans.status, Status::Ok);
            assert_eq!(s.select(2, &[v], 0).ans.status, Status::Ok);
            assert_eq!(s.eval(2, &[v], 0).ans.status, Status::Ok);
        }

        // 2. `TryAsDynCompatible` holds for `dyn Trait` only, never concrete non-`dyn` types.
        assert_eq!(s.eval(3, &[dyn_fn], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(3, &[u32_ty], 0).ans.status, Status::No);

        // 3. `Unsize<?T>` with an open target infer var is `Ambig`, not `No`; concrete targets succeed.
        let open_tgt = s.tcx.infer(3, 0);
        assert_eq!(s.select(6, &[arr_u16_4, open_tgt], 0).ans.status, Status::Ambig);
        assert_eq!(s.select(6, &[fn_u32_u32, open_tgt], 0).ans.status, Status::Ambig);
        assert_eq!(s.eval(6, &[arr_u16_4, slice_u16], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(6, &[fn_u32_u32, dyn_fn], 0).ans.status, Status::Ok);
        let _ = CONST_TAG;
    }

    #[test]
    fn auto_trait_send_sync_structural_neg_dyn_closure_and_cycle() {
        use super::super::consts::dyf;
        use super::super::test_util::imp;
        use crate::consts::pk;
        use crate::index::iflag;

        let mut tcx = tcx();
        let u32_ty = ty::UINT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let ptr_p0 = tcx.mk(tk::PTR_CONST, p0, 0);
        let ptr_u32 = tcx.mk(tk::PTR_CONST, u32_ty, 0);
        let rc_p0 = tcx.adt(4, &[p0]);
        let rc_u32 = tcx.adt(4, &[u32_ty]);
        let arc_p0 = tcx.adt(5, &[p0]);
        let arc_u32 = tcx.adt(5, &[u32_ty]);
        let arc_rc = tcx.adt(5, &[rc_u32]);
        let phantom_p0 = tcx.adt(6, &[p0]);
        let vec_u32 = tcx.adt(7, &[u32_ty]);
        let vec_rc = tcx.adt(7, &[rc_u32]);
        let node_ty = tcx.adt(9, &[]);
        let box_node = tcx.adt(11, &[node_ty]);
        let bad_node_ty = tcx.adt(13, &[]);
        let box_bad_node = tcx.adt(11, &[bad_node_ty]);
        // `dyn LocalJob`: [principal(3), nauto(0), nargs(0), nbinds(0)]
        let dyn_local = {
            let l = tcx.intern_list(&[3, 0, 0, 0]);
            tcx.mk(tk::DYN, l, 0)
        };
        // `dyn LocalJob + Send`: [principal(3), nauto(1), Send(1), nargs(0), nbinds(0)]
        let dyn_local_send = {
            let l = tcx.intern_list(&[3, 1, 1, 0, 0]);
            tcx.mk(tk::DYN, l, 0)
        };
        // `dyn Send`: [principal(MAX), nauto(1), Send(1), nargs(0), nbinds(0)]
        let dyn_send = {
            let l = tcx.intern_list(&[u32::MAX, 1, 1, 0, 0]);
            tcx.mk(tk::DYN, l, 0)
        };
        let box_dyn_local = tcx.adt(11, &[dyn_local]);
        let box_dyn_local_send = tcx.adt(11, &[dyn_local_send]);
        let sig_unit = {
            let l = tcx.intern_list(&[0, ty::UNIT]);
            tcx.mk(tk::FN_PTR, l, 0)
        };
        let cl_ok = {
            let up = tcx.tuple(&[u32_ty]);
            tcx.mk_list_ty(tk::CLOSURE, 16, &[ty::INT0, sig_unit, up])
        };
        let cl_rc = {
            let up = tcx.tuple(&[rc_u32]);
            tcx.mk_list_ty(tk::CLOSURE, 17, &[ty::INT0, sig_unit, up])
        };
        let (tref_ptr_p0, tref_rc_p0, tref_arc_p0, tref_p0) = (
            tcx.intern_list(&[ptr_p0]),
            tcx.intern_list(&[rc_p0]),
            tcx.intern_list(&[arc_p0]),
            tcx.intern_list(&[p0]),
        );

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 0),  // 1: auto trait Send
                (dk::TRAIT, 0, 0),  // 2: auto trait Sync
                (dk::TRAIT, 0, 0),  // 3: trait LocalJob
                (dk::STRUCT, 0, 0), // 4: Rc<T>
                (dk::STRUCT, 0, 0), // 5: Arc<T>
                (dk::STRUCT, 0, 0), // 6: PhantomData<T>
                (dk::STRUCT, 0, 0), // 7: VecLike<T> (field: PhantomData<T>)
                (dk::FIELD, 7, 0),  // 8: VecLike._marker
                (dk::STRUCT, 0, 0), // 9: Node { next: BoxLike<Node> }
                (dk::FIELD, 9, 0),  // 10: Node.next
                (dk::STRUCT, 0, 0), // 11: BoxLike<T> { val: T }
                (dk::FIELD, 11, 0), // 12: BoxLike.val
                (dk::STRUCT, 0, 0), // 13: BadNode { next: BoxLike<BadNode>, rc: Rc<u32> }
                (dk::FIELD, 13, 0), // 14: BadNode.next
                (dk::FIELD, 13, 0), // 15: BadNode.rc
                (dk::FN, 0, 0),     // 16: closure ok
                (dk::FN, 0, 0),     // 17: closure rc
                (dk::IMPL, 0, 0),   // 18: impl<T> !Send for *const T
                (dk::IMPL, 0, 0),   // 19: impl<T> !Send for Rc<T>
                (dk::IMPL, 0, 0),   // 20: unsafe impl<T: Send + Sync> Send for Arc<T>
                (dk::IMPL, 0, 0),   // 21: impl<T> !Sync for Rc<T>
            ],
            &[0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
        );
        wb.w.dflags[1] |= dyf::AUTO;
        wb.w.dflags[2] |= dyf::AUTO;
        wb.lang(6, lk::PHANTOM_DATA);
        wb.w.ty_of[8] = phantom_p0;
        wb.w.ty_of[10] = box_node;
        wb.w.ty_of[12] = p0;
        wb.w.ty_of[14] = box_bad_node;
        wb.w.ty_of[15] = rc_u32;
        wb.imp(imp(&tcx, 18, 1, ptr_p0, tref_ptr_p0, iflag::NEG));
        wb.imp(imp(&tcx, 19, 1, rc_p0, tref_rc_p0, iflag::NEG));
        wb.imp(imp(&tcx, 20, 1, arc_p0, tref_arc_p0, 0));
        wb.pred(20, pk::TRAIT, pk::TAG_PRED, tref_p0, 1);
        wb.pred(20, pk::TRAIT, pk::TAG_PRED, tref_p0, 2);
        wb.imp(imp(&tcx, 21, 2, rc_p0, tref_rc_p0, iflag::NEG));
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        // Positive cases
        for ty in [u32_ty, arc_u32, vec_u32, node_ty, dyn_local_send, dyn_send, box_dyn_local_send, cl_ok] {
            assert_eq!(s.eval(1, &[ty], 0).ans.status, Status::Ok, "expected Send for {ty}");
        }
        let int_v = s.tcx.infer(50, 1);
        assert_eq!(s.eval(1, &[int_v], 0).ans.status, Status::Ok);

        // Negative cases
        for ty in [ptr_u32, rc_u32, arc_rc, vec_rc, bad_node_ty, dyn_local, box_dyn_local, cl_rc, p0] {
            assert_eq!(s.eval(1, &[ty], 0).ans.status, Status::No, "expected !Send for {ty}");
        }
    }

    #[test]
    fn wide_auto_trait_enum_does_not_hit_depth_limit() {
        // Reproduces `rustc_hir::attrs::AttributeKind` / `GlobalCtxt`: a single enum with > MAX_DEPTH (256) distinct
        // field types has nesting depth 3, not 300, and must solve `DynSend`/`DynSync` without `Why::Depth`.
        use super::super::consts::dyf;
        use super::super::test_util::imp;
        use crate::consts::pk;
        use crate::index::iflag;

        let mut tcx = tcx();
        let u32_ty = ty::UINT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 1);
        let ref_p0 = tcx.mk(tk::REF, p0, 0);
        // Defs: 0 mod, 1 DynSend, 2 DynSync, 3 impl<T: DynSync> DynSend for &T, 4 WideEnum, 5 Variant,
        // 6 NegCell, 7 impl !DynSync for NegCell, 8 BadEnum, 9 BadVariant, 10 BadField,
        // then 300 distinct leaf structs + 300 fields on Variant.
        let mut defs = vec![
            (dk::MOD, NONE, 0),
            (dk::TRAIT, 0, 1),   // 1: auto trait DynSend
            (dk::TRAIT, 0, 2),   // 2: auto trait DynSync
            (dk::IMPL, 0, 3),    // 3: unsafe impl<T: DynSync> DynSend for &T
            (dk::ENUM, 0, 4),    // 4: WideEnum
            (dk::VARIANT, 4, 5), // 5: WideEnum::V
            (dk::STRUCT, 0, 6),  // 6: NegCell
            (dk::IMPL, 0, 7),    // 7: impl !DynSync for NegCell
            (dk::ENUM, 0, 8),    // 8: BadEnum
            (dk::VARIANT, 8, 9), // 9: BadEnum::Bad
            (dk::FIELD, 9, 10),  // 10: BadEnum::Bad.0
        ];
        let mut gens = vec![0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
        let first_leaf = defs.len() as u32;
        for i in 0..300u32 {
            defs.push((dk::STRUCT, 0, 1000 + i));
            gens.push(0);
        }
        let first_field = defs.len() as u32;
        for i in 0..300u32 {
            defs.push((dk::FIELD, 5, 2000 + i));
            gens.push(0);
        }
        let tref_ref_p0 = tcx.intern_list(&[ref_p0]);
        let tref_p0 = tcx.intern_list(&[p0]);
        let neg_cell_ty = tcx.adt(6, &[]);
        let tref_neg = tcx.intern_list(&[neg_cell_ty]);
        let wide_ty = tcx.adt(4, &[]);
        let ref_wide_ty = tcx.mk(tk::REF, wide_ty, 0);
        let bad_ty = tcx.adt(8, &[]);
        let ref_bad_ty = tcx.mk(tk::REF, bad_ty, 0);

        let mut wb = WorldB::new(&defs, &gens);
        wb.w.dflags[1] |= dyf::AUTO;
        wb.w.dflags[2] |= dyf::AUTO;
        wb.imp(imp(&tcx, 3, 1, ref_p0, tref_ref_p0, 0));
        wb.pred(3, pk::TRAIT, pk::TAG_PRED, tref_p0, 2);
        wb.imp(imp(&tcx, 7, 2, neg_cell_ty, tref_neg, iflag::NEG));
        wb.w.ty_of[10] = neg_cell_ty;
        for i in 0..300u32 {
            wb.w.ty_of[(first_field + i) as usize] = tcx.adt(first_leaf + i, &[]);
        }
        let _ = u32_ty;
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        let sync_sol = s.eval(2, &[wide_ty], 0);
        assert_eq!(sync_sol.ans.status, Status::Ok, "WideEnum: DynSync failed: {:?}", sync_sol.ans);
        let send_sol = s.eval(1, &[ref_wide_ty], 0);
        assert_eq!(send_sol.ans.status, Status::Ok, "&WideEnum: DynSend failed: {:?}", send_sol.ans);
        assert_eq!(s.stats.depth_overflows, 0);
        assert_eq!(s.eval(1, &[ref_bad_ty], 0).ans.status, Status::No);
    }

    #[test]
    fn trait_alias_evaluates_constituent_trait_and_proj_bounds() {
        // Reproduces `pub trait Cacheable = Copy + PartialEq;` and `pub trait IterOf<T> = Iterator<Item = T>;`.
        use super::super::test_util::imp;
        use crate::consts::pk;

        let mut tcx = tcx();
        let u8_ty = ty::UINT0;
        let self_ty = ty::SELF_PARAM;
        let p1 = tcx.mk(tk::PARAM, 1, 10);
        let span_ty = tcx.adt(6, &[]);
        let not_copy_ty = tcx.adt(7, &[]);
        let my_iter_ty = tcx.adt(8, &[]);

        let self_list = tcx.intern_list(&[self_ty]);
        let self_iter_item = tcx.alias(5, &[self_ty]);
        let tref_span = tcx.intern_list(&[span_ty]);
        let tref_not_copy = tcx.intern_list(&[not_copy_ty]);
        let tref_my_iter = tcx.intern_list(&[my_iter_ty]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),       // 1: Copy
                (dk::TRAIT, 0, 2),       // 2: PartialEq
                (dk::TRAIT_ALIAS, 0, 3), // 3: trait Cacheable = Copy + PartialEq
                (dk::TRAIT, 0, 4),       // 4: Iterator
                (dk::ASSOC_TY, 4, 5),    // 5: Iterator::Item
                (dk::STRUCT, 0, 6),      // 6: Span
                (dk::STRUCT, 0, 7),      // 7: NotCopy
                (dk::STRUCT, 0, 8),      // 8: MyIter
                (dk::TRAIT_ALIAS, 0, 9), // 9: trait IterOf<T> = Iterator<Item = T>
                (dk::IMPL, 0, 10),       // 10: impl Copy for Span
                (dk::IMPL, 0, 11),       // 11: impl PartialEq for Span
                (dk::IMPL, 0, 12),       // 12: impl PartialEq for NotCopy
                (dk::IMPL, 0, 13),       // 13: impl Iterator for MyIter { type Item = u8; }
                (dk::ASSOC_TY, 13, 14),  // 14: <MyIter as Iterator>::Item = u8
            ],
            &[0, 1, 1, 1, 1, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0],
        );
        // Cacheable = Copy + PartialEq
        wb.pred(3, pk::TRAIT, pk::TAG_PRED | pk::TAG_SUPER, self_list, 1);
        wb.pred(3, pk::TRAIT, pk::TAG_PRED | pk::TAG_SUPER, self_list, 2);
        // IterOf<T> = Iterator<Item = T>
        wb.pred(9, pk::TRAIT, pk::TAG_PRED | pk::TAG_SUPER, self_list, 4);
        wb.pred(9, pk::PROJ, pk::TAG_PRED | pk::TAG_SUPER, self_iter_item, p1);
        // Impls
        wb.imp(imp(&tcx, 10, 1, span_ty, tref_span, 0));
        wb.imp(imp(&tcx, 11, 2, span_ty, tref_span, 0));
        wb.imp(imp(&tcx, 12, 2, not_copy_ty, tref_not_copy, 0));
        wb.imp(imp(&tcx, 13, 4, my_iter_ty, tref_my_iter, 0));
        wb.w.ty_of[14] = u8_ty;
        wb.w.assoc.insert((13, 5), 14);
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        assert_eq!(s.eval(3, &[span_ty], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(3, &[not_copy_ty], 0).ans.status, Status::No);
        assert_eq!(s.eval(9, &[my_iter_ty, u8_ty], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(9, &[my_iter_ty, ty::BOOL], 0).ans.status, Status::No);
        let v0 = s.tcx.infer(0, 0);
        let sol = s.eval(9, &[my_iter_ty, v0], 0);
        assert_eq!(sol.ans.status, Status::Ok, "MyIter: IterOf<?0> failed: {:?}", sol.ans);
        assert_eq!(s.bindings(&sol), vec![(0, u8_ty)]);
    }

    /// `dyn A: Unsize<dyn B>` must require `B` to be `A` or a supertrait of `A` and every target auto-trait to hold
    /// on the source; concrete `T: Unsize<dyn A + Send>` must likewise check auto-traits (`Send`).
    #[test]
    fn dyn_unsize_checks_supertrait_and_auto_traits() {
        use super::super::consts::dyf;
        use super::super::test_util::imp;
        use crate::consts::pk;
        use crate::index::iflag;

        let mut tcx = tcx();
        let self_list = tcx.intern_list(&[ty::SELF_PARAM]);
        let not_send_ty = tcx.adt(7, &[]);
        let tref_ns = tcx.intern_list(&[not_send_ty]);
        // dyn encodings: `[principal, n_autos, autos..., n_args, args..., n_binds, binds...]`
        let mut mk_dyn = |elems: &[u32]| {
            let l = tcx.intern_list(elems);
            tcx.mk(tk::DYN, l, 0)
        };
        let dyn_super = mk_dyn(&[4, 0, 0, 0]);
        let dyn_sub = mk_dyn(&[5, 0, 0, 0]);
        let dyn_sub_send = mk_dyn(&[5, 1, 3, 0, 0]);
        let dyn_super_send = mk_dyn(&[4, 1, 3, 0, 0]);
        let dyn_other = mk_dyn(&[6, 0, 0, 0]);
        let dyn_send = mk_dyn(&[u32::MAX, 1, 3, 0, 0]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),  // 1: Sized
                (dk::TRAIT, 0, 2),  // 2: Unsize
                (dk::TRAIT, 0, 3),  // 3: Send (auto)
                (dk::TRAIT, 0, 4),  // 4: Super
                (dk::TRAIT, 0, 5),  // 5: Sub: Super
                (dk::TRAIT, 0, 6),  // 6: Other
                (dk::STRUCT, 0, 7), // 7: NotSend
                (dk::IMPL, 0, 8),   // 8: impl Super for NotSend
                (dk::IMPL, 0, 9),   // 9: impl !Send for NotSend
            ],
            &[0, 1, 2, 1, 1, 1, 1, 0, 0, 0],
        );
        wb.lang(1, lk::SIZED);
        wb.lang(2, lk::UNSIZE);
        wb.w.dflags[3] |= dyf::AUTO;
        wb.pred(5, pk::TRAIT, pk::TAG_PRED | pk::TAG_SUPER, self_list, 4);
        wb.imp(imp(&tcx, 8, 4, not_send_ty, tref_ns, 0));
        wb.imp(imp(&tcx, 9, 3, not_send_ty, tref_ns, iflag::NEG));
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        // Valid upcasts & auto-trait drops:
        assert_eq!(s.eval(2, &[dyn_sub, dyn_super], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(2, &[dyn_sub_send, dyn_super_send], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(2, &[dyn_sub_send, dyn_super], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(2, &[dyn_sub_send, dyn_send], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(2, &[not_send_ty, dyn_super], 0).ans.status, Status::Ok);
        // Invalid upcasts / unrelated traits / invented auto-traits:
        assert_eq!(s.eval(2, &[dyn_sub, dyn_other], 0).ans.status, Status::No);
        assert_eq!(s.eval(2, &[dyn_super, dyn_sub], 0).ans.status, Status::No);
        assert_eq!(s.eval(2, &[dyn_sub, dyn_super_send], 0).ans.status, Status::No);
        assert_eq!(s.eval(2, &[dyn_sub, dyn_send], 0).ans.status, Status::No);
        assert_eq!(s.eval(2, &[dyn_send, dyn_super], 0).ans.status, Status::No);
        assert_eq!(s.eval(2, &[not_send_ty, dyn_super_send], 0).ans.status, Status::No);
    }

    /// Wave 128 (`#3701` / `objc2-0.6.5` `tests/define_class.rs`): auto traits without an explicit impl for
    /// `*const T` / `*mut T` (e.g. `RefUnwindSafe`) must recurse structurally into the pointee `T` rather than
    /// unconditionally succeeding, so `PhantomData<*mut UnsafeCell<usize>>` is `!RefUnwindSafe`.
    #[test]
    fn raw_ptr_auto_trait_recurses_into_pointee() {
        use super::super::consts::dyf;
        use super::super::test_util::imp;
        use crate::index::iflag;

        let mut tcx = tcx();
        let t_param = tcx.mk(tk::PARAM, 0, 100);
        let usize_ty = ty::UINT0 + 5;
        let uc_t = tcx.adt(2, &[t_param]);
        let tref_uc_t = tcx.intern_list(&[uc_t]);
        let uc_usize = tcx.adt(2, &[usize_ty]);
        let ptr_mut_uc = tcx.mk(tk::PTR_MUT, uc_usize, 0);
        let ptr_const_uc = tcx.mk(tk::PTR_CONST, uc_usize, 0);
        let ptr_mut_usize = tcx.mk(tk::PTR_MUT, usize_ty, 0);
        let phantom_ptr_uc = tcx.adt(3, &[ptr_mut_uc]);
        let phantom_ptr_usize = tcx.adt(3, &[ptr_mut_usize]);

        let mut wb = WorldB::new(
            &[
                (dk::MOD, NONE, 0),
                (dk::TRAIT, 0, 1),  // 1: auto trait RefUnwindSafe
                (dk::STRUCT, 0, 2), // 2: UnsafeCell<T>
                (dk::STRUCT, 0, 3), // 3: PhantomData<T>
                (dk::IMPL, 0, 4),   // 4: impl<T> !RefUnwindSafe for UnsafeCell<T>
            ],
            &[0, 1, 1, 1, 1],
        );
        wb.w.dflags[1] |= dyf::AUTO;
        wb.lang(3, lk::PHANTOM_DATA);
        wb.imp(imp(&tcx, 4, 1, uc_t, tref_uc_t, iflag::NEG));
        let w = wb.build();
        let mut s = Solver::new(&w, tcx);

        assert_eq!(s.eval(1, &[ptr_mut_uc], 0).ans.status, Status::No);
        assert_eq!(s.eval(1, &[ptr_const_uc], 0).ans.status, Status::No);
        assert_eq!(s.eval(1, &[phantom_ptr_uc], 0).ans.status, Status::No);
        assert_eq!(s.eval(1, &[ptr_mut_usize], 0).ans.status, Status::Ok);
        assert_eq!(s.eval(1, &[phantom_ptr_usize], 0).ans.status, Status::Ok);
    }
}
