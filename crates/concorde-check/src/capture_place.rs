//! Capture places: a local (the root variable) with projections, in rustc's `Place` shape, plus the type queries the
//! use visitor needs on final (resolved) types. Printing follows rustc's `place_to_string_for_capture`.

use crate::cx::Chk;
use concorde_cpu::{FxMap, FxSet};
use concorde_resolve::consts::dk;
use concorde_ty::consts::{CONST_TAG, UNSET, tk, ty};
use concorde_ty::print::Names;
use concorde_ty::solve_cpu::Status;

/// Capture kinds in lattice order: the maximum of two is their merge.
pub const IMM: u8 = 0;
pub const UNIQUE: u8 = 1;
pub const MUT: u8 = 2;
pub const VALUE: u8 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PK {
    Deref,
    /// Field index in the ADT's / tuple's field list, variant index (0 for structs and tuples).
    Field(u32, u32),
    Index,
    Subslice,
}

#[derive(Clone, Debug)]
pub struct Proj {
    pub k: PK,
    /// Type after the projection.
    pub ty: u32,
}

#[derive(Clone, Debug)]
pub struct Place {
    /// Declaring node (local index in the body) of the root variable, after or-pattern aliasing.
    pub var: u32,
    /// Symbol of the variable's name.
    pub name: u32,
    pub base_ty: u32,
    pub projs: Vec<Proj>,
}

impl Place {
    pub fn ty(&self) -> u32 {
        self.projs.last().map_or(self.base_ty, |p| p.ty)
    }
    pub fn ty_before(&self, i: usize) -> u32 {
        if i == 0 { self.base_ty } else { self.projs[i - 1].ty }
    }
    pub fn with(&self, k: PK, ty: u32) -> Place {
        let mut p = self.clone();
        p.projs.push(Proj { k, ty });
        p
    }
    pub fn same(&self, o: &Place) -> bool {
        self.var == o.var && self.projs.len() == o.projs.len() && self.is_prefix_of(o)
    }
    pub fn is_prefix_of(&self, o: &Place) -> bool {
        self.var == o.var
            && self.projs.len() <= o.projs.len()
            && self.projs.iter().zip(o.projs.iter()).all(|(a, b)| a.k == b.k)
    }
    /// Truncates to `len` projections; a `&mut` dereference among the dropped ones turns a mutable borrow unique.
    pub fn truncate(&mut self, len: usize, kind: &mut u8, mut_ref: &dyn Fn(u32) -> bool) {
        if *kind == MUT {
            for i in len..self.projs.len() {
                if self.projs[i].k == PK::Deref && mut_ref(self.ty_before(i)) {
                    *kind = UNIQUE;
                    break;
                }
            }
        }
        self.projs.truncate(len);
    }
}

impl Chk<'_> {
    /// Normalizes projections in `t` now (the rounds are over), leaving `t` when the solver cannot.
    pub fn norm_now(&mut self, bi: usize, t: u32) -> u32 {
        if self.s.tcx.arg_flags(t) & concorde_ty::consts::tf::HAS_PROJ == 0 {
            return t;
        }
        self.set_body_krate(bi);
        let env = self.bi[bi].env;
        let sol = self.s.normalize(t, env);
        match sol.ans.status {
            Status::Ok | Status::Rigid if sol.ans.term != concorde_ty::consts::UNSET && sol.ans.term != 0 => {
                self.s.term(&sol)
            }
            _ => t,
        }
    }

    /// Pointee of a builtin dereference (references, raw pointers, `Box`).
    pub fn builtin_deref(&mut self, t: u32) -> Option<u32> {
        let e = self.ent(t);
        match e[0] {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => Some(e[1]),
            tk::ADT if e[1] == self.lang.boxed => self.list_ref(e[2]).first().copied(),
            _ => None,
        }
    }

    pub fn is_raw(&self, t: u32) -> bool {
        matches!(self.kind(t), tk::PTR_CONST | tk::PTR_MUT)
    }

    /// `(index, type)` of the field named `name` (or at tuple position `idx`) of a struct, union or tuple type.
    pub fn proj_field(&mut self, bi: usize, t: u32, name: u32, idx: Option<usize>) -> Option<(u32, u32)> {
        let e = self.ent(t);
        match e[0] {
            tk::TUPLE => {
                let i = idx?;
                let ty = *self.list_ref(e[1]).get(i)?;
                Some((i as u32, ty))
            }
            tk::ADT => {
                let fields = self.f.fields.get(&e[1])?.clone();
                let i = match idx {
                    Some(i) => i,
                    None => fields.iter().position(|&f| self.w.defs[f as usize].name == name)?,
                };
                let fd = *fields.get(i)?;
                let args = self.list(e[2]);
                let ft = self.s.tcx.subst(self.w.ty_of[fd as usize], &args);
                Some((i as u32, self.norm_now(bi, ft)))
            }
            _ => None,
        }
    }

    pub fn is_union(&self, t: u32) -> bool {
        let e = self.ent(t);
        e[0] == tk::ADT && self.w.kind(e[1]) == dk::UNION
    }

    fn eval_unary_trait_def(&mut self, bi: usize, tr: u32, t: u32) -> bool {
        if tr == 0 || tr == u32::MAX {
            return false;
        }
        self.set_body_krate(bi);
        let env = self.bi[bi].env;
        self.s.eval(tr, &[t], env).ans.status == Status::Ok
    }

    /// Whether `t` is or contains a `tk::CLOSURE` (closure or coroutine) anywhere in its type tree.
    fn contains_closure(&self, t: u32) -> bool {
        if t == 0 || t == UNSET || t & CONST_TAG != 0 {
            return false;
        }
        match self.kind(t) {
            tk::CLOSURE => return true,
            tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::BOOL
            | tk::CHAR
            | tk::STR
            | tk::NEVER
            | tk::PARAM
            | tk::FOREIGN
            | tk::ERROR
            | tk::INFER => return false,
            tk::ADT if self.list_ref(self.ent(t)[2]).is_empty() => return false,
            tk::TUPLE if self.list_ref(self.ent(t)[1]).is_empty() => return false,
            _ => {}
        }
        let mut stack = vec![t];
        let mut seen = FxSet::default();
        let mut kids = vec![];
        while let Some(cur) = stack.pop() {
            if cur == 0 || cur == UNSET || cur & CONST_TAG != 0 || !seen.insert(cur) {
                continue;
            }
            if self.kind(cur) == tk::CLOSURE {
                return true;
            }
            kids.clear();
            self.s.tcx.kids(cur, &mut kids);
            for &kid in &kids {
                if kid != 0 && kid != UNSET && kid & CONST_TAG == 0 {
                    stack.push(kid);
                }
            }
        }
        false
    }

    /// Evaluates `Copy` directly for a `tk::CLOSURE` (closure or coroutine) using `self.cl_info`
    /// instead of the solver, because during `analyze_captures` closure types still carry
    /// placeholder `()` upvars (only filled later by `complete_closures`).
    /// Returns `(is_copy, provisional)` where `provisional` is true if an unanalyzed closure or
    /// cycle was encountered (so callers must not cache the result in `cap_copy`).
    fn is_copy_closure(&mut self, bi: usize, tr: u32, t: u32, visiting: &mut Vec<u32>) -> (bool, bool) {
        if let Some(&c) = self.cap_copy.get(&(bi as u32, t)) {
            return (c, false);
        }
        // Coroutines (`async {}`, `gen {}`, `#[coroutine] || { yield; }`, async-closure futures) are never `Copy`.
        if self.s.tcx.coro_of(t).is_some() {
            self.cap_copy.insert((bi as u32, t), false);
            return (false, false);
        }
        let e = self.ent(t);
        let def = e[1];
        if let Some(&g) = self.closure_g.get(&def) {
            if self.coro.contains_key(&g) {
                self.cap_copy.insert((bi as u32, t), false);
                return (false, false);
            }
            if visiting.contains(&g) {
                return (false, true);
            }
            let Some(info) = self.cl_info.get(&g) else {
                // Closure not yet analyzed: conservatively treat as `!Copy` without poisoning `cap_copy`.
                return (false, true);
            };
            // `&mut T` (`MUT`) and unique immutable borrows (`UNIQUE`) are never `Copy`.
            if info.caps.iter().any(|c| matches!(c.kind, MUT | UNIQUE)) {
                self.cap_copy.insert((bi as u32, t), false);
                return (false, false);
            }
            // `IMM` captures are `&T` (always `Copy`); `VALUE` captures require the place type to be `Copy`.
            let vals: Vec<u32> = info.caps.iter().filter(|c| c.kind == VALUE).map(|c| c.place.ty()).collect();
            if vals.is_empty() {
                self.cap_copy.insert((bi as u32, t), true);
                return (true, false);
            }
            visiting.push(g);
            let mut all_copy = true;
            let mut provisional = false;
            for pt in vals {
                let (c, p) = self.is_copy_in(bi, tr, pt, visiting);
                if !c {
                    all_copy = false;
                    provisional = p;
                    break;
                }
                provisional |= p;
            }
            visiting.pop();
            if !provisional {
                self.cap_copy.insert((bi as u32, t), all_copy);
            }
            return (all_copy, provisional);
        }
        // Non-local closure (not created in this chunk): its upvar tuple is already materialized in the last arg.
        let a = self.list(e[2]);
        let (c, prov) = match a.last().copied() {
            Some(up) if a.len() >= 3 => self.is_copy_in(bi, tr, up, visiting),
            _ => (false, false),
        };
        if !prov {
            self.cap_copy.insert((bi as u32, t), c);
        }
        (c, prov)
    }

    /// Rewrites nested `tk::CLOSURE` types inside a composite type (`(C, _)`, `[C; N]`,
    /// `Option<C>`, `PhantomData<C>`, `#[derive(Copy)]` wrappers) to carry `()` if `Copy` or
    /// `&mut ()` if `!Copy` in their upvars slot so the solver does not observe placeholder `()`.
    fn rewrite_closures_for_copy(
        &mut self,
        bi: usize,
        tr: u32,
        t: u32,
        visiting: &mut Vec<u32>,
        memo: &mut FxMap<u32, (u32, bool)>,
    ) -> (u32, bool) {
        if t == 0 || t == UNSET || t & CONST_TAG != 0 {
            return (t, false);
        }
        if let Some(&res) = memo.get(&t) {
            return res;
        }
        let res = if self.kind(t) == tk::CLOSURE {
            let (is_cp, prov) = self.is_copy_closure(bi, tr, t, visiting);
            let up = if is_cp { ty::UNIT } else { self.ref_(ty::UNIT, true) };
            let e = self.ent(t);
            let mut a = self.list(e[2]);
            let rewritten = if a.last().copied() == Some(up) || a.is_empty() {
                t
            } else {
                *a.last_mut().unwrap() = up;
                let l = self.s.tcx.intern_list(&a);
                self.mk(tk::CLOSURE, e[1], l)
            };
            (rewritten, prov)
        } else {
            let mut kids = vec![];
            self.s.tcx.kids(t, &mut kids);
            if kids.is_empty() {
                (t, false)
            } else {
                let mut new_kids = Vec::with_capacity(kids.len());
                let mut changed = false;
                let mut prov = false;
                for &k in &kids {
                    let (nk, p) = self.rewrite_closures_for_copy(bi, tr, k, visiting, memo);
                    if nk != k {
                        changed = true;
                    }
                    prov |= p;
                    new_kids.push(nk);
                }
                let nt = if changed { self.s.tcx.rebuild(t, &new_kids) } else { t };
                (nt, prov)
            }
        };
        memo.insert(t, res);
        res
    }

    fn is_copy_in(&mut self, bi: usize, tr: u32, t: u32, visiting: &mut Vec<u32>) -> (bool, bool) {
        if t == 0 || t == UNSET || t & CONST_TAG != 0 {
            return (false, false);
        }
        let t = self.resolve(t);
        let t = self.norm_now(bi, t);
        if self.is_trivial_copy_clone(tr, &[t]) {
            return (true, false);
        }
        if let Some(&c) = self.cap_copy.get(&(bi as u32, t)) {
            return (c, false);
        }
        if self.kind(t) == tk::CLOSURE {
            return self.is_copy_closure(bi, tr, t, visiting);
        }
        let (eval_ty, provisional) = if self.contains_closure(t) {
            let mut memo = FxMap::default();
            self.rewrite_closures_for_copy(bi, tr, t, visiting, &mut memo)
        } else {
            (t, false)
        };
        let c = self.eval_unary_trait_def(bi, tr, eval_ty);
        if !provisional {
            self.cap_copy.insert((bi as u32, t), c);
        }
        (c, provisional)
    }

    pub fn is_copy(&mut self, bi: usize, t: u32) -> bool {
        let tr = self.lang.copy;
        if tr == 0 || tr == u32::MAX {
            return false;
        }
        let mut visiting = Vec::new();
        self.is_copy_in(bi, tr, t, &mut visiting).0
    }

    /// `t: UseCloned` (ergonomic_clones: `x.use` and `use ||` captures clone such a value).
    pub fn is_use_cloned(&mut self, bi: usize, t: u32) -> bool {
        let tr = self.f.lookup("core::clone::UseCloned");
        self.eval_unary_trait_def(bi, tr, t)
    }

    /// Sorted ADT defs implementing `Drop`, or `None` if `Drop` is absent or has a non-ADT impl.
    pub(crate) fn drop_adts(
        w: &concorde_ty::solve_cpu::World,
        tcx: &concorde_ty::solve_cpu::Tcx,
        drop_tr: u32,
    ) -> Option<Vec<u32>> {
        if drop_tr == 0 || drop_tr == u32::MAX {
            return None;
        }
        let &[a, b, e] = w.tseg.get(drop_tr as usize)?;
        if a == u32::MAX || a >= e || b != u32::MAX {
            return None;
        }
        let mut defs = Vec::with_capacity((e - a) as usize);
        for i in a..e {
            let st = w.impls[w.tent[i as usize][2] as usize].self_ty;
            if tcx.kind(st) != tk::ADT {
                return None;
            }
            defs.push(tcx.ent(st)[1]);
        }
        defs.sort_unstable();
        defs.dedup();
        Some(defs)
    }

    pub fn has_drop_impl(&mut self, bi: usize, t: u32) -> bool {
        let e = self.ent(t);
        if e[0] != tk::ADT {
            return false;
        }
        if let Some(defs) = self.lang.drop_adts.get().and_then(|o| o.as_deref())
            && defs.binary_search(&e[1]).is_err()
        {
            return false;
        }
        self.eval_unary_trait_def(bi, self.lang.drop, t)
    }

    pub fn place_text(&mut self, p: &Place) -> String {
        let mut s = self.f.sym(p.name);
        for (i, pr) in p.projs.iter().enumerate() {
            match pr.k {
                PK::Deref => s = format!("*{s}"),
                PK::Field(idx, var) => {
                    let e = self.ent(p.ty_before(i));
                    let name = match e[0] {
                        tk::ADT => {
                            let owner = if self.w.kind(e[1]) == dk::ENUM {
                                self.f.variants.get(&e[1]).and_then(|v| v.get(var as usize)).copied().unwrap_or(e[1])
                            } else {
                                e[1]
                            };
                            let fd = self.f.fields.get(&owner).and_then(|v| v.get(idx as usize)).copied();
                            match fd {
                                Some(f) if self.f.ctor[owner as usize] != 1 => self.f.sym(self.w.defs[f as usize].name),
                                _ => idx.to_string(),
                            }
                        }
                        _ => idx.to_string(),
                    };
                    s = format!("{s}.{name}");
                }
                PK::Index => s = format!("{s}[]"),
                PK::Subslice => s = format!("{s}[..]"),
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{NONE, k};
    use crate::capture::{Cap, ClosureInfo};
    use crate::cx::{Chk, Lang};
    use crate::exec::Verdict;
    use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig, impl_rec};
    use concorde_resolve::consts::dk;
    use concorde_ty::consts::{ck, coro, pk as ppk, tk, ty};
    use concorde_ty::solve_cpu::consts::lk;
    use concorde_ty::solve_cpu::world::Pred;
    use concorde_ty::solve_cpu::{Solver, simp_of};

    /// Regression for Stage-2 `concorde-front/src/early.rs:309-326` double-free:
    /// an outer closure (`scope_cb`) calling an earlier `FnOnce` closure (`begin_gpu`) that owns a
    /// `!Copy` `Drop` value (`FragTokens`) must see `is_copy(begin_gpu) == false` and capture
    /// `begin_gpu` by `VALUE` (NOT `IMM`), even though `begin_gpu`'s `tk::CLOSURE` type still
    /// carries placeholder `()` upvars during `analyze_captures`.
    #[test]
    fn nested_closure_calling_fnonce_owning_noncopy_captures_by_value() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let frag_ty = tcx.mk(tk::ADT, 1, empty);
        let consume_sig = fn_sig(&mut tcx, &[frag_ty], ty::UNIT);
        let test_sig = fn_sig(&mut tcx, &[frag_ty], ty::UNIT);
        let drop_frag_args = tcx.intern_list(&[frag_ty]);
        tcx.freeze();

        // Defs: 0 mod, 1 FragTokens, 2 Copy, 3 Drop, 4 impl Drop for FragTokens,
        // 5 Fn, 6 FnMut, 7 FnOnce, 8 consume(FragTokens), 9 test(FragTokens), 10 Option
        let mut w = empty_world(11);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::STRUCT, 0, 1),
            def(dk::TRAIT, 0, 2),
            def(dk::TRAIT, 0, 3),
            def(dk::IMPL, 0, 0),
            def(dk::TRAIT, 0, 4),
            def(dk::TRAIT, 0, 5),
            def(dk::TRAIT, 0, 6),
            def(dk::FN, 0, 7),
            def(dk::FN, 0, 8),
            def(dk::ENUM, 0, 9),
        ];
        w.gen_total[2] = 1;
        w.lang[2] = lk::COPY as u8;
        w.lang_def[lk::COPY as usize - 1] = 2;
        w.gen_total[3] = 1;
        w.lang[3] = lk::DROP as u8;
        w.lang_def[lk::DROP as usize - 1] = 3;
        w.impl_trait[4] = 3;
        w.ty_of[4] = frag_ty;
        let simp_frag = simp_of(&tcx, frag_ty);
        w.impls.push(impl_rec(4, 3, frag_ty, simp_frag, drop_frag_args));
        w.tent = vec![[3, simp_frag, 0]];
        w.tseg[3] = [0, NONE, 1];
        for (d, l) in [(5, lk::FN), (6, lk::FN_MUT), (7, lk::FN_ONCE)] {
            w.gen_total[d] = 2;
            w.lang[d] = l as u8;
            w.lang_def[l as usize - 1] = d as u32;
        }
        w.ty_of[8] = consume_sig;
        w.ty_of[9] = test_sig;
        w.gen_total[10] = 1;
        w.gen_own[10] = 1;

        let mut f = empty_facts(&w);
        for name in [
            "m",
            "FragTokens",
            "Copy",
            "Drop",
            "impl_drop",
            "Fn",
            "FnMut",
            "FnOnce",
            "consume",
            "test",
            "Option",
        ] {
            f.paths.push_child(NONE, name);
        }
        f.syms = vec!["toks".into(), "begin_gpu".into(), "scope_cb".into()];

        let (mut begin_cl, mut scope_cl, mut begin_pat) = (0, 0, 0);
        let b = Ast::fn_body(9, 0, 1, |a, blk, params| {
            let toks_pat = params[0];
            a.0.payload[toks_pat as usize] = 0;
            // let begin_gpu = || { consume(toks); };
            a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, st| {
                begin_pat = a.node(k::PAT_IDENT, 0, 1, st);
                begin_cl = a.wrap(k::E_CLOSURE, 0, 0, st, |a, cl| {
                    a.wrap(k::E_BLOCK, 0, 0, cl, |a, cb| {
                        a.wrap(k::STMT_SEMI, 0, 0, cb, |a, s| {
                            a.wrap(k::E_CALL, 0, 0, s, |a, call| {
                                a.def_path(call, 8);
                                a.local(call, toks_pat);
                            });
                        });
                    });
                    cl
                });
            });
            // let scope_cb = || { begin_gpu(); };
            a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, st| {
                a.node(k::PAT_IDENT, 0, 2, st);
                scope_cl = a.wrap(k::E_CLOSURE, 0, 0, st, |a, cl| {
                    a.wrap(k::E_BLOCK, 0, 0, cl, |a, cb| {
                        a.wrap(k::STMT_SEMI, 0, 0, cb, |a, s| {
                            a.wrap(k::E_CALL, 0, 0, s, |a, call| {
                                a.local(call, begin_pat);
                            });
                        });
                    });
                    cl
                });
            });
        });

        let mut lang = Lang::new(&f);
        (lang.copy, lang.drop, lang.fn_, lang.fn_mut, lang.fn_once, lang.option) = (2, 3, 5, 6, 7, 10);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();

        let begin_ty = chk.resolve(chk.ty[begin_cl as usize]);
        assert!(!chk.is_copy(0, begin_ty), "FnOnce closure owning !Copy FragTokens must not be Copy");

        let begin_info = &chk.cl_info[&begin_cl];
        assert_eq!(begin_info.kind, 2, "begin_gpu must be FnOnce");
        assert_eq!(begin_info.caps.len(), 1);
        assert_eq!(begin_info.caps[0].kind, VALUE, "begin_gpu must capture toks by VALUE");

        let scope_info = &chk.cl_info[&scope_cl];
        assert_eq!(scope_info.kind, 2, "scope_cb calling FnOnce begin_gpu must be FnOnce");
        assert_eq!(scope_info.caps.len(), 1);
        assert_eq!(scope_info.caps[0].place.var, begin_pat);
        assert_eq!(
            scope_info.caps[0].kind, VALUE,
            "scope_cb must capture !Copy begin_gpu by VALUE, not IMM"
        );

        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        let scope_ct = typed[0].closures.iter().find(|c| c.node == scope_cl).expect("scope_cb in typed closures");
        assert_eq!(scope_ct.caps.len(), 1);
        assert_eq!(scope_ct.caps[0].kind, VALUE);
        assert_eq!(
            scope_ct.caps[0].field_ty, scope_ct.caps[0].place_ty,
            "VALUE capture field_ty must be closure by value, not a reference"
        );
    }

    /// Positive check: a `move` closure capturing only a `Copy` scalar (`i32`) is still `Copy`,
    /// so an outer closure consuming it downgrades the capture to `IMM` (`Fn`).
    #[test]
    fn nested_closure_consuming_pure_copy_closure_downgrades_to_imm() {
        let mut tcx = base_tcx();
        let i32_ty = ty::INT0 + 2;
        let take_sig = fn_sig(&mut tcx, &[i32_ty], ty::UNIT);
        let test_sig = fn_sig(&mut tcx, &[i32_ty], ty::UNIT);
        tcx.freeze();

        // Defs: 0 mod, 1 Copy, 2 Fn, 3 FnMut, 4 FnOnce, 5 take_i32, 6 test, 7 Option
        let mut w = empty_world(8);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::TRAIT, 0, 1),
            def(dk::TRAIT, 0, 2),
            def(dk::TRAIT, 0, 3),
            def(dk::TRAIT, 0, 4),
            def(dk::FN, 0, 5),
            def(dk::FN, 0, 6),
            def(dk::ENUM, 0, 7),
        ];
        w.gen_total[1] = 1;
        w.lang[1] = lk::COPY as u8;
        w.lang_def[lk::COPY as usize - 1] = 1;
        for (d, l) in [(2, lk::FN), (3, lk::FN_MUT), (4, lk::FN_ONCE)] {
            w.gen_total[d] = 2;
            w.lang[d] = l as u8;
            w.lang_def[l as usize - 1] = d as u32;
        }
        w.ty_of[5] = take_sig;
        w.ty_of[6] = test_sig;
        w.gen_total[7] = 1;
        w.gen_own[7] = 1;

        let mut f = empty_facts(&w);
        for name in ["m", "Copy", "Fn", "FnMut", "FnOnce", "take_i32", "test", "Option"] {
            f.paths.push_child(NONE, name);
        }
        f.syms = vec!["x".into(), "copy_cl".into(), "outer_cl".into()];

        let (mut copy_cl, mut outer_cl, mut copy_pat) = (0, 0, 0);
        let b = Ast::fn_body(6, 0, 1, |a, blk, params| {
            let x_pat = params[0];
            a.0.payload[x_pat as usize] = 0;
            // let copy_cl = move || { take_i32(x); };
            a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, st| {
                copy_pat = a.node(k::PAT_IDENT, 0, 1, st);
                copy_cl = a.wrap(k::E_CLOSURE, k::F_MOVE, 0, st, |a, cl| {
                    a.wrap(k::E_BLOCK, 0, 0, cl, |a, cb| {
                        a.wrap(k::STMT_SEMI, 0, 0, cb, |a, s| {
                            a.wrap(k::E_CALL, 0, 0, s, |a, call| {
                                a.def_path(call, 5);
                                a.local(call, x_pat);
                            });
                        });
                    });
                    cl
                });
            });
            // let outer_cl = || { let _c = copy_cl; };
            a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, st| {
                a.node(k::PAT_IDENT, 0, 2, st);
                outer_cl = a.wrap(k::E_CLOSURE, 0, 0, st, |a, cl| {
                    a.wrap(k::E_BLOCK, 0, 0, cl, |a, cb| {
                        a.wrap(k::STMT_LET, k::F_LET_INIT, 0, cb, |a, s| {
                            a.node(k::PAT_IDENT, 0, 0, s);
                            a.local(s, copy_pat);
                        });
                    });
                    cl
                });
            });
        });

        let mut lang = Lang::new(&f);
        (lang.copy, lang.fn_, lang.fn_mut, lang.fn_once, lang.option) = (1, 2, 3, 4, 7);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();

        let copy_ty = chk.resolve(chk.ty[copy_cl as usize]);
        assert!(chk.is_copy(0, copy_ty), "move closure capturing only i32 must be Copy");

        let copy_info = &chk.cl_info[&copy_cl];
        assert_eq!(copy_info.caps.len(), 1);
        assert_eq!(copy_info.caps[0].kind, VALUE);

        let outer_info = &chk.cl_info[&outer_cl];
        assert_eq!(outer_info.kind, 0, "outer closure copying Copy closure must remain Fn");
        assert_eq!(outer_info.caps.len(), 1);
        assert_eq!(outer_info.caps[0].place.var, copy_pat);
        assert_eq!(outer_info.caps[0].kind, IMM, "consuming a Copy closure must downgrade capture to IMM");

        assert_eq!(chk.typed_with_verdicts(false).1, vec![Verdict::Clean]);
    }

    /// Verifies `is_copy` across `MUT`/`UNIQUE` captures, coroutines (never `Copy`), composite
    /// wrappers (`(C, i32)`, `[C; 1]`, `Option<C>`, `PhantomData<C>`), and unanalyzed closures
    /// (conservative `false` without poisoning `cap_copy`).
    #[test]
    fn is_copy_mut_capture_coroutine_composites_and_unanalyzed_closure() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let i32_ty = ty::INT0 + 2;
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        let noncopy_ty = tcx.mk(tk::ADT, 1, empty);
        let opt_p0 = tcx.adt(3, &[p0]);
        let phantom_p0 = tcx.adt(4, &[p0]);
        let c1 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 1, 0]);
        let arr_p0_1 = tcx.mk(tk::ARRAY, p0, c1);
        let copy_p0 = tcx.intern_list(&[p0]);
        let copy_opt = tcx.intern_list(&[opt_p0]);
        let copy_phantom = tcx.intern_list(&[phantom_p0]);
        let copy_arr = tcx.intern_list(&[arr_p0_1]);
        let copy_i32 = tcx.intern_list(&[i32_ty]);
        let test_sig = fn_sig(&mut tcx, &[], ty::UNIT);

        let sig_unit = fn_sig(&mut tcx, &[], ty::UNIT);
        let sig_coro = fn_sig(&mut tcx, &[ty::UNIT], ty::UNIT);
        let coro_marker = tcx.tuple(&[ty::UINT0 + coro::ASYNC, ty::UNIT]);
        let cl_noncopy = tcx.mk_list_ty(tk::CLOSURE, 100, &[ty::INT0, sig_unit, ty::UNIT]);
        let cl_copy = tcx.mk_list_ty(tk::CLOSURE, 101, &[ty::INT0, sig_unit, ty::UNIT]);
        let cl_mut = tcx.mk_list_ty(tk::CLOSURE, 102, &[ty::INT0, sig_unit, ty::UNIT]);
        let cl_unique = tcx.mk_list_ty(tk::CLOSURE, 103, &[ty::INT0, sig_unit, ty::UNIT]);
        let cl_unanalyzed = tcx.mk_list_ty(tk::CLOSURE, 104, &[ty::INT0, sig_unit, ty::UNIT]);
        let coro_ty = tcx.mk_list_ty(tk::CLOSURE, 105, &[coro_marker, sig_coro, ty::UNIT]);

        let tup_noncopy = tcx.tuple(&[cl_noncopy, i32_ty]);
        let tup_copy = tcx.tuple(&[cl_copy, i32_ty]);
        let tup_coro = tcx.tuple(&[coro_ty, i32_ty]);
        let arr_noncopy = tcx.mk(tk::ARRAY, cl_noncopy, c1);
        let arr_copy = tcx.mk(tk::ARRAY, cl_copy, c1);
        let opt_noncopy = tcx.adt(3, &[cl_noncopy]);
        let opt_copy = tcx.adt(3, &[cl_copy]);
        let phantom_noncopy = tcx.adt(4, &[cl_noncopy]);
        tcx.freeze();

        // Defs: 0 mod, 1 NonCopy, 2 Copy, 3 Option, 4 PhantomData,
        // 5 impl<T: Copy> Copy for Option<T>, 6 impl<T> Copy for PhantomData<T>,
        // 7 impl<T: Copy> Copy for [T; 1], 8 impl Copy for i32, 9 test
        let mut w = empty_world(10);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::STRUCT, 0, 1),
            def(dk::TRAIT, 0, 2),
            def(dk::ENUM, 0, 3),
            def(dk::STRUCT, 0, 4),
            def(dk::IMPL, 0, 0),
            def(dk::IMPL, 0, 0),
            def(dk::IMPL, 0, 0),
            def(dk::IMPL, 0, 0),
            def(dk::FN, 0, 5),
        ];
        w.gen_total[2] = 1;
        w.lang[2] = lk::COPY as u8;
        w.lang_def[lk::COPY as usize - 1] = 2;
        (w.gen_total[3], w.gen_own[3]) = (1, 1);
        (w.gen_total[4], w.gen_own[4]) = (1, 1);
        w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: copy_p0, b: 2 });
        (w.gen_total[5], w.gen_own[5], w.pred_first[5], w.pred_count[5], w.impl_trait[5], w.ty_of[5]) =
            (1, 1, 0, 1, 2, opt_p0);
        (w.gen_total[6], w.gen_own[6], w.impl_trait[6], w.ty_of[6]) = (1, 1, 2, phantom_p0);
        (w.gen_total[7], w.gen_own[7], w.pred_first[7], w.pred_count[7], w.impl_trait[7], w.ty_of[7]) =
            (1, 1, 0, 1, 2, arr_p0_1);
        (w.impl_trait[8], w.ty_of[8]) = (2, i32_ty);
        w.ty_of[9] = test_sig;

        let (simp_opt, simp_phantom, simp_arr, simp_i32) = (
            simp_of(&tcx, opt_p0),
            simp_of(&tcx, phantom_p0),
            simp_of(&tcx, arr_p0_1),
            simp_of(&tcx, i32_ty),
        );
        w.impls = vec![
            impl_rec(5, 2, opt_p0, simp_opt, copy_opt),
            impl_rec(6, 2, phantom_p0, simp_phantom, copy_phantom),
            impl_rec(7, 2, arr_p0_1, simp_arr, copy_arr),
            impl_rec(8, 2, i32_ty, simp_i32, copy_i32),
        ];
        let mut tent = vec![[2, simp_opt, 0], [2, simp_phantom, 1], [2, simp_arr, 2], [2, simp_i32, 3]];
        tent.sort_by_key(|e| (e[0], e[1]));
        w.tent = tent;
        w.tseg[2] = [0, NONE, 4];

        let f = empty_facts(&w);
        let mut lang = Lang::new(&f);
        (lang.copy, lang.option) = (2, 3);
        let b = Ast::fn_body(9, 0, 0, |_, _, _| {});
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);

        // Register local closures in `closure_g` with synthetic AST node ids 10..=14.
        for (d, g) in [(100, 10), (101, 11), (102, 12), (103, 13), (104, 14)] {
            chk.closure_g.insert(d, g);
        }
        let mk_place = |var, base_ty| Place { var, name: 0, base_ty, projs: vec![] };
        chk.cl_info.insert(10, ClosureInfo { kind: 2, caps: vec![Cap { place: mk_place(1, noncopy_ty), kind: VALUE }] });
        chk.cl_info.insert(11, ClosureInfo { kind: 0, caps: vec![Cap { place: mk_place(2, i32_ty), kind: VALUE }, Cap { place: mk_place(3, noncopy_ty), kind: IMM }] });
        chk.cl_info.insert(12, ClosureInfo { kind: 1, caps: vec![Cap { place: mk_place(4, i32_ty), kind: MUT }] });
        chk.cl_info.insert(13, ClosureInfo { kind: 1, caps: vec![Cap { place: mk_place(5, i32_ty), kind: UNIQUE }] });

        assert!(!chk.is_copy(0, cl_noncopy), "VALUE capture of !Copy makes closure !Copy");
        assert!(chk.is_copy(0, cl_copy), "VALUE(i32) + IMM(!Copy) closure must be Copy");
        assert!(!chk.is_copy(0, cl_mut), "MUT capture (&mut i32) makes closure !Copy");
        assert!(!chk.is_copy(0, cl_unique), "UNIQUE capture makes closure !Copy");
        assert!(!chk.is_copy(0, coro_ty), "coroutine must never be Copy even with () upvars");

        assert!(!chk.is_copy(0, tup_noncopy), "(noncopy_cl, i32) must be !Copy");
        assert!(chk.is_copy(0, tup_copy), "(copy_cl, i32) must be Copy");
        assert!(!chk.is_copy(0, tup_coro), "(coro, i32) must be !Copy");
        assert!(!chk.is_copy(0, arr_noncopy), "[noncopy_cl; 1] must be !Copy");
        assert!(chk.is_copy(0, arr_copy), "[copy_cl; 1] must be Copy");
        assert!(!chk.is_copy(0, opt_noncopy), "Option<noncopy_cl> must be !Copy");
        assert!(chk.is_copy(0, opt_copy), "Option<copy_cl> must be Copy");
        assert!(chk.is_copy(0, phantom_noncopy), "PhantomData<noncopy_cl> must remain Copy");

        // Unanalyzed closure returns conservative `false` without poisoning `cap_copy`.
        assert!(!chk.is_copy(0, cl_unanalyzed), "unanalyzed closure must conservatively be !Copy");
        chk.cl_info.insert(14, ClosureInfo { kind: 0, caps: vec![] });
        assert!(
            chk.is_copy(0, cl_unanalyzed),
            "once analyzed with Copy captures, closure must become Copy (cap_copy not poisoned)"
        );
    }
}
