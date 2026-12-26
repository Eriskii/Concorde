//! Qualified paths `<T as Trait<A>>::item` and `<T>::item` in expressions, and `<T as Trait<A>>::Assoc` / `T::Assoc`
//! in types (the trait of a type-relative `T::Assoc` is found among the bounds of the owner).

use crate::ast::{NONE, k};
use crate::cx::{Chk, pk};
use crate::errors::ek;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::world::{NS_TYPE, NS_VALUE};

impl Chk<'_> {
    /// `(self type node, segments, trait segment count)` of a qualified path node.
    fn qparts(&self, bi: usize, n: u32) -> Option<(u32, Vec<u32>, usize)> {
        let b = self.bodies[bi];
        let ty_node = b.kid_list(n).into_iter().find(|&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&b.kind[c as usize]))?;
        let segs: Vec<u32> = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect();
        Some((ty_node, segs, b.payload[n as usize] as usize))
    }

    /// The trait (and its supertraits') associated item `name` in namespace `ns`, with the args of its owner.
    pub fn trait_item(&mut self, tr: u32, targs: &[u32], name: u32, ns: u32, depth: u32) -> Option<(u32, Vec<u32>)> {
        if let Some(&i) = self.w.assoc.get(&(tr, ns | (name & 0x7FFF_FFFF))) {
            return Some((i, targs.to_vec()));
        }
        if depth > 6 {
            return None;
        }
        for pr in self.w.preds_of(tr).to_vec() {
            if pr.kind == concorde_ty::consts::pk::TRAIT
                && pr.tags & concorde_ty::consts::pk::TAG_SUPER != 0
                && pr.a != 0
            {
                let sa: Vec<u32> = self.list(pr.a).into_iter().map(|e| self.s.tcx.subst(e, targs)).collect();
                if let Some(x) = self.trait_item(pr.b, &sa, name, ns, depth + 1) {
                    return Some(x);
                }
            }
        }
        None
    }

    pub fn gen_qself_path(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let Some((ty_node, segs, nt)) = self.qparts(bi, n) else { return self.unsupported(bi, "qualified path") };
        if segs.len() == nt + 2 && nt > 0 {
            return self.gen_qself_assoc_item(bi, n, ty_node, &segs, nt);
        }
        if segs.len() != nt + 1 {
            return self.unsupported(bi, "qualified path with several item segments");
        }
        let self_ty = self.lower_ty(bi, ty_node);
        let last = segs[nt];
        if nt == 0 {
            self.push(pk::PATHREL, bi, g, self_ty, 1, NONE);
            return;
        }
        let r = b.res[n as usize];
        if res::class(r) != res::DEF || self.w.kind(res::payload(r)) != dk::TRAIT {
            return self.unsupported(bi, "qualified path: trait not resolved");
        }
        let tr = res::payload(r);
        let given = self.seg_args(bi, segs[nt - 1]).unwrap_or_default();
        let name = b.payload[last as usize];
        // The trait is written as a type: a parameter left out takes its default (`<Path as PartialEq>` is
        // `PartialEq<Path>`), as rustc lowers it.
        let mut full = vec![Some(self_ty)];
        full.extend(given.iter().copied());
        let targs = self.complete_args(tr, &full, false);
        let given: Vec<Option<u32>> = targs[1..].iter().map(|&a| Some(a)).collect();
        let Some((item, _)) = self.trait_item(tr, &targs, name, NS_VALUE, 0) else {
            return self.unsupported(bi, "qualified path: item not found");
        };
        self.use_item_with(bi, g, item, Some((NONE, self_ty)), last, &given);
    }

    /// `<B as ToOwned>::Owned::default()` (`Cow`'s `Default`): the associated type of the trait, normalized, then the
    /// last segment as a type-relative item on it (`pathrel_on`, as `<T>::name`).
    fn gen_qself_assoc_item(&mut self, bi: usize, n: u32, ty_node: u32, segs: &[u32], nt: usize) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let self_ty = self.lower_ty(bi, ty_node);
        let r = b.res[n as usize];
        if res::class(r) != res::DEF || self.w.kind(res::payload(r)) != dk::TRAIT {
            return self.unsupported(bi, "qualified path: trait not resolved");
        }
        let tr = res::payload(r);
        let given = self.seg_args(bi, segs[nt - 1]).unwrap_or_default();
        let mut full = vec![Some(self_ty)];
        full.extend(given.iter().copied());
        let targs = self.complete_args(tr, &full, false);
        let aname = b.payload[segs[nt] as usize];
        let Some((aitem, iargs)) = self.trait_item(tr, &targs, aname, NS_TYPE, 0) else {
            return self.unsupported(bi, "qualified path: associated type not found");
        };
        let iargs = self.gat_args(bi, aitem, iargs, segs[nt]);
        let alias = self.s.tcx.alias(aitem, &iargs);
        let at = self.norm_aliases(bi, alias);
        self.push(pk::PATHREL, bi, g, at, 1, NONE);
    }

    /// Resolves `base::Name` (with any GAT arguments carried by `seg`, e.g. `B::Item::<T>::run`) via `base`'s
    /// bounds or the current impl's trait, returning `(assoc_item_def, full_args)`.
    pub(crate) fn assoc_ty_on(&mut self, bi: usize, base: u32, seg: u32) -> Option<(u32, Vec<u32>)> {
        let name = self.bodies[bi].payload[seg as usize];
        let owner = self.bi_def_chain(bi);
        let (tr, targs) = self.find_bound_trait(bi, base, name, &owner)?;
        let (item, iargs) = self.trait_item(tr, &targs, name, NS_TYPE, 0)?;
        let iargs = self.gat_args(bi, item, iargs, seg);
        Some((item, iargs))
    }

    /// The type an associated type path names: with known arguments, the projection normalized now (one on a type
    /// parameter is rigid and stays itself, as rustc's lowering gives it, instead of a variable that an impl selection
    /// could bind before its projection is solved: `<Self as SpecFromIter<T, I::IntoIter>>` took the specializing
    /// impl's `IntoIter<T>`); else a variable with the projection queued (`norm_aliases`).
    pub(crate) fn assoc_alias(&mut self, bi: usize, item: u32, iargs: &[u32]) -> u32 {
        let al = self.s.tcx.alias(item, iargs);
        if self.s.tcx.arg_flags(al) & concorde_ty::consts::tf::HAS_INFER == 0
            && let Ok(t) = self.solve_proj(bi, item, iargs)
        {
            return t;
        }
        self.norm_aliases(bi, al)
    }

    pub fn lower_assoc_path(&mut self, bi: usize, n: u32) -> u32 {
        let b = self.bodies[bi];
        let (base, name, tr_given, last) = if b.fl(n) & k::F_QSELF != 0 {
            let Some((ty_node, segs, nt)) = self.qparts(bi, n) else { return self.fail_ty(bi) };
            if segs.len() != nt + 1 {
                return self.fail_ty(bi);
            }
            let base = self.lower_ty(bi, ty_node);
            let tr = if nt == 0 {
                None
            } else {
                let r = b.res[n as usize];
                if res::class(r) != res::DEF || self.w.kind(res::payload(r)) != dk::TRAIT {
                    return self.fail_ty(bi);
                }
                Some((res::payload(r), self.seg_args(bi, segs[nt - 1]).unwrap_or_default()))
            };
            (base, b.payload[segs[nt] as usize], tr, segs[nt])
        } else {
            let (r, rest) = (b.res[n as usize], b.rest[n as usize] & 0xFF);
            let segs: Vec<u32> = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).collect();
            if rest != 1 || segs.len() < 2 {
                return self.fail_ty(bi);
            }
            let prefix = segs[segs.len() - 2];
            let base = match res::class(r) {
                res::SELF_TY_PARAM => concorde_ty::consts::ty::SELF_PARAM,
                res::SELF_TY_ALIAS if self.w.kind(res::payload(r)) == dk::IMPL => {
                    self.w.ty_of[res::payload(r) as usize]
                }
                res::SELF_TY_ALIAS if matches!(self.w.kind(res::payload(r)), dk::STRUCT | dk::ENUM | dk::UNION) => {
                    let d = res::payload(r);
                    let args = self.identity_args(d);
                    self.adt(d, &args)
                }
                res::DEF if self.w.kind(res::payload(r)) == dk::TY_PARAM => {
                    let d = res::payload(r);
                    let idx = self.f.param_index.get(&d).copied().unwrap_or(0);
                    self.mk(tk::PARAM, idx, self.w.defs[d as usize].name)
                }
                res::DEF if matches!(self.w.kind(res::payload(r)), dk::STRUCT | dk::ENUM | dk::UNION) => {
                    let d = res::payload(r);
                    let given = self.seg_args(bi, prefix).unwrap_or_default();
                    let args = self.complete_args(d, &given, false);
                    self.adt(d, &args)
                }
                _ => return self.fail_ty(bi),
            };
            (base, b.payload[segs[segs.len() - 1] as usize], None, segs[segs.len() - 1])
        };
        let owner = self.bi_def_chain(bi);
        // The trait: explicit, else a bound of the owner (or the impl's trait for `Self::Assoc`) that provides `name`.
        let (tr, targs) = match tr_given {
            Some((tr, given)) => {
                // Fill omitted default trait parameters (`<DepthOfField as SyncComponent<RenderApp>>::Target`
                // where `trait SyncComponent<L, F = ()>`) and `_` inference holes, matching `gen_qself_path`.
                let mut full = vec![Some(base)];
                full.extend(given.iter().copied());
                (tr, self.complete_args(tr, &full, false))
            }
            None => match self.find_bound_trait(bi, base, name, &owner) {
                Some(x) => x,
                None => return self.fail_ty(bi),
            },
        };
        let Some((item, iargs)) = self.trait_item(tr, &targs, name, NS_TYPE, 0) else { return self.fail_ty(bi) };
        let iargs = self.gat_args(bi, item, iargs, last);
        self.assoc_alias(bi, item, &iargs)
    }

    /// The arguments of the associated type `item` (a generic one, `type Member<T>`): the trait's `iargs` and the
    /// ones its segment `seg` writes (`Member::<f32>`), a fresh variable for each left out. The segment's arguments
    /// were dropped, so `<F as Family>::Member::<f32>` was `Member` without them and none of its bounds applied.
    fn gat_args(&mut self, bi: usize, item: u32, mut iargs: Vec<u32>, seg: u32) -> Vec<u32> {
        let own = self.w.gen_own[item as usize] as usize;
        if own == 0 {
            return iargs;
        }
        let given = self.seg_args(bi, seg).unwrap_or_default();
        // Expressions either omit the whole GAT arg list (inferring every parameter) or supply the exact count.
        if !given.is_empty() && given.len() != own {
            self.type_err(bi, ek::GAT_ARITY, self.g(bi, seg), given.len() as u32, own as u32);
        }
        iargs.reserve(own);
        for i in 0..own {
            let is_const = self.is_const_arg(item, iargs.len());
            let arg = match given.get(i).copied().flatten() {
                Some(arg) if (arg & concorde_ty::consts::CONST_TAG != 0) == is_const => arg,
                Some(_) => {
                    self.type_err(bi, ek::GENERIC_KIND, self.g(bi, seg), is_const as u32, 0);
                    if is_const { self.error_const() } else { concorde_ty::consts::ty::ERROR }
                }
                None if is_const => self.fresh_const(),
                None => self.fresh(),
            };
            iargs.push(arg);
        }
        // `type Item<T: Bound>: Run<T>` requires the caller to prove `T: Bound`, not just `Item<T>: Run<T>`.
        self.register_preds(bi, item, &iargs);
        iargs
    }

    fn fail_ty(&mut self, bi: usize) -> u32 {
        self.unsupported(bi, "type-relative or unresolved type path");
        concorde_ty::consts::ty::ERROR
    }

    fn bi_def_chain(&self, bi: usize) -> Vec<u32> {
        let mut v = vec![];
        let mut d = self.bi[bi].def;
        while d != NONE && v.len() < 6 {
            v.push(d);
            d = self.w.generics_parent(d);
        }
        v
    }

    /// The `(trait, args)` among the where-clauses of `owner` (and the impl's trait ref) for `base` that has `name`.
    fn find_bound_trait(&mut self, bi: usize, base: u32, name: u32, owner: &[u32]) -> Option<(u32, Vec<u32>)> {
        let mut cands: Vec<(u32, Vec<u32>)> = vec![];
        for &d in owner {
            if self.w.kind(d) == dk::TRAIT && base == concorde_ty::consts::ty::SELF_PARAM {
                // Match `concorde-ty` `env.rs`: trait parameters carry their real name symbols (and `ck::PARAM` for
                // const params) so `solve_proj` and `env_trait_args` match `Self: Trait<..>` clauses in the env.
                let w = self.w;
                let n = w.gen_total[d as usize];
                let mut a: Vec<u32> = (0..n).map(|i| self.s.tcx.mk(tk::PARAM, i, 0)).collect();
                for (k, &p) in w.trait_params.get(&d).into_iter().flatten().enumerate() {
                    let (i, name) = (1 + k as u32, w.defs[p as usize].name);
                    if i < n {
                        a[i as usize] = if w.kind(p) == dk::CONST_PARAM {
                            concorde_ty::consts::CONST_TAG
                                | self.s.tcx.intern_list(&[concorde_ty::consts::ck::PARAM, i, name, 0])
                        } else {
                            self.s.tcx.mk(tk::PARAM, i, name)
                        };
                    }
                }
                if !a.is_empty() {
                    a[0] = concorde_ty::consts::ty::SELF_PARAM;
                }
                cands.push((d, a));
            }
            if self.w.kind(d) == dk::IMPL
                && let Some(im) = self.w.impls.iter().find(|x| x.def == d)
                && im.trait_def != NONE
                && im.tref != 0
            {
                let l = self.list(im.tref);
                if l.first() == Some(&base) {
                    cands.push((im.trait_def, l));
                }
            }
            for pr in self.w.preds_of(d).to_vec() {
                if pr.kind == concorde_ty::consts::pk::TRAIT && pr.a != 0 && !pr.neg {
                    let l = self.list(pr.a);
                    if l.first() == Some(&base) {
                        cands.push((pr.b, l));
                    }
                }
            }
        }
        let _ = bi;
        // Of the bounds that have the item, one whose trait is a supertrait of another's (through the item's owner)
        // is shadowed (`T: A + B` with `trait B: A` both declaring `Assoc`: `B::Assoc`).
        let found: Vec<(u32, Vec<u32>, u32)> = cands
            .into_iter()
            .filter_map(|(tr, a)| self.trait_item(tr, &a, name, NS_TYPE, 0).map(|(i, _)| (tr, a, self.w.parent(i))))
            .collect();
        let owners: Vec<u32> = found.iter().map(|f| f.2).collect();
        let pick = found.iter().position(|f| !owners.iter().any(|&o| o != f.2 && self.is_supertrait(f.2, o)));
        pick.or((!found.is_empty()).then_some(0)).map(|i| (found[i].0, found[i].1.clone()))
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{Body, NONE, k};
    use crate::cx::{Chk, Lang};
    use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig, impl_rec};
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::ty;
    use concorde_ty::solve_cpu::world::NS_TYPE;
    use concorde_ty::solve_cpu::{Solver, simp_of};

    #[test]
    fn qself_assoc_path_fills_default_trait_param() {
        let mut tcx = base_tcx();
        let u32_ty = ty::UINT0 + 2;
        let (dof_ty, app_ty) = (tcx.adt(1, &[]), tcx.adt(2, &[]));
        let tref = tcx.intern_list(&[dof_ty, app_ty, ty::UNIT]);
        let fn_ty = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        let sym_target = 0u32;
        let mut w = empty_world(10);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::STRUCT, 0, 0),
            def(dk::STRUCT, 0, 0),
            def(dk::TRAIT, 0, 0),
            def(dk::TY_PARAM, 3, 0),
            def(dk::TY_PARAM, 3, 0),
            def(dk::ASSOC_TY, 3, sym_target),
            def(dk::IMPL, 0, 0),
            def(dk::ASSOC_TY, 7, sym_target),
            def(dk::FN, 0, 0),
        ];
        (w.gen_total[3], w.gen_own[3], w.gen_total[6], w.impl_trait[7]) = (3, 3, 3, 3);
        (w.ty_of[7], w.ty_of[8], w.ty_of[9]) = (dof_ty, u32_ty, fn_ty);
        let simp = simp_of(&tcx, dof_ty);
        w.impls.push(impl_rec(7, 3, dof_ty, simp, tref));
        w.tent = vec![[3, simp, 0]];
        w.tseg[3] = [0, NONE, 1];
        w.assoc.insert((3, NS_TYPE | sym_target), 6);
        w.assoc.insert((7, NS_TYPE | sym_target), 8);

        let mut f = empty_facts(&w);
        f.syms = vec!["Target".into()];
        f.param_defs.insert(3, vec![4, 5]);
        f.param_index.insert(4, 1);
        f.param_index.insert(5, 2);
        f.param_default.insert(5, ty::UNIT);

        let mut a = Ast(Body { def: 9, ..Default::default() });
        let qpath = a.wrap(k::TY_PATH, k::F_QSELF, 1, NONE, |a, qp| {
            a.0.res[qp as usize] = res::def(3);
            a.wrap(k::TY_PATH, 0, 0, qp, |a, st| { a.0.res[st as usize] = res::def(1); a.node(k::PATH_SEG, 0, 0, st); });
            a.wrap(k::PATH_SEG, k::F_ANGLE, 0, qp, |a, ts| {
                a.wrap(k::TY_PATH, 0, 0, ts, |a, at| { a.0.res[at as usize] = res::def(2); a.node(k::PATH_SEG, 0, 0, at); });
            });
            a.node(k::PATH_SEG, 0, sym_target, qp);
            qp
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&a.0]);
        assert_eq!(chk.lower_assoc_path(0, qpath), u32_ty);
    }
}
