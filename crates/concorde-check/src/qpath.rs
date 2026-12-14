//! Qualified paths `<T as Trait<A>>::item` and `<T>::item` in expressions, and `<T as Trait<A>>::Assoc` / `T::Assoc`
//! in types (the trait of a type-relative `T::Assoc` is found among the bounds of the owner).

use crate::ast::{NONE, k};
use crate::cx::{Chk, pk};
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

    /// `<T as Trait<A>>::Assoc` and `T::Assoc` as types.
    /// `base::Name` for an associated type `Name` of a bound of `base` (or of the impl's trait): the projection,
    /// normalized.
    pub fn assoc_ty_on(&mut self, bi: usize, base: u32, name: u32) -> Option<u32> {
        let owner = self.bi_def_chain(bi);
        let (tr, targs) = self.find_bound_trait(bi, base, name, &owner)?;
        let (item, iargs) = self.trait_item(tr, &targs, name, NS_TYPE, 0)?;
        Some(self.assoc_alias(bi, item, &iargs))
    }

    /// The type an associated type path names: with known arguments, the projection normalized now (one on a type
    /// parameter is rigid and stays itself, as rustc's lowering gives it, instead of a variable that an impl selection
    /// could bind before its projection is solved: `<Self as SpecFromIter<T, I::IntoIter>>` took the specializing
    /// impl's `IntoIter<T>`); else a variable with the projection queued (`norm_aliases`).
    fn assoc_alias(&mut self, bi: usize, item: u32, iargs: &[u32]) -> u32 {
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
        if own == 0 || iargs.len() >= self.w.gen_total[item as usize] as usize {
            return iargs;
        }
        let given = self.seg_args(bi, seg).unwrap_or_default();
        let fresh = self.fresh_args(item);
        let start = iargs.len();
        for (j, &f) in fresh.iter().enumerate().skip(start) {
            iargs.push(given.get(j - start).copied().flatten().unwrap_or(f));
        }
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
    use crate::facts::Facts;
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::{tf, tk, ty};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::world::{DefInfo, ImplRec, NS_TYPE};
    use concorde_ty::solve_cpu::{Solver, Tcx, World, simp_of};

    fn base_tcx() -> Tcx {
        let mut ents = vec![[0u32; 4]];
        for k_ in [tk::BOOL, tk::CHAR, tk::STR, tk::NEVER] {
            ents.push([k_, 0, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::INT, i, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::UINT, i, 0, 0]);
        }
        for i in 0..4 {
            ents.push([tk::FLOAT, i, 0, 0]);
        }
        ents.push([tk::ERROR, 0, 0, tf::HAS_ERROR]);
        ents.push([tk::TUPLE, 1, 0, 0]);
        let pool = vec![0u32];
        Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types: ents.len() }, pool.len())
    }

    /// Regression for `bevy_post_process::dof` (`<DepthOfField as SyncComponent<RenderApp>>::Target`):
    /// `lower_assoc_path` must fill omitted default trait parameters (`trait SyncComponent<L, F = ()>`)
    /// via `complete_args` so projection normalizes directly to `u32` instead of leaking `_`.
    #[test]
    fn qself_assoc_path_fills_default_trait_param() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        let u32_ty = ty::UINT0 + 2;
        let dof_ty = tcx.mk(tk::ADT, 1, empty);
        let app_ty = tcx.mk(tk::ADT, 2, empty);
        let tref = tcx.intern_list(&[dof_ty, app_ty, ty::UNIT]);
        let fn_list = tcx.intern_list(&[0, ty::UNIT]);
        let fn_ty = tcx.mk(tk::FN_PTR, fn_list, 0);
        tcx.freeze();

        // Defs: 0=mod, 1=struct DepthOfField, 2=struct RenderApp, 3=trait SyncComponent<L, F = ()>,
        //       4=TY_PARAM L, 5=TY_PARAM F, 6=ASSOC_TY Target, 7=impl SyncComponent<RenderApp, ()> for DepthOfField,
        //       8=ASSOC_TY impl::Target (= u32), 9=fn test()
        let n_defs = 10usize;
        let sym_target = 0u32;
        let mut w = World {
            defs: vec![DefInfo::default(); n_defs],
            gen_total: vec![0; n_defs],
            gen_own: vec![0; n_defs],
            ty_of: vec![0; n_defs],
            lang: vec![0; n_defs],
            dflags: vec![0; n_defs],
            pred_first: vec![0; n_defs],
            pred_count: vec![0; n_defs],
            impl_trait: vec![NONE; n_defs],
            tseg: vec![[0, NONE, 0]; n_defs],
            spec_parent: vec![NONE; 1],
            lang_def: concorde_ty::solve_cpu::world::LangDefs([NONE; concorde_ty::solve_cpu::consts::LANG.len()]),
            ..Default::default()
        };
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
        w.defs[1] = DefInfo { kind: dk::STRUCT, parent: 0, name: 0, node: 0 };
        w.defs[2] = DefInfo { kind: dk::STRUCT, parent: 0, name: 0, node: 0 };
        w.defs[3] = DefInfo { kind: dk::TRAIT, parent: 0, name: 0, node: 0 };
        w.gen_total[3] = 3; // Self, L, F
        w.gen_own[3] = 3;
        w.defs[4] = DefInfo { kind: dk::TY_PARAM, parent: 3, name: 0, node: 0 };
        w.defs[5] = DefInfo { kind: dk::TY_PARAM, parent: 3, name: 0, node: 0 };
        w.defs[6] = DefInfo { kind: dk::ASSOC_TY, parent: 3, name: sym_target, node: 0 };
        w.gen_total[6] = 3;
        w.defs[7] = DefInfo { kind: dk::IMPL, parent: 0, name: 0, node: 0 };
        w.impl_trait[7] = 3;
        w.ty_of[7] = dof_ty;
        w.defs[8] = DefInfo { kind: dk::ASSOC_TY, parent: 7, name: sym_target, node: 0 };
        w.ty_of[8] = u32_ty;
        w.defs[9] = DefInfo { kind: dk::FN, parent: 0, name: 0, node: 0 };
        w.ty_of[9] = fn_ty;

        let simp = simp_of(&tcx, dof_ty);
        w.impls.push(ImplRec {
            def: 7,
            trait_def: 3,
            self_ty: dof_ty,
            flags: 0,
            simp,
            tref,
            node: 0,
            reservation: false,
        });
        w.tent = vec![[3, simp, 0]];
        w.tseg[3] = [0, NONE, 1];
        w.assoc.insert((3, NS_TYPE | sym_target), 6);
        w.assoc.insert((7, NS_TYPE | sym_target), 8);

        let mut f = Facts {
            syms: vec!["Target".into()],
            ctor: vec![2; n_defs],
            has_self: vec![false; n_defs],
            module_of: vec![0; n_defs],
            parents: vec![NONE; n_defs],
            gen_total: w.gen_total.clone(),
            krate: vec![0; n_defs],
            crate_features: vec![vec![]],
            crate_edition: vec![2024],
            ..Default::default()
        };
        f.param_defs.insert(3, vec![4, 5]);
        f.param_index.insert(4, 1);
        f.param_index.insert(5, 2);
        f.param_default.insert(5, ty::UNIT);

        // Build AST for `<DepthOfField as SyncComponent<RenderApp>>::Target` (nt = 1, 2 PATH_SEGs).
        let mut b = Body { def: 9, ..Default::default() };
        let push = |b: &mut Body, kind, flags, payload, parent| b.push(kind, flags, payload, parent, [0, 0]);
        let close = |b: &mut Body, n: u32| b.size[n as usize] = b.len() as u32 - n;

        let qpath = push(&mut b, k::TY_PATH, k::F_QSELF, 1, NONE);
        b.res[qpath as usize] = res::make(res::DEF, 3);
        let self_ty = push(&mut b, k::TY_PATH, 0, 0, qpath);
        b.res[self_ty as usize] = res::make(res::DEF, 1);
        let self_seg = push(&mut b, k::PATH_SEG, 0, 0, self_ty);
        close(&mut b, self_seg);
        close(&mut b, self_ty);
        let tr_seg = push(&mut b, k::PATH_SEG, k::F_ANGLE, 0, qpath);
        let arg_ty = push(&mut b, k::TY_PATH, 0, 0, tr_seg);
        b.res[arg_ty as usize] = res::make(res::DEF, 2);
        let arg_seg = push(&mut b, k::PATH_SEG, 0, 0, arg_ty);
        close(&mut b, arg_seg);
        close(&mut b, arg_ty);
        close(&mut b, tr_seg);
        let assoc_seg = push(&mut b, k::PATH_SEG, 0, sym_target, qpath);
        close(&mut b, assoc_seg);
        close(&mut b, qpath);

        let lang = Lang::new(&f);
        let solver = Solver::new(&w, tcx);
        let mut chk = Chk::new(&f, &w, solver, &lang, vec![&b]);
        let lowered = chk.lower_assoc_path(0, qpath);
        assert_eq!(lowered, u32_ty, "`<DepthOfField as SyncComponent<RenderApp>>::Target` must normalize to u32");
    }
}
