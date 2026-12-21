//! Generation for paths, struct literals, `for` loops.

use crate::ast::{NONE, k};
use crate::cx::{Callee, Chk, pk};
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

/// Last `PATH_SEG` child of `n` carrying `F_ANGLE`, skipping the final segment when `prefer_before_last` is true
/// and the penultimate segment itself carries `F_ANGLE` (e.g. `Enum::<T>::Variant`).
#[inline]
fn path_angle_seg(b: &crate::ast::Body, n: u32, prefer_before_last: bool) -> Option<u32> {
    let mut prev_seg = NONE;
    let mut last_seg = NONE;
    let mut last_angle_before_last = NONE;
    let mut last_angle = NONE;
    for c in b.children(n) {
        if b.kind[c as usize] != k::PATH_SEG {
            continue;
        }
        if last_seg != NONE && b.fl(last_seg) & k::F_ANGLE != 0 {
            last_angle_before_last = last_seg;
        }
        prev_seg = last_seg;
        last_seg = c;
        if b.fl(c) & k::F_ANGLE != 0 {
            last_angle = c;
        }
    }
    let skip_last = prefer_before_last && prev_seg != NONE && b.fl(prev_seg) & k::F_ANGLE != 0;
    let picked = if skip_last { last_angle_before_last } else { last_angle };
    (picked != NONE).then_some(picked)
}

impl Chk<'_> {
    /// Explicit generic arguments on the segments of path `n`, last segment first that has any.
    fn path_args_or_fresh(&mut self, bi: usize, n: u32, adt: u32, prefer_before_last: bool) -> Vec<u32> {
        match path_angle_seg(self.bodies[bi], n, prefer_before_last) {
            Some(seg) => {
                let given = self.seg_args(bi, seg).unwrap_or_default();
                self.complete_args_infer(adt, &given)
            }
            None => self.fresh_args(adt),
        }
    }

    /// A const argument of fn `d` written as an expression of this body (`f::<{ [] }>()`, an anonymous const
    /// `[UNEVAL, owner, 0, 2 | node << 2]`) coerces to the const parameter's type, as rustc's anon const does (the
    /// empty array's element type is the parameter's).
    fn type_const_args(&mut self, bi: usize, d: u32, off: usize, given: &[(usize, Option<u32>)], args: &[u32]) {
        use concorde_ty::consts::{CONST_TAG, ck};
        let owner = self.bi[bi].def;
        for &(j, a) in given {
            let Some(a) = a.filter(|&a| a & CONST_TAG != 0 && j >= off) else { continue };
            let c = self.s.tcx.list(a & !CONST_TAG).to_vec();
            if c.len() != 4 || c[0] != ck::UNEVAL || c[1] != owner || c[3] & 3 != 2 {
                continue;
            }
            let node = c[3] >> 2;
            let Some(&pd) = self.f.param_defs.get(&d).and_then(|ps| ps.get(j - off)) else { continue };
            let Some(&pt) = self.f.const_param_ty.get(&pd) else { continue };
            if (node as usize) < self.bodies[bi].len() {
                // A coercion site, as the anon const's value meets its type (`{ &[7, 1] }` for a `&'static [u32]`).
                let pt = self.s.tcx.subst(pt, args);
                let g = self.g(bi, node);
                let nt = self.ty[g as usize];
                if nt != concorde_ty::consts::UNSET {
                    self.coerce_site(bi, g, nt, pt);
                }
            }
        }
    }

    /// The ADT def of a ctor def (struct or variant).
    pub fn adt_of(&self, d: u32) -> u32 {
        if self.w.kind(d) == dk::VARIANT { self.w.parent(d) } else { d }
    }

    pub fn gen_path(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let t = self.ty[g as usize];
        let (r, rest) = (b.res[n as usize], b.rest[n as usize] & 0xFF);
        if b.fl(n) & k::F_QSELF != 0 {
            return self.gen_qself_path(bi, n);
        }
        match res::class(r) {
            res::LOCAL => {
                let l = res::payload(r);
                let lg = self.g(bi, l);
                let lt = self.ty[lg as usize];
                self.unify(t, lt);
            }
            res::DEF if rest == 0 => {
                let d = res::payload(r);
                match self.w.kind(d) {
                    dk::FN | dk::ASSOC_FN => {
                        let mut args = self.fresh_args(d);
                        // A delegated fn's call of its callee: the arguments the delegation fixes (`prep/deleg.rs`).
                        if b.fl(n) & crate::prep::deleg_body::F_DELEG_CALLEE != 0
                            && let Some(x) = self.f.deleg.get(&self.bi[bi].def)
                        {
                            for (i, &a) in x.args.iter().enumerate() {
                                match args.get(i).copied() {
                                    Some(_) if a == concorde_ty::consts::UNSET => {}
                                    Some(_) if a & concorde_ty::consts::CONST_TAG != 0 => args[i] = a,
                                    Some(v) => self.unify(v, a),
                                    None => {}
                                }
                            }
                        }
                        let own = self.w.gen_own[d as usize] as usize;
                        let off = args.len().saturating_sub(own);
                        let (mut prev_seg, mut last_seg) = (NONE, NONE);
                        for c in b.children(n) {
                            if b.kind[c as usize] == k::PATH_SEG {
                                prev_seg = last_seg;
                                last_seg = c;
                            }
                        }
                        // The fn's own arguments are the last segment's; `Trait::<A>::method` gives the trait's
                        // (after `Self`) on the segment before (they were taken for the method's: `Extend::<(K,
                        // V)>::extend_reserve(self, n)` left the trait's argument to inference, which nothing decides).
                        let has_last_angle = last_seg != NONE && b.fl(last_seg) & k::F_ANGLE != 0;
                        let has_trait_angle = prev_seg != NONE
                            && b.fl(prev_seg) & k::F_ANGLE != 0
                            && self.w.kind(d) == dk::ASSOC_FN
                            && self.w.kind(self.w.parent(d)) == dk::TRAIT;
                        if has_last_angle || has_trait_angle {
                            let mut given: Vec<(usize, Option<u32>)> = vec![];
                            if has_last_angle {
                                let la = self.seg_args(bi, last_seg).unwrap_or_default();
                                given.extend(la.into_iter().enumerate().map(|(i, a)| (off + i, a)));
                            }
                            if has_trait_angle {
                                let ta = self.seg_args(bi, prev_seg).unwrap_or_default();
                                given.extend(
                                    ta.into_iter().enumerate().filter(|&(i, _)| 1 + i < off).map(|(i, a)| (1 + i, a)),
                                );
                            }
                            for &(j, a) in &given {
                                if let (Some(a), Some(&v)) = (a, args.get(j)) {
                                    self.unify(v, a);
                                }
                            }
                            self.type_const_args(bi, d, off, &given, &args);
                        }
                        let l = self.s.tcx.intern_list(&args);
                        let ft = self.mk(tk::FN_DEF, d, l);
                        self.unify(t, ft);
                        self.register_preds(bi, d, &args);
                        self.callee.insert(g, Callee { def: d, args });
                    }
                    dk::CONST_PARAM => match self.f.const_param_ty.get(&d) {
                        Some(&ct) => self.unify(t, ct),
                        None => self.unsupported(bi, "const parameter type"),
                    },
                    // A trait's const named through the trait (`MinInt::ZERO`): `Self` is inferred, as for
                    // `Trait::method`. (`Self::INDEX` inside the trait is the trait's own, with its own parameters:
                    // the arm below.)
                    dk::ASSOC_CONST
                        if self.w.kind(self.w.parent(d)) == dk::TRAIT
                            && b.children(n).find(|&c| b.kind[c as usize] == k::PATH_SEG).is_none_or(|c| {
                                self.f.syms.get(b.payload[c as usize] as usize).is_none_or(|s| s != "Self")
                            }) =>
                    {
                        let last = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).last();
                        match last {
                            Some(last) => self.use_item(bi, g, d, None, last),
                            None => self.unsupported(bi, "trait const path without segments"),
                        }
                    }
                    dk::CONST | dk::STATIC | dk::ASSOC_CONST => {
                        let ct = self.w.ty_of[d as usize];
                        let ct = self.norm_aliases(bi, ct);
                        self.unify(t, ct);
                    }
                    dk::STRUCT | dk::VARIANT => {
                        let adt = self.adt_of(d);
                        let args = self.path_args_or_fresh(bi, n, adt, self.w.kind(d) == dk::VARIANT);
                        match self.f.ctor[d as usize] {
                            0 => {
                                let at = self.adt(adt, &args);
                                self.unify(t, at);
                            }
                            1 => {
                                let l = self.s.tcx.intern_list(&args);
                                let ft = self.mk(tk::FN_DEF, d, l);
                                self.unify(t, ft);
                                self.register_fn_preds(bi, adt, &args);
                                self.callee.insert(g, Callee { def: d, args });
                            }
                            _ => {
                                self.unsupported(bi, &format!("named struct as a value: {}", self.f.paths[d as usize]))
                            }
                        }
                    }
                    k_ => self
                        .unsupported(bi, &format!("path to this kind of def: kind {k_} {}", self.f.paths[d as usize])),
                }
            }
            res::DEF | res::PRIM | res::SELF_TY_ALIAS | res::SELF_TY_PARAM | res::SELF_CTOR => {
                self.push(pk::PATHREL, bi, g, NONE, NONE, NONE);
            }
            _ => {
                let w: Vec<&str> = b
                    .children(n)
                    .filter(|&c| b.kind[c as usize] == k::PATH_SEG)
                    .map(|c| self.f.syms.get(b.payload[c as usize] as usize).map_or("", String::as_str))
                    .collect();
                self.unify(t, concorde_ty::consts::ty::ERROR);
                let msg = format!("cannot find value `{}` in this scope", w.join("::"));
                self.user_err(bi, crate::errors::ek::UNRESOLVED, g, msg);
            }
        }
    }

    /// Arguments of an ADT in an expression path: given ones, the rest fresh variables (defaults do not apply).
    pub fn complete_args_infer(&mut self, def: u32, given: &[Option<u32>]) -> Vec<u32> {
        if given.is_empty() {
            return self.fresh_args(def);
        }
        let n = self.w.gen_total[def as usize] as usize;
        (0..n)
            .map(|i| match given.get(i).copied().flatten() {
                Some(t) => t,
                None if self.is_const_arg(def, i) => self.fresh_const(),
                None => self.fresh(),
            })
            .collect()
    }

    pub fn gen_struct(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let t = self.ty[g as usize];
        let Some(pn) = b.first_of(n, k::E_PATH) else { return self.unsupported(bi, "struct literal path") };
        let (r, rest) = (b.res[pn as usize], b.rest[pn as usize] & 0xFF);
        let (def, at) = match res::class(r) {
            res::DEF if rest == 0 && matches!(self.w.kind(res::payload(r)), dk::STRUCT | dk::VARIANT | dk::UNION) => {
                let d = res::payload(r);
                let adt = self.adt_of(d);
                let args = self.path_args_or_fresh(bi, pn, adt, self.w.kind(d) == dk::VARIANT);
                (d, self.adt(adt, &args))
            }
            res::SELF_TY_ALIAS if rest == 0 && self.w.kind(res::payload(r)) == dk::IMPL => {
                let st = self.w.ty_of[res::payload(r) as usize];
                if self.kind(st) != tk::ADT {
                    return self.unsupported(bi, "Self struct literal");
                }
                (self.ent(st)[1], st)
            }
            res::SELF_TY_ALIAS if rest == 0 && matches!(self.w.kind(res::payload(r)), dk::STRUCT | dk::UNION) => {
                let d = res::payload(r);
                let args = self.identity_args(d);
                (d, self.adt(d, &args))
            }
            // A type alias of a struct (`os_unfair_lock { .. }` with `type os_unfair_lock = os_unfair_lock_s`): the
            // aliased type, with the alias's arguments (the lowering takes the struct from the literal's type).
            res::DEF if rest == 0 && self.w.kind(res::payload(r)) == dk::TY_ALIAS => {
                let al = res::payload(r);
                let args = self.path_args_or_fresh(bi, pn, al, false);
                let at = self.s.tcx.subst(self.w.ty_of[al as usize], &args);
                let at = self.norm_now(bi, at);
                let at = self.norm_aliases(bi, at);
                let at = self.shallow(at);
                if self.kind(at) != tk::ADT || !matches!(self.w.kind(self.ent(at)[1]), dk::STRUCT | dk::UNION) {
                    return self.unsupported(bi, "struct literal through an alias");
                }
                (self.ent(at)[1], at)
            }
            // `Self::Variant { .. }`, `Alias::Variant { .. }`, `T::Assoc { .. }`: recorded (`callee`) on the path,
            // where the lowering looks for the variant.
            _ => match self.rel_struct(bi, pn) {
                Some((d, at)) => {
                    let args = self.list(self.ent(at)[2]);
                    let gp = self.g(bi, pn);
                    self.callee.insert(gp, crate::cx::Callee { def: d, args });
                    (d, at)
                }
                None => return self.unsupported(bi, "struct literal path"),
            },
        };
        self.unify(t, at);
        let adt = self.ent(at)[1];
        let args = self.list(self.ent(at)[2]);
        self.register_fn_preds(bi, adt, &args);
        let facts = self.f;
        let fields: &[u32] = facts.fields.get(&def).map_or(&[], Vec::as_slice);
        // `..base` is the last child; it may be a path itself (`S { a, ..s }`).
        let base = if b.fl(n) & k::F_HAS_BASE != 0 { b.last_kid(n) } else { None };
        for c in b.children(n) {
            if Some(c) == base {
                let bt = self.ty[self.g(bi, c) as usize];
                self.unify(bt, at);
                continue;
            }
            match b.kind[c as usize] {
                k::E_FIELD_INIT => {
                    let fd = b.field_pos(c, fields, |f| self.w.defs[f as usize].name).map(|i| fields[i]);
                    let Some(fd) = fd else {
                        let gc = self.g(bi, c);
                        let fname = if b.litval[c as usize] != 0 {
                            (b.litval[c as usize] - 1).to_string()
                        } else {
                            self.f.syms.get(b.payload[c as usize] as usize).cloned().unwrap_or_default()
                        };
                        let tname = self.f.paths.get(def as usize).map_or("struct", String::as_str);
                        let msg = format!("struct `{tname}` has no field named `{fname}`");
                        self.user_err(bi, crate::errors::ek::NO_STRUCT_FIELD, gc, msg);
                        continue;
                    };
                    let raw = self.w.ty_of[fd as usize];
                    let ft = if self.s.tcx.arg_flags(raw) & concorde_ty::consts::tf::HAS_PARAM == 0 {
                        raw
                    } else {
                        self.s.tcx.subst(raw, &args)
                    };
                    let ft = self.norm_aliases(bi, ft);
                    let ft = if self.s.tcx.arg_flags(ft) & concorde_ty::consts::tf::HAS_OPAQUE != 0
                        && self.f.tait_definers.contains_key(&self.bi[bi].def)
                    {
                        self.open_opaques(bi, ft, self.bi[bi].def)
                    } else {
                        ft
                    };
                    let gc = self.g(bi, c);
                    let (vt, site) = if b.fl(c) & k::F_FI_SHORTHAND != 0 {
                        let r = b.res[c as usize];
                        if res::class(r) == res::DEF {
                            // `S { decode_error_kind }`: a fn item, const or static typed like the path `E_PATH`
                            // (the node's type is the item's; the coercion to the field records its adjustments).
                            self.gen_path(bi, c);
                            let vt = self.ty[gc as usize];
                            self.coerce_site(bi, gc, vt, ft);
                            continue;
                        }
                        self.unify(self.ty[gc as usize], ft);
                        if res::class(r) != res::LOCAL {
                            self.unsupported(bi, "shorthand field init");
                            continue;
                        }
                        (self.ty[self.g(bi, res::payload(r)) as usize], gc)
                    } else {
                        self.unify(self.ty[gc as usize], ft);
                        let v = b.first_kid(c).unwrap();
                        let gv = self.g(bi, v);
                        (self.ty[gv as usize], gv)
                    };
                    self.coerce_site(bi, site, vt, ft);
                }
                k::E_PATH => {}
                kd if kd != k::ATTR => {
                    let bt = self.ty[self.g(bi, c) as usize];
                    self.unify(bt, at);
                }
                _ => {}
            }
        }
    }

    pub fn gen_for(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let kids = b.kid_list(n);
        let rest: &[u32] = if b.fl(n) & k::F_LABEL != 0 { &kids[1..] } else { &kids };
        if rest.len() != 3 {
            return self.unsupported(bi, "for loop shape");
        }
        let (pat, iter) = (rest[0], rest[1]);
        let it = self.ty[self.g(bi, iter) as usize];
        let ii = self.mk_alias(self.lang.into_iter_into_iter, &[it]);
        let v1 = self.fresh();
        let item_alias = self.mk_alias(self.lang.iter_item, &[v1]);
        let v2 = self.fresh();
        for (alias, var) in [(ii, v1), (item_alias, v2)] {
            self.push_proj(bi, alias, var);
        }
        let gp = self.g(bi, pat);
        self.unify(self.pexp[gp as usize], v2);
        self.bm[gp as usize] = 0;
    }

    pub fn mk_alias(&mut self, item: u32, args: &[u32]) -> u32 {
        self.s.tcx.alias(item, args)
    }
}

#[cfg(test)]
mod tests {
    use super::path_angle_seg;
    use crate::ast::{Body, NONE, k};

    fn make_path(angles: &[bool]) -> (Body, Vec<u32>) {
        let mut b = Body::default();
        let p = b.push(k::E_PATH, 0, 0, NONE, [0, 0]);
        let mut segs = Vec::with_capacity(angles.len());
        for &ang in angles {
            let s = b.push(k::PATH_SEG, if ang { k::F_ANGLE } else { 0 }, 0, p, [0, 0]);
            b.size[s as usize] = 1;
            segs.push(s);
        }
        b.size[p as usize] = b.len() as u32 - p;
        (b, segs)
    }

    #[test]
    fn path_angle_seg_matches_variant_and_struct_rules() {
        let (b, _s) = make_path(&[false]);
        assert_eq!(path_angle_seg(&b, 0, false), None);
        assert_eq!(path_angle_seg(&b, 0, true), None);

        let (b, s) = make_path(&[true]);
        assert_eq!(path_angle_seg(&b, 0, false), Some(s[0]));
        assert_eq!(path_angle_seg(&b, 0, true), Some(s[0]));

        // `Enum::<T>::Variant`: penultimate has angle, last does not.
        let (b, s) = make_path(&[true, false]);
        assert_eq!(path_angle_seg(&b, 0, false), Some(s[0]));
        assert_eq!(path_angle_seg(&b, 0, true), Some(s[0]));

        // `Enum::<T>::Variant::<U>`: `prefer_before_last = true` picks `Enum::<T>`, `false` picks `Variant::<U>`.
        let (b, s) = make_path(&[true, true]);
        assert_eq!(path_angle_seg(&b, 0, false), Some(s[1]));
        assert_eq!(path_angle_seg(&b, 0, true), Some(s[0]));

        // `Enum::Variant::<U>`: penultimate has no angle, so both pick `Variant::<U>`.
        let (b, s) = make_path(&[false, true]);
        assert_eq!(path_angle_seg(&b, 0, false), Some(s[1]));
        assert_eq!(path_angle_seg(&b, 0, true), Some(s[1]));

        // `Mod::<T>::Enum::Variant`: penultimate has no angle, both pick `Mod::<T>`.
        let (b, s) = make_path(&[true, false, false]);
        assert_eq!(path_angle_seg(&b, 0, false), Some(s[0]));
        assert_eq!(path_angle_seg(&b, 0, true), Some(s[0]));
    }

    /// Regression for `quantette` / `ref-cast` (`Wave 52K`):
    /// `type CurrentCrate<To> = <To as RefCastOkay>::CurrentCrate;` followed by `CurrentCrate::<Palette> {}`
    /// must normalize the projected type alias via `norm_now` to the underlying unit struct ADT.
    #[test]
    fn struct_literal_through_projected_type_alias_normalizes() {
        use crate::cx::{Chk, Lang};
        use crate::exec::Verdict;
        use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig, impl_rec};
        use concorde_resolve::consts::{dk, res};
        use concorde_ty::consts::{tk, ty};
        use concorde_ty::solve_cpu::world::NS_TYPE;
        use concorde_ty::solve_cpu::{Solver, simp_of};

        let mut tcx = base_tcx();
        let p0 = tcx.mk(tk::PARAM, 0, 0);
        // Defs: 0=mod, 1=struct Unit {}, 2=struct Palette, 3=trait RefCastOkay, 4=RefCastOkay::CurrentCrate,
        //       5=impl RefCastOkay for Palette, 6=type CurrentCrate = Unit,
        //       7=type Alias<To> = <To as RefCastOkay>::CurrentCrate, 8=fn cast()
        let unit_ty = tcx.adt(1, &[]);
        let pal_ty = tcx.adt(2, &[]);
        let alias_args = tcx.intern_list(&[p0]);
        let alias_rhs = tcx.mk(tk::ALIAS_PROJ, 4, alias_args);
        let impl_tref = tcx.intern_list(&[pal_ty]);
        let cast_sig = fn_sig(&mut tcx, &[], ty::UNIT);
        tcx.freeze();

        let mut w = empty_world(9);
        w.defs = vec![
            def(dk::MOD, NONE, 0),
            def(dk::STRUCT, 0, 0),
            def(dk::STRUCT, 0, 0),
            def(dk::TRAIT, 0, 0),
            def(dk::ASSOC_TY, 3, 0),
            def(dk::IMPL, 0, 0),
            def(dk::ASSOC_TY, 5, 0),
            def(dk::TY_ALIAS, 0, 0),
            def(dk::FN, 0, 0),
        ];
        w.gen_total[3] = 1;
        w.gen_total[4] = 1;
        (w.impl_trait[5], w.ty_of[5]) = (3, pal_ty);
        w.ty_of[6] = unit_ty;
        (w.gen_total[7], w.gen_own[7], w.ty_of[7]) = (1, 1, alias_rhs);
        w.ty_of[8] = cast_sig;
        w.assoc.insert((3, NS_TYPE | 0), 4);
        w.assoc.insert((5, NS_TYPE | 0), 6);
        let simp_pal = simp_of(&tcx, pal_ty);
        w.impls.push(impl_rec(5, 3, pal_ty, simp_pal, impl_tref));
        w.tent = vec![[3, simp_pal, 0]];
        w.tseg[3] = [0, NONE, 1];

        let mut f = empty_facts(&w);
        f.syms = vec!["CurrentCrate".into()];
        let mut lit_node = 0u32;
        let b = Ast::fn_body(8, 0, 0, |a, blk, _| {
            a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, sl| {
                a.node(k::PAT_WILD, 0, 0, sl);
                lit_node = a.wrap(k::E_STRUCT, 0, 0, sl, |a, st| {
                    a.wrap(k::E_PATH, 0, 0, st, |a, p| {
                        a.0.res[p as usize] = res::def(7);
                        a.wrap(k::PATH_SEG, k::F_ANGLE, 0, p, |a, seg| {
                            a.wrap(k::TY_PATH, 0, 0, seg, |a, tp| {
                                a.0.res[tp as usize] = res::def(2);
                                a.node(k::PATH_SEG, 0, 0, tp);
                            });
                        });
                    });
                    st
                });
            });
        });

        let lang = Lang::new(&f);
        let mut chk = Chk::new(&f, &w, Solver::new(&w, tcx), &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean], "projected type alias struct literal must pass: {:?}", verdicts[0]);
        assert_eq!(typed[0].ty[lit_node as usize], unit_ty);
    }
}
