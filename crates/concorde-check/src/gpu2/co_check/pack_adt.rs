//! ADT destructuring patterns (`PAT_TUPLE_STRUCT`, `PAT_STRUCT`) and `rest == 1` inherent associated-function calls
//! (`Type::assoc_fn(...)`, `Self::assoc_fn(...)`, `u32::from_ne_bytes(...)`) for `gpu2::co_check`.

use super::known::{can_allow_ref_reborrow, has_angle_seg};
use super::pack::Packer;
use super::ty::{field_visible, has_const_params, is_closed, is_sig_clean, lower_seg_args, no_preds};
use super::CoerceMode;
use crate::ast::{NONE, k};
use crate::cx::is_pat_kind;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{fnh, tk};

impl Packer<'_> {
    /// Resolves a direct `PAT_PATH` child of `PAT_TUPLE_STRUCT` or `PAT_STRUCT` into `(def, adt, fresh_args, adt_ty)`.
    fn pack_pat_ctor_head(&mut self, n: u32, pn: u32) -> Option<(u32, Vec<u32>, u32)> {
        if pn != n + 1
            || self.b.kind[pn as usize] != k::PAT_PATH
            || self.b.fl(pn) & k::F_QSELF != 0
            || self.b.rest[pn as usize] & 0xFF != 0
            || has_angle_seg(self.b, pn)
            || res::class(self.b.res[pn as usize]) != res::DEF
        {
            return None;
        }
        let d = res::payload(self.b.res[pn as usize]);
        if (d as usize) >= self.w.defs.len() || !matches!(self.w.kind(d), dk::STRUCT | dk::VARIANT | dk::UNION) {
            return None;
        }
        let adt = if self.w.kind(d) == dk::VARIANT { self.w.parent(d) } else { d };
        if !no_preds(self.w, adt) || has_const_params(self.f, self.w, adt) {
            return None;
        }
        let n_gen = self.w.gen_total[adt as usize] as usize;
        let args: Vec<u32> = (0..n_gen).map(|_| self.fresh()).collect();
        let at = self.tcx.adt(adt, &args);
        Some((d, args, at))
    }

    /// Packs `PAT_TUPLE_STRUCT` (`Some(x)`, `Ok(v)`, `Wrapper(a, ..)`), matching `Chk::fire_pat` in move mode (`bm == 0`).
    pub(super) fn pack_pat_tuple_struct(&mut self, n: u32, t: u32) -> Option<()> {
        let kids = self.b.kid_list(n);
        let pn = *kids.first()?;
        let (d, args, at) = self.pack_pat_ctor_head(n, pn)?;
        self.pairs.push((self.pexp_var[n as usize], at, 0));
        self.pairs.push((t, self.pexp_var[n as usize], 0));
        let fields = self.f.fields.get(&d).map_or(&[][..], Vec::as_slice);
        let subs = &kids[1..];
        let mut rest_pos: Option<usize> = None;
        for (i, &c) in subs.iter().enumerate() {
            let ck = self.b.kind[c as usize];
            if !is_pat_kind(ck) {
                return None;
            }
            if ck == k::PAT_REST {
                if rest_pos.is_some() {
                    return None;
                }
                rest_pos = Some(i);
            }
        }
        let n_non_rest = subs.len() - usize::from(rest_pos.is_some());
        if rest_pos.is_none() {
            if n_non_rest != fields.len() {
                return None;
            }
        } else if n_non_rest > fields.len() {
            return None;
        }
        let rp = rest_pos.unwrap_or(subs.len());
        let after = subs.len().saturating_sub(rp + 1);
        for (i, &c) in subs.iter().enumerate() {
            if Some(i) == rest_pos {
                continue;
            }
            let fi = if i < rp { i } else { fields.len() - after + (i - rp - 1) };
            let fd = *fields.get(fi)?;
            let ft = self.tcx.subst(self.w.ty_of[fd as usize], &args);
            if !is_sig_clean(self.tcx, ft) {
                return None;
            }
            self.pairs.push((self.pexp_var[c as usize], ft, 0));
            self.bm[c as usize] = 0;
        }
        Some(())
    }

    /// Packs `PAT_STRUCT` (`Foo { a, b: p, .. }`), matching `Chk::fire_pat` in move mode (`bm == 0`).
    pub(super) fn pack_pat_struct(&mut self, n: u32, t: u32) -> Option<()> {
        let kids = self.b.kid_list(n);
        let pn = *kids.first()?;
        let (d, args, at) = self.pack_pat_ctor_head(n, pn)?;
        self.pairs.push((self.pexp_var[n as usize], at, 0));
        self.pairs.push((t, self.pexp_var[n as usize], 0));
        let fields = self.f.fields.get(&d).map_or(&[][..], Vec::as_slice);
        for &c in &kids[1..] {
            let ck = self.b.kind[c as usize];
            if ck == k::PAT_REST {
                continue;
            }
            if ck != k::PAT_FIELD {
                return None;
            }
            let fi = self.b.field_pos(c, fields, |fd| self.w.defs[fd as usize].name)?;
            let fd = fields[fi];
            let ft = self.tcx.subst(self.w.ty_of[fd as usize], &args);
            if !is_sig_clean(self.tcx, ft) {
                return None;
            }
            if self.b.fl(c) & k::F_SHORTHAND != 0 {
                if self.b.fl(c) & k::F_PAT_REF != 0 || self.b.alias[c as usize] != NONE {
                    return None;
                }
                self.pairs.push((self.v_ty[c as usize], ft, 0));
            } else {
                let sub = *self.b.kid_list(c).first()?;
                if !is_pat_kind(self.b.kind[sub as usize]) {
                    return None;
                }
                self.pairs.push((self.pexp_var[sub as usize], ft, 0));
                self.bm[sub as usize] = 0;
                self.pairs.push((self.v_ty[c as usize], ft, 0));
            }
        }
        Some(())
    }

    /// Packs a `rest == 1` type-relative inherent associated-function call (`u32::from_ne_bytes(..)`, `Self::new(..)`,
    /// `NonNull::new_unchecked(..)`), matching `Chk::fire_pathrel` + `Chk::fire_call` when a unique visible
    /// predicate-free inherent `ASSOC_FN` matches the prefix type.
    pub(super) fn pack_call_inherent(&mut self, _n: u32, t: u32, callee_n: u32, call_args: &[u32]) -> Option<()> {
        let segs: Vec<u32> = self.b.children(callee_n).filter(|&c| self.b.kind[c as usize] == k::PATH_SEG).collect();
        if segs.len() < 2 || segs[..segs.len() - 1].iter().any(|&s| self.b.fl(s) & k::F_ANGLE != 0) {
            return None;
        }
        let last = *segs.last()?;
        let name = self.b.payload[last as usize];
        let r = self.b.res[callee_n as usize];
        let (prefix_ty, prefix_adt_args): (u32, Option<(u32, Vec<u32>)>) = match res::class(r) {
            res::PRIM => (crate::lower_ty::prim_ty(res::payload(r)), None),
            res::SELF_TY_ALIAS if self.w.kind(res::payload(r)) == dk::IMPL => {
                let st = self.w.ty_of[res::payload(r) as usize];
                if !is_closed(self.tcx, st) {
                    return None;
                }
                let adt_a = if self.tcx.kind(st) == tk::ADT {
                    let e = self.tcx.ent(st);
                    Some((e[1], self.tcx.list(e[2]).to_vec()))
                } else {
                    None
                };
                (st, adt_a)
            }
            res::DEF => {
                let d = res::payload(r);
                if (d as usize) >= self.w.defs.len()
                    || !matches!(self.w.kind(d), dk::STRUCT | dk::ENUM | dk::UNION)
                    || has_const_params(self.f, self.w, d)
                {
                    return None;
                }
                let n_gen = self.w.gen_total[d as usize] as usize;
                let args: Vec<u32> = (0..n_gen).map(|_| self.fresh()).collect();
                let at = self.tcx.adt(d, &args);
                (at, Some((d, args)))
            }
            _ => return None,
        };
        if let Some((adt, _)) = &prefix_adt_args
            && self.f.variants.get(adt).is_some_and(|vs| vs.iter().any(|&v| self.w.defs[v as usize].name == name))
        {
            return None;
        }
        let simp = concorde_ty::solve_cpu::simp_of(self.tcx, prefix_ty);
        let recs = self.f.inherent.get(&simp)?;
        let key = concorde_ty::solve_cpu::world::NS_VALUE | (name & 0x7FFF_FFFF);
        let mut found: Option<(u32, u32, Vec<u32>)> = None;
        for &ri in recs {
            let imp = self.w.impls[ri as usize].def;
            let Some(&item) = self.w.assoc.get(&(imp, key)) else { continue };
            if !field_visible(self.f, self.def, item) {
                continue;
            }
            if found.is_some() || self.w.kind(item) != dk::ASSOC_FN {
                return None;
            }
            let imp_ty = self.w.ty_of[imp as usize];
            let imp_gen = self.w.gen_total[imp as usize] as usize;
            let imp_bind = if imp_gen == 0 && imp_ty == prefix_ty {
                Vec::new()
            } else if let Some((adt, ref pargs)) = prefix_adt_args
                && self.tcx.kind(imp_ty) == tk::ADT
                && self.tcx.ent(imp_ty)[1] == adt
            {
                let iargs = self.tcx.list(self.tcx.ent(imp_ty)[2]);
                if iargs.len() != pargs.len() || iargs.len() != imp_gen {
                    return None;
                }
                let ok = iargs.iter().enumerate().all(|(j, &a)| {
                    a & concorde_ty::consts::CONST_TAG == 0
                        && self.tcx.kind(a) == tk::PARAM
                        && self.tcx.ent(a)[1] as usize == j
                });
                if !ok {
                    return None;
                }
                pargs.clone()
            } else {
                return None;
            };
            found = Some((imp, item, imp_bind));
        }
        let (_imp, item, imp_bind) = found?;
        if self.unstable_here(item) || !no_preds(self.w, item) || has_const_params(self.f, self.w, item) {
            return None;
        }
        let sig = self.w.ty_of[item as usize];
        if !is_sig_clean(self.tcx, sig) || self.tcx.kind(sig) != tk::FN_PTR {
            return None;
        }
        let l = self.tcx.list(self.tcx.ent(sig)[1]).to_vec();
        if l.len() < 2 || l[0] & fnh::VARIADIC != 0 || fnh::splat(l[0]).is_some() || l.len() - 2 != call_args.len() {
            return None;
        }
        let n_gen = self.w.gen_total[item as usize] as usize;
        let own = self.w.gen_own[item as usize] as usize;
        let off = n_gen.saturating_sub(own);
        if imp_bind.len() != off {
            return None;
        }
        let mut fargs: Vec<u32> = Vec::with_capacity(n_gen);
        fargs.extend_from_slice(&imp_bind);
        for _ in off..n_gen {
            fargs.push(self.fresh());
        }
        if self.b.fl(last) & k::F_ANGLE != 0 {
            let given = lower_seg_args(self.f, self.w, self.tcx, self.b, last, true)?;
            if given.len() > own {
                return None;
            }
            for sub in (last + 1)..self.b.end(last) {
                self.allowed_ty_node[sub as usize] = true;
            }
            for (i, gty) in given.into_iter().enumerate() {
                if let Some(gty) = gty {
                    self.pairs.push((fargs[off + i], gty, 0));
                }
            }
        }
        let mut ins = Vec::with_capacity(call_args.len());
        for &x in &l[1..l.len() - 1] {
            let sx = self.tcx.subst(x, &fargs);
            if !is_sig_clean(self.tcx, sx) {
                return None;
            }
            ins.push(sx);
        }
        let out = self.tcx.subst(l[l.len() - 1], &fargs);
        if !is_sig_clean(self.tcx, out) {
            return None;
        }
        self.call_callee_args[callee_n as usize] = Some((item, fargs));
        self.pairs.push((t, out, 0));
        for (&a, inp) in call_args.iter().zip(ins) {
            self.pairs.push((self.v_ty[a as usize], inp, 0));
            self.coercions.push((a, inp, CoerceMode::Exact { allow_ref: can_allow_ref_reborrow(self.b, a) }));
        }
        Some(())
    }
}

/// Known return type of a `rest == 1` non-generic inherent associated-function call for `known::expr_known_ty`.
pub(super) fn known_call_rest1(
    f: &crate::facts::Facts,
    w: &concorde_ty::solve_cpu::World,
    tcx: &mut concorde_ty::solve_cpu::Tcx,
    b: &crate::ast::Body,
    callee_n: u32,
) -> Option<u32> {
    let last = b.children(callee_n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).last()?;
    let name = b.payload[last as usize];
    let r = b.res[callee_n as usize];
    let prefix_ty = match res::class(r) {
        res::PRIM => crate::lower_ty::prim_ty(res::payload(r)),
        res::SELF_TY_ALIAS if w.kind(res::payload(r)) == dk::IMPL => w.ty_of[res::payload(r) as usize],
        res::DEF => {
            let d = res::payload(r);
            if (d as usize) < w.defs.len()
                && matches!(w.kind(d), dk::STRUCT | dk::ENUM | dk::UNION)
                && w.gen_total[d as usize] == 0
            {
                tcx.adt(d, &[])
            } else {
                return None;
            }
        }
        _ => return None,
    };
    if !is_closed(tcx, prefix_ty) {
        return None;
    }
    let simp = concorde_ty::solve_cpu::simp_of(tcx, prefix_ty);
    let recs = f.inherent.get(&simp)?;
    let key = concorde_ty::solve_cpu::world::NS_VALUE | (name & 0x7FFF_FFFF);
    let mut item_found = None;
    for &ri in recs {
        let imp = w.impls[ri as usize].def;
        if let Some(&it) = w.assoc.get(&(imp, key))
            && w.kind(it) == dk::ASSOC_FN
        {
            if item_found.is_some() {
                return None;
            }
            item_found = Some(it);
        }
    }
    let item = item_found?;
    if w.gen_total[item as usize] != 0 {
        return None;
    }
    let sig = w.ty_of[item as usize];
    (tcx.kind(sig) == tk::FN_PTR).then(|| tcx.list(tcx.ent(sig)[1]).last().copied()).flatten()
}
