//! Shared `Packer` call/ADT/branch helpers, ADT destructuring patterns (`PAT_TUPLE_STRUCT`, `PAT_STRUCT`), and
//! `rest == 1` inherent associated-function calls (`Type::assoc_fn(..)`, `Self::assoc_fn(..)`) for `gpu2::co_check`.

use super::known::{
    bind_pat_known, block_diverges_exact, block_has_tail, can_allow_ref_reborrow, fn_ret_of, has_angle_seg,
};
use super::pack::Packer;
use super::ty::{field_visible, has_const_params, is_closed, is_sig_clean, lower_seg_args, no_preds};
use super::CoerceMode;
use crate::ast::{NONE, k};
use crate::cx::is_pat_kind;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{fnh, tk};

impl Packer<'_> {
    pub(super) fn fresh_adt(&mut self, d: u32, check_preds: bool) -> Option<(u32, Vec<u32>, u32)> {
        let adt = if self.w.kind(d) == dk::VARIANT { self.w.parent(d) } else { d };
        if (check_preds && !no_preds(self.w, adt)) || has_const_params(self.f, self.w, adt) {
            return None;
        }
        let args: Vec<u32> = (0..self.w.gen_total[adt as usize] as usize).map(|_| self.fresh()).collect();
        let at = self.tcx.adt(adt, &args);
        Some((adt, args, at))
    }

    pub(super) fn subst_clean(&mut self, raw: u32, args: &[u32]) -> Option<u32> {
        let s = self.tcx.subst(raw, args);
        is_sig_clean(self.tcx, s).then_some(s)
    }

    pub(super) fn subst_slice_clean(&mut self, raw: &[u32], args: &[u32]) -> Option<Vec<u32>> {
        raw.iter().map(|&x| self.subst_clean(x, args)).collect()
    }

    pub(super) fn extract_fn_sig(&self, item: u32, min_len: usize, expected_args: usize) -> Option<Vec<u32>> {
        let sig = self.w.ty_of[item as usize];
        if !is_sig_clean(self.tcx, sig) || self.tcx.kind(sig) != tk::FN_PTR {
            return None;
        }
        let l = self.tcx.list(self.tcx.ent(sig)[1]).to_vec();
        (l.len() >= min_len
            && l[0] & fnh::VARIADIC == 0
            && fnh::splat(l[0]).is_none()
            && l.len() - min_len == expected_args)
            .then_some(l)
    }

    pub(super) fn bind_turbofish(&mut self, seg: u32, own: usize, off: usize, args: &[u32]) -> Option<()> {
        if self.b.fl(seg) & k::F_ANGLE == 0 {
            return Some(());
        }
        let given = lower_seg_args(self.f, self.w, self.tcx, self.b, seg, true)?;
        if given.len() > own {
            return None;
        }
        for sub in (seg + 1)..self.b.end(seg) {
            self.allowed_ty_node[sub as usize] = true;
        }
        for (i, gty) in given.into_iter().enumerate() {
            if let Some(gty) = gty {
                self.pairs.push((args[off + i], gty, 0));
            }
        }
        Some(())
    }

    pub(super) fn push_call_args(&mut self, call_args: &[u32], ins: &[u32]) {
        for (&a, &inp) in call_args.iter().zip(ins) {
            self.pairs.push((self.v_ty[a as usize], inp, 0));
            self.coercions.push((a, inp, CoerceMode::Exact { allow_ref: can_allow_ref_reborrow(self.b, a) }));
        }
    }

    pub(super) fn pack_branch_arm(&mut self, arm: u32, target: u32, non_div: &mut usize) {
        if self.b.kind[arm as usize] == k::E_BLOCK
            && !block_has_tail(self.b, arm)
            && block_diverges_exact(self.b, arm) == Some(true)
        {
            self.div_if_arm[arm as usize] = true;
            self.coercions.push((arm, target, CoerceMode::Exact { allow_ref: false }));
        } else {
            *non_div += 1;
            self.pairs.push((self.v_ty[arm as usize], target, 0));
            self.coercions.push((arm, target, CoerceMode::Trivial));
        }
    }

    pub(super) fn bind_pat_known_checked(&mut self, pat: u32, kt: u32) -> Option<()> {
        if matches!(self.tcx.kind(kt), tk::REF | tk::REF_MUT)
            && matches!(self.b.kind[pat as usize], k::PAT_TUPLE_STRUCT | k::PAT_STRUCT | k::PAT_TUPLE)
        {
            return None;
        }
        bind_pat_known(self.f, self.w, self.b, self.tcx, pat, kt, &mut self.local_ty);
        Some(())
    }

    pub(super) fn pack_const_def(&mut self, d: u32, t: u32) -> Option<()> {
        if self.w.kind(d) == dk::ASSOC_CONST && self.w.kind(self.w.parent(d)) == dk::TRAIT {
            return None;
        }
        let ct = self.w.ty_of[d as usize];
        is_closed(self.tcx, ct).then(|| self.pairs.push((t, ct, 0)))
    }

    /// Resolves a direct `PAT_PATH` child of `PAT_TUPLE_STRUCT` or `PAT_STRUCT` into `(def, fresh_args, adt_ty)`.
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
        let (_, args, at) = self.fresh_adt(d, true)?;
        Some((d, args, at))
    }

    /// Packs `PAT_TUPLE_STRUCT` (`Some(x)`, `Ok(v)`, `Wrapper(a, ..)`), matching `Chk::fire_pat` in move mode (`bm == 0`).
    pub(super) fn pack_pat_tuple_struct(&mut self, n: u32, t: u32) -> Option<()> {
        let kids = self.b.kid_list(n);
        let (d, args, at) = self.pack_pat_ctor_head(n, *kids.first()?)?;
        self.pairs.push((self.pexp_var[n as usize], at, 0));
        self.pairs.push((t, self.pexp_var[n as usize], 0));
        let fields = self.f.fields.get(&d).map_or(&[][..], Vec::as_slice);
        let subs = &kids[1..];
        let mut rest_pos: Option<usize> = None;
        for (i, &c) in subs.iter().enumerate() {
            let ck = self.b.kind[c as usize];
            if !is_pat_kind(ck) || (ck == k::PAT_REST && rest_pos.replace(i).is_some()) {
                return None;
            }
        }
        let n_non_rest = subs.len() - usize::from(rest_pos.is_some());
        if (rest_pos.is_none() && n_non_rest != fields.len()) || n_non_rest > fields.len() {
            return None;
        }
        let rp = rest_pos.unwrap_or(subs.len());
        let after = subs.len().saturating_sub(rp + 1);
        for (i, &c) in subs.iter().enumerate() {
            if Some(i) == rest_pos {
                continue;
            }
            let fi = if i < rp { i } else { fields.len() - after + (i - rp - 1) };
            let ft = self.subst_clean(self.w.ty_of[*fields.get(fi)? as usize], &args)?;
            self.pairs.push((self.pexp_var[c as usize], ft, 0));
            self.bm[c as usize] = 0;
        }
        Some(())
    }

    /// Packs `PAT_STRUCT` (`Foo { a, b: p, .. }`), matching `Chk::fire_pat` in move mode (`bm == 0`).
    pub(super) fn pack_pat_struct(&mut self, n: u32, t: u32) -> Option<()> {
        let kids = self.b.kid_list(n);
        let (d, args, at) = self.pack_pat_ctor_head(n, *kids.first()?)?;
        self.pairs.push((self.pexp_var[n as usize], at, 0));
        self.pairs.push((t, self.pexp_var[n as usize], 0));
        let fields = self.f.fields.get(&d).map_or(&[][..], Vec::as_slice);
        for &c in &kids[1..] {
            match self.b.kind[c as usize] {
                k::PAT_REST => continue,
                k::PAT_FIELD => {}
                _ => return None,
            }
            let fi = self.b.field_pos(c, fields, |fd| self.w.defs[fd as usize].name)?;
            let ft = self.subst_clean(self.w.ty_of[fields[fi] as usize], &args)?;
            if self.b.fl(c) & k::F_SHORTHAND != 0 {
                if self.b.fl(c) & k::F_PAT_REF != 0 || self.b.alias[c as usize] != NONE {
                    return None;
                }
                self.bm[c as usize] = 0;
            } else {
                let sub = *self.b.kid_list(c).first()?;
                if !is_pat_kind(self.b.kind[sub as usize]) {
                    return None;
                }
                self.pairs.push((self.pexp_var[sub as usize], ft, 0));
                self.bm[sub as usize] = 0;
            }
            self.pairs.push((self.v_ty[c as usize], ft, 0));
        }
        Some(())
    }

    /// Packs a `rest == 1` type-relative inherent associated-function call (`u32::from_ne_bytes(..)`, `Self::new(..)`).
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
                let adt_a = (self.tcx.kind(st) == tk::ADT).then(|| {
                    let e = self.tcx.ent(st);
                    (e[1], self.tcx.list(e[2]).to_vec())
                });
                (st, adt_a)
            }
            res::DEF => {
                let d = res::payload(r);
                if (d as usize) >= self.w.defs.len() || !matches!(self.w.kind(d), dk::STRUCT | dk::ENUM | dk::UNION) {
                    return None;
                }
                let (_, args, at) = self.fresh_adt(d, false)?;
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
        let key = concorde_ty::solve_cpu::world::NS_VALUE | (name & 0x7FFF_FFFF);
        let mut found: Option<(u32, Vec<u32>)> = None;
        for &ri in self.f.inherent.get(&simp)? {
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
                let ok = iargs.len() == pargs.len()
                    && iargs.len() == imp_gen
                    && iargs.iter().enumerate().all(|(j, &a)| {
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
            found = Some((item, imp_bind));
        }
        let (item, imp_bind) = found?;
        if self.unstable_here(item) || !no_preds(self.w, item) || has_const_params(self.f, self.w, item) {
            return None;
        }
        let l = self.extract_fn_sig(item, 2, call_args.len())?;
        let n_gen = self.w.gen_total[item as usize] as usize;
        let own = self.w.gen_own[item as usize] as usize;
        let off = n_gen.saturating_sub(own);
        if imp_bind.len() != off {
            return None;
        }
        let mut fargs = Vec::with_capacity(n_gen);
        fargs.extend_from_slice(&imp_bind);
        fargs.extend((off..n_gen).map(|_| self.fresh()));
        self.bind_turbofish(last, own, off, &fargs)?;
        let ins = self.subst_slice_clean(&l[1..l.len() - 1], &fargs)?;
        let out = self.subst_clean(l[l.len() - 1], &fargs)?;
        self.call_callee_args[callee_n as usize] = Some((item, fargs));
        self.pairs.push((t, out, 0));
        self.push_call_args(call_args, &ins);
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
    let key = concorde_ty::solve_cpu::world::NS_VALUE | (name & 0x7FFF_FFFF);
    let mut item_found = None;
    for &ri in f.inherent.get(&simp)? {
        let imp = w.impls[ri as usize].def;
        if let Some(&it) = w.assoc.get(&(imp, key))
            && w.kind(it) == dk::ASSOC_FN
        {
            if item_found.replace(it).is_some() {
                return None;
            }
        }
    }
    let item = item_found?;
    (w.gen_total[item as usize] == 0).then(|| fn_ret_of(tcx, w.ty_of[item as usize])).flatten()
}
