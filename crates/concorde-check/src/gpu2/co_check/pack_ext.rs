//! Expression/pattern extensions: `E_MATCH`, `E_CAST`, `PAT_*`, and unique inherent no-predicate `E_METHOD` calls.

use super::known::{expr_known_ty, has_angle_seg};
use super::pack::Packer;
use super::ty::{field_visible, has_const_params, lower_simple_ty, no_preds, suffix_ty};
use super::PostCheck;
use crate::ast::{NONE, k, lit};
use crate::cx::is_pat_kind;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{tk, ty};

impl Packer<'_> {
    pub(super) fn pack_pat(&mut self, n: u32, kd: u16, t: u32) -> Option<()> {
        let p = self.b.parent[n as usize];
        if (kd == k::PAT_PATH && p != NONE && p + 1 == n && matches!(self.b.kind[p as usize], k::PAT_STRUCT | k::PAT_TUPLE_STRUCT))
            || (kd == k::PAT_FIELD && p != NONE && self.b.kind[p as usize] == k::PAT_STRUCT)
            || (kd == k::PAT_REST && p != NONE && matches!(self.b.kind[p as usize], k::PAT_TUPLE_STRUCT | k::PAT_STRUCT))
        {
            return Some(());
        }
        if self.b.alias[n as usize] != NONE || self.bm[n as usize] != 0 {
            return None;
        }
        match kd {
            k::PAT_WILD => self.pairs.push((t, self.pexp_var[n as usize], 0)),
            k::PAT_IDENT => {
                if self.b.fl(n) & k::F_PAT_REF != 0 || self.b.children(n).next().is_some() {
                    return None;
                }
                let rr = self.b.res[n as usize];
                if rr != 0 && res::class(rr) == res::DEF {
                    self.pack_pat_def(n, t, res::payload(rr))?;
                } else if rr != 0 && matches!(res::class(rr), res::SELF_TY_ALIAS | res::SELF_CTOR) {
                    return None;
                } else {
                    self.pairs.push((t, self.pexp_var[n as usize], 0));
                }
            }
            k::PAT_LIT => {
                if self.b.children(n).next().is_some() {
                    return None;
                }
                match self.b.lit[n as usize] {
                    lit::INT => {
                        if self.b.suffix[n as usize] != NONE {
                            let sty = suffix_ty(self.f, self.b.suffix[n as usize])?;
                            self.pairs.push((t, sty, 0));
                        }
                    }
                    lit::BOOL => self.pairs.push((t, ty::BOOL, 0)),
                    lit::CHAR => self.pairs.push((t, ty::CHAR, 0)),
                    lit::BYTE => self.pairs.push((t, ty::UINT0, 0)),
                    _ => return None,
                }
                self.pairs.push((t, self.pexp_var[n as usize], 0));
            }
            k::PAT_PATH => {
                if self.b.fl(n) & k::F_QSELF != 0
                    || self.b.rest[n as usize] & 0xFF != 0
                    || has_angle_seg(self.b, n)
                    || res::class(self.b.res[n as usize]) != res::DEF
                {
                    return None;
                }
                self.pack_pat_def(n, t, res::payload(self.b.res[n as usize]))?;
            }
            k::PAT_REF => {
                let kids = self.b.kid_list(n);
                if kids.len() != 1 || !is_pat_kind(self.b.kind[kids[0] as usize]) {
                    return None;
                }
                let rk = if self.b.fl(n) & k::F_PAT_MUT != 0 { tk::REF_MUT } else { tk::REF };
                let rt = self.tcx.mk(rk, self.pexp_var[kids[0] as usize], 0);
                self.pairs.push((self.pexp_var[n as usize], rt, 0));
                self.pairs.push((t, self.pexp_var[n as usize], 0));
                self.bm[kids[0] as usize] = 0;
            }
            k::PAT_TUPLE => {
                let kids = self.b.kid_list(n);
                let mut es = Vec::with_capacity(kids.len());
                for &c in &kids {
                    if !is_pat_kind(self.b.kind[c as usize]) || self.b.kind[c as usize] == k::PAT_REST {
                        return None;
                    }
                    self.bm[c as usize] = 0;
                    es.push(self.pexp_var[c as usize]);
                }
                let tt = self.tcx.tuple(&es);
                self.pairs.push((self.pexp_var[n as usize], tt, 0));
                self.pairs.push((t, self.pexp_var[n as usize], 0));
            }
            k::PAT_TUPLE_STRUCT => self.pack_pat_tuple_struct(n, t)?,
            k::PAT_STRUCT => self.pack_pat_struct(n, t)?,
            _ => return None,
        }
        Some(())
    }

    fn pack_pat_def(&mut self, n: u32, t: u32, d: u32) -> Option<()> {
        if (d as usize) >= self.w.ty_of.len() {
            return None;
        }
        match self.w.kind(d) {
            dk::CONST | dk::STATIC | dk::ASSOC_CONST => self.pack_const_def(d, t)?,
            dk::STRUCT | dk::VARIANT if self.f.ctor.get(d as usize) == Some(&0) => {
                let (_, _, at) = self.fresh_adt(d, true)?;
                self.pairs.push((t, at, 0));
            }
            _ => return None,
        }
        self.pairs.push((t, self.pexp_var[n as usize], 0));
        Some(())
    }

    /// Packs simple scalar/pointer `as` casts (`E_CAST`), matching `Chk::fire_cast` including `U_NEG`/`U_NOT` literal peeling.
    pub(super) fn pack_cast(&mut self, n: u32, t: u32) -> Option<()> {
        let kids = self.b.kid_list(n);
        if kids.len() != 2 {
            return None;
        }
        let target_ty = lower_simple_ty(self.f, self.w, self.tcx, self.b, kids[1])?;
        self.mark_lowered_ty(kids[1]);
        let tk_ = self.tcx.kind(target_ty);
        if !matches!(tk_, tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::PTR_CONST | tk::PTR_MUT)
            || (matches!(tk_, tk::PTR_CONST | tk::PTR_MUT) && self.b.kind[kids[0] as usize] == k::E_REF)
        {
            return None;
        }
        self.pairs.push((t, target_ty, 0));
        let mut x = kids[0];
        loop {
            match self.b.kind[x as usize] {
                k::E_PAREN => x = *self.b.kid_list(x).first()?,
                k::E_UNARY if matches!(self.b.fl(x) & 3, k::U_NEG | k::U_NOT) => x = *self.b.kid_list(x).first()?,
                _ => break,
            }
        }
        if self.b.kind[x as usize] == k::E_LIT && self.b.suffix[x as usize] == NONE {
            match (self.b.lit[x as usize], tk_) {
                (lit::INT, tk::INT | tk::UINT) | (lit::FLOAT, tk::FLOAT) => {
                    self.pairs.push((self.v_ty[x as usize], target_ty, 0));
                }
                (lit::INT, tk::CHAR) => self.pairs.push((self.v_ty[x as usize], ty::UINT0, 0)),
                _ => {}
            }
        }
        self.checks.push(PostCheck::Cast { from_node: kids[0], target: target_ty });
        Some(())
    }

    /// Packs simple `match scrut { pat => arm, ... }` expressions (no arm guards, at least one non-diverging arm).
    pub(super) fn pack_match(&mut self, n: u32, t: u32) -> Option<()> {
        let kids = self.b.kid_list(n);
        if kids.len() < 2 {
            return None;
        }
        let scrut_ty = self.v_ty[kids[0] as usize];
        let scrut_known = expr_known_ty(self.f, self.w, self.tcx, self.b, kids[0], &self.local_ty, 0);
        let mut non_div = 0usize;
        for &a in &kids[1..] {
            if self.b.kind[a as usize] != k::ARM || self.b.fl(a) & k::F_HAS_GUARD != 0 {
                return None;
            }
            let ak = self.b.kid_list(a);
            if ak.len() != 2 || !is_pat_kind(self.b.kind[ak[0] as usize]) {
                return None;
            }
            let (pat, body) = (ak[0], ak[1]);
            if let Some(sk) = scrut_known {
                self.bind_pat_known_checked(pat, sk)?;
            }
            self.pairs.push((self.pexp_var[pat as usize], scrut_ty, 0));
            self.bm[pat as usize] = 0;
            self.pack_branch_arm(body, t, &mut non_div);
        }
        (non_div > 0).then_some(())
    }

    /// True if any trait in scope for this body defines a method named `name` (conservative: bails if block traits exist).
    fn has_in_scope_trait_method(&self, name: u32) -> bool {
        let Some(cands) = self.f.methods_by_name.get(&name).filter(|c| !c.is_empty()) else {
            return false;
        };
        if !self.b.block_traits.is_empty() {
            return true;
        }
        let m = self.f.module_of.get(self.def as usize).copied().unwrap_or(NONE);
        if self.f.scope_traits.get(&m).is_some_and(|st| cands.iter().any(|(tr, _)| st.binary_search(tr).is_ok())) {
            return true;
        }
        let mut d = self.def;
        for _ in 0..4 {
            if d == NONE {
                break;
            }
            if self.f.body_traits.get(&d).is_some_and(|bt| cands.iter().any(|(tr, _)| bt.contains(tr)))
                || (self.w.kind(d) == dk::IMPL && {
                    let tr = self.w.trait_of_impl(d);
                    tr != NONE && cands.iter().any(|&(c, _)| c == tr)
                })
                || ((d as usize) < self.w.pred_first.len()
                    && self.w.preds_of(d).iter().any(|pr| {
                        pr.kind == concorde_ty::consts::pk::TRAIT
                            && !pr.neg
                            && cands.iter().any(|&(tr, _)| tr == pr.b)
                    }))
            {
                return true;
            }
            d = self.w.parent(d);
        }
        false
    }

    pub(super) fn unstable_here(&self, item: u32) -> bool {
        let Some(feat) = self.f.unstable.get(&item) else {
            return false;
        };
        let kr = self.f.krate.get(self.def as usize).copied().unwrap_or(u32::MAX);
        self.f.krate.get(item as usize).copied() != Some(kr)
            && !self.f.crate_features.get(kr as usize).is_some_and(|fs| fs.iter().any(|x| x == feat))
    }

    /// Packs a unique inherent no-predicate method call (`recv.name::<..>(args)`) with exact receiver adjustments.
    pub(super) fn pack_method(&mut self, n: u32, t: u32) -> Option<()> {
        if self.b.fl(n) & crate::prep::deleg_body::F_DELEG_CALL != 0 {
            return None;
        }
        let kids = self.b.kid_list(n);
        if kids.len() < 2 || self.b.kind[kids[1] as usize] != k::PATH_SEG {
            return None;
        }
        let (recv, seg, call_args) = (kids[0], kids[1], &kids[2..]);
        let name = self.b.payload[seg as usize];
        let recv_ty = expr_known_ty(self.f, self.w, self.tcx, self.b, recv, &self.local_ty, 0)?;
        let re = self.tcx.ent(recv_ty);
        let is_base = |k: u32| {
            matches!(
                k,
                tk::ADT | tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::SLICE | tk::STR | tk::PTR_CONST | tk::PTR_MUT
            )
        };
        let (base_ty, recv_kind) = match re[0] {
            k if is_base(k) => (recv_ty, 0u8),
            tk::REF if is_base(self.tcx.kind(re[1])) => (re[1], 1u8),
            tk::REF_MUT if is_base(self.tcx.kind(re[1])) => (re[1], 2u8),
            _ => return None,
        };
        let base_k = self.tcx.kind(base_ty);
        let simp = concorde_ty::solve_cpu::simp_of(self.tcx, base_ty);
        let cands = self.f.inherent_methods.get(&(simp, name))?;
        if cands.len() != 1 {
            return None;
        }
        let item = cands[0].1;
        if !field_visible(self.f, self.def, item)
            || self.unstable_here(item)
            || !no_preds(self.w, item)
            || has_const_params(self.f, self.w, item)
        {
            return None;
        }
        let l = self.extract_fn_sig(item, 3, call_args.len())?;
        let n_gen = self.w.gen_total[item as usize] as usize;
        let own = self.w.gen_own[item as usize] as usize;
        let fargs: Vec<u32> = (0..n_gen).map(|_| self.fresh()).collect();
        self.bind_turbofish(seg, own, n_gen.saturating_sub(own), &fargs)?;
        let ins0 = self.subst_clean(l[1], &fargs)?;
        // 0: [], 1: [Borrow(false)], 2: [Borrow(true)], 3: [Deref], 4: [Deref, Borrow(false)], 5: [Deref, Borrow(true)].
        let (adjusted, adj_kind) = match (recv_kind, self.tcx.kind(ins0)) {
            (0, k) if k == base_k => (base_ty, 0u8),
            (0, tk::REF) => (self.tcx.mk(tk::REF, base_ty, 0), 1u8),
            (0, tk::REF_MUT) => (self.tcx.mk(tk::REF_MUT, base_ty, 0), 2u8),
            (1, tk::REF) => (recv_ty, 4u8),
            (1 | 2, k) if k == base_k => (base_ty, 3u8),
            (2, tk::REF_MUT) => (recv_ty, 5u8),
            (2, tk::REF) => (self.tcx.mk(tk::REF, base_ty, 0), 4u8),
            _ => return None,
        };
        if !matches!((recv_kind, adj_kind), (0, 0) | (1, 4) | (2, 5)) && self.has_in_scope_trait_method(name) {
            return None;
        }
        self.pairs.push((ins0, adjusted, 0));
        let ins_rest = self.subst_slice_clean(&l[2..l.len() - 1], &fargs)?;
        let out = self.subst_clean(l[l.len() - 1], &fargs)?;
        self.pairs.push((t, out, 0));
        self.push_call_args(call_args, &ins_rest);
        self.callees.push((n, item, fargs));
        self.checks.push(PostCheck::MethodRecv { recv, expected_recv: recv_ty, adj_kind });
        Some(())
    }
}
