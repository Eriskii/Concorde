//! Complex expression packers (`E_BLOCK`, `STMT_LET`, `E_PATH`, `E_STRUCT`, `E_IF`, `E_CALL`) for `gpu2::co_check`.

use super::known::{
    bind_pat_known, block_diverges_exact, block_has_tail, can_allow_ref_reborrow, expr_known_ty, has_angle_seg,
    stmt_expr_of,
};
use super::pack::Packer;
use super::ty::{field_visible, has_const_params, is_closed, lower_simple_ty, no_preds};
use super::{CoerceMode, PostCheck};
use crate::ast::{NONE, k};
use crate::cx::is_pat_kind;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{tk, ty};

impl Packer<'_> {
    pub(super) fn pack_block(&mut self, n: u32, t: u32) -> Option<()> {
        if self.b.fl(n) & (k::F_TRY | k::F_CONST | k::F_BLOCK_LABEL) != 0
            || crate::coroutine::is_closure_like(self.b, n)
        {
            return None;
        }
        let mut stmts = Vec::new();
        for c in self.b.children(n) {
            let ck = self.b.kind[c as usize];
            if matches!(ck, k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI) {
                stmts.push(c);
            } else if !matches!(ck, k::ATTR | k::DELIM | k::LIFETIME) {
                return None;
            }
        }
        let tail = stmts.last().copied().filter(|&c| self.b.kind[c as usize] == k::STMT_EXPR);
        if !self.tail_coerce[n as usize] && tail.is_some() {
            let p = self.b.parent[n as usize];
            if p != NONE && !matches!(self.b.kind[p as usize], k::STMT_SEMI | k::STMT_EXPR | k::STMT_LET) {
                self.tail_coerce[n as usize] = true;
            }
        }
        if let Some(s) = tail {
            let &e = self.b.kid_list(s).first()?;
            let ek = self.b.kind[e as usize];
            if matches!(ek, k::E_RETURN | k::E_BREAK | k::E_CONTINUE)
                || (ek == k::E_BLOCK && !block_has_tail(self.b, e) && block_diverges_exact(self.b, e) != Some(false))
            {
                return None;
            }
            self.pairs.push((t, self.v_ty[e as usize], 0));
            if self.tail_coerce[n as usize] {
                if ek == k::E_BLOCK && block_has_tail(self.b, e) {
                    self.tail_coerce[e as usize] = true;
                } else if ek == k::E_IF && self.b.fl(e) & k::F_HAS_ELSE == 0 {
                    self.coercions.push((e, t, CoerceMode::Trivial));
                } else if !matches!(ek, k::E_IF | k::E_MATCH) {
                    self.coercions.push((e, t, CoerceMode::Exact { allow_ref: can_allow_ref_reborrow(self.b, e) }));
                }
            }
        } else if block_diverges_exact(self.b, n)? {
            let p = self.b.parent[n as usize];
            if n == self.root_block
                || self.div_if_arm[n as usize]
                || (p != NONE && matches!(self.b.kind[p as usize], k::E_LOOP | k::E_WHILE))
            {
                self.pairs.push((t, ty::NEVER, 0));
            } else {
                return None;
            }
        } else {
            self.pairs.push((t, ty::UNIT, 0));
            for &s in &stmts {
                if let Some(e) = stmt_expr_of(self.b, s) {
                    self.checks.push(PostCheck::NonNever { expr: e });
                }
            }
        }
        for &s in &stmts {
            if self.b.kind[s as usize] == k::STMT_EXPR && Some(s) != tail {
                let &e = self.b.kid_list(s).first()?;
                self.pairs.push((self.v_ty[e as usize], ty::UNIT, 0));
                self.coercions.push((e, ty::UNIT, CoerceMode::Trivial));
            }
        }
        Some(())
    }

    pub(super) fn pack_let(&mut self, n: u32) -> Option<()> {
        let kids = self.b.kid_list(n);
        let pi = kids.iter().position(|&c| is_pat_kind(self.b.kind[c as usize]))?;
        let pat = kids[pi];
        self.bm[pat as usize] = 0;
        let mut i = pi + 1;
        let ann = (self.b.fl(n) & k::F_HAS_TY != 0).then(|| { i += 1; kids.get(i - 1).copied() }).flatten();
        if self.b.fl(n) & k::F_HAS_TY != 0 && ann.is_none() {
            return None;
        }
        let init = (self.b.fl(n) & k::F_LET_INIT != 0).then(|| { i += 1; kids.get(i - 1).copied() }).flatten();
        if (self.b.fl(n) & k::F_LET_INIT != 0 && init.is_none()) || kids.len() != i {
            return None;
        }
        if let Some(a) = ann {
            let at = lower_simple_ty(self.f, self.w, self.tcx, self.b, a)?;
            self.mark_lowered_ty(a);
            bind_pat_known(self.f, self.w, self.b, self.tcx, pat, at, &mut self.local_ty);
            self.pairs.push((self.pexp_var[pat as usize], at, 0));
            if let Some(e) = init {
                self.pairs.push((self.v_ty[e as usize], at, 0));
                self.coercions.push((e, at, CoerceMode::Exact { allow_ref: can_allow_ref_reborrow(self.b, e) }));
            }
        } else if let Some(e) = init {
            if let Some(kt) = expr_known_ty(self.f, self.w, self.tcx, self.b, e, &self.local_ty, 0) {
                self.bind_pat_known_checked(pat, kt)?;
            }
            self.pairs.push((self.pexp_var[pat as usize], self.v_ty[e as usize], 0));
        }
        Some(())
    }

    pub(super) fn pack_path(&mut self, n: u32, t: u32) -> Option<()> {
        let p = self.b.parent[n as usize];
        if p != NONE && self.b.kind[p as usize] == k::E_STRUCT && self.b.first_of(p, k::E_PATH) == Some(n) {
            return Some(());
        }
        if let Some((d, args)) = self.call_callee_args[n as usize].take() {
            let lid = self.tcx.intern_list(&args);
            let ft = self.tcx.mk(tk::FN_DEF, d, lid);
            self.pairs.push((t, ft, 0));
            self.callees.push((n, d, args));
            return Some(());
        }
        if self.b.fl(n) & k::F_QSELF != 0 || self.b.rest[n as usize] & 0xFF != 0 {
            return None;
        }
        let r = self.b.res[n as usize];
        match res::class(r) {
            res::LOCAL => {
                let l = res::payload(r) as usize;
                (l < self.b.len()).then(|| self.pairs.push((t, self.v_ty[l], 0)))
            }
            res::DEF => {
                let d = res::payload(r);
                if (d as usize) >= self.w.ty_of.len() {
                    return None;
                }
                match self.w.kind(d) {
                    dk::CONST | dk::STATIC | dk::ASSOC_CONST => self.pack_const_def(d, t),
                    dk::CONST_PARAM => {
                        let &ct = self.f.const_param_ty.get(&d)?;
                        is_closed(self.tcx, ct).then(|| self.pairs.push((t, ct, 0)))
                    }
                    dk::FN | dk::ASSOC_FN => {
                        if self.b.fl(n) & crate::prep::deleg_body::F_DELEG_CALLEE != 0
                            || self.w.gen_total[d as usize] != 0
                            || has_angle_seg(self.b, n)
                            || !no_preds(self.w, d)
                        {
                            return None;
                        }
                        let l = self.tcx.intern_list(&[]);
                        let ft = self.tcx.mk(tk::FN_DEF, d, l);
                        self.pairs.push((t, ft, 0));
                        self.callees.push((n, d, vec![]));
                        Some(())
                    }
                    dk::STRUCT | dk::VARIANT => {
                        if has_angle_seg(self.b, n) {
                            return None;
                        }
                        let (_, args, at) = self.fresh_adt(d, true)?;
                        match self.f.ctor.get(d as usize).copied().unwrap_or(2) {
                            0 => {
                                self.pairs.push((t, at, 0));
                                Some(())
                            }
                            1 => {
                                let l = self.tcx.intern_list(&args);
                                let ft = self.tcx.mk(tk::FN_DEF, d, l);
                                self.pairs.push((t, ft, 0));
                                self.callees.push((n, d, args));
                                Some(())
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn pack_struct(&mut self, n: u32, t: u32) -> Option<()> {
        let pn = self.b.children(n).find(|&c| self.b.kind[c as usize] == k::E_PATH)?;
        if self.b.fl(pn) & k::F_QSELF != 0 || self.b.rest[pn as usize] & 0xFF != 0 {
            return None;
        }
        let r = self.b.res[pn as usize];
        let (sd, at, args) = match res::class(r) {
            res::SELF_TY_ALIAS if self.w.kind(res::payload(r)) == dk::IMPL => {
                let st = self.w.ty_of[res::payload(r) as usize];
                if !is_closed(self.tcx, st) || self.tcx.kind(st) != tk::ADT {
                    return None;
                }
                let e = self.tcx.ent(st);
                (e[1], st, self.tcx.list(e[2]).to_vec())
            }
            res::DEF => {
                let d = res::payload(r);
                if (d as usize) >= self.w.defs.len()
                    || !matches!(self.w.kind(d), dk::STRUCT | dk::VARIANT | dk::UNION)
                    || has_angle_seg(self.b, pn)
                {
                    return None;
                }
                let (_, args, at) = self.fresh_adt(d, true)?;
                (d, at, args)
            }
            _ => return None,
        };
        self.pairs.push((t, at, 0));
        let fields = self.f.fields.get(&sd)?;
        let base_expr = (self.b.fl(n) & k::F_HAS_BASE != 0).then(|| self.b.kid_list(n).last().copied()).flatten();
        for c in self.b.children(n) {
            if Some(c) == base_expr {
                self.pairs.push((self.v_ty[c as usize], at, 0));
                continue;
            }
            match self.b.kind[c as usize] {
                k::E_FIELD_INIT => {
                    let fi = self.b.field_pos(c, fields, |fd| self.w.defs[fd as usize].name)?;
                    let fd = fields[fi];
                    if !field_visible(self.f, self.def, fd) {
                        return None;
                    }
                    let ft = self.subst_clean(self.w.ty_of[fd as usize], &args)?;
                    self.pairs.push((self.v_ty[c as usize], ft, 0));
                    if self.b.fl(c) & k::F_FI_SHORTHAND != 0 {
                        let cr = self.b.res[c as usize];
                        let l = (res::class(cr) == res::LOCAL).then_some(res::payload(cr) as usize)?;
                        if l >= self.b.len() {
                            return None;
                        }
                        self.pairs.push((self.v_ty[l], ft, 0));
                        self.coercions.push((c, ft, CoerceMode::Exact { allow_ref: false }));
                    } else {
                        let v = *self.b.kid_list(c).first()?;
                        self.pairs.push((self.v_ty[v as usize], ft, 0));
                        self.coercions.push((v, ft, CoerceMode::Exact { allow_ref: can_allow_ref_reborrow(self.b, v) }));
                    }
                }
                k::E_PATH | k::ATTR => {}
                _ => return None,
            }
        }
        Some(())
    }

    pub(super) fn pack_if(&mut self, n: u32, t: u32) -> Option<()> {
        let cs = self.b.kid_list(n);
        let has_else = self.b.fl(n) & k::F_HAS_ELSE != 0;
        if cs.len() < 2 + has_else as usize || (cs.len() - has_else as usize) % 2 != 0 {
            return None;
        }
        let arm_target = if has_else { t } else { ty::UNIT };
        let mut non_div = 0usize;
        for i in 0..(cs.len() - has_else as usize) / 2 {
            self.pairs.push((self.v_ty[cs[2 * i] as usize], ty::BOOL, 0));
            self.pack_branch_arm(cs[2 * i + 1], arm_target, &mut non_div);
        }
        if has_else {
            self.pack_branch_arm(*cs.last().unwrap(), t, &mut non_div);
            (non_div > 0).then_some(())
        } else {
            self.pairs.push((t, ty::UNIT, 0));
            Some(())
        }
    }

    pub(super) fn pack_call(&mut self, n: u32, t: u32) -> Option<()> {
        if self.b.fl(n) & crate::prep::deleg_body::F_DELEG_CALL != 0 {
            return None;
        }
        let kids = self.b.kid_list(n);
        let (&callee_n, call_args) = kids.split_first()?;
        if self.b.kind[callee_n as usize] != k::E_PATH
            || self.b.fl(callee_n) & (k::F_QSELF | crate::prep::deleg_body::F_DELEG_CALLEE) != 0
        {
            return None;
        }
        let rest = self.b.rest[callee_n as usize] & 0xFF;
        if rest == 1 {
            return self.pack_call_inherent(n, t, callee_n, call_args);
        }
        if rest != 0 || res::class(self.b.res[callee_n as usize]) != res::DEF {
            return None;
        }
        let d = res::payload(self.b.res[callee_n as usize]);
        if (d as usize) >= self.w.ty_of.len() {
            return None;
        }
        let segs: Vec<u32> = self.b.children(callee_n).filter(|&c| self.b.kind[c as usize] == k::PATH_SEG).collect();
        let (gen_args, ins, out) = match self.w.kind(d) {
            dk::FN | dk::ASSOC_FN => {
                if !no_preds(self.w, d)
                    || has_const_params(self.f, self.w, d)
                    || (segs.len() > 1 && segs[..segs.len() - 1].iter().any(|&s| self.b.fl(s) & k::F_ANGLE != 0))
                {
                    return None;
                }
                let n_gen = self.w.gen_total[d as usize] as usize;
                let own = self.w.gen_own[d as usize] as usize;
                let args: Vec<u32> = (0..n_gen).map(|_| self.fresh()).collect();
                if let Some(&last) = segs.last() {
                    self.bind_turbofish(last, own, n_gen.saturating_sub(own), &args)?;
                }
                let l = self.extract_fn_sig(d, 2, call_args.len())?;
                let ins = self.subst_slice_clean(&l[1..l.len() - 1], &args)?;
                let out = self.subst_clean(l[l.len() - 1], &args)?;
                (args, ins, out)
            }
            dk::STRUCT | dk::VARIANT if self.f.ctor.get(d as usize) == Some(&1) => {
                if has_angle_seg(self.b, callee_n) {
                    return None;
                }
                let (_, args, out) = self.fresh_adt(d, true)?;
                let fields = self.f.fields.get(&d).cloned().unwrap_or_default();
                if fields.len() != call_args.len() {
                    return None;
                }
                let raw_tys: Vec<u32> = fields.iter().map(|&fd| self.w.ty_of[fd as usize]).collect();
                let ins = self.subst_slice_clean(&raw_tys, &args)?;
                (args, ins, out)
            }
            _ => return None,
        };
        self.call_callee_args[callee_n as usize] = Some((d, gen_args));
        self.pairs.push((t, out, 0));
        self.push_call_args(call_args, &ins);
        Some(())
    }
}
