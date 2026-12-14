//! Complex expression packers (`E_BLOCK`, `STMT_LET`, `E_PATH`, `E_STRUCT`, `E_IF`, `E_CALL`, `E_CAST`) for
//! `gpu2::co_check`.

use super::known::{
    bind_pat_known, block_diverges_exact, block_has_tail, can_allow_ref_reborrow, expr_known_ty, has_angle_seg,
    stmt_expr_of,
};
use super::pack::Packer;
use super::ty::{field_visible, has_const_params, is_closed, is_sig_clean, lower_seg_args, lower_simple_ty, no_preds};
use super::{CoerceMode, PostCheck};
use crate::ast::{NONE, k, lit};
use crate::cx::is_pat_kind;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{fnh, tk, ty};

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
            self.pairs.push((t, self.v_ty[e as usize], 0));
            if self.tail_coerce[n as usize] {
                if self.b.kind[e as usize] == k::E_BLOCK {
                    self.tail_coerce[e as usize] = true;
                } else if !matches!(self.b.kind[e as usize], k::E_IF | k::E_MATCH) {
                    self.coercions.push((e, t, CoerceMode::Exact { allow_ref: can_allow_ref_reborrow(self.b, e) }));
                }
            }
        } else if block_diverges_exact(self.b, n)? {
            let p = self.b.parent[n as usize];
            if n == self.root_block {
                // Already unified with closed `ret`: matches `Chk::fire_block` early return.
            } else if self.div_if_arm[n as usize]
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
        let ann = if self.b.fl(n) & k::F_HAS_TY != 0 {
            let a = *kids.get(i)?;
            i += 1;
            Some(a)
        } else {
            None
        };
        let init = if self.b.fl(n) & k::F_LET_INIT != 0 {
            let e = *kids.get(i)?;
            i += 1;
            Some(e)
        } else {
            None
        };
        if kids.len() != i {
            return None;
        }
        match (ann, init) {
            (Some(a), Some(e)) => {
                let at = lower_simple_ty(self.f, self.w, self.tcx, self.b, a)?;
                self.mark_lowered_ty(a);
                bind_pat_known(self.b, self.tcx, pat, at, &mut self.local_ty);
                self.pairs.push((self.pexp_var[pat as usize], at, 0));
                self.pairs.push((self.v_ty[e as usize], at, 0));
                self.coercions.push((e, at, CoerceMode::Exact { allow_ref: can_allow_ref_reborrow(self.b, e) }));
            }
            (Some(a), None) => {
                let at = lower_simple_ty(self.f, self.w, self.tcx, self.b, a)?;
                self.mark_lowered_ty(a);
                bind_pat_known(self.b, self.tcx, pat, at, &mut self.local_ty);
                self.pairs.push((self.pexp_var[pat as usize], at, 0));
            }
            (None, Some(e)) => {
                if let Some(kt) = expr_known_ty(self.f, self.w, self.tcx, self.b, e, &self.local_ty, 0) {
                    bind_pat_known(self.b, self.tcx, pat, kt, &mut self.local_ty);
                }
                self.pairs.push((self.pexp_var[pat as usize], self.v_ty[e as usize], 0));
            }
            (None, None) => {}
        }
        Some(())
    }

    pub(super) fn pack_path(&mut self, n: u32, t: u32) -> Option<()> {
        let p = self.b.parent[n as usize];
        if p != NONE && self.b.kind[p as usize] == k::E_STRUCT {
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
                if l >= self.b.len() {
                    return None;
                }
                self.pairs.push((t, self.v_ty[l], 0));
            }
            res::DEF => {
                let d = res::payload(r);
                if (d as usize) >= self.w.ty_of.len() {
                    return None;
                }
                match self.w.kind(d) {
                    dk::CONST | dk::STATIC => {
                        let ct = self.w.ty_of[d as usize];
                        if !is_closed(self.tcx, ct) {
                            return None;
                        }
                        self.pairs.push((t, ct, 0));
                    }
                    dk::ASSOC_CONST => {
                        if self.w.kind(self.w.parent(d)) == dk::TRAIT {
                            return None;
                        }
                        let ct = self.w.ty_of[d as usize];
                        if !is_closed(self.tcx, ct) {
                            return None;
                        }
                        self.pairs.push((t, ct, 0));
                    }
                    dk::CONST_PARAM => {
                        let &ct = self.f.const_param_ty.get(&d)?;
                        if !is_closed(self.tcx, ct) {
                            return None;
                        }
                        self.pairs.push((t, ct, 0));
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
                    }
                    dk::STRUCT | dk::VARIANT => {
                        let adt = if self.w.kind(d) == dk::VARIANT { self.w.parent(d) } else { d };
                        if !no_preds(self.w, adt)
                            || has_const_params(self.f, self.w, adt)
                            || has_angle_seg(self.b, n)
                        {
                            return None;
                        }
                        let n_gen = self.w.gen_total[adt as usize] as usize;
                        let args: Vec<u32> = (0..n_gen).map(|_| self.fresh()).collect();
                        match self.f.ctor.get(d as usize).copied().unwrap_or(2) {
                            0 => {
                                let at = self.tcx.adt(adt, &args);
                                self.pairs.push((t, at, 0));
                            }
                            1 => {
                                let l = self.tcx.intern_list(&args);
                                let ft = self.tcx.mk(tk::FN_DEF, d, l);
                                self.pairs.push((t, ft, 0));
                                self.callees.push((n, d, args));
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
        Some(())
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
                {
                    return None;
                }
                let adt = if self.w.kind(d) == dk::VARIANT { self.w.parent(d) } else { d };
                if !no_preds(self.w, adt) || has_const_params(self.f, self.w, adt) || has_angle_seg(self.b, pn) {
                    return None;
                }
                let n_gen = self.w.gen_total[adt as usize] as usize;
                let args: Vec<u32> = (0..n_gen).map(|_| self.fresh()).collect();
                let at = self.tcx.adt(adt, &args);
                (d, at, args)
            }
            _ => return None,
        };
        self.pairs.push((t, at, 0));
        let fields = self.f.fields.get(&sd)?;
        let base_expr = if self.b.fl(n) & k::F_HAS_BASE != 0 { self.b.kid_list(n).last().copied() } else { None };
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
                    let ft = self.tcx.subst(self.w.ty_of[fd as usize], &args);
                    if !is_sig_clean(self.tcx, ft) {
                        return None;
                    }
                    self.pairs.push((self.v_ty[c as usize], ft, 0));
                    if self.b.fl(c) & k::F_FI_SHORTHAND != 0 {
                        let cr = self.b.res[c as usize];
                        if res::class(cr) != res::LOCAL {
                            return None;
                        }
                        let l = res::payload(cr) as usize;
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
        let npairs = (cs.len() - has_else as usize) / 2;
        let arm_target = if has_else { t } else { ty::UNIT };
        let mut non_div = 0usize;
        for i in 0..npairs {
            let (cond, arm) = (cs[2 * i], cs[2 * i + 1]);
            if self.b.kind[cond as usize] == k::E_LET {
                return None;
            }
            self.pairs.push((self.v_ty[cond as usize], ty::BOOL, 0));
            if self.b.kind[arm as usize] == k::E_BLOCK
                && !block_has_tail(self.b, arm)
                && block_diverges_exact(self.b, arm) == Some(true)
            {
                self.div_if_arm[arm as usize] = true;
                self.coercions.push((arm, arm_target, CoerceMode::Exact { allow_ref: false }));
            } else {
                non_div += 1;
                self.pairs.push((self.v_ty[arm as usize], arm_target, 0));
                self.coercions.push((arm, arm_target, CoerceMode::Trivial));
            }
        }
        if has_else {
            let el = *cs.last().unwrap();
            if self.b.kind[el as usize] == k::E_BLOCK
                && !block_has_tail(self.b, el)
                && block_diverges_exact(self.b, el) == Some(true)
            {
                self.div_if_arm[el as usize] = true;
                self.coercions.push((el, t, CoerceMode::Exact { allow_ref: false }));
            } else {
                non_div += 1;
                self.pairs.push((self.v_ty[el as usize], t, 0));
                self.coercions.push((el, t, CoerceMode::Trivial));
            }
            if non_div == 0 {
                return None;
            }
        } else {
            self.pairs.push((t, ty::UNIT, 0));
        }
        Some(())
    }

    pub(super) fn pack_cast(&mut self, n: u32, t: u32) -> Option<()> {
        let kids = self.b.kid_list(n);
        if kids.len() != 2 {
            return None;
        }
        let target_ty = lower_simple_ty(self.f, self.w, self.tcx, self.b, kids[1])?;
        self.mark_lowered_ty(kids[1]);
        let tk_ = self.tcx.kind(target_ty);
        if !matches!(tk_, tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::PTR_CONST | tk::PTR_MUT) {
            return None;
        }
        if matches!(tk_, tk::PTR_CONST | tk::PTR_MUT) && self.b.kind[kids[0] as usize] == k::E_REF {
            return None;
        }
        self.pairs.push((t, target_ty, 0));
        let mut x = kids[0];
        loop {
            match self.b.kind[x as usize] {
                k::E_PAREN => x = *self.b.kid_list(x).first()?,
                k::E_UNARY if self.b.fl(x) & 3 == k::U_NEG => x = *self.b.kid_list(x).first()?,
                _ => break,
            }
        }
        if self.b.kind[x as usize] == k::E_LIT && self.b.suffix[x as usize] == NONE {
            match (self.b.lit[x as usize], tk_) {
                (lit::INT, tk::INT | tk::UINT) => self.pairs.push((self.v_ty[x as usize], target_ty, 0)),
                (lit::FLOAT, tk::FLOAT) => self.pairs.push((self.v_ty[x as usize], target_ty, 0)),
                (lit::INT, tk::CHAR) => self.pairs.push((self.v_ty[x as usize], ty::UINT0, 0)),
                _ => {}
            }
        }
        self.checks.push(PostCheck::Cast { from_node: kids[0], target: target_ty });
        Some(())
    }

    pub(super) fn pack_call(&mut self, n: u32, t: u32) -> Option<()> {
        if self.b.fl(n) & crate::prep::deleg_body::F_DELEG_CALL != 0 {
            return None;
        }
        let kids = self.b.kid_list(n);
        if kids.is_empty() {
            return None;
        }
        let (callee_n, call_args) = (kids[0], &kids[1..]);
        if self.b.kind[callee_n as usize] != k::E_PATH
            || self.b.fl(callee_n) & (k::F_QSELF | crate::prep::deleg_body::F_DELEG_CALLEE) != 0
            || self.b.rest[callee_n as usize] & 0xFF != 0
            || res::class(self.b.res[callee_n as usize]) != res::DEF
        {
            return None;
        }
        let d = res::payload(self.b.res[callee_n as usize]);
        if (d as usize) >= self.w.ty_of.len() {
            return None;
        }
        let segs: Vec<u32> = self.b.children(callee_n).filter(|&c| self.b.kind[c as usize] == k::PATH_SEG).collect();
        let (gen_args, ins, out) = match self.w.kind(d) {
            dk::FN | dk::ASSOC_FN => {
                if !no_preds(self.w, d) || has_const_params(self.f, self.w, d) {
                    return None;
                }
                if segs.len() > 1 && segs[..segs.len() - 1].iter().any(|&s| self.b.fl(s) & k::F_ANGLE != 0) {
                    return None;
                }
                let n_gen = self.w.gen_total[d as usize] as usize;
                let own = self.w.gen_own[d as usize] as usize;
                let off = n_gen.saturating_sub(own);
                let args: Vec<u32> = (0..n_gen).map(|_| self.fresh()).collect();
                if let Some(&last) = segs.last()
                    && self.b.fl(last) & k::F_ANGLE != 0
                {
                    let given = lower_seg_args(self.f, self.w, self.tcx, self.b, last, true)?;
                    if given.len() > own {
                        return None;
                    }
                    for sub in (last + 1)..self.b.end(last) {
                        self.allowed_ty_node[sub as usize] = true;
                    }
                    for (i, gty) in given.into_iter().enumerate() {
                        if let Some(gty) = gty {
                            self.pairs.push((args[off + i], gty, 0));
                        }
                    }
                }
                let sig = self.w.ty_of[d as usize];
                if !is_sig_clean(self.tcx, sig) || self.tcx.kind(sig) != tk::FN_PTR {
                    return None;
                }
                let l = self.tcx.list(self.tcx.ent(sig)[1]).to_vec();
                if l.len() < 2 || l[0] & fnh::VARIADIC != 0 || fnh::splat(l[0]).is_some() {
                    return None;
                }
                let raw_ins = &l[1..l.len() - 1];
                if raw_ins.len() != call_args.len() {
                    return None;
                }
                let mut ins = Vec::with_capacity(raw_ins.len());
                for &x in raw_ins {
                    let sx = self.tcx.subst(x, &args);
                    if !is_sig_clean(self.tcx, sx) {
                        return None;
                    }
                    ins.push(sx);
                }
                let out = self.tcx.subst(l[l.len() - 1], &args);
                if !is_sig_clean(self.tcx, out) {
                    return None;
                }
                (args, ins, out)
            }
            dk::STRUCT | dk::VARIANT if self.f.ctor.get(d as usize) == Some(&1) => {
                let adt = if self.w.kind(d) == dk::VARIANT { self.w.parent(d) } else { d };
                if !no_preds(self.w, adt)
                    || has_const_params(self.f, self.w, adt)
                    || has_angle_seg(self.b, callee_n)
                {
                    return None;
                }
                let n_gen = self.w.gen_total[adt as usize] as usize;
                let args: Vec<u32> = (0..n_gen).map(|_| self.fresh()).collect();
                let fields = self.f.fields.get(&d).cloned().unwrap_or_default();
                if fields.len() != call_args.len() {
                    return None;
                }
                let mut ins = Vec::with_capacity(fields.len());
                for fd in fields {
                    let sx = self.tcx.subst(self.w.ty_of[fd as usize], &args);
                    if !is_sig_clean(self.tcx, sx) {
                        return None;
                    }
                    ins.push(sx);
                }
                let out = self.tcx.adt(adt, &args);
                (args, ins, out)
            }
            _ => return None,
        };
        self.call_callee_args[callee_n as usize] = Some((d, gen_args));
        self.pairs.push((t, out, 0));
        for (&a, inp) in call_args.iter().zip(ins) {
            self.pairs.push((self.v_ty[a as usize], inp, 0));
            self.coercions.push((a, inp, CoerceMode::Exact { allow_ref: can_allow_ref_reborrow(self.b, a) }));
        }
        Some(())
    }
}
