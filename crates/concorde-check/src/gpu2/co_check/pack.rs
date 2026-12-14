//! Eligibility classification and flat-column equation packing driver for `gpu2::co_check`.

use super::known::{
    bind_pat_known, block_has_tail, can_allow_ref_reborrow, expr_known_ty, lookup_field, mark_sig_ty_subtree,
    resolve_jump_targets,
};
use super::ty::{const_usize, is_closed, lit_len, suffix_ty};
use super::{CoerceMode, MAX_BODY_NODES, PackedBody, PostCheck};
use crate::ast::{Body, NONE, k, lit};
use crate::cx::is_pat_kind;
use crate::facts::Facts;
use crate::gpu::punify_metal::PIn;
use crate::infer::{CLASS_ANY, CLASS_FLOAT, CLASS_INT};
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{UNSET, fnh, tk, ty};
use concorde_ty::solve_cpu::{Tcx, World};

pub(super) struct Packer<'a> {
    pub f: &'a Facts,
    pub w: &'a World,
    pub tcx: &'a mut Tcx,
    pub b: &'a Body,
    pub def: u32,
    pub ret: u32,
    pub root_block: u32,
    pub target: Vec<u32>,
    pub has_break: Vec<bool>,
    pub ivar: Vec<u32>,
    pub class: Vec<u8>,
    pub v_ty: Vec<u32>,
    pub pexp_var: Vec<u32>,
    pub bm: Vec<u8>,
    pub tail_coerce: Vec<bool>,
    pub div_if_arm: Vec<bool>,
    pub local_ty: Vec<u32>,
    pub allowed_ty_node: Vec<bool>,
    pub call_callee_args: Vec<Option<(u32, Vec<u32>)>>,
    pub pairs: Vec<(u32, u32, u32)>,
    pub callees: Vec<(u32, u32, Vec<u32>)>,
    pub coercions: Vec<(u32, u32, CoerceMode)>,
    pub checks: Vec<PostCheck>,
}

impl Packer<'_> {
    #[inline]
    pub(super) fn fresh(&mut self) -> u32 {
        let v = self.ivar.len() as u32;
        self.ivar.push(UNSET);
        self.class.push(CLASS_ANY);
        self.tcx.infer(v, 0)
    }

    pub(super) fn mark_lowered_ty(&mut self, root: u32) {
        for sub in root..self.b.end(root) {
            self.allowed_ty_node[sub as usize] = true;
        }
    }

    fn pack_pat(&mut self, n: u32, kd: u16, t: u32) -> Option<()> {
        if self.b.alias[n as usize] != NONE || self.bm[n as usize] != 0 {
            return None;
        }
        match kd {
            k::PAT_WILD => self.pairs.push((t, self.pexp_var[n as usize], 0)),
            k::PAT_IDENT => {
                let rr = self.b.res[n as usize];
                if (rr != 0 && res::class(rr) == res::DEF)
                    || self.b.fl(n) & k::F_PAT_REF != 0
                    || self.b.children(n).next().is_some()
                {
                    return None;
                }
                self.pairs.push((t, self.pexp_var[n as usize], 0));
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
            _ => return None,
        }
        Some(())
    }

    fn pack_node(&mut self, n: u32) -> Option<()> {
        let kd = self.b.kind[n as usize];
        let t = self.v_ty[n as usize];
        if is_pat_kind(kd) {
            return self.pack_pat(n, kd, t);
        }
        match kd {
            k::E_LIT => {
                let suf = self.b.suffix[n as usize];
                match self.b.lit[n as usize] {
                    lit::INT | lit::FLOAT => {
                        if suf != NONE {
                            let sty = suffix_ty(self.f, suf)?;
                            self.pairs.push((t, sty, 0));
                        }
                    }
                    lit::BOOL => self.pairs.push((t, ty::BOOL, 0)),
                    lit::CHAR => self.pairs.push((t, ty::CHAR, 0)),
                    lit::BYTE => self.pairs.push((t, ty::UINT0, 0)),
                    lit::STR => {
                        let r = self.tcx.mk(tk::REF, ty::STR, 0);
                        self.pairs.push((t, r, 0));
                    }
                    _ => return None,
                }
            }
            k::E_PAREN => {
                let kids = self.b.kid_list(n);
                if self.b.fl(n) & k::F_ASCRIBE != 0 || kids.len() != 1 {
                    return None;
                }
                self.pairs.push((t, self.v_ty[kids[0] as usize], 0));
            }
            k::E_BLOCK => self.pack_block(n, t)?,
            k::STMT_LET => self.pack_let(n)?,
            k::E_PATH => self.pack_path(n, t)?,
            k::E_STRUCT => self.pack_struct(n, t)?,
            k::E_IF => self.pack_if(n, t)?,
            k::E_CALL => self.pack_call(n, t)?,
            k::E_CAST => self.pack_cast(n, t)?,
            k::E_TUPLE => {
                let kids = self.b.kid_list(n);
                let mut es = Vec::with_capacity(kids.len());
                for &c in &kids {
                    let ct = self.v_ty[c as usize];
                    if self.b.kind[c as usize] != k::E_LIT {
                        self.coercions.push((c, ct, CoerceMode::Trivial));
                    }
                    es.push(ct);
                }
                let tt = self.tcx.tuple(&es);
                self.pairs.push((t, tt, 0));
            }
            k::E_ARRAY => {
                let kids = self.b.kid_list(n);
                let elem = self.fresh();
                for &c in &kids {
                    self.pairs.push((self.v_ty[c as usize], elem, 0));
                    self.coercions.push((c, elem, CoerceMode::Trivial));
                }
                let cl = const_usize(self.tcx, kids.len() as u64);
                let at = self.tcx.mk(tk::ARRAY, elem, cl);
                self.pairs.push((t, at, 0));
            }
            k::E_REPEAT => {
                let kids = self.b.kid_list(n);
                if kids.len() != 2 {
                    return None;
                }
                let nv = lit_len(self.b, kids[1])?;
                let cl = const_usize(self.tcx, nv);
                let elem = self.fresh();
                self.pairs.push((self.v_ty[kids[0] as usize], elem, 0));
                self.coercions.push((kids[0], elem, CoerceMode::Trivial));
                let at = self.tcx.mk(tk::ARRAY, elem, cl);
                self.pairs.push((t, at, 0));
                self.pairs.push((self.v_ty[kids[1] as usize], ty::UINT0 + 5, 0));
            }
            k::E_REF => {
                let kids = self.b.kid_list(n);
                if self.b.fl(n) & k::F_REF_PIN != 0 || kids.len() != 1 {
                    return None;
                }
                let c = self.v_ty[kids[0] as usize];
                let tk_kind = if self.b.fl(n) & k::F_REF_RAW != 0 {
                    if self.b.fl(n) & k::F_REF_MUT != 0 { tk::PTR_MUT } else { tk::PTR_CONST }
                } else if self.b.fl(n) & k::F_REF_MUT != 0 {
                    tk::REF_MUT
                } else {
                    tk::REF
                };
                let tt = self.tcx.mk(tk_kind, c, 0);
                self.pairs.push((t, tt, 0));
            }
            k::E_BINARY => {
                let op = (self.b.fl(n) & k::F_OP_MASK) as u8;
                let kids = self.b.kid_list(n);
                if kids.len() != 2 {
                    return None;
                }
                let (l, r) = (kids[0], kids[1]);
                if (op as u32) >= k::B_AND {
                    self.pairs.push((self.v_ty[l as usize], ty::BOOL, 0));
                    self.pairs.push((self.v_ty[r as usize], ty::BOOL, 0));
                    self.pairs.push((t, ty::BOOL, 0));
                } else {
                    let cmp = (k::B_EQ..=k::B_GE).contains(&(op as u32));
                    if !matches!(op as u32, k::B_SHL | k::B_SHR) {
                        self.pairs.push((self.v_ty[l as usize], self.v_ty[r as usize], 0));
                    }
                    self.pairs.push((t, if cmp { ty::BOOL } else { self.v_ty[l as usize] }, 0));
                    self.checks.push(PostCheck::BinOp { l, r, op });
                }
            }
            k::E_ASSIGN => {
                let kids = self.b.kid_list(n);
                if kids.len() != 2
                    || matches!(
                        self.b.kind[kids[0] as usize],
                        k::E_TUPLE | k::E_ARRAY | k::E_CALL | k::E_STRUCT | k::E_PAREN
                    )
                {
                    return None;
                }
                self.pairs.push((t, ty::UNIT, 0));
                self.pairs.push((self.v_ty[kids[1] as usize], self.v_ty[kids[0] as usize], 0));
                self.coercions.push((
                    kids[1],
                    self.v_ty[kids[0] as usize],
                    CoerceMode::Exact { allow_ref: can_allow_ref_reborrow(self.b, kids[1]) },
                ));
            }
            k::E_ASSIGN_OP => {
                let op = (self.b.fl(n) & k::F_OP_MASK) as u8;
                let kids = self.b.kid_list(n);
                if kids.len() != 2 || (op as u32) >= k::B_EQ {
                    return None;
                }
                let (l, r) = (kids[0], kids[1]);
                self.pairs.push((t, ty::UNIT, 0));
                if !matches!(op as u32, k::B_SHL | k::B_SHR) {
                    self.pairs.push((self.v_ty[l as usize], self.v_ty[r as usize], 0));
                }
                self.checks.push(PostCheck::BinOp { l, r, op });
            }
            k::E_UNARY => {
                let kids = self.b.kid_list(n);
                if kids.len() != 1 {
                    return None;
                }
                let op_node = kids[0];
                match self.b.fl(n) & 3 {
                    k::U_DEREF => {
                        let ot = expr_known_ty(self.f, self.w, self.tcx, self.b, op_node, &self.local_ty, 0)?;
                        let ent = self.tcx.ent(ot);
                        if !matches!(ent[0], tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT) {
                            return None;
                        }
                        self.pairs.push((t, ent[1], 0));
                        self.checks.push(PostCheck::Deref { op_node, expected_op: ot });
                    }
                    k::U_NEG | k::U_NOT => {
                        self.pairs.push((t, self.v_ty[op_node as usize], 0));
                        self.checks.push(PostCheck::UnOp { op_node, is_neg: self.b.fl(n) & 3 == k::U_NEG });
                    }
                    _ => return None,
                }
            }
            k::E_FIELD | k::E_TUPLE_FIELD => {
                let bse = *self.b.kid_list(n).first()?;
                let bt = expr_known_ty(self.f, self.w, self.tcx, self.b, bse, &self.local_ty, 0)?;
                let (ft, derefs) = lookup_field(self.f, self.w, self.tcx, self.def, self.b, n, bt)?;
                self.pairs.push((t, ft, 0));
                self.checks.push(PostCheck::Field { base: bse, expected_base: bt, derefs });
            }
            k::E_WHILE => {
                let kids = self.b.kid_list(n);
                if self.b.fl(n) & k::F_LABEL != 0
                    || kids.len() != 2
                    || self.b.kind[kids[1] as usize] != k::E_BLOCK
                    || self.b.kind[kids[0] as usize] == k::E_LET
                {
                    return None;
                }
                self.pairs.push((t, ty::UNIT, 0));
                self.pairs.push((self.v_ty[kids[0] as usize], ty::BOOL, 0));
                let body = kids[1];
                if block_has_tail(self.b, body) {
                    self.tail_coerce[body as usize] = true;
                    self.pairs.push((self.v_ty[body as usize], ty::UNIT, 0));
                }
            }
            k::E_LOOP => {
                let kids = self.b.kid_list(n);
                if self.b.fl(n) & k::F_LABEL != 0 || kids.len() != 1 || self.b.kind[kids[0] as usize] != k::E_BLOCK {
                    return None;
                }
                if !self.has_break[n as usize] {
                    self.pairs.push((t, ty::NEVER, 0));
                }
                let body = kids[0];
                if block_has_tail(self.b, body) {
                    self.tail_coerce[body as usize] = true;
                    self.pairs.push((self.v_ty[body as usize], ty::UNIT, 0));
                }
            }
            k::E_BREAK => {
                self.pairs.push((t, ty::NEVER, 0));
                let tg = self.target[n as usize];
                if self.b.kind[tg as usize] == k::E_LOOP {
                    self.pairs.push((self.v_ty[tg as usize], ty::UNIT, 0));
                }
            }
            k::E_CONTINUE => self.pairs.push((t, ty::NEVER, 0)),
            k::E_RETURN => {
                self.pairs.push((t, ty::NEVER, 0));
                let val = self.b.children(n).find(|&c| self.b.kind[c as usize] != k::LIFETIME);
                if let Some(v) = val {
                    self.pairs.push((self.v_ty[v as usize], self.ret, 0));
                    self.coercions.push((v, self.ret, CoerceMode::Exact { allow_ref: can_allow_ref_reborrow(self.b, v) }));
                } else {
                    self.pairs.push((self.ret, ty::UNIT, 0));
                }
            }
            k::E_FIELD_INIT if self.b.parent[n as usize] != NONE && self.b.kind[self.b.parent[n as usize] as usize] == k::E_STRUCT => {}
            k::FN
            | k::PARAMS | k::PARAM | k::SELF_PARAM
            | k::CONST_INIT | k::ARRAY_LEN | k::DISCR
            | k::STMT_EXPR | k::STMT_SEMI
            | k::ATTR | k::ABI | k::LIFETIME | k::PATH_SEG | k::DELIM => {}
            _ if self.allowed_ty_node[n as usize] => {}
            _ => return None,
        }
        Some(())
    }
}

/// Classifies `b` and packs its equality constraints into a `PackedBody` if eligible; returns `None` if the body
/// should stay on the CPU checker.
pub fn pack_body(f: &Facts, w: &World, tcx: &mut Tcx, b: &Body) -> Option<PackedBody> {
    let len = b.len();
    if len == 0 || len > MAX_BODY_NODES || b.n_unexpanded != 0 || b.wk || f.deleg.contains_key(&b.def) {
        return None;
    }
    let def = b.def;
    if (def as usize) >= w.ty_of.len() {
        return None;
    }
    let (params, ret) = if b.ret_override != 0 {
        if !is_closed(tcx, b.ret_override) {
            return None;
        }
        (vec![], b.ret_override)
    } else if matches!(w.kind(def), dk::CONST | dk::ASSOC_CONST | dk::STATIC) {
        let sig = w.ty_of[def as usize];
        if !is_closed(tcx, sig) {
            return None;
        }
        (vec![], sig)
    } else if matches!(w.kind(def), dk::FN | dk::ASSOC_FN) {
        let sig = w.ty_of[def as usize];
        if !is_closed(tcx, sig) || tcx.kind(sig) != tk::FN_PTR {
            return None;
        }
        let l = tcx.list(tcx.ent(sig)[1]).to_vec();
        if l.len() < 2 || l[0] & fnh::VARIADIC != 0 {
            return None;
        }
        let ps = l[1..l.len() - 1].to_vec();
        let r = l[l.len() - 1];
        if !is_closed(tcx, r) || ps.iter().any(|&p| !is_closed(tcx, p)) {
            return None;
        }
        (ps, r)
    } else {
        return None;
    };
    if !matches!(b.kind[0], k::FN | k::CONST_INIT | k::ARRAY_LEN | k::DISCR) {
        return None;
    }
    let root_block = b.children(0).find(|&c| b.kind[c as usize] == k::E_BLOCK)?;
    let (target, has_break) = resolve_jump_targets(b)?;

    let mut pk = Packer {
        f,
        w,
        tcx,
        b,
        def,
        ret,
        root_block,
        target,
        has_break,
        ivar: vec![UNSET; len],
        class: vec![CLASS_ANY; len],
        v_ty: vec![UNSET; len],
        pexp_var: vec![UNSET; len],
        bm: vec![255u8; len],
        tail_coerce: vec![false; len],
        div_if_arm: vec![false; len],
        local_ty: vec![UNSET; len],
        allowed_ty_node: vec![false; len],
        call_callee_args: vec![None; len],
        pairs: Vec::with_capacity(len * 2),
        callees: Vec::new(),
        coercions: Vec::new(),
        checks: Vec::new(),
    };

    for n in 0..len as u32 {
        let kd = b.kind[n as usize];
        if kd == k::E_LIT {
            pk.class[n as usize] = match b.lit[n as usize] {
                lit::INT if b.suffix[n as usize] == NONE => CLASS_INT,
                lit::FLOAT if b.suffix[n as usize] == NONE => CLASS_FLOAT,
                _ => CLASS_ANY,
            };
        }
        pk.v_ty[n as usize] = pk.tcx.infer(n, pk.class[n as usize] as u32);
        if is_pat_kind(kd) || kd == k::SELF_PARAM {
            pk.pexp_var[n as usize] = pk.fresh();
        }
    }

    // Bind signature parameters and mark signature type-syntax subtrees as inert.
    let mut pi = 0usize;
    if let Some(ps) = b.first_of(0, k::PARAMS) {
        for c in b.children(ps) {
            let &pt = params.get(pi)?;
            pi += 1;
            pk.pairs.push((pk.v_ty[c as usize], pt, 0));
            if b.kind[c as usize] == k::SELF_PARAM {
                pk.pairs.push((pk.pexp_var[c as usize], pt, 0));
                pk.bm[c as usize] = 0;
                pk.local_ty[c as usize] = pt;
            } else if let Some(pat) = b.children(c).next() {
                if !is_pat_kind(b.kind[pat as usize]) {
                    return None;
                }
                pk.pairs.push((pk.pexp_var[pat as usize], pt, 0));
                pk.bm[pat as usize] = 0;
                bind_pat_known(b, pk.tcx, pat, pt, &mut pk.local_ty);
            } else {
                return None;
            }
            for ch in b.children(c).skip(1) {
                if (k::TY_PATH..=k::TY_TYPEOF).contains(&b.kind[ch as usize])
                    && !mark_sig_ty_subtree(b, &mut pk.allowed_ty_node, ch)
                {
                    return None;
                }
            }
        }
    }
    if pi != params.len() {
        return None;
    }
    for c in b.children(0) {
        if (k::TY_PATH..=k::TY_TYPEOF).contains(&b.kind[c as usize])
            && !mark_sig_ty_subtree(b, &mut pk.allowed_ty_node, c)
        {
            return None;
        }
    }

    pk.pairs.push((pk.v_ty[root_block as usize], ret, 0));
    pk.tail_coerce[root_block as usize] = true;

    for n in 0..len as u32 {
        pk.pack_node(n)?;
    }

    Some(PackedBody {
        drain: PIn { ivar: pk.ivar, pairs: pk.pairs, n_bodies: 1 },
        class: pk.class,
        v_ty: pk.v_ty,
        pexp_var: pk.pexp_var,
        bm: pk.bm,
        params,
        ret,
        callees: pk.callees,
        coercions: pk.coercions,
        checks: pk.checks,
    })
}
