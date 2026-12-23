//! Inside a body that defines `-> impl Trait` (or carries `#[define_opaque(Alias)]`), the opaque type has some hidden
//! type `?H` that only has to satisfy its bounds: the opaque type in the return type (and, for TAIT definers, in
//! parameters or struct fields) becomes a fresh variable and the bounds become obligations on it.

use crate::cx::{Chk, pk};
use concorde_ty::consts::{CONST_TAG, NONE, pk as ppk, tf, tk};

impl Chk<'_> {
    pub fn define_opaque_returns(&mut self) {
        for bi in 0..self.bodies.len() {
            let own = self.bi[bi].def;
            let ret = self.bi[bi].ret;
            if self.s.tcx.arg_flags(ret) & tf::HAS_OPAQUE != 0 {
                self.inf.set_body(bi as u32);
                let r = self.open_opaques(bi, ret, own);
                self.bi[bi].ret = r;
            }
            if self.f.tait_definers.contains_key(&own) {
                let n_params = self.bi[bi].params.len();
                for pi in 0..n_params {
                    let pt = self.bi[bi].params[pi];
                    if self.s.tcx.arg_flags(pt) & tf::HAS_OPAQUE != 0 {
                        self.inf.set_body(bi as u32);
                        let np = self.open_opaques(bi, pt, own);
                        self.bi[bi].params[pi] = np;
                    }
                }
            }
        }
    }

    pub(crate) fn can_define_opaque(&self, own: u32, opaque_def: u32) -> bool {
        self.w.parent(opaque_def) == own
            || self.f.tait_definers.get(&own).is_some_and(|v| v.contains(&opaque_def))
    }

    fn replace_opaque(&mut self, ty: u32, opaque_def: u32, v: u32) -> u32 {
        if ty == 0 || ty & CONST_TAG != 0 {
            return ty;
        }
        let e = self.s.tcx.ent(ty);
        if e[0] == tk::ALIAS_OPAQUE && e[1] == opaque_def {
            return v;
        }
        if self.s.tcx.arg_flags(ty) & tf::HAS_OPAQUE == 0 {
            return ty;
        }
        let mut kids = vec![];
        self.s.tcx.kids(ty, &mut kids);
        let new: Vec<u32> = kids.iter().map(|&c| self.replace_opaque(c, opaque_def, v)).collect();
        self.s.tcx.rebuild(ty, &new)
    }

    pub(crate) fn open_opaques(&mut self, bi: usize, t: u32, own: u32) -> u32 {
        if t == 0 || t & CONST_TAG != 0 || self.s.tcx.arg_flags(t) & tf::HAS_OPAQUE == 0 {
            return t;
        }
        let e = self.s.tcx.ent(t);
        if e[0] == tk::ALIAS_OPAQUE && self.can_define_opaque(own, e[1]) {
            if let Some(&existing) = self.opaque_opened.get(&(bi as u32, t)) {
                return existing;
            }
            let opaque_def = e[1];
            let opaque_args = if e[2] != 0 && e[2] != concorde_ty::consts::UNSET {
                let l = self.list(e[2]);
                let is_identity = l.iter().enumerate().all(|(idx, &a)| {
                    a & CONST_TAG == 0 && self.s.tcx.kind(a) == tk::PARAM && self.s.tcx.ent(a)[1] == idx as u32
                });
                (!is_identity).then_some(l)
            } else {
                None
            };
            let v = self.fresh();
            self.opaque_opened.insert((bi as u32, t), v);
            if let Some((id, _)) = self.s.tcx.as_infer(v) {
                self.opaque_vars.push(id);
            }
            for pr in self.w.preds_of(opaque_def).to_vec() {
                if pr.neg || pr.a == 0 {
                    continue;
                }
                match pr.kind {
                    ppk::TRAIT => {
                        let es: Vec<u32> = self
                            .list(pr.a)
                            .into_iter()
                            .map(|x| {
                                let x = self.replace_opaque(x, opaque_def, v);
                                match &opaque_args {
                                    Some(args) if self.s.tcx.arg_flags(x) & tf::HAS_PARAM != 0 => {
                                        self.s.tcx.subst(x, args)
                                    }
                                    _ => x,
                                }
                            })
                            .collect();
                        let l = self.s.tcx.intern_list(&es);
                        self.push(pk::OBLIG, bi, NONE, pr.b, l, 0);
                    }
                    ppk::PROJ => {
                        let al = self.s.tcx.ent(pr.a);
                        let (item, list_id) = (al[1], al[2]);
                        let es: Vec<u32> = self
                            .list(list_id)
                            .into_iter()
                            .map(|x| {
                                let x = self.replace_opaque(x, opaque_def, v);
                                match &opaque_args {
                                    Some(args) if self.s.tcx.arg_flags(x) & tf::HAS_PARAM != 0 => {
                                        self.s.tcx.subst(x, args)
                                    }
                                    _ => x,
                                }
                            })
                            .collect();
                        let alias = self.s.tcx.alias(item, &es);
                        // The term may hold another opaque type of the body (`async fn f() -> impl Trait`: the
                        // future's `Output`).
                        let rhs = match &opaque_args {
                            Some(args) if self.s.tcx.arg_flags(pr.b) & tf::HAS_PARAM != 0 => {
                                self.s.tcx.subst(pr.b, args)
                            }
                            _ => pr.b,
                        };
                        let term = self.open_opaques(bi, rhs, own);
                        self.push_proj(bi, alias, term);
                    }
                    _ => {}
                }
            }
            return v;
        }
        let mut kids = vec![];
        self.s.tcx.kids(t, &mut kids);
        let new: Vec<u32> = kids
            .iter()
            .map(|&c| if c & CONST_TAG != 0 { c } else { self.open_opaques(bi, c, own) })
            .collect();
        self.s.tcx.rebuild(t, &new)
    }
}
