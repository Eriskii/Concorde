//! Inside the body that defines `-> impl Trait`, the returned value has some hidden type `?H` that only has to satisfy
//! the bounds: the opaque type in the return type becomes a fresh variable and the bounds become obligations on it (so a
//! returned closure gets its signature from `impl FnMut(A) -> R` like any argument would).

use crate::cx::{Chk, Pending, pk};
use concorde_ty::consts::{NONE, pk as ppk, tk};

impl Chk<'_> {
    pub fn define_opaque_returns(&mut self) {
        for bi in 0..self.bodies.len() {
            let ret = self.bi[bi].ret;
            if self.s.tcx.arg_flags(ret) & concorde_ty::consts::tf::HAS_OPAQUE == 0 {
                continue;
            }
            let own = self.bi[bi].def;
            self.inf.set_body(bi as u32);
            let r = self.open_opaques(bi, ret, own);
            self.bi[bi].ret = r;
        }
    }

    fn open_opaques(&mut self, bi: usize, t: u32, own: u32) -> u32 {
        if self.s.tcx.arg_flags(t) & concorde_ty::consts::tf::HAS_OPAQUE == 0 {
            return t;
        }
        let e = self.s.tcx.ent(t);
        if e[0] == tk::ALIAS_OPAQUE && self.w.parent(e[1]) == own {
            let v = self.fresh();
            if let Some((id, _)) = self.s.tcx.as_infer(v) {
                self.opaque_vars.push(id);
            }
            for pr in self.w.preds_of(e[1]).to_vec() {
                if pr.neg || pr.a == 0 {
                    continue;
                }
                match pr.kind {
                    ppk::TRAIT => {
                        let mut es = self.list(pr.a);
                        es[0] = v;
                        let l = self.s.tcx.intern_list(&es);
                        self.push(Pending {
                            kind: pk::OBLIG,
                            body: bi as u32,
                            node: NONE,
                            a: pr.b,
                            b: l,
                            c: 0,
                            seen: 0,
                            alive: true,
                        });
                        self.stats.created[pk::OBLIG as usize] += 1;
                    }
                    ppk::PROJ => {
                        let al = self.s.tcx.ent(pr.a);
                        let mut es = self.list(al[2]);
                        es[0] = v;
                        let alias = self.s.tcx.alias(al[1], &es);
                        // The term may hold another opaque type of the body (`async fn f() -> impl Trait`: the
                        // future's `Output`).
                        let term = self.open_opaques(bi, pr.b, own);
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
            .map(|&c| if c & concorde_ty::consts::CONST_TAG != 0 { c } else { self.open_opaques(bi, c, own) })
            .collect();
        self.s.tcx.rebuild(t, &new)
    }
}
