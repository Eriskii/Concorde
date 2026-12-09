//! Pattern generation is per node; the structural work waits for the matched type (see `fire_pat`).

use crate::ast::{NONE, k};
use crate::cx::{Chk, pk};

impl Chk<'_> {
    pub fn gen_pat(&mut self, bi: usize, n: u32) {
        let b = self.bodies[bi];
        let g = self.g(bi, n);
        let t = self.ty[g as usize];
        let al = b.alias[n as usize];
        if al != NONE {
            let at = self.ty[self.g(bi, al) as usize];
            self.unify(t, at);
        }
        match b.kind[n as usize] {
            k::PAT_WILD => {
                let pe = self.pexp[g as usize];
                self.unify(t, pe);
            }
            k::PAT_REST => {}
            k::PAT_MACRO | k::PAT_BOX | k::PAT_CONST => self.unsupported(bi, "pattern kind"),
            _ => self.item(pk::PAT, bi, g),
        }
    }
}
