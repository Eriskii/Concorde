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
            // A struct pattern's fields and the path of a struct or tuple-struct pattern: the parent pattern relates
            // them (it gives them no binding mode), so an item of theirs would wait to the end (`errors.rs`,
            // `part_of_parent`, which still skips one).
            k::PAT_FIELD => {}
            k::PAT_PATH
                if b.parent[n as usize] != NONE
                    && b.parent[n as usize] + 1 == n
                    && matches!(b.kind[b.parent[n as usize] as usize], k::PAT_STRUCT | k::PAT_TUPLE_STRUCT) => {}
            k::PAT_MACRO | k::PAT_CONST => self.unsupported(bi, "pattern kind"),
            _ => self.item(pk::PAT, bi, g),
        }
    }
}
