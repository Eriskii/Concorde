//! CPU version, part 4: the import fixpoint (`shaders/imports.metal`).

use super::tables::*;
use crate::consts::{ABSENT, NONE, NS_MACRO, NS_TYPE, NS_VALUE, PUBLIC, dk, imp, res, seg};

impl Tables {
    fn process_import(&mut self, ik: usize, lenient: bool) -> bool {
        let im = self.imports[ik].clone();
        let glob = im.flags & imp::GLOB != 0;
        let is2015 = im.flags & imp::EDITION_2015 != 0;
        let nseg = im.segs.len();
        // `use crate as name;`, `use super as name;` (`pub use crate as properties;` in icu's baked data): the whole
        // path names a module.
        let module_path = !glob && nseg > 0 && matches!(im.segs[nseg - 1], seg::CRATE | seg::SUPER | seg::SELF_MOD)
            || !glob && nseg > 0 && im.segs[nseg - 1] & 0xFF00_0000 == seg::DOLLAR;
        let plen = if glob || module_path { nseg } else { nseg.saturating_sub(1) };
        let gp = if glob && im.flags & imp::PRELUDE == 0 { im.gp } else { NONE };
        let mut own = [NONE; 3];
        if !glob {
            for ns in 0..3 {
                own[ns] = self.epos[im.ebase as usize + ns];
            }
        }
        let walk = match self.walk_prefix(&im.segs, plen, im.module, im.krate, is2015, gp, own) {
            Err(true) if !lenient => return false,
            Err(_) => Err(()),
            Ok(c) => Ok(c),
        };
        if glob {
            let target = match walk {
                Ok(c) if c != NONE => c + 1,
                _ => NONE,
            };
            if target == NONE {
                self.unresolved += 1;
            }
            if im.flags & imp::PRELUDE != 0 {
                self.cprelude[im.krate as usize] = target
            } else {
                self.gtarget[gp as usize] = target
            }
            self.istate[ik] = true;
            return true;
        }
        if nseg == 0 {
            self.istate[ik] = true;
            return true;
        }
        let cont = match walk {
            Err(()) => {
                for ns in 0..3 {
                    if self.eval[own[ns] as usize] == 0 {
                        self.eval[own[ns] as usize] = ABSENT;
                    }
                }
                self.unresolved += 1;
                self.istate[ik] = true;
                return true;
            }
            Ok(c) => c,
        };
        let nm = im.segs[nseg - 1];
        let (mut pending, mut found, mut changed) = (false, false, false);
        for ns in 0..3u32 {
            let cur = self.eval[own[ns as usize] as usize];
            if cur != 0 {
                if cur != ABSENT {
                    found = true;
                }
                continue;
            }
            let r = if nm >= seg::SPECIAL {
                if module_path && ns == NS_TYPE && cont != NONE {
                    Look { st: St::Found, res: res::def(self.conts[cont as usize]), vis: PUBLIC, ambig: false }
                } else {
                    ABS
                }
            } else if cont == NONE {
                if is2015 {
                    let root = self.croot[im.krate as usize];
                    let mut r = self.look_in(root, ns, nm, NONE, own, root);
                    if r.st == St::Absent && ns == NS_TYPE {
                        let c2 = self.ext_find(im.krate, nm);
                        if c2 != NONE {
                            r = Look {
                                st: St::Found,
                                res: res::def(self.croot_def[c2 as usize]),
                                vis: PUBLIC,
                                ambig: false,
                            };
                        }
                    }
                    r
                } else {
                    self.lex_lookup(im.module, im.krate, ns, nm, NONE, own)
                }
            } else {
                self.look_in(cont, ns, nm, NONE, own, im.module)
            };
            let mut v = 0;
            if r.st == St::Found {
                if cont == NONE || self.accessible(r.vis, im.module) { v = r.res } else { v = ABSENT }
            } else if r.st == St::Absent || lenient {
                v = ABSENT;
            }
            if v != 0 {
                if r.st == St::Found && v != ABSENT {
                    self.evis[own[ns as usize] as usize] = self.vis_min(r.vis, im.vis);
                }
                self.eval[own[ns as usize] as usize] = v;
                changed = true;
                if v != ABSENT {
                    found = true;
                }
            } else {
                pending = true;
            }
        }
        let _ = (NS_VALUE, NS_MACRO, dk::MOD);
        if !pending {
            if !found {
                self.unresolved += 1;
            }
            self.istate[ik] = true;
            changed = true;
        }
        changed
    }

    /// Resolves every import: sequential passes until nothing changes, then the lenient pass.
    pub fn fixpoint(&mut self) {
        loop {
            let mut any = false;
            for ik in 0..self.imports.len() {
                if self.istate[ik] {
                    continue;
                }
                if self.imports[ik].flags & imp::INACTIVE != 0 {
                    self.istate[ik] = true;
                    continue;
                }
                any |= self.process_import(ik, false);
            }
            if !any {
                break;
            }
        }
        for _ in 0..64 {
            let mut any = false;
            for ik in 0..self.imports.len() {
                if self.istate[ik] {
                    continue;
                }
                any |= self.process_import(ik, true);
            }
            if !any {
                break;
            }
        }
    }

    /// Resolution of import `ik` per namespace (`[target + 1, 0, 0]` for globs).
    pub fn import_res(&self, ik: usize) -> [u32; 3] {
        let im = &self.imports[ik];
        if im.flags & imp::GLOB != 0 {
            let r = if im.flags & imp::PRELUDE != 0 {
                self.cprelude[im.krate as usize]
            } else if (im.gp as usize) < self.gtarget.len() {
                self.gtarget[im.gp as usize]
            } else {
                0
            };
            return [r, 0, 0];
        }
        if im.ebase == NONE {
            return [0; 3];
        }
        [0, 1, 2].map(|ns| self.eval[self.epos[im.ebase as usize + ns] as usize])
    }

    pub fn ext_lookup_pub(&self, krate: u32, name: u32) -> u32 {
        self.ext_find(krate, name)
    }
}
