//! CPU version, part 3: lookups with glob traversal, lexical scope, path prefixes (`shaders/lookup.metal`).

use super::tables::*;
use crate::consts::{ABSENT, NONE, NS_TYPE, PRIM_NAMES, PUBLIC, res, seg, wk};

impl Tables {
    fn find_entry(&self, c: u32, ns: u32, name: u32) -> Option<usize> {
        let (lo0, hi0) = self.seg[c as usize];
        let key = (c as u64) << (self.sym_bits + 2) | (ns as u64) << self.sym_bits | name as u64;
        let i = lo0 as usize + self.ekey[lo0 as usize..hi0 as usize].partition_point(|&k| k < key);
        (i < hi0 as usize && self.ekey[i] == key).then_some(i)
    }

    pub fn look_in(&self, c: u32, ns: u32, name: u32, ignore: u32, own: [u32; 3], from: u32) -> Look {
        let mut stack = vec![c];
        self.look_rec(c, ns, name, ignore, own, from, &mut stack)
    }

    #[allow(clippy::too_many_arguments)]
    fn look_rec(
        &self,
        c: u32,
        ns: u32,
        name: u32,
        ignore: u32,
        own: [u32; 3],
        from: u32,
        stack: &mut Vec<u32>,
    ) -> Look {
        if let Some(e) = self.find_entry(c, ns, name) {
            let key = self.ekey[e];
            let end = self.seg[c as usize].1 as usize;
            let (mut pend, mut any, mut got) = (false, None, None);
            let mut j = e;
            while j < end && self.ekey[j] == key {
                if !own.contains(&(j as u32)) {
                    let v = self.eval[j];
                    let acc = self.accessible(self.evis[j], from);
                    if v == 0 {
                        pend |= acc;
                    } else if v != ABSENT {
                        if acc && got.is_none() {
                            got = Some(Look { st: St::Found, res: v, vis: self.evis[j], ambig: false });
                        } else if any.is_none() {
                            any = Some(Look { st: St::Found, res: v, vis: self.evis[j], ambig: false });
                        }
                    }
                }
                j += 1;
            }
            if let Some(g) = got.or(if pend { None } else { any }) {
                return g;
            }
            if pend {
                return INDET;
            }
        }
        let (lo, hi) = self.gseg[c as usize];
        let (mut found, mut weak, mut ambig): (Option<(u32, u32)>, bool, bool) = (None, false, false);
        for gp in lo..hi {
            if gp == ignore {
                continue;
            }
            let g = self.glob0[gp as usize];
            if !self.accessible(g.1, from) {
                continue;
            }
            let tg = self.gtarget[gp as usize];
            if tg == 0 {
                weak = true;
                continue;
            }
            if tg == NONE {
                continue;
            }
            let t = tg - 1;
            if stack.contains(&t) || stack.len() + 1 >= 8 {
                continue;
            }
            stack.push(t);
            let r = self.look_rec(t, ns, name, ignore, own, c, stack);
            stack.pop();
            match r.st {
                St::Indet => return INDET,
                St::Weak => weak = true,
                St::Found if self.accessible(r.vis, c) => {
                    let v = self.vis_min(r.vis, g.1);
                    match found {
                        None => found = Some((r.res, v)),
                        Some((fr, fv)) if fr != r.res => {
                            ambig = true;
                            let _ = fv;
                        }
                        Some((fr, fv)) => {
                            if self.vis_ge(v, fv) {
                                found = Some((fr, v));
                            }
                        }
                    }
                    ambig |= r.ambig;
                }
                _ => {}
            }
        }
        if let Some((r, v)) = found {
            return Look { st: St::Found, res: r, vis: v, ambig };
        }
        if weak { Look { st: St::Weak, ..ABS } } else { ABS }
    }

    pub fn prim_of(&self, name: u32) -> u32 {
        if name == NONE {
            return 0;
        }
        (0..PRIM_NAMES.len()).find(|&i| self.wk[wk::PRIM0 + i] == name).map_or(0, |i| res::make(res::PRIM, i as u32))
    }

    pub fn lex_lookup(&self, m: u32, cr: u32, ns: u32, name: u32, ignore: u32, own: [u32; 3]) -> Look {
        let r = self.look_in(m, ns, name, ignore, own, m);
        if matches!(r.st, St::Found | St::Indet) {
            return r;
        }
        let weak = r.st == St::Weak;
        if ns == NS_TYPE {
            let c2 = self.ext_find(cr, name);
            if c2 != NONE {
                return Look { st: St::Found, res: res::def(self.croot_def[c2 as usize]), vis: PUBLIC, ambig: false };
            }
        }
        let pre = self.cprelude[cr as usize];
        if pre == 0 {
            return INDET;
        }
        if pre != NONE {
            let p = self.look_in(pre - 1, ns, name, ignore, own, m);
            if p.st == St::Found && self.accessible(p.vis, m) {
                return p;
            }
            if matches!(p.st, St::Indet | St::Weak) {
                return INDET;
            }
        }
        if ns == NS_TYPE {
            let pr = self.prim_of(name);
            if pr != 0 {
                return Look { st: St::Found, res: pr, vis: PUBLIC, ambig: false };
            }
        }
        if weak { Look { st: St::Weak, ..ABS } } else { ABS }
    }

    /// Walks the first `plen` segments as module-like prefixes. `Ok(cont)` (`NONE` for an empty prefix),
    /// `Err(true)` indeterminate, `Err(false)` failed.
    pub(super) fn walk_prefix(
        &self,
        segs: &[u32],
        plen: usize,
        m: u32,
        cr: u32,
        is2015: bool,
        ignore: u32,
        own: [u32; 3],
    ) -> Result<u32, bool> {
        let (mut cur, mut ext_only, mut roots) = (NONE, false, true);
        for i in 0..plen {
            let w = segs[i];
            if roots {
                if i == 0 && w == seg::ROOT {
                    if is2015 {
                        cur = self.croot[cr as usize]
                    } else {
                        ext_only = true
                    }
                    roots = false;
                    continue;
                }
                if i == 0 && w == seg::CRATE {
                    cur = self.croot[cr as usize];
                    roots = false;
                    continue;
                }
                if i == 0 && w & 0xFF00_0000 == seg::DOLLAR {
                    cur = self.croot[(w & 0xFF_FFFF) as usize];
                    roots = false;
                    continue;
                }
                if i == 0 && w == seg::SELF_MOD {
                    cur = m;
                    continue;
                }
                if w == seg::SUPER && (i == 0 || cur != NONE) {
                    let base = if cur == NONE { m } else { cur };
                    let p = self.cont_module[base as usize];
                    if p == NONE {
                        return Err(false);
                    }
                    cur = p;
                    continue;
                }
            }
            roots = false;
            if w >= seg::SPECIAL {
                return Err(false);
            }
            let r = if cur == NONE {
                if ext_only {
                    let c2 = self.ext_find(cr, w);
                    if c2 == NONE {
                        ABS
                    } else {
                        Look { st: St::Found, res: res::def(self.croot_def[c2 as usize]), vis: PUBLIC, ambig: false }
                    }
                } else if is2015 {
                    let root = self.croot[cr as usize];
                    let mut r = self.look_in(root, NS_TYPE, w, ignore, own, root);
                    if r.st == St::Absent {
                        let c2 = self.ext_find(cr, w);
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
                    self.lex_lookup(m, cr, NS_TYPE, w, ignore, own)
                }
            } else {
                let r = self.look_in(cur, NS_TYPE, w, ignore, own, m);
                if r.st == St::Found && !self.accessible(r.vis, m) { ABS } else { r }
            };
            match r.st {
                St::Indet | St::Weak => return Err(true),
                St::Absent => return Err(false),
                St::Found => {}
            }
            if res::class(r.res) != res::DEF {
                return Err(false);
            }
            let cc = self.defs[res::payload(r.res) as usize].cidx;
            if cc == NONE {
                return Err(false);
            }
            cur = cc;
            ext_only = false;
        }
        Ok(cur)
    }
}
