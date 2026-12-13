//! Twin of the table helpers (`shaders/tables.metal`) and of the name lookups (`shaders/lookup.metal`): `look_in` with
//! its explicit glob stack, `lex_lookup`, the extern prelude, visibility. Statement for statement as in the shaders.

use super::{Meter, class};
use crate::consts::{NONE, NS_TYPE, PUBLIC, fuel, ovf, res, seg, st, wk};
use crate::tables::Resolved;

pub const LK_ABSENT: u32 = 0;
pub const LK_FOUND: u32 = 1;
pub const LK_INDET: u32 = 2;
pub const LK_WEAK: u32 = 3;
const LK_DEPTH: usize = 8;

/// Iterations of a binary search: more than any `u32` range needs.
pub const BIN_STEPS: u32 = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look {
    pub status: u32,
    pub res: u32,
    pub vis: u32,
    pub flags: u32,
}

pub fn look(status: u32, res: u32, vis: u32, flags: u32) -> Look {
    Look { status, res, vis, flags }
}

/// The lookup tables of a finished resolution (`struct Tab` in `lookup.metal`).
pub struct Tab<'a> {
    pub d1: &'a [[u32; 4]],
    pub cinfo: &'a [[u32; 4]],
    pub ekey: &'a [u64],
    pub eval: &'a [u32],
    pub evis: &'a [u32],
    pub seg: &'a [[u32; 2]],
    pub glob0: &'a [[u32; 4]],
    pub gtarget: &'a [u32],
    pub gseg: &'a [[u32; 2]],
    pub cprelude: &'a [u32],
    pub croot: &'a [u32],
    pub croot_def: &'a [u32],
    pub ext_key: &'a [u64],
    pub ext_val: &'a [u32],
    pub wk: &'a [u32],
    pub dyn_ext: &'a [[u32; 4]],
    pub dyn_n: u32,
    pub dyn_cap: u32,
    pub sb: u32,
    pub n_ext: u32,
}

impl<'a> Tab<'a> {
    pub fn of(r: &'a Resolved) -> Tab<'a> {
        Tab {
            d1: r.d1.as_slice(),
            cinfo: r.cinfo.as_slice(),
            ekey: r.ekey.as_slice(),
            eval: r.eval.as_slice(),
            evis: r.evis.as_slice(),
            seg: r.seg.as_slice(),
            glob0: r.glob0.as_slice(),
            gtarget: r.gtarget.as_slice(),
            gseg: r.gseg.as_slice(),
            cprelude: r.cprelude.as_slice(),
            croot: r.croot.as_slice(),
            croot_def: r.croot_def.as_slice(),
            ext_key: r.ext_key.as_slice(),
            ext_val: r.ext_val.as_slice(),
            wk: r.wk.as_slice(),
            dyn_ext: r.dyn_ext.as_slice(),
            dyn_n: r.status.as_slice()[st::DYN_EXT],
            dyn_cap: r.params.dyn_cap,
            sb: r.params.sym_bits,
            n_ext: r.params.n_ext,
        }
    }

    fn ent_key(&self, c: u32, ns: u32, name: u32) -> u64 {
        (c as u64) << (self.sb + 2) | (ns as u64) << self.sb | name as u64
    }

    /// `ext_lookup`: `(crate << 32 | name)` in the ascending extern prelude table.
    pub fn ext_lookup(&self, krate: u32, name: u32, m: &mut Meter) -> u32 {
        let key = (krate as u64) << 32 | name as u64;
        let (mut lo, mut hi) = (0u32, self.n_ext);
        let mut f = 0;
        while f < BIN_STEPS && lo < hi {
            f += 1;
            let mid = (lo + hi) >> 1;
            if self.ext_key[mid as usize] < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        m.note(class::BIN, f);
        if lo < self.n_ext && self.ext_key[lo as usize] == key { self.ext_val[lo as usize] } else { NONE }
    }

    /// `ext_find`: the dependencies given by the host, then the `extern crate` items of crate roots.
    pub fn ext_find(&self, krate: u32, name: u32, m: &mut Meter) -> u32 {
        let r = self.ext_lookup(krate, name, m);
        if r != NONE {
            return r;
        }
        // The table's rows (`Params::dyn_cap`), a step of fuel per 32 past the first 32 (the kernel's `rtake`).
        let n = self.dyn_n;
        let (mut i, mut steps) = (0, 0);
        while i < n && i < self.dyn_cap {
            if i != 0 && i % 32 == 0 {
                steps += 1;
            }
            let row = self.dyn_ext[i as usize];
            if row[0] == krate && row[1] == name {
                m.note(class::BIN, steps);
                return row[2];
            }
            i += 1;
        }
        m.note(class::BIN, steps);
        NONE
    }

    /// `is_ancestor_or_self`: walks the module chain of container `c`.
    pub fn is_ancestor_or_self(&self, anc: u32, mut c: u32, o: &mut u32, m: &mut Meter) -> bool {
        let mut f = 0;
        let mut r = false;
        while c != NONE {
            f += 1;
            if f > fuel::CONTS {
                *o |= ovf::FUEL;
                break;
            }
            if c == anc {
                r = true;
                break;
            }
            c = self.cinfo[c as usize][1];
        }
        m.note(class::CONTS, f);
        r
    }

    pub fn vis_accessible(&self, vis: u32, from: u32, o: &mut u32, m: &mut Meter) -> bool {
        vis == PUBLIC || self.is_ancestor_or_self(vis, from, o, m)
    }

    /// `a` is at least as visible as `b`.
    pub fn vis_ge(&self, a: u32, b: u32, o: &mut u32, m: &mut Meter) -> bool {
        a == PUBLIC || (b != PUBLIC && self.is_ancestor_or_self(a, b, o, m))
    }

    pub fn vis_min(&self, a: u32, b: u32, o: &mut u32, m: &mut Meter) -> u32 {
        if self.vis_ge(a, b, o, m) { b } else { a }
    }

    /// `find_entry`: first entry of `(c, ns, name)`, or `NONE`.
    fn find_entry(&self, c: u32, ns: u32, name: u32, m: &mut Meter) -> u32 {
        let s = self.seg[c as usize];
        let key = self.ent_key(c, ns, name);
        let (mut lo, mut hi) = (s[0], s[1]);
        let mut f = 0;
        while f < BIN_STEPS && lo < hi {
            f += 1;
            let mid = (lo + hi) >> 1;
            if self.ekey[mid as usize] < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        m.note(class::BIN, f);
        if lo < s[1] && self.ekey[lo as usize] == key { lo } else { NONE }
    }

    /// `look_in`: `name` in container `c0`, explicit entries first, then the globs (an explicit stack of
    /// `LK_DEPTH`). Out of fuel: `LK_INDET` and `ovf::FUEL`.
    pub fn look_in(
        &self,
        c0: u32,
        ns: u32,
        name: u32,
        ignore_gp: u32,
        own: [u32; 3],
        from0: u32,
        o: &mut u32,
        m: &mut Meter,
    ) -> Look {
        let mut f = 0u32;
        let r = self.look_in_f(c0, ns, name, ignore_gp, own, from0, o, m, &mut f);
        m.note(class::LOOK, f);
        r
    }

    fn look_in_f(
        &self,
        c0: u32,
        ns: u32,
        name: u32,
        ignore_gp: u32,
        own: [u32; 3],
        from0: u32,
        o: &mut u32,
        m: &mut Meter,
        f: &mut u32,
    ) -> Look {
        let indet = look(LK_INDET, 0, 0, 0);
        let (mut fc, mut fg, mut fvia) = ([0u32; LK_DEPTH], [0u32; LK_DEPTH], [0u32; LK_DEPTH]);
        let (mut ares, mut avis, mut ast) = ([0u32; LK_DEPTH], [0u32; LK_DEPTH], [0u32; LK_DEPTH]);
        let mut sp = 0usize;
        fc[0] = c0;
        fg[0] = NONE;
        fvia[0] = NONE;
        let mut have = false;
        let mut ret = look(LK_ABSENT, 0, 0, 0);
        loop {
            *f += 1;
            if *f > fuel::LOOK {
                *o |= ovf::FUEL;
                return indet;
            }
            let c = fc[sp];
            let fromlvl = if sp == 0 { from0 } else { fc[sp - 1] };
            if !have {
                if fg[sp] == NONE {
                    fg[sp] = self.gseg[c as usize][0];
                    let e = self.find_entry(c, ns, name, m);
                    if e != NONE {
                        // All entries of this key: an accessible resolved one wins, then any resolved one, and an
                        // unresolved one the asker could see blocks.
                        let key = self.ent_key(c, ns, name);
                        let end = self.seg[c as usize][1];
                        let mut pend = false;
                        let mut any = look(LK_ABSENT, 0, 0, 0);
                        let mut j = e;
                        while j < end && self.ekey[j as usize] == key {
                            let jj = j;
                            j += 1;
                            *f += 1;
                            if *f > fuel::LOOK {
                                *o |= ovf::FUEL;
                                return indet;
                            }
                            if jj == own[0] || jj == own[1] || jj == own[2] {
                                continue;
                            }
                            let v = self.eval[jj as usize];
                            let acc = self.vis_accessible(self.evis[jj as usize], fromlvl, o, m);
                            if v == 0 {
                                if acc {
                                    pend = true;
                                }
                            } else if v != crate::consts::ABSENT {
                                if acc && !have {
                                    ret = look(LK_FOUND, v, self.evis[jj as usize], 0);
                                    have = true;
                                } else if any.status == LK_ABSENT {
                                    any = look(LK_FOUND, v, self.evis[jj as usize], 0);
                                }
                            }
                        }
                        if !have && pend {
                            return indet;
                        }
                        if !have && any.status == LK_FOUND {
                            ret = any;
                            have = true;
                        }
                    }
                }
                if !have {
                    let hi = self.gseg[c as usize][1];
                    let mut pushed = false;
                    while fg[sp] < hi {
                        *f += 1;
                        if *f > fuel::LOOK {
                            *o |= ovf::FUEL;
                            return indet;
                        }
                        let gp = fg[sp];
                        fg[sp] = gp + 1;
                        if gp == ignore_gp {
                            continue;
                        }
                        let g = self.glob0[gp as usize];
                        if !self.vis_accessible(g[1], fromlvl, o, m) {
                            continue;
                        }
                        let tg = self.gtarget[gp as usize];
                        if tg == 0 {
                            ast[sp] |= 2;
                            continue;
                        }
                        if tg == NONE {
                            continue;
                        }
                        let t = tg - 1;
                        if fc[..=sp].contains(&t) {
                            continue;
                        }
                        if sp + 1 >= LK_DEPTH {
                            *o |= ovf::DEPTH;
                            continue;
                        }
                        sp += 1;
                        fc[sp] = t;
                        fg[sp] = NONE;
                        fvia[sp] = gp;
                        ares[sp] = 0;
                        avis[sp] = 0;
                        ast[sp] = 0;
                        pushed = true;
                        break;
                    }
                    if pushed {
                        continue;
                    }
                    ret = if ast[sp] & 1 != 0 {
                        look(LK_FOUND, ares[sp], avis[sp], (ast[sp] & 4 != 0) as u32)
                    } else if ast[sp] & 2 != 0 {
                        look(LK_WEAK, 0, 0, 0)
                    } else {
                        look(LK_ABSENT, 0, 0, 0)
                    };
                }
            }
            if sp == 0 {
                return ret;
            }
            let gp = fvia[sp];
            sp -= 1;
            have = false;
            if ret.status == LK_INDET {
                return ret;
            }
            if ret.status == LK_WEAK {
                ast[sp] |= 2;
            } else if ret.status == LK_FOUND && self.vis_accessible(ret.vis, fc[sp], o, m) {
                let v = self.vis_min(ret.vis, self.glob0[gp as usize][1], o, m);
                if ast[sp] & 1 == 0 {
                    ast[sp] |= 1;
                    ares[sp] = ret.res;
                    avis[sp] = v;
                } else if ares[sp] != ret.res {
                    ast[sp] |= 4;
                } else if self.vis_ge(v, avis[sp], o, m) {
                    avis[sp] = v;
                }
                if ret.flags & 1 != 0 {
                    ast[sp] |= 4;
                }
            }
        }
    }

    /// `prim_of`: the primitive type named `name`, as a Res, or 0.
    pub fn prim_of(&self, name: u32) -> u32 {
        if name == NONE {
            return 0;
        }
        for i in 0..19 {
            if self.wk[wk::PRIM0 + i] == name {
                return res::make(res::PRIM, i as u32);
            }
        }
        0
    }

    /// `lex_lookup`: the first segment of a path in module scope `m` of crate `cr`: the module's names (with globs),
    /// the extern prelude, the std prelude, the primitive types.
    pub fn lex_lookup(
        &self,
        mm: u32,
        cr: u32,
        ns: u32,
        name: u32,
        ignore_gp: u32,
        own: [u32; 3],
        o: &mut u32,
        m: &mut Meter,
    ) -> Look {
        let r = self.look_in(mm, ns, name, ignore_gp, own, mm, o, m);
        if r.status == LK_FOUND || r.status == LK_INDET {
            return r;
        }
        let weak = r.status == LK_WEAK;
        if ns == NS_TYPE {
            let c2 = self.ext_find(cr, name, m);
            if c2 != NONE {
                return look(LK_FOUND, res::make(res::DEF, self.croot_def[c2 as usize]), PUBLIC, 0);
            }
        }
        let pre = self.cprelude[cr as usize];
        if pre == 0 {
            return look(LK_INDET, 0, 0, 0);
        }
        if pre != NONE {
            let p = self.look_in(pre - 1, ns, name, ignore_gp, own, mm, o, m);
            if p.status == LK_FOUND && self.vis_accessible(p.vis, mm, o, m) {
                return p;
            }
            if p.status == LK_INDET || p.status == LK_WEAK {
                return look(LK_INDET, 0, 0, 0);
            }
        }
        if ns == NS_TYPE {
            let pr = self.prim_of(name);
            if pr != 0 {
                return look(LK_FOUND, pr, PUBLIC, 0);
            }
        }
        if weak { look(LK_WEAK, 0, 0, 0) } else { look(LK_ABSENT, 0, 0, 0) }
    }
}

/// `walk_prefix` (`lookup.metal`), counting its segments in `m.total` (`twin::steps`): its status (0 ok, 1
/// undetermined, 2 failed) and container.
#[allow(clippy::too_many_arguments)]
pub fn walk_prefix(
    t: &Tab<'_>,
    segw: &[u32],
    m0: u32,
    cr: u32,
    is2015: bool,
    ignore: u32,
    own: [u32; 3],
    o: &mut u32,
    m: &mut Meter,
) -> (u32, u32) {
    let (mut cur, mut ext_only, mut roots) = (NONE, false, true);
    for (i, &w) in segw.iter().enumerate() {
        m.total += 1;
        if roots {
            if i == 0 && w == seg::ROOT {
                if is2015 {
                    cur = t.croot[cr as usize]
                } else {
                    ext_only = true
                }
                roots = false;
                continue;
            }
            if i == 0 && w == seg::CRATE {
                cur = t.croot[cr as usize];
                roots = false;
                continue;
            }
            if i == 0 && w & 0xFF00_0000 == seg::DOLLAR {
                cur = t.croot[(w & 0xFF_FFFF) as usize];
                roots = false;
                continue;
            }
            if i == 0 && w == seg::SELF_MOD {
                cur = m0;
                continue;
            }
            if w == seg::SUPER && (i == 0 || cur != NONE) {
                let p = t.cinfo[if cur == NONE { m0 } else { cur } as usize][1];
                if p == NONE {
                    return (2, NONE);
                }
                cur = p;
                continue;
            }
        }
        roots = false;
        if w >= seg::SPECIAL {
            return (2, NONE);
        }
        let def = |c2: u32| look(LK_FOUND, res::make(res::DEF, t.croot_def[c2 as usize]), PUBLIC, 0);
        let mut r: Look;
        if cur == NONE {
            if ext_only {
                let c2 = t.ext_find(cr, w, m);
                r = if c2 == NONE { look(LK_ABSENT, 0, 0, 0) } else { def(c2) };
            } else if is2015 {
                let root = t.croot[cr as usize];
                r = t.look_in(root, NS_TYPE, w, ignore, own, root, o, m);
                if r.status == LK_ABSENT {
                    let c2 = t.ext_find(cr, w, m);
                    if c2 != NONE {
                        r = def(c2);
                    }
                }
            } else {
                r = t.lex_lookup(m0, cr, NS_TYPE, w, ignore, own, o, m);
            }
        } else {
            r = t.look_in(cur, NS_TYPE, w, ignore, own, m0, o, m);
            if r.status == LK_FOUND && !t.vis_accessible(r.vis, m0, o, m) {
                r = look(LK_ABSENT, 0, 0, 0);
            }
        }
        if r.status == LK_INDET || r.status == LK_WEAK {
            return (1, NONE);
        }
        if r.status == LK_ABSENT || res::class(r.res) != res::DEF {
            return (2, NONE);
        }
        let cc = t.d1[res::payload(r.res) as usize][1];
        if cc == NONE {
            return (2, NONE);
        }
        cur = cc;
        ext_only = false;
    }
    (0, cur)
}
