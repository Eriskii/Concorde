//! CPU twin of `shaders/inst.metal` (GPU safety rule 0): instantiates template ranges of static W nodes for
//! parameterized type aliases, ADT defaults, and trait-bound/trait-ref defaults mentioning parameters or `Self`.
//! `winst[u] = (alias body copy | NONE, default offset | NONE)`; matches kernel tables word for word (`inst_twin`).

use crate::consts::{NONE, dk, op, res};
use crate::fuel::SITES;
use concorde_syntax::ast;

/// The static tables the stage reads (`n_static` W nodes and `static_kids` kid entries; everything after them is made
/// by the stage).
pub struct Static<'a> {
    pub head: &'a [u32],
    pub parent: &'a [u32],
    pub size: &'a [u32],
    pub wpos: &'a [u32],
    pub ppos: &'a [u32],
    pub pres: &'a [u32],
    pub d0: &'a [[u32; 4]],
    pub wlist: &'a [u32],
    pub koff: &'a [u32],
    pub n_static: u32,
    pub static_kids: u32,
}

/// The W tables the stage reads and appends to (static part filled, capacity `cap_w` W nodes and `cap_k` kid entries).
pub struct Tables {
    pub wrec: Vec<[u32; 4]>,
    pub winfo: Vec<[u32; 4]>,
    pub wleaf: Vec<[u32; 4]>,
    pub wkids: Vec<u32>,
    pub wkaux: Vec<u32>,
    pub wenv: Vec<u32>,
    pub winst: Vec<[u32; 2]>,
    pub cw: u32,
    pub ck: u32,
    /// Overflow bits (512: an instance did not fit).
    pub status: u32,
}

/// Most steps one thread took at each fuel site (indexed like `fuel::SITES`), and the loop exits that ran out.
pub struct Steps {
    pub max: Vec<u32>,
    pub out: u32,
}

impl Steps {
    pub fn new() -> Steps {
        Steps { max: vec![0; SITES.len()], out: 0 }
    }

    /// One more step at `site` (`f` counts them); false when the site's budget is spent (the kernel leaves the loop).
    pub fn step(&mut self, site: usize, f: &mut u32) -> bool {
        *f += 1;
        if *f > SITES[site].1.budget() {
            self.out += 1;
            return false;
        }
        self.max[site] = self.max[site].max(*f);
        true
    }

    /// The maximum at the site named `name`.
    pub fn at(&self, name: &str) -> u32 {
        self.max[crate::fuel::site(name)]
    }
}

/// A use site's template: static W nodes `wl..wl + sz` with `kk` kid entries; `root` the alias body's W node (NONE
/// for an ADT); `ext` when it starts at the first missing default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Template {
    pub wl: u32,
    pub sz: u32,
    pub kk: u32,
    pub root: u32,
    pub ext: bool,
}

struct Cx<'a> {
    s: &'a Static<'a>,
    st: &'a mut Steps,
    // Fuel site indices: [INST_BODY, INST_BIN, INST_COPY, INST_KIDS, INST_PARAMS, INST_SCAN, FIND_CHILD, LAST_CHILD]
    si: [usize; 8],
}

impl Cx<'_> {
    fn find_child(&mut self, n: u32, kind: u16) -> u32 {
        let (mut c, end, mut f) = (n + 1, n + self.s.size[n as usize], 0);
        while c < end && self.st.step(self.si[6], &mut f) {
            if ast::kind_of(self.s.head[c as usize]) == kind {
                return c;
            }
            c += self.s.size[c as usize];
        }
        NONE
    }

    fn last_child(&mut self, n: u32) -> u32 {
        let (mut c, end, mut last, mut f) = (n + 1, n + self.s.size[n as usize], NONE, 0);
        while c < end && self.st.step(self.si[7], &mut f) {
            last = c;
            c += self.s.size[c as usize];
        }
        last
    }

    /// First static W node at or after `lo` whose arena node is at or after `key` (the end of a subtree).
    fn w_end(&mut self, mut lo: u32, key: u32) -> u32 {
        let (mut hi, mut f) = (self.s.n_static, 0);
        while lo < hi && self.st.step(self.si[1], &mut f) {
            let mid = (lo + hi) >> 1;
            if self.s.wlist[mid as usize] < key { lo = mid + 1 } else { hi = mid };
        }
        lo
    }

    /// Kid entries of the static W nodes `wl..end`.
    fn kid_entries(&self, wl: u32, end: u32) -> u32 {
        let hi = if end < self.s.n_static { self.s.koff[end as usize] } else { self.s.static_kids };
        hi - self.s.koff[wl as usize]
    }

    /// The W node range of the missing defaults from parameter `an` of owner `dn` (`Self` not counted), if they
    /// mention a parameter or `Self` (not as a whole default) and no unevaluated const expression.
    fn defaults_range(&mut self, wrec: &[[u32; 4]], wleaf: &[[u32; 4]], dn: u32, an: u32) -> Option<(u32, u32)> {
        let g = self.find_child(dn, ast::GENERICS);
        if g == NONE {
            return None;
        }
        let (mut c, end, mut rank, mut dflt, mut f) = (g + 1, g + self.s.size[g as usize], 0, NONE, 0);
        while c < end && self.st.step(self.si[4], &mut f) {
            let k = ast::kind_of(self.s.head[c as usize]);
            if k == ast::TYPE_PARAM || k == ast::CONST_PARAM {
                if rank == an {
                    if ast::flags_of(self.s.head[c as usize]) & ast::F_HAS_DEFAULT != 0 {
                        dflt = self.last_child(c);
                    }
                    break;
                }
                rank += 1;
            }
            c += self.s.size[c as usize];
        }
        if dflt == NONE || self.s.wpos[dflt as usize] == NONE {
            return None;
        }
        let wl = self.s.wpos[dflt as usize];
        let we = self.w_end(wl, end);
        let (mut mention, mut f) = (false, 0);
        for x in wl..we {
            if !self.st.step(self.si[5], &mut f) {
                break;
            }
            let r = wrec[x as usize];
            if r[3] == op::ARRAY_LEN || r[3] == op::CONST_ARG {
                match wleaf[x as usize][0] {
                    2 => mention = true,
                    1 | 4 | 5 => {}
                    _ => return None,
                }
                continue;
            }
            let p = if r[3] == op::PATH { self.s.ppos[r[0] as usize] } else { NONE };
            if p == NONE {
                continue;
            }
            let re = self.s.pres[p as usize];
            if res::class(re) == res::SELF_TY_PARAM {
                let up = self.s.parent[r[0] as usize];
                mention |= up == NONE || ast::kind_of(self.s.head[up as usize]) != ast::TYPE_PARAM;
            } else if res::class(re) == res::DEF {
                let kind = self.s.d0[res::payload(re) as usize][1] & 0xFF;
                mention |= kind == dk::TY_PARAM || kind == dk::CONST_PARAM;
            }
        }
        mention.then_some((wl, we))
    }

    /// The template of W node `w`, or None if it is no use site (`inst_template` in `inst.metal`).
    fn template_in(&mut self, t: &Tables, w: u32) -> Option<Template> {
        let (r, info) = (t.wrec[w as usize], t.winfo[w as usize]);
        let is_bound = r[3] == op::BOUND || r[3] == op::TRAITREF;
        let alias = !is_bound && info[2] == 7;
        if is_bound {
            if info[2] != 0 {
                return None;
            }
        } else if r[3] != op::PATH || (!alias && (info[2] != 0 || info[0] >> 28 != 0)) {
            return None;
        }
        let p = self.s.ppos[r[0] as usize];
        if p == NONE || res::class(self.s.pres[p as usize]) != res::DEF {
            return None;
        }
        let d = self.s.d0[res::payload(self.s.pres[p as usize]) as usize];
        let (dn, kind, an) = (d[0], d[1] & 0xFF, if is_bound { info[1] } else { info[0] });
        if alias {
            let (mut ch, end, mut body, mut f) = (dn + 1, dn + self.s.size[dn as usize], NONE, 0);
            while ch < end && self.st.step(self.si[0], &mut f) {
                if (ast::TY_PATH..=ast::TY_TYPEOF).contains(&ast::kind_of(self.s.head[ch as usize])) {
                    body = ch;
                }
                ch += self.s.size[ch as usize];
            }
            if body == NONE || self.s.wpos[body as usize] == NONE {
                return None;
            }
            let bw = self.s.wpos[body as usize];
            let be = self.w_end(bw, body + self.s.size[body as usize]);
            let wl = self.defaults_range(&t.wrec, &t.wleaf, dn, an).map_or(bw, |(wl, _)| wl);
            return Some(Template { wl, sz: be - wl, kk: self.kid_entries(wl, be), root: bw, ext: wl != bw });
        }
        if !is_bound && !matches!(kind, dk::STRUCT | dk::UNION | dk::ENUM) {
            return None;
        }
        let (wl, we) = self.defaults_range(&t.wrec, &t.wleaf, dn, an)?;
        Some(Template { wl, sz: we - wl, kk: self.kid_entries(wl, we), root: NONE, ext: true })
    }
}

/// Runs `rounds` instance rounds over `t` (whose first `s.n_static` W nodes and `s.static_kids` kid entries are the
/// static tables) with capacities `cap_w`, `cap_k`; returns the most steps per site.
pub fn run(s: &Static, t: &mut Tables, rounds: usize, cap_w: u32, cap_k: u32) -> Steps {
    let f = crate::fuel::site;
    let si = [
        f("INST_BODY"), f("INST_BIN"), f("INST_COPY"), f("INST_KIDS"),
        f("INST_PARAMS"), f("INST_SCAN"), f("FIND_CHILD"), f("LAST_CHILD"),
    ];
    let mut st = Steps::new();
    let mut cx = Cx { s, st: &mut st, si };
    t.cw = s.n_static;
    t.ck = s.static_kids;
    t.status = 0;
    t.wenv[..s.n_static as usize].fill(0);
    t.winst.fill([NONE, NONE]);
    let mut first = 0u32;
    for _ in 0..rounds {
        let (cw, ck) = (t.cw, t.ck);
        // ty_inst_size, then the two scans.
        let mut tpl = vec![None; cw as usize];
        let (mut ioff_s, mut ioff_k) = (vec![0u32; cw as usize], vec![0u32; cw as usize]);
        let (mut ts, mut tk) = (0u32, 0u32);
        for w in 0..cw {
            let x = if w >= first { cx.template_in(t, w) } else { None };
            ioff_s[w as usize] = ts;
            ioff_k[w as usize] = tk;
            if let Some(x) = x {
                ts += x.sz;
                tk += x.kk;
            }
            tpl[w as usize] = x;
        }
        // ty_inst_copy: one thread per use site.
        for w in 0..cw {
            let Some(x) = tpl[w as usize].filter(|x| x.sz != 0) else { continue };
            let (base, kb) = (cw + ioff_s[w as usize], ck + ioff_k[w as usize]);
            if base + x.sz > cap_w || kb + x.kk > cap_k {
                t.status |= 512;
                continue;
            }
            let kid_rel0 = t.wrec[x.wl as usize][1];
            let mut fj = 0;
            for j in 0..x.sz {
                if !cx.st.step(si[2], &mut fj) {
                    break;
                }
                let (tn, nw) = (x.wl + j, base + j);
                let r = t.wrec[tn as usize];
                let k0 = kb + (r[1] - kid_rel0);
                t.wrec[nw as usize] = [r[0], k0, r[2], r[3]];
                t.winfo[nw as usize] = t.winfo[tn as usize];
                t.wleaf[nw as usize] = t.wleaf[tn as usize];
                t.wenv[nw as usize] = w + 1;
                t.winst[nw as usize] = [NONE, NONE];
                let mut fi = 0;
                for i in 0..r[2] {
                    if !cx.st.step(si[3], &mut fi) {
                        break;
                    }
                    let delta = t.wkids[(r[1] + i) as usize] as i32;
                    let target = tn as i32 + delta;
                    let inside = target >= x.wl as i32 && target < (x.wl + x.sz) as i32;
                    t.wkids[(k0 + i) as usize] = if inside { delta as u32 } else { (target - nw as i32) as u32 };
                    t.wkaux[(k0 + i) as usize] = t.wkaux[(r[1] + i) as usize];
                }
            }
            let root = if x.root == NONE { NONE } else { base + (x.root - x.wl) };
            t.winst[w as usize] = [root, if x.ext { base - x.wl } else { NONE }];
        }
        // ty_inst_commit.
        first = cw;
        if cw + ts <= cap_w && ck + tk <= cap_k {
            t.cw = cw + ts;
            t.ck = ck + tk;
        }
    }
    st
}

/// Runs the twin on the static tables of a lowering run `l` (arena `head`/`size`/`parent`, resolver `pres`/`d0`) and compares
/// what it appends with what the kernels appended. Returns the twin's per-site maxima, or the first difference.
pub fn compare(
    l: &crate::Lowered,
    head: &[u32],
    size: &[u32],
    parent: &[u32],
    pres: &[u32],
    d0: &[[u32; 4]],
) -> Result<(Steps, Tables), String> {
    let st = l.inst_st.as_slice()[0];
    let (ns, nk) = (st[0], st[1]);
    let (cap_w, cap_k) = (l.lim.nwt(), l.lim.kt());
    let s = Static {
        head,
        parent,
        size,
        wpos: l.wpos.as_slice(),
        ppos: l.ppos.as_slice(),
        pres,
        d0,
        wlist: l.wlist.as_slice(),
        koff: l.koff.as_slice(),
        n_static: ns,
        static_kids: nk,
    };
    let part = |v: &[[u32; 4]]| {
        let mut x = v[..ns as usize].to_vec();
        x.resize(cap_w, [0; 4]);
        x
    };
    let kids = |v: &[u32]| {
        let mut x = v[..nk as usize].to_vec();
        x.resize(cap_k, 0);
        x
    };
    let mut t = Tables {
        wrec: part(l.wrec.as_slice()),
        winfo: part(l.winfo.as_slice()),
        wleaf: part(l.wleaf.as_slice()),
        wkids: kids(l.wkids.as_slice()),
        wkaux: kids(l.wkaux.as_slice()),
        wenv: vec![0; cap_w],
        winst: vec![[0; 2]; cap_w],
        cw: 0,
        ck: 0,
        status: 0,
    };
    let steps = run(&s, &mut t, crate::INST_ROUNDS, cap_w as u32, cap_k as u32);
    if steps.out != 0 {
        return Err(format!("{} twin loops ran out of fuel", steps.out));
    }
    let (cw, ck) = (l.cw.as_slice()[0], l.ck.as_slice()[0]);
    if (t.cw, t.ck, t.status) != (cw, ck, 0) {
        return Err(format!("counts: twin ({}, {}, status {}), kernels ({cw}, {ck})", t.cw, t.ck, t.status));
    }
    let (cw, ck) = (cw as usize, ck as usize);
    fn leaf3(v: &[[u32; 4]]) -> Vec<[u32; 3]> {
        v.iter().map(|x| [x[0], x[1], x[2]]).collect()
    }
    fn first<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
        a.iter().zip(b).position(|(x, y)| x != y)
    }
    let diffs = [
        ("wrec", first(&l.wrec.as_slice()[..cw], &t.wrec[..cw])),
        ("winfo", first(&l.winfo.as_slice()[..cw], &t.winfo[..cw])),
        // Word 3 of a holder's leaf is its binder signature, which the binder stage writes after the instances.
        ("wleaf", first(&leaf3(&l.wleaf.as_slice()[..cw]), &leaf3(&t.wleaf[..cw]))),
        ("wkids", first(&l.wkids.as_slice()[..ck], &t.wkids[..ck])),
        ("wkaux", first(&l.wkaux.as_slice()[..ck], &t.wkaux[..ck])),
        ("wenv", first(&l.wenv.as_slice()[..cw], &t.wenv[..cw])),
        ("winst", first(&l.winst.as_slice()[..cw], &t.winst[..cw])),
    ];
    match diffs.iter().find(|d| d.1.is_some()) {
        Some((name, Some(i))) => Err(format!("{name} differs from the twin's at {i}")),
        _ => Ok((steps, t)),
    }
}
