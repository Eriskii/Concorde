//! CPU twin of the instance stage (`shaders/inst.metal`; GPU safety rule 0), in the kernels' shape: per round one
//! "thread" per W node sizes its instance, an exclusive scan places the copies, one thread per use site copies its
//! template, and a commit grows the counts. The same loops count the same fuel sites, so the twin's tables equal the
//! kernels' word for word (`concorde-front/tests/inst_twin.rs`) and its per-site maxima are the measurements the
//! budgets come from.
//!
//! A *use site* is a path W node that gets a private copy of a *template*, a range of static W nodes whose parameter
//! paths then read the use site's arguments (`wenv`):
//! * a type alias with parameters: the alias body; when a missing argument's default mentions a parameter
//!   (`type A<R, O = <R as Rd>::Off> = ..` used as `A<X>`), the range from that default to the end of the body;
//! * a struct, union or enum whose missing arguments' defaults mention a parameter (gimli's
//!   `UnitHeader<R, Offset = <R as Reader>::Offset>` used as `UnitHeader<R>`): the range of those defaults;
//! * a trait bound or an impl's trait ref whose missing arguments' defaults mention a parameter or `Self` (other than
//!   a default that is just `Self`, which the lowering gives the bound's self type without a copy): `Program:
//!   LineProgram<R>` with `Offset = <R as Reader>::Offset`, `Try: FromResidual` with `R = <Self as Try>::Residual`.
//!   Inside the copy, `Self` is the bound's self type and the trait's parameter `k` its argument `k`.
//!
//! `winst[u] = (copy of the alias body | NONE, offset | NONE)`: with an offset, the use site reads its missing
//! arguments from the copies of the defaults (`kid + offset`) instead of the static defaults (which speak of the
//! item's own parameters); so does a parameter path inside the copy that names a defaulted parameter.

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

struct Sites {
    body: usize,
    bin: usize,
    copy: usize,
    kids: usize,
    params: usize,
    scan: usize,
    find_child: usize,
    last_child: usize,
}

impl Sites {
    fn get() -> Sites {
        let s = crate::fuel::site;
        Sites {
            body: s("INST_BODY"),
            bin: s("INST_BIN"),
            copy: s("INST_COPY"),
            kids: s("INST_KIDS"),
            params: s("INST_PARAMS"),
            scan: s("INST_SCAN"),
            find_child: s("FIND_CHILD"),
            last_child: s("LAST_CHILD"),
        }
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

fn is_ty_kind(k: u16) -> bool {
    (ast::TY_PATH..=ast::TY_TYPEOF).contains(&k)
}

fn find_child(s: &Static, n: u32, kind: u16, st: &mut Steps, si: &Sites) -> u32 {
    let (mut c, end, mut f) = (n + 1, n + s.size[n as usize], 0);
    while c < end {
        if !st.step(si.find_child, &mut f) {
            break;
        }
        if ast::kind_of(s.head[c as usize]) == kind {
            return c;
        }
        c += s.size[c as usize];
    }
    NONE
}

fn last_child(s: &Static, n: u32, st: &mut Steps, si: &Sites) -> u32 {
    let (mut c, end, mut last, mut f) = (n + 1, n + s.size[n as usize], NONE, 0);
    while c < end {
        if !st.step(si.last_child, &mut f) {
            break;
        }
        last = c;
        c += s.size[c as usize];
    }
    last
}

/// First static W node at or after `lo` whose arena node is at or after `key` (the end of a subtree).
fn w_end(s: &Static, lo: u32, key: u32, st: &mut Steps, si: &Sites) -> u32 {
    let (mut lo, mut hi, mut f) = (lo, s.n_static, 0);
    while lo < hi {
        if !st.step(si.bin, &mut f) {
            break;
        }
        let mid = (lo + hi) >> 1;
        if s.wlist[mid as usize] < key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Kid entries of the static W nodes `wl..end`.
fn kid_entries(s: &Static, wl: u32, end: u32) -> u32 {
    let hi = if end < s.n_static { s.koff[end as usize] } else { s.static_kids };
    hi - s.koff[wl as usize]
}

/// The W node of the default of parameter `an` of owner `dn` (`Self` not counted) and the end of the generics' W nodes,
/// if `dn` has such a parameter (one that the use site leaves out) and its default and the later ones mention a
/// parameter or `Self` (not as a whole default) and no const expression (a const argument or array length that is a
/// literal or a path is copied, and a path naming a const parameter reads the use site's argument in the copy; an
/// expression reads the item's own const parameters, not the use site's).
fn defaults_range(
    s: &Static,
    wrec: &[[u32; 4]],
    wleaf: &[[u32; 4]],
    dn: u32,
    an: u32,
    st: &mut Steps,
    si: &Sites,
) -> Option<(u32, u32)> {
    let g = find_child(s, dn, ast::GENERICS, st, si);
    if g == NONE {
        return None;
    }
    let (mut c, end, mut rank, mut dflt, mut f) = (g + 1, g + s.size[g as usize], 0, NONE, 0);
    while c < end {
        if !st.step(si.params, &mut f) {
            break;
        }
        let k = ast::kind_of(s.head[c as usize]);
        if k == ast::TYPE_PARAM || k == ast::CONST_PARAM {
            if rank == an {
                if ast::flags_of(s.head[c as usize]) & ast::F_HAS_DEFAULT != 0 {
                    dflt = last_child(s, c, st, si);
                }
                break;
            }
            rank += 1;
        }
        c += s.size[c as usize];
    }
    if dflt == NONE || s.wpos[dflt as usize] == NONE {
        return None;
    }
    let wl = s.wpos[dflt as usize];
    let we = w_end(s, wl, end, st, si);
    let (mut mention, mut f) = (false, 0);
    for x in wl..we {
        if !st.step(si.scan, &mut f) {
            break;
        }
        let r = wrec[x as usize];
        if r[3] == op::ARRAY_LEN || r[3] == op::CONST_ARG {
            // 1, 4: a literal; 2: a path, which in the copy reads the use site's const argument (`T = [u8; N]`).
            match wleaf[x as usize][0] {
                2 => mention = true,
                1 | 4 => {}
                _ => return None,
            }
            continue;
        }
        if r[3] != op::PATH {
            continue;
        }
        let p = s.ppos[r[0] as usize];
        if p == NONE {
            continue;
        }
        let re = s.pres[p as usize];
        if res::class(re) == res::SELF_TY_PARAM {
            let up = s.parent[r[0] as usize];
            mention |= up == NONE || ast::kind_of(s.head[up as usize]) != ast::TYPE_PARAM;
        } else if res::class(re) == res::DEF {
            let kind = s.d0[res::payload(re) as usize][1] & 0xFF;
            mention |= kind == dk::TY_PARAM || kind == dk::CONST_PARAM;
        }
    }
    mention.then_some((wl, we))
}

/// The template of W node `w`, or None if it is no use site (`inst_template` in `inst.metal`).
pub fn template(
    s: &Static,
    wrec: &[[u32; 4]],
    winfo: &[[u32; 4]],
    wleaf: &[[u32; 4]],
    w: u32,
    st: &mut Steps,
) -> Option<Template> {
    template_in(s, wrec, winfo, wleaf, w, st, &Sites::get())
}

fn template_in(
    s: &Static,
    wrec: &[[u32; 4]],
    winfo: &[[u32; 4]],
    wleaf: &[[u32; 4]],
    w: u32,
    st: &mut Steps,
    si: &Sites,
) -> Option<Template> {
    let (r, info) = (wrec[w as usize], winfo[w as usize]);
    if r[3] == op::BOUND || r[3] == op::TRAITREF {
        // info = (first explicit arg in kids, explicit count, error, self code); the path resolves to the trait.
        let p = s.ppos[r[0] as usize];
        if info[2] != 0 || p == NONE || res::class(s.pres[p as usize]) != res::DEF {
            return None;
        }
        let dn = s.d0[res::payload(s.pres[p as usize]) as usize][0];
        let (wl, we) = defaults_range(s, wrec, wleaf, dn, info[1], st, si)?;
        return Some(Template { wl, sz: we - wl, kk: kid_entries(s, wl, we), root: NONE, ext: true });
    }
    if r[3] != op::PATH {
        return None;
    }
    let alias = info[2] == 7;
    // A plain path (no qualified self, no unresolved tail) without an error has info (explicit args, 0, 0, 0).
    if !alias && (info[2] != 0 || info[0] >> 28 != 0) {
        return None;
    }
    let p = s.ppos[r[0] as usize];
    if p == NONE || res::class(s.pres[p as usize]) != res::DEF {
        return None;
    }
    let d = s.d0[res::payload(s.pres[p as usize]) as usize];
    let (dn, kind, an) = (d[0], d[1] & 0xFF, info[0]);
    if alias {
        let (mut ch, end, mut body, mut f) = (dn + 1, dn + s.size[dn as usize], NONE, 0);
        while ch < end {
            if !st.step(si.body, &mut f) {
                break;
            }
            if is_ty_kind(ast::kind_of(s.head[ch as usize])) {
                body = ch;
            }
            ch += s.size[ch as usize];
        }
        if body == NONE || s.wpos[body as usize] == NONE {
            return None;
        }
        let bw = s.wpos[body as usize];
        let be = w_end(s, bw, body + s.size[body as usize], st, si);
        let wl = match defaults_range(s, wrec, wleaf, dn, an, st, si) {
            Some((wl, _)) => wl,
            None => bw,
        };
        return Some(Template { wl, sz: be - wl, kk: kid_entries(s, wl, be), root: bw, ext: wl != bw });
    }
    if kind != dk::STRUCT && kind != dk::UNION && kind != dk::ENUM {
        return None;
    }
    let (wl, we) = defaults_range(s, wrec, wleaf, dn, an, st, si)?;
    Some(Template { wl, sz: we - wl, kk: kid_entries(s, wl, we), root: NONE, ext: true })
}

/// Runs `rounds` instance rounds over `t` (whose first `s.n_static` W nodes and `s.static_kids` kid entries are the
/// static tables) with capacities `cap_w`, `cap_k`; returns the most steps per site.
pub fn run(s: &Static, t: &mut Tables, rounds: usize, cap_w: u32, cap_k: u32) -> Steps {
    let si = Sites::get();
    let mut st = Steps::new();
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
            let x = if w >= first { template_in(s, &t.wrec, &t.winfo, &t.wleaf, w, &mut st, &si) } else { None };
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
            let Some(x) = tpl[w as usize] else { continue };
            if x.sz == 0 {
                continue;
            }
            let base = cw + ioff_s[w as usize];
            let kb = ck + ioff_k[w as usize];
            if base + x.sz > cap_w || kb + x.kk > cap_k {
                t.status |= 512;
                continue;
            }
            let kid_rel0 = t.wrec[x.wl as usize][1];
            let mut fj = 0;
            for j in 0..x.sz {
                if !st.step(si.copy, &mut fj) {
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
                    if !st.step(si.kids, &mut fi) {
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
