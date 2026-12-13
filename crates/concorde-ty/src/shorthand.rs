//! CPU twin of the trait refs the associated type shorthand builds (GPU safety rule 0): the `[Self, args..]` list of
//! the trait that owns the item of a type-relative or qualified path (`ty_step_a`, `shaders/lower.metal`, `mode != 0`:
//! `<T as Tr<..>>::Name`, `P::Name`, `Self::Name`) and of a projection bound (`put_projection`, `shaders/preds.metal`:
//! `P: Tr<.., Name = X>`), through the supertrait hops. In the kernels' shape: per argument a walk back through the
//! hops to the argument of the starting ref it is; the arguments are read where they are, never copied into an array
//! (the kernels had arrays of 16, and a trait ref with more arguments lost the rest without a word). The same loops
//! count the same fuel sites (`inst::Steps`). `compare` runs it over every shorthand W node of a lowering and checks the
//! kernel's alias types (`tests/shorthand.rs`: a 20-argument trait, and the std graph).

use crate::consts::{CONST_TAG, NONE, UNSET, ck, err, op, tf, tk, ty};
use crate::inst::Steps;

/// The parameter index a hop's argument `e` names (`Self` is 0), `NONE` for any other type or const (`hop_param`,
/// `shaders/assoc.metal`).
pub fn hop_param(ents: &[[u32; 4]], pool: &[u32], e: u32) -> u32 {
    if e & CONST_TAG != 0 {
        let c = (e & !CONST_TAG) as usize;
        return if pool[c] == ck::PARAM { pool[c + 1] } else { NONE };
    }
    let x = ents[e as usize];
    if x[0] == tk::PARAM { x[1] } else { NONE }
}

/// What a hop's argument `e` that names no parameter maps to: itself, or the shorthand error if a parameter is inside
/// it (`hop_other`).
pub fn hop_other(ents: &[[u32; 4]], e: u32) -> u32 {
    if e & CONST_TAG == 0 && ents[e as usize][3] & tf::HAS_PARAM != 0 { ty::ERR0 + err::ASSOC_SHORTHAND } else { e }
}

/// Argument `i` of the trait ref the hops lead to: `hl[h]` is hop `h`'s list (`[Self, args..]` of a super bound,
/// speaking of the sub-trait's parameters), the walk starts from a ref of `n0` arguments. `Ok(k)`: argument `k` of
/// the starting ref; `Err(t)`: the type a hop writes there itself. `None`: out of fuel.
pub fn walk_back(
    ents: &[[u32; 4]],
    pool: &[u32],
    i: u32,
    n0: u32,
    hl: &[u32],
    st: &mut Steps,
    site: Option<usize>,
) -> Option<Result<u32, u32>> {
    let (mut idx, mut f) = (i, 0);
    for h in (1..=hl.len()).rev() {
        if let Some(site) = site
            && !st.step(site, &mut f)
        {
            return None;
        }
        if idx == 0 {
            continue;
        }
        let nb = if h == 1 { n0 } else { pool[hl[h - 2] as usize - 1] };
        let a = pool[(hl[h - 1] + idx) as usize];
        let k = hop_param(ents, pool, a);
        if k == NONE {
            return Some(Err(hop_other(ents, a)));
        }
        if k >= nb {
            return Some(Err(ty::ERROR));
        }
        idx = k;
    }
    Some(Ok(idx))
}

/// The room past `ROW_SLACK` over its `nk` kids a shorthand path's row needs (`shorthand_pad`, `shaders/assoc.metal`):
/// the trait ref of the item's trait and the item's own arguments; `ty_kids_count` reserves it as kid entries nobody
/// reads (`Self::Name` in a trait of 9 parameters has no kid for the trait's identity list).
pub fn row_pad(d0: &[[u32; 4]], ginfo: &[[u32; 4]], info: [u32; 4], nk: u32) -> u32 {
    if info[0] >> 28 == 0 || info[2] != 0 || info[1] == NONE {
        return 0;
    }
    let tr = d0[info[1] as usize][3];
    if tr == NONE {
        return 0;
    }
    let need = ginfo[d0[tr as usize][0] as usize][0] + ((info[0] >> 16) & 0xFFF);
    need.saturating_sub(nk + crate::ROW_SLACK as u32)
}

/// The arena and resolver tables `lower_rows` reads besides the lowering's.
pub struct Src<'a> {
    pub parent: &'a [u32],
    pub ppos: &'a [u32],
    pub pres: &'a [u32],
    pub d0: &'a [[u32; 4]],
}

/// The lowering's tables a walk reads.
struct L<'a> {
    ents: &'a [[u32; 4]],
    pool: &'a [u32],
    out: &'a [u32],
    wrec: &'a [[u32; 4]],
    winfo: &'a [[u32; 4]],
    wkids: &'a [u32],
    wenv: &'a [u32],
    winst: &'a [[u32; 2]],
    ginfo: &'a [[u32; 4]],
    gident: &'a [u32],
    pout: &'a [u32],
}

impl L<'_> {
    /// `out` of kid `i` of W node `w` (`out[w + wkids[kid0 + i]]`).
    fn kid(&self, w: u32, kid0: u32, i: u32) -> u32 {
        self.out[w.wrapping_add(self.wkids[(kid0 + i) as usize]) as usize]
    }

    /// `kid_node` (`lower.metal`): a use site's default kids read from the copies.
    fn kid_node(&self, w: u32, kid0: u32, i: u32, dfirst: u32) -> u32 {
        let t = w.wrapping_add(self.wkids[(kid0 + i) as usize]);
        let d = self.winst[w as usize][1];
        if d != NONE && i >= dfirst { t.wrapping_add(d) } else { t }
    }

    /// `env_arg` (`lower.metal`): inside a copy made for use site `u`, the argument for the template owner's parameter
    /// `k`.
    fn env_arg(&self, s: &Src, u: u32, k: u32) -> u32 {
        let (ru, iu) = (self.wrec[u as usize], self.winfo[u as usize]);
        let mut k = k;
        if ru[3] == op::BOUND || ru[3] == op::TRAITREF {
            if k == 0 {
                return match iu[3] {
                    0 => self.kid(u, ru[1], 0),
                    1 => self.pout[s.parent[ru[0] as usize] as usize],
                    2 => ty::SELF_PARAM,
                    _ => ty::ERROR,
                };
            }
            k = iu[0] + k - 1;
        }
        if k >= ru[2] {
            return ty::ERROR;
        }
        let dfirst = if ru[3] == op::BOUND || ru[3] == op::TRAITREF { iu[0] + iu[1] } else { iu[0] };
        self.out[self.kid_node(u, ru[1], k, dfirst) as usize]
    }
}

/// The list `[Self, args.., own args..]` of the alias type `ty_step_a` makes for shorthand W node `w`, as the kernel
/// builds it (`None`: no shorthand, waiting, or the error type).
fn lower_row(t: &L, s: &Src, w: u32, st: &mut Steps, si: &[usize; 4]) -> Option<Vec<u32>> {
    let [node, kid0, nk, wop] = t.wrec[w as usize];
    let info = t.winfo[w as usize];
    let mode = info[0] >> 28;
    if wop != op::PATH || mode == 0 || info[2] != 0 {
        return None;
    }
    let (an_t, nh, an_g) = (info[0] & 0xFF, (info[0] >> 8) & 0xFF, (info[0] >> 16) & 0xFFF);
    let (n0, kp, qself, list) = if mode == 1 || mode == 2 {
        let own_t = t.ginfo[s.d0[info[3] as usize][0] as usize][0];
        (own_t, own_t, t.kid(w, kid0, 0), 0)
    } else {
        let (list, kp) = if mode == 4 {
            let p = s.ppos[node as usize];
            let pay = crate::consts::res::payload(s.pres[p as usize]);
            (t.gident[s.d0[pay as usize][0] as usize], 0)
        } else {
            (t.kid(w, kid0, 0), 1)
        };
        if list == 0 || list == UNSET {
            return None;
        }
        (t.pool[list as usize - 1], kp, 0, list)
    };
    let e = t.wenv[w as usize];
    let (mut u, mut nu) = (NONE, 0);
    if e != 0 && mode >= 3 {
        u = e - 1;
        let ru = t.wrec[u as usize];
        nu = ru[2];
        if ru[3] == op::BOUND || ru[3] == op::TRAITREF {
            nu = 1 + nu - t.winfo[u as usize][0];
        }
        let mut f = 0;
        for i in 0..nu {
            if !st.step(si[0], &mut f) || t.env_arg(s, u, i) == UNSET {
                return None;
            }
        }
    }
    let mut hl = vec![];
    let mut fh = 0;
    for hop in 0..nh {
        if !st.step(si[1], &mut fh) {
            return None;
        }
        let l = t.kid(w, kid0, kp + hop);
        if l == 0 || l == UNSET {
            return None;
        }
        hl.push(l);
    }
    let nfin = hl.last().map_or(n0, |&l| t.pool[l as usize - 1]);
    if nfin + an_g > nk + crate::ROW_SLACK as u32 + row_pad(s.d0, t.ginfo, info, nk) {
        return None;
    }
    let mut row = vec![];
    let mut f = 0;
    for i in 0..nfin {
        if !st.step(si[2], &mut f) {
            return None;
        }
        let v = match walk_back(t.ents, t.pool, i, n0, &hl, st, Some(si[3]))? {
            Err(v) => v,
            Ok(idx) if mode == 1 || mode == 2 => {
                let v = if idx == 0 { qself } else { t.kid(w, kid0, idx) };
                if idx > an_t && v == ty::SELF_PARAM { qself } else { v }
            }
            Ok(idx) => {
                let v = t.pool[(list + idx) as usize];
                if u == NONE {
                    v
                } else {
                    match hop_param(t.ents, t.pool, v) {
                        NONE => hop_other(t.ents, v),
                        k if k < nu => t.env_arg(s, u, k),
                        _ => ty::ERROR,
                    }
                }
            }
        };
        row.push(v);
    }
    for i in 0..an_g {
        row.push(t.kid(w, kid0, kp + nh + i));
    }
    Some(row)
}

/// Every shorthand W node of lowering `l`: the alias type the kernel made against the twin's list. Returns the number
/// compared and the most steps the walks took; `Err` lists the differences.
pub fn compare(l: &crate::Lowered, s: &Src) -> Result<(usize, Steps), String> {
    let t = L {
        ents: l.interner.ents.as_slice(),
        pool: l.interner.pool.as_slice(),
        out: l.out.as_slice(),
        wrec: l.wrec.as_slice(),
        winfo: l.winfo.as_slice(),
        wkids: l.wkids.as_slice(),
        wenv: l.wenv.as_slice(),
        winst: l.winst.as_slice(),
        ginfo: l.ginfo.as_slice(),
        gident: l.gident.as_slice(),
        pout: l.pout.as_slice(),
    };
    let site = crate::fuel::site;
    let si = [site("PROJ_ENV"), site("PROJ_HOPS"), site("PROJ_ARGS"), site("PROJ_BACK")];
    let mut st = Steps::new();
    let (mut n, mut bad) = (0, vec![]);
    let kcount = l.kcount.as_slice();
    // The static W nodes' kid counts: the kids plus the room `row_pad` asks for.
    let n_static = l.inst_st.as_slice()[0][0];
    for w in 0..n_static {
        let [_, _, nk, wop] = t.wrec[w as usize];
        let pad = if wop == op::PATH { row_pad(s.d0, t.ginfo, t.winfo[w as usize], nk) } else { 0 };
        if kcount[w as usize] != nk + pad {
            bad.push(format!("W {w}: kid count {} twin {} + {pad}", kcount[w as usize], nk));
        }
    }
    for w in 0..l.cw.as_slice()[0] {
        let o = t.out[w as usize];
        if o == UNSET || o & CONST_TAG != 0 || t.ents[o as usize][0] != tk::ALIAS_PROJ {
            continue;
        }
        let Some(row) = lower_row(&t, s, w, &mut st, &si) else { continue };
        let lid = t.ents[o as usize][2];
        let got = &t.pool[lid as usize..lid as usize + t.pool[lid as usize - 1] as usize];
        n += 1;
        if got != row.as_slice() {
            bad.push(format!("W {w} (node {}): gpu {got:x?} twin {row:x?}", t.wrec[w as usize][0]));
        }
    }
    if bad.is_empty() {
        Ok((n, st))
    } else {
        Err(format!("{} of {n} shorthand types differ:\n{}", bad.len(), bad[..bad.len().min(20)].join("\n")))
    }
}
