//! CPU version, part 3: header paths (`shaders/paths.metal`).

use super::build::Arena;
use super::entries::seg_word;
use super::tables::{St, Tables};
use crate::consts::{NONE, NS_TYPE, NS_VALUE, dk, pf, res, seg};
use concorde_syntax::ast as k;

fn generics_lookup(a: &Arena, t: &Tables, def: u32, ns: u32, name: u32) -> u32 {
    let g = a.find_child(t.defs[def as usize].node, k::GENERICS as u32);
    if g == NONE {
        return 0;
    }
    let end = g + a.size[g as usize];
    let mut c = g + 1;
    while c < end {
        let kk = a.kind(c);
        if ((kk == k::TYPE_PARAM as u32 && ns == NS_TYPE) || (kk == k::CONST_PARAM as u32 && ns == NS_VALUE))
            && a.payload[c as usize] == name
        {
            let d = t.def_of[c as usize];
            if d != NONE {
                return res::def(d);
            }
        }
        c = c.saturating_add(a.size[c as usize].max(1));
    }
    0
}

use crate::twin::paths::has_generics;

fn self_res(t: &Tables, d: u32) -> u32 {
    let mut x = d;
    while x != NONE {
        match t.defs[x as usize].kind {
            dk::MOD => return 0,
            dk::IMPL | dk::STRUCT | dk::ENUM | dk::UNION => return res::make(res::SELF_TY_ALIAS, x),
            dk::TRAIT | dk::TRAIT_ALIAS => return res::make(res::SELF_TY_PARAM, x),
            _ => {}
        }
        x = t.defs[x as usize].parent;
    }
    0
}

struct Out {
    res: u32,
    rest: u32,
    flags: u32,
}

#[allow(clippy::too_many_arguments)]
fn resolve_segs(a: &Arena, t: &Tables, d: u32, m: u32, cr: u32, sw: &[u32], ns_last: u32, ed_idx: u32) -> Out {
    let n = sw.len();
    let err = |rest: usize, flags: u32| Out { res: res::make(res::ERR, 0), rest: rest as u32, flags };
    if n == 0 {
        return err(0, pf::UNRESOLVED);
    }
    let (mut cur, mut r) = (NONE, 0u32);
    let mut i;
    let mut flags = 0;
    let w = sw[0];
    if w == seg::SELF_TY {
        r = self_res(t, d);
        if n == 1 && ns_last == NS_VALUE && res::class(r) == res::SELF_TY_ALIAS {
            r = res::make(res::SELF_CTOR, res::payload(r));
        }
        i = 1;
    } else if w == seg::ROOT {
        if n < 2 {
            return err(n, pf::UNRESOLVED);
        }
        let c2 = if ed_idx == 0 { cr } else { t.ext_find(cr, sw[1]) };
        if c2 == NONE || sw[1] >= seg::SPECIAL {
            return err(n - 1, pf::UNRESOLVED);
        }
        i = if ed_idx == 0 { 1 } else { 2 };
        r = res::def(t.croot_def[c2 as usize]);
        cur = t.croot[c2 as usize];
    } else if w == seg::CRATE || w & 0xFF00_0000 == seg::DOLLAR {
        let kk = if w == seg::CRATE { cr } else { w & 0xFF_FFFF };
        r = res::def(t.croot_def[kk as usize]);
        cur = t.croot[kk as usize];
        i = 1;
    } else if w == seg::SELF_MOD || w == seg::SUPER {
        cur = m;
        let mut kq = 0;
        while kq < n && (sw[kq] == seg::SELF_MOD || sw[kq] == seg::SUPER) {
            if sw[kq] == seg::SUPER {
                let p = t.cont_module[cur as usize];
                if p == NONE {
                    return err(n - kq, pf::UNRESOLVED);
                }
                cur = p;
            }
            kq += 1;
        }
        i = kq;
        r = res::def(t.conts[cur as usize]);
    } else {
        if w >= seg::SPECIAL {
            return err(n, pf::UNRESOLVED);
        }
        let ns0 = if n == 1 { ns_last } else { NS_TYPE };
        let mut x = d;
        while r == 0 && x != NONE {
            let kd = t.defs[x as usize].kind;
            if kd == dk::MOD {
                break;
            }
            if has_generics(kd) {
                r = generics_lookup(a, t, x, ns0, w);
            }
            x = t.defs[x as usize].parent;
        }
        if r == 0 {
            let l = t.lex_lookup(m, cr, ns0, w, NONE, [NONE; 3]);
            if l.st == St::Found {
                r = l.res;
                if l.ambig {
                    flags |= pf::AMBIGUOUS;
                }
            }
        }
        if r == 0 {
            return err(n, flags | pf::UNRESOLVED);
        }
        i = 1;
    }
    if r == 0 {
        return err(n - i, flags | pf::UNRESOLVED);
    }
    if cur == NONE && res::class(r) == res::DEF {
        cur = t.defs[res::payload(r) as usize].cidx;
    }
    let mut rest = 0;
    while i < n {
        if cur == NONE {
            rest = n - i;
            break;
        }
        let wi = sw[i];
        if wi >= seg::SPECIAL {
            r = res::make(res::ERR, 0);
            flags |= pf::UNRESOLVED;
            rest = n - i;
            break;
        }
        let ns_i = if i == n - 1 { ns_last } else { NS_TYPE };
        let l = t.look_in(cur, ns_i, wi, NONE, [NONE; 3], m);
        if l.st != St::Found {
            // Edition 2015 `::krate::...` (e.g. `::core::option::Option` emitted by an Edition 2018+ macro into
            // an Edition 2015 crate): crate root first, then extern prelude fallback.
            if i == 1 && w == seg::ROOT && ed_idx == 0 && (n > 2 || ns_last == NS_TYPE) {
                let c2 = t.ext_find(cr, wi);
                if c2 != NONE {
                    r = res::def(t.croot_def[c2 as usize]);
                    cur = t.croot[c2 as usize];
                    i += 1;
                    continue;
                }
            }
            if t.cont_kind[cur as usize] == dk::ENUM {
                rest = n - i;
                break;
            }
            r = res::make(res::ERR, 0);
            flags |= pf::UNRESOLVED;
            rest = n - i;
            break;
        }
        if !t.accessible(l.vis, m) {
            flags |= pf::PRIVATE;
        }
        if l.ambig {
            flags |= pf::AMBIGUOUS;
        }
        r = l.res;
        cur = if res::class(r) == res::DEF { t.defs[res::payload(r) as usize].cidx } else { NONE };
        i += 1;
    }
    // rustc's primitive fallback (`resolve_qpath`): a path to a module in type position, or a failed path in type
    // position or of several segments, whose first segment is a primitive type's name is that primitive.
    let to_mod = rest == 0 && res::class(r) == res::DEF && t.defs[res::payload(r) as usize].kind == dk::MOD;
    let failed = flags & pf::UNRESOLVED != 0;
    if sw[0] < seg::SPECIAL && ((to_mod && ns_last == NS_TYPE) || (failed && (ns_last == NS_TYPE || n > 1))) {
        let pr = t.prim_of(sw[0]);
        if pr != 0 {
            r = pr;
            rest = n - 1;
            flags &= !pf::UNRESOLVED;
        }
    }
    Out { res: r, rest: rest as u32, flags }
}

pub fn resolve(a: &Arena, t: &Tables, paths: &[u32]) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::with_capacity(paths.len());
    for &node in paths {
        // Enclosing def or FILE, and whether the path is inside a body, or in the header of an item declared inside
        // one (block-local names are in scope there: the body resolver resolves it, `bodies.rs`).
        let (mut up, mut dn, mut in_body) = (a.parent[node as usize], NONE, false);
        while up != NONE && !in_body {
            let kk = a.kind(up);
            if [k::FN_BODY, k::CONST_INIT, k::ARRAY_LEN, k::DISCR, k::CONST_ARG].contains(&(kk as u16)) {
                in_body = true;
            }
            if dn == NONE && (kk == k::FILE as u32 || (kk != k::USE_TREE as u32 && t.def_of[up as usize] != NONE)) {
                dn = up;
            }
            up = a.parent[up as usize];
        }
        if in_body || dn == NONE {
            out.push((node, 0, if in_body { pf::IN_BODY } else { pf::UNRESOLVED }));
            continue;
        }
        let d = if a.kind(dn) == k::FILE as u32 { NONE } else { t.def_of[dn as usize] };
        if d == NONE {
            out.push((node, 0, pf::UNRESOLVED));
            continue;
        }
        let df = &t.defs[d as usize];
        let (mut m, cr) = (df.module, df.krate);
        if m == NONE {
            m = df.cidx;
        }
        let mut sw_buf = [0u32; 16];
        let mut n_sw = 0usize;
        let end = node + a.size[node as usize];
        let mut c = node + 1;
        // A leading `::`, as in a body (`shaders/paths.metal`, `res_paths`).
        let global = (a.head[node as usize] >> 16) & k::F_GLOBAL != 0;
        if global {
            sw_buf[0] = seg::ROOT;
            n_sw = 1;
        }
        let mut first_seg_tok = a.tok_lo[node as usize];
        let mut have_first = false;
        while c < end {
            if a.kind(c) == k::PATH_SEG as u32 && n_sw < 16 {
                if !have_first {
                    first_seg_tok = a.tok_lo[c as usize];
                    have_first = true;
                }
                sw_buf[n_sw] = seg_word(a, &t.wk, c, cr);
                n_sw += 1;
            }
            c = c.saturating_add(a.size[c as usize].max(1));
        }
        let sw = &sw_buf[..n_sw];
        let hd = a.head[node as usize];
        let qself = (hd & 0xFFFF) == k::TY_PATH as u32 && (hd >> 16) & k::F_QSELF != 0;
        let nt = a.payload[node as usize] as usize + global as usize;
        let resolve_in = |m_in: u32, cr_in: u32| -> Out {
            let ed = ((t.editions[cr_in as usize].max(2015) - 2015) / 3).min(3);
            if qself {
                let mut o;
                if nt == 0 || nt > sw.len() {
                    o = Out { res: 0, rest: sw.len() as u32, flags: 0 };
                } else {
                    o = resolve_segs(a, t, d, m_in, cr_in, &sw[..nt], NS_TYPE, ed);
                    o.rest += (sw.len() - nt) as u32;
                    if o.rest == 1 && res::class(o.res) == res::DEF {
                        let tc = t.defs[res::payload(o.res) as usize].cidx;
                        if tc != NONE && t.cont_kind[tc as usize] == dk::TRAIT && sw[nt] < seg::SPECIAL {
                            let l = t.look_in(tc, NS_TYPE, sw[nt], NONE, [NONE; 3], m_in);
                            if l.st == St::Found {
                                o.res = l.res;
                                o.rest = 0;
                            }
                        }
                    }
                }
                o.flags |= pf::QSELF;
                o
            } else {
                let p = resolve_segs(a, t, d, m_in, cr_in, &sw, NS_TYPE, ed);
                // Only bare generic arguments (`Foo<N>`) fall back to the value namespace after a type miss.
                let parent = a.parent[node as usize];
                if p.flags & pf::UNRESOLVED != 0
                    && sw.len() == 1
                    && a.kind(node) == k::TY_PATH as u32
                    && a.size[node as usize] == 2
                    && crate::query::may_be_const(a.kind(parent) as u16, a.flags(parent), a.flags(node + 1))
                {
                    resolve_segs(a, t, d, m_in, cr_in, &sw, NS_VALUE, ed)
                } else {
                    p
                }
            }
        };
        let is_unres = |o: &Out| o.res == 0 || res::class(o.res) == res::ERR || o.flags & pf::UNRESOLVED != 0;
        let mut o = Out { res: 0, rest: 0, flags: pf::UNRESOLVED };
        if let Some((tok_ctx, ctx_crate)) = a.hyg
            && a.n_ctx != 0
        {
            let site = ctx_crate[a.n_ctx + tok_ctx[first_seg_tok as usize] as usize];
            let sd = if site == NONE { NONE } else { t.def_of[site as usize] };
            if sd != NONE {
                let sdf = &t.defs[sd as usize];
                let sm = if sdf.module != NONE { sdf.module } else { sdf.cidx };
                if sm != NONE && sm != m {
                    o = resolve_in(sm, sdf.krate);
                }
            }
        }
        if is_unres(&o) {
            o = resolve_in(m, cr);
        }
        out.push((node, o.res, o.flags | o.rest.min(pf::REST_MASK)));
    }
    out
}
