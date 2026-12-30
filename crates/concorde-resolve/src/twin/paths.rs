//! Twin of the path helpers (`shaders/paths.metal`: `first_named`, `resolve_tail`, `resolve_segs`, `resolve_qself`)
//! and of the arena helpers they use (`find_child`, `def_of_node0`, `seg_word` in `tables.metal`).

use super::look::{LK_FOUND, Tab, bin_search};
use super::{Meter, class};
use crate::consts::{NONE, NS_TYPE, NS_VALUE, dk, fuel, ovf, pf, res, seg, wk};
use concorde_lex::sym;
use concorde_syntax::ast as k;

pub const PATH_MAX_SEGS: usize = 16;

/// The arena columns (`struct Arena` in `tables.metal`) and the hygiene columns (empty: no hygiene).
pub struct Arena<'a> {
    pub head: &'a [u32],
    pub parent: &'a [u32],
    pub size: &'a [u32],
    pub tok_lo: &'a [u32],
    pub payload: &'a [u32],
    pub tok_ctx: &'a [u32],
    pub ctx_crate: &'a [u32],
    /// The def-site table of `Hygiene` (`ctx_crate[n_ctx..]`), the table of contexts whose mark a local's name may
    /// lose (`ctx_crate[2 * n_ctx..]`) and the definitions of their macros (`ctx_crate[3 * n_ctx..]`), empty without
    /// them.
    pub ctx_site: &'a [u32],
    pub ctx_strip: &'a [u32],
    pub ctx_def: &'a [u32],
}

impl Arena<'_> {
    #[inline]
    pub fn kind(&self, i: u32) -> u32 {
        self.head[i as usize] & 0xFFFF
    }
    #[inline]
    pub fn flags(&self, i: u32) -> u32 {
        self.head[i as usize] >> 16
    }
    #[inline]
    pub fn size(&self, i: u32) -> u32 {
        self.size[i as usize]
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PathOut {
    pub res: u32,
    pub rest: u32,
    pub flags: u32,
}

#[inline(always)]
pub fn def_kind_of(d0: [u32; 4]) -> u32 {
    d0[1] & 0xFF
}

#[inline(always)]
pub fn def_attrs_of(d0: [u32; 4]) -> u32 {
    (d0[1] >> 8) & 0xFF
}

/// `find_child`: first child of `i` of kind `kk`, among its first 16 children that are not attributes.
pub fn find_child(a: &Arena<'_>, i: u32, kk: u32, o: &mut u32, m: &mut Meter) -> u32 {
    let end = i.wrapping_add(a.size(i));
    let mut c = i + 1;
    let (mut seen, mut f) = (0u32, 0u32);
    let mut r = NONE;
    while c < end && seen < 16 {
        f += 1;
        if f > fuel::KIDS {
            *o |= ovf::FUEL;
            break;
        }
        let ck = a.kind(c);
        if ck == kk {
            r = c;
            break;
        }
        if ck != k::ATTR as u32 {
            seen += 1;
        }
        c = c.wrapping_add(a.size(c));
    }
    m.note(class::KIDS, f);
    r
}

/// `def_of_node0`: the DefId whose node is `node`, by binary search over the def table.
pub fn def_of_node0(d0: &[[u32; 4]], node: u32, m: &mut Meter) -> u32 {
    let n_defs = d0.len() as u32;
    let lo = bin_search(0, n_defs, m, |mid| d0[mid as usize][0] < node);
    if lo < n_defs && d0[lo as usize][0] == node { lo } else { NONE }
}

/// `seg_word`: a path segment node as a segment word (codes for `crate`, `self`, `super`, `Self`, `$crate`).
#[inline(always)]
pub fn seg_word(a: &Arena<'_>, wkt: &[u32], own_crate: u32, seg_node: u32) -> u32 {
    match a.payload[seg_node as usize] {
        sym::KW_CRATE => seg::CRATE,
        sym::KW_SELF_LOWER => seg::SELF_MOD,
        sym::KW_SUPER => seg::SUPER,
        sym::KW_SELF_UPPER => seg::SELF_TY,
        s if s == wkt[wk::DOLLAR_CRATE] => {
            let mut kc = own_crate;
            if !a.tok_ctx.is_empty() {
                let cc = a.ctx_crate[a.tok_ctx[a.tok_lo[seg_node as usize] as usize] as usize];
                if cc != NONE {
                    kc = cc;
                }
            }
            seg::DOLLAR | kc
        }
        s => s,
    }
}

/// `generics_lookup`: generic parameter `name` of def `def` in namespace `ns`, as a Res, or 0.
pub(super) fn generics_lookup(
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    def: u32,
    ns: u32,
    name: u32,
    o: &mut u32,
    m: &mut Meter,
) -> u32 {
    let g = find_child(a, d0[def as usize][0], k::GENERICS as u32, o, m);
    if g == NONE {
        return 0;
    }
    let end = g.wrapping_add(a.size(g));
    let mut c = g + 1;
    let mut f = 0;
    let mut r = 0;
    while c < end {
        f += 1;
        if f > fuel::KIDS {
            *o |= ovf::FUEL;
            break;
        }
        let kk = a.kind(c);
        if ((kk == k::TYPE_PARAM as u32 && ns == NS_TYPE) || (kk == k::CONST_PARAM as u32 && ns == NS_VALUE))
            && a.payload[c as usize] == name
        {
            let d = def_of_node0(d0, c, m);
            if d != NONE {
                r = res::make(res::DEF, d);
                break;
            }
        }
        c = c.wrapping_add(a.size(c));
    }
    m.note(class::KIDS, f);
    r
}

pub(crate) fn has_generics(kd: u32) -> bool {
    matches!(
        kd,
        dk::FN
            | dk::ASSOC_FN
            | dk::STRUCT
            | dk::UNION
            | dk::ENUM
            | dk::TRAIT
            | dk::TRAIT_ALIAS
            | dk::TY_ALIAS
            | dk::ASSOC_TY
            | dk::IMPL
            | dk::CONST
            | dk::ASSOC_CONST
    )
}

/// `self_res`: `Self` for a path written inside def `d`.
fn self_res(d0: &[[u32; 4]], d: u32, o: &mut u32, m: &mut Meter) -> u32 {
    let mut x = d;
    let mut f = 0;
    let mut r = 0;
    while x != NONE {
        f += 1;
        if f > fuel::DEFS {
            *o |= ovf::FUEL;
            break;
        }
        let kd = def_kind_of(d0[x as usize]);
        if kd == dk::MOD {
            break;
        }
        if matches!(kd, dk::IMPL | dk::STRUCT | dk::ENUM | dk::UNION) {
            r = res::make(res::SELF_TY_ALIAS, x);
            break;
        }
        if matches!(kd, dk::TRAIT | dk::TRAIT_ALIAS) {
            r = res::make(res::SELF_TY_PARAM, x);
            break;
        }
        x = d0[x as usize][3];
    }
    m.note(class::DEFS, f);
    r
}

/// Direct-mapped worker-persistent cache of module-scope `lex_lookup` results (`(mm, cr, w, ns0) -> (res, flags)`).
/// Pure function of immutable `Tab` tables, shared across all bodies resolved on the same worker thread.
pub const MOD_CACHE: usize = 4096;

pub struct ModCache {
    epoch: u32,
    slot_epoch: [u32; MOD_CACHE],
    key: [[u32; 4]; MOD_CACHE],
    val: [[u32; 2]; MOD_CACHE],
}

impl ModCache {
    pub fn new() -> Self {
        ModCache {
            epoch: 1,
            slot_epoch: [0; MOD_CACHE],
            key: [[NONE; 4]; MOD_CACHE],
            val: [[0; 2]; MOD_CACHE],
        }
    }

    /// O(1) epoch reset so a worker-persistent `ModCache` can be reused across resolver passes without a 96 KiB memset.
    #[inline]
    pub fn reset(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.slot_epoch = [0; MOD_CACHE];
            self.epoch = 1;
        }
    }
}

/// Whether def `d` or any enclosing non-module def in its generic chain has a `GENERICS` child.
pub(super) fn def_has_generics(a: &Arena<'_>, d0: &[[u32; 4]], d: u32, o: &mut u32, m: &mut Meter) -> bool {
    let mut x = d;
    let mut f = 0u32;
    while x != NONE {
        f += 1;
        if f > fuel::DEFS {
            *o |= ovf::FUEL;
            return true;
        }
        let kd = def_kind_of(d0[x as usize]);
        if kd == dk::MOD {
            break;
        }
        if has_generics(kd) && find_child(a, d0[x as usize][0], k::GENERICS as u32, o, m) != NONE {
            return true;
        }
        x = d0[x as usize][3];
    }
    *o & ovf::FUEL != 0
}

/// `first_named_cached`: first segment `w` of a path written in def `d` (module `mm`, crate `cr`) in namespace `ns0`:
/// generic parameters of enclosing items, then the module scope. Skips the generic-parameter chain walk when the caller
/// proved `d` has no enclosing `GENERICS` nodes (`d_no_generics`), and optionally consults a worker-persistent
/// module-scope [`ModCache`].
#[allow(clippy::too_many_arguments)]
pub(super) fn first_named_cached(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    d: u32,
    mm: u32,
    cr: u32,
    w: u32,
    ns0: u32,
    flags: &mut u32,
    o: &mut u32,
    m: &mut Meter,
    d_no_generics: bool,
    mc: Option<&mut ModCache>,
) -> u32 {
    let none3 = [NONE; 3];
    let mut r = 0;
    if !d_no_generics {
        let mut x = d;
        let mut f = 0;
        while r == 0 && x != NONE {
            f += 1;
            if f > fuel::DEFS {
                *o |= ovf::FUEL;
                break;
            }
            let kd = def_kind_of(d0[x as usize]);
            if kd == dk::MOD {
                break;
            }
            if has_generics(kd) {
                r = generics_lookup(a, d0, x, ns0, w, o, m);
            }
            x = d0[x as usize][3];
        }
        m.note(class::DEFS, f);
    }
    if r == 0 {
        if let Some(mc) = mc {
            let h = w.wrapping_mul(0x9E37_79B1)
                ^ mm.wrapping_mul(0x85EB_CA77)
                ^ cr.wrapping_mul(0xC2B2_AE35)
                ^ ns0.wrapping_mul(0x27D4_EB2D);
            let slot = ((h ^ (h >> 16)) as usize) & (MOD_CACHE - 1);
            if mc.slot_epoch[slot] == mc.epoch && mc.key[slot] == [mm, cr, w, ns0] {
                *flags |= mc.val[slot][1];
                return mc.val[slot][0];
            }
            let before_o = *o;
            let mut fl = 0u32;
            let l = t.lex_lookup(mm, cr, ns0, w, NONE, none3, o, m);
            if l.status == LK_FOUND {
                r = l.res;
                if l.flags & 1 != 0 {
                    fl |= pf::AMBIGUOUS;
                }
            }
            if (*o & !before_o) & ovf::FUEL == 0 {
                mc.slot_epoch[slot] = mc.epoch;
                mc.key[slot] = [mm, cr, w, ns0];
                mc.val[slot] = [r, fl];
            }
            *flags |= fl;
            return r;
        }
        let l = t.lex_lookup(mm, cr, ns0, w, NONE, none3, o, m);
        if l.status == LK_FOUND {
            r = l.res;
            if l.flags & 1 != 0 {
                *flags |= pf::AMBIGUOUS;
            }
        }
    }
    r
}

/// `resolve_tail`: continues a path whose first `i` segments gave `r` (and container `cur`, or `NONE` to take it from
/// `r`): module / enum / trait lookups, type-relative remainders, the primitive-type rule.
pub fn resolve_tail(
    t: &Tab<'_>,
    d0: &[[u32; 4]],
    sw: &[u32],
    n: u32,
    mut i: u32,
    mut r: u32,
    mut cur: u32,
    mm: u32,
    ns_last: u32,
    flags: u32,
    o: &mut u32,
    m: &mut Meter,
) -> PathOut {
    let mut out = PathOut { res: 0, rest: 0, flags };
    let none3 = [NONE; 3];
    if cur == NONE && res::class(r) == res::DEF {
        cur = t.d1[res::payload(r) as usize][1];
    }
    while i < n {
        if cur == NONE {
            out.rest = n - i;
            break;
        }
        let wi = sw[i as usize];
        if wi >= seg::SPECIAL {
            r = res::make(res::ERR, 0);
            out.flags |= pf::UNRESOLVED;
            out.rest = n - i;
            break;
        }
        let ns_i = if i == n - 1 { ns_last } else { NS_TYPE };
        let l = t.look_in(cur, ns_i, wi, NONE, none3, mm, o, m);
        if l.status != LK_FOUND {
            if t.cinfo[cur as usize][2] == dk::ENUM {
                out.rest = n - i;
                break;
            }
            r = res::make(res::ERR, 0);
            out.flags |= pf::UNRESOLVED;
            out.rest = n - i;
            break;
        }
        if !t.vis_accessible(l.vis, mm, o, m) {
            out.flags |= pf::PRIVATE;
        }
        if l.flags & 1 != 0 {
            out.flags |= pf::AMBIGUOUS;
        }
        r = l.res;
        cur = if res::class(r) == res::DEF { t.d1[res::payload(r) as usize][1] } else { NONE };
        i += 1;
    }
    // rustc's primitive fallback (`resolve_qpath`): a path to a module in type position, or a failed path in type
    // position or of several segments, whose first segment is a primitive type's name is that primitive (`use
    // crate::str;` does not hide `str`; `char::is_whitespace` with core's module `char` in scope).
    let to_mod = out.rest == 0 && res::class(r) == res::DEF && def_kind_of(d0[res::payload(r) as usize]) == dk::MOD;
    let failed = out.flags & pf::UNRESOLVED != 0;
    if sw[0] < seg::SPECIAL && ((to_mod && ns_last == NS_TYPE) || (failed && (ns_last == NS_TYPE || n > 1))) {
        let pr = t.prim_of(sw[0]);
        if pr != 0 {
            r = pr;
            out.rest = n - 1;
            out.flags &= !pf::UNRESOLVED;
        }
    }
    out.res = r;
    out
}

fn err(rest: u32, flags: u32) -> PathOut {
    PathOut { res: res::make(res::ERR, 0), rest, flags }
}

/// `resolve_segs`: segments `sw[..n]` of a path written in def `d` (scope module `mm`, crate `cr`), the last one in
/// namespace `ns_last`.
pub fn resolve_segs(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    d: u32,
    mm: u32,
    cr: u32,
    sw: &[u32],
    n: u32,
    ns_last: u32,
    ed_idx: u32,
    o: &mut u32,
    m: &mut Meter,
) -> PathOut {
    let mut flags = 0;
    if n == 0 {
        return err(0, pf::UNRESOLVED);
    }
    let (i, mut r, mut cur);
    cur = NONE;
    let w = sw[0];
    if w == seg::SELF_TY {
        r = self_res(d0, d, o, m);
        if n == 1 && ns_last == NS_VALUE && res::class(r) == res::SELF_TY_ALIAS {
            r = res::make(res::SELF_CTOR, res::payload(r));
        }
        i = 1;
    } else if w == seg::ROOT {
        if n < 2 {
            return err(n, pf::UNRESOLVED);
        }
        let c2 = if ed_idx == 0 { cr } else { t.ext_find(cr, sw[1], m) };
        if c2 == NONE || sw[1] >= seg::SPECIAL {
            return err(n - 1, pf::UNRESOLVED);
        }
        i = if ed_idx == 0 { 1 } else { 2 };
        r = res::make(res::DEF, t.croot_def[c2 as usize]);
        cur = t.croot[c2 as usize];
    } else if w == seg::CRATE || w & 0xFF00_0000 == seg::DOLLAR {
        let kc = if w == seg::CRATE { cr } else { w & 0xFF_FFFF };
        r = res::make(res::DEF, t.croot_def[kc as usize]);
        cur = t.croot[kc as usize];
        i = 1;
    } else if w == seg::SELF_MOD || w == seg::SUPER {
        cur = mm;
        let mut kq = 0;
        while kq < n && (sw[kq as usize] == seg::SELF_MOD || sw[kq as usize] == seg::SUPER) {
            if sw[kq as usize] == seg::SUPER {
                let p = t.cinfo[cur as usize][1];
                if p == NONE {
                    return err(n - kq, pf::UNRESOLVED);
                }
                cur = p;
            }
            kq += 1;
        }
        i = kq;
        r = res::make(res::DEF, t.cinfo[cur as usize][0]);
    } else {
        if w >= seg::SPECIAL {
            return err(n, pf::UNRESOLVED);
        }
        let ns0 = if n == 1 { ns_last } else { NS_TYPE };
        r = first_named_cached(t, a, d0, d, mm, cr, w, ns0, &mut flags, o, m, false, None);
        if r == 0 {
            return err(n, flags | pf::UNRESOLVED);
        }
        i = 1;
    }
    if r == 0 {
        return err(n - i, flags | pf::UNRESOLVED);
    }
    let out = resolve_tail(t, d0, sw, n, i, r, cur, mm, ns_last, flags, o, m);
    // Edition 2015 `::krate::...` (e.g. `::core::option::Option::Some` emitted by an Edition 2018+ proc-macro
    // like `num-derive` into an Edition 2015 crate): crate root first, then extern prelude fallback.
    if w == seg::ROOT
        && ed_idx == 0
        && out.flags & pf::UNRESOLVED != 0
        && out.rest == n - 1
        && (n > 2 || ns_last == NS_TYPE)
    {
        let c2 = t.ext_find(cr, sw[1], m);
        if c2 != NONE {
            return resolve_tail(
                t,
                d0,
                sw,
                n,
                2,
                res::make(res::DEF, t.croot_def[c2 as usize]),
                t.croot[c2 as usize],
                mm,
                ns_last,
                flags,
                o,
                m,
            );
        }
    }
    out
}

/// `resolve_qself`: `<T as Trait>::Name`, the trait path being the first `nt` segments.
pub fn resolve_qself(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    d: u32,
    mm: u32,
    cr: u32,
    sw: &[u32],
    n: u32,
    nt: u32,
    ns_last: u32,
    ed_idx: u32,
    o: &mut u32,
    m: &mut Meter,
) -> PathOut {
    let mut out = PathOut { res: 0, rest: n, flags: 0 };
    if nt != 0 && nt <= n {
        let tp = resolve_segs(t, a, d0, d, mm, cr, sw, nt, NS_TYPE, ed_idx, o, m);
        return qself_finish(t, tp, sw, n, nt, ns_last, mm, o, m);
    }
    out.flags |= pf::QSELF;
    out
}

/// `qself_finish`: `<T as Trait>::Name` from the resolution `tp` of its trait path (the first `nt` of `n` segments):
/// the trait's item `Name` when it has one, else the trait with the rest left.
pub fn qself_finish(
    t: &Tab<'_>,
    mut out: PathOut,
    sw: &[u32],
    n: u32,
    nt: u32,
    ns_last: u32,
    mm: u32,
    o: &mut u32,
    m: &mut Meter,
) -> PathOut {
    out.rest += n - nt;
    if out.rest == 1 && res::class(out.res) == res::DEF {
        let tc = t.d1[res::payload(out.res) as usize][1];
        if tc != NONE && t.cinfo[tc as usize][2] == dk::TRAIT && nt < n && sw[nt as usize] < seg::SPECIAL {
            let l = t.look_in(tc, ns_last, sw[nt as usize], NONE, [NONE; 3], mm, o, m);
            if l.status == LK_FOUND {
                out.res = l.res;
                out.rest = 0;
            }
        }
    }
    out.flags |= pf::QSELF;
    out
}
