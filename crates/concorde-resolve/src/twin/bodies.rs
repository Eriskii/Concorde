//! Twin of `res_body_count` and `res_body_paths` (`shaders/bodies.metal`): one call is one GPU thread, one body.

use super::locals::{Locals, binding_scope, name_ctx, same_local_ctx, status_of};
use super::look::Tab;
use super::paths::{PathOut, def_attrs_of, def_kind_of, def_of_node0, find_child};
use super::scope::{
    NameCache, block_scope_mask, def_site_retry, module_scope, node_words, param_pattern, resolve_words,
    use_leaf_res,
};
use super::{Meter, class};
use crate::consts::{NONE, NS_TYPE, NS_VALUE, bst, da, dk, fuel, ovf, pf, res, seg};
use concorde_lex::sym;
use concorde_syntax::ast as k;

pub use super::paths::Arena;

/// Nested blocks with items or `use`s a body thread keeps in scope.
pub const BODY_BLOCKS: usize = 16;

pub(super) const fn kk(x: u16) -> u32 {
    x as u32
}

fn body_path_kind(x: u32) -> bool {
    x == kk(k::E_PATH)
        || x == kk(k::TY_PATH)
        || x == kk(k::TRAIT_BOUND)
        || x == kk(k::PAT_PATH)
        || x == kk(k::PAT_IDENT)
        || x == kk(k::E_FIELD_INIT)
        || x == kk(k::PAT_FIELD)
}

/// `is_def_kind` (`common.metal`).
#[inline]
pub(super) fn is_def_kind(x: u32) -> bool {
    const M: u64 = (1u64 << k::MOD)
        | (1u64 << k::EXTERN_CRATE)
        | (1u64 << k::FN)
        | (1u64 << k::STRUCT)
        | (1u64 << k::UNION)
        | (1u64 << k::ENUM)
        | (1u64 << k::TRAIT)
        | (1u64 << k::IMPL)
        | (1u64 << k::TYPE_ALIAS)
        | (1u64 << k::CONST)
        | (1u64 << k::STATIC)
        | (1u64 << k::EXTERN_BLOCK)
        | (1u64 << k::MACRO_RULES)
        | (1u64 << k::MACRO2)
        | (1u64 << k::VARIANT)
        | (1u64 << k::FIELD)
        | (1u64 << k::TYPE_PARAM)
        | (1u64 << k::CONST_PARAM);
    x < 64 && ((M >> x) & 1) != 0
}

/// The owner of body leaf `b`: the nearest def node above it (`NONE` if there is none or the walk runs out of fuel).
pub(super) fn owner_node(a: &Arena<'_>, b: u32, o: &mut u32, m: &mut Meter) -> u32 {
    let mut up = a.parent[b as usize];
    let mut f = 0;
    while up != NONE && !is_def_kind(a.kind(up)) {
        f += 1;
        if f > fuel::UP {
            *o |= ovf::FUEL;
            up = NONE;
            break;
        }
        up = a.parent[up as usize];
    }
    m.note(class::UP, f);
    up
}

/// The module scope (the def's module, or its container), crate and edition of def `d`.
pub(super) fn def_scope(t: &Tab<'_>, crates: &[[u32; 4]], d: u32) -> (u32, u32, u32) {
    let d1 = t.d1[d as usize];
    let mm = if d1[0] == NONE { d1[1] } else { d1[0] };
    (mm, d1[2], crates[d1[2] as usize][3] & 3)
}

/// The blocks with items or `use`s around the owner node `up`, outermost first, into `blocks` (their number; past
/// `BODY_BLOCKS`, `bst::BLOCKS` in `st`). A module declared in a body starts a new scope: the walk stops there.
pub(super) fn outer_blocks(
    a: &Arena<'_>,
    up: u32,
    blocks: &mut [(u32, u32); BODY_BLOCKS],
    st: &mut u32,
    o: &mut u32,
    m: &mut Meter,
) -> usize {
    let mut anc = [(0u32, 0u32); BODY_BLOCKS];
    let mut na = 0usize;
    let mut q = a.parent[up as usize];
    let mut f = 0;
    while q != NONE && na < BODY_BLOCKS {
        f += 1;
        if f > fuel::UP {
            *o |= ovf::FUEL;
            break;
        }
        if a.kind(q) == kk(k::MOD) {
            break;
        }
        if a.kind(q) == kk(k::E_BLOCK) {
            let bm = block_scope_mask(a, q, o, m);
            if bm != 0 {
                anc[na] = (q, bm);
                na += 1;
            }
        }
        q = a.parent[q as usize];
    }
    m.note(class::UP, f);
    if na == BODY_BLOCKS && q != NONE {
        *st |= bst::BLOCKS;
    }
    for r in 0..na {
        blocks[r] = anc[na - 1 - r];
    }
    na
}

/// Whether a node of kind `x` inside a body starts an item whose paths resolve in its own scope (not a generic
/// parameter, field, variant or `macro_rules`).
pub(super) fn starts_nested_item(x: u32) -> bool {
    is_def_kind(x)
        && x != kk(k::TYPE_PARAM)
        && x != kk(k::CONST_PARAM)
        && x != kk(k::FIELD)
        && x != kk(k::VARIANT)
        && x != kk(k::MACRO_RULES)
}

/// Appends the record of node `i` (its unresolved segments clamped to `pf::REST_MASK`) if there is room below `cap`,
/// the count pass's number; else `bst::OUT` in `st`.
pub(super) fn emit(out: &mut Vec<[u32; 3]>, cap: usize, i: u32, mut p: PathOut, st: &mut u32) {
    p.rest = p.rest.min(pf::REST_MASK);
    if out.len() < cap {
        out.push([i, p.res, p.flags | p.rest]);
    } else {
        *st |= bst::OUT;
    }
}

/// Whether node `i` of kind `x` gets a record (shorthand field patterns and initialisers only; the leaves of `use`
/// trees, not their groups).
fn gets_record(a: &Arena<'_>, i: u32, x: u32) -> bool {
    let fl = a.flags(i);
    if x == kk(k::USE_TREE) {
        return fl & k::F_GROUP == 0;
    }
    if !body_path_kind(x) {
        return false;
    }
    if x == kk(k::E_FIELD_INIT) && fl & k::F_FI_SHORTHAND == 0 {
        return false;
    }
    if x == kk(k::PAT_FIELD) && fl & k::F_SHORTHAND == 0 {
        return false;
    }
    true
}

/// `res_body_count`: the number of records of body `b` (nested items' bodies are their own) and a bound on its locals
/// (the identifier and shorthand field patterns of the body and of the owner fn's parameters). Out of fuel:
/// `ovf::FUEL` in `o` (the kernel ORs it into one status word for all bodies).
pub fn body_count(a: &Arena<'_>, b: u32, m: &mut Meter, o: &mut u32) -> (u32, u32) {
    let end = b.wrapping_add(a.size(b));
    let (mut cnt, mut nloc, mut f) = (0u32, 0u32, 0u32);
    let mut i = b + 1;
    while i < end {
        f += 1;
        if f > fuel::WALK {
            *o |= ovf::FUEL;
            break;
        }
        let x = a.kind(i);
        if x == kk(k::FN_BODY) || x == kk(k::CONST_INIT) {
            i = i.wrapping_add(a.size(i));
            continue;
        }
        if gets_record(a, i, x) {
            cnt += 1;
            if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) {
                nloc += 1;
            }
        }
        i += 1;
    }
    m.note(class::WALK, f);
    let up = owner_node(a, b, o, m);
    if up != NONE && a.kind(up) == kk(k::FN) {
        let params = find_child(a, up, kk(k::PARAMS), o, m);
        if params != NONE {
            let pend = params.wrapping_add(a.size(params));
            let mut pr = params + 1;
            let mut fp = 0;
            while pr < pend {
                fp += 1;
                if fp > fuel::KIDS {
                    *o |= ovf::FUEL;
                    break;
                }
                let cur = pr;
                pr = pr.wrapping_add(a.size(cur));
                if a.kind(cur) != kk(k::PARAM) {
                    continue;
                }
                let pat = param_pattern(a, cur, o, m);
                if pat == NONE {
                    continue;
                }
                let pe = pat.wrapping_add(a.size(pat));
                let mut i = pat;
                let mut fq = 0;
                while i < pe {
                    fq += 1;
                    if fq > fuel::KIDS {
                        *o |= ovf::FUEL;
                        break;
                    }
                    let x = a.kind(i);
                    if gets_record(a, i, x) {
                        cnt += 1;
                        if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) {
                            nloc += 1;
                        }
                    }
                    i += 1;
                }
                m.note(class::KIDS, fq);
            }
            m.note(class::KIDS, fp);
        }
    }
    (cnt, nloc)
}

/// `res_body_paths`: the records of body `b` (at most `cnt`, the count pass's number) appended to `out`; returns the
/// body's `bst` bits.
pub fn body_paths(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    b: u32,
    cnt_max: u32,
    locals_cap: usize,
    out: &mut Vec<[u32; 3]>,
    m: &mut Meter,
) -> u32 {
    let mut locals_buf = vec![[0; 4]; locals_cap];
    body_paths_with(t, a, d0, crates, b, cnt_max, locals_cap, &mut locals_buf, out, m)
}

/// Like [`body_paths`], reusing `locals_buf` across bodies on a worker thread.
pub(crate) fn body_paths_with(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    b: u32,
    cnt_max: u32,
    locals_cap: usize,
    locals_buf: &mut Vec<[u32; 4]>,
    out: &mut Vec<[u32; 3]>,
    m: &mut Meter,
) -> u32 {
    let first_out = out.len();
    let mut o = 0u32;
    let mut st = 0u32;
    let up = owner_node(a, b, &mut o, m);
    let d = if up == NONE { NONE } else { def_of_node0(d0, up, m) };
    let end = b.wrapping_add(a.size(b));
    if d == NONE {
        out.resize(first_out + cnt_max as usize, [0; 3]);
        return st | bst::OWNER | status_of(o);
    }
    let (mm, cr, ed) = def_scope(t, crates, d);
    if locals_buf.len() < locals_cap {
        locals_buf.resize(locals_cap, [0; 4]);
    }
    let mut lc = Locals { l: &mut locals_buf[..locals_cap], nl: 0 };
    // Items and `use`s of the blocks around the owner (a nested fn sees them, not the locals).
    let mut blocks = [(0u32, 0u32); BODY_BLOCKS];
    let mut nb = outer_blocks(a, up, &mut blocks, &mut st, &mut o, m);
    let mut nested_until = 0u32;
    let mut nested_def = NONE;
    let mut nested_binds = true;
    let mut self_node = NONE;
    let mut nc = NameCache::new();

    // The patterns of the owner fn's parameters: their bindings are visible in the whole body, their paths resolve in
    // the owner's scope.
    if a.kind(up) == kk(k::FN) {
        let params = find_child(a, up, kk(k::PARAMS), &mut o, m);
        if params != NONE {
            let pend = params.wrapping_add(a.size(params));
            let sp0 = params + 1;
            if sp0 < pend && a.kind(sp0) == kk(k::SELF_PARAM) {
                self_node = sp0;
            }
            let mut pr = params + 1;
            let mut fp = 0;
            while pr < pend {
                fp += 1;
                if fp > fuel::KIDS {
                    o |= ovf::FUEL;
                    break;
                }
                let cur = pr;
                pr = pr.wrapping_add(a.size(cur));
                if a.kind(cur) != kk(k::PARAM) {
                    continue;
                }
                let pat = param_pattern(a, cur, &mut o, m);
                if pat == NONE {
                    continue;
                }
                let pe = pat.wrapping_add(a.size(pat));
                let mut i = pat;
                let mut fq = 0;
                while i < pe {
                    fq += 1;
                    if fq > fuel::KIDS {
                        o |= ovf::FUEL;
                        break;
                    }
                    let x = a.kind(i);
                    if !gets_record(a, i, x) {
                        i += 1;
                        continue;
                    }
                    let p;
                    if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) {
                        let name = a.payload[i as usize];
                        if name != NONE && name != sym::UNDERSCORE {
                            if !lc.add(name, i, 0, end, 0, &mut o, m) {
                                st |= bst::LOCALS;
                            }
                            p = PathOut { res: res::make(res::LOCAL, i), rest: 0, flags: 0 };
                        } else {
                            p = PathOut { res: res::make(res::ERR, 0), rest: 0, flags: pf::UNRESOLVED };
                        }
                    } else {
                        let wd = node_words(t, a, i, x, cr, &mut o, m);
                        p = resolve_words(t, a, d0, &wd, 0, &mut nc, &blocks[..nb], d, d, mm, cr, ed, &mut o, m);
                    }
                    emit(out, first_out + cnt_max as usize, i, p, &mut st);
                    i += 1;
                }
                m.note(class::KIDS, fq);
            }
            m.note(class::KIDS, fp);
        }
    }

    let mut fw = 0u32;
    let mut i = b + 1;
    while i < end {
        fw += 1;
        if fw > fuel::WALK {
            o |= ovf::FUEL;
            break;
        }
        let x = a.kind(i);
        let fl = a.flags(i);
        if x == kk(k::FN_BODY) || x == kk(k::CONST_INIT) {
            i = i.wrapping_add(a.size(i));
            continue;
        }
        while nb > 0 && i >= blocks[nb - 1].0.wrapping_add(a.size(blocks[nb - 1].0)) {
            nb -= 1;
        }
        // Locals whose scope ended are never found again: off the top of the slice (fewer steps for every scan).
        let mut f = 0;
        while lc.nl > 0 && lc.l[lc.nl - 1][3] <= i {
            f += 1;
            if f > fuel::LOCALS {
                o |= ovf::FUEL;
                break;
            }
            lc.nl -= 1;
        }
        m.note(class::LOCALS, f);
        if starts_nested_item(x) {
            nested_until = nested_until.max(i.wrapping_add(a.size(i)));
            nested_def = def_of_node0(d0, i, m);
            nested_binds = if x == kk(k::FN) { fl & k::F_HAS_BODY != 0 } else { false };
        }
        let nested = i < nested_until;
        let dd = if nested && nested_def != NONE { nested_def } else { d };
        if x == kk(k::E_BLOCK) {
            let bm = block_scope_mask(a, i, &mut o, m);
            if bm != 0 {
                if nb < BODY_BLOCKS {
                    blocks[nb] = (i, bm);
                    nb += 1;
                } else {
                    st |= bst::BLOCKS;
                }
            }
            i += 1;
            continue;
        }
        if !gets_record(a, i, x) {
            i += 1;
            continue;
        }

        // A `use` leaf of a block: what it imports (body preparation takes the traits it brings into scope). One in a
        // module declared inside the body would resolve in that module, which this thread does not track.
        if x == kk(k::USE_TREE) {
            let p = if nested {
                PathOut { res: res::make(res::ERR, 0), rest: 0, flags: pf::UNRESOLVED }
            } else {
                use_leaf_res(t, a, d0, i, &blocks[..nb], d, mm, cr, ed, &mut o, m)
            };
            emit(out, first_out + cnt_max as usize, i, p, &mut st);
            i += 1;
            continue;
        }

        // 1. The segment words; locals for the first segment, then the scopes around (`resolve_words`).
        let wd = node_words(t, a, i, x, cr, &mut o, m);
        let pbc = wd.pbc;
        let w0 = if wd.cnt > 0 { wd.sw[0] } else { NONE };
        let mut p;
        if x == kk(k::E_PATH) && wd.cnt == 1 && w0 == seg::SELF_MOD && self_node != NONE && !nested {
            p = PathOut { res: res::make(res::LOCAL, self_node), rest: 0, flags: 0 };
        } else {
            let mut first = 0u32;
            if !wd.qself && wd.cnt > 0 && w0 < seg::SPECIAL {
                let ns0 = if wd.cnt == 1 { wd.ns_last } else { NS_TYPE };
                if ns0 == NS_VALUE && !nested && !(x == kk(k::PAT_IDENT) && !pbc) {
                    let mut r = lc.nl;
                    let mut f = 0;
                    while r > 0 && first == 0 {
                        f += 1;
                        if f > fuel::LOCALS {
                            o |= ovf::FUEL;
                            break;
                        }
                        let l = lc.l[r - 1];
                        if l[0] == w0 && l[2] <= i && i < l[3] && same_local_ctx(a, l[1], l[2], i) {
                            first = res::make(res::LOCAL, l[1]);
                        }
                        r -= 1;
                    }
                    m.note(class::LOCALS, f);
                }
            }
            // A nested item in a module declared in the body: that module's scope (`module_scope`).
            let (nbd, mmd) = match module_scope(t, nested, nested_def, mm) {
                Some(dm) => (0, dm),
                None => (nb, mm),
            };
            p = resolve_words(t, a, d0, &wd, first, &mut nc, &blocks[..nbd], d, dd, mmd, cr, ed, &mut o, m);
            p = def_site_retry(t, a, d0, crates, &wd, i, x, dd, mmd, p, &mut o, m);
        }
        // 2. Bindings: an identifier pattern is a fresh binding unless it names a constant or a unit constructor.
        if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) {
            let mut is_const = false;
            if res::class(p.res) == res::DEF && p.rest == 0 && x == kk(k::PAT_IDENT) && pbc {
                let dr = d0[res::payload(p.res) as usize];
                let dk_ = def_kind_of(dr);
                is_const = matches!(dk_, dk::CONST | dk::CONST_PARAM | dk::VARIANT | dk::STRUCT)
                    && (dk_ == dk::CONST || dk_ == dk::CONST_PARAM || def_attrs_of(dr) & da::HAS_CTOR != 0);
            }
            let name = a.payload[i as usize];
            if !is_const && name != sym::UNDERSCORE && nested && nested_binds {
                // A parameter of a nested fn: a binding of that item (its own body thread sees it as a local).
                p = PathOut { res: res::make(res::LOCAL, i), rest: 0, flags: 0 };
            }
            if !is_const && name != sym::UNDERSCORE && !nested {
                p = PathOut { res: res::make(res::LOCAL, i), rest: 0, flags: 0 };
                let (vf, se) = binding_scope(a, b, i, end, &mut o, m);
                // Alternatives of an or-pattern bind the same name once (the same name: with its syntax context, so
                // two `x`s of different macros in one pattern are two bindings).
                let mut dup = false;
                let mut f = 0;
                let nc = name_ctx(a, i);
                for r in (1..=lc.nl).rev() {
                    f += 1;
                    if f > fuel::LOCALS {
                        o |= ovf::FUEL;
                        break;
                    }
                    let l = lc.l[r - 1];
                    if l[0] == name && l[2] == vf && l[3] == se && name_ctx(a, l[1]) == nc {
                        dup = true;
                        p.res = res::make(res::LOCAL, l[1]);
                        break;
                    }
                }
                m.note(class::LOCALS, f);
                if !dup && !lc.add(name, i, vf, se, i, &mut o, m) {
                    st |= bst::LOCALS;
                }
            }
        }
        emit(out, first_out + cnt_max as usize, i, p, &mut st);
        i += 1;
    }
    m.note(class::WALK, fw);
    // The kernel's output slots of records it did not write stay zero.
    out.resize(first_out + cnt_max as usize, [0; 3]);
    st | status_of(o)
}
