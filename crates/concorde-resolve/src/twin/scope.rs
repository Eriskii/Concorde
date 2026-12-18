//! Twin of the scope lookups of the body kernel (`shaders/scope.metal`): items and `use`s declared in blocks, the
//! segment words of a path node, the per-thread cache of first-segment lookups, and the resolution of a path from its
//! words.

use super::bodies::kk;
use super::look::{LK_FOUND, Tab};
use super::paths::{
    Arena, PATH_MAX_SEGS, PathOut, def_of_node0, first_named, qself_finish, resolve_qself, resolve_segs, resolve_tail,
    seg_word,
};
use super::{Meter, class};
use crate::consts::{ABSENT, NONE, NS_TYPE, NS_VALUE, fuel, ovf, pf, res, seg};
use concorde_lex::sym;
use concorde_syntax::ast as k;

/// Use trees from a leaf up to the root tree (`CHAIN_MAX` in `tables.metal`).
const CHAIN_MAX: usize = 16;

fn is_type_item(x: u32) -> bool {
    [k::STRUCT, k::UNION, k::ENUM, k::TRAIT, k::TYPE_ALIAS, k::MOD].iter().any(|&d| kk(d) == x)
}

/// `foreign_item`: the item of the `extern` block `eb` named `name`, in namespace `ns` (`fn`s and `static`s are values,
/// `type`s types); 0 if none.
fn foreign_item(a: &Arena<'_>, d0: &[[u32; 4]], eb: u32, name: u32, ns: u32, o: &mut u32, m: &mut Meter) -> u32 {
    let end = eb.wrapping_add(a.size(eb));
    let mut c = eb + 1;
    let (mut f, mut r) = (0u32, 0u32);
    while c < end && r == 0 {
        f += 1;
        if f > fuel::KIDS {
            *o |= ovf::FUEL;
            break;
        }
        let list = c;
        c = c.wrapping_add(a.size(list));
        if a.kind(list) != kk(k::ITEM_LIST) {
            continue;
        }
        let lend = list.wrapping_add(a.size(list));
        let mut i = list + 1;
        let mut fi = 0u32;
        while i < lend {
            fi += 1;
            if fi > fuel::KIDS {
                *o |= ovf::FUEL;
                break;
            }
            let cur = i;
            i = i.wrapping_add(a.size(cur));
            let x = a.kind(cur);
            let ok = if ns == NS_VALUE {
                x == kk(k::FN) || x == kk(k::STATIC)
            } else {
                ns == NS_TYPE && x == kk(k::TYPE_ALIAS)
            };
            if ok && a.payload[cur as usize] == name {
                let d = def_of_node0(d0, cur, m);
                if d != NONE {
                    r = res::make(res::DEF, d);
                    break;
                }
            }
        }
        m.note(class::KIDS, fi);
    }
    m.note(class::KIDS, f);
    r
}

/// `block_item`: the item declared directly in block `blk` named `name`, in namespace `ns`, or an item of an `extern`
/// block declared there (`extern "Rust" { fn panic_impl(..) -> !; }` in `core::panicking::panic_fmt`).
fn block_item(a: &Arena<'_>, d0: &[[u32; 4]], blk: u32, name: u32, ns: u32, o: &mut u32, m: &mut Meter) -> u32 {
    let end = blk.wrapping_add(a.size(blk));
    let mut c = blk + 1;
    let (mut f, mut r) = (0u32, 0u32);
    while c < end {
        f += 1;
        if f > fuel::KIDS {
            *o |= ovf::FUEL;
            break;
        }
        let cur = c;
        c = c.wrapping_add(a.size(cur));
        if a.kind(cur) == kk(k::EXTERN_BLOCK) {
            r = foreign_item(a, d0, cur, name, ns, o, m);
            if r != 0 {
                break;
            }
            continue;
        }
        if a.payload[cur as usize] != name {
            continue;
        }
        let x = a.kind(cur);
        let ok = if ns == NS_TYPE {
            is_type_item(x)
        } else if ns == NS_VALUE {
            x == kk(k::FN)
                || x == kk(k::CONST)
                || x == kk(k::STATIC)
                || (x == kk(k::STRUCT) && a.flags(cur) & k::F_NAMED == 0)
        } else {
            false
        };
        if ok {
            let d = def_of_node0(d0, cur, m);
            if d != NONE {
                r = res::make(res::DEF, d);
                break;
            }
        }
    }
    m.note(class::KIDS, f);
    r
}

/// `block_extern_crate`: the crate an `extern crate x [as y];` declared directly in block `blk` binds under `name` (its
/// alias, else its crate name) in the type namespace, as the root of that crate (`self`: the body's crate `cr`);
/// rustc binds a block's `extern crate` in that block's scope only (serde_derive's `const _: () = { extern crate serde
/// as _serde; impl _serde::Serialize for .. }`).
fn block_extern_crate(t: &Tab<'_>, a: &Arena<'_>, blk: u32, name: u32, cr: u32, o: &mut u32, m: &mut Meter) -> u32 {
    let end = blk.wrapping_add(a.size(blk));
    let mut c = blk + 1;
    let (mut f, mut r) = (0u32, 0u32);
    'kids: while c < end {
        f += 1;
        if f > fuel::KIDS {
            *o |= ovf::FUEL;
            break;
        }
        let cur = c;
        c = c.wrapping_add(a.size(cur));
        if a.kind(cur) != kk(k::EXTERN_CRATE) {
            continue;
        }
        // The alias (a `NAME` child), else the crate's name.
        let mut own = a.payload[cur as usize];
        let (end2, mut g) = (cur.wrapping_add(a.size(cur)), cur + 1);
        while g < end2 {
            f += 1;
            if f > fuel::KIDS {
                *o |= ovf::FUEL;
                break 'kids;
            }
            if a.kind(g) == kk(k::NAME) {
                own = a.payload[g as usize];
            }
            g = g.wrapping_add(a.size(g));
        }
        if own != name {
            continue;
        }
        let src = a.payload[cur as usize];
        let target = if src == sym::KW_SELF_LOWER { cr } else { t.ext_find(cr, src, m) };
        if target != NONE {
            r = res::make(res::DEF, t.croot_def[target as usize]);
        }
        break;
    }
    m.note(class::KIDS, f);
    r
}

/// `module_scope`: the module scope of a path in the header of the nested item `nested_def` of a body whose owner's
/// module is `mm`, when a module declared in the body holds the item (`fn f() { mod kw { pub fn g() -> T { .. } } }`):
/// that module (`d1[def].0`, the innermost module above the def), whose items are in scope and none of the blocks
/// around it (a module starts a new scope, as in rustc). `None` for an item of the body's own scope.
pub(super) fn module_scope(t: &Tab<'_>, nested: bool, nested_def: u32, mm: u32) -> Option<u32> {
    if !nested || nested_def == NONE {
        return None;
    }
    let dm = t.d1[nested_def as usize][0];
    (dm != NONE && dm != mm).then_some(dm)
}

const BS_TYPE: u32 = 1;
const BS_VAL: u32 = 2;
const BS_EXT: u32 = 4;
const BS_USE_EXPL: u32 = 8;
const BS_USE_GLOB: u32 = 16;
const BS_ALL: u32 = 31;

/// `block_scope_mask`: bitmask of scope items/uses declared directly in block `blk` (0 when none).
pub(super) fn block_scope_mask(a: &Arena<'_>, blk: u32, o: &mut u32, m: &mut Meter) -> u32 {
    let end = blk.wrapping_add(a.size(blk));
    let mut c = blk + 1;
    let (mut f, mut mask) = (0u32, 0u32);
    while c < end {
        f += 1;
        if f > fuel::KIDS {
            *o |= ovf::FUEL;
            mask = BS_ALL;
            break;
        }
        let cur = c;
        c = c.wrapping_add(a.size(cur));
        let x = a.kind(cur);
        if x == kk(k::EXTERN_BLOCK) {
            mask |= BS_TYPE | BS_VAL;
        } else if x == kk(k::EXTERN_CRATE) {
            mask |= BS_EXT;
        } else if x == kk(k::USE) {
            if mask & (BS_USE_EXPL | BS_USE_GLOB) != (BS_USE_EXPL | BS_USE_GLOB) {
                let uend = cur.wrapping_add(a.size(cur));
                let mut lf = cur + 1;
                let mut fi = 0u32;
                while lf < uend {
                    fi += 1;
                    if fi > fuel::KIDS {
                        *o |= ovf::FUEL;
                        mask |= BS_USE_EXPL | BS_USE_GLOB;
                        break;
                    }
                    let leaf = lf;
                    lf += 1;
                    if a.kind(leaf) != kk(k::USE_TREE) {
                        continue;
                    }
                    let fl = a.flags(leaf);
                    if fl & k::F_GROUP != 0 {
                        continue;
                    }
                    mask |= if fl & k::F_GLOB != 0 { BS_USE_GLOB } else { BS_USE_EXPL };
                    if mask & (BS_USE_EXPL | BS_USE_GLOB) == (BS_USE_EXPL | BS_USE_GLOB) {
                        break;
                    }
                }
                m.note(class::KIDS, fi);
            }
        } else {
            if is_type_item(x) {
                mask |= BS_TYPE;
            }
            if x == kk(k::FN)
                || x == kk(k::CONST)
                || x == kk(k::STATIC)
                || (x == kk(k::STRUCT) && a.flags(cur) & k::F_NAMED == 0)
            {
                mask |= BS_VAL;
            }
        }
        if mask == BS_ALL {
            break;
        }
    }
    m.note(class::KIDS, f);
    mask
}

/// `tree_segs`: the leading path segments of use tree `t`.
fn tree_segs(a: &Arena<'_>, t: u32, o: &mut u32, m: &mut Meter) -> u32 {
    let end = t.wrapping_add(a.size(t));
    let mut c = t + 1;
    let (mut n, mut f) = (0u32, 0u32);
    while c < end && a.kind(c) == kk(k::PATH_SEG) {
        f += 1;
        if f > fuel::KIDS {
            *o |= ovf::FUEL;
            break;
        }
        n += 1;
        c = c.wrapping_add(a.size(c));
    }
    m.note(class::KIDS, f);
    n
}

/// `tree_chain`: the use trees from `leaf` up to the root tree; their number.
fn tree_chain(a: &Arena<'_>, leaf: u32, chain: &mut [u32; CHAIN_MAX]) -> usize {
    let mut n = 0;
    let mut t = leaf;
    while n < CHAIN_MAX {
        chain[n] = t;
        n += 1;
        let p = a.parent[t as usize];
        if p == NONE {
            break;
        }
        if a.kind(p) == kk(k::USE_TREE) {
            t = p;
            continue;
        }
        break;
    }
    n
}

/// `use_words`: the segment words of use-tree leaf `leaf` (the trees from the root down to it; a trailing `self` of a
/// non-glob leaf dropped) and their number.
pub(super) fn use_words(
    t: &Tab<'_>,
    a: &Arena<'_>,
    leaf: u32,
    cr: u32,
    o: &mut u32,
    m: &mut Meter,
) -> ([u32; PATH_MAX_SEGS], usize) {
    let mut chain = [0u32; CHAIN_MAX];
    let depth = tree_chain(a, leaf, &mut chain);
    let mut sw = [0u32; PATH_MAX_SEGS];
    let mut cnt = 0usize;
    if a.flags(chain[depth - 1]) & k::F_GLOBAL != 0 {
        sw[cnt] = seg::ROOT;
        cnt += 1;
    }
    for ci in (1..=depth).rev() {
        let tn = chain[ci - 1];
        let nsg = tree_segs(a, tn, o, m);
        let mut s = tn + 1;
        let mut q = 0;
        while q < nsg && cnt < PATH_MAX_SEGS {
            sw[cnt] = seg_word(a, t.wk, cr, s);
            cnt += 1;
            q += 1;
            s = s.wrapping_add(a.size(s));
        }
    }
    if cnt >= 2 && sw[cnt - 1] == seg::SELF_MOD && a.flags(leaf) & k::F_GLOB == 0 {
        cnt -= 1;
    }
    (sw, cnt)
}

/// `resolve_block_use_segs`: resolves a block `use` path `sw[..cnt]` (of leaf `skip_lf`) in namespace `ns_last`: a
/// relative first segment may name an item, an `extern crate`, or an explicit `use` binding declared in `blocks`
/// (innermost first, up to 4 chained `use` hops), else the enclosing def / module scope.
fn resolve_block_use_segs(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    blocks: &[(u32, u32)],
    d: u32,
    mm: u32,
    cr: u32,
    sw: &[u32],
    cnt: u32,
    skip_lf: u32,
    ns_last: u32,
    ed: u32,
    o: &mut u32,
    m: &mut Meter,
) -> PathOut {
    let mut cur = [0u32; PATH_MAX_SEGS];
    let mut n = (cnt as usize).min(PATH_MAX_SEGS);
    cur[..n].copy_from_slice(&sw[..n]);
    let mut cur_nb = blocks.len();
    let mut skip = skip_lf;
    let mut expanded = false;
    for _ in 0..4u32 {
        if n == 0 || cur[0] >= seg::SPECIAL {
            break;
        }
        let ns0 = if n == 1 { ns_last } else { NS_TYPE };
        let need_item = if ns0 == NS_TYPE { BS_TYPE } else { BS_VAL };
        let mut first = 0u32;
        let mut q = cur_nb;
        while q > 0 && first == 0 {
            let (blk, bm) = blocks[q - 1];
            if bm & need_item != 0 {
                first = block_item(a, d0, blk, cur[0], ns0, o, m);
            }
            if first == 0 && ns0 == NS_TYPE && bm & BS_EXT != 0 {
                first = block_extern_crate(t, a, blk, cur[0], cr, o, m);
            }
            q -= 1;
        }
        if first != 0 {
            let p = resolve_tail(t, d0, &cur, n as u32, 1, first, NONE, mm, ns_last, 0, o, m);
            if !expanded || !unresolved(&p) {
                return p;
            }
            break;
        }
        // Check explicit (non-glob) `use` items in `blocks[..cur_nb]` binding `cur[0]`, splicing their target words
        // before `cur[1..n]` (`use $crate::proc::overloads; use overloads::regular::Regular;` in `naga`).
        let mut found_use = false;
        let mut q = cur_nb;
        'blocks: while q > 0 && !found_use {
            let (blk, bm) = blocks[q - 1];
            if bm & BS_USE_EXPL == 0 {
                q -= 1;
                continue;
            }
            let end = blk.wrapping_add(a.size(blk));
            let mut c = blk + 1;
            let mut fo = 0u32;
            while c < end && !found_use {
                fo += 1;
                if fo > fuel::KIDS {
                    *o |= ovf::FUEL;
                    break;
                }
                let cur_stmt = c;
                c = c.wrapping_add(a.size(cur_stmt));
                if a.kind(cur_stmt) != kk(k::USE) {
                    continue;
                }
                let uend = cur_stmt.wrapping_add(a.size(cur_stmt));
                let mut lf2 = cur_stmt + 1;
                let mut fi = 0u32;
                while lf2 < uend {
                    fi += 1;
                    if fi > fuel::KIDS {
                        *o |= ovf::FUEL;
                        break;
                    }
                    let leaf = lf2;
                    lf2 += 1;
                    if leaf == skip {
                        continue;
                    }
                    if a.kind(leaf) != kk(k::USE_TREE) || a.flags(leaf) & (k::F_GROUP | k::F_GLOB) != 0 {
                        continue;
                    }
                    let alias = a.payload[leaf as usize];
                    if alias == sym::UNDERSCORE || (alias != NONE && alias != cur[0]) {
                        continue;
                    }
                    let (sw2, cnt2) = use_words(t, a, leaf, cr, o, m);
                    if cnt2 == 0 {
                        continue;
                    }
                    let bound = if alias != NONE { alias } else { sw2[cnt2 - 1] };
                    if bound != cur[0] {
                        continue;
                    }
                    if (cnt2 == 1 && sw2[0] == cur[0]) || cnt2 + n - 1 > PATH_MAX_SEGS {
                        continue;
                    }
                    let shift = cnt2 - 1;
                    for j in (1..n).rev() {
                        cur[j + shift] = cur[j];
                    }
                    cur[..cnt2].copy_from_slice(&sw2[..cnt2]);
                    n = cnt2 + n - 1;
                    cur_nb = q;
                    skip = leaf;
                    expanded = true;
                    found_use = true;
                    m.note(class::KIDS, fi);
                    m.note(class::KIDS, fo);
                    break 'blocks;
                }
                m.note(class::KIDS, fi);
            }
            m.note(class::KIDS, fo);
            q -= 1;
        }
        if !found_use {
            break;
        }
    }
    let p = resolve_segs(t, a, d0, d, mm, cr, &cur, n as u32, ns_last, ed, o, m);
    if expanded && unresolved(&p) {
        return resolve_segs(t, a, d0, d, mm, cr, sw, cnt, ns_last, ed, o, m);
    }
    p
}

/// `use_leaf_res`: what use-tree leaf `leaf` of a block imports, resolved in `blocks` + the owner's scope like
/// `block_use` does: a glob's container, else the type namespace (traits brought into scope, also as `_`), else the
/// value namespace.
pub(super) fn use_leaf_res(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    leaf: u32,
    blocks: &[(u32, u32)],
    d: u32,
    mm: u32,
    cr: u32,
    ed: u32,
    o: &mut u32,
    m: &mut Meter,
) -> PathOut {
    let (sw, cnt) = use_words(t, a, leaf, cr, o, m);
    if cnt == 0 {
        return PathOut { res: 0, rest: 0, flags: pf::UNRESOLVED };
    }
    let p = resolve_block_use_segs(t, a, d0, blocks, d, mm, cr, &sw, cnt as u32, leaf, NS_TYPE, ed, o, m);
    if a.flags(leaf) & k::F_GLOB != 0 || (p.res != 0 && res::class(p.res) != res::ERR) {
        return p;
    }
    resolve_block_use_segs(t, a, d0, blocks, d, mm, cr, &sw, cnt as u32, leaf, NS_VALUE, ed, o, m)
}

/// `block_use`: the `use` leaf of block `blocks.last()` that binds `name`, resolved in `blocks` + the owner's scope; 0
/// if none. With `glob`, the glob leaves instead (`use super::*;` or `use LocalEnum::*;` in a body): `name` looked up
/// in the container their path names (a block's explicit names come first, then its globs, then the blocks around).
fn block_use(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    blocks: &[(u32, u32)],
    name: u32,
    ns: u32,
    glob: bool,
    d: u32,
    mm: u32,
    cr: u32,
    ed: u32,
    o: &mut u32,
    m: &mut Meter,
) -> u32 {
    let Some(&(blk, _)) = blocks.last() else { return 0 };
    let end = blk.wrapping_add(a.size(blk));
    let mut c = blk + 1;
    let (mut fo, mut r) = (0u32, 0u32);
    'items: while c < end {
        fo += 1;
        if fo > fuel::KIDS {
            *o |= ovf::FUEL;
            break;
        }
        let cur = c;
        c = c.wrapping_add(a.size(cur));
        if a.kind(cur) != kk(k::USE) {
            continue;
        }
        let uend = cur.wrapping_add(a.size(cur));
        let mut lf = cur + 1;
        let mut fi = 0u32;
        while lf < uend {
            fi += 1;
            if fi > fuel::KIDS {
                *o |= ovf::FUEL;
                break;
            }
            let leaf = lf;
            lf += 1;
            let want = if glob { k::F_GLOB } else { 0 };
            if a.kind(leaf) != kk(k::USE_TREE) || a.flags(leaf) & (k::F_GROUP | k::F_GLOB) != want {
                continue;
            }
            let (sw, cnt) = use_words(t, a, leaf, cr, o, m);
            if cnt == 0 {
                continue;
            }
            if glob {
                let p = resolve_block_use_segs(t, a, d0, blocks, d, mm, cr, &sw, cnt as u32, leaf, NS_TYPE, ed, o, m);
                if p.rest != 0 || res::class(p.res) != res::DEF {
                    continue;
                }
                let cont = t.d1[res::payload(p.res) as usize][1];
                if cont == NONE {
                    continue;
                }
                let l = t.look_in(cont, ns, name, NONE, [NONE; 3], mm, o, m);
                if l.status == LK_FOUND && l.res != 0 && l.res != ABSENT && res::class(l.res) != res::ERR {
                    r = l.res;
                    m.note(class::KIDS, fi);
                    break 'items;
                }
                continue;
            }
            let alias = a.payload[leaf as usize];
            let bound = if alias != NONE { alias } else { sw[cnt - 1] };
            if bound != name || alias == sym::UNDERSCORE {
                continue;
            }
            let p = resolve_block_use_segs(t, a, d0, blocks, d, mm, cr, &sw, cnt as u32, leaf, ns, ed, o, m);
            if p.res != 0 && res::class(p.res) != res::ERR {
                r = p.res;
                m.note(class::KIDS, fi);
                break 'items;
            }
        }
        m.note(class::KIDS, fi);
    }
    m.note(class::KIDS, fo);
    r
}

/// `param_pattern`: the pattern of parameter `pr` (its first child of a pattern kind), or `NONE`.
pub(super) fn param_pattern(a: &Arena<'_>, pr: u32, o: &mut u32, m: &mut Meter) -> u32 {
    let end = pr.wrapping_add(a.size(pr));
    let mut c = pr + 1;
    let (mut f, mut r) = (0u32, NONE);
    while c < end {
        f += 1;
        if f > fuel::KIDS {
            *o |= ovf::FUEL;
            break;
        }
        let x = a.kind(c);
        if x >= kk(k::PAT_WILD) && x <= kk(k::PAT_CONST) {
            r = c;
            break;
        }
        c = c.wrapping_add(a.size(c));
    }
    m.note(class::KIDS, f);
    r
}

/// Segment words and namespace of a path node (`struct Words` in `bodies.metal`).
pub(super) struct Words {
    pub sw: [u32; PATH_MAX_SEGS],
    pub cnt: usize,
    pub ns_last: u32,
    pub qself: bool,
    pub nt: u32,
    /// An identifier pattern that may name a constant (no `ref`, `mut` or `@`).
    pub pbc: bool,
}

/// `node_words`: the segment words of record node `i` (of kind `x`) in crate `cr`.
pub(super) fn node_words(t: &Tab<'_>, a: &Arena<'_>, i: u32, x: u32, cr: u32, o: &mut u32, m: &mut Meter) -> Words {
    let mut wd = Words { sw: [0; PATH_MAX_SEGS], cnt: 0, ns_last: NS_VALUE, qself: false, nt: 0, pbc: false };
    let fl = a.flags(i);
    if x == kk(k::PAT_IDENT) || x == kk(k::PAT_FIELD) || x == kk(k::E_FIELD_INIT) {
        wd.sw[0] = a.payload[i as usize];
        wd.cnt = 1;
        wd.pbc = x == kk(k::PAT_IDENT) && fl & (k::F_PAT_REF | k::F_PAT_MUT | k::F_HAS_SUB) == 0;
        return wd;
    }
    let global = fl & k::F_GLOBAL != 0;
    if global {
        wd.sw[0] = seg::ROOT;
        wd.cnt = 1;
    }
    let e2 = i.wrapping_add(a.size(i));
    let mut c = i + 1;
    let mut f = 0;
    while c < e2 {
        f += 1;
        if f > fuel::KIDS {
            *o |= ovf::FUEL;
            break;
        }
        if a.kind(c) == kk(k::PATH_SEG) && wd.cnt < PATH_MAX_SEGS {
            wd.sw[wd.cnt] = seg_word(a, t.wk, cr, c);
            wd.cnt += 1;
        }
        c = c.wrapping_add(a.size(c));
    }
    m.note(class::KIDS, f);
    wd.qself = (x == kk(k::TY_PATH) || x == kk(k::E_PATH) || x == kk(k::PAT_PATH)) && fl & k::F_QSELF != 0;
    wd.nt = a.payload[i as usize];
    if wd.qself && global {
        wd.nt = wd.nt.wrapping_add(1);
    }
    if x == kk(k::TY_PATH) || x == kk(k::TRAIT_BOUND) {
        wd.ns_last = NS_TYPE;
    }
    // A struct literal's or pattern's path (its first child) names a type; a path after it is the `..base` value.
    let p = a.parent[i as usize];
    let pk = a.kind(p);
    let first = p.wrapping_add(1) == i;
    if (x == kk(k::E_PATH) && pk == kk(k::E_STRUCT) && first) || (x == kk(k::PAT_PATH) && pk == kk(k::PAT_STRUCT)) {
        wd.ns_last = NS_TYPE;
    }
    wd
}

/// Entries of a body thread's cache of first-segment lookups outside the locals.
pub const NAME_CACHE: usize = 16;

/// `struct NameCache` in `scope.metal`, direct-mapped. The lookup of a first segment past the locals (block items and
/// `use`s, the generics of the def in scope, the module scope) is a function of the name, the namespaces, that def and
/// the innermost block with items (whose ancestors with items are the rest of the stack); module and crate are the
/// body's.
pub struct NameCache {
    key: [[u32; 4]; NAME_CACHE],
    val: [[u32; 2]; NAME_CACHE],
}

impl NameCache {
    pub fn new() -> Self {
        NameCache { key: [[NONE; 4]; NAME_CACHE], val: [[0; 2]; NAME_CACHE] }
    }
}

/// `scope_first`: block items and `use`s (innermost first; a const used as a generic argument as a value), then
/// `first_named`, through the cache.
fn scope_first(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    nc: &mut NameCache,
    blocks: &[(u32, u32)],
    d: u32,
    dd: u32,
    mm: u32,
    cr: u32,
    ed: u32,
    w0: u32,
    ns0: u32,
    ns_last: u32,
    n: u32,
    flags: &mut u32,
    o: &mut u32,
    m: &mut Meter,
) -> u32 {
    let single_ty = n == 1 && ns_last == NS_TYPE;
    let x = ns0 | (single_ty as u32) << 2;
    let top = blocks.last().map_or(NONE, |b| b.0);
    let slot = (w0 ^ dd.wrapping_mul(7) ^ top.wrapping_mul(13)) as usize & (NAME_CACHE - 1);
    if nc.key[slot] == [w0, x, dd, top] {
        *flags |= nc.val[slot][1];
        return nc.val[slot][0];
    }
    let need_item = if ns0 == NS_TYPE { BS_TYPE } else { BS_VAL };
    let mut first = 0u32;
    let mut fl = 0u32;
    let mut r = blocks.len();
    while r > 0 && first == 0 {
        let (blk, bm) = blocks[r - 1];
        if bm & need_item != 0 {
            first = block_item(a, d0, blk, w0, ns0, o, m);
        }
        if first == 0 && ns0 == NS_TYPE && bm & BS_EXT != 0 {
            first = block_extern_crate(t, a, blk, w0, cr, o, m);
        }
        if first == 0 && bm & BS_USE_EXPL != 0 {
            first = block_use(t, a, d0, &blocks[..r], w0, ns0, false, d, mm, cr, ed, o, m);
        }
        if first == 0 && bm & BS_USE_GLOB != 0 {
            first = block_use(t, a, d0, &blocks[..r], w0, ns0, true, d, mm, cr, ed, o, m);
        }
        r -= 1;
    }
    if first == 0 && single_ty {
        // A const item or const parameter used as a generic argument.
        let mut r = blocks.len();
        while r > 0 && first == 0 {
            let (blk, bm) = blocks[r - 1];
            if bm & BS_VAL != 0 {
                first = block_item(a, d0, blk, w0, NS_VALUE, o, m);
            }
            r -= 1;
        }
    }
    if first == 0 {
        first = first_named(t, a, d0, dd, mm, cr, w0, ns0, ns_last, n, &mut fl, o, m);
    }
    nc.key[slot] = [w0, x, dd, top];
    nc.val[slot] = [first, fl];
    *flags |= fl;
    first
}

/// `resolve_words`: a path from its words; `first` is what the locals gave its first segment (0: nothing). Then the
/// block items and `use`s (innermost first), the generics of `dd` and the module scope, and the rest of the path.
pub(super) fn resolve_words(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    wd: &Words,
    mut first: u32,
    nc: &mut NameCache,
    blocks: &[(u32, u32)],
    d: u32,
    dd: u32,
    mm: u32,
    cr: u32,
    ed: u32,
    o: &mut u32,
    m: &mut Meter,
) -> PathOut {
    let mut p = PathOut::default();
    let n = wd.cnt as u32;
    let w0 = if wd.cnt > 0 { wd.sw[0] } else { NONE };
    if !wd.qself && wd.cnt > 0 && w0 < seg::SPECIAL {
        let ns0 = if wd.cnt == 1 { wd.ns_last } else { NS_TYPE };
        if first == 0 {
            first = scope_first(t, a, d0, nc, blocks, d, dd, mm, cr, ed, w0, ns0, wd.ns_last, n, &mut p.flags, o, m);
        }
        if first != 0 {
            return resolve_tail(t, d0, &wd.sw, n, 1, first, NONE, mm, wd.ns_last, p.flags, o, m);
        }
    }
    let nt = wd.nt;
    if wd.qself && !blocks.is_empty() && nt != 0 && nt <= n && w0 < seg::SPECIAL {
        // The trait path of `<T as Trait>::Name` sees the items and `use`s of the blocks too (`use core::ptr::Pointee;`
        // before `size_of::<<T as Pointee>::Metadata>()` in core_simd's `cast`).
        let f = scope_first(t, a, d0, nc, blocks, d, dd, mm, cr, ed, w0, NS_TYPE, NS_TYPE, nt, &mut p.flags, o, m);
        if f != 0 {
            let tp = resolve_tail(t, d0, &wd.sw, nt, 1, f, NONE, mm, NS_TYPE, p.flags, o, m);
            return qself_finish(t, tp, &wd.sw, n, nt, wd.ns_last, mm, o, m);
        }
    }
    if wd.qself {
        resolve_qself(t, a, d0, dd, mm, cr, &wd.sw, n, wd.nt, wd.ns_last, ed, o, m)
    } else if wd.cnt > 0 {
        resolve_segs(t, a, d0, dd, mm, cr, &wd.sw, n, wd.ns_last, ed, o, m)
    } else {
        PathOut { res: res::make(res::ERR, 0), rest: 0, flags: pf::UNRESOLVED }
    }
}

fn unresolved(p: &PathOut) -> bool {
    p.res == 0 || res::class(p.res) == res::ERR || p.flags & pf::UNRESOLVED != 0
}

/// `def_site_retry`: def-site hygiene of `macro` (2.0). A path of record node `i` that the call site left unresolved,
/// written by such a macro (`Arena::ctx_site` of its first token's context), is resolved again in the module of the
/// macro's definition when that is not the body's module `mm` (`const_eval_select(..)` of `const_eval_select!` in a
/// `const_panic!` of another module). Identifier patterns and shorthand fields are left as they are.
pub(super) fn def_site_retry(
    t: &Tab<'_>,
    a: &Arena<'_>,
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    wd: &Words,
    i: u32,
    x: u32,
    dd: u32,
    mm: u32,
    p: PathOut,
    o: &mut u32,
    m: &mut Meter,
) -> PathOut {
    if !unresolved(&p)
        || a.ctx_site.is_empty()
        || ![k::E_PATH, k::TY_PATH, k::TRAIT_BOUND, k::PAT_PATH].contains(&(x as u16))
    {
        return p;
    }
    let site = a.ctx_site[a.tok_ctx[a.tok_lo[i as usize] as usize] as usize];
    let sd = if site == NONE { NONE } else { def_of_node0(d0, site, m) };
    if sd == NONE {
        return p;
    }
    let (sm, scr) = (t.d1[sd as usize][0], t.d1[sd as usize][2]);
    if sm == NONE || sm == mm {
        return p;
    }
    let ed = crates[scr as usize][3] & 3;
    let n = wd.cnt as u32;
    let q = if wd.qself {
        resolve_qself(t, a, d0, dd, sm, scr, &wd.sw, n, wd.nt, wd.ns_last, ed, o, m)
    } else {
        resolve_segs(t, a, d0, dd, sm, scr, &wd.sw, n, wd.ns_last, ed, o, m)
    };
    if unresolved(&q) { p } else { q }
}
