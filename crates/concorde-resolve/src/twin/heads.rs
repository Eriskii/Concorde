//! Twin of `res_head_count` and `res_head_paths` (`shaders/heads.metal`): the header pass of a body. Collect needs
//! the body resolver's records only for the type paths and trait bounds in the headers of items declared inside
//! bodies; this pass gives exactly the records `body_paths` gives those nodes, with a fraction of its walk. It skips
//! every item-free body subtree (the splice's `NOT_HEADER` flag, `flags[node] & 1`): such a subtree declares no item
//! and no `use`, so the blocks and nested items in scope at the nodes it visits are the full walk's. It writes records
//! only for `TY_PATH` and `TRAIT_BOUND` nodes, which never read locals (their first segment is in the type
//! namespace), so it keeps none, and it leaves the owner fn's parameters out (patterns, no type paths).

use super::Meter;
use super::bodies::{Arena, is_def_kind, kk};
use super::class;
use super::locals::status_of;
use super::look::Tab;
use super::paths::def_of_node0;
use super::scope::{NameCache, block_has_scope_items, def_site_retry, module_scope, node_words, resolve_words};
use crate::consts::{NONE, bst, fuel, ovf, pf};
use concorde_syntax::ast as k;

/// The splice's `NOT_HEADER` bit: a body node whose subtree holds no item.
pub const NOT_HEADER: u32 = 1;

fn is_head_path(x: u32) -> bool {
    x == kk(k::TY_PATH) || x == kk(k::TRAIT_BOUND)
}

/// `res_head_count`: the number of records of body `b`'s header pass.
pub fn head_count(a: &Arena<'_>, flags: &[u32], b: u32, m: &mut Meter, o: &mut u32) -> u32 {
    let end = b.wrapping_add(a.size(b));
    let (mut cnt, mut f) = (0u32, 0u32);
    let mut i = b + 1;
    while i < end {
        f += 1;
        if f > fuel::WALK {
            *o |= ovf::FUEL;
            break;
        }
        let x = a.kind(i);
        if x == kk(k::FN_BODY) || x == kk(k::CONST_INIT) || flags[i as usize] & NOT_HEADER != 0 {
            i = i.wrapping_add(a.size(i));
            continue;
        }
        if is_head_path(x) {
            cnt += 1;
        }
        i += 1;
    }
    m.note(class::WALK, f);
    cnt
}

/// `res_head_paths`: the header pass's records of body `b` (at most `cnt_max`) appended to `out`; returns its `bst`
/// bits.
pub fn head_paths(
    t: &Tab<'_>,
    a: &Arena<'_>,
    flags: &[u32],
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    b: u32,
    cnt_max: u32,
    out: &mut Vec<[u32; 3]>,
    m: &mut Meter,
) -> u32 {
    let first_out = out.len();
    let mut o = 0u32;
    let mut st = 0u32;
    let mut up = a.parent[b as usize];
    let mut f = 0;
    while up != NONE && !is_def_kind(a.kind(up)) {
        f += 1;
        if f > fuel::UP {
            o |= ovf::FUEL;
            up = NONE;
            break;
        }
        up = a.parent[up as usize];
    }
    m.note(class::UP, f);
    let d = if up == NONE { NONE } else { def_of_node0(d0, up, m) };
    let end = b.wrapping_add(a.size(b));
    if d == NONE {
        out.resize(first_out + cnt_max as usize, [0; 3]);
        return st | bst::OWNER | status_of(o);
    }
    let mut mm = t.d1[d as usize][0];
    let cr = t.d1[d as usize][2];
    if mm == NONE {
        mm = t.d1[d as usize][1];
    }
    let ed = crates[cr as usize][3] & 3;
    let mut blocks = [0u32; super::bodies::BODY_BLOCKS];
    let mut nb = 0usize;
    let mut nested_until = 0u32;
    let mut nested_def = NONE;
    let mut nc = NameCache::new();

    // Items and `use`s of the blocks around the owner, as in `body_paths`.
    {
        let mut anc = [0u32; super::bodies::BODY_BLOCKS];
        let mut na = 0usize;
        let mut q = a.parent[up as usize];
        let mut f = 0;
        while q != NONE && na < super::bodies::BODY_BLOCKS {
            f += 1;
            if f > fuel::UP {
                o |= ovf::FUEL;
                break;
            }
            // A module declared in a body starts a new scope: the blocks around it are not.
            if a.kind(q) == kk(k::MOD) {
                break;
            }
            if a.kind(q) == kk(k::E_BLOCK) && block_has_scope_items(a, q, &mut o, m) {
                anc[na] = q;
                na += 1;
            }
            q = a.parent[q as usize];
        }
        m.note(class::UP, f);
        if na == super::bodies::BODY_BLOCKS && q != NONE {
            st |= bst::BLOCKS;
        }
        for r in (1..=na).rev() {
            blocks[nb] = anc[r - 1];
            nb += 1;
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
        if x == kk(k::FN_BODY) || x == kk(k::CONST_INIT) || flags[i as usize] & NOT_HEADER != 0 {
            i = i.wrapping_add(a.size(i));
            continue;
        }
        while nb > 0 && i >= blocks[nb - 1].wrapping_add(a.size(blocks[nb - 1])) {
            nb -= 1;
        }
        if is_def_kind(x)
            && x != kk(k::TYPE_PARAM)
            && x != kk(k::CONST_PARAM)
            && x != kk(k::FIELD)
            && x != kk(k::VARIANT)
            && x != kk(k::MACRO_RULES)
        {
            nested_until = nested_until.max(i.wrapping_add(a.size(i)));
            nested_def = def_of_node0(d0, i, m);
        }
        let nested = i < nested_until;
        let dd = if nested && nested_def != NONE { nested_def } else { d };
        if x == kk(k::E_BLOCK) {
            if block_has_scope_items(a, i, &mut o, m) {
                if nb < super::bodies::BODY_BLOCKS {
                    blocks[nb] = i;
                    nb += 1;
                } else {
                    st |= bst::BLOCKS;
                }
            }
            i += 1;
            continue;
        }
        if !is_head_path(x) {
            i += 1;
            continue;
        }
        let wd = node_words(t, a, i, x, cr, &mut o, m);
        let (nbd, mmd) = match module_scope(t, nested, nested_def, mm) {
            Some(dm) => (0, dm),
            None => (nb, mm),
        };
        let mut p = resolve_words(t, a, d0, &wd, 0, &mut nc, &blocks[..nbd], d, dd, mmd, cr, ed, &mut o, m);
        p = def_site_retry(t, a, d0, crates, &wd, i, x, dd, mmd, p, &mut o, m);
        if p.rest > pf::REST_MASK {
            p.rest = pf::REST_MASK;
        }
        if out.len() < first_out + cnt_max as usize {
            out.push([i, p.res, p.flags | p.rest]);
        } else {
            st |= bst::OUT;
        }
        i += 1;
    }
    m.note(class::WALK, fw);
    out.resize(first_out + cnt_max as usize, [0; 3]);
    st | status_of(o)
}
