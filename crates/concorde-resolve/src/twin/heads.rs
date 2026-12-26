//! Twin of `res_head_count` and `res_head_paths` (`shaders/heads.metal`): the header pass of a body. Collect needs
//! the body resolver's records only for the type paths and trait bounds in the headers of items declared inside
//! bodies; this pass gives exactly the records `body_paths` gives those nodes, with a fraction of its walk. It skips
//! every item-free body subtree (the splice's `NOT_HEADER` flag, `flags[node] & 1`): such a subtree declares no item
//! and no `use`, so the blocks and nested items in scope at the nodes it visits are the full walk's. It writes records
//! only for `TY_PATH` and `TRAIT_BOUND` nodes, which never read locals (their first segment is in the type
//! namespace), so it keeps none, and it leaves the owner fn's parameters out (patterns, no type paths).

use super::Meter;
use super::bodies::{Arena, BODY_BLOCKS, def_scope, emit, kk, outer_blocks, owner_node, starts_nested_item};
use super::class;
use super::locals::status_of;
use super::look::Tab;
use super::paths::{ModCache, def_has_generics, def_of_node0};
use super::scope::{
    BlockGlobs, FAST_NAME_CACHE, NameCache, Words, block_scope_mask, def_site_retry, module_scope, node_words,
    node_words_into, resolve_words, resolve_words_fast,
};
use crate::consts::{NONE, bst, fuel, ovf};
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
    if cnt_max == 0 {
        return 0;
    }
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
    // Items and `use`s of the blocks around the owner, as in `body_paths`.
    let mut blocks = [(0u32, 0u32); BODY_BLOCKS];
    let mut nb = outer_blocks(a, up, &mut blocks, &mut st, &mut o, m);
    let mut nested_until = 0u32;
    let mut nested_def = NONE;
    let mut nc = NameCache::new();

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
        while nb > 0 && i >= blocks[nb - 1].0.wrapping_add(a.size(blocks[nb - 1].0)) {
            nb -= 1;
        }
        if starts_nested_item(x) {
            nested_until = nested_until.max(i.wrapping_add(a.size(i)));
            nested_def = def_of_node0(d0, i, m);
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
        emit(out, first_out + cnt_max as usize, i, p, &mut st);
        i += 1;
    }
    m.note(class::WALK, fw);
    out.resize(first_out + cnt_max as usize, [0; 3]);
    st | status_of(o)
}

/// Single-pass byte-exact fast path for `resolve_heads_no_meters`: skips item-free bodies (`NOT_HEADER`) in O(1)
/// without touching `owner_node` / `outer_blocks`, avoids the preliminary `head_count` walk, skips generic-chain
/// walks for non-generic owners, and reuses a worker-persistent 256-entry [`ModCache`]. Returns `None` on rare edge
/// cases (`size > fuel::WALK`, missing owner def, or any fuel overflow) so the caller falls back to exact two-pass
/// `head_count` + `head_paths`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn head_paths_single_pass(
    t: &Tab<'_>,
    a: &Arena<'_>,
    flags: &[u32],
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    b: u32,
    out: &mut Vec<[u32; 3]>,
    nc: &mut NameCache<FAST_NAME_CACHE>,
    mc: &mut ModCache,
) -> Option<u32> {
    let mut bg = BlockGlobs::new();
    head_paths_single_pass_with(t, a, flags, d0, crates, b, out, nc, mc, &mut bg)
}

/// Like [`head_paths_single_pass`], reusing a worker-persistent [`BlockGlobs`] so per-body setup avoids a 320-byte
/// stack memset when `nb == 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn head_paths_single_pass_with(
    t: &Tab<'_>,
    a: &Arena<'_>,
    flags: &[u32],
    d0: &[[u32; 4]],
    crates: &[[u32; 4]],
    b: u32,
    out: &mut Vec<[u32; 3]>,
    nc: &mut NameCache<FAST_NAME_CACHE>,
    mc: &mut ModCache,
    block_globs: &mut BlockGlobs,
) -> Option<u32> {
    if a.size(b) > fuel::WALK {
        return None;
    }
    let end = b.wrapping_add(a.size(b));
    // O(1) fast exit for the ~98% of bodies whose top-level block carries `NOT_HEADER`.
    let mut i = b + 1;
    while i < end {
        let x = a.kind(i);
        if x == kk(k::FN_BODY) || x == kk(k::CONST_INIT) || flags[i as usize] & NOT_HEADER != 0 {
            i = i.wrapping_add(a.size(i));
            continue;
        }
        break;
    }
    if i >= end {
        return Some(0);
    }

    let first_out = out.len();
    let mut m = Meter::default();
    let mut o = 0u32;
    let mut st = 0u32;
    let up = owner_node(a, b, &mut o, &mut m);
    let d = if up == NONE { NONE } else { def_of_node0(d0, up, &mut m) };
    if d == NONE || (o & ovf::FUEL) != 0 {
        return None;
    }
    let (mm, cr, ed) = def_scope(t, crates, d);
    let d_no_generics = !def_has_generics(a, d0, d, &mut o, &mut m);
    if (o & ovf::FUEL) != 0 {
        return None;
    }
    let mut blocks = [(0u32, 0u32); BODY_BLOCKS];
    let mut nb = outer_blocks(a, up, &mut blocks, &mut st, &mut o, &mut m);
    let mut block_end = [0u32; BODY_BLOCKS];
    for bi in 0..nb {
        block_end[bi] = blocks[bi].0.wrapping_add(a.size(blocks[bi].0));
    }
    block_globs.reset_range(nb);
    let mut nested_until = 0u32;
    let mut nested_def = NONE;
    let mut wd = Words::default();
    nc.reset();

    while i < end {
        let x = a.kind(i);
        if x == kk(k::FN_BODY) || x == kk(k::CONST_INIT) || flags[i as usize] & NOT_HEADER != 0 {
            i = i.wrapping_add(a.size(i));
            continue;
        }
        while nb > 0 && i >= block_end[nb - 1] {
            nb -= 1;
        }
        if starts_nested_item(x) {
            nested_until = nested_until.max(i.wrapping_add(a.size(i)));
            nested_def = def_of_node0(d0, i, &mut m);
        }
        let nested = i < nested_until;
        let dd = if nested && nested_def != NONE { nested_def } else { d };
        if x == kk(k::E_BLOCK) {
            let bm = block_scope_mask(a, i, &mut o, &mut m);
            if bm != 0 {
                if nb < BODY_BLOCKS {
                    blocks[nb] = (i, bm);
                    block_end[nb] = i.wrapping_add(a.size(i));
                    block_globs.reset_slot(nb);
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
        node_words_into::<true>(t, a, i, x, cr, &mut o, &mut m, &mut wd);
        let (nbd, mmd) = match module_scope(t, nested, nested_def, mm) {
            Some(dm) => (0, dm),
            None => (nb, mm),
        };
        let mut p = resolve_words_fast(
            t,
            a,
            d0,
            &wd,
            0,
            nc,
            &blocks[..nbd],
            d,
            dd,
            mmd,
            cr,
            ed,
            &mut o,
            &mut m,
            d_no_generics && dd == d,
            Some(mc),
            Some(block_globs),
        );
        p = def_site_retry(t, a, d0, crates, &wd, i, x, dd, mmd, p, &mut o, &mut m);
        out.push([i, p.res, p.flags | p.rest.min(crate::consts::pf::REST_MASK)]);
        i += 1;
    }
    if out.len() == first_out {
        // Two-pass `head_count` returns 0, so `head_paths` returns 0 immediately without any status bits.
        return Some(0);
    }
    if (o & ovf::FUEL) != 0 {
        out.truncate(first_out);
        return None;
    }
    Some(st | status_of(o))
}
