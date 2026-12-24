//! Body paths from the front's GPU body resolver (`concorde_resolve::bodies`, `World::bodies`) onto the flat bodies. A
//! record names an arena node, `World::merged_old` the expander node the splice made it from, and `Body::old` the flat
//! node flatten made of that expander node. The checker's conventions are kept:
//! - a binding (identifier or shorthand field pattern) has no `res`; a repeat of an or-pattern's binding gets `alias`;
//! - an identifier pattern that names a constant or a unit constructor has its `DEF`;
//! - a qualified path `<T as Tr>::x` has the resolution of its trait path (the checker finds `x` in the trait).

use crate::ast::{Body, NONE, k};
use concorde_resolve::bodies::BodyRes;
use concorde_resolve::consts::{dk, pf, res};
use concorde_ty::solve_cpu::World as SWorld;
use concorde_ty::solve_cpu::world::DefInfo;

/// The record index of every body leaf, by its expander node.
pub fn leaf_index(br: &BodyRes, merged_old: &[u32]) -> concorde_cpu::FxMap<u32, u32> {
    let n = br.bodies.len();
    // 1.25x headroom keeps hashbrown's load factor <= ~70% instead of clustering near 87.5% at 7/8 * 2^k boundaries.
    let cap = n.saturating_add(n >> 2);
    let mut map = concorde_cpu::FxMap::with_capacity_and_hasher(cap, Default::default());
    let chunks = br.bodies.chunks_exact(8);
    let rem = chunks.remainder();
    let mut base = 0u32;
    for ch in chunks {
        let keys = [
            merged_old[ch[0] as usize],
            merged_old[ch[1] as usize],
            merged_old[ch[2] as usize],
            merged_old[ch[3] as usize],
            merged_old[ch[4] as usize],
            merged_old[ch[5] as usize],
            merged_old[ch[6] as usize],
            merged_old[ch[7] as usize],
        ];
        for (j, k) in keys.into_iter().enumerate() {
            map.insert(k, base + j as u32);
        }
        base += 8;
    }
    for (j, &leaf) in rem.iter().enumerate() {
        map.insert(merged_old[leaf as usize], base + j as u32);
    }
    map
}

/// Fills `res`, `rest` and `alias` of `b` from its records, and `block_traits` from `blocks` (`Facts::block_traits` of
/// its def: arena block nodes); returns the number of paths that resolved to nothing.
pub fn apply(b: &mut Body, recs: &[[u32; 3]], blocks: &[(u32, u32)], merged_old: &[u32], sw: &SWorld) -> usize {
    let mut buf = Vec::new();
    apply_with_buf(b, recs, blocks, merged_old, &sw.defs, &mut buf)
}

/// `apply` with the block traits left out, for a caller that has the records before the facts' block traits: the
/// solver world's `defs` are all it reads of it (kinds and parents, final once it is built). `add_blocks` adds the
/// block traits later, with the same result.
pub fn apply_records(b: &mut Body, recs: &[[u32; 3]], merged_old: &[u32], defs: &[DefInfo]) -> usize {
    let mut buf = Vec::new();
    apply_with_buf(b, recs, &[], merged_old, defs, &mut buf)
}

/// The `block_traits` part of `apply` (records leave them alone, so the order of the two does not matter).
pub fn add_blocks(b: &mut Body, blocks: &[(u32, u32)], merged_old: &[u32]) {
    if blocks.is_empty() {
        return;
    }
    let mut buf = Vec::with_capacity(b.old.len());
    fill_by_old(b, &mut buf);
    for &(blk, t) in blocks {
        if let Some(n) = flat_of(&buf, merged_old, blk) {
            b.block_traits.push([n, n + b.size[n as usize], t]);
        }
    }
}

/// Populates `buf` with the flat nodes of `b` sorted by the expander node each was made from, reusing `buf`'s
/// allocation across bodies. Returns `true` when every `old` key in `buf` is unique (enabling the monotonic cursor
/// fast path in `apply_with_buf` with bit-identical results to full binary search).
fn fill_by_old(b: &Body, buf: &mut Vec<(u32, u32)>) -> bool {
    buf.clear();
    let mut sorted = true;
    let mut unique = true;
    let mut prev = 0u32;
    let mut has_prev = false;
    for (i, &o) in b.old.iter().enumerate() {
        if o != NONE {
            if has_prev {
                if o < prev {
                    sorted = false;
                } else if o == prev {
                    unique = false;
                }
            }
            prev = o;
            has_prev = true;
            buf.push((o, i as u32));
        }
    }
    if !sorted {
        buf.sort_unstable();
        unique = buf.windows(2).all(|w| w[0].0 != w[1].0);
    }
    unique
}

/// The flat node of arena node `arena_node` (`by_old`: filled by `fill_by_old`).
#[inline]
fn flat_of(by_old: &[(u32, u32)], merged_old: &[u32], arena_node: u32) -> Option<u32> {
    let o = *merged_old.get(arena_node as usize)?;
    by_old.binary_search_by_key(&o, |x| x.0).ok().map(|j| by_old[j].1)
}

/// Monotonic-cursor variant of `flat_of` for unique-key `by_old` slices (common case: records walk the body in
/// ascending arena order, hitting within a few entries of `*cur` without a full binary search).
#[inline]
fn flat_of_hint(by_old: &[(u32, u32)], merged_old: &[u32], arena_node: u32, cur: &mut usize) -> Option<u32> {
    let o = *merged_old.get(arena_node as usize)?;
    let n = by_old.len();
    let i = *cur;
    if i < n {
        let cur_o = by_old[i].0;
        if cur_o == o {
            return Some(by_old[i].1);
        }
        if cur_o < o {
            let hi = (i + 8).min(n);
            for (k, &(ko, v)) in by_old[i + 1..hi].iter().enumerate() {
                if ko >= o {
                    *cur = i + 1 + k;
                    return (ko == o).then_some(v);
                }
            }
            if hi < n {
                return match by_old[hi..].binary_search_by_key(&o, |x| x.0) {
                    Ok(j) => {
                        *cur = hi + j;
                        Some(by_old[hi + j].1)
                    }
                    Err(j) => {
                        *cur = hi + j;
                        None
                    }
                };
            }
            *cur = n;
            return None;
        }
    }
    match by_old.binary_search_by_key(&o, |x| x.0) {
        Ok(j) => {
            *cur = j;
            Some(by_old[j].1)
        }
        Err(j) => {
            *cur = j;
            None
        }
    }
}

/// Like `apply`, reusing `buf` across bodies to avoid per-body heap allocation.
pub(crate) fn apply_with_buf(
    b: &mut Body,
    recs: &[[u32; 3]],
    blocks: &[(u32, u32)],
    merged_old: &[u32],
    defs: &[impl super::flat::DefMeta],
    buf: &mut Vec<(u32, u32)>,
) -> usize {
    if recs.is_empty() && blocks.is_empty() {
        return 0;
    }
    let kind = |d: u32| defs.get(d as usize).map_or(0, super::flat::DefMeta::def_kind);
    let parent = |d: u32| defs.get(d as usize).map_or(NONE, super::flat::DefMeta::def_parent);
    let unique = fill_by_old(b, buf);
    let by_old = buf.as_slice();
    let flat = |arena_node: u32| flat_of(by_old, merged_old, arena_node);
    for &(blk, t) in blocks {
        if let Some(n) = flat(blk) {
            b.block_traits.push([n, n + b.size[n as usize], t]);
        }
    }
    let mut unresolved = 0;
    let mut cur = 0usize;
    // Direct-mapped 8-slot stack cache for `res::LOCAL` arena->resolved lookups (repeated `self`/local refs).
    let mut local_cache = [(NONE, 0u32); 8];
    for r in recs {
        // Nodes flatten leaves out (items inside the body and their headers, undefined-behavior checks) have none.
        let Some(n) = (if unique { flat_of_hint(by_old, merged_old, r[0], &mut cur) } else { flat(r[0]) }) else {
            continue;
        };
        let nu = n as usize;
        let mut rv = r[1];
        let mut rest = r[2] & pf::REST_MASK;
        if res::class(rv) == res::LOCAL {
            let ap = res::payload(rv);
            let slot = (ap as usize) & 7;
            if local_cache[slot].0 == ap {
                rv = local_cache[slot].1;
            } else {
                rv = flat(ap).map_or(0, |x| res::make(res::LOCAL, x));
                local_cache[slot] = (ap, rv);
            }
        }
        let kd = b.kind[nu];
        if kd == k::PAT_IDENT || kd == k::PAT_FIELD {
            if res::class(rv) == res::LOCAL {
                let first = res::payload(rv);
                if first != n {
                    b.alias[nu] = first;
                }
                continue;
            }
            if res::class(rv) != res::DEF {
                continue;
            }
        }
        if b.fl(n) & k::F_QSELF != 0 && matches!(kd, k::E_PATH | k::TY_PATH | k::PAT_PATH) {
            let nseg = b.children(n).filter(|&c| b.kind[c as usize] == k::PATH_SEG).count() as u32;
            let nt = b.payload[nu];
            let item = res::payload(rv);
            if nt == 0 {
                (rv, rest) = (0, 0);
            } else if rest == 0
                && res::class(rv) == res::DEF
                && matches!(kind(item), dk::ASSOC_FN | dk::ASSOC_CONST | dk::ASSOC_TY)
                && kind(parent(item)) == dk::TRAIT
            {
                rv = res::make(res::DEF, parent(item));
            } else {
                rest = rest.saturating_sub(nseg.saturating_sub(nt));
            }
        }
        b.res[nu] = rv;
        b.rest[nu] = rest;
        if matches!(kd, k::E_PATH | k::TY_PATH | k::PAT_PATH | k::TRAIT_BOUND)
            && (rv == 0 || res::class(rv) == res::ERR || r[2] & pf::UNRESOLVED != 0)
        {
            unresolved += 1;
        }
    }
    unresolved
}

/// Prints a prepared body node by node with its resolution (`CONCORDE_DUMP_BODY=<def path part>`, debugging).
pub fn dump(b: &Body, facts: &crate::facts::Facts) {
    eprintln!("== {}", facts.paths[b.def as usize]);
    for n in 0..b.len() {
        let txt = facts.syms.get(b.payload[n] as usize).map_or("", |s| s.as_str());
        eprintln!(
            "  {n:>4} parent {:>4} kind {:>3} flags {:>6x} {txt:<14} res {:>8x} rest {} alias {:x}",
            b.parent[n] as i32, b.kind[n], b.flags[n], b.res[n], b.rest[n], b.alias[n]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_by_old_matches_sort_for_sorted_unsorted_and_duplicate_nodes() {
        let cases: &[&[u32]] = &[
            &[],
            &[NONE, NONE],
            &[NONE, 0, 5, 10, 42],
            &[NONE, 3, 3, 7, NONE, 7, 12],
            &[NONE, 20, 5, 15, 5, NONE, 0],
        ];
        let mut buf = Vec::with_capacity(8);
        for &old in cases {
            let mut b = Body::default();
            b.old = old.to_vec();
            fill_by_old(&b, &mut buf);
            let mut expected: Vec<(u32, u32)> =
                old.iter().enumerate().filter(|&(_, &o)| o != NONE).map(|(i, &o)| (o, i as u32)).collect();
            expected.sort_unstable();
            assert_eq!(buf, expected, "mismatch for old={old:?}");
        }
    }

    #[test]
    fn leaf_index_maps_all_bodies_across_chunk_remainder() {
        let merged_old: Vec<u32> = (0..100).map(|i| i * 3 + 7).collect();
        for n in [0usize, 1, 7, 8, 9, 17] {
            let mut br = BodyRes::default();
            br.bodies = (0..n).map(|i| (i * 2 + 1) as u32).collect();
            let ix = leaf_index(&br, &merged_old);
            assert_eq!(ix.len(), n);
            for (t, &leaf) in br.bodies.iter().enumerate() {
                assert_eq!(ix.get(&merged_old[leaf as usize]), Some(&(t as u32)));
            }
        }
    }

    #[test]
    fn flat_of_hint_matches_binary_search_for_all_orders() {
        let mut b = Body::default();
        b.old = (0..40u32).map(|i| if i % 4 == 0 { NONE } else { i * 3 }).collect();
        let mut buf = Vec::new();
        assert!(fill_by_old(&b, &mut buf));
        let merged_old: Vec<u32> = (0..140u32).collect();
        // Mix ascending, repeated, >8-stride jumps, missing keys, and backward jumps.
        let queries = [3, 6, 6, 9, 10, 45, 99, 100, 117, 130, 15, 3, 117, 0];
        let mut cur = 0usize;
        for q in queries {
            assert_eq!(flat_of_hint(&buf, &merged_old, q, &mut cur), flat_of(&buf, &merged_old, q));
        }
        // Duplicates report `unique == false` so `apply_with_buf` falls back to `flat_of`.
        b.old.push(6);
        assert!(!fill_by_old(&b, &mut buf));
    }

    #[test]
    fn apply_with_buf_local_cache_handles_repeats_and_slot_collisions() {
        let mut b = Body::default();
        // Flat nodes 0..16: 0..10 are PAT_IDENT bindings at expander nodes 0..10; 10..16 are E_PATH refs.
        b.kind = vec![k::PAT_IDENT; 10];
        b.kind.extend(std::iter::repeat_n(k::E_PATH, 6));
        b.flags = vec![0; 16];
        b.payload = vec![0; 16];
        b.size = vec![1; 16];
        b.parent = vec![NONE; 16];
        b.res = vec![0; 16];
        b.rest = vec![0; 16];
        b.alias = vec![NONE; 16];
        b.old = (0..16u32).collect();
        let merged_old: Vec<u32> = (0..16u32).collect();
        // Locals 1 and 9 collide mod 8 (both slot 1); local 1 repeats across nodes 10, 11, 14.
        let recs = [
            [10, res::make(res::LOCAL, 1), 0],
            [11, res::make(res::LOCAL, 1), 0],
            [12, res::make(res::LOCAL, 9), 0],
            [13, res::make(res::LOCAL, 9), 0],
            [14, res::make(res::LOCAL, 1), 0],
            [15, res::make(res::LOCAL, 2), 0],
        ];
        let mut buf = Vec::new();
        let unres = apply_with_buf(&mut b, &recs, &[], &merged_old, &[] as &[DefInfo], &mut buf);
        assert_eq!(unres, 0);
        assert_eq!(b.res[10], res::make(res::LOCAL, 1));
        assert_eq!(b.res[11], res::make(res::LOCAL, 1));
        assert_eq!(b.res[12], res::make(res::LOCAL, 9));
        assert_eq!(b.res[13], res::make(res::LOCAL, 9));
        assert_eq!(b.res[14], res::make(res::LOCAL, 1));
        assert_eq!(b.res[15], res::make(res::LOCAL, 2));
    }
}
