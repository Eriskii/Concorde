//! The order rustc expands in: each expansion's rank in its queue (`ranks`), which orders the items expansions make
//! among their siblings (`Cx::children`).

use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;

/// Whether expansion `e` can ever be queued by `Cx::item` (`splice.rs`), which only ranks item-level macro calls,
/// attribute-replaced items, and derived items (never pure expression/type/pattern/statement body macros).
#[inline]
fn is_ranked_exp(ex: &Expander, e: &concorde_expand::driver::Exp) -> bool {
    let n = e.node as usize;
    if n >= ex.arena.len() {
        return false;
    }
    let kd = ex.arena.kind(n);
    kd == k::MACRO_CALL || ((k::MOD..=k::MACRO2).contains(&kd) && kd != k::FILE)
}

/// The order rustc creates the defs of expansion outputs in. `fully_expand_fragment` keeps its invocations on a stack
/// (the collected ones pushed in reverse, the next one popped from the end), and an expansion's output is integrated
/// (its defs numbered) when it is expanded: a depth-first walk in document order. So: the first call of the source,
/// then the calls its output made (each with its own, recursively), then the next call of the source, and so on;
/// derives follow the item they are on like any call there. (libc's `cfg_if!` recurses once per arm, so an extern
/// block of a late arm is numbered before the blocks of the next `cfg_if!`, and a macro's derived impls before the
/// next call's impls.)
pub(super) fn ranks(ex: &Expander) -> Vec<u32> {
    ranks_from(ex, 0)
}

/// Like `ranks`, ranking only expansions `start_exp..ex.expansions.len()` (whose nodes and roots are disjoint from
/// earlier prefix expansions), returning a compact `ex.expansions.len() - start_exp` rank slice.
///
/// Only expansions whose nodes can be queued by `Cx::item` (plus any non-item ancestor expansions containing them)
/// participate in the pre-order forest walk; pruning non-item leaf subtrees strictly preserves the relative pre-order
/// rank of every ranked expansion while skipping ~90% of body-macro expansions.
pub(super) fn ranks_from(ex: &Expander, start_exp: usize) -> Vec<u32> {
    let exps = &ex.expansions[start_exp.min(ex.expansions.len())..];
    let n = exps.len();
    if n == 0 {
        return Vec::new();
    }
    let sizes = &ex.arena.size;
    // Collect ranked expansions and non-leaf expansion roots (`size > 1`: a 1-node leaf like `E_LIT` has no children
    // and can never be an ancestor of another expansion).
    let mut active: Vec<u32> = Vec::with_capacity(n / 4 + 16);
    let mut root_pairs: Vec<(u32, u32)> = Vec::with_capacity(n / 4 + 16);
    let mut min_root = u32::MAX;
    let mut max_root = 0u32;
    for (i, e) in exps.iter().enumerate() {
        if is_ranked_exp(ex, e) {
            active.push(i as u32);
        }
        if e.root != NONE {
            let r = e.root as usize;
            if r < sizes.len() && sizes[r] > 1 {
                if e.root < min_root {
                    min_root = e.root;
                }
                if e.root > max_root {
                    max_root = e.root;
                }
                root_pairs.push((e.root, i as u32));
            }
        }
    }
    if active.is_empty() {
        return vec![NONE; n];
    }
    let root_exp = RootMap::new(root_pairs.len(), root_pairs.iter().copied());
    // Compact L2-resident bitset pre-filter over `min_root..=max_root` so 99.9% of `parent_of` arena hops reject in
    // one cached bit test instead of probing `RootMap`.
    let bit_span = if min_root <= max_root { (max_root - min_root) as usize + 1 } else { 0 };
    let root_bits: Vec<u64> = if bit_span > 0 && bit_span <= (64 << 20) {
        let mut bits = vec![0u64; bit_span.div_ceil(64)];
        for &(r, _) in &root_pairs {
            let off = (r - min_root) as usize;
            bits[off >> 6] |= 1u64 << (off & 63);
        }
        bits
    } else {
        Vec::new()
    };
    let parent_of = |e: &concorde_expand::driver::Exp| {
        let mut x = e.node;
        while x != NONE {
            let p = ex.arena.parent[x as usize];
            if x >= min_root && x <= max_root && p != NONE {
                let maybe = if root_bits.is_empty() {
                    true
                } else {
                    let off = (x - min_root) as usize;
                    (root_bits[off >> 6] >> (off & 63)) & 1 != 0
                };
                if maybe && let Some(pe) = root_exp.get(x) {
                    return pe;
                }
            }
            x = p;
        }
        NONE
    };
    let n_active = active.len();
    let mut active_parent = vec![NONE; n_active];
    let cpu = concorde_cpu::Capabilities::global().cpu_threads;
    let threads = if cpu <= 2 { 1 } else { cpu.clamp(1, PARENT_THREADS) };
    let per = n_active.div_ceil(threads).max(1);
    if threads == 1 || n_active < 1024 {
        for (&idx, o) in active.iter().zip(&mut active_parent) {
            *o = parent_of(&exps[idx as usize]);
        }
    } else {
        std::thread::scope(|s| {
            for (part, out) in active.chunks(per).zip(active_parent.chunks_mut(per)) {
                s.spawn(move || {
                    for (&idx, o) in part.iter().zip(out) {
                        *o = parent_of(&exps[idx as usize]);
                    }
                });
            }
        });
    }
    // Map each participating expansion id (`0..n`) to a compact node id `0..m` (`active` + any non-item ancestor
    // expansions that enclose an item expansion, e.g. a body macro expanding to a block with `struct`/`macro_call`).
    let mut id_of = vec![NONE; n];
    for (ci, &orig) in active.iter().enumerate() {
        id_of[orig as usize] = ci as u32;
    }
    let mut nodes: Vec<u32> = active;
    let mut parent: Vec<u32> = active_parent;
    let mut cursor = 0usize;
    while cursor < nodes.len() {
        let p = parent[cursor];
        if p != NONE && id_of[p as usize] == NONE {
            let cid = nodes.len() as u32;
            id_of[p as usize] = cid;
            nodes.push(p);
            parent.push(parent_of(&exps[p as usize]));
        }
        cursor += 1;
    }
    let m = nodes.len();
    // Children of each participating expansion (slot `m`: top-level calls in source files), as one compact CSR table.
    let slot = |ci: usize| if parent[ci] == NONE { m } else { id_of[parent[ci] as usize] as usize };
    let mut start = vec![0u32; m + 3];
    for ci in 0..m {
        start[slot(ci) + 2] += 1;
    }
    for i in 2..m + 3 {
        start[i] += start[i - 1];
    }
    let mut kids = vec![0u32; m];
    for ci in 0..m {
        let c = &mut start[slot(ci) + 1];
        kids[*c as usize] = ci as u32;
        *c += 1;
    }
    for p in 0..=m {
        let (lo, hi) = (start[p] as usize, start[p + 1] as usize);
        if hi - lo > 1 {
            // Order siblings identically to full `ranks`: `(exps[orig].node, orig)`.
            kids[lo..hi].sort_unstable_by_key(|&ci| {
                let orig = nodes[ci as usize];
                (exps[orig as usize].node, orig)
            });
        }
    }
    // Pre-order walk with an explicit stack of (parent compact slot, next child position).
    let mut rank = vec![NONE; n];
    let mut next = 0u32;
    let mut stack = Vec::with_capacity(64);
    stack.push((m, start[m]));
    while let Some(top) = stack.last_mut() {
        let (p, at) = *top;
        if at == start[p + 1] {
            stack.pop();
            continue;
        }
        top.1 += 1;
        let ci = kids[at as usize] as usize;
        rank[nodes[ci] as usize] = next;
        next += 1;
        stack.push((ci, start[ci]));
    }
    debug_assert_eq!(next as usize, m);
    rank
}

/// Threads of `ranks`' walks up the arena (capped at 4 since `ranks` runs beside `dirty_marks` on `ex.pool`).
const PARENT_THREADS: usize = 4;

/// Expansion root node -> expansion: open addressing with a multiplicative hash (the walks of `ranks` look up about
/// 150,000 nodes of the std graph; a `HashMap` costs 0.6 ms more there).
struct RootMap {
    keys: Vec<u32>,
    vals: Vec<u32>,
    mask: usize,
}

impl RootMap {
    fn new(max_items: usize, items: impl Iterator<Item = (u32, u32)>) -> RootMap {
        let cap = (max_items * 2).next_power_of_two().max(16);
        let mut m = RootMap { keys: vec![NONE; cap], vals: vec![NONE; cap], mask: cap - 1 };
        for (k, v) in items {
            let mut s = m.slot(k);
            while m.keys[s] != NONE && m.keys[s] != k {
                s = (s + 1) & m.mask;
            }
            // A later expansion with the same root wins, as with `HashMap::insert`.
            (m.keys[s], m.vals[s]) = (k, v);
        }
        m
    }

    fn slot(&self, k: u32) -> usize {
        (k.wrapping_mul(0x9E37_79B1) >> 7) as usize & self.mask
    }

    fn get(&self, k: u32) -> Option<u32> {
        let mut s = self.slot(k);
        while self.keys[s] != NONE {
            if self.keys[s] == k {
                return Some(self.vals[s]);
            }
            s = (s + 1) & self.mask;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_expand::arena::{Arena, NONE, k};
    use concorde_expand::driver::{Exp, ExpandInput, Expander};
    use concorde_expand::tok::{Source, Symbols, Toks};

    /// Naive full-forest reference `ranks_from` ranking all `0..n` expansions without pruning body-macro leaves.
    fn ref_ranks_all(ex: &Expander) -> Vec<u32> {
        let exps = &ex.expansions;
        let n = exps.len();
        let mut root_map = concorde_cpu::FxMap::default();
        for (i, e) in exps.iter().enumerate() {
            if e.root != NONE {
                root_map.insert(e.root, i as u32);
            }
        }
        let mut parent = vec![NONE; n];
        for (i, e) in exps.iter().enumerate() {
            let mut x = e.node;
            while x != NONE {
                let p = ex.arena.parent[x as usize];
                if p != NONE
                    && let Some(&pe) = root_map.get(&x)
                {
                    parent[i] = pe;
                    break;
                }
                x = p;
            }
        }
        let mut kids: Vec<Vec<u32>> = vec![vec![]; n + 1];
        for i in 0..n {
            let s = if parent[i] == NONE { n } else { parent[i] as usize };
            kids[s].push(i as u32);
        }
        for ks in &mut kids {
            ks.sort_by_key(|&i| (exps[i as usize].node, i));
        }
        let mut rank = vec![NONE; n];
        let mut next = 0u32;
        fn dfs(p: usize, kids: &[Vec<u32>], rank: &mut [u32], next: &mut u32) {
            for &c in &kids[p] {
                rank[c as usize] = *next;
                *next += 1;
                dfs(c as usize, kids, rank, next);
            }
        }
        dfs(n, &kids, &mut rank, &mut next);
        rank
    }

    #[test]
    fn wave101_item_filtered_ranks_matches_full_forest_preorder_with_body_macros() {
        // Synthetic arena:
        //  0: FILE (root)
        //  1: MACRO_CALL (exp 0 -> root 6, size 3)
        //  2: STRUCT (derive exp 1 -> root 9, size 1)
        //  3: FN (with body STMT_MACRO 4 -> exp 2 -> root 10, size 4 containing MACRO_CALL 11 & 12)
        //  5: E_MACRO_CALL (leaf exp 5 -> root 15, size 1; must be pruned)
        //  6..9: FILE root for exp 0 holding nested MACRO_CALL 7 (exp 3 -> root 13, size 1) and MACRO_CALL 8 (exp 4 -> NONE)
        //  9: FILE root for exp 1 (size 1)
        //  10..14: BLOCK root for STMT_MACRO exp 2 holding MACRO_CALL 11 (exp 6 -> NONE) and MACRO_CALL 12 (exp 7 -> NONE)
        //  13: FILE root for exp 3 (size 1)
        //  15: E_LIT leaf root for exp 5 (size 1)
        let mut arena = Arena {
            head: vec![
                k::FILE as u32,
                k::MACRO_CALL as u32,
                k::STRUCT as u32,
                k::FN as u32,
                k::STMT_MACRO as u32,
                k::E_MACRO as u32,
                k::FILE as u32,
                k::MACRO_CALL as u32,
                k::MACRO_CALL as u32,
                k::FILE as u32,
                k::E_BLOCK as u32,
                k::MACRO_CALL as u32,
                k::MACRO_CALL as u32,
                k::FILE as u32,
                k::E_LIT as u32,
                k::E_LIT as u32,
            ],
            parent: vec![NONE, 0, 0, 0, 3, 3, 1, 6, 6, 2, 4, 10, 10, 7, 10, 5],
            size: vec![6, 1, 1, 3, 1, 1, 3, 1, 1, 1, 4, 1, 1, 1, 1, 1],
            tok_lo: vec![0; 16],
            tok_hi: vec![0; 16],
            payload: vec![NONE; 16],
        };
        let mut ex = Expander::new(ExpandInput {
            toks: Toks::default(),
            src: Source::new(vec![]),
            syms: Symbols::new(vec![], vec![]),
            arena: std::mem::replace(&mut arena, Arena::default()),
            crates: vec![],
        });
        let mk = |node: u32, root: u32| Exp { node, macro_id: 0, lo: 0, hi: 0, root, arm: 0, ctx_base: 0, args: (0, 0) };
        // Deliberately push expansions out of document order to exercise sibling sorting.
        ex.expansions = vec![
            mk(1, 6),     // 0: item MACRO_CALL
            mk(2, 9),     // 1: STRUCT derive
            mk(4, 10),    // 2: body STMT_MACRO enclosing item MACRO_CALLs 11, 12
            mk(8, NONE),  // 3: nested MACRO_CALL at node 8 inside exp 0
            mk(7, 13),    // 4: nested MACRO_CALL at node 7 inside exp 0 (comes before node 8!)
            mk(5, 15),    // 5: leaf E_MACRO_CALL (pruned)
            mk(12, NONE), // 6: item MACRO_CALL at node 12 inside body STMT_MACRO exp 2
            mk(11, NONE), // 7: item MACRO_CALL at node 11 inside body STMT_MACRO exp 2 (comes before 12!)
        ];
        let got = ranks(&ex);
        let want = ref_ranks_all(&ex);
        let ranked = [0usize, 1, 3, 4, 6, 7];
        for &a in &ranked {
            assert_ne!(got[a], NONE, "ranked exp {a} must have a rank");
            for &b in &ranked {
                assert_eq!(
                    got[a].cmp(&got[b]),
                    want[a].cmp(&want[b]),
                    "relative rank mismatch between exp {a} and exp {b}: got ({}, {}) vs ref ({}, {})",
                    got[a],
                    got[b],
                    want[a],
                    want[b],
                );
            }
        }
        assert_eq!(got[5], NONE, "leaf E_MACRO_CALL should be pruned");
    }
}
