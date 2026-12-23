//! The order rustc expands in: each expansion's rank in its queue (`ranks`), which orders the items expansions make
//! among their siblings (`Cx::children`).

use concorde_expand::arena::NONE;
use concorde_expand::driver::Expander;

/// The order rustc creates the defs of expansion outputs in. `fully_expand_fragment` keeps its invocations on a stack
/// (the collected ones pushed in reverse, the next one popped from the end), and an expansion's output is integrated
/// (its defs numbered) when it is expanded: a depth-first walk in document order. So: the first call of the source,
/// then the calls its output made (each with its own, recursively), then the next call of the source, and so on;
/// derives follow the item they are on like any call there. (libc's `cfg_if!` recurses once per arm, so an extern
/// block of a late arm is numbered before the blocks of the next `cfg_if!`, and a macro's derived impls before the
/// next call's impls.)
pub(super) fn ranks(ex: &Expander) -> Vec<u32> {
    let n = ex.expansions.len();
    let roots = ex.expansions.iter().enumerate().filter(|(_, e)| e.root != NONE).map(|(i, e)| (e.root, i as u32));
    let root_exp = RootMap::new(n, roots);
    let min_root = root_exp.min_key;
    // Parent expansion (the one whose output holds the call); NONE for a call in a source file. Walks up the arena
    // from every call, so it is cut over a few threads (`PARENT_THREADS`; the order of the result does not depend on
    // them).
    let parent_of = |e: &concorde_expand::driver::Exp| {
        let mut x = e.node;
        while x != NONE {
            let p = ex.arena.parent[x as usize];
            if x >= min_root
                && p != NONE
                && let Some(pe) = root_exp.get(x)
            {
                return pe;
            }
            x = p;
        }
        NONE
    };
    let mut parent = vec![NONE; n];
    let cpu = concorde_cpu::Capabilities::global().cpu_threads;
    let threads = if cpu <= 2 { 1 } else { cpu.clamp(1, PARENT_THREADS) };
    let per = n.div_ceil(threads).max(1);
    if threads == 1 || n < 1024 {
        for (e, o) in ex.expansions.iter().zip(&mut parent) {
            *o = parent_of(e);
        }
    } else {
        std::thread::scope(|s| {
            for (part, out) in ex.expansions.chunks(per).zip(parent.chunks_mut(per)) {
                s.spawn(move || {
                    for (e, o) in part.iter().zip(out) {
                        *o = parent_of(e);
                    }
                });
            }
        });
    }
    // Children of each expansion (slot n: the calls in source files), in document order, as one CSR table.
    let slot = |i: usize| if parent[i] == NONE { n } else { parent[i] as usize };
    let mut start = vec![0u32; n + 3];
    for i in 0..n {
        start[slot(i) + 2] += 1;
    }
    for i in 2..n + 3 {
        start[i] += start[i - 1];
    }
    let mut kids = vec![0u32; n];
    for i in 0..n {
        let c = &mut start[slot(i) + 1];
        kids[*c as usize] = i as u32;
        *c += 1;
    }
    for p in 0..=n {
        let (lo, hi) = (start[p] as usize, start[p + 1] as usize);
        if hi - lo > 1 {
            // `kids` was filled in ascending `i = 0..n` order, so `(node, i)` is 100% identical to stable `sort_by_key`.
            kids[lo..hi].sort_unstable_by_key(|&i| (ex.expansions[i as usize].node, i));
        }
    }
    // Pre-order walk with an explicit stack of (parent slot, next child position).
    let mut rank = vec![NONE; n];
    let mut next = 0u32;
    let mut stack = Vec::with_capacity(64);
    stack.push((n, start[n]));
    while let Some(top) = stack.last_mut() {
        let (p, at) = *top;
        if at == start[p + 1] {
            stack.pop();
            continue;
        }
        top.1 += 1;
        let c = kids[at as usize] as usize;
        rank[c] = next;
        next += 1;
        stack.push((c, start[c]));
    }
    // Every expansion is reached: parents were made before their children, so the parent links form a forest.
    debug_assert!(rank.iter().all(|&r| r != NONE));
    rank
}

/// Threads of `ranks`' walks up the arena (capped at 2 since `ranks` runs beside `dirty_marks` on `ex.pool`).
const PARENT_THREADS: usize = 2;

/// Expansion root node -> expansion: open addressing with a multiplicative hash (the walks of `ranks` look up about
/// 150,000 nodes of the std graph; a `HashMap` costs 0.6 ms more there).
struct RootMap {
    keys: Vec<u32>,
    vals: Vec<u32>,
    mask: usize,
    min_key: u32,
}

impl RootMap {
    fn new(max_items: usize, items: impl Iterator<Item = (u32, u32)>) -> RootMap {
        let cap = (max_items * 2).next_power_of_two().max(16);
        let mut m = RootMap { keys: vec![NONE; cap], vals: vec![NONE; cap], mask: cap - 1, min_key: u32::MAX };
        for (k, v) in items {
            if k < m.min_key {
                m.min_key = k;
            }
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
