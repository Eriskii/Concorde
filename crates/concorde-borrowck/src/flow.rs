//! Bitset dataflow: a problem is a function's blocks, their successors and predecessors (CSR), and per block a gen and
//! a kill word for every 64 facts; each fact word is an independent problem solved by round-robin passes over the
//! blocks (forward in block order, backward in reverse) until a pass changes nothing, bounded by `fuel(blocks)` passes.

/// The pass bound of a problem of `nb` blocks: round-robin passes need at most the graph's loop-connectedness plus
/// two; `nb + 2` bounds any graph.
pub fn fuel(nb: usize) -> u32 {
    nb as u32 + 2
}

/// One dataflow problem over a function's blocks.
pub struct Problem<'a> {
    pub nb: usize,
    pub words: usize,
    /// CSR: `adj[off[b]..off[b + 1]]` are block `b`'s predecessors (forward) or successors (backward).
    pub off: &'a [u32],
    pub adj: &'a [u32],
    pub gen_: &'a [u64],
    pub kill: &'a [u64],
    /// Reachable blocks in reverse postorder (`rpo[0] == 0`); iterated forward or reversed for backward flow.
    pub rpo: &'a [u32],
    /// Whether the reachable CFG has any back edge (false => DAG, 1 pass in RPO / reverse-RPO is exact).
    pub has_back_edge: bool,
    pub backward: bool,
}

/// Solves `p`: `inb[b * words + w]` is the fact word on entry to block `b` (in the problem's direction: for a backward
/// problem, the value after the block), `outb` the value after the block's transfer. Returns the passes taken, or
/// `None` when the fuel ran out (never on a well-formed problem).
pub fn solve(p: &Problem<'_>, inb: &mut Vec<u64>, outb: &mut Vec<u64>) -> Option<u32> {
    let (nb, words) = (p.nb, p.words);
    inb.clear();
    inb.resize(nb * words, 0);
    outb.clear();
    outb.resize(nb * words, 0);
    let fuel = fuel(nb);
    let mut passes = 0;
    let nr = p.rpo.len();
    if words == 1 {
        loop {
            if passes >= fuel {
                return None;
            }
            passes += 1;
            let mut changed = false;
            for i in 0..nr {
                let b = p.rpo[if p.backward { nr - 1 - i } else { i }] as usize;
                let (lo, hi) = (p.off[b] as usize, p.off[b + 1] as usize);
                let mut x = 0u64;
                for &n in &p.adj[lo..hi] {
                    x |= outb[n as usize];
                }
                inb[b] = x;
                let o = p.gen_[b] | (x & !p.kill[b]);
                if o != outb[b] {
                    outb[b] = o;
                    changed = true;
                }
            }
            if !changed || !p.has_back_edge {
                return Some(passes);
            }
        }
    }
    loop {
        if passes >= fuel {
            return None;
        }
        passes += 1;
        let mut changed = false;
        for i in 0..nr {
            let b = p.rpo[if p.backward { nr - 1 - i } else { i }] as usize;
            let (lo, hi) = (p.off[b] as usize, p.off[b + 1] as usize);
            let base = b * words;
            let in_b = &mut inb[base..base + words];
            in_b.fill(0);
            for &n in &p.adj[lo..hi] {
                let nb_off = n as usize * words;
                let src = &outb[nb_off..nb_off + words];
                for (d, &s) in in_b.iter_mut().zip(src) {
                    *d |= s;
                }
            }
            let gen_b = &p.gen_[base..base + words];
            let kill_b = &p.kill[base..base + words];
            let out_b = &mut outb[base..base + words];
            for w in 0..words {
                let o = gen_b[w] | (in_b[w] & !kill_b[w]);
                if o != out_b[w] {
                    out_b[w] = o;
                    changed = true;
                }
            }
        }
        if !changed || !p.has_back_edge {
            return Some(passes);
        }
    }
}

/// A worker's buffers for the dataflow of one body at a time.
#[derive(Default)]
pub struct Scratch {
    pub reach: Vec<bool>,
    pub(crate) rpo: Vec<u32>,
    pub(crate) dfs_state: Vec<u8>,
    pub(crate) has_back_edge: bool,
    pub(crate) dfs_stack: Vec<(u32, u32)>,
    pub(crate) alive: Vec<u64>,
    pub pred_off: Vec<u32>,
    pub pred: Vec<u32>,
    pub succ_off: Vec<u32>,
    pub succ: Vec<u32>,
    pub tmp: Vec<u64>,
    /// The problems and solutions of the body at hand.
    pub state: crate::check::State,
    /// Where loans leave scope: `(point, bit)` per block (`event_off`), the block's entry first.
    pub events: Vec<(u32, u32)>,
    pub event_off: Vec<u32>,
    /// Per move path: it and its descendants.
    pub desc: Vec<u64>,
    pub stack: Vec<u32>,
    /// Reusable per-body scratch buffers for `check::loans_of` and `check::loan_transfer`.
    pub slot_tmp: Vec<u64>,
    pub cur: Vec<u64>,
    pub kq: Vec<u64>,
    pub rev: Vec<(u32, u32)>,
    /// Reusable CSR & worklist scratch for `check::fill_loans` (`nw > 1`) and `check::prepare` move-path bucketing.
    pub csr_off: Vec<u32>,
    pub csr_data: Vec<u32>,
    pub queued: Vec<bool>,
}

#[inline]
pub fn words(n: usize) -> usize {
    n.div_ceil(64).max(1)
}

#[inline]
pub fn set(v: &mut [u64], i: usize) {
    v[i / 64] |= 1 << (i % 64);
}

#[inline]
pub fn clr(v: &mut [u64], i: usize) {
    v[i / 64] &= !(1 << (i % 64));
}

#[inline]
pub fn get(v: &[u64], i: usize) -> bool {
    v[i / 64] >> (i % 64) & 1 != 0
}

/// Iterates the set bits of `v`.
pub fn bits(v: &[u64]) -> impl Iterator<Item = usize> + '_ {
    v.iter().enumerate().flat_map(|(w, &x)| {
        let mut x = x;
        std::iter::from_fn(move || {
            if x == 0 {
                return None;
            }
            let t = x.trailing_zeros() as usize;
            x &= x - 1;
            Some(w * 64 + t)
        })
    })
}
