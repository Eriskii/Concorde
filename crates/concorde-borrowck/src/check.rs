//! The checks of one body over its points (`ir.rs`): which loans each value carries (the flow graph's closure), the
//! liveness of the carrying values, the loans in scope (a loan's region is where some carrier is live, NLL: it leaves
//! scope at the first point no carrier is live, or when its place dies or is overwritten), maybe-moved paths and
//! ever-initialized locals; then every access against them, with rustc's error codes.
//!
//! Each analysis runs only when the body has what it is about (most bodies have no loan, no move and no assignment to
//! an immutable local). A loan leaves scope where its last live carrier dies: one backward walk per block finds those
//! points (a value dies at its last use) and makes the block's gen and kill words at once.

use crate::flow::{self, Problem, bits, clr, get, set, words};
use crate::ir::*;
use crate::{Error, Stats};

/// How deep an access reaches: all of the place, the place but not what its pointers point to (storage dead, an
/// assignment), or only the place itself (a match's read of its scrutinee: rustc's fake read, which no borrow of a
/// field conflicts with).
#[derive(Clone, Copy, PartialEq)]
enum Depth {
    Deep,
    Shallow,
    Inspect,
}

/// Whether an access of `a` (`depth`) and a loan of `b` may touch the same memory.
fn conflict(a: &Place, b: &Place, depth: Depth) -> bool {
    let shallow = depth != Depth::Deep;
    if a.root != b.root || matches!(a.root, Root::Other | Root::Temp(_)) {
        return false;
    }
    let n = a.projs.len().min(b.projs.len());
    for i in 0..n {
        if disjoint(a.projs[i], b.projs[i]) {
            return false;
        }
    }
    if b.projs.len() <= a.projs.len() {
        return true;
    }
    if depth == Depth::Inspect {
        return false;
    }
    // The loan's place extends the access's: a shallow access (storage dead, assignment) does not reach data behind a
    // pointer the place holds.
    !(shallow && b.projs[a.projs.len()..].iter().any(|p| matches!(p, Proj::Deref(_))))
}

/// Whether two projections at the same position never overlap (different fields; distinct elements of a slice
/// pattern).
fn disjoint(x: Proj, y: Proj) -> bool {
    match (x, y) {
        (Proj::Field(a), Proj::Field(b)) => a != b,
        (Proj::Elem { i: a, j: c, min_len: m1 }, Proj::Elem { i: b, j: d, min_len: m2 }) => {
            let m = m1.max(m2);
            (a != ELEM_NONE && b != ELEM_NONE && a != b)
                || (c != ELEM_NONE && d != ELEM_NONE && c != d)
                || (m != ELEM_NONE
                    && ((a != ELEM_NONE && d != ELEM_NONE && (a as u32 + d as u32 + 1) < m as u32)
                        || (b != ELEM_NONE && c != ELEM_NONE && (b as u32 + c as u32 + 1) < m as u32)))
        }
        (Proj::Elem { i, j, .. }, Proj::Sub { from, to }) | (Proj::Sub { from, to }, Proj::Elem { i, j, .. }) => {
            (i != ELEM_NONE && i < from) || (j != ELEM_NONE && j < to)
        }
        _ => false,
    }
}

/// Whether `pre` is a prefix of `p` (same root).
fn is_prefix(pre: &Place, p: &Place) -> bool {
    pre.root == p.root && pre.projs.len() <= p.projs.len() && p.projs[..pre.projs.len()] == pre.projs[..]
}

/// The loans' tables of a body (all vectors kept across bodies on the worker and cleared in place).
#[derive(Default)]
struct Loans {
    nl: usize,
    nw: usize,
    /// Fact words: the loans, then the active bit of each two-phase loan.
    lfw: usize,
    /// Two-phase loan -> its active bit (NONE for the others); active bit -> its loan.
    active_bit: Vec<u32>,
    of_active: Vec<u32>,
    /// Loan -> carrier mask over the live facts (`lw` words each).
    carriers: Vec<u64>,
    /// Value -> live fact (NONE if it carries no loan).
    live_fact: Vec<u32>,
    lw: usize,
    /// Live fact -> loan bitmask when `nw == 1` (fast O(|live_facts|) dead-loan check at block entry).
    fact_loan_mask: Vec<u64>,
    /// Live fact -> the loans it carries (CSR).
    fact_loans_off: Vec<u32>,
    fact_loans_data: Vec<u32>,
    /// Local -> the loans of places rooted at it (CSR).
    of_local_off: Vec<u32>,
    of_local_data: Vec<u32>,
    /// Loans the return place carries (`nw` words).
    ret_loans: Vec<u64>,
    /// Loans escaping via parameters or `'static`-bounded call arguments (`nw` words).
    param_loans: Vec<u64>,
}

impl Loans {
    #[inline]
    fn carried(&self, l: usize, live: &[u64]) -> bool {
        if self.lw == 1 {
            self.carriers[l] & live[0] != 0
        } else {
            self.carriers[l * self.lw..(l + 1) * self.lw].iter().zip(live).any(|(a, b)| a & b != 0)
        }
    }
    #[inline]
    fn loan_of_bit(&self, f: usize) -> usize {
        if f < self.nl { f } else { self.of_active[f - self.nl] as usize }
    }
    #[inline]
    fn fact_loans(&self, f: usize) -> &[u32] {
        &self.fact_loans_data[self.fact_loans_off[f] as usize..self.fact_loans_off[f + 1] as usize]
    }
    #[inline]
    fn of_local(&self, l: usize) -> &[u32] {
        &self.of_local_data[self.of_local_off[l] as usize..self.of_local_off[l + 1] as usize]
    }
    fn kill_loan(&self, k: &mut [u64], l: usize) {
        set(k, l);
        if self.active_bit[l] != NONE {
            set(k, self.active_bit[l] as usize);
        }
    }
}

/// Builds a CSR `(off, data)` over `0..n` buckets using `cursor` as scratch.
pub(crate) fn build_csr(
    n: usize,
    off: &mut Vec<u32>,
    data: &mut Vec<u32>,
    cursor: &mut Vec<u32>,
    mut visit: impl FnMut(&mut dyn FnMut(usize, u32)),
) {
    off.clear();
    off.resize(n + 1, 0);
    visit(&mut |b, _| off[b + 1] += 1);
    for i in 0..n {
        off[i + 1] += off[i];
    }
    data.clear();
    data.resize(off[n] as usize, 0);
    cursor.clear();
    cursor.extend_from_slice(&off[..n]);
    visit(&mut |b, v| {
        let p = cursor[b] as usize;
        data[p] = v;
        cursor[b] += 1;
    });
}

fn fill_loans(ir: &Ir, fs: &mut flow::Scratch, lo: &mut Loans) {
    let nl = ir.loans.len();
    lo.nl = nl;
    lo.active_bit.clear();
    lo.active_bit.resize(nl, NONE);
    lo.of_active.clear();
    for (i, l) in ir.loans.iter().enumerate() {
        if l.two_phase {
            lo.active_bit[i] = (nl + lo.of_active.len()) as u32;
            lo.of_active.push(i as u32);
        }
    }
    lo.lfw = words(nl + lo.of_active.len());
    // Loans per slot: the flow graph's closure.
    let nw = words(nl);
    lo.nw = nw;
    let nslots = 2 * ir.n_vals as usize;
    reset(&mut fs.slot_tmp, nslots * nw);
    let slot = &mut fs.slot_tmp;
    for (i, l) in ir.loans.iter().enumerate() {
        if (l.slot as usize) < nslots {
            set(&mut slot[l.slot as usize * nw..(l.slot as usize + 1) * nw], i);
        }
    }
    if !ir.edges.is_empty() {
        if nw == 1 {
            for _ in 0..nslots + 1 {
                let mut changed = false;
                for &(a, b) in &ir.edges {
                    let (a, b) = (a as usize, b as usize);
                    if a >= nslots || b >= nslots {
                        continue;
                    }
                    let x = slot[a];
                    if x & !slot[b] != 0 {
                        slot[b] |= x;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        } else {
            // Worklist propagation over outgoing CSR `a -> b`: avoids O(diameter * |edges| * nw) scans on large bodies.
            build_csr(nslots, &mut fs.csr_off, &mut fs.csr_data, &mut fs.stack, |push| {
                for &(a, b) in &ir.edges {
                    if (a as usize) < nslots && (b as usize) < nslots {
                        push(a as usize, b);
                    }
                }
            });
            fs.stack.clear();
            fs.queued.clear();
            fs.queued.resize(nslots, false);
            for l in &ir.loans {
                let s = l.slot as usize;
                if s < nslots && !fs.queued[s] && fs.csr_off[s] < fs.csr_off[s + 1] {
                    fs.queued[s] = true;
                    fs.stack.push(s as u32);
                }
            }
            while let Some(a) = fs.stack.pop() {
                let a = a as usize;
                fs.queued[a] = false;
                let a_off = a * nw;
                for &b in &fs.csr_data[fs.csr_off[a] as usize..fs.csr_off[a + 1] as usize] {
                    let b = b as usize;
                    let b_off = b * nw;
                    let mut grew = false;
                    for w in 0..nw {
                        let x = slot[a_off + w];
                        if x & !slot[b_off + w] != 0 {
                            slot[b_off + w] |= x;
                            grew = true;
                        }
                    }
                    if grew && !fs.queued[b] && fs.csr_off[b] < fs.csr_off[b + 1] {
                        fs.queued[b] = true;
                        fs.stack.push(b as u32);
                    }
                }
            }
        }
    }
    // The carrying values are the live facts (CSR).
    lo.live_fact.clear();
    lo.live_fact.resize(ir.n_vals as usize, NONE);
    lo.fact_loan_mask.clear();
    lo.fact_loans_off.clear();
    lo.fact_loans_data.clear();
    lo.fact_loans_off.push(0);
    let mut n_facts = 0usize;
    for v in 0..ir.n_vals as usize {
        let start = lo.fact_loans_data.len();
        for w in 0..nw {
            let mask = slot[2 * v * nw + w] | slot[(2 * v + 1) * nw + w];
            if nw == 1 && mask != 0 {
                lo.fact_loan_mask.push(mask);
            }
            let mut y = mask;
            while y != 0 {
                lo.fact_loans_data.push((w * 64 + y.trailing_zeros() as usize) as u32);
                y &= y - 1;
            }
        }
        if lo.fact_loans_data.len() > start {
            lo.live_fact[v] = n_facts as u32;
            n_facts += 1;
            lo.fact_loans_off.push(lo.fact_loans_data.len() as u32);
        }
    }
    let lw = words(n_facts);
    lo.lw = lw;
    reset(&mut lo.carriers, nl * lw);
    for f in 0..n_facts {
        let (a, b) = (lo.fact_loans_off[f] as usize, lo.fact_loans_off[f + 1] as usize);
        for k in a..b {
            let l = lo.fact_loans_data[k] as usize;
            set(&mut lo.carriers[l * lw..(l + 1) * lw], f);
        }
    }
    let or_val = |dst: &mut [u64], v: u32| {
        if v != NONE && (v as usize) < ir.n_vals as usize {
            let r = v as usize;
            for w in 0..nw {
                dst[w] |= slot[2 * r * nw + w] | slot[(2 * r + 1) * nw + w];
            }
        }
    };
    reset(&mut lo.ret_loans, nw);
    or_val(&mut lo.ret_loans, ir.ret_val);
    reset(&mut lo.param_loans, nw);
    for &pv in &ir.param_vals {
        or_val(&mut lo.param_loans, pv);
    }
    // Loans rooted at each local (CSR).
    build_csr(ir.locals.len(), &mut lo.of_local_off, &mut lo.of_local_data, &mut fs.stack, |push| {
        for (i, l) in ir.loans.iter().enumerate() {
            if let Root::Local(x) = ir.places[l.place as usize].root {
                push(x as usize, i as u32);
            }
        }
    });
}

/// A point's liveness effect: `(fact, true)` a use, `(fact, false)` an overwrite.
#[inline]
fn live_effect(ir: &Ir, lo: &Loans, pt: &Pt) -> Option<(usize, bool)> {
    let val = match pt.op {
        op::USE | op::DEF => pt.a,
        op::DEAD => ir.locals.get(pt.a as usize).map_or(NONE, |l| l.val),
        _ => return None,
    };
    let f = *lo.live_fact.get(val as usize)?;
    if f == NONE {
        return None;
    }
    Some((f as usize, pt.op == op::USE))
}

/// Which analyses a body needs.
#[derive(Clone, Copy, Default)]
struct Needs {
    loans: bool,
    moves: bool,
    inits: bool,
}

/// The problems of one body, solved or not: per analysis its words per block, its gen and kill words, its solution.
#[derive(Default)]
pub struct State {
    needs: Needs,
    nb: usize,
    lo: Loans,
    /// Liveness of the carrying values (backward): `live_out` the value after each block, `live_in` before.
    lw: usize,
    live_gen: Vec<u64>,
    live_kill: Vec<u64>,
    live_out: Vec<u64>,
    live_in: Vec<u64>,
    /// Loans in scope (forward).
    lfw: usize,
    loan_gen: Vec<u64>,
    loan_kill: Vec<u64>,
    loan_in: Vec<u64>,
    /// Maybe moved (forward).
    mfw: usize,
    move_gen: Vec<u64>,
    move_kill: Vec<u64>,
    move_in: Vec<u64>,
    /// Ever initialized (forward).
    iw: usize,
    init_gen: Vec<u64>,
    init_kill: Vec<u64>,
    init_in: Vec<u64>,
    np: usize,
    mpw: usize,
    has_move_projs: bool,
}

/// Runs the checks of `ir` on the CPU.
pub fn run(ir: &Ir, fs: &mut flow::Scratch, st: &mut Stats, timing: bool) -> Vec<Error> {
    if ir.blocks.is_empty() || (ir.loans.is_empty() && ir.n_moves == 0 && ir.n_assigns == 0) {
        return vec![];
    }
    let mut s = std::mem::take(&mut fs.state);
    let r = if prepare(ir, fs, &mut s) {
        let t0 = timing.then(std::time::Instant::now);
        if s.needs.loans {
            let p = Problem {
                nb: s.nb,
                words: s.lw,
                off: &fs.succ_off,
                adj: &fs.succ,
                gen_: &s.live_gen,
                kill: &s.live_kill,
                rpo: &fs.rpo,
                has_back_edge: fs.has_back_edge,
                backward: true,
            };
            st.max_passes[0] = st.max_passes[0].max(flow::solve(&p, &mut s.live_out, &mut s.live_in).unwrap_or(u32::MAX));
            loan_transfer(ir, fs, &mut s);
            solve_fwd(s.nb, s.lfw, &s.loan_gen, &s.loan_kill, &mut s.loan_in, fs, &mut st.max_passes[1]);
        }
        if s.needs.moves {
            solve_fwd(s.nb, s.mfw, &s.move_gen, &s.move_kill, &mut s.move_in, fs, &mut st.max_passes[2]);
        }
        if s.needs.inits {
            solve_fwd(s.nb, s.iw, &s.init_gen, &s.init_kill, &mut s.init_in, fs, &mut st.max_passes[3]);
        }
        if let Some(t0) = t0 {
            st.flow_ns += t0.elapsed().as_nanos() as u64;
        }
        walk(ir, fs, &s)
    } else {
        vec![]
    };
    fs.state = s;
    r
}

fn solve_fwd(
    nb: usize,
    words: usize,
    gen_: &[u64],
    kill: &[u64],
    inb: &mut Vec<u64>,
    fs: &mut flow::Scratch,
    max_passes: &mut u32,
) {
    let p = Problem {
        nb,
        words,
        off: &fs.pred_off,
        adj: &fs.pred,
        gen_,
        kill,
        rpo: &fs.rpo,
        has_back_edge: fs.has_back_edge,
        backward: false,
    };
    *max_passes = (*max_passes).max(flow::solve(&p, inb, &mut fs.tmp).unwrap_or(u32::MAX));
}

/// Readies the problems of `ir` (its graph in `fs`, the gen and kill words of liveness, moves and initializations in
/// `s`). False: the body needs no analysis.
fn prepare(ir: &Ir, fs: &mut flow::Scratch, s: &mut State) -> bool {
    let nb = ir.blocks.len();
    s.needs = Needs { loans: !ir.loans.is_empty(), moves: ir.n_moves > 0, inits: ir.n_assigns > 0 };
    s.nb = nb;
    if nb == 0 || !(s.needs.loans || s.needs.moves || s.needs.inits) {
        return false;
    }
    graph(ir, fs);
    if s.needs.loans {
        fill_loans(ir, fs, &mut s.lo);
    } else {
        s.lo.nl = 0;
        s.lo.lw = 0;
        s.lo.lfw = 0;
    }
    s.lw = s.lo.lw;
    s.lfw = s.lo.lfw;
    if s.needs.loans {
        let lw = s.lw;
        reset(&mut s.live_gen, nb * lw);
        reset(&mut s.live_kill, nb * lw);
        for &b in &fs.rpo {
            let b = b as usize;
            let (g, k) = (&mut s.live_gen[b * lw..(b + 1) * lw], &mut s.live_kill[b * lw..(b + 1) * lw]);
            for pt in ir.blocks[b].iter().rev() {
                if let Some((f, is_use)) = live_effect(ir, &s.lo, pt) {
                    let (on, off) = if is_use { (&mut *g, &mut *k) } else { (&mut *k, &mut *g) };
                    set(on, f);
                    clr(off, f);
                }
            }
        }
    }
    s.np = ir.paths.len();
    s.mpw = words(s.np);
    s.mfw = if s.needs.moves { words(2 * s.np) } else { 0 };
    s.has_move_projs = false;
    if s.needs.moves {
        let (np, mpw, mfw) = (s.np, s.mpw, s.mfw);
        s.has_move_projs = ir.paths.iter().any(|p| !p.projs.is_empty());
        if s.has_move_projs {
            reset(&mut fs.desc, np * mpw);
            for i in 0..np {
                set(&mut fs.desc[i * mpw..(i + 1) * mpw], i);
            }
            let nloc = ir.locals.len();
            build_csr(nloc, &mut fs.csr_off, &mut fs.csr_data, &mut fs.stack, |push| {
                for (i, p) in ir.paths.iter().enumerate() {
                    if let Root::Local(l) = p.root
                        && (l as usize) < nloc
                    {
                        push(l as usize, i as u32);
                    }
                }
            });
            for l in 0..nloc {
                let (a, b) = (fs.csr_off[l] as usize, fs.csr_off[l + 1] as usize);
                if b - a <= 1 {
                    continue;
                }
                let group = &fs.csr_data[a..b];
                for &i in group {
                    let p = &ir.paths[i as usize];
                    let row = &mut fs.desc[i as usize * mpw..(i as usize + 1) * mpw];
                    for &j in group {
                        if i != j && is_prefix(p, &ir.paths[j as usize]) {
                            set(row, j as usize);
                        }
                    }
                }
            }
        }
        let desc: &[u64] = if s.has_move_projs { &fs.desc } else { &[] };
        reset(&mut s.move_gen, nb * mfw);
        reset(&mut s.move_kill, nb * mfw);
        for &b in &fs.rpo {
            let b = b as usize;
            let (g, k) = (&mut s.move_gen[b * mfw..(b + 1) * mfw], &mut s.move_kill[b * mfw..(b + 1) * mfw]);
            for pt in &ir.blocks[b] {
                move_effect(np, desc, mpw, pt, g, k);
            }
        }
    }
    s.iw = if s.needs.inits { words(ir.locals.len()) } else { 0 };
    if s.needs.inits {
        let iw = s.iw;
        reset(&mut s.init_gen, nb * iw);
        reset(&mut s.init_kill, nb * iw);
        for &b in &fs.rpo {
            let b = b as usize;
            let (g, k) = (&mut s.init_gen[b * iw..(b + 1) * iw], &mut s.init_kill[b * iw..(b + 1) * iw]);
            for pt in &ir.blocks[b] {
                init_effect(ir, pt, g, k);
            }
        }
    }
    true
}

fn reset(v: &mut Vec<u64>, n: usize) {
    v.clear();
    v.resize(n, 0);
}

/// Small stack-backed bitset word buffer (inline for <= 4 words = 256 facts, heap fallback for larger bodies).
enum Words {
    Inline([u64; 4], usize),
    Heap(Vec<u64>),
}

impl Words {
    #[inline]
    fn zeroed(n: usize) -> Words {
        if n <= 4 { Words::Inline([0; 4], n) } else { Words::Heap(vec![0; n]) }
    }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u64] {
        match self {
            Words::Inline(a, n) => &mut a[..*n],
            Words::Heap(v) => v,
        }
    }
}

/// The walk: every point against the state before it.
fn walk(ir: &Ir, fs: &flow::Scratch, st: &State) -> Vec<Error> {
    let (lo, need) = (&st.lo, st.needs);
    let (lfw, mfw, iw, np, mpw) = (st.lfw, st.mfw, st.iw, st.np, st.mpw);
    let mut errors = vec![];
    let mut s_buf = Words::zeroed(lfw);
    let mut m_buf = Words::zeroed(mfw);
    let mut e_buf = Words::zeroed(iw);
    let mut acc_path = Place { root: Root::Other, projs: Projs::new() };
    for (b, pts) in ir.blocks.iter().enumerate() {
        if !fs.reach[b] {
            continue;
        }
        let (s, m, e) = (s_buf.as_mut_slice(), m_buf.as_mut_slice(), e_buf.as_mut_slice());
        if need.loans {
            s.copy_from_slice(&st.loan_in[b * lfw..(b + 1) * lfw]);
        }
        if need.moves {
            m.copy_from_slice(&st.move_in[b * mfw..(b + 1) * mfw]);
        }
        if need.inits {
            e.copy_from_slice(&st.init_in[b * iw..(b + 1) * iw]);
        }
        let (ev_lo, ev_hi) = if need.loans { (fs.event_off[b] as usize, fs.event_off[b + 1] as usize) } else { (0, 0) };
        let mut ev = ev_lo;
        // Entry kills first (`(NONE, bit)`).
        while ev < ev_hi && fs.events[ev].0 == NONE {
            clr(s, fs.events[ev].1 as usize);
            ev += 1;
        }
        let in_exit = b == ir.exit as usize;
        for (i, pt) in pts.iter().enumerate() {
            check_point(ir, lo, pt, in_exit, s, m, e, np, &mut acc_path, &mut errors);
            match pt.op {
                op::LOAN if need.loans => set(s, pt.a as usize),
                op::ACTIVATE if need.loans => {
                    let l = pt.a as usize;
                    if lo.active_bit[l] != NONE {
                        clr(s, l);
                        set(s, lo.active_bit[l] as usize);
                    }
                }
                op::MOVE if need.moves => set(m, pt.a as usize),
                op::DECL if need.moves => set(m, np + pt.a as usize),
                op::INIT => {
                    if need.moves {
                        if st.has_move_projs {
                            for j in bits(&fs.desc[pt.a as usize * mpw..(pt.a as usize + 1) * mpw]) {
                                clr(m, j);
                                clr(m, np + j);
                            }
                        } else {
                            let j = pt.a as usize;
                            clr(m, j);
                            clr(m, np + j);
                        }
                    }
                    if need.inits
                        && let Root::Local(l) = ir.paths[pt.a as usize].root
                        && ir.paths[pt.a as usize].projs.is_empty()
                    {
                        set(e, l as usize);
                    }
                }
                op::DEAD if need.inits => clr(e, pt.a as usize),
                _ => {}
            }
            while ev < ev_hi && fs.events[ev].0 == i as u32 {
                clr(s, fs.events[ev].1 as usize);
                ev += 1;
            }
        }
    }
    errors
}

/// Reachability, reverse postorder, back-edge detection, CSR successors and predecessors.
fn graph(ir: &Ir, fs: &mut flow::Scratch) {
    let nb = ir.blocks.len();
    fs.reach.clear();
    fs.rpo.clear();
    fs.succ_off.clear();
    fs.succ.clear();
    if nb == 2 && ir.succ[0].as_slice() == [1] && ir.succ[1].is_empty() {
        fs.reach.extend_from_slice(&[true, true]);
        fs.rpo.extend_from_slice(&[0, 1]);
        fs.has_back_edge = false;
        fs.succ_off.extend_from_slice(&[0, 1, 1]);
        fs.succ.push(1);
        fs.pred_off.clear();
        fs.pred_off.extend_from_slice(&[0, 0, 1]);
        fs.pred.clear();
        fs.pred.push(0);
        return;
    }
    fs.reach.resize(nb, false);
    fs.dfs_state.clear();
    fs.dfs_state.resize(nb, 0);
    fs.dfs_stack.clear();
    fs.reach[0] = true;
    fs.dfs_state[0] = 1;
    fs.dfs_stack.push((0, 0));
    let mut has_back = false;
    while let Some((b, ei)) = fs.dfs_stack.last_mut() {
        let succs = &ir.succ[*b as usize];
        if (*ei as usize) < succs.len() {
            let s = succs[*ei as usize];
            *ei += 1;
            match fs.dfs_state[s as usize] {
                0 => {
                    fs.dfs_state[s as usize] = 1;
                    fs.reach[s as usize] = true;
                    fs.dfs_stack.push((s, 0));
                }
                1 => has_back = true,
                _ => {}
            }
        } else {
            let done = *b;
            fs.dfs_stack.pop();
            fs.dfs_state[done as usize] = 2;
            fs.rpo.push(done);
        }
    }
    fs.rpo.reverse();
    fs.has_back_edge = has_back;
    fs.succ_off.push(0);
    for b in 0..nb {
        if fs.reach[b] {
            fs.succ.extend_from_slice(&ir.succ[b]);
        }
        fs.succ_off.push(fs.succ.len() as u32);
    }
    build_csr(nb, &mut fs.pred_off, &mut fs.pred, &mut fs.stack, |push| {
        for &b in &fs.rpo {
            for &s in &ir.succ[b as usize] {
                push(s as usize, b);
            }
        }
    });
}

/// Per block (one backward walk from its live-out): the loans' gen and kill words, and the points where loans leave
/// scope (`fs.events`, `(point, bit)` in point order, `(NONE, bit)` first for the block's entry).
fn loan_transfer(ir: &Ir, fs: &mut flow::Scratch, st: &mut State) {
    let lo = &st.lo;
    let nb = ir.blocks.len();
    let (lw, lfw) = (lo.lw, lo.lfw);
    reset(&mut st.loan_gen, nb * lfw);
    reset(&mut st.loan_kill, nb * lfw);
    fs.events.clear();
    fs.event_off.clear();
    let mut cur = std::mem::take(&mut fs.cur);
    let mut kq = std::mem::take(&mut fs.kq);
    let mut rev = std::mem::take(&mut fs.rev);
    reset(&mut cur, lw);
    reset(&mut kq, lfw);
    fs.event_off.push(0);
    for (b, pts) in ir.blocks.iter().enumerate() {
        if !fs.reach[b] {
            fs.event_off.push(fs.events.len() as u32);
            continue;
        }
        cur.copy_from_slice(&st.live_out[b * lw..(b + 1) * lw]);
        rev.clear();
        let (g, k) = (&mut st.loan_gen[b * lfw..(b + 1) * lfw], &mut st.loan_kill[b * lfw..(b + 1) * lfw]);
        for (i, pt) in pts.iter().enumerate().rev() {
            // `cur` is the liveness after point `i`.
            let mut gq: Option<usize> = None;
            let mut has_kq = false;
            match pt.op {
                op::LOAN => {
                    let l = pt.a as usize;
                    if lo.carried(l, &cur) {
                        gq = Some(l);
                    } else {
                        lo.kill_loan(&mut kq, l);
                        has_kq = true;
                    }
                }
                op::ACTIVATE => {
                    let l = pt.a as usize;
                    if lo.active_bit[l] != NONE {
                        set(&mut kq, l);
                        has_kq = true;
                        if lo.carried(l, &cur) {
                            gq = Some(lo.active_bit[l] as usize);
                        } else {
                            set(&mut kq, lo.active_bit[l] as usize);
                        }
                    }
                }
                op::DEAD => {
                    for &l in lo.of_local(pt.a as usize) {
                        lo.kill_loan(&mut kq, l as usize);
                        has_kq = true;
                    }
                }
                op::ACCESS if pt.b == acc::WRITE => {
                    let p = &ir.places[pt.a as usize];
                    if let Root::Local(x) = p.root {
                        for &l in lo.of_local(x as usize) {
                            if is_prefix(p, &ir.places[ir.loans[l as usize].place as usize]) {
                                lo.kill_loan(&mut kq, l as usize);
                                has_kq = true;
                            }
                        }
                    }
                }
                op::USE => {
                    if let Some(&f) = lo.live_fact.get(pt.a as usize)
                        && f != NONE
                        && !get(&cur, f as usize)
                    {
                        for &l in lo.fact_loans(f as usize) {
                            if !lo.carried(l as usize, &cur) {
                                lo.kill_loan(&mut kq, l as usize);
                                has_kq = true;
                            }
                        }
                    }
                }
                _ => {}
            }
            if let Some(gb) = gq
                && (!has_kq || !get(&kq, gb))
                && !get(k, gb)
            {
                set(g, gb);
            }
            if has_kq {
                for w in 0..lfw {
                    let x = kq[w];
                    if x != 0 {
                        kq[w] = 0;
                        k[w] |= x;
                        let mut y = x;
                        while y != 0 {
                            rev.push((i as u32, (w * 64 + y.trailing_zeros() as usize) as u32));
                            y &= y - 1;
                        }
                    }
                }
            }
            match live_effect(ir, lo, pt) {
                Some((f, true)) => set(&mut cur, f),
                Some((f, false)) => clr(&mut cur, f),
                None => {}
            }
        }
        // `cur` is the block's live-in: loans with no live carrier leave scope at its entry.
        if lo.nw == 1 {
            let mut alive = 0u64;
            for f in bits(&cur) {
                alive |= lo.fact_loan_mask[f];
            }
            let valid = if lo.nl == 64 { u64::MAX } else { (1u64 << lo.nl) - 1 };
            emit_dead_mask(valid & !alive, 0, lo, k, &mut fs.events);
        } else {
            reset(&mut fs.alive, lo.nw);
            for f in bits(&cur) {
                for &l in lo.fact_loans(f) {
                    set(&mut fs.alive, l as usize);
                }
            }
            for w in 0..lo.nw {
                let valid = if (w + 1) * 64 <= lo.nl { u64::MAX } else { (1u64 << (lo.nl - w * 64)) - 1 };
                emit_dead_mask(valid & !fs.alive[w], w * 64, lo, k, &mut fs.events);
            }
        }
        fs.events.extend(rev.iter().rev().copied());
        fs.event_off.push(fs.events.len() as u32);
    }
    fs.cur = cur;
    fs.kq = kq;
    fs.rev = rev;
}

#[inline]
fn emit_dead_mask(mut dead: u64, base: usize, lo: &Loans, k: &mut [u64], events: &mut Vec<(u32, u32)>) {
    while dead != 0 {
        let l = base + dead.trailing_zeros() as usize;
        dead &= dead - 1;
        set(k, l);
        events.push((NONE, l as u32));
        let ab = lo.active_bit[l];
        if ab != NONE {
            set(k, ab as usize);
            events.push((NONE, ab));
        }
    }
}

fn move_effect(np: usize, desc: &[u64], mpw: usize, pt: &Pt, g: &mut [u64], k: &mut [u64]) {
    let mut clear_path = |j: usize| {
        set(k, j);
        set(k, np + j);
        clr(g, j);
        clr(g, np + j);
    };
    match pt.op {
        op::MOVE => {
            set(g, pt.a as usize);
            clr(k, pt.a as usize);
        }
        op::DECL => {
            set(g, np + pt.a as usize);
            clr(k, np + pt.a as usize);
        }
        op::INIT if desc.is_empty() => clear_path(pt.a as usize),
        op::INIT => bits(&desc[pt.a as usize * mpw..(pt.a as usize + 1) * mpw]).for_each(clear_path),
        _ => {}
    }
}

fn init_effect(ir: &Ir, pt: &Pt, g: &mut [u64], k: &mut [u64]) {
    match pt.op {
        op::INIT => {
            if let Root::Local(l) = ir.paths[pt.a as usize].root
                && ir.paths[pt.a as usize].projs.is_empty()
            {
                set(g, l as usize);
                clr(k, l as usize);
            }
        }
        op::DEAD => {
            clr(g, pt.a as usize);
            set(k, pt.a as usize);
        }
        _ => {}
    }
}

/// The subject of an error: the binding node of a place's local (NONE if none).
fn subject(ir: &Ir, p: &Place) -> u32 {
    match p.root {
        Root::Local(l) => ir.locals[l as usize].node,
        _ => NONE,
    }
}

fn err(code: u16, node: u32, subject: u32) -> Error {
    Error { code, node, msg: String::new(), subject }
}

fn conflict_err(code: u16, node: u32, subject: u32, loan_node: u32, imm_vs_mut: bool) -> Error {
    let msg = if imm_vs_mut {
        format!("cannot borrow as immutable because it is also borrowed as mutable (conflicting loan at node {loan_node})")
    } else {
        format!("conflicting loan at node {loan_node}")
    };
    Error { code, node, msg, subject }
}

/// The checks at one point against the state before it.
#[allow(clippy::too_many_arguments)]
fn check_point(
    ir: &Ir,
    lo: &Loans,
    pt: &Pt,
    in_exit: bool,
    s: &[u64],
    m: &[u64],
    e: &[u64],
    np: usize,
    acc_path: &mut Place,
    out: &mut Vec<Error>,
) {
    match pt.op {
        op::ACCESS => {
            let p = &ir.places[pt.a as usize];
            let kind = pt.b;
            let depth = match kind {
                acc::WRITE => Depth::Shallow,
                acc::INSPECT => Depth::Inspect,
                _ => Depth::Deep,
            };
            for f in bits(s) {
                let l = lo.loan_of_bit(f);
                let active = f >= lo.nl || !ir.loans[l].two_phase;
                let loan = &ir.loans[l];
                let lp = &ir.places[loan.place as usize];
                if !conflict(p, lp, depth) {
                    continue;
                }
                let loan_mut = loan.mutable;
                let code = match kind {
                    acc::READ | acc::INSPECT if loan_mut && active => Some(503),
                    acc::BORROW if loan_mut && active => Some(502),
                    acc::RESERVE if loan_mut => Some(499),
                    acc::BORROW_MUT => Some(if loan_mut { 499 } else { 502 }),
                    acc::WRITE => Some(506),
                    acc::MOVE => Some(505),
                    _ => None,
                };
                if let Some(c) = code {
                    out.push(conflict_err(c, pt.node, subject(ir, lp), loan.node, c == 502 && kind == acc::BORROW));
                    break;
                }
            }
            if !m.is_empty() && matches!(p.root, Root::Local(_)) {
                check_moved(ir, np, p, kind, pt.node, m, acc_path, out);
            }
        }
        op::ACTIVATE => {
            let l = pt.a as usize;
            let lp = &ir.places[ir.loans[l].place as usize];
            for f in bits(s) {
                let o = lo.loan_of_bit(f);
                if o == l {
                    continue;
                }
                let other = &ir.loans[o];
                if conflict(lp, &ir.places[other.place as usize], Depth::Deep) {
                    out.push(conflict_err(if other.mutable { 499 } else { 502 }, pt.node, subject(ir, lp), other.node, false));
                    break;
                }
            }
        }
        op::DEAD => {
            let loc = &ir.locals[pt.a as usize];
            for f in bits(s) {
                let l = lo.loan_of_bit(f);
                let loan = &ir.loans[l];
                let lp = &ir.places[loan.place as usize];
                if lp.root == Root::Local(pt.a) && conflict(&Place::local(pt.a), lp, Depth::Shallow) {
                    let to_ret = l < lo.ret_loans.len() * 64 && get(&lo.ret_loans, l);
                    let to_param = l < lo.param_loans.len() * 64 && get(&lo.param_loans, l);
                    let code = match (loc.temp, to_ret) {
                        (_, true) => 515,
                        (TempKind::Block, false) => continue,
                        (TempKind::Stmt, false) => 716,
                        (TempKind::None, false) if (in_exit || to_param) && loan.closure_cap => 373,
                        (TempKind::None, false) => 597,
                    };
                    out.push(err(code, loan.node, loc.node));
                    break;
                }
            }
        }
        op::ASSIGN => {
            let l = pt.a as usize;
            let loc = &ir.locals[l];
            if !loc.mutable && l < e.len() * 64 && get(e, l) {
                out.push(err(384, pt.node, loc.node));
            }
        }
        _ => {}
    }
}

/// E0382 / E0381: an access to a place a moved (or never initialized) path overlaps.
#[allow(clippy::too_many_arguments)]
fn check_moved(
    ir: &Ir,
    np: usize,
    p: &Place,
    kind: u32,
    node: u32,
    m: &[u64],
    acc_path: &mut Place,
    out: &mut Vec<Error>,
) {
    // The access's longest prefix that is a move path.
    let cut = p.projs.iter().position(|x| !x.in_move_path()).unwrap_or(p.projs.len());
    *acc_path = p.prefix(cut);
    for f in bits(m) {
        let (pi, declared) = if f < np { (f, false) } else { (f - np, true) };
        let q = &ir.paths[pi];
        if p.root != q.root {
            continue;
        }
        let n = p.projs.len().min(q.projs.len());
        if (0..n).any(|i| disjoint(p.projs[i], q.projs[i])) {
            continue;
        }
        let hit = match kind {
            // An assignment re-initializes the place; assigning into a part of a moved whole is an error.
            acc::WRITE => is_prefix(q, acc_path) && q.projs.len() < acc_path.projs.len(),
            _ => is_prefix(q, acc_path) || is_prefix(acc_path, q),
        };
        if hit {
            out.push(err(if declared { 381 } else { 382 }, node, subject(ir, p)));
            return;
        }
    }
}
