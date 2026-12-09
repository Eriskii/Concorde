//! The phases of one parse, each a loop over dynamically claimed tasks that every worker runs between barriers.

use super::env::Env;
use super::exec::run_unit;
use super::look::View;
use super::pages::PageBuf;
use super::pages::RawSlice;
use super::records::{BLK, Rec, Worker};
use super::run::Run;
use super::trees::{NONE, match_file};
use super::{CpuAst, CpuBodies, classify};
use crate::ast::{CONST_ARG, FN_BODY};
use crate::isa::ENTRY_BODY_BASE;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// Tokens per classification task, and nodes per body-table task.
const CLASS_BLK: usize = 8192;
const NODE_BLK: usize = 16384;
/// Entries per scan task (a multiple of 32).
const SCAN_BLK: usize = 16384;

/// Runs `f(i)` for every task `i < total`, claiming tasks from `counter`.
fn tasks(counter: &AtomicU32, total: usize, mut f: impl FnMut(usize)) {
    loop {
        let i = counter.fetch_add(1, Ordering::Relaxed) as usize;
        if i >= total {
            break;
        }
        f(i);
    }
}

/// Classification of a block of tokens, and `file_tok` of the files that start inside it.
pub fn classify_phase(run: &Run) {
    let n = run.n;
    let t = &run.toks;
    let (class, file_tok) = (run.trees.class.raw(), run.trees.file_tok.raw());
    tasks(&run.counters[0], n.div_ceil(CLASS_BLK), |b| {
        let (b0, b1) = (b * CLASS_BLK, ((b + 1) * CLASS_BLK).min(n));
        // SAFETY: blocks are disjoint; each `file_tok[f]` belongs to exactly one block.
        classify::classify_range(t, b0, b1, unsafe { class.slice_mut(b0, b1) });
        let fs = t.file_start;
        let f_lo = if b0 == 0 { 0 } else { fs.partition_point(|&s| s <= t.lo[b0 - 1]) };
        let f_hi = if b1 == n { fs.len() } else { fs.partition_point(|&s| s <= t.lo[b1 - 1]) };
        for (f, &target) in fs.iter().enumerate().take(f_hi).skip(f_lo) {
            let at = b0 + t.lo[b0..b1].partition_point(|&l| l < target);
            unsafe { file_tok.set(f, at as u32) };
        }
    });
}

/// Worker 0, before the parse: runs the seed units biggest first (a log2 counting sort of their token counts) and,
/// in a body pass, writes their descriptors into the queue.
pub fn seed_order(run: &Run) {
    let ns = run.queue.n_seed() as usize;
    let size = |i: usize| match run.prior {
        None => {
            let ft = run.trees.file_tok.as_slice();
            ft[i + 1] - ft[i]
        }
        Some(_) => run.seeds[i][1].wrapping_sub(run.seeds[i][0]),
    };
    let bucket = |i: usize| 32 - size(i).leading_zeros() as usize;
    let mut count = [0usize; 33];
    for i in 0..ns {
        count[bucket(i)] += 1;
    }
    // Descending: bucket 32 first.
    let mut offset = [0usize; 33];
    let mut acc = 0;
    for b in (0..33).rev() {
        offset[b] = acc;
        acc += count[b];
    }
    let mut order = vec![0u32; ns];
    for i in 0..ns {
        let b = bucket(i);
        order[offset[b]] = i as u32;
        offset[b] += 1;
    }
    // SAFETY: no worker takes a unit before the barrier that follows.
    unsafe {
        run.queue.set_order(&order);
        if run.prior.is_some() {
            for (i, d) in run.seeds.iter().enumerate() {
                run.queue.preload(i, *d);
            }
        }
    }
}

pub fn env<'a>(run: &'a Run) -> Env<'a> {
    // SAFETY: `class` is complete (barrier) and never written again; `tm` is only accessed atomically.
    let cls = unsafe { run.trees.class.raw().all() };
    Env {
        v: View::new(cls, run.trees.tree_match.atomic(), run.toks.flags, run.prog),
        prog: run.prog,
        aux: run.toks.aux,
        counts: run.counts.atomic(),
        recs: &run.recs,
        queue: &run.queue,
        split_min: run.cuts.0,
        split_big: run.cuts.1,
        chunk: run.cuts.2,
        stack_cap: run.stack_words,
    }
}

/// Delimiter matching and the interpreter, fused per unit: files match first, then run.
pub fn parse_phase(run: &Run, w: &mut Worker, abort: &AtomicBool) {
    let env = env(run);
    // SAFETY: `class` is final after the classification barrier.
    let cls = unsafe { run.trees.class.raw().all() };
    let (ft, fe) = (run.trees.file_tok.raw(), run.trees.file_err.raw());
    let (mut busy, mut match_time) = (Duration::ZERO, Duration::ZERO);
    while let Some((first, k)) = run.queue.take(abort) {
        let t0 = Instant::now();
        for p in first..first + k {
            let Some(id) = run.queue.unit_at(p) else { continue };
            let desc = if run.prior.is_none() && id < run.queue.n_seed() {
                let f = id as usize;
                // SAFETY: `file_tok` is complete; `file_err[f]` is written only by the worker running file `f`.
                let (lo, hi) = unsafe { (ft.get(f), ft.get(f + 1)) };
                let tm = &run.trees.tree_match.atomic()[lo as usize..hi as usize];
                let t_match = Instant::now();
                let local = match_file(cls, lo as usize, hi as usize, tm, &mut w.match_stack);
                match_time += t_match.elapsed();
                if !local.perfect() {
                    run.deferred.lock().unwrap().push((f, local));
                    run.has_deferred.store(true, Ordering::Relaxed);
                    continue;
                }
                unsafe { fe.set(f, local.bad) };
                [lo, if local.bad == NONE { hi } else { lo }, NONE, run.opts.entry_of(f)]
            } else {
                run.queue.desc(id)
            };
            let r = if run.opts.profile { run_unit::<true>(&env, w, desc) } else { run_unit::<false>(&env, w, desc) };
            if r.err_pos != NONE {
                run.unit_failed.store(true, Ordering::Relaxed);
            }
            run.queue.finish(id, desc, r.err_pos, r.err_code, r.steps, r.max_sp);
        }
        run.queue.done(k);
        busy += t0.elapsed();
    }
    run.recs.close_cursor(w.cur);
    run.busy.lock().unwrap().push((busy.as_secs_f64() * 1e6, match_time.as_secs_f64() * 1e6));
}

/// Pass 1 of the position scan: the sum of the node counts of each block of tokens.
pub fn scan_sums(run: &Run) {
    let len = run.n + 1;
    let counts = run.counts.as_slice();
    let sums = run.block_sums.raw();
    tasks(&run.counters[1], len.div_ceil(SCAN_BLK), |b| {
        let s: u32 = counts[b * SCAN_BLK..((b + 1) * SCAN_BLK).min(len)].iter().sum();
        // SAFETY: one task per block.
        unsafe { sums.set(b, s) };
    });
}

/// Number of nodes: those of the pass before plus the sum of all block sums.
pub fn total_nodes(run: &Run) -> usize {
    let nb = (run.n + 1).div_ceil(SCAN_BLK);
    let added: usize = run.block_sums.as_slice()[..nb].iter().map(|&x| x as usize).sum();
    added + run.prior.as_ref().map_or(0, |p| p.n_nodes)
}

/// Pass 2 of the position scan: `s[t]` = the positions of the pass before (zero in a header pass) plus the exclusive
/// prefix sum of this pass's counts, so `s[t]` is the arena index of the first node starting at token `t`.
pub fn scan_write(run: &Run) {
    let len = run.n + 1;
    let (counts, s_out) = (run.counts.as_slice(), run.s.raw());
    let sums = run.block_sums.as_slice();
    let old = run.prior.as_ref().map(|p| p.s.as_slice());
    tasks(&run.counters[2], len.div_ceil(SCAN_BLK), |b| {
        let mut acc: u32 = sums[..b].iter().sum();
        let (lo, hi) = (b * SCAN_BLK, ((b + 1) * SCAN_BLK).min(len));
        // SAFETY: tasks cover disjoint ranges of `s`.
        let out = unsafe { s_out.slice_mut(lo, hi) };
        match old {
            None => {
                for (o, &c) in out.iter_mut().zip(&counts[lo..hi]) {
                    *o = acc;
                    acc += c;
                }
            }
            Some(old) => {
                for ((o, &c), &prev) in out.iter_mut().zip(&counts[lo..hi]).zip(&old[lo..hi]) {
                    *o = prev + acc;
                    acc += c;
                }
            }
        }
    });
}

/// Number of ancestors of record `r` that start at the same token (the rank of `r` among the nodes starting there).
#[inline(always)]
fn same_token_ancestors(recs: &RawSlice<Rec>, r: usize, tok: u32) -> u32 {
    let (mut j, mut q) = (0, r);
    loop {
        // SAFETY: the pool is final after the parse barrier; `q` is a record index below the pool's length (checked).
        let pref = unsafe {
            assert!(q < recs.len());
            recs.get_unchecked(q)[1]
        };
        if pref == NONE {
            return j;
        }
        // SAFETY: as above.
        let parent = unsafe {
            assert!((pref as usize) < recs.len());
            recs.get_unchecked(pref as usize)
        };
        if parent[2] != tok {
            return j;
        }
        j += 1;
        q = pref as usize;
    }
}

/// The arena arrays a relocation writes: all `n_nodes` entries long, and optionally the pool record of each node.
#[derive(Clone, Copy)]
pub(super) struct ArenaCols {
    pub head: RawSlice<u32>,
    pub parent: RawSlice<u32>,
    pub size: RawSlice<u32>,
    pub tok_lo: RawSlice<u32>,
    pub tok_hi: RawSlice<u32>,
    pub payload: RawSlice<u32>,
    pub rec: Option<RawSlice<u32>>,
}

/// Scatters the records of pool block `b` to their pre-order positions (`syn_rec_pos` and `syn_relocate`): a
/// record's position is `s[first token]` plus the number of its ancestors that start at the same token.
pub(super) fn relocate_block(recs: &super::records::Records, s: &[u32], cols: &ArenaCols, total: usize, b: u32) {
    let raw = recs.raw();
    let used = recs.used(b) as usize;
    for r in b as usize * BLK as usize..b as usize * BLK as usize + used {
        // SAFETY: the pool is final (the workers that wrote it passed a barrier, or ran on this thread); each arena
        // position is written by one record, and the position is checked against the arena size once for all arrays.
        unsafe {
            let [h, pref, tok, thi, p] = raw.get(r);
            let same = same_token_ancestors(&raw, r, tok);
            let a = s[tok as usize] + same;
            let i = a as usize;
            assert!(i < total);
            cols.head.set_unchecked(i, h);
            cols.tok_lo.set_unchecked(i, tok);
            cols.tok_hi.set_unchecked(i, thi);
            cols.payload.set_unchecked(i, p);
            if let Some(rec) = cols.rec {
                rec.set_unchecked(i, r as u32);
            }
            cols.size.set_unchecked(i, s[thi as usize].wrapping_sub(a));
            let par = if pref == NONE {
                NONE
            } else if same > 0 {
                // The parent starts at the same token: it is the next one up the chain.
                a - 1
            } else {
                let ptok = raw.word(pref as usize, 2);
                s[ptok as usize] + same_token_ancestors(&raw, pref as usize, ptok)
            };
            cols.parent.set_unchecked(i, par);
        }
    }
}

/// `relocate_block` over every block of the pass, claimed dynamically.
pub fn relocate(run: &Run, ast: &CpuAst) {
    let s = run.s.as_slice();
    let cols = ArenaCols {
        head: ast.head.raw(),
        parent: ast.parent.raw(),
        size: ast.size.raw(),
        tok_lo: ast.tok_lo.raw(),
        tok_hi: ast.tok_hi.raw(),
        payload: ast.payload.raw(),
        rec: Some(ast.rec.raw()),
    };
    tasks(&run.counters[3], run.recs.blocks() as usize, |b| relocate_block(&run.recs, s, &cols, ast.n_nodes, b as u32));
}

fn is_body(h: u32) -> bool {
    (FN_BODY as u32..=CONST_ARG as u32).contains(&(h & 0xFFFF))
}

/// Body table pass 1: the number of unparsed body leaves (a body kind with no children) in each block of the arena.
pub fn body_counts(run: &Run, ast: &CpuAst, counts: &PageBuf<u32>) {
    let n = ast.n_nodes;
    let (h, size) = (&ast.head.as_slice()[..n], &ast.size.as_slice()[..n]);
    let out = counts.raw();
    tasks(&run.counters[4], n.div_ceil(NODE_BLK), |b| {
        let (lo, hi) = (b * NODE_BLK, ((b + 1) * NODE_BLK).min(n));
        let c = (lo..hi).filter(|&i| is_body(h[i]) && size[i] == 1).count();
        unsafe { out.set(b, c as u32) };
    });
}

/// Body table pass 2: `nodes` (arena indices) and `units` (descriptors for a later body parse).
pub fn body_fill(run: &Run, ast: &CpuAst, counts: &PageBuf<u32>, bodies: &CpuBodies) {
    let n = ast.n_nodes;
    let (h, lo, hi) = (ast.head.as_slice(), ast.tok_lo.as_slice(), ast.tok_hi.as_slice());
    let (size, rec) = (ast.size.as_slice(), ast.rec.as_slice());
    let (nodes, units) = (bodies.nodes.raw(), bodies.units.raw());
    let counts = counts.as_slice();
    tasks(&run.counters[5], n.div_ceil(NODE_BLK), |b| {
        let mut k: usize = counts[..b].iter().map(|&x| x as usize).sum();
        for i in b * NODE_BLK..((b + 1) * NODE_BLK).min(n) {
            if is_body(h[i]) && size[i] == 1 {
                let kind = h[i] & 0xFFFF;
                let u = [lo[i], hi[i], rec[i], ENTRY_BODY_BASE + (kind - FN_BODY as u32)];
                unsafe {
                    nodes.set(k, i as u32);
                    units.set(k, u);
                }
                k += 1;
            }
        }
    });
}

pub fn n_body_blocks(n_nodes: usize) -> usize {
    n_nodes.div_ceil(NODE_BLK)
}

pub fn n_scan_blocks(n: usize) -> usize {
    (n + 1).div_ceil(SCAN_BLK)
}
