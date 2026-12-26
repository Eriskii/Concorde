//! The phases of a parse call, each a loop over dynamically claimed tasks that the workers of a job run between
//! barriers (`run.rs`), and the seed plan made before a pass.

use super::env::Env;
use super::exec::run_unit;
use super::look::View;
use concorde_cpu::RawSlice;
use super::records::{BLK, Rec, Worker};
use super::run::{Final, Leaf, Pass, Run};
use super::trees::{NONE, match_file};
use super::{CpuAst, classify};
use crate::ast::{CONST_ARG, FN_BODY};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// Seeds per leaf task.
const SEED_BLK: usize = 1024;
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

/// The tokens of file `f`: those whose `lo` lies in its byte range (`file_start`). The search for the first starts
/// where the file would start if tokens were spread evenly over the bytes (exactly there when `lo` counts tokens, as
/// in the fragment calls), and the search for the end gallops from the start: a few loads near the file's tokens
/// instead of two binary searches over all of them.
pub fn file_tokens(run: &Run, f: usize) -> (usize, usize) {
    let (lo, fs) = (run.toks.lo, run.toks.file_start);
    if lo.is_empty() {
        return if run.n == 0 { (0, 0) } else { (fs[f] as usize, fs[f + 1] as usize) };
    }
    let (n, nf) = (lo.len(), fs.len() - 1);
    let span = (fs[nf] - fs[0]) as u64;
    let guess = ((fs[f] - fs[0]) as u64 * n as u64).checked_div(span).unwrap_or(0) as usize;
    let a = gallop(lo, fs[f], guess.min(n));
    (a, gallop(lo, fs[f + 1], a))
}

/// The first index whose `lo` is at least `target` (`lo` is sorted), searched from `from` outwards.
fn gallop(lo: &[u32], target: u32, from: usize) -> usize {
    let n = lo.len();
    if from < n && lo[from] < target {
        // Forward: the answer is above `from`.
        let (mut a, mut step) = (from + 1, 1);
        while a + step <= n && lo[a + step - 1] < target {
            a += step;
            step *= 2;
        }
        let b = (a + step).min(n);
        a + lo[a..b].partition_point(|&l| l < target)
    } else {
        // Backward: the answer is at or below `from`.
        let (mut b, mut step) = (from, 1);
        while b >= step && lo[b - step] >= target {
            b -= step;
            step *= 2;
        }
        let a = b.saturating_sub(step);
        a + lo[a..b].partition_point(|&l| l < target)
    }
}

/// Before a pass, on the calling thread: the order the seeds run in, biggest first (a log2 counting sort of `size`,
/// their token counts or, for the files of a header pass, their byte sizes), and the chunks they are claimed in:
/// consecutive seeds of about an eighth of a worker's share each, a big seed alone (thousands of small seeds claimed
/// one at a time serialize the workers on the queue's head). A body pass's descriptors are written into the queue too.
pub fn plan_seeds(pass: &Pass, size: &[u32]) {
    let ns = size.len();
    let bucket = |i: usize| 32 - size[i].leading_zeros() as usize;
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
    let total: usize = size.iter().map(|&x| x as usize).sum();
    let target = (total / (pass.threads * 8)).max(1);
    let mut starts = Vec::new();
    let mut acc = target;
    for (p, &i) in order.iter().enumerate() {
        if acc >= target {
            starts.push(p as u32);
            acc = 0;
        }
        acc += size[i as usize] as usize;
    }
    // SAFETY: no worker takes a unit before the job starts.
    unsafe {
        pass.queue.set_order(&order);
        pass.queue.set_chunks(&starts);
        for (i, d) in pass.seeds.iter().enumerate() {
            pass.queue.preload(i, *d);
        }
    }
}

pub fn env<'a>(run: &'a Run, pass: &'a Pass) -> Env<'a> {
    // SAFETY: `class` is complete (barrier) and never written again; `tm` is only accessed atomically.
    let cls = unsafe { run.trees.class.raw().all() };
    Env {
        v: View::new(cls, run.trees.tree_match.atomic(), run.toks.flags, run.prog),
        prog: run.prog,
        aux: run.toks.aux,
        counts: run.counts.atomic(),
        recs: &run.recs,
        queue: &pass.queue,
        split_min: pass.cuts.0,
        split_big: pass.cuts.1,
        chunk: pass.cuts.2,
        stack_cap: pass.stack_words,
        uncapped_fuel: false,
    }
}

/// Classification, delimiter matching and the interpreter, fused per unit: files are classified and matched first,
/// then run.
pub fn parse_phase(run: &Run, pass: &Pass, w: &mut Worker, abort: &AtomicBool) {
    let env = env(run, pass);
    let class = run.trees.class.raw();
    let (ft, fe) = (run.trees.file_tok.raw(), run.trees.file_err.raw());
    let timing = run.opts.profile || super::parser::cpu_marks_enabled();
    let (mut busy, mut match_time) = (Duration::ZERO, Duration::ZERO);
    let queue = &pass.queue;
    while let Some((first, k)) = queue.take(abort) {
        let t0 = timing.then(Instant::now);
        for p in first..first + k {
            let Some(id) = queue.unit_at(p) else { continue };
            let desc = if pass.header && id < queue.n_seed() {
                // A file: its tokens are classified and matched here, by the worker that runs it, while they are in
                // its cache. Its units and the ones it spawns read only its own tokens' classes (the queue orders
                // the spawned ones after the writes).
                let f = id as usize;
                let (a, b) = file_tokens(run, f);
                let t_match = timing.then(Instant::now);
                // SAFETY: `file_tok[f]`, `file_err[f]` and the classes and partners of the file's tokens are
                // written only by the worker running file `f`.
                let cls = unsafe {
                    ft.set(f, a as u32);
                    let cls = class.slice_mut(a, b);
                    classify::classify_range(&run.toks, a, b, cls);
                    &*cls
                };
                let (lo, hi) = (a as u32, b as u32);
                let tm = &run.trees.tree_match.atomic()[a..b];
                let local = match_file(cls, a, b, tm, &mut w.match_stack);
                if let Some(tm0) = t_match {
                    match_time += tm0.elapsed();
                }
                if !local.perfect() {
                    pass.deferred.lock().unwrap().push((f, local));
                    pass.has_deferred.store(true, Ordering::Relaxed);
                    continue;
                }
                unsafe { fe.set(f, local.bad) };
                [lo, if local.bad == NONE { hi } else { lo }, NONE, run.opts.entry_of(f)]
            } else {
                queue.desc(id)
            };
            let single = pass.threads == 1
                || (desc[2] == NONE && desc[1].saturating_sub(desc[0]) < env.split_min.min(env.split_big));
            let r = match (run.opts.profile, single) {
                (true, _) => run_unit::<true, false>(&env, w, desc),
                (false, true) => run_unit::<false, true>(&env, w, desc),
                (false, false) => run_unit::<false, false>(&env, w, desc),
            };
            if r.err_pos != NONE {
                pass.unit_failed.store(true, Ordering::Relaxed);
            }
            queue.finish(id, desc, r.err_pos, r.err_code, r.steps, r.max_sp);
        }
        queue.done(k);
        if let Some(t0) = t0 {
            busy += t0.elapsed();
        }
    }
    run.recs.close_cursor(w.cur);
    if timing {
        run.busy.lock().unwrap().push((busy.as_secs_f64() * 1e6, match_time.as_secs_f64() * 1e6));
    }
}

fn is_body(kind: u32) -> bool {
    (FN_BODY as u32..=CONST_ARG as u32).contains(&kind)
}

/// The leaf record `r` is, if it is one: a body kind whose arena subtree, `s[thi] - (s[tok] + j)` nodes, is the record
/// alone. That size is the number of nodes starting in `tok..thi` minus `j`, so it is 1 when that number is `j + 1`
/// (the record and its ancestors at `tok`); the sum stops as soon as it is larger (at the first child).
#[inline]
fn leaf_at(raw: &RawSlice<Rec>, counts: &[u32], r: usize) -> Option<Leaf> {
    // SAFETY: the pool is final after the parse barrier; `r` is a record of it.
    let [h, pref, tok, thi, _] = unsafe { raw.get(r) };
    let kind = h & 0xFFFF;
    if !is_body(kind) || thi < tok {
        return None;
    }
    let j = same_token_ancestors_from(raw, pref, tok);
    let need = j + 1;
    let mut sum = 0u32;
    for &c in &counts[tok as usize..thi as usize] {
        sum += c;
        if sum > need {
            return None;
        }
    }
    (sum == need).then_some(Leaf { tok, j, rec: r as u32, thi, entry: Leaf::kind_entry(kind) })
}

/// The body leaves after a pass, into `pass.leaves`: among the pass's own records and its seeds (a seed whose unit
/// made no node is still a leaf). No other record can be one: a record of an earlier pass that was not a leaf then
/// has a node in its subtree or another kind, and passes only add nodes inside the leaves they parse and change the
/// kinds of their seeds and their own records.
pub fn leaves(run: &Run, pass: &Pass, id: usize) {
    let raw = run.recs.raw();
    let counts = run.counts.as_slice();
    let mut found = Vec::new();
    let (b0, b1) = (pass.first_block as usize, run.recs.blocks() as usize);
    tasks(&pass.counters[1], b1 - b0, |i| {
        let b = (b0 + i) as u32;
        let lo = b as usize * BLK as usize;
        found.extend((lo..lo + run.recs.used(b) as usize).filter_map(|r| leaf_at(&raw, counts, r)));
    });
    let seeds = &pass.seeds;
    tasks(&pass.counters[2], seeds.len().div_ceil(SEED_BLK), |i| {
        let chunk = &seeds[i * SEED_BLK..((i + 1) * SEED_BLK).min(seeds.len())];
        found.extend(chunk.iter().filter_map(|d| leaf_at(&raw, counts, d[2] as usize)));
    });
    // Each worker's list sorted here, in parallel: the table and the next pass's seeds merge the lists.
    found.sort_unstable_by_key(Leaf::key);
    *pass.leaves[id].lock().unwrap() = found;
}

/// Leaves per merge task of the body table, about.
const TABLE_BLK: usize = 512;

/// The body table and the sorted leaves, from the sorted runs of the last pass: the leaves are cut into ranges of
/// tokens, and each range is merged on its own, at the place the leaves before it end (no leaf is in two runs).
pub fn table(run: &Run, fin: &Final) {
    let t = fin.table.get().expect("body table");
    let k = t.bodies.count;
    if k == 0 {
        return;
    }
    let ranges = k.div_ceil(TABLE_BLK);
    let s = fin.s.as_slice();
    let out = RawSlice::new(t.sorted.as_ptr().cast_mut(), k);
    let (nodes, units) = (t.bodies.nodes.raw(), t.bodies.units.raw());
    let mut buf = Vec::new();
    tasks(&fin.counters[3], ranges, |r| {
        let bound = |r: usize| if r == ranges { u64::MAX } else { ((r * (run.n + 1) / ranges) as u64) << 32 };
        let (lo, hi) = (bound(r), bound(r + 1));
        let mut at = 0;
        buf.clear();
        for v in &t.runs {
            let a = v.partition_point(|l| l.key() < lo);
            at += a;
            buf.extend_from_slice(&v[a..a + v[a..].partition_point(|l| l.key() < hi)]);
        }
        buf.sort_unstable_by_key(Leaf::key);
        for (i, l) in buf.iter().enumerate() {
            // SAFETY: the ranges are disjoint and so are the places their leaves go (`at` counts the leaves of every
            // run below the range); `at + i < k`.
            unsafe {
                out.set(at + i, *l);
                nodes.set(at + i, s[l.tok as usize] + l.j);
                units.set(at + i, l.unit());
            }
        }
    });
}

/// Pass 1 of the position scan: the sum of the node counts of each block of tokens.
pub fn scan_sums(run: &Run, fin: &Final) {
    let len = run.n + 1;
    let counts = run.counts.as_slice();
    let sums = fin.block_sums.raw();
    tasks(&fin.counters[0], len.div_ceil(SCAN_BLK), |b| {
        let s: u32 = counts[b * SCAN_BLK..((b + 1) * SCAN_BLK).min(len)].iter().sum();
        // SAFETY: one task per block.
        unsafe { sums.set(b, s) };
    });
}

/// Number of nodes: the sum of all block sums.
pub fn total_nodes(run: &Run, fin: &Final) -> usize {
    let nb = (run.n + 1).div_ceil(SCAN_BLK);
    fin.block_sums.as_slice()[..nb].iter().map(|&x| x as usize).sum()
}

/// Pass 2 of the position scan: `s[t]` is the exclusive prefix sum of the counts, the arena index of the first node
/// starting at token `t`.
pub fn scan_write(run: &Run, fin: &Final) {
    let len = run.n + 1;
    let (counts, s_out) = (run.counts.as_slice(), fin.s.raw());
    let sums = fin.block_sums.as_slice();
    tasks(&fin.counters[1], len.div_ceil(SCAN_BLK), |b| {
        let mut acc: u32 = sums[..b].iter().sum();
        let (lo, hi) = (b * SCAN_BLK, ((b + 1) * SCAN_BLK).min(len));
        // SAFETY: tasks cover disjoint ranges of `s`.
        let out = unsafe { s_out.slice_mut(lo, hi) };
        for (o, &c) in out.iter_mut().zip(&counts[lo..hi]) {
            *o = acc;
            acc += c;
        }
    });
}

/// Number of ancestors of a record (starting from its already-loaded `pref`) that start at `tok` (the rank of the
/// record among the nodes starting there).
#[inline(always)]
fn same_token_ancestors_from(recs: &RawSlice<Rec>, mut pref: u32, tok: u32) -> u32 {
    let mut j = 0;
    let len = recs.len();
    while pref != NONE {
        // SAFETY: the pool is final after the parse barrier; `pref` is checked against `recs.len()`.
        let parent = unsafe {
            assert!((pref as usize) < len);
            recs.get_unchecked(pref as usize)
        };
        if parent[2] != tok {
            return j;
        }
        j += 1;
        pref = parent[1];
    }
    j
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
    // Direct-mapped per-block cache of `(rec_id, arena_pos, tok)`: since records are allocated in DFS pre-order,
    // parents almost always precede their children in the same block or are shared across consecutive siblings;
    // 128 slots (1.5 KiB, L1-resident) avoids thrashing across functions/blocks/impls with > 32 descendant nodes.
    let mut cache: [(u32, u32, u32); 128] = [(NONE, 0, 0); 128];
    for r in b as usize * BLK as usize..b as usize * BLK as usize + used {
        // SAFETY: the pool is final (the workers that wrote it passed a barrier, or ran on this thread); each arena
        // position is written by one record, and the position is checked against the arena size once for all arrays.
        unsafe {
            let [h, pref, tok, thi, p] = raw.get(r);
            let (a, par) = if pref == NONE {
                (s[tok as usize], NONE)
            } else {
                let slot = (pref as usize) & 127;
                let (cr, ca, ctok) = cache[slot];
                if cr == pref {
                    (if ctok == tok { ca + 1 } else { s[tok as usize] }, ca)
                } else {
                    let [_, ppref, ptok, _, _] = raw.get(pref as usize);
                    let par = s[ptok as usize] + same_token_ancestors_from(&raw, ppref, ptok);
                    cache[slot] = (pref, par, ptok);
                    (if ptok == tok { par + 1 } else { s[tok as usize] }, par)
                }
            };
            cache[r & 127] = (r as u32, a, tok);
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
            cols.parent.set_unchecked(i, par);
        }
    }
}

/// `relocate_block` over every block of the pool, claimed dynamically.
pub fn relocate(run: &Run, fin: &Final, ast: &CpuAst) {
    let s = fin.s.as_slice();
    let cols = ArenaCols {
        head: ast.head.raw(),
        parent: ast.parent.raw(),
        size: ast.size.raw(),
        tok_lo: ast.tok_lo.raw(),
        tok_hi: ast.tok_hi.raw(),
        payload: ast.payload.raw(),
        rec: run.opts.need_rec.then(|| ast.rec.raw()),
    };
    tasks(&fin.counters[2], run.recs.blocks() as usize, |b| relocate_block(&run.recs, s, &cols, ast.n_nodes, b as u32));
}

pub fn n_scan_blocks(n: usize) -> usize {
    (n + 1).div_ceil(SCAN_BLK)
}
