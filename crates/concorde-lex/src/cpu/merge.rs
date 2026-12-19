//! Merging the workers' private symbol tables, numbering the symbols by rank of first occurrence, and rewriting
//! the local ids in the tokens, with no shared hash table (shared slots made the cores trade cache lines at
//! ~200 ns per symbol).
//!
//! The first occurrence of a text is its smallest start offset in the source (tokens are in source order and never
//! overlap, so offset order is token order). Every worker knows its own smallest offset per text. The texts are
//! partitioned by hash among the workers, so each worker merges its partition alone, with no atomics:
//!
//! 1. `scatter` (each worker, after its last file): bucket its dynamic symbols by partition, streaming.
//! 2. `merge_part` (each worker, after a barrier): read the entries for its partition from all workers, dedupe them
//!    in a private table keeping the smallest offset, and histogram the distinct symbols by bucket of that offset.
//! 3. `place_ranked` (after a barrier): from every partition's histogram, each worker computes where each bucket of
//!    first occurrences starts in the global order and copies its distinct symbols there.
//! 4. `assign` (after a barrier): sort each bucket (a few symbols) by offset; position in the global order is the
//!    rank, so the id; write the symbol arrays and tell the owning partition.
//! 5. `fill_maps` (after a barrier): each partition tells every entry's worker the id of its symbol.
//! 6. `remap` (after a barrier): rewrite the local ids in the tokens, which carry `LOCAL_TAG` so no kinds are read.
//!
//! The steps take a [`MergeEnv`] instead of a lexer context, so callers that run the per-file pieces themselves
//! (`concorde-load`'s streaming loader, which keeps the workers' tables for its whole run) can merge the same way.
//! Entries whose `lo` is `NONE` (reserved names that never occurred, see `SymTab::init_reserved_for`) are not sent.

use super::shared::{Ctx, Owned, Worker};
use super::symtab::{Key, NONE};
use crate::sym::FIRST_DYNAMIC;
use crate::token::NO_SYM;

/// Added to a worker-local symbol id (of a dynamic symbol) in a token's `aux` until `remap` replaces it.
pub const LOCAL_TAG: u32 = 1 << 30;

/// Buckets of first-occurrence offsets (a power of two).
const BUCKETS: usize = 1024;

/// A worker's symbol as sent to the worker that merges its partition.
#[derive(Clone, Copy)]
pub struct SymEnt {
    w0: u64,
    w1: u64,
    hash: u32,
    lo: u32,
    len: u32,
    /// Local id minus `FIRST_DYNAMIC`.
    lid: u32,
}

/// A distinct symbol of a partition.
struct Rep {
    w0: u64,
    w1: u64,
    hash: u32,
    len: u32,
    lo: u32,
    id: u32,
}

/// What the merge steps read and write: the workers' tables, the source (symbol texts are compared in it), and
/// the symbol arrays to fill.
pub struct MergeEnv<'a> {
    pub workers: &'a [Owned<Worker>],
    pub src: &'a [u8],
    /// Length of the source in bytes (the offsets of first occurrences are below it).
    pub n_src: u32,
    /// Capacity of the symbol arrays, pre-seeded symbols included.
    pub sym_cap: usize,
    pub sym_lo: *mut u32,
    pub sym_hi: *mut u32,
    /// Scratch for the ranked symbols (see `alloc_ranked`).
    pub ranked: &'a Owned<Vec<RankEnt>>,
}

// SAFETY: the pointers are the symbol arrays the steps write in disjoint entries; the rest is shared references.
unsafe impl Sync for MergeEnv<'_> {}

/// A distinct symbol in the global order, before sorting within its bucket.
#[derive(Clone, Copy, Default)]
pub struct RankEnt {
    lo: u32,
    hi: u32,
    owner: u32,
    rep: u32,
}

/// One worker's partition of the merge.
#[derive(Default)]
pub struct Part {
    slots: Vec<u64>, // hash << 32 | (rep + 1); 0 is empty
    reps: Vec<Rep>,
    /// For every entry received: `(worker, local id - FIRST_DYNAMIC, rep)`.
    links: Vec<(u32, u32, u32)>,
    hist: Vec<u32>,
    /// Distinct symbols among the kept tokens.
    included: usize,
    /// Start of every bucket in the global order (identical on all workers).
    bucket_start: Vec<u32>,
}

fn partition(hash: u32, parts: usize) -> usize {
    ((hash as u64 * parts as u64) >> 32) as usize
}

fn bucket_shift(n_src: u32) -> u32 {
    (32 - n_src.max(1).leading_zeros()).saturating_sub(BUCKETS.trailing_zeros())
}

/// Step 1: buckets this worker's dynamic symbols by partition and sizes its id map.
pub fn scatter(w: &mut Worker, parts: usize) {
    let dynamic = &w.tab.keys[FIRST_DYNAMIC as usize..];
    let cap = dynamic.len() / parts * 5 / 4 + 8;
    if w.out.len() == parts {
        for v in &mut w.out {
            v.clear();
            if v.capacity() < cap {
                v.reserve(cap);
            }
        }
    } else {
        w.out.clear();
        w.out.resize_with(parts, || Vec::with_capacity(cap));
    }
    for (lid, k) in dynamic.iter().enumerate() {
        let Key { w0, w1, hash, lo, len } = *k;
        if lo == NONE {
            continue;
        }
        w.out[partition(hash, parts)].push(SymEnt { w0, w1, hash, lo, len, lid: lid as u32 });
    }
    w.map.clear();
    w.map.resize(dynamic.len(), NO_SYM);
}

impl Part {
    fn find_or_add(&mut self, b: &[u8], e: &SymEnt) -> u32 {
        let mask = self.slots.len() - 1;
        let mut i = e.hash as usize & mask;
        loop {
            let s = self.slots[i];
            if s == 0 {
                break;
            }
            if (s >> 32) as u32 == e.hash {
                let r = (s as u32 - 1) as usize;
                let rep = &mut self.reps[r];
                if rep.w0 == e.w0
                    && rep.w1 == e.w1
                    && rep.len == e.len
                    && (e.len <= 16 || b[rep.lo as usize..][..e.len as usize] == b[e.lo as usize..][..e.len as usize])
                {
                    rep.lo = rep.lo.min(e.lo);
                    return r as u32;
                }
            }
            i = (i + 1) & mask;
        }
        let r = self.reps.len();
        self.reps.push(Rep { w0: e.w0, w1: e.w1, hash: e.hash, len: e.len, lo: e.lo, id: NO_SYM });
        self.slots[i] = (e.hash as u64) << 32 | (r as u64 + 1);
        if self.reps.len() * 2 > self.slots.len() {
            let n = self.slots.len() * 2;
            self.slots = vec![0; n];
            for (r, rep) in self.reps.iter().enumerate() {
                let mut i = rep.hash as usize & (n - 1);
                while self.slots[i] != 0 {
                    i = (i + 1) & (n - 1);
                }
                self.slots[i] = (rep.hash as u64) << 32 | (r as u64 + 1);
            }
        }
        r as u32
    }
}

/// Step 2: dedupes the entries of partition `id` and histograms the distinct symbols that survive the cut (first
/// occurrence at an offset below `cut`, i.e. among the tokens that fit).
pub fn merge_part(cx: &MergeEnv, id: usize, cut: u32) {
    // SAFETY: after the barrier every worker's `out` is final; only this worker touches its own `part`.
    let part = &mut unsafe { cx.workers[id].get() }.part;
    let total: usize = cx.workers.iter().map(|w| unsafe { w.get() }.out[id].len()).sum();
    let n = total.next_power_of_two().max(256);
    if part.slots.len() == n {
        part.slots.fill(0);
    } else {
        part.slots = vec![0; n];
    }
    part.reps.clear();
    part.reps.reserve(total / 2);
    part.links.clear();
    part.links.reserve(total);
    for (wi, w) in cx.workers.iter().enumerate() {
        for e in &unsafe { w.get() }.out[id] {
            let r = part.find_or_add(cx.src, e);
            part.links.push((wi as u32, e.lid, r));
        }
    }
    part.hist.clear();
    part.hist.resize(BUCKETS, 0);
    let shift = bucket_shift(cx.n_src);
    part.included = 0;
    for r in &part.reps {
        if r.lo < cut {
            part.hist[(r.lo >> shift) as usize] += 1;
            part.included += 1;
        }
    }
}

/// Leader, once: allocates the global order (room for every symbol any worker has) without serial zero-fill
/// (`place_ranked` writes every entry in `0..distinct` before `assign` reads it).
pub fn alloc_ranked(cx: &MergeEnv) {
    let total: usize = cx.workers.iter().map(|w| unsafe { w.get() }.tab.keys.len().saturating_sub(60)).sum();
    // SAFETY: the other workers are inside `merge_part`, which does not touch `ranked`; `RankEnt` is plain POD
    // (`[u32; 4]`) and `place_ranked` writes every slot in `0..distinct` before `assign` reads it.
    let ranked = unsafe { cx.ranked.get() };
    if ranked.capacity() < total {
        *ranked = Vec::with_capacity(total);
    }
    unsafe { ranked.set_len(total) };
}

/// Step 3: computes the start of every bucket in the global order and copies this worker's distinct symbols to
/// their buckets (unsorted within a bucket).
pub fn place_ranked(cx: &MergeEnv, id: usize, cut: u32) {
    let me = unsafe { cx.workers[id].get() };
    let shift = bucket_shift(cx.n_src);
    let parts: Vec<&[u32]> = cx.workers.iter().map(|w| unsafe { w.get() }.part.hist.as_slice()).collect();
    me.part.bucket_start.clear();
    me.part.bucket_start.reserve(BUCKETS + 1);
    let mut next = [0u32; BUCKETS];
    let mut acc = 0u32;
    for b in 0..BUCKETS {
        me.part.bucket_start.push(acc);
        let mut before = 0u32;
        for h in &parts[..id] {
            before += h[b];
        }
        next[b] = acc + before;
        let mut sum = before;
        for h in &parts[id..] {
            sum += h[b];
        }
        acc += sum;
    }
    me.part.bucket_start.push(acc);
    // SAFETY: positions are disjoint across workers by construction of `next`.
    let ranked = unsafe { cx.ranked.get() };
    let base = ranked.as_mut_ptr();
    for (r, rep) in me.part.reps.iter().enumerate() {
        if rep.lo < cut {
            let b = (rep.lo >> shift) as usize;
            unsafe {
                *base.add(next[b] as usize) =
                    RankEnt { lo: rep.lo, hi: rep.lo + rep.len, owner: id as u32, rep: r as u32 };
            }
            next[b] += 1;
        }
    }
}

/// Step 4: this worker's share of the buckets: sorts each by first occurrence, gives every symbol its id (its
/// position in the global order, after the pre-seeded ones) and writes the symbol arrays. Symbols beyond the
/// table capacity get no id.
pub fn assign(cx: &MergeEnv, id: usize) {
    let me = unsafe { cx.workers[id].get() };
    let first = FIRST_DYNAMIC as usize;
    let ids = cx.sym_cap - first;
    let (sym_lo, sym_hi) = (cx.sym_lo, cx.sym_hi);
    let ranked = unsafe { cx.ranked.get() };
    let n = cx.workers.len();
    for b in BUCKETS * id / n..BUCKETS * (id + 1) / n {
        let (lo, hi) = (me.part.bucket_start[b] as usize, me.part.bucket_start[b + 1] as usize);
        ranked[lo..hi].sort_unstable_by_key(|e| e.lo);
        for (k, e) in ranked[lo..hi].iter().enumerate() {
            let rank = lo + k;
            let sym = if rank < ids { (first + rank) as u32 } else { NO_SYM };
            if rank < ids {
                // SAFETY: ranks are distinct, so each symbol array entry is written once.
                unsafe {
                    *sym_lo.add(first + rank) = e.lo;
                    *sym_hi.add(first + rank) = e.hi;
                }
            }
            // SAFETY: this rep belongs to exactly one bucket, so only this thread writes its id.
            unsafe { cx.workers[e.owner as usize].get().part.reps[e.rep as usize].id = sym };
        }
    }
}

/// Step 5: tells every worker the id of each of its symbols that this partition holds.
pub fn fill_maps(cx: &MergeEnv, id: usize) {
    let part = &unsafe { cx.workers[id].get() }.part;
    for &(w, lid, r) in &part.links {
        // SAFETY: each (worker, local id) is in exactly one entry of exactly one partition.
        unsafe { cx.workers[w as usize].get().map[lid as usize] = part.reps[r as usize].id };
    }
}

/// Worker 0, after step 5 (the other workers may be remapping already): writes the spans of the pre-seeded symbols
/// that occur (the first occurrence below `cut`, over all workers).
pub fn preseeded_spans(cx: &MergeEnv, cut: u32) {
    let first = FIRST_DYNAMIC as usize;
    let (sym_lo, sym_hi) = (cx.sym_lo, cx.sym_hi);
    for id in 0..first {
        let mut best = u32::MAX;
        let mut len = 0;
        for w in cx.workers {
            let k = &unsafe { w.get() }.tab.keys[id];
            if k.lo != NONE && k.lo < cut && k.lo < best {
                best = k.lo;
                len = k.len;
            }
        }
        unsafe {
            *sym_lo.add(id) = best;
            *sym_hi.add(id) = if best == u32::MAX { u32::MAX } else { best + len };
        }
    }
}

/// Number of distinct dynamic symbols among the tokens that fit (after step 2 of every partition).
pub fn distinct_symbols(cx: &MergeEnv) -> usize {
    cx.workers.iter().map(|w| unsafe { w.get() }.part.included).sum()
}

/// The lexer's own tail of the merge: pre-seeded spans, the token count and the status words.
pub(super) fn write_header(cx: &Ctx, total: usize, cut: u32) {
    let env = cx.merge_env();
    preseeded_spans(&env, cut);
    let first = FIRST_DYNAMIC as usize;
    let distinct = distinct_symbols(&env);
    let kept = distinct.min(cx.sym_cap - first) as u32;
    let mut s0 = 0;
    if distinct > (cx.sym_cap >> 2) * 3 {
        s0 |= 1;
    }
    if total > cx.token_cap {
        s0 |= 2;
    }
    unsafe {
        let st = cx.status_ptr();
        *st = s0;
        *st.add(1) = kept;
        *st.add(2) = kept;
        *st.add(3) = if total > cx.token_cap { total as u32 } else { 0 };
        *cx.n_tokens_ptr() = total.min(cx.token_cap) as u32;
    }
}

/// Step 6: rewrites the local symbol ids in the tokens this worker placed (`aux` is the base of the token `aux`
/// array, which the ranges in `Worker::placed` index).
///
/// # Safety
/// `aux` is an array covering every range in the worker's `placed`, which this worker alone writes now.
pub unsafe fn remap(cx: &MergeEnv, aux: *mut u32, id: usize) {
    let w = unsafe { cx.workers[id].get() };
    let first = FIRST_DYNAMIC;
    let map = &w.map;
    if map.is_empty() {
        return;
    }
    let n = map.len() as u32;
    let base = LOCAL_TAG + first;
    for &(excl, keep) in &w.placed {
        let mut i = excl as usize;
        let end = i + keep as usize;
        // Skip 4-token runs without `LOCAL_TAG` (~75% of tokens are punct/delim/keywords/literals) with zero writes
        // and zero `map` cache loads.
        while i + 4 <= end {
            // SAFETY: this worker wrote and owns tokens `excl..excl + keep`.
            unsafe {
                let a0 = *aux.add(i);
                let a1 = *aux.add(i + 1);
                let a2 = *aux.add(i + 2);
                let a3 = *aux.add(i + 3);
                if (a0 | a1 | a2 | a3) & LOCAL_TAG != 0 {
                    let k0 = a0.wrapping_sub(base);
                    if k0 < n {
                        *aux.add(i) = *map.get_unchecked(k0 as usize);
                    }
                    let k1 = a1.wrapping_sub(base);
                    if k1 < n {
                        *aux.add(i + 1) = *map.get_unchecked(k1 as usize);
                    }
                    let k2 = a2.wrapping_sub(base);
                    if k2 < n {
                        *aux.add(i + 2) = *map.get_unchecked(k2 as usize);
                    }
                    let k3 = a3.wrapping_sub(base);
                    if k3 < n {
                        *aux.add(i + 3) = *map.get_unchecked(k3 as usize);
                    }
                }
            }
            i += 4;
        }
        while i < end {
            // SAFETY: as above.
            unsafe {
                let a = *aux.add(i);
                let k = a.wrapping_sub(base);
                if k < n {
                    *aux.add(i) = *map.get_unchecked(k as usize);
                }
            }
            i += 1;
        }
    }
}
