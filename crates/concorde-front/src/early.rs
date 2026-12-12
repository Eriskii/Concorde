//! The bodies of the files the crates link before any macro expands, parsed on the GPU while the items expand.
//!
//! Right after `Expander::start`, every body leaf that is live and linked already (`bodies::unparsed_leaves`) is a
//! plain copy of tokens the loader read. Their tokens are gathered and parsed in one deep fragment batch, committed
//! at once (`Parser::begin_frags`) and waited for by the first body round, after item expansion. That round stages its
//! leaves exactly as before (same token buffer, same order); a piece that copies the same tokens for the same leaf
//! takes its nodes from the early batch, the others are parsed then (the longest ~30% of their tokens by the CPU twin
//! while the GPU parses the rest: the GPU parse is bound by the depth of its longest units), and the outputs are put
//! together piece by piece into the arena that one parse of the whole staged range gives: a unit's nodes are
//! contiguous, ordered by token, and depend on its tokens and entry only. `CONCORDE_EARLY_PARSE=0` turns it off (same
//! arena either way).

use crate::bodies::{GPU_MIN_TOKENS, Gpu, unparsed_leaves};
use concorde_expand::arena::{Arena, NONE, k};
use concorde_expand::driver::{Expander, StagedBodies};
use concorde_expand::parse::{ENTRY_BLOCK, ENTRY_EXPR, Parsed, SynError};
use concorde_expand::syntax_glue::Syn;
use concorde_syntax::frags::{FragTokens, PendingFrags};
use std::collections::HashMap;

/// The early batch: what it holds and the parse in flight.
pub struct Early {
    /// `(leaf, its piece in the batch, the token range the piece copies)`, by leaf.
    pieces: Vec<(u32, u32, (u32, u32))>,
    /// First token of each piece in the batch, and the end.
    at: Vec<u32>,
    pending: PendingFrags,
    /// Wall ms of `start` (finding the leaves, gathering their tokens, the upload and the commit).
    start_ms: f64,
}

/// The parser entry of a body leaf (as staging picks it), if it is one.
fn entry_of(ex: &Expander, leaf: u32) -> Option<u32> {
    match ex.arena.kind(leaf as usize) {
        k::FN_BODY => Some(ENTRY_BLOCK),
        concorde_syntax::ast::CONST_INIT => Some(ENTRY_EXPR),
        _ => None,
    }
}

impl Early {
    /// Gathers the tokens of the leaves that are live and linked now and commits their parse. `None` if there are
    /// too few of them, if expansion already left bodies out (`defer`), or if it is turned off.
    pub fn start(ex: &Expander, gpu: Gpu) -> Result<Option<Early>, String> {
        if std::env::var_os("CONCORDE_EARLY_PARSE").is_some_and(|v| v == "0") || !ex.deferred.is_empty() {
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        let _span = concorde_cpu::trace::span("early body batch: gather + commit");
        let (mut ranges, mut entries, mut pieces) = (vec![], vec![], vec![]);
        for leaf in unparsed_leaves(ex, 0) {
            let Some(entry) = entry_of(ex, leaf) else { continue };
            let (a, b) = (ex.arena.tok_lo[leaf as usize], ex.arena.tok_hi[leaf as usize]);
            pieces.push((leaf, ranges.len() as u32, (a, b)));
            ranges.push((a, b));
            entries.push(entry);
        }
        // In arena order already (`unparsed_leaves`).
        if !pieces.is_sorted_by_key(|p| p.0) {
            pieces.sort_by_key(|p| p.0);
        }
        if ranges.iter().map(|r| (r.1 - r.0) as usize).sum::<usize>() < GPU_MIN_TOKENS {
            return Ok(None);
        }
        let (toks, mut at, n) = gather(ex, gpu.0, &ranges)?;
        let Some(pending) = gpu.1.begin_frags_in(gpu.0, toks, n, &at, &entries, None)? else { return Ok(None) };
        at.push(n as u32);
        Ok(Some(Early { pieces, at, pending, start_ms: t0.elapsed().as_secs_f64() * 1e3 }))
    }

    /// Parses the pieces staged in `st` (`copies` from `StagePlan::copies`) and appends their nodes to the arena, in
    /// staged order: the early batch's where a piece copies the same tokens for the same leaf, a parse of the others
    /// now (on the GPU if there are enough). The nodes are what `append_parsed` of one `parse_fragments` over the staged
    /// range gives; returns their first index and the parse errors (relative to `st.lo`), for `Expander::link_bodies`.
    /// `room` (faulting in the arena's next pages) is joined before the nodes are appended.
    #[allow(clippy::too_many_arguments)]
    pub fn parse_staged(
        self,
        ex: &mut Expander,
        syn: &mut Syn,
        gpu: Gpu,
        st: &StagedBodies,
        copies: &[(u32, Option<(u32, u32)>)],
        room: Option<crate::adapt::Room>,
        deferred: Option<crate::deferred::Deferred>,
    ) -> Result<(usize, Vec<SynError>, EarlyStats), String> {
        let n = st.order.len();
        let end = |i: usize| if i + 1 < n { st.starts[i + 1] } else { st.hi as u32 };
        // Which piece comes from where: `(0, early piece)`, `(1, late piece on the GPU)`, `(2, late piece on the CPU)` or
        // `(3, piece of the deferred bodies' batch)`.
        let mut src: Vec<(usize, usize)> = Vec::with_capacity(n);
        let mut late = vec![];
        // The batch's leaves and the staged ones both come in arena order: a cursor finds them, a search the others.
        let ep = &self.pieces;
        let mut cur = 0;
        // The deferred bodies' batch holds pieces in staged order: a cursor.
        let mut dcur = 0;
        for (i, &(leaf, copy)) in copies.iter().enumerate() {
            while cur < ep.len() && ep[cur].0 < leaf {
                cur += 1;
            }
            let hit = if cur < ep.len() && ep[cur].0 == leaf {
                Some(cur)
            } else {
                ep.binary_search_by_key(&leaf, |p| p.0).ok()
            };
            if let Some((_, p, range)) = hit.map(|h| ep[h])
                && copy == Some(range)
                && st.order[i] == leaf
            {
                src.push((0, p as usize));
                continue;
            }
            if let Some(dfr) = deferred.as_ref()
                && dcur < dfr.leaves.len()
                && dfr.leaves[dcur] == leaf
                && st.order[i] == leaf
            {
                dcur += 1;
                if dfr.same(ex, dcur - 1, st.starts[i] as usize, end(i) as usize) {
                    src.push((3, dcur - 1));
                    continue;
                }
            }
            src.push((1, late.len()));
            late.push(i);
        }
        let late_n: usize = late.iter().map(|&i| (end(i) - st.starts[i]) as usize).sum();
        // The CPU twin parses the longest late pieces while the GPU parses the others: the GPU parse is bound by the
        // depth of its longest units, which the CPU runs at native speed.
        let share = if dcur > 0 { CPU_SHARE_DEFERRED } else { CPU_SHARE };
        let to_cpu = cpu_share(&late, |i| (end(i) - st.starts[i]) as usize, late_n, share);
        let (mut on_gpu, mut on_cpu) = ((vec![], vec![]), (vec![], vec![]));
        for (k, &i) in late.iter().enumerate() {
            let (side, part) = if to_cpu[k] { (&mut on_cpu, 2) } else { (&mut on_gpu, 1) };
            src[i] = (part, side.0.len());
            side.0.push((st.starts[i], end(i)));
            side.1.push(st.entries[i]);
        }
        let t = std::time::Instant::now();
        let mut es =
            EarlyStats { start_ms: self.start_ms, reused: n - late.len(), late_tokens: late_n, ..Default::default() };
        let (toks, starts, gpu_n) = gather(ex, gpu.0, &on_gpu.0)?;
        let mut gpu_at = starts.clone();
        gpu_at.push(gpu_n as u32);
        let pending = if gpu_n > 0 {
            Some(gpu.1.begin_frags_in(gpu.0, toks, gpu_n, &starts, &on_gpu.1, None)?.ok_or("no late parse")?)
        } else {
            None
        };
        let (ctoks, cstarts, cpu_n) = gather(ex, gpu.0, &on_cpu.0)?;
        let mut cpu_at = cstarts.clone();
        cpu_at.push(cpu_n as u32);
        let span = concorde_cpu::trace::span("late pieces on the CPU twin");
        let late_cpu = if cpu_n > 0 {
            let (kind, flags, aux) =
                (&ctoks.kind.as_slice()[..cpu_n], &ctoks.flags.as_slice()[..cpu_n], &ctoks.aux.as_slice()[..cpu_n]);
            Some(syn.parse_cols(kind, flags, aux, &cstarts, &on_cpu.1, true)?)
        } else {
            None
        };
        es.late_cpu_ms = t.elapsed().as_secs_f64() * 1e3;
        drop(span);
        let span = concorde_cpu::trace::span("wait: late GPU pieces");
        es.late_cpu_tokens = cpu_n;
        let late_gpu = match pending {
            Some(p) => {
                let (res, fs) = p.finish(gpu.1, gpu.0)?;
                es.late_gpu_ms = fs.gpu_ms;
                Some(res)
            }
            None => None,
        };
        es.late_ms = t.elapsed().as_secs_f64() * 1e3;
        drop(span);
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("wait: early batch");
        let (early, fs) = self.pending.finish(gpu.1, gpu.0)?;
        drop(span);
        let span = concorde_cpu::trace::span("wait: deferred bodies' batch");
        let dparsed = match deferred {
            Some(d) => {
                let (r, _) = d.pending.finish(gpu.1, gpu.0)?;
                Some((r, d.at))
            }
            None => None,
        };
        drop(span);
        let _span = concorde_cpu::trace::span("assemble parsed pieces");
        es.wait_ms = t.elapsed().as_secs_f64() * 1e3;
        es.early_gpu_ms = fs.gpu_ms;
        let t = std::time::Instant::now();
        let lg = late_gpu.as_ref().map_or_else(|| Part::empty(&gpu_at), |r| Part::gpu(r, &gpu_at));
        let lc = late_cpu.as_ref().map_or_else(|| Part::empty(&cpu_at), |p| Part::cpu(p, &cpu_at));
        let no_at = [0u32];
        let ld = dparsed.as_ref().map_or_else(|| Part::empty(&no_at), |(r, at)| Part::gpu(r, at));
        let parts = [Part::gpu(&early, &self.at), lg, lc, ld];
        if let Some(r) = room {
            r.join();
        }
        let base = assemble(ex, st, &src, &parts);
        es.assemble_ms = t.elapsed().as_secs_f64() * 1e3;
        Ok((base, errors(st, &src, &parts), es))
    }
}

/// Which of the late pieces `late` (lengths `len`, `total` tokens in all) the CPU twin parses: the longest ones, up to
/// `share` percent of the tokens (`CONCORDE_LATE_CPU` overrides); none when the GPU would not be used.
fn cpu_share(late: &[usize], len: impl Fn(usize) -> usize, total: usize, share: usize) -> Vec<bool> {
    let pct = std::env::var("CONCORDE_LATE_CPU").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(share);
    if total < GPU_MIN_TOKENS {
        return vec![true; late.len()];
    }
    // Longest first, ties in list order: one key per piece, sorted as integers.
    let mut by_len: Vec<u64> =
        late.iter().enumerate().map(|(k, &i)| (!(len(i) as u32) as u64) << 32 | k as u64).collect();
    by_len.sort_unstable();
    let (mut out, mut taken) = (vec![false; late.len()], 0usize);
    for key in by_len {
        let (k, l) = ((key & 0xFFFF_FFFF) as usize, !(key >> 32) as u32 as usize);
        if (taken + l) * 100 > total * pct {
            break;
        }
        taken += l;
        out[k] = true;
    }
    out
}

/// Percent of the late tokens the CPU twin takes (the longest pieces).
const CPU_SHARE: usize = 30;

/// The same once the deferred bodies' batch took its pieces (`deferred.rs`): what is left is about 437k tokens of the
/// std graph's 758k, and the GPU's part is bound by its longest units, so the CPU takes more of them. Late parse (CPU
/// twin and the wait for the GPU) with the batch: 7.7 ms at 30%, 3.8 at 50, 4.3-4.6 at 70; without it 7.8-10.2 at 30,
/// 5.6-7.3 at 40, 6.6-6.8 at 50 (single runs, load 8-11, the user's GPU jobs running).
const CPU_SHARE_DEFERRED: usize = 50;

/// The tokens `ranges` of the expander's buffer one after another in GPU-visible columns (copied on the pool), where
/// each range starts there, and how many tokens there are.
fn gather(
    ex: &Expander,
    ctx: &concorde_gpu::MetalContext,
    ranges: &[(u32, u32)],
) -> Result<(FragTokens, Vec<u32>, usize), String> {
    let mut starts = Vec::with_capacity(ranges.len());
    let mut n = 0usize;
    for &(a, b) in ranges {
        starts.push(n as u32);
        n += (b - a) as usize;
    }
    let mut toks = FragTokens::alloc(ctx, n)?;
    let out = TokPtrs(
        toks.kind.as_mut_slice().as_mut_ptr(),
        toks.flags.as_mut_slice().as_mut_ptr(),
        toks.aux.as_mut_slice().as_mut_ptr(),
    );
    let t = &ex.toks;
    let next = std::sync::atomic::AtomicUsize::new(0);
    const BLOCK: usize = 512;
    let n_blocks = ranges.len().div_ceil(BLOCK);
    let work = |_id: usize| {
        loop {
            let blk = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if blk >= n_blocks {
                break;
            }
            for i in blk * BLOCK..((blk + 1) * BLOCK).min(ranges.len()) {
                let (a, b) = (ranges[i].0 as usize, ranges[i].1 as usize);
                let d = starts[i] as usize;
                // SAFETY: range `i` owns `d..d + (b - a)` of the columns, which hold `n` tokens.
                unsafe { out.copy(t, a, b, d) };
            }
        }
    };
    if n_blocks > 1 && ex.pool.threads() > 1 {
        ex.pool.run(&work);
    } else {
        work(0);
    }
    Ok((toks, starts, n))
}

/// The three columns of `FragTokens` as raw pointers, written by several threads at disjoint indices.
struct TokPtrs(*mut u8, *mut u8, *mut u32);

// SAFETY: the threads write disjoint indices (see `gather`).
unsafe impl Sync for TokPtrs {}

impl TokPtrs {
    /// Copies tokens `a..b` of `t` to index `d`.
    ///
    /// # Safety
    /// `d..d + (b - a)` is in bounds and written by this thread only.
    unsafe fn copy(&self, t: &concorde_expand::tok::Toks, a: usize, b: usize, d: usize) {
        unsafe {
            std::ptr::copy_nonoverlapping(t.kind[a..b].as_ptr(), self.0.add(d), b - a);
            std::ptr::copy_nonoverlapping(t.flags[a..b].as_ptr(), self.1.add(d), b - a);
            std::ptr::copy_nonoverlapping(t.aux[a..b].as_ptr(), self.2.add(d), b - a);
        }
    }
}

/// What the first round did with the early batch.
#[derive(Clone, Debug, Default)]
pub struct EarlyStats {
    /// Wall ms of `Early::start` (before the items expand); pieces taken from the early batch, tokens parsed in the
    /// round, and wall ms of that parse, of waiting for the early batch and of putting the two together; GPU ms of both
    /// parses.
    pub start_ms: f64,
    pub reused: usize,
    pub late_tokens: usize,
    /// Late tokens the CPU twin parsed beside the GPU, and wall ms until it was done.
    pub late_cpu_tokens: usize,
    pub late_cpu_ms: f64,
    pub late_ms: f64,
    pub wait_ms: f64,
    pub assemble_ms: f64,
    pub early_gpu_ms: f64,
    pub late_gpu_ms: f64,
}

/// The nodes and errors of one parse, where they are (the GPU result's shared memory, or vectors), with the first token
/// of each of its pieces (and the end).
struct Part<'a> {
    cols: [&'a [u32]; 6],
    errors: Vec<(usize, u32, &'a str)>,
    at: &'a [u32],
}

impl<'a> Part<'a> {
    fn gpu(r: &'a concorde_syntax::parse::ParseResult, at: &'a [u32]) -> Part<'a> {
        let (a, n) = (&r.ast, r.ast.n_nodes);
        let cols = [
            &a.head.as_slice()[..n],
            &a.parent.as_slice()[..n],
            &a.size.as_slice()[..n],
            &a.tok_lo.as_slice()[..n],
            &a.tok_hi.as_slice()[..n],
            &a.payload.as_slice()[..n],
        ];
        let errors = r.errors.iter().map(|e| (e.file, e.token, e.message.as_str())).collect();
        Part { cols, errors, at }
    }

    fn cpu(p: &'a Parsed, at: &'a [u32]) -> Part<'a> {
        let a = &p.arena;
        let cols = [&a.head[..], &a.parent[..], &a.size[..], &a.tok_lo[..], &a.tok_hi[..], &a.payload[..]];
        let errors = p.errors.iter().map(|e| (e.file, e.token, e.message.as_str())).collect();
        Part { cols, errors, at }
    }

    fn empty(at: &'a [u32]) -> Part<'a> {
        Part { cols: [&[]; 6], errors: vec![], at }
    }

    /// The node range of each piece: from its first root (a node without parent; a root's piece is the last one
    /// starting at or before its first token) to the next piece's first root. The roots are found on `pool` (a scan of
    /// every node: 1.5 ms on one thread for the std graph's bodies).
    fn blocks(&self, pool: &concorde_cpu::Pool) -> Vec<(u32, u32)> {
        let (parent, tok_lo) = (self.cols[1], self.cols[3]);
        let pieces = self.at.len() - 1;
        let n = parent.len();
        let piece_of = |i: usize| self.at.partition_point(|&s| s <= tok_lo[i]).saturating_sub(1).min(pieces - 1);
        // Per range of nodes, the first root of each piece met in it (pieces come in node order).
        let ranges = n.div_ceil(BLOCKS_RANGE);
        let firsts: Vec<std::sync::Mutex<Vec<(usize, u32)>>> = (0..ranges).map(|_| Default::default()).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = |_id: usize| {
            loop {
                let r = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if r >= ranges {
                    break;
                }
                let mut out = vec![];
                let lo = r * BLOCKS_RANGE;
                for (i, _) in parent[lo..(lo + BLOCKS_RANGE).min(n)].iter().enumerate().filter(|x| *x.1 == NONE) {
                    let p = piece_of(lo + i);
                    if out.last().is_none_or(|&(q, _)| q != p) {
                        out.push((p, (lo + i) as u32));
                    }
                }
                *firsts[r].lock().unwrap() = out;
            }
        };
        if ranges > 1 && pool.threads() > 1 {
            pool.run(&work);
        } else {
            work(0);
        }
        let mut first = vec![u32::MAX; pieces];
        for f in firsts {
            for (p, i) in f.into_inner().unwrap() {
                if first[p] == u32::MAX {
                    first[p] = i;
                }
            }
        }
        // Each piece runs to the first root of the next piece that has one.
        let mut out = vec![(0, 0); pieces];
        let mut next = parent.len() as u32;
        for p in (0..pieces).rev() {
            if first[p] == u32::MAX {
                out[p] = (next, next);
            } else {
                out[p] = (first[p], next);
                next = first[p];
            }
        }
        out
    }
}

/// Nodes per unit of work of `Part::blocks`.
const BLOCKS_RANGE: usize = 1 << 16;

/// Appends the staged pieces' nodes to the arena in staged order (`src[i]`: which part and which of its pieces), with
/// token indices moved to the staged range and parents to the new positions; returns the first new index.
fn assemble(ex: &mut Expander, st: &StagedBodies, src: &[(usize, usize)], parts: &[Part]) -> usize {
    let span = concorde_cpu::trace::span("assemble: blocks");
    let blk: Vec<Vec<(u32, u32)>> = parts.iter().map(|p| p.blocks(ex.pool)).collect();
    drop(span);
    let span = concorde_cpu::trace::span("assemble: reserve");
    // Where each piece's nodes go.
    let mut dst = Vec::with_capacity(src.len());
    let mut total = 0usize;
    for &(w, p) in src {
        dst.push(total);
        total += (blk[w][p].1 - blk[w][p].0) as usize;
    }
    let base = ex.arena.len();
    let a = &mut ex.arena;
    let cols = [&mut a.head, &mut a.parent, &mut a.size, &mut a.tok_lo, &mut a.tok_hi, &mut a.payload];
    let mut ptrs = [std::ptr::null_mut(); 6];
    for (c, v) in cols.into_iter().enumerate() {
        v.reserve(total);
        // SAFETY: `total` elements of spare capacity were just reserved past `base`.
        ptrs[c] = unsafe { v.as_mut_ptr().add(base) };
    }
    drop(span);
    let _span = concorde_cpu::trace::span("assemble: write");
    let out = SendCols(ptrs);
    let next = std::sync::atomic::AtomicUsize::new(0);
    const BLOCK: usize = 256;
    let n_blocks = src.len().div_ceil(BLOCK);
    let work = |_id: usize| {
        loop {
            let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if b >= n_blocks {
                break;
            }
            for i in b * BLOCK..((b + 1) * BLOCK).min(src.len()) {
                let (w, p) = src[i];
                let [head, parent, size, tok_lo, tok_hi, payload] = parts[w].cols;
                let (n0, n1) = blk[w][p];
                // Tokens to global indices, parents to arena indices.
                let dt = st.starts[i].wrapping_sub(parts[w].at[p]);
                let dn = ((base + dst[i]) as u32).wrapping_sub(n0);
                for j in n0 as usize..n1 as usize {
                    let d = dst[i] + (j - n0 as usize);
                    let (h, pl) = (head[j], payload[j]);
                    // SAFETY: piece `i` owns `dst[i]..dst[i] + (n1 - n0)` of the reserved range.
                    unsafe {
                        out.set(0, d, h);
                        out.set(1, d, if parent[j] == NONE { NONE } else { parent[j].wrapping_add(dn) });
                        out.set(2, d, size[j]);
                        out.set(3, d, tok_lo[j].wrapping_add(dt));
                        out.set(4, d, tok_hi[j].wrapping_add(dt));
                        out.set(5, d, if Arena::payload_is_token_of(h, pl) { pl.wrapping_add(dt) } else { pl });
                    }
                }
            }
        }
    };
    if n_blocks > 1 && ex.pool.threads() > 1 {
        ex.pool.run(&work);
    } else {
        work(0);
    }
    let a = &mut ex.arena;
    // SAFETY: every element of `base..base + total` was written above (the blocks tile the reserved range).
    unsafe {
        for v in [&mut a.head, &mut a.parent, &mut a.size, &mut a.tok_lo, &mut a.tok_hi, &mut a.payload] {
            v.set_len(base + total);
        }
    }
    base
}

/// The parse errors of the staged pieces, relative to `st.lo` and named by staged piece, sorted as one parse sorts
/// them.
fn errors(st: &StagedBodies, src: &[(usize, usize)], parts: &[Part]) -> Vec<SynError> {
    if parts.iter().all(|p| p.errors.is_empty()) {
        return vec![];
    }
    let mut back = vec![HashMap::new(); parts.len()];
    for (i, &(w, p)) in src.iter().enumerate() {
        back[w].insert(p, i);
    }
    let mut out = vec![];
    for (w, part) in parts.iter().enumerate() {
        for &(file, token, msg) in &part.errors {
            let Some(&i) = back[w].get(&file) else { continue };
            let dt = (st.starts[i] - st.lo as u32).wrapping_sub(part.at[file]);
            out.push(SynError { file: i, token: token.wrapping_add(dt), message: msg.to_string() });
        }
    }
    out.sort_by_key(|e| (e.file, e.token));
    out
}

/// Six arena columns as raw pointers, written by several threads at disjoint indices.
struct SendCols([*mut u32; 6]);

// SAFETY: the threads write disjoint indices (see `assemble`).
unsafe impl Sync for SendCols {}

impl SendCols {
    /// # Safety
    /// `i` is in bounds and written by this thread only.
    unsafe fn set(&self, col: usize, i: usize, v: u32) {
        unsafe { *self.0[col].add(i) = v }
    }
}
