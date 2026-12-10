//! The bodies of the files the crates link before any macro expands, parsed on the GPU while the items expand.
//!
//! Right after `Expander::start`, every body leaf that is live and linked already (`bodies::unparsed_leaves`) is a
//! plain copy of tokens the loader read. Their tokens are gathered and parsed in one deep fragment batch, committed
//! at once (`Parser::begin_frags`) and waited for by the first body round, after item expansion. That round stages its
//! leaves exactly as before (same token buffer, same order); a piece that copies the same tokens for the same leaf
//! takes its nodes from the early batch, the others are parsed then, and the two outputs are put together piece by
//! piece into the arena that one parse of the whole staged range gives: a unit's nodes are contiguous, ordered by
//! token, and depend on its tokens and entry only. `CONCORDE_EARLY_PARSE=0` turns it off (same arena either way).

use crate::bodies::{GPU_MIN_TOKENS, Gpu, unparsed_leaves};
use concorde_expand::arena::{Arena, NONE, k};
use concorde_expand::driver::{Expander, StagedBodies};
use concorde_expand::parse::{ENTRY_BLOCK, ENTRY_EXPR, Parsed, SynError};
use concorde_expand::syntax_glue::Syn;
use concorde_syntax::frags::{FragTokens, PendingFrags};
use std::collections::HashMap;

/// The early batch: what it holds and the parse in flight.
pub struct Early {
    /// Leaf -> its piece in the batch, and the token range the piece copies.
    pieces: HashMap<u32, (u32, (u32, u32))>,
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
        let (mut ranges, mut entries, mut pieces) = (vec![], vec![], HashMap::new());
        for leaf in unparsed_leaves(ex, 0) {
            let Some(entry) = entry_of(ex, leaf) else { continue };
            let (a, b) = (ex.arena.tok_lo[leaf as usize], ex.arena.tok_hi[leaf as usize]);
            pieces.insert(leaf, (ranges.len() as u32, (a, b)));
            ranges.push((a, b));
            entries.push(entry);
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
    pub fn parse_staged(
        self,
        ex: &mut Expander,
        syn: &mut Syn,
        gpu: Gpu,
        st: &StagedBodies,
        copies: &[(u32, Option<(u32, u32)>)],
    ) -> Result<(usize, Vec<SynError>, EarlyStats), String> {
        let n = st.order.len();
        let end = |i: usize| if i + 1 < n { st.starts[i + 1] } else { st.hi as u32 };
        // Which piece comes from where: `(0, early piece)` or `(1, late piece)`.
        let mut src: Vec<(usize, usize)> = Vec::with_capacity(n);
        let (mut ranges, mut entries) = (vec![], vec![]);
        for (i, &(leaf, copy)) in copies.iter().enumerate() {
            match self.pieces.get(&leaf) {
                Some(&(p, range)) if copy == Some(range) && st.order[i] == leaf => src.push((0, p as usize)),
                _ => {
                    src.push((1, ranges.len()));
                    ranges.push((st.starts[i], end(i)));
                    entries.push(st.entries[i]);
                }
            }
        }
        let t = std::time::Instant::now();
        let (toks, starts, late_n) = gather(ex, gpu.0, &ranges)?;
        let mut es =
            EarlyStats { start_ms: self.start_ms, reused: n - ranges.len(), late_tokens: late_n, ..Default::default() };
        let mut late_at = starts.clone();
        late_at.push(late_n as u32);
        let (late_gpu, late_cpu) = if late_n >= GPU_MIN_TOKENS {
            let p = gpu.1.begin_frags_in(gpu.0, toks, late_n, &starts, &entries, None)?.ok_or("no late parse")?;
            let (res, fs) = p.finish(gpu.1, gpu.0)?;
            es.late_gpu_ms = fs.gpu_ms;
            (Some(res), None)
        } else if late_n == 0 {
            (None, None)
        } else {
            let (kind, flags, aux) =
                (&toks.kind.as_slice()[..late_n], &toks.flags.as_slice()[..late_n], &toks.aux.as_slice()[..late_n]);
            (None, Some(syn.parse_cols(kind, flags, aux, &starts, &entries, true)?))
        };
        es.late_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = std::time::Instant::now();
        let (early, fs) = self.pending.finish(gpu.1, gpu.0)?;
        es.wait_ms = t.elapsed().as_secs_f64() * 1e3;
        es.early_gpu_ms = fs.gpu_ms;
        let t = std::time::Instant::now();
        let none = Part::empty(&late_at);
        let late = match (&late_gpu, &late_cpu) {
            (Some(r), _) => Part::gpu(r, &late_at),
            (_, Some(p)) => Part::cpu(p, &late_at),
            _ => none,
        };
        let parts = [Part::gpu(&early, &self.at), late];
        let base = assemble(ex, st, &src, &parts);
        es.assemble_ms = t.elapsed().as_secs_f64() * 1e3;
        Ok((base, errors(st, &src, &parts), es))
    }
}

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
    /// starting at or before its first token) to the next piece's first root.
    fn blocks(&self) -> Vec<(u32, u32)> {
        let (parent, tok_lo) = (self.cols[1], self.cols[3]);
        let pieces = self.at.len() - 1;
        let mut first = vec![u32::MAX; pieces];
        for i in 0..parent.len() {
            if parent[i] == NONE {
                let p = self.at.partition_point(|&s| s <= tok_lo[i]).saturating_sub(1).min(pieces - 1);
                if first[p] == u32::MAX {
                    first[p] = i as u32;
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

/// Appends the staged pieces' nodes to the arena in staged order (`src[i]`: which part and which of its pieces), with
/// token indices moved to the staged range and parents to the new positions; returns the first new index.
fn assemble(ex: &mut Expander, st: &StagedBodies, src: &[(usize, usize)], parts: &[Part; 2]) -> usize {
    let blk = [parts[0].blocks(), parts[1].blocks()];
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
fn errors(st: &StagedBodies, src: &[(usize, usize)], parts: &[Part; 2]) -> Vec<SynError> {
    let mut back = [HashMap::new(), HashMap::new()];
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
