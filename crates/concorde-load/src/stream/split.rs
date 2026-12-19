//! Big files on several workers. A file is the unit of work, so the load cannot end before its biggest file is done
//! by one worker: on the std graph that is core_arch's NEON intrinsics (2.7 MB, 562k tokens, about 10 ms of lexing
//! and parsing), which starts late, when its level is reached. A worker that takes a file of at least
//! `LoadOptions::split_bytes` hands pieces of it to the other workers (`fork_join`; workers take pieces before new
//! files) and does the first piece itself:
//!
//! - **Lexing** in chunks cut at line starts. Lexing is context-free from a unit boundary (a token, a whitespace
//!   run, a comment), so a chunk lexed on its own gives the file's own tokens if the chunk before it ended exactly
//!   where it starts; that is checked for every cut, and the file is lexed in one piece if a cut fell inside a
//!   comment or string. A chunk interns its names in a table of its own (offsets global, as in the worker's), which
//!   the owner takes into its table afterwards (`SymTab::absorb`), renaming the chunk's ids: the symbols and their
//!   first occurrences are what one lex of the file gives, so the numbering after the merge is too.
//! - **Parsing** in pieces cut before an outer attribute that follows a `}` at depth 0, i.e. at the start of an
//!   item. A piece is parsed like a file (the CPU parser's arena is pre-order, one item after another under the
//!   `FILE` root), and the pieces are stitched under the first piece's root: for valid input that is the arena of
//!   the whole file (`tests/stream.rs` and `tests/merge.rs` compare every column). A piece with a parse error makes
//!   the owner parse the whole file again, so diagnostics are the whole file's.

use super::Shared;
use super::worker::LoadWorker;
use crate::toks::NONE;
use concorde_cpu::idle_spin;
use concorde_lex::TokenKind;
use concorde_lex::cpu::stream::{LOCAL_TAG, SymTab, TokenOut, lex_chunk_into, lex_head_into};
use concorde_lex::sym::FIRST_DYNAMIC;
use concorde_syntax::cpu::{FileArena, FileParser, FileTokens, FileTrees};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Bytes per piece: three quarters of `LoadOptions::split_bytes` (a file just big enough is cut in two).
fn piece_bytes(split: usize) -> usize {
    (split * 3 / 4).max(1)
}

/// A piece of work for any worker, which may borrow for `'s` (from the worker that waits for it in `fork_join`).
pub type Help<'s> = Box<dyn FnOnce(&mut LoadWorker) + Send + 's>;
/// A queued piece of work (its borrows outlive it: `fork_join` waits for it).
type Task = Help<'static>;

/// Pieces of big files waiting for a worker.
#[derive(Default)]
pub struct Helpers {
    tasks: Mutex<Vec<Task>>,
    queued: AtomicUsize,
}

impl Helpers {
    /// Runs one waiting piece on `lw`; false if there is none.
    pub fn try_run(&self, lw: &mut LoadWorker) -> bool {
        if self.queued.load(Ordering::Acquire) == 0 {
            return false;
        }
        let Some(t) = self.tasks.lock().unwrap().pop() else { return false };
        self.queued.fetch_sub(1, Ordering::AcqRel);
        t(lw);
        true
    }
}

/// Counts a task as done when it returns or unwinds.
struct Done(Arc<AtomicUsize>);

impl Drop for Done {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Waits until every task of a fork is done, running waiting pieces (of any file) meanwhile; also on unwinding.
struct Join<'a> {
    sh: &'a Shared<'a>,
    left: Arc<AtomicUsize>,
    lw: *mut LoadWorker,
}

impl Drop for Join<'_> {
    fn drop(&mut self) {
        let mut spins = 0u32;
        while self.left.load(Ordering::Acquire) != 0 {
            // SAFETY: the worker's state is this thread's; `fork_join` does not use it while the join runs.
            if !self.sh.helpers.try_run(unsafe { &mut *self.lw }) {
                idle_spin(&mut spins);
            }
        }
    }
}

/// Queues `tasks` for any worker, runs `own` here, and returns once every task has run (helping with waiting
/// pieces meanwhile). The tasks may borrow from the caller: nothing they borrow ends before they are done.
pub fn fork_join<'s, R>(
    sh: &'s Shared<'s>,
    lw: &mut LoadWorker,
    tasks: Vec<Help<'s>>,
    own: impl FnOnce(&mut LoadWorker) -> R,
) -> R {
    let left = Arc::new(AtomicUsize::new(tasks.len()));
    let n = tasks.len();
    {
        let mut q = sh.helpers.tasks.lock().unwrap();
        for t in tasks {
            let done = Done(left.clone());
            let wrapped: Help<'s> = Box::new(move |lw| {
                let _done = done;
                t(lw)
            });
            // SAFETY: the `Join` below waits until every queued task has run (or unwound) before this function
            // returns or unwinds, so nothing borrowed for `'s` is used after it ends.
            q.push(unsafe { std::mem::transmute::<Help<'s>, Task>(wrapped) });
        }
        sh.helpers.queued.fetch_add(n, Ordering::Release);
    }
    let lw: *mut LoadWorker = lw;
    let join = Join { sh, left, lw };
    // SAFETY: `lw` is this worker's state; the join uses it only after `own` is done with it.
    let r = own(unsafe { &mut *lw });
    drop(join);
    r
}

/// `[a, c_1, .., fe]`: chunk starts at line starts (a line whose first byte is not whitespace), about `piece_bytes`
/// apart, at most one per worker; `None` if the file is too small to split or no cut was found.
pub fn chunk_cuts(src: &[u8], a: usize, fe: usize, threads: usize, split: usize) -> Option<Vec<usize>> {
    let size = fe - a;
    if split == 0 || size < split || threads < 2 {
        return None;
    }
    let k = size.div_ceil(piece_bytes(split)).min(threads).max(2);
    let mut cuts = vec![a];
    for i in 1..k {
        let mut p = (a + size * i / k).max(*cuts.last().unwrap() + 1);
        while p < fe && !(src[p - 1] == b'\n' && !matches!(src[p], b' ' | b'\t' | b'\r' | b'\n')) {
            p += 1;
        }
        if p < fe {
            cuts.push(p);
        }
    }
    cuts.push(fe);
    (cuts.len() > 2).then_some(cuts)
}

/// One chunk's result: tokens were written directly into the owner's `TokenOut` at `base..base + n`.
struct Chunk {
    base: usize,
    n: usize,
    end: usize,
    tab: SymTab,
}

#[derive(Clone, Copy)]
struct OutPtrs {
    kind: *mut u8,
    flags: *mut u8,
    lo: *mut u32,
    hi: *mut u32,
    aux: *mut u32,
}

// SAFETY: `lex_split` hands each chunk a strictly disjoint `[cuts[i] - cuts[0] .. cuts[i+1] - cuts[0]]` slice of the
// owner's `TokenOut` buffer, and joins all workers before reading or compacting it.
unsafe impl Send for OutPtrs {}
unsafe impl Sync for OutPtrs {}

/// Lexes the file `src[cuts[0]..fe]` in the chunks `cuts` into `out` (room for one token per byte), the first chunk
/// here with the worker's table, the others on any worker directly into disjoint slices of `out`. Returns the token
/// count, or `None` if a cut was not a unit boundary (then the caller lexes the file in one piece, overwriting `out`).
pub fn lex_split(sh: &Shared, lw: &mut LoadWorker, cuts: &[usize], out: &mut TokenOut) -> Option<usize> {
    let (src, start, fe, k) = (sh.src_all(), cuts[0], *cuts.last().unwrap(), cuts.len() - 1);
    let ptrs = OutPtrs { kind: out.kind, flags: out.flags, lo: out.lo, hi: out.hi, aux: out.aux };
    let slots: Vec<Mutex<Option<Chunk>>> = (1..k).map(|_| Mutex::new(None)).collect();
    let tasks = (1..k)
        .map(|i| {
            let (lo, hi, slot) = (cuts[i], cuts[i + 1], &slots[i - 1]);
            let base = lo - start;
            Box::new(move |lw: &mut LoadWorker| {
                let ptrs = ptrs;
                let w = &mut lw.chunk_lex;
                w.tab.init_reserved_for(&sh.reserved, 2048);
                // SAFETY: `lex_chunk_into` emits at most 1 token per starting byte in `lo..hi`, so `n <= hi - lo`,
                // staying strictly inside this chunk's disjoint slice `[base .. base + (hi - lo)]` of `out`.
                let mut o = unsafe {
                    TokenOut {
                        kind: ptrs.kind.add(base),
                        flags: ptrs.flags.add(base),
                        lo: ptrs.lo.add(base),
                        hi: ptrs.hi.add(base),
                        aux: ptrs.aux.add(base),
                        n: 0,
                    }
                };
                let (n, end) = lex_chunk_into(w, src, lo, hi, fe, &mut o);
                let tab = std::mem::replace(&mut w.tab, SymTab::empty());
                *slot.lock().unwrap() = Some(Chunk { base, n, end, tab });
            }) as Help<'_>
        })
        .collect();
    let id = lw.id;
    let (n0, end0) = fork_join(sh, lw, tasks, |_| {
        // SAFETY: only this worker uses its lexer state until the barrier after the loop.
        let w = unsafe { sh.lexw[id].get() };
        lex_head_into(w, src, cuts[0], cuts[1], fe, out)
    });
    let chunks: Vec<Chunk> = slots.into_iter().map(|s| s.into_inner().unwrap()).collect::<Option<_>>()?;
    if end0 != cuts[1] || chunks.iter().zip(&cuts[2..]).any(|(c, &cut)| c.end != cut) {
        return None;
    }
    // SAFETY: all helper tasks have joined; only this worker accesses its `SymTab` and `out`.
    let tab = &mut unsafe { sh.lexw[id].get() }.tab;
    let first = FIRST_DYNAMIC;
    let mut n = n0;
    for c in chunks {
        let map = tab.absorb(src, &c.tab);
        let map_n = map.len().saturating_sub(first as usize) as u32;
        let (base, m) = (c.base, c.n);
        debug_assert!(n <= base);
        // SAFETY: `n <= base`, so forward copy (`ptr::copy` for potential overlap when `n + m > base`) is sound.
        unsafe {
            if n != base {
                std::ptr::copy(out.kind.add(base), out.kind.add(n), m);
                std::ptr::copy(out.flags.add(base), out.flags.add(n), m);
                std::ptr::copy(out.lo.add(base), out.lo.add(n), m);
                std::ptr::copy(out.hi.add(base), out.hi.add(n), m);
            }
            // Fused rename + compact of `aux` in one forward pass (safe because `n <= base`).
            let src_aux = out.aux.add(base);
            let dst_aux = out.aux.add(n);
            for j in 0..m {
                let a = *src_aux.add(j);
                let k = a.wrapping_sub(LOCAL_TAG + first);
                *dst_aux.add(j) = if k < map_n { LOCAL_TAG | *map.get_unchecked((first + k) as usize) } else { a };
            }
        }
        n += m;
    }
    out.n = n;
    Some(n)
}

/// The token arrays of a file, for the parse pieces.
#[derive(Clone, Copy)]
pub struct Toks<'a> {
    pub kind: &'a [u8],
    pub flags: &'a [u8],
    pub lo: &'a [u32],
    pub aux: &'a [u32],
    pub class: &'a [u8],
    pub tm: &'a [u32],
}

/// Token starts of parse pieces after the first: an item boundary (`#[`, `pub`, `fn`, `struct`, `enum`, `impl`,
/// `trait`, `const`, `static`, `type`, `mod`, `use`, `extern`, `unsafe`, `async`, `macro_rules`) right after a `}` or
/// `;` at depth 0, as many pieces as `chunk_cuts` would make of the file's `bytes`, of about equal token counts. Empty
/// if the file is too small or has no such place.
pub fn piece_cuts(t: &Toks, bytes: usize, threads: usize, split: usize) -> Vec<usize> {
    use concorde_lex::sym;
    let n = t.kind.len();
    if split == 0 || bytes < split || threads < 2 || n < 2 {
        return vec![];
    }
    let k = bytes.div_ceil(piece_bytes(split)).min(threads).max(2);
    let (punct, ident, close_brace, open_bracket) = (
        TokenKind::Punct as u8,
        TokenKind::Ident as u8,
        TokenKind::CloseBrace as u8,
        TokenKind::OpenBracket as u8,
    );
    let mut cuts = vec![];
    let mut next = n / k;
    let mut prev_end = false;
    let mut i = 0;
    while i < n && cuts.len() + 1 < k {
        let kd = t.kind[i];
        if i >= next && prev_end {
            let is_start = if kd == punct {
                t.aux[i] == b'#' as u32 && i + 1 < n && t.kind[i + 1] == open_bracket
            } else if kd == ident {
                matches!(
                    t.aux[i],
                    sym::KW_PUB
                        | sym::KW_FN
                        | sym::KW_STRUCT
                        | sym::KW_ENUM
                        | sym::KW_IMPL
                        | sym::KW_TRAIT
                        | sym::KW_CONST
                        | sym::KW_STATIC
                        | sym::KW_TYPE
                        | sym::KW_MOD
                        | sym::KW_USE
                        | sym::KW_EXTERN
                        | sym::KW_UNSAFE
                        | sym::KW_ASYNC
                        | sym::MACRO_RULES
                )
            } else {
                false
            };
            if is_start {
                cuts.push(i);
                next = i + n / k;
            }
        }
        // A delimited group is skipped (its contents are not at depth 0); `}` or `;` terminates a depth-0 item.
        let close = if t.tm[i] != NONE && t.tm[i] > i as u32 { t.tm[i] as usize } else { i };
        prev_end = t.kind[close] == close_brace || (t.kind[close] == punct && t.aux[close] == b';' as u32);
        i = close + 1;
    }
    cuts
}

/// Where a parse piece run by another worker leaves its arena (`None` until it ran).
type PieceSlot = Mutex<Option<Result<Option<Piece>, String>>>;

/// One parse piece's arena (file-local to the piece: tokens from 0).
struct Piece {
    head: Vec<u32>,
    parent: Vec<u32>,
    size: Vec<u32>,
    tok_lo: Vec<u32>,
    tok_hi: Vec<u32>,
    payload: Vec<u32>,
}

/// Parses tokens `a..b` of `t` as a file with `fp`; `None` on a parse error.
fn parse_piece(fp: &mut FileParser, tm_buf: &mut Vec<u32>, t: &Toks, a: usize, b: usize) -> Result<Option<Piece>, String> {
    let parser = super::parser()?;
    // Delimiter matches relative to the piece (it is balanced: it starts and ends at depth 0).
    let a32 = a as u32;
    tm_buf.clear();
    tm_buf.extend(t.tm[a..b].iter().map(|&v| if v == NONE { NONE } else { v - a32 }));
    let toks = FileTokens { kind: &t.kind[a..b], flags: &t.flags[a..b], lo: &t.lo[a..b], aux: &t.aux[a..b] };
    let trees = FileTrees { err: NONE, perfect: true };
    let parsed = fp.parse(parser, &toks, &t.class[a..b], tm_buf, &trees)?;
    if parsed.error.is_some() {
        return Ok(None);
    }
    let m = parsed.n_nodes;
    let mut p = Piece {
        head: vec![0; m],
        parent: vec![0; m],
        size: vec![0; m],
        tok_lo: vec![0; m],
        tok_hi: vec![0; m],
        payload: vec![0; m],
    };
    fp.write_arena(&mut FileArena {
        head: &mut p.head,
        parent: &mut p.parent,
        size: &mut p.size,
        tok_lo: &mut p.tok_lo,
        tok_hi: &mut p.tok_hi,
        payload: &mut p.payload,
    });
    Ok(Some(p))
}

/// Validated parse pieces ready to stitch directly into the file's `FileArena` (zero intermediate copy).
pub struct Stitched {
    pieces: Vec<Piece>,
    bounds: Vec<usize>,
    pub n_nodes: usize,
}

impl Stitched {
    /// Stitches all pieces directly into `arena` (pre-allocated to `self.n_nodes`).
    pub fn write_into(&self, arena: &mut FileArena<'_>, ptable: &[u8; 256]) {
        let mut out = 0usize;
        for (i, p) in self.pieces.iter().enumerate() {
            let skip = (i > 0) as usize;
            let cnt = p.head.len() - skip;
            let (tb, base) = (self.bounds[i] as u32, out as u32);
            arena.head[out..out + cnt].copy_from_slice(&p.head[skip..]);
            arena.size[out..out + cnt].copy_from_slice(&p.size[skip..]);
            let dst_parent = &mut arena.parent[out..out + cnt];
            let src_parent = &p.parent[skip..];
            if i == 0 {
                dst_parent.copy_from_slice(src_parent);
            } else {
                let shift = base - 1;
                for (d, &v) in dst_parent.iter_mut().zip(src_parent) {
                    *d = if v == NONE { NONE } else if v == 0 { 0 } else { v + shift };
                }
            }
            let dst_lo = &mut arena.tok_lo[out..out + cnt];
            let dst_hi = &mut arena.tok_hi[out..out + cnt];
            if tb == 0 {
                dst_lo.copy_from_slice(&p.tok_lo[skip..]);
                dst_hi.copy_from_slice(&p.tok_hi[skip..]);
                arena.payload[out..out + cnt].copy_from_slice(&p.payload[skip..]);
            } else {
                for (d, &v) in dst_lo.iter_mut().zip(&p.tok_lo[skip..]) {
                    *d = v + tb;
                }
                for (d, &v) in dst_hi.iter_mut().zip(&p.tok_hi[skip..]) {
                    *d = v + tb;
                }
                for ((d, &v), &h) in arena.payload[out..out + cnt]
                    .iter_mut()
                    .zip(&p.payload[skip..])
                    .zip(&p.head[skip..])
                {
                    *d = if v != NONE && crate::payload::class_of(ptable, h) == 2 { v + tb } else { v };
                }
            }
            out += cnt;
        }
        arena.size[0] = self.n_nodes as u32;
        arena.tok_hi[0] = *self.bounds.last().unwrap() as u32;
    }
}

/// Parses the file's tokens in the pieces starting at `0` and at `cuts` (the first here with `fp` after `before`,
/// the others on any worker, starting now) and validates them for direct stitching. `Ok(None)` if a piece
/// had a parse error or a root that is not a `FILE` node covering it (the caller parses the whole file).
#[allow(clippy::type_complexity)]
pub fn parse_split<B>(
    sh: &Shared,
    lw: &mut LoadWorker,
    fp: &mut FileParser,
    t: Toks,
    cuts: &[usize],
    before: impl FnOnce(&mut LoadWorker) -> B,
) -> (B, Result<Option<Stitched>, String>) {
    let n = t.kind.len();
    let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(n)).collect();
    let k = bounds.len() - 1;
    let slots: Vec<PieceSlot> = (1..k).map(|_| Mutex::new(None)).collect();
    let tasks = (1..k)
        .map(|i| {
            let (a, b, slot) = (bounds[i], bounds[i + 1], &slots[i - 1]);
            Box::new(move |lw: &mut LoadWorker| {
                let mut fp = match lw.task_fp.take() {
                    Some(fp) => fp,
                    None => match FileParser::new() {
                        Ok(fp) => fp,
                        Err(e) => {
                            *slot.lock().unwrap() = Some(Err(e));
                            return;
                        }
                    },
                };
                let r = parse_piece(&mut fp, &mut lw.task_tm, &t, a, b);
                lw.task_fp = Some(fp);
                *slot.lock().unwrap() = Some(r);
            }) as Help<'_>
        })
        .collect();
    let (b, first) = fork_join(sh, lw, tasks, |lw| {
        let b = before(lw);
        let r = parse_piece(fp, &mut lw.task_tm, &t, 0, bounds[1]);
        (b, r)
    });
    (b, validate_pieces(first, slots, bounds))
}

/// Validates all parse pieces (the first one's result and the others' slots) before direct stitching.
fn validate_pieces(
    first: Result<Option<Piece>, String>,
    slots: Vec<PieceSlot>,
    bounds: Vec<usize>,
) -> Result<Option<Stitched>, String> {
    let first = first?;
    let mut pieces = Vec::with_capacity(slots.len() + 1);
    pieces.push(first);
    for s in slots {
        pieces.push(s.into_inner().unwrap().ok_or("a parse piece did not run")??);
    }
    let Some(pieces) = pieces.into_iter().collect::<Option<Vec<Piece>>>() else { return Ok(None) };
    let file = concorde_syntax::ast::FILE as u32;
    // Every piece is one `FILE` root over its whole token range.
    for (i, p) in pieces.iter().enumerate() {
        let len = (bounds[i + 1] - bounds[i]) as u32;
        let ok = !p.head.is_empty()
            && p.head[0] & 0xFFFF == file
            && p.parent[0] == NONE
            && p.size[0] as usize == p.head.len()
            && p.tok_lo[0] == 0
            && p.tok_hi[0] == len;
        if !ok {
            return Ok(None);
        }
    }
    let n_nodes = 1 + pieces.iter().map(|p| p.head.len() - 1).sum::<usize>();
    Ok(Some(Stitched { pieces, bounds, n_nodes }))
}
