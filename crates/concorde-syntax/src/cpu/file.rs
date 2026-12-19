//! Header-parsing one file at a time, for callers that schedule files themselves (`concorde-load`'s streaming loader).
//!
//! [`CpuParser::parse`] runs a batch of files on a pool: classification, delimiter matching, the interpreter, the
//! position scan and the relocation each as a phase between barriers. A [`FileParser`] does the same for one file
//! on the calling thread with state of its own that it reuses from file to file (the record pool, the per-token node
//! counts, the interpreter stack), so a worker can parse a file right after lexing it, while the tokens are still in
//! its cache, and nothing is allocated per file. Token indices are file-local (`0..n`).
//!
//! The file runs as one unit (no spawned or split units: the cuts are `u32::MAX`), which gives the same arena as
//! any other cut for valid input and keeps the whole parse on one thread, so files are the unit of parallelism.
//! Its instruction budget is the per-token rate without the GPU's per-unit cap (`isa::unit_fuel_uncapped`).
//! The arena is the pre-order one of `AST.md`, local to the file; the caller relocates it into its global columns.

use super::classify::{Tokens, classify_range};
use super::env::Env;
use super::errors::unit_error_message;
use super::exec::run_unit;
use super::look::View;
use super::pages::RawSlice;
use super::parser::CpuParser;
use super::phases::{ArenaCols, relocate_block};
use super::queue::Queue;
use super::records::{Cursor, Records, Worker};
use super::trees::{Local, NONE, match_file};
use crate::isa::ENTRY_FILE;
use std::sync::atomic::{AtomicU32, Ordering};

/// Words of explicit stack per unit (what `CpuOptions::exact` uses).
const STACK_WORDS: u32 = 8192;
/// Initial record pool (1.3 MB, one mapping; a file that needs more reruns with double): records are 20 bytes.
const POOL_RECORDS: usize = 1 << 16;

/// The token contract buffers of one file (file-local; `file_start` is the file's byte range).
#[derive(Clone, Copy)]
pub struct FileTokens<'a> {
    pub kind: &'a [u8],
    pub flags: &'a [u8],
    pub lo: &'a [u32],
    pub aux: &'a [u32],
}

/// What delimiter matching found.
pub struct FileTrees {
    /// `NONE`, or the first token of a delimiter error (a mismatched pair, an unmatched close, an unclosed open).
    pub err: u32,
    /// Every delimiter matched inside the file.
    pub perfect: bool,
}

/// How a parse ended.
pub struct FileParse {
    /// Nodes of the arena (the sum of the per-token counts).
    pub n_nodes: usize,
    /// The interpreter's error, if the unit failed: token and message.
    pub error: Option<(u32, String)>,
}

/// The arena arrays of [`FileParser::write_arena`], each exactly `n_nodes` long.
pub struct FileArena<'a> {
    pub head: &'a mut [u32],
    pub parent: &'a mut [u32],
    pub size: &'a mut [u32],
    pub tok_lo: &'a mut [u32],
    pub tok_hi: &'a mut [u32],
    pub payload: &'a mut [u32],
}

/// A worker's reusable parser state.
pub struct FileParser {
    w: Worker,
    recs: Records,
    queue: Queue,
    counts: Vec<AtomicU32>,
    s: Vec<u32>,
    class: Vec<u8>,
    tm: Vec<u32>,
    n_nodes: usize,
}

impl FileParser {
    pub fn new() -> Result<FileParser, String> {
        Ok(FileParser {
            w: Worker::new(STACK_WORDS as usize),
            recs: Records::new(POOL_RECORDS, 0)?,
            queue: Queue::new(8, 1, 1)?,
            counts: Vec::new(),
            s: Vec::new(),
            class: Vec::new(),
            tm: Vec::new(),
            n_nodes: 0,
        })
    }

    /// Classifies the tokens into `class` and matches their delimiters into `tm` (both `n` long, file-local).
    pub fn trees(&mut self, t: &FileTokens, class: &mut [u8], tm: &mut [u32]) -> FileTrees {
        let n = t.kind.len();
        assert!(class.len() == n && tm.len() == n && t.flags.len() == n && t.aux.len() == n && t.lo.len() == n);
        let span = [0u32, 0];
        let toks = Tokens { kind: t.kind, flags: t.flags, lo: t.lo, aux: t.aux, file_start: &span };
        classify_range(&toks, 0, n, class);
        // SAFETY: `AtomicU32` has the layout of `u32`; this thread is the only one using `tm`.
        let tm_atomic = unsafe { std::slice::from_raw_parts(tm.as_mut_ptr().cast::<AtomicU32>(), n) };
        let local: Local = match_file(class, 0, n, tm_atomic, &mut self.w.match_stack);
        let err = local
            .bad
            .min(local.closes.first().copied().unwrap_or(NONE))
            .min(local.opens.first().copied().unwrap_or(NONE));
        FileTrees { err, perfect: local.perfect() }
    }

    /// Runs the grammar over the file (`class` and `tm` from [`FileParser::trees`]). A file with delimiter errors
    /// runs as an empty unit, like in the batch parser. Leaves the records for [`FileParser::write_arena`].
    pub fn parse(
        &mut self,
        parser: &CpuParser,
        t: &FileTokens,
        class: &[u8],
        tm: &[u32],
        trees: &FileTrees,
    ) -> Result<FileParse, String> {
        let n = t.kind.len();
        let prog = parser.program();
        // SAFETY: as in `trees`.
        let tm_atomic = unsafe { std::slice::from_raw_parts(tm.as_ptr().cast::<AtomicU32>(), n) };
        loop {
            if self.counts.len() < n + 1 {
                self.counts.resize_with((n + 1).next_power_of_two().max(1024), || AtomicU32::new(0));
            }
            // SAFETY: `AtomicU32` has identical layout to `u32` and `&mut self` has exclusive access (`memset`).
            unsafe {
                std::slice::from_raw_parts_mut(self.counts.as_mut_ptr().cast::<u32>(), n + 1).fill(0);
            }
            self.recs.reset();
            self.w.cur = Cursor::default();
            let env = Env {
                v: View::new(class, tm_atomic, t.flags, prog),
                prog,
                aux: t.aux,
                counts: &self.counts[..n + 1],
                recs: &self.recs,
                queue: &self.queue,
                split_min: u32::MAX,
                split_big: u32::MAX,
                chunk: u32::MAX,
                stack_cap: STACK_WORDS,
                uncapped_fuel: true,
            };
            let end = if trees.perfect && trees.err == NONE { n as u32 } else { 0 };
            let r = run_unit::<false, true>(&env, &mut self.w, [0, end, NONE, ENTRY_FILE]);
            self.recs.close_cursor(self.w.cur);
            if self.recs.overflow.load(Ordering::Relaxed) {
                let cap = self.recs.capacity() * 2;
                self.recs = Records::new(cap, 0)?;
                continue;
            }
            // The positions: the exclusive scan of the counts.
            self.s.clear();
            self.s.reserve(n + 1);
            let mut acc = 0u32;
            for c in &self.counts[..n + 1] {
                self.s.push(acc);
                acc += c.load(Ordering::Relaxed);
            }
            self.n_nodes = acc as usize;
            let error =
                (r.err_pos != NONE).then(|| (r.err_pos, unit_error_message(parser.grammar(), r.err_code, STACK_WORDS)));
            return Ok(FileParse { n_nodes: self.n_nodes, error });
        }
    }

    /// Writes the pre-order arena of the last [`FileParser::parse`] (indices are file-local).
    pub fn write_arena(&self, out: &mut FileArena) {
        let n = self.n_nodes;
        assert!(
            [&out.head, &out.parent, &out.size, &out.tok_lo, &out.tok_hi, &out.payload].iter().all(|a| a.len() == n)
        );
        let raw = |a: &mut [u32]| RawSlice::new(a.as_mut_ptr(), n);
        let cols = ArenaCols {
            head: raw(out.head),
            parent: raw(out.parent),
            size: raw(out.size),
            tok_lo: raw(out.tok_lo),
            tok_hi: raw(out.tok_hi),
            payload: raw(out.payload),
            rec: None,
        };
        for b in 0..self.recs.blocks() {
            relocate_block(&self.recs, &self.s, &cols, n, b);
        }
    }

    /// Fast zero-`PageBuf` single-thread parser for small fragment/item batches (e.g. a single lazy body or tail
    /// macro round): reuses `self`'s allocations (`class`, `tm`, `counts`, `recs`, `s`) with zero `mmap`/`munmap`.
    /// Returns `Ok(Some(n_nodes))` on clean input (ready for [`FileParser::write_arena`]), or `Ok(None)` if any piece
    /// has a delimiter/syntax error so the caller can fall back to [`CpuParser`] for exact error formatting.
    #[allow(clippy::too_many_arguments)]
    pub fn parse_pieces(
        &mut self,
        parser: &CpuParser,
        kind: &[u8],
        flags: &[u8],
        aux: &[u32],
        starts: &[u32],
        entries: &[u32],
        deep: bool,
    ) -> Result<Option<usize>, String> {
        use super::records::BLK;
        use crate::ast::{CONST_ARG, FN_BODY};
        use crate::isa::ENTRY_BODY_BASE;
        let n = kind.len();
        let n_files = starts.len();
        if n == 0 || n_files == 0 {
            self.n_nodes = 0;
            return Ok(Some(0));
        }
        if self.class.len() < n {
            self.class.resize(n.next_power_of_two().max(1024), 0);
        }
        if self.tm.len() < n {
            self.tm.resize(n.next_power_of_two().max(1024), 0);
        }
        let span = [0u32, n as u32];
        let toks = Tokens { kind, flags, lo: &[], aux, file_start: &span };
        classify_range(&toks, 0, n, &mut self.class[..n]);
        // SAFETY: `AtomicU32` has identical layout to `u32` and `&mut self` has exclusive access.
        let tm_atomic = unsafe { std::slice::from_raw_parts(self.tm.as_mut_ptr().cast::<AtomicU32>(), n) };
        for f in 0..n_files {
            let a = starts[f] as usize;
            let b = if f + 1 < n_files { starts[f + 1] as usize } else { n };
            let local = match_file(&self.class[a..b], a, b, &tm_atomic[a..b], &mut self.w.match_stack);
            if !local.perfect() || local.bad != NONE {
                return Ok(None);
            }
        }
        let prog = parser.program();
        loop {
            if self.counts.len() < n + 1 {
                self.counts.resize_with((n + 1).next_power_of_two().max(1024), || AtomicU32::new(0));
            }
            // SAFETY: `AtomicU32` has identical layout to `u32` and `&mut self` has exclusive access.
            unsafe {
                std::slice::from_raw_parts_mut(self.counts.as_mut_ptr().cast::<u32>(), n + 1).fill(0);
            }
            self.recs.reset();
            self.w.cur = Cursor::default();
            // SAFETY: `tm` is finalized above and only read here.
            let tm_atomic = unsafe { std::slice::from_raw_parts(self.tm.as_ptr().cast::<AtomicU32>(), n) };
            let env = Env {
                v: View::new(&self.class[..n], tm_atomic, flags, prog),
                prog,
                aux,
                counts: &self.counts[..n + 1],
                recs: &self.recs,
                queue: &self.queue,
                split_min: u32::MAX,
                split_big: u32::MAX,
                chunk: u32::MAX,
                stack_cap: STACK_WORDS,
                uncapped_fuel: true,
            };
            let mut failed = false;
            for f in 0..n_files {
                let a = starts[f];
                let b = if f + 1 < n_files { starts[f + 1] } else { n as u32 };
                let entry = entries.get(f).copied().unwrap_or(ENTRY_FILE);
                let r = run_unit::<false, true>(&env, &mut self.w, [a, b, NONE, entry]);
                if r.err_pos != NONE {
                    failed = true;
                    break;
                }
            }
            self.recs.close_cursor(self.w.cur);
            if self.recs.overflow.load(Ordering::Relaxed) {
                let cap = self.recs.capacity() * 2;
                self.recs = Records::new(cap, 0)?;
                continue;
            }
            if failed {
                return Ok(None);
            }
            if deep {
                let mut first_block = 0u32;
                let mut overflow = false;
                for _ in 0..8 {
                    let b1 = self.recs.blocks();
                    let raw = self.recs.raw();
                    let counts_u32 =
                        unsafe { std::slice::from_raw_parts(self.counts.as_ptr().cast::<u32>(), n + 1) };
                    let mut leaves: Vec<(u64, [u32; 4])> = Vec::new();
                    for b in first_block..b1 {
                        let lo = b as usize * BLK as usize;
                        for r in lo..lo + self.recs.used(b) as usize {
                            // SAFETY: single thread; `r` is a valid record in `self.recs`.
                            let [h, mut pref, tok, thi, _] = unsafe { raw.get(r) };
                            let kd = h & 0xFFFF;
                            if !(FN_BODY as u32..=CONST_ARG as u32).contains(&kd) || thi < tok {
                                continue;
                            }
                            let mut j = 0u32;
                            while pref != NONE {
                                let par = unsafe { raw.get(pref as usize) };
                                if par[2] != tok {
                                    break;
                                }
                                j += 1;
                                pref = par[1];
                            }
                            let need = j + 1;
                            let mut sum = 0u32;
                            for &c in &counts_u32[tok as usize..thi as usize] {
                                sum += c;
                                if sum > need {
                                    break;
                                }
                            }
                            if sum == need {
                                let key = (tok as u64) << 32 | j as u64;
                                let entry = ENTRY_BODY_BASE + (kd - FN_BODY as u32);
                                leaves.push((key, [tok, thi, r as u32, entry]));
                            }
                        }
                    }
                    if leaves.is_empty() {
                        break;
                    }
                    leaves.sort_unstable_by_key(|x| x.0);
                    first_block = b1;
                    self.w.cur = Cursor::default();
                    for (_, unit) in leaves {
                        let r = run_unit::<false, true>(&env, &mut self.w, unit);
                        if r.err_pos != NONE {
                            failed = true;
                            break;
                        }
                    }
                    self.recs.close_cursor(self.w.cur);
                    if self.recs.overflow.load(Ordering::Relaxed) {
                        overflow = true;
                        break;
                    }
                    if failed {
                        return Ok(None);
                    }
                }
                if overflow {
                    let cap = self.recs.capacity() * 2;
                    self.recs = Records::new(cap, 0)?;
                    continue;
                }
            }
            self.s.clear();
            self.s.reserve(n + 1);
            let mut acc = 0u32;
            for c in &self.counts[..n + 1] {
                self.s.push(acc);
                acc += c.load(Ordering::Relaxed);
            }
            self.n_nodes = acc as usize;
            return Ok(Some(self.n_nodes));
        }
    }
}
