//! State shared by the threads of one lex, and each thread's private state.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize};

use super::merge::{MergeEnv, Part, RankEnt, SymEnt};
use super::out::Regions;
use super::symtab::SymTab;

/// A value only its owner thread touches while jobs run in parallel; others read it after a barrier.
pub struct Owned<T>(UnsafeCell<T>);

// SAFETY: access is partitioned by the phase structure of `run` (owner-only between barriers).
unsafe impl<T: Send> Sync for Owned<T> {}

impl<T> Owned<T> {
    pub fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }

    /// # Safety
    /// The caller must be the owner thread, or all owners must be waiting at a barrier.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get(&self) -> &mut T {
        unsafe { &mut *self.0.get() }
    }
}

/// A worker's private data: its symbol table, where its tokens went, and its share of the symbol merge.
pub struct Worker {
    pub tab: SymTab,
    /// `(first output index, tokens kept)` of every file this worker placed.
    pub placed: Vec<(u32, u32)>,
    /// This worker's dynamic symbols, bucketed by the worker that merges them (see `merge`).
    pub out: Vec<Vec<SymEnt>>,
    /// Global id of each local dynamic symbol (index = local id - `FIRST_DYNAMIC`), filled in by the mergers.
    pub map: Vec<u32>,
    /// This worker's share of the merge (the symbols whose hash falls in its partition).
    pub part: Part,
    pub files: usize,
    /// Trace marks (ms from the start of the lex): files done, symbols scattered, everything placed.
    pub marks: [f64; 3],
}

impl Default for Worker {
    fn default() -> Self {
        Self::new()
    }
}

impl Worker {
    pub fn new() -> Self {
        Self {
            tab: SymTab::empty(),
            placed: Vec::new(),
            out: Vec::new(),
            map: Vec::new(),
            part: Part::default(),
            files: 0,
            marks: [0.0; 3],
        }
    }
}

/// Everything the threads of one lex share.
pub struct Ctx<'a> {
    pub src: &'a [u8],
    pub file_start: &'a [u32],
    pub n_files: usize,
    /// Reads (or otherwise prepares) a file's bytes before it is lexed, if the caller wants that done on the pool.
    pub prepare: Option<&'a (dyn Fn(usize) + Sync)>,
    /// Threads `0..readers` first call `prepare` on every file, in lexing order, publishing each in `ready`; the
    /// others lex files as they become ready. Zero: the lexing thread calls `prepare` itself, right before lexing.
    pub readers: usize,
    pub ready: Vec<std::sync::atomic::AtomicBool>,
    pub next_read: AtomicUsize,
    /// The pool's panic flag, checked by the spin waits.
    pub poison: &'a std::sync::atomic::AtomicBool,
    /// Trace: nanoseconds from the start of the lex until the last file was read.
    pub read_done: AtomicU64,
    pub token_cap: usize,
    pub sym_cap: usize,
    pub out: &'a Regions,
    /// Per worker, its scratch arena (for small files).
    pub arenas: Vec<Scratch>,
    /// The scratch mapping of the big files, which have a slot each.
    pub big_base: *mut u8,
    /// Per file, the byte offset of its scratch slot in `big_base` (`usize::MAX`: not a big file).
    pub big_off: Vec<usize>,
    /// Tokens worth of each output array to fault in ahead of the lexing (0: none).
    pub prefault_tokens: usize,
    /// The order files are handed out in (large files first, then the rest in file order).
    pub order: Vec<u32>,
    pub next_file: AtomicUsize,
    /// Per file, the look-back state of `place.rs`.
    pub state: Vec<AtomicU64>,
    /// Per file, the index of its first token.
    pub starts: Vec<AtomicU32>,
    /// Start offset of the first token that does not fit (`u32::MAX`: none).
    pub cut_lo: AtomicU32,
    pub workers: Vec<Owned<Worker>>,
    /// The ranked symbols of all partitions, grouped by bucket of first occurrence (see `merge`).
    pub ranked: Owned<Vec<RankEnt>>,
    pub total_tokens: AtomicU64,
    pub t0: std::time::Instant,
    pub trace: bool,
}

// SAFETY: the output regions and scratch slots are written in disjoint ranges by the threads.
unsafe impl Sync for Ctx<'_> {}

impl Ctx<'_> {
    /// The inputs of the symbol merge steps.
    pub fn merge_env(&self) -> MergeEnv<'_> {
        MergeEnv {
            workers: &self.workers,
            src: self.src,
            n_src: self.file_start.last().copied().unwrap_or(0),
            sym_cap: self.sym_cap,
            sym_lo: self.sym_lo_ptr(),
            sym_hi: self.sym_hi_ptr(),
            ranked: &self.ranked,
        }
    }

    pub fn arena(&self, worker: usize) -> Scratch {
        self.arenas[worker]
    }

    /// The scratch slot of big file `f`, with room for its `len + 1` tokens.
    pub fn big_scratch(&self, f: usize, records: usize) -> Scratch {
        Scratch::at(unsafe { self.big_base.add(self.big_off[f]) }, records)
    }

    pub fn kind_ptr(&self) -> *mut u8 {
        self.out.kind.as_ptr()
    }

    pub fn flags_ptr(&self) -> *mut u8 {
        self.out.flags.as_ptr()
    }

    pub fn lo_ptr(&self) -> *mut u32 {
        self.out.lo.as_ptr().cast()
    }

    pub fn hi_ptr(&self) -> *mut u32 {
        self.out.hi.as_ptr().cast()
    }

    pub fn aux_ptr(&self) -> *mut u32 {
        self.out.aux.as_ptr().cast()
    }

    pub fn sym_lo_ptr(&self) -> *mut u32 {
        self.out.sym_lo.as_ptr().cast()
    }

    pub fn sym_hi_ptr(&self) -> *mut u32 {
        self.out.sym_hi.as_ptr().cast()
    }

    pub fn status_ptr(&self) -> *mut u32 {
        self.out.status_ptr()
    }

    pub fn n_tokens_ptr(&self) -> *mut u32 {
        self.out.n_tokens_ptr()
    }
}

/// A view of five token arrays (`kind`, `flags`, `lo`, `hi`, `aux`) of `records` entries in a worker scratch
/// mapping, where lexed tokens wait for placement. `records` is a multiple of 64.
#[derive(Clone, Copy)]
pub struct Scratch {
    base: *mut u8,
    pub records: usize,
}

/// Bytes of scratch per record: 1 + 1 + 4 + 4 + 4.
pub const RECORD_BYTES: usize = 14;

impl Scratch {
    /// A view at `base`, which must have room for `records` records.
    pub fn at(base: *mut u8, records: usize) -> Self {
        Self { base, records }
    }

    pub fn kind(&self) -> *mut u8 {
        self.base
    }

    pub fn flags(&self) -> *mut u8 {
        unsafe { self.base.add(self.records) }
    }

    pub fn lo(&self) -> *mut u32 {
        unsafe { self.base.add(self.records * 2).cast() }
    }

    pub fn hi(&self) -> *mut u32 {
        unsafe { self.base.add(self.records * 6).cast() }
    }

    pub fn aux(&self) -> *mut u32 {
        unsafe { self.base.add(self.records * 10).cast() }
    }
}
