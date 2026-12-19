//! A multithreaded CPU lexer whose output is byte-identical to the GPU lexer's.
//!
//! Why it exists: creating the Metal device takes 25-30 ms per process and the GPU can do nothing before it, while
//! every CPU core is idle (`docs/ARCHITECTURE.md`, "CPU exceptions"). During that window the CPU reads the files and
//! lexes them into page-aligned memory ([`CpuLexOutput`]), which can be wrapped as Metal buffers without a copy once
//! the device exists (`concorde_gpu::MetalContext::wrap_pages`). Everything after the lexer cannot tell which of the
//! two produced the tokens: same `kind`/`flags`/`lo`/`hi`/`aux` arrays, same symbol ids (pre-seeded ones fixed, the
//! rest by rank of first occurrence), same symbol table, same `n_tokens` and status words, same overflow behaviour.
//! `tests/cpu_vs_gpu.rs` enforces this on all of rust-src and on the fuzz corpus.
//!
//! Design.
//! - A file is the unit of work (the biggest file of core+alloc+std is 1.5% of the whole; one huge file would be
//!   lexed by one thread, at about 1 GB/s). Threads take files from a shared list, big ones first, and lex each with
//!   a port of the GPU's token automaton (`cls`, `token`, `number`, `scan`, `file`), with NEON for long runs:
//!   comments, string bodies, identifiers, whitespace (`simd`).
//! - Token positions are prefix sums of per-file token counts, resolved by decoupled look-back (`place`): a file's
//!   tokens go from the thread's small cache-hot scratch to their final place as soon as the earlier files have
//!   published their counts, so the output is written once and never staged in bulk.
//! - Symbols: every thread interns into a private table (`symtab`, ids local to the thread; ids of dynamic symbols
//!   carry a tag in the token until the end). The merge (`merge`) partitions the texts by hash among the threads,
//!   so each thread dedupes its partition alone keeping the smallest start offset of each text (offset order is
//!   token order), ranks the distinct symbols by that offset with a bucket histogram, and tells every thread its
//!   ids; then each thread rewrites its tokens. No shared hash table: sharing slots cost ~200 ns per symbol in
//!   cache-line transfers, partitioning costs about 30 ns.
//! - Memory (`region`, `out`): every output array is its own page-aligned anonymous mapping (first-touch page
//!   faults of different mappings do not contend; in one mapping 18 threads were 2.5x slower), partly faulted in
//!   ahead of the lexing by a few threads; scratch mappings are made once and kept; nothing is mapped or unmapped
//!   while the threads run, because that stalls all of them.
//! - Reading (`files`): `lex_paths` stats, then a few threads read files into the page-aligned source while the
//!   others lex what is ready.
//! - Threads are `concorde_cpu::Pool`'s (`pool`): started in a tree, run at utility priority (the device's own threads
//!   then lose ~0.6 ms instead of ~8 ms) and reused; the caller is one of them. Memory is `concorde_cpu::PageBuf`
//!   (`region`).
//! - [`stream`] has the per-file pieces (a worker's symbol table, lexing one file, the symbol merge steps) for
//!   callers that schedule files themselves: `concorde-load` lexes files as it finds them and merges the symbols once.
//!
//! Limits: waits are spins, so a thread that is descheduled for long (an oversubscribed machine) delays the
//! barriers of the merge, whose work is statically partitioned.

mod cls;
mod file;
mod files;
mod merge;
mod number;
mod out;
mod place;
mod pool;
mod region;
mod run;
mod scan;
mod shared;
mod simd;
pub mod stream;
mod symtab;
mod token;

pub use files::LoadedLex;
pub use out::{CpuLexOutput, LexTiming, Regions};
pub use pool::{Pool, lower_current_thread_priority};
pub use region::{PageRegion, SRC_PAD, SrcRegion, page_size, round_up_page};
pub(crate) use run::check_input;

use crate::lexer::LexLimits;

/// The CPU lexer: a thread pool plus the lexing entry points.
pub struct CpuLexer {
    pool: Pool,
    cache: run::Cache,
}

impl CpuLexer {
    /// A lexer using `threads` threads including the caller; 0 means one fewer than the cores (the Metal device is
    /// created on another thread, and with every core busy any other activity on the machine stalls the barriers:
    /// on 18 cores 17 threads had a p90 of 2.9 ms, 18 threads 3.6 to 4.6 ms). Starting the threads takes about
    /// 0.15 ms (they start in a tree and the call returns at once), so create it early, before the files are known.
    pub fn new(threads: usize) -> Self {
        Self::with_cache(threads, run::Cache::default())
    }

    /// Like [`CpuLexer::new`], with arenas of `arena_records` records per worker (the default is 2^19; a file that
    /// does not fit in what is left gets memory of its own, which is slower: for tests).
    pub fn with_arena_records(threads: usize, arena_records: usize) -> Self {
        Self::with_cache(threads, run::Cache::with_arena_records(arena_records))
    }

    fn with_cache(threads: usize, cache: run::Cache) -> Self {
        let n = if threads == 0 {
            let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
            if cores > 2 { cores - 1 } else { cores }
        } else {
            threads
        };
        // Map the scratch memory now: it costs nothing until touched, and mapping while other threads fault pages
        // stalls them.
        let _ = cache.prepare(n);
        Self { pool: Pool::new(n), cache }
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// The pool, for callers that want to run their own work on the same threads.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Lexes `src` (all files back to back) with the default limits for its size, like `Lexer::encode`. The
    /// output may have overflowed: check it with [`CpuLexOutput::check`], or use [`CpuLexer::lex_blocking`].
    pub fn lex(&self, src: &[u8], file_start: &[u32]) -> Result<CpuLexOutput, String> {
        let limits = LexLimits::for_source(file_start.last().copied().unwrap_or(0) as usize);
        self.lex_with(src, file_start, limits)
    }

    /// `lex` with explicit buffer limits.
    pub fn lex_with(&self, src: &[u8], file_start: &[u32], limits: LexLimits) -> Result<CpuLexOutput, String> {
        run::lex(&self.pool, &self.cache, src, file_start, limits, None)
    }

    /// Lexes and, if a limit overflowed, reruns with larger ones (like `Lexer::lex_blocking`). Fails only if
    /// growing the limits does not help.
    pub fn lex_blocking(&self, src: &[u8], file_start: &[u32]) -> Result<CpuLexOutput, String> {
        let limits = LexLimits::for_source(file_start.last().copied().unwrap_or(0) as usize);
        self.lex_blocking_with(src, file_start, limits)
    }

    /// Like [`CpuLexer::lex_blocking`], starting from caller-provided `limits` (e.g. denser token capacity for
    /// generated derive code so the first pass does not overflow and re-lex).
    pub fn lex_blocking_with(
        &self,
        src: &[u8],
        file_start: &[u32],
        mut limits: LexLimits,
    ) -> Result<CpuLexOutput, String> {
        loop {
            let out = self.lex_with(src, file_start, limits)?;
            match out.check() {
                Ok(()) => return Ok(out),
                Err(e) => {
                    let grown = limits.grown(out.token_overflow(), out.symbol_overflow());
                    if grown == limits {
                        return Err(e);
                    }
                    limits = grown;
                }
            }
        }
    }

    /// Lexes on an existing caller-owned [`Pool`] (zero thread spawns, inherits the pool's QoS and core count),
    /// reusing a lightweight process-wide scratch cache. Retries with larger limits on overflow like `lex_blocking_with`.
    pub fn lex_blocking_on(
        pool: &Pool,
        src: &[u8],
        file_start: &[u32],
        mut limits: LexLimits,
    ) -> Result<CpuLexOutput, String> {
        static SHARED_CACHE: std::sync::OnceLock<run::Cache> = std::sync::OnceLock::new();
        let cache = SHARED_CACHE.get_or_init(|| run::Cache::with_arena_records(1 << 16));
        loop {
            let out = run::lex(pool, cache, src, file_start, limits, None)?;
            match out.check() {
                Ok(()) => return Ok(out),
                Err(e) => {
                    let grown = limits.grown(out.token_overflow(), out.symbol_overflow());
                    if grown == limits {
                        return Err(e);
                    }
                    limits = grown;
                }
            }
        }
    }

    /// Lexes a source held in a [`SrcRegion`]. If `prepare` is given it is called exactly once for every file,
    /// on a pool thread and before the file is lexed (possibly for several files at once), and is expected to
    /// fill the file's bytes in the region (see `lex_paths`): a few threads read ahead while the others lex.
    pub fn lex_region(
        &self,
        src: &SrcRegion,
        file_start: &[u32],
        limits: LexLimits,
        prepare: Option<&(dyn Fn(usize) + Sync)>,
    ) -> Result<CpuLexOutput, String> {
        // The region has `SRC_PAD` readable bytes after the source; lexing reads only inside files.
        let all = unsafe { std::slice::from_raw_parts(src.as_mut_ptr(), src.len()) };
        run::lex(&self.pool, &self.cache, all, file_start, limits, prepare)
    }
}
