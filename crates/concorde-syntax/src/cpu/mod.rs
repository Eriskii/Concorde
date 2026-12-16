//! CPU execution path of the syntax stage, for the device-boot window (`docs/ARCHITECTURE.md`, "CPU exceptions").
//!
//! Metal device creation takes ~25-30 ms per process and the GPU can do nothing before it, so all CPU cores can
//! lex and header-parse during that time. This module is the parser half: it takes the token contract buffers
//! (`concorde-lex` output, from the CPU or the GPU lexer) and produces, in page-aligned memory that can be wrapped as
//! Metal buffers without a copy, exactly what the GPU path produces: `class`, `tree_match`, `file_tok` and
//! `file_err` (as `tree::encode_token_trees`), the AST arena and the status words (as `parse::Parser::parse`), and
//! the body table (as `bodies::encode_body_table`). Later GPU stages cannot tell which path made them.
//!
//! It is not a second parser. The grammar is the same bytecode (`grammar::build()`), run by an interpreter
//! (`exec.rs`, with `look.rs`, `native.rs` and `split.rs`) that is a line-by-line port of `shaders/parse.metal` and
//! its includes; classification (`classify.rs`) and token trees (`trees.rs`) are ports of `shaders/tokens.metal`.
//! Only the scheduling differs: units run from a lock-free queue on a persistent spinning thread pool, with no
//! levels. Bodies are parsed on demand as on the GPU: [`CpuParser::parse_bodies`] runs the selected entries of the
//! body table through the same machine and appends to the record pool of the pass before, so the merged arena is the
//! GPU's `Parser::parse_bodies` result. A call relocates its records once, at its end: [`CpuParser::parse_deep`]
//! (the header pass and every body pass, what a fragment parse of macro output needs) and `parse_all_bodies` find
//! each pass's unparsed body leaves on the record pool and the per-token node counts (`phases::leaves`), not on a
//! relocated arena, and a pass or an arena too small to pay for waking the pool runs on the calling thread.
//!
//! [`FileParser`] is the same machine for one file on the calling thread, with state it reuses from file to file
//! (`file.rs`): `concorde-load` parses each file right after lexing it, while its tokens are in the worker's cache.
//!
//! Decomposition. Where units are cut can change the result for invalid input (see [`Cuts`]), so the default cuts
//! exactly where the GPU does and makes the queue cheap instead: spawned units are pushed in batches and claimed
//! in batches. [`CpuOptions::coarse`] cuts far less often and is identical for valid input.
//!
//! Usage, in the boot window: `Pool::new(n)` at process start, `CpuParser::new(&grammar::build()?)` on any thread,
//! `CpuParser::prefault` once the source size is known, then `CpuParser::parse` with the lexer's token buffers.
//!
//! Memory (`concorde_cpu::PageBuf`, the pool and the unit queue are the shared ones of `concorde_cpu`). First-touch page
//! faults are the one cost that does not scale with cores (0.6 us per 16 KiB page, one lock per mapping), so
//! `PageBuf` splits its mapping into 1 MiB pieces (parallel faults, still contiguous) and `prefault` can fault the
//! output in ahead of time. Nodes starting at each token are counted by the records as they
//! are created (one relaxed atomic add), and the scan turns the counts into arena positions.
//!
//! Unsafe code: the interpreter reads classes, delimiter partners and class sets through bare pointers; the
//! invariants that make that sound (units end inside the token array, set and table ids are checked when the
//! program is decoded) are stated at each use.

mod classify;
#[cfg(target_arch = "aarch64")]
mod classify_neon;
mod env;
pub(crate) mod errors;
pub use errors::NO_PROGRESS;
mod exec;
mod file;
mod look;
mod native;
mod pages;
mod parser;
mod phases;
mod program;
mod queue;
mod records;
mod reserve;
mod run;
mod split;
mod threads;
mod trees;

pub use crate::isa::{Look, Op};
pub use classify::Tokens;
pub use env::UnitResult;
pub use file::{FileArena, FileParse, FileParser, FileTokens, FileTrees};
pub use pages::{PageBuf, RawSlice, page_size, prefault};
pub use parser::{CpuParser, CpuSyntax};
pub use program::CpuProgram;
pub use threads::Pool;

use crate::parse::ParseLimits;

/// Page-aligned output of `class`/`tree_match` and friends (`tree::TokenTrees` on the GPU).
pub struct CpuTrees {
    pub n: usize,
    pub n_files: usize,
    /// Terminal class per token.
    pub class: PageBuf<u8>,
    /// Matching delimiter index for delimiter tokens, `NONE` otherwise.
    pub tree_match: PageBuf<u32>,
    /// `n_files + 1` entries: first token of each file, then `n`.
    pub file_tok: PageBuf<u32>,
    /// Per file: `NONE`, or the token index of the first delimiter error (bit 31 set: unbalanced file).
    pub file_err: PageBuf<u32>,
}

/// The pre-order arena (`parse::Ast`). Each buffer holds exactly `n_nodes` entries.
pub struct CpuAst {
    pub n_nodes: usize,
    pub head: PageBuf<u32>,
    pub parent: PageBuf<u32>,
    pub size: PageBuf<u32>,
    pub tok_lo: PageBuf<u32>,
    pub tok_hi: PageBuf<u32>,
    pub payload: PageBuf<u32>,
    /// Pool record of each node (body units name their owner by record).
    pub rec: PageBuf<u32>,
}

/// The body table (`bodies::BodyTable`): `count` entries of `nodes` and `units` are valid. A unit is
/// `[tok_lo, tok_hi, owner record, entry]`; the owner is a record of the CPU's own pool, so unlike the other fields
/// it is not comparable with the GPU's.
pub struct CpuBodies {
    pub count: usize,
    pub nodes: PageBuf<u32>,
    pub units: PageBuf<[u32; 4]>,
}

/// Arena index of the first node starting at each token: the exclusive scan of the per-token node counts (`n + 1`
/// entries, so `at(n)` is the number of nodes). A body pass adds its nodes to it.
pub struct CpuPositions {
    pub s: PageBuf<u32>,
    pub n: usize,
}

impl CpuPositions {
    #[inline]
    pub fn at(&self, t: usize) -> u32 {
        self.s.as_slice()[t]
    }
}

/// Every unit as run, files first (in file order), then the units `SPAWN` and `SPLITIF` queued, in queue order.
pub struct CpuUnits {
    rows: PageBuf<queue::Row>,
    len: usize,
}

impl CpuUnits {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, i: usize) -> UnitInfo {
        let r = self.rows.as_slice()[i];
        UnitInfo {
            desc: [r[0], r[1], r[2], r[3]],
            result: UnitResult { err_pos: r[4], err_code: r[5], steps: r[6], max_sp: r[7] },
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = UnitInfo> + '_ {
        (0..self.len).map(|i| self.get(i))
    }
}

/// One unit as run: its descriptor and the per-unit status words (`uq`, `uerr`, `ustat`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitInfo {
    pub desc: [u32; 4],
    pub result: UnitResult,
}

/// Wall time of each phase of one call, summed over its passes, in microseconds (marks of worker 0 at the barriers and
/// of the calling thread between jobs).
#[derive(Clone, Debug, Default)]
pub struct PhaseTimes {
    /// Allocating a pass's or the arena's buffers and planning its seeds (before its job starts), and assembling the
    /// result (after the last job).
    pub setup: f64,
    pub finish: f64,
    /// Waking the pool and classifying (a header pass).
    pub classify: f64,
    /// Delimiter matching and the interpreter, fused per file.
    pub parse: f64,
    pub fixup: f64,
    pub scan: f64,
    pub relocate: f64,
    /// Finding the body leaves, collecting errors and sorting leaves between passes.
    pub bodies: f64,
}

#[derive(Clone, Debug, Default)]
pub struct CpuStats {
    pub threads: usize,
    pub units: usize,
    pub n_nodes: usize,
    pub n_bodies: usize,
    /// Pool blocks handed out (`records::BLK` records each).
    pub pool_blocks: usize,
    /// Reruns after a capacity overflow (never expected with the default capacities).
    pub reruns: usize,
    /// The cut parameters the units were made with.
    pub cuts: (u32, u32, u32),
    /// Busy time of each worker in the parse phase (microseconds).
    pub worker_busy_us: Vec<f64>,
    /// Delimiter matching, summed over workers (microseconds of CPU time inside the parse phase).
    pub matching_us: f64,
    pub phase_us: PhaseTimes,
    /// Interpreter instructions per pc, when profiling was asked for (see `CpuOptions::profile`).
    pub pc_counts: Vec<u64>,
}

/// Where units are cut (the parameters of the interpreter's `SPAWN` and `SPLITIF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cuts {
    /// The GPU's own (`ParseLimits::for_tokens`, `ParseLimits::for_bodies`): the result is byte-identical to the GPU's
    /// for every input, including the units that fail.
    Gpu,
    /// Explicit cuts. The arena equals the GPU's for syntactically valid input whatever the cuts; for invalid input
    /// it need not, because a cut can land inside an item that the grammar would otherwise swallow (an opaque
    /// initializer missing its `;`), and then the GPU reports an error the uncut parse does not.
    Fixed { split_min: u32, split_big: u32, chunk: u32 },
}

/// How to cut and run the parse.
#[derive(Clone, Debug)]
pub struct CpuOptions {
    pub cuts: Cuts,
    /// Words of explicit stack per unit. The GPU grows its stack 4x per retry from 128 words while below 8192, so
    /// its final value is 8192; running with that directly gives the same result.
    pub stack_words: u32,
    /// The same for body passes: the GPU starts at 192 words, so its final value is 12288.
    pub body_stack_words: u32,
    /// Count executed instructions per pc into `CpuStats::pc_counts` (slower).
    pub profile: bool,
    /// Initial capacities `(node records, units)` instead of the estimates from the token count (for a body pass:
    /// the records beyond those of the pass before). A parse that outgrows them is rerun with larger capacities
    /// (`CpuStats::reruns`); tests use tiny values to exercise that.
    pub capacity: Option<(usize, usize)>,
    /// Entry point (`isa::ENTRY_*`) of each file of a header pass; missing entries are `ENTRY_FILE`. A driver parses
    /// macro output as an expression, pattern, type or statement list over its own token range this way, with no
    /// wrapper tokens (see "Fragment units" in `AST.md`).
    pub file_entry: Vec<u32>,
    /// Allocate and populate `CpuAst::rec` (pool record per node). True by default; callers that never follow up with
    /// `parse_bodies` or inspect `ast.rec` (e.g. `concorde-expand::Syn`) set this false to skip 1/7th of AST memory
    /// allocation, page faults, and relocation scatter writes.
    pub need_rec: bool,
    /// Collect body leaves and build `CpuSyntax::bodies` (`Table`) on non-deep `parse` / final arena build. True by
    /// default; callers that discover body leaves from their own arena (e.g. `concorde-expand::Syn`) set this false
    /// to skip the full record-pool leaf scan and body-table merge.
    pub need_bodies: bool,
}

impl CpuOptions {
    /// Exactly the GPU's decomposition (the default).
    pub fn exact() -> Self {
        CpuOptions {
            cuts: Cuts::Gpu,
            stack_words: 8192,
            body_stack_words: 12288,
            profile: false,
            capacity: None,
            file_entry: Vec::new(),
            need_rec: true,
            need_bodies: true,
        }
    }

    /// Entry point of file `f` of a header pass.
    pub fn entry_of(&self, f: usize) -> u32 {
        self.file_entry.get(f).copied().unwrap_or(crate::isa::ENTRY_FILE)
    }

    /// Coarse cuts: about 17x fewer units than the GPU's, for valid input an identical arena. See [`Cuts::Fixed`].
    pub fn coarse() -> Self {
        CpuOptions { cuts: Cuts::Fixed { split_min: 4096, split_big: 8192, chunk: 2048 }, ..Self::exact() }
    }

    /// The decomposition of explicit GPU limits.
    pub fn from_limits(l: &ParseLimits) -> Self {
        let cuts = Cuts::Fixed { split_min: l.split_min, split_big: l.split_big, chunk: l.chunk };
        CpuOptions { cuts, ..Self::exact() }
    }

    /// The cut parameters of a body pass over `sel_tokens` tokens in `k` units: `(split_min, split_big, chunk)`.
    pub fn resolve_bodies(&self, sel_tokens: usize, k: usize) -> (u32, u32, u32) {
        match self.cuts {
            Cuts::Gpu => {
                let l = ParseLimits::for_bodies(sel_tokens, k, 0);
                (l.split_min, l.split_big, l.chunk)
            }
            Cuts::Fixed { split_min, split_big, chunk } => (split_min, split_big, chunk),
        }
    }

    /// The cut parameters for `n_tokens` tokens in `n_files` files: `(split_min, split_big, chunk)`.
    pub fn resolve(&self, n_tokens: usize, n_files: usize) -> (u32, u32, u32) {
        match self.cuts {
            Cuts::Gpu => {
                let l = ParseLimits::for_tokens(n_tokens, n_files);
                (l.split_min, l.split_big, l.chunk)
            }
            Cuts::Fixed { split_min, split_big, chunk } => (split_min, split_big, chunk),
        }
    }
}

impl Default for CpuOptions {
    fn default() -> Self {
        Self::exact()
    }
}
