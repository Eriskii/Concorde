//! The streaming loader: the whole load as one job on one pool, with no barrier between levels.
//!
//! Every worker takes a file, reads it into its place in the source buffer, lexes it, matches its delimiters, walks
//! its items on tokens to find the files it declares (so the children can start at once), and parses it, all on the
//! worker's own memory while the file is hot in its cache; then it copies the file's columns to their place in the
//! global columns (as soon as the files before it have published their sizes, see `place`). A file is the unit of
//! work, so levels overlap and one pool does everything; the previous loader's barriers, per-level symbol merges
//! and second copy of every column are gone. Symbols are interned in per-worker tables for the whole run and merged
//! once at the end (`finish`), numbering them as one lex of all files in load order would.
//!
//! Discovery on tokens must agree with the header arena's (the level-by-level loader's source of truth): every file
//! is also walked on its arena after parsing and the two must match, and the `include!` sites found before parsing
//! must be the live ones. If they do not, the run is dropped and the load is redone level by level
//! (`StreamError::Mismatch`); on the std graph this never happens (tested).

mod analyze;
mod buf;
mod check;
mod clock;
mod file;
mod finish;
mod gpu_lex;
mod graph;
pub use gpu_lex::{gpu_lex_files_count, prewarm_gpu_lexer, warm_gpu_lexer};
mod place;
mod prefault;
mod queue;
mod split;
mod types;
mod worker;

use crate::driver::Loader;
use crate::known::{self, Known};
use crate::output::*;
use crate::pending::{PendKind, Pending};
use crate::toks::NONE;
use concorde_cpu::Pool;
use concorde_lex::cpu::stream::Worker as LexWorker;
use concorde_lex::cpu::stream::{Owned, RankEnt};
use concorde_syntax::cpu::CpuParser;
use graph::Graph;
use place::Chain;
use queue::JobQueue;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use types::{Child, Roots};

/// `CONCORDE_FRONT_TRACE=files`: one line per file with the end of each of its phases, printed after the load.
static FILE_LOG: AtomicBool = AtomicBool::new(false);
static FILE_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Files a load can hold (`LoadOptions::capacity` bounds bytes, tokens and nodes; this bounds the file table).
pub const MAX_FILES: usize = 1 << 15;

pub enum StreamError {
    /// Token discovery disagrees with the arena's: redo the load level by level.
    Mismatch(String),
    Fail(String),
}

impl From<String> for StreamError {
    fn from(s: String) -> Self {
        StreamError::Fail(s)
    }
}

/// What the workers share.
pub struct Shared<'a> {
    pub opts: &'a LoadOptions,
    pub sets: &'a [crate::cfgset::CfgSet],
    /// Each crate's edition (its tokens' `TokenFlags::WEAK`, `concorde_lex::mark_edition`).
    pub editions: Vec<u16>,
    pub src_ptr: *mut u8,
    pub src_cap: usize,
    pub cols: &'a Columns,
    pub pool: &'a Pool,
    pub graph: Mutex<Graph>,
    pub queue: JobQueue,
    pub tchain: Chain,
    pub nchain: Chain,
    pub lexw: Vec<Owned<LexWorker>>,
    pub load_w: Vec<Owned<worker::LoadWorker>>,
    pub ranked: Owned<Vec<RankEnt>>,
    pub known: Known,
    pub reserved: Vec<&'static str>,
    /// Symbols a worker's table is sized for (the std graph: about 18000 of its 28000).
    pub symbols_per_worker: usize,
    pub ptable: [u8; 256],
    pub abort: AtomicBool,
    pub finished: AtomicBool,
    pub error: Mutex<Option<StreamError>>,
    pub syms: &'a crate::symbols::SymTab,
    pub t0: Instant,
    pub tick0: clock::Tick,
    /// Set by worker 0 once the symbols are merged (the remap step follows).
    pub merged: AtomicBool,
    pub new_symbols: AtomicUsize,
    /// Pieces of big files for any worker (`split`).
    pub helpers: split::Helpers,
}

// SAFETY: the raw pointers are the source region (disjoint ranges are written by one worker each) and the worker
// states are owned by their worker between the barriers of the job.
unsafe impl Sync for Shared<'_> {}

impl Shared<'_> {
    /// What the load is waiting for, for a worker that gives up (see `worker::run`).
    pub fn stuck_report(&self, waiting_here: usize) -> String {
        let graph = match self.graph.try_lock() {
            Ok(g) => g.summary(),
            Err(_) => "graph locked".to_string(),
        };
        format!(
            "{}; {waiting_here} files of this worker wait for their place; finished: {}; graph: {graph}",
            self.queue.summary(),
            self.finished.load(Ordering::Relaxed)
        )
    }

    pub fn fail(&self, e: StreamError) {
        self.error.lock().unwrap().get_or_insert(e);
        self.abort.store(true, Ordering::Release);
    }

    /// The whole source buffer.
    pub fn src_all(&self) -> &[u8] {
        // SAFETY: the region lives as long as the job; workers write only the ranges of files they own, and read
        // only ranges that are final (their own file, or after the barrier).
        unsafe { std::slice::from_raw_parts(self.src_ptr, self.src_cap) }
    }
}

/// The CPU parser, built once per process (the grammar takes a few hundred microseconds).
pub fn parser() -> Result<&'static CpuParser<'static>, String> {
    static P: OnceLock<Result<CpuParser<'static>, String>> = OnceLock::new();
    P.get_or_init(|| {
        let program: &'static _ = Box::leak(Box::new(concorde_syntax::grammar::build()?));
        CpuParser::new(program)
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// Stats of the run: seconds of CPU time per phase, summed over the workers.
#[derive(Clone, Debug, Default)]
pub struct StreamStats {
    pub threads: usize,
    pub read_ms: f64,
    pub lex_ms: f64,
    pub trees_ms: f64,
    pub walk_ms: f64,
    pub kids_ms: f64,
    pub graph_ms: f64,
    pub parse_ms: f64,
    pub analyze_ms: f64,
    pub place_ms: f64,
    pub idle_ms: f64,
    pub merge_ms: f64,
    pub tables_ms: f64,
    /// Wall time from the start of the job to the end of the file loop, and of the whole job.
    pub files_done_ms: f64,
    pub job_ms: f64,
    /// Files placed at once / after waiting.
    pub placed_now: usize,
    pub placed_late: usize,
    /// Per level: when its first file started and when its last file was in place, ms from the start of the job.
    pub level_spans: Vec<(f64, f64)>,
}

/// Reusable streaming-loader worker state pooled on [`Loader`].
pub(crate) struct StreamWorkers {
    pub lexw: Vec<Owned<LexWorker>>,
    pub load_w: Vec<Owned<worker::LoadWorker>>,
}

impl StreamWorkers {
    pub(crate) fn new(threads: usize) -> Self {
        Self {
            lexw: (0..threads).map(|_| Owned::new(LexWorker::new())).collect(),
            load_w: (0..threads).map(|id| Owned::new(worker::LoadWorker::new(id))).collect(),
        }
    }

    pub(crate) fn matches_threads(&self, threads: usize) -> bool {
        self.lexw.len() == threads && self.load_w.len() == threads
    }

    /// Drops any transient per-file results held in `waiting` before parking in the pool.
    pub(crate) fn clear_transient(&mut self) {
        for lw in &mut self.load_w {
            // SAFETY: `&mut self` guarantees exclusive access outside any active load.
            unsafe { lw.get() }.clear_transient();
        }
    }

    /// Clears all per-run state while keeping mapped buffers and allocations warm.
    pub(crate) fn reset(&mut self) {
        for (id, (lx, lw)) in self.lexw.iter_mut().zip(self.load_w.iter_mut()).enumerate() {
            // SAFETY: `&mut self` guarantees exclusive access outside any active load.
            unsafe {
                let lx = lx.get();
                lx.placed.clear();
                lx.out.clear();
                lx.map.clear();
                lw.get().reset(id);
            }
        }
    }
}

/// Reads allowed at once.
fn io_permits(threads: usize) -> usize {
    threads.min(12)
}

enum RootStat {
    Ok(Child),
    Missing(String),
    Fatal(String),
}

fn stat_root(p: &Pending) -> RootStat {
    debug_assert!(p.kind == PendKind::Root);
    let (path, _rel) = p.cands[0].clone();
    match std::fs::metadata(&path) {
        Ok(m) if m.is_file() => match u32::try_from(m.len()) {
            Ok(size) => {
                let st = std::sync::Arc::new(FileState {
                    dir: crate::modpath::DirCtx::crate_root(&path),
                    path: Vec::new(),
                });
                RootStat::Ok(Child {
                    crate_id: p.crate_id,
                    kind: PendKind::Root,
                    module: p.module,
                    includer: NONE,
                    path,
                    st: Some(st),
                    size,
                    missing: None,
                })
            }
            Err(_) => RootStat::Fatal("files exceed 4 GiB".to_string()),
        },
        _ => RootStat::Missing(format!("{} not found", path.display())),
    }
}

fn resolve_roots(pool: &Pool, pending: Vec<Pending>) -> Result<Roots, String> {
    let mut children = Vec::with_capacity(pending.len());
    let mut missing = Vec::new();
    if pending.len() <= 32 || pool.threads() <= 1 {
        for p in &pending {
            match stat_root(p) {
                RootStat::Ok(c) => children.push(c),
                RootStat::Missing(m) => missing.push(m),
                RootStat::Fatal(e) => return Err(e),
            }
        }
    } else {
        let n = pending.len();
        let t = pool.threads().min(n);
        let slots: Vec<Owned<Option<RootStat>>> = (0..n).map(|_| Owned::new(None)).collect();
        pool.broadcast(&|id| {
            if id >= t {
                return;
            }
            let lo = n * id / t;
            let hi = n * (id + 1) / t;
            for i in lo..hi {
                let r = stat_root(&pending[i]);
                // SAFETY: each thread writes strictly disjoint `lo..hi` slots.
                unsafe { *slots[i].get() = Some(r) };
            }
        })?;
        for slot in slots {
            // SAFETY: `pool.broadcast` completed; `slot` is owned here.
            match unsafe { slot.get().take() }.expect("root stat") {
                RootStat::Ok(c) => children.push(c),
                RootStat::Missing(m) => missing.push(m),
                RootStat::Fatal(e) => return Err(e),
            }
        }
    }
    if missing.is_empty() {
        Ok(Roots { children })
    } else {
        Err(format!("{} file(s) not found: {}", missing.len(), missing.join("; ")))
    }
}

impl Loaded {
    /// Starts faulting in what a load of the std graph touches, on two threads, unless the load is small or the host
    /// has <= 8 GiB RAM (where pure demand paging keeps RSS lower).
    fn start_prefault(&self) -> Option<prefault::Prefault> {
        if !self.st.opts.std || concorde_cpu::is_low_memory() {
            return None;
        }
        // What the std graph (or core+alloc+compiler_builtins for `no_std_only`) needs: tokens, nodes, source bytes.
        let (tokens, nodes, src) =
            if self.st.opts.target.no_std_only { (2_200_000, 420_000, 15_000_000) } else { (3_850_000, 740_000, 26_000_000) };
        let c = &self.cols;
        // `(address, bytes)` of the first `elems` elements of a column, within its capacity.
        fn col<T: Copy>(c: &crate::columns::Col<T>, elems: usize) -> (usize, usize) {
            (c.as_ptr() as usize, elems.min(c.cap()) * std::mem::size_of::<T>())
        }
        let streams = vec![
            col(&c.lo, tokens),
            col(&c.hi, tokens),
            col(&c.aux, tokens),
            col(&c.tree_match, tokens),
            (self.src.as_mut_ptr() as usize, src.min(self.src.len())),
            col(&c.kind, tokens),
            col(&c.flags, tokens),
            col(&c.class, tokens),
            col(&c.strip, tokens),
            col(&c.head, nodes),
            col(&c.parent, nodes),
            col(&c.size, nodes),
            col(&c.tok_lo, nodes),
            col(&c.tok_hi, nodes),
            col(&c.payload, nodes),
            col(&c.mark, nodes),
        ];
        // SAFETY: the columns and the source buffer live in `self` beyond `load_stream`, which finishes (or, unwinding,
        // drops) the `Prefault` before it returns.
        Some(unsafe { prefault::Prefault::start(streams, 2) })
    }

    /// Loads the std graph and the user crate (`roots`, the files of level 0) with the streaming loader.
    pub(crate) fn load_stream(&mut self, lo: &Loader, roots: Vec<Pending>) -> Result<StreamStats, StreamError> {
        let t0 = Instant::now();
        let pool = lo.stream_pool();
        let threads = pool.threads();
        let roots = resolve_roots(pool, roots)?;
        let n_libs = self.st.opts.libs.len();
        let max_files = if n_libs > 32 { MAX_FILES * 4 } else { MAX_FILES };
        let symbols_per_worker = if n_libs > 32 {
            (20_000 + n_libs * 256).min(128_000)
        } else if self.st.opts.std {
            (48_000 / threads.max(1) + 4_000).clamp(6_000, 20_000)
        } else {
            1_000
        };
        let est_files = if self.st.opts.std { 1200 + n_libs * 8 } else { 32 + n_libs * 8 };
        let StreamWorkers { lexw, load_w } = lo.take_stream_workers(threads);
        let sh = Shared {
            opts: &self.st.opts,
            sets: &self.st.crate_cfg,
            editions: self.crates.iter().map(|c| c.edition).collect(),
            src_ptr: self.src.as_mut_ptr(),
            src_cap: self.src.len(),
            cols: &self.cols,
            pool,
            graph: Mutex::new(Graph::new(
                std::mem::take(&mut self.modules),
                roots,
                max_files,
                self.src.len(),
                self.st.opts.doc_includes,
                est_files,
            )),
            queue: JobQueue::new(io_permits(threads), 2 * threads),
            tchain: Chain::new(max_files),
            nchain: Chain::new(max_files),
            lexw,
            load_w,
            ranked: Owned::new(Vec::new()),
            known: Known::reserved(),
            reserved: known::reserved_names(),
            symbols_per_worker,
            ptable: crate::payload::table(),
            abort: AtomicBool::new(false),
            finished: AtomicBool::new(false),
            error: Mutex::new(None),
            syms: &self.syms,
            t0,
            tick0: clock::Tick::now(),
            merged: AtomicBool::new(false),
            new_symbols: AtomicUsize::new(0),
            helpers: split::Helpers::default(),
        };
        // Assign level 0 (the roots) and queue them.
        {
            let mut g = sh.graph.lock().unwrap();
            let (jobs, garbage) = g.advance();
            if let Some(e) = g.error.take() {
                drop(g);
                drop(garbage);
                let Shared { lexw, load_w, .. } = sh;
                lo.return_stream_workers(StreamWorkers { lexw, load_w });
                return Err(StreamError::Fail(e));
            }
            sh.finished.store(g.done, Ordering::Release);
            drop(g);
            drop(garbage);
            sh.queue.push_all(jobs);
        }
        FILE_LOG.store(concorde_cpu::trace::front("files"), Ordering::Relaxed);
        let stats = Mutex::new(StreamStats { threads, ..Default::default() });
        let pre = self.start_prefault();
        let qos_before = if concorde_cpu::is_beside() {
            concorde_cpu::Qos::Utility.set_current()
        } else {
            concorde_cpu::Qos::UserInitiated.set_current()
        };
        let r = pool.broadcast(&|id| worker::run(&sh, id, &stats));
        if let Some(p) = pre {
            p.finish();
        }
        if let Some(q) = qos_before {
            q.set_current();
        }
        // On a worker panic (`r` is `Err`), drop `sh` inline without returning potentially dirty state to the pool.
        r.map_err(StreamError::Fail)?;
        if let Some(e) = sh.error.lock().unwrap().take() {
            let Shared { lexw, load_w, .. } = sh;
            lo.return_stream_workers(StreamWorkers { lexw, load_w });
            return Err(e);
        }
        let mut stats = stats.into_inner().unwrap();
        let t_tables = Instant::now();
        let new_symbols = sh.new_symbols.load(Ordering::Relaxed);
        let Shared { graph, lexw, mut load_w, .. } = sh;
        let graph = graph.into_inner().unwrap();
        let tables_res = finish::tables(self, graph, &lexw, &mut load_w, new_symbols);
        // Return the warm worker buffers to `Loader` (no detached reaper thread, no concurrent `munmap` contention).
        lo.return_stream_workers(StreamWorkers { lexw, load_w });
        stats.level_spans = tables_res?;
        stats.tables_ms = t_tables.elapsed().as_secs_f64() * 1e3;
        stats.job_ms = t0.elapsed().as_secs_f64() * 1e3;
        for l in FILE_LINES.lock().unwrap().drain(..) {
            eprintln!("{l}");
        }
        Ok(stats)
    }
}
