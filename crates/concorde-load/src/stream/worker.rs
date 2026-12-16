//! One worker's loop: read a file ahead, take a ready file (`file.rs` processes it), place what can be placed.

use super::buf::{Bump, FileBuf};
use super::clock::{Tick, ms};
use super::place::{self, Waiting};
use super::types::Job;
use super::{Shared, StreamError, StreamStats};
use crate::found::Branch;
use crate::toks::NONE;
use concorde_cpu::idle_spin;
use concorde_syntax::cpu::FileParser;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

/// What a placed file leaves for the tables built after the run.
pub struct FileResult {
    pub idx: u32,
    pub tb: u32,
    pub nb: u32,
    pub n: u32,
    pub m: u32,
    /// File-local first delimiter error token, or `NONE`.
    pub err: u32,
    /// The file has a root `FILE` node (local index 0).
    pub root: bool,
    /// The arena node of each declaration of `found.mods` (`NONE` inside macro branches), file-local.
    pub mod_nodes: Vec<u32>,
    /// Branches of `cfg_if!` / `cfg_select!` calls: (call node, token lo, token hi), file-local.
    pub branches: Vec<Branch>,
    /// Parse diagnostics: file-local token and message.
    pub diags: Vec<(u32, String)>,
    pub cfg_errors: u32,
    /// Documentation includes in live code, not loaded.
    pub doc_skipped: u32,
    /// Clock ticks (since the job started) when the file started and when it was done.
    pub span: (u64, u64),
}

impl Default for FileResult {
    fn default() -> Self {
        Self {
            idx: 0,
            tb: 0,
            nb: 0,
            n: 0,
            m: 0,
            err: NONE,
            root: false,
            mod_nodes: Vec::new(),
            branches: Vec::new(),
            diags: Vec::new(),
            cfg_errors: 0,
            doc_skipped: 0,
            span: (0, 0),
        }
    }
}

/// A file whose columns are not all in place yet: the token columns wait for the token place, the arena and the
/// marks for the node place.
pub(super) struct Entry {
    /// Token place, once known.
    pub tb: Option<u32>,
    pub tw: Waiting,
    pub nw: Waiting,
    pub res: FileResult,
}

/// Time spent in each phase, in clock ticks.
#[derive(Default)]
pub(super) struct Busy {
    pub read: u64,
    pub lex: u64,
    pub trees: u64,
    pub walk: u64,
    pub kids: u64,
    pub graph: u64,
    pub parse: u64,
    pub analyze: u64,
    pub place: u64,
    pub idle: u64,
    pub placed_now: usize,
    pub placed_late: usize,
}

/// A worker's own memory and bookkeeping (the symbol table is in `Shared::lexw`).
pub struct LoadWorker {
    pub(super) id: usize,
    pub(super) tok: Bump,
    pub(super) nodes: Bump,
    keep: Bump,
    pub(super) fp: Option<FileParser>,
    /// The parser and lexer state for pieces of other workers' files (`split`).
    pub(super) task_fp: Option<FileParser>,
    pub(super) task_tm: Vec<u32>,
    pub(super) chunk_lex: concorde_lex::cpu::stream::Worker,
    waiting: Vec<(Entry, FileBuf)>,
    /// `(first node, count)` of every file this worker placed.
    pub placed_nodes: Vec<(u32, u32)>,
    /// Placed file results collected lock-free by this worker.
    pub results: Vec<FileResult>,
    pub(super) busy: Busy,
}

/// A worker idle for this long (milliseconds) reports the state of the load and fails it.
const STUCK_MS: f64 = 60_000.0;

/// Room for the dense copies of the files a worker has to keep (virtual: only what is used is touched).
const KEEP_BYTES: usize = 1 << 28;

impl LoadWorker {
    pub fn new(id: usize) -> LoadWorker {
        LoadWorker {
            id,
            tok: Bump::new(),
            nodes: Bump::new(),
            keep: Bump::new(),
            fp: None,
            task_fp: None,
            task_tm: Vec::new(),
            chunk_lex: concorde_lex::cpu::stream::Worker::new(),
            waiting: Vec::new(),
            placed_nodes: Vec::new(),
            results: Vec::new(),
            busy: Busy::default(),
        }
    }

    /// Drops any transient per-file results waiting in `waiting` when returning to the pool.
    pub(super) fn clear_transient(&mut self) {
        self.waiting.clear();
        self.results.clear();
    }

    /// Resets all per-run state for reuse while keeping mapped bump regions and `FileParser` buffers warm.
    pub(super) fn reset(&mut self, id: usize) {
        self.id = id;
        self.tok.reset();
        self.nodes.reset();
        self.keep.reset();
        // `fp` and `task_fp` reset their own `counts`, `recs`, `s`, and `match_stack` on every `trees()` / `parse()`.
        self.chunk_lex.placed.clear();
        self.chunk_lex.out.clear();
        self.chunk_lex.map.clear();
        self.waiting.clear();
        self.placed_nodes.clear();
        self.results.clear();
        self.busy = Busy::default();
    }
}

/// The worker's whole run: files while there are any, then the symbol merge.
pub fn run(sh: &Shared, id: usize, stats: &Mutex<StreamStats>) {
    // SAFETY: worker `id` is the only user of its state until the barrier after the loop.
    let lw = unsafe { sh.load_w[id].get() };
    // Every worker sets up its own symbol table (reserved names, see `Known::reserved`).
    // SAFETY: as above.
    unsafe { sh.lexw[id].get() }.tab.init_reserved_for(&sh.reserved, sh.symbols_per_worker);
    // The grammar is built by one worker while the others read and lex their first files.
    if id == sh.pool.threads().min(2) - 1 {
        let _ = super::parser();
    }
    let mut idle_since: Option<Tick> = None;
    let mut spins = 0u32;
    // The load runs at the utility class so that it does not delay the Metal device's creation; once the device and
    // the libraries registered at start are made (`concorde_cpu::boot_done`), each worker goes up to the class the
    // pools of the later stages run at (at utility, other processes' threads take the cores first).
    let mut raised = false;
    loop {
        if sh.abort.load(Ordering::Relaxed) || sh.pool.abort_flag().load(Ordering::Relaxed) {
            break;
        }
        if !raised && concorde_cpu::boot_done() {
            raised = true;
            concorde_cpu::Qos::UserInitiated.set_current();
        }
        let mut worked = true;
        if sh.helpers.try_run(lw) {
            // A piece of a big file another worker waits for.
        } else if let Some(job) = sh.queue.pop_urgent_ready() {
            if super::file::process(sh, lw, job).is_err() {
                break;
            }
            if !lw.waiting.is_empty() {
                place_ready(sh, lw);
            }
        } else if let Some(job) = sh.queue.start_read() {
            let t = Tick::now();
            let r = read_job(sh, &job);
            lw.busy.read += Tick::now().since(t);
            match r {
                Ok(()) => sh.queue.finish_read(job),
                Err(e) => {
                    sh.fail(StreamError::Fail(e));
                    break;
                }
            }
        } else if let Some(job) = sh.queue.pop_ready() {
            if super::file::process(sh, lw, job).is_err() {
                break;
            }
            // The files before the ones waiting may be done now.
            if !lw.waiting.is_empty() {
                place_ready(sh, lw);
            }
        } else if !lw.waiting.is_empty() && place_ready(sh, lw) > 0 {
        } else {
            worked = false;
        }
        if worked {
            if let Some(t) = idle_since.take() {
                lw.busy.idle += Tick::now().since(t);
            }
            spins = 0;
            continue;
        }
        if sh.finished.load(Ordering::Acquire) && lw.waiting.is_empty() {
            break;
        }
        let since = *idle_since.get_or_insert_with(Tick::now);
        idle_spin(&mut spins);
        if spins.is_multiple_of(4096) && ms(Tick::now().since(since)) > STUCK_MS {
            // A load takes milliseconds: a worker with nothing to do for this long is stuck on a bug.
            sh.fail(StreamError::Fail(format!("the streaming loader is stuck: {}", sh.stuck_report(lw.waiting.len()))));
            break;
        }
    }
    if let Some(t) = idle_since {
        lw.busy.idle += Tick::now().since(t);
    }
    let files_done = sh.t0.elapsed();
    if !sh.pool.barrier() || sh.abort.load(Ordering::Acquire) {
        return;
    }
    let t_merge = Tick::now();
    super::finish::merge_symbols(sh, id);
    let merge = Tick::now().since(t_merge);
    let mut s = stats.lock().unwrap();
    s.read_ms += ms(lw.busy.read);
    s.lex_ms += ms(lw.busy.lex);
    s.trees_ms += ms(lw.busy.trees);
    s.walk_ms += ms(lw.busy.walk);
    s.kids_ms += ms(lw.busy.kids);
    s.graph_ms += ms(lw.busy.graph);
    s.parse_ms += ms(lw.busy.parse);
    s.analyze_ms += ms(lw.busy.analyze);
    s.place_ms += ms(lw.busy.place);
    s.idle_ms += ms(lw.busy.idle);
    s.merge_ms = s.merge_ms.max(ms(merge));
    s.files_done_ms = s.files_done_ms.max(files_done.as_secs_f64() * 1e3);
    s.placed_now += lw.busy.placed_now;
    s.placed_late += lw.busy.placed_late;
}

/// Reads the file into its place in the source buffer.
fn read_job(sh: &Shared, job: &Job) -> Result<(), String> {
    // SAFETY: file ranges are disjoint and inside the region; only this worker writes this one, before lexing.
    let dst = unsafe { std::slice::from_raw_parts_mut(sh.src_ptr.add(job.offset as usize), job.size as usize) };
    File::open(&job.path)
        .map_err(|e| format!("open {}: {e}", job.path.display()))
        .and_then(|f| f.read_exact_at(dst, 0).map_err(|e| format!("read {}: {e}", job.path.display())))
}

/// Moves one file forward: places its token columns when the token place is known, then its arena and marks when
/// the node place is known too. Returns true when everything is in place and the file is recorded.
pub(super) fn advance(sh: &Shared, lw: &mut LoadWorker, e: &mut Entry, buf: &FileBuf) -> Result<bool, ()> {
    let fail = |msg: String| {
        sh.fail(StreamError::Fail(msg));
        Err(())
    };
    if e.tb.is_none()
        && let Some(tb) = sh.tchain.try_place(&mut e.tw)
    {
        if let Err(msg) = place::place_tokens(sh.cols, buf, tb as usize) {
            return fail(msg);
        }
        // SAFETY: only this worker uses its lexer state until the barrier after the loop.
        unsafe { sh.lexw[lw.id].get() }.placed.push((tb, e.res.n));
        e.tb = Some(tb);
    }
    let Some(tb) = e.tb else { return Ok(false) };
    let Some(nb) = sh.nchain.try_place(&mut e.nw) else { return Ok(false) };
    if let Err(msg) = place::place_arena(sh.cols, buf, tb as usize, nb as usize, &sh.ptable) {
        return fail(msg);
    }
    lw.placed_nodes.push((nb, e.res.m));
    e.res.span.1 = Tick::now().since(sh.tick0);
    e.res.tb = tb;
    e.res.nb = nb;
    lw.results.push(std::mem::take(&mut e.res));
    Ok(true)
}

/// Keeps a dense copy of what is still to be placed of the file (the tmp buffers are reused by the next file).
pub(super) fn keep_dense(sh: &Shared, lw: &mut LoadWorker, e: Entry, buf: &FileBuf) -> Result<(), ()> {
    let tokens = e.tb.is_none();
    let need = buf.part_bytes(tokens);
    if let Err(msg) = lw.keep.reserve(KEEP_BYTES.max(need)) {
        sh.fail(StreamError::Fail(msg));
        return Err(());
    }
    let Some(dense) = buf.copy_part(&mut lw.keep, tokens) else {
        sh.fail(StreamError::Mismatch("a worker's buffer of files waiting for their place is full".into()));
        return Err(());
    };
    lw.waiting.push((e, dense));
    Ok(())
}

/// Moves every waiting file forward; returns how many progressed.
fn place_ready(sh: &Shared, lw: &mut LoadWorker) -> usize {
    let t = Tick::now();
    let mut progressed = 0;
    let mut list = std::mem::take(&mut lw.waiting);
    let mut write = 0usize;
    for read in 0..list.len() {
        let before = list[read].0.tb.is_some();
        let res = {
            let (e, buf) = &mut list[read];
            advance(sh, lw, e, buf)
        };
        match res {
            Ok(true) => progressed += 1,
            Ok(false) => {
                progressed += (list[read].0.tb.is_some() != before) as usize;
                if write != read {
                    list.swap(write, read);
                }
                write += 1;
            }
            Err(()) => {
                list.truncate(write);
                lw.waiting = list;
                return progressed + 1;
            }
        }
    }
    list.truncate(write);
    lw.waiting = list;
    if lw.waiting.is_empty() {
        lw.keep.reset();
    }
    lw.busy.place += Tick::now().since(t);
    progressed
}
