//! The state of one parse call and the jobs its passes run. A call (`CpuParser::parse`, `parse_deep`,
//! `parse_bodies`, `parse_all_bodies`) runs one or more passes over the same record pool and per-token node counts:
//! a header pass (everything from the token buffers) and body passes (the unparsed body leaves the pass before left).
//! A pass only appends records; the arena is made once, at the end of the call (`arena_job`). `parser.rs` drives the
//! passes and reruns one when a capacity overflowed.
//!
//! What a pass leaves for the next is its body leaves ([`Leaf`]), found on the record pool (`phases::leaves`) instead
//! of on a relocated arena: exactly the records the arena would show as body nodes of subtree size 1.

use super::classify::Tokens;
use super::env::Env;
use super::exec::run_unit;
use super::pages::PageBuf;
use super::program::CpuProgram;
use super::queue::Queue;
use super::records::{Records, Worker};
use super::threads::Barrier;
use super::trees::{Local, NONE, resolve_global};
use super::{CpuAst, CpuBodies, CpuOptions, CpuTrees, phases};
use crate::isa::ENTRY_BODY_BASE;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// An unparsed body leaf: a record of a body kind whose subtree is the record alone. Its arena position is
/// `s[tok] + j` (`j`: its ancestors that start at the same token), so leaves sort into arena order by `(tok, j)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Leaf {
    pub tok: u32,
    pub j: u32,
    pub rec: u32,
    pub thi: u32,
    /// `ENTRY_BODY_BASE + (kind - FN_BODY)`.
    pub entry: u32,
}

impl Leaf {
    pub fn key(&self) -> u64 {
        (self.tok as u64) << 32 | self.j as u64
    }

    /// The unit that parses it: `[tok_lo, tok_hi, owner record, entry]`.
    pub fn unit(&self) -> [u32; 4] {
        [self.tok, self.thi, self.rec, self.entry]
    }

    pub fn kind_entry(kind: u32) -> u32 {
        ENTRY_BODY_BASE + (kind - crate::ast::FN_BODY as u32)
    }
}

/// What one call keeps from pass to pass.
pub(super) struct Run<'a> {
    pub opts: CpuOptions,
    pub prog: &'a CpuProgram,
    pub toks: Tokens<'a>,
    pub n: usize,
    pub n_files: usize,
    /// Written by the header pass (classification and delimiter matching), read-only in body passes.
    pub trees: &'a CpuTrees,
    /// Nodes starting at each token, over every pass so far (`n + 1` entries): one relaxed add per record.
    pub counts: PageBuf<u32>,
    pub recs: Records,
    pub unsupported: AtomicBool,
    /// Worker 0's marks at the barriers of every job, for `CONCORDE_CPU_MARKS` and `PhaseTimes`.
    pub marks: Mutex<Vec<(&'static str, Instant)>>,
    pub pc_counts: Mutex<Vec<u64>>,
    /// Busy time and delimiter-matching time of each worker in the last parse phase (microseconds).
    pub busy: Mutex<Vec<(f64, f64)>>,
}

impl<'a> Run<'a> {
    pub fn new(
        prog: &'a CpuProgram,
        toks: Tokens<'a>,
        trees: &'a CpuTrees,
        opts: CpuOptions,
        counts: PageBuf<u32>,
        recs: Records,
    ) -> Run<'a> {
        Run {
            opts,
            prog,
            n: toks.n(),
            n_files: toks.n_files(),
            toks,
            trees,
            counts,
            recs,
            unsupported: AtomicBool::new(false),
            marks: Mutex::new(if super::parser::cpu_marks_enabled() {
                vec![("start", Instant::now())]
            } else {
                Vec::new()
            }),
            pc_counts: Mutex::new(Vec::new()),
            busy: Mutex::new(Vec::new()),
        }
    }

    pub fn mark(&self, name: &'static str) {
        if super::parser::cpu_marks_enabled() {
            self.marks.lock().unwrap().push((name, Instant::now()));
        }
    }

    /// Takes back the records and counts of a pass that is to be rerun: every record from block `first` on.
    pub fn rollback(&mut self, first: u32) {
        let raw = self.recs.raw();
        let counts = self.counts.as_mut_slice();
        for b in first..self.recs.blocks() {
            let lo = b as usize * super::records::BLK as usize;
            for r in lo..lo + self.recs.used(b) as usize {
                // SAFETY: the pass's workers are done (this runs on the calling thread after the job).
                let tok = unsafe { raw.get(r)[2] } as usize;
                counts[tok] -= 1;
            }
        }
    }
}

/// One pass: its units and what it found.
pub(super) struct Pass {
    /// A header pass (the seeds are the files) or a body pass (the seeds are body leaves).
    pub header: bool,
    /// `(split_min, split_big, chunk)`.
    pub cuts: (u32, u32, u32),
    /// Words of explicit stack per unit.
    pub stack_words: u32,
    /// Workers taking part: the pool's, or 1 for a pass run on the calling thread.
    pub threads: usize,
    /// First units of a body pass.
    pub seeds: Vec<[u32; 4]>,
    pub queue: Queue,
    /// The pass's records are the blocks from here on.
    pub first_block: u32,
    pub barrier: Barrier,
    pub counters: [AtomicU32; 3],
    pub deferred: Mutex<Vec<(usize, Local)>>,
    pub has_deferred: AtomicBool,
    /// Set when any unit reports an error (so error collection can skip scanning every unit when none did).
    pub unit_failed: AtomicBool,
    /// The body leaves after the pass, one list per worker, unsorted.
    pub leaves: Vec<Mutex<Vec<Leaf>>>,
}

impl Pass {
    /// A pass of `n_seed` seed units (the files of a header pass, or `seeds`) with room for `unit_cap` units in all, on
    /// `threads` workers, whose records start at block `first_block`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        header: bool,
        cuts: (u32, u32, u32),
        stack_words: u32,
        threads: usize,
        seeds: Vec<[u32; 4]>,
        n_seed: usize,
        unit_cap: usize,
        first_block: u32,
    ) -> Result<Pass, String> {
        Ok(Pass {
            header,
            cuts,
            stack_words,
            threads,
            queue: Queue::with_seeds(unit_cap, n_seed, 0, threads)?,
            seeds,
            first_block,
            barrier: Barrier::new(threads),
            counters: Default::default(),
            deferred: Mutex::new(Vec::new()),
            has_deferred: AtomicBool::new(false),
            unit_failed: AtomicBool::new(false),
            leaves: (0..threads).map(|_| Mutex::new(Vec::new())).collect(),
        })
    }

    pub fn failed(&self, run: &Run) -> bool {
        run.recs.overflow.load(Ordering::Relaxed) || self.queue.overflow.load(Ordering::Relaxed)
    }
}

/// The arena of a call, made once after its last pass.
pub(super) struct Final {
    pub barrier: Barrier,
    pub counters: [AtomicU32; 4],
    /// Arena position of the first node starting at each token (`n + 1` entries).
    pub s: PageBuf<u32>,
    pub block_sums: PageBuf<u32>,
    pub arena: OnceLock<CpuAst>,
    pub table: OnceLock<Table>,
}

/// The leaves after the last pass, as runs each sorted into arena order, which the workers merge range by range into
/// `sorted` and the body table.
pub(super) struct Table {
    pub runs: Vec<Vec<Leaf>>,
    pub sorted: Vec<Leaf>,
    pub bodies: CpuBodies,
}

impl Table {
    pub fn new(runs: Vec<Vec<Leaf>>) -> Result<Table, String> {
        let k: usize = runs.iter().map(Vec::len).sum();
        let bodies = CpuBodies { count: k, nodes: PageBuf::zeroed(k)?, units: PageBuf::zeroed(k)? };
        Ok(Table { runs, sorted: Vec::with_capacity(k), bodies })
    }

    pub fn empty() -> Result<Table, String> {
        let bodies = CpuBodies { count: 0, nodes: PageBuf::zeroed(0)?, units: PageBuf::zeroed(0)? };
        Ok(Table { runs: Vec::new(), sorted: Vec::new(), bodies })
    }

    /// The sorted leaves and the body table, once the job is done.
    pub fn into_parts(self) -> (Vec<Leaf>, CpuBodies) {
        let mut v = self.sorted;
        // SAFETY: `phases::table` wrote every one of the `count` entries (the capacity) during the job.
        unsafe { v.set_len(self.bodies.count) };
        (v, self.bodies)
    }
}

impl Final {
    pub fn new(n: usize, threads: usize) -> Result<Final, String> {
        Ok(Final {
            barrier: Barrier::new(threads),
            counters: Default::default(),
            s: PageBuf::zeroed(n + 1)?,
            block_sums: PageBuf::zeroed(phases::n_scan_blocks(n))?,
            arena: OnceLock::new(),
            table: OnceLock::new(),
        })
    }
}

/// Waits at the pass's barrier (every worker of the job), then worker 0 marks the time. Returns false when the job
/// was aborted.
macro_rules! sync {
    ($run:expr, $barrier:expr, $id:expr, $abort:expr, $name:expr) => {{
        if !$barrier.wait($abort) {
            return;
        }
        if $id == 0 {
            $run.mark($name);
        }
    }};
}

/// The header pass, on every worker: classification, delimiter matching and the interpreter, file by file, then the
/// body leaves. All early returns depend only on state fixed before a barrier, so all workers leave at the
/// same point. A job ends without a barrier: the pool's `broadcast` returns when every worker is done.
///
/// With `fin`, the job goes on to make the arena (`arena_job`) when the call ends after this pass: always, or with
/// `deep` when no worker found a body leaf.
pub(super) fn header_job(run: &Run, pass: &Pass, fin: Option<&Final>, deep: bool, id: usize, abort: &AtomicBool) {
    let mut w = worker(run, pass);
    phases::parse_phase(run, pass, &mut w, abort);
    profile_done(run, &w);
    sync!(run, pass.barrier, id, abort, "parse");
    if pass.failed(run) {
        return;
    }
    if pass.has_deferred.load(Ordering::Relaxed) {
        if id == 0 {
            fixup_files(run, pass, &mut w, &phases::env(run, pass));
        }
        sync!(run, pass.barrier, id, abort, "fixup");
        if run.unsupported.load(Ordering::Relaxed) {
            return;
        }
    }
    if deep || run.opts.need_bodies {
        phases::leaves(run, pass, id);
        let Some(fin) = fin else { return };
        sync!(run, pass.barrier, id, abort, "leaves");
        if deep && pass.leaves.iter().any(|l| !l.lock().unwrap().is_empty()) {
            return;
        }
        arena_job(run, fin, Some(pass), id, abort);
    } else if let Some(fin) = fin {
        arena_job(run, fin, Some(pass), id, abort);
    }
}

/// A body pass, on every worker: the interpreter over the seeds and what they spawn, then the body leaves.
pub(super) fn body_job(run: &Run, pass: &Pass, id: usize, abort: &AtomicBool) {
    let mut w = worker(run, pass);
    phases::parse_phase(run, pass, &mut w, abort);
    profile_done(run, &w);
    sync!(run, pass.barrier, id, abort, "parse");
    if pass.failed(run) {
        return;
    }
    phases::leaves(run, pass, id);
}

/// The arena of the call, on every worker: the scan of the node counts, then the relocation of every record and the
/// body table. Its leaves are in `fin.table`, or, from inside the header pass's job, still in `from`'s workers' lists.
pub(super) fn arena_job(run: &Run, fin: &Final, from: Option<&Pass>, id: usize, abort: &AtomicBool) {
    phases::scan_sums(run, fin);
    sync!(run, fin.barrier, id, abort, "scan sums");
    if id == 0 {
        let total = phases::total_nodes(run, fin);
        let mk = || PageBuf::zeroed(total);
        let ast = (|| -> Result<CpuAst, String> {
            Ok(CpuAst {
                n_nodes: total,
                head: mk()?,
                parent: mk()?,
                size: mk()?,
                tok_lo: mk()?,
                tok_hi: mk()?,
                payload: mk()?,
                rec: if run.opts.need_rec { mk()? } else { PageBuf::zeroed(0)? },
            })
        })();
        fin.arena.set(ast.expect("arena allocation")).ok();
        if let Some(pass) = from {
            let table = if run.opts.need_bodies {
                let runs = pass.leaves.iter().map(|l| std::mem::take(&mut *l.lock().unwrap())).collect();
                Table::new(runs).expect("body table allocation")
            } else {
                Table::empty().expect("empty body table")
            };
            fin.table.set(table).ok();
        }
    }
    phases::scan_write(run, fin);
    sync!(run, fin.barrier, id, abort, "scan");
    phases::table(run, fin);
    phases::relocate(run, fin, fin.arena.get().expect("arena"));
}

/// Merges runs of leaves, each sorted into arena order (by `(tok, j)`), into one.
pub(super) fn merge_runs(runs: Vec<Vec<Leaf>>) -> Vec<Leaf> {
    let mut all: Vec<Leaf> = runs.into_iter().flatten().collect();
    all.sort_unstable_by_key(Leaf::key);
    all
}

fn worker(run: &Run, pass: &Pass) -> Worker {
    let mut w = Worker::new(pass.stack_words as usize);
    if run.opts.profile {
        w.pc_counts = vec![0; run.prog.ins.len()];
    }
    w
}

fn profile_done(run: &Run, w: &Worker) {
    if run.opts.profile {
        let mut all = run.pc_counts.lock().unwrap();
        all.resize(w.pc_counts.len(), 0);
        for (a, b) in all.iter_mut().zip(&w.pc_counts) {
            *a += b;
        }
    }
}

/// Worker 0, after the parse barrier: resolves the leftover delimiters of the files that did not match inside
/// themselves, and runs their (empty) file units so the unit table is complete.
fn fixup_files(run: &Run, pass: &Pass, w: &mut Worker, env: &Env) {
    let mut deferred = std::mem::take(&mut *pass.deferred.lock().unwrap());
    deferred.sort_by_key(|d| d.0);
    // SAFETY: one thread, after the barrier; nothing else touches `file_err` now.
    let fe = unsafe { run.trees.file_err.raw().slice_mut(0, run.n_files) };
    // SAFETY: `class` is final after the classification barrier.
    let cls = unsafe { run.trees.class.raw().all() };
    resolve_global(&deferred, cls, run.trees.tree_match.atomic(), run.trees.file_tok.as_slice(), run.n_files, fe);
    for (f, _) in &deferred {
        let lo = run.trees.file_tok.as_slice()[*f];
        if fe[*f] == NONE {
            run.unsupported.store(true, Ordering::Relaxed);
            continue;
        }
        let desc = [lo, lo, NONE, run.opts.entry_of(*f)];
        let r = run_unit::<false, true>(env, w, desc);
        pass.unit_failed.fetch_or(r.err_pos != NONE, Ordering::Relaxed);
        pass.queue.finish(*f as u32, desc, r.err_pos, r.err_code, r.steps, r.max_sp);
    }
}
