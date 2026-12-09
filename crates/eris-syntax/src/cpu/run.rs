//! One parse pass: the shared state and the per-worker phase sequence of a header pass (everything from the token
//! buffers) and of a body pass (selected body table entries on top of an earlier pass). `parser.rs` drives passes
//! and reruns them when a capacity overflowed or a unit failed under the coarse decomposition.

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
use crate::isa::ENTRY_FILE;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// What a body pass continues besides the record pool: the positions and node count of the pass before.
pub(super) struct Prior<'a> {
    pub s: &'a PageBuf<u32>,
    pub n_nodes: usize,
}

/// The shared state of one parse attempt.
pub(super) struct Run<'a> {
    pub opts: CpuOptions,
    /// `(split_min, split_big, chunk)`.
    pub cuts: (u32, u32, u32),
    /// Words of explicit stack per unit.
    pub stack_words: u32,
    pub prog: &'a CpuProgram,
    pub toks: Tokens<'a>,
    pub n: usize,
    pub n_files: usize,
    /// Written by a header pass (classification and delimiter matching), read-only in a body pass.
    pub trees: &'a CpuTrees,
    /// `Some` in a body pass.
    pub prior: Option<Prior<'a>>,
    /// First units of a body pass (the selected body table entries).
    pub seeds: Vec<[u32; 4]>,
    /// Nodes starting at each token, added up by the records of this pass (`n + 1` entries).
    pub counts: PageBuf<u32>,
    /// Arena position of the first node starting at each token, over this and the passes before (`n + 1` entries).
    pub s: PageBuf<u32>,
    pub block_sums: PageBuf<u32>,
    pub recs: Records,
    pub queue: Queue,
    pub barrier: Barrier,
    pub counters: [AtomicU32; 6],
    pub deferred: Mutex<Vec<(usize, Local)>>,
    pub has_deferred: AtomicBool,
    /// Set when any unit reports an error (so error collection can skip scanning every unit when none did).
    pub unit_failed: AtomicBool,
    pub unsupported: AtomicBool,
    pub arena: OnceLock<CpuAst>,
    pub body_counts: OnceLock<PageBuf<u32>>,
    pub bodies: OnceLock<CpuBodies>,
    pub marks: Mutex<Vec<(&'static str, Instant)>>,
    pub pc_counts: Mutex<Vec<u64>>,
    /// Busy time and delimiter-matching time of each worker in the parse phase (microseconds).
    pub busy: Mutex<Vec<(f64, f64)>>,
}

/// Everything a pass needs to be set up besides the program and the tokens.
pub(super) struct Setup<'a> {
    pub trees: &'a CpuTrees,
    pub prior: Option<Prior<'a>>,
    pub seeds: Vec<[u32; 4]>,
    pub opts: CpuOptions,
    pub cuts: (u32, u32, u32),
    pub stack_words: u32,
    pub threads: usize,
    pub recs: Records,
    pub unit_cap: usize,
}

impl<'a> Run<'a> {
    pub fn new(prog: &'a CpuProgram, toks: Tokens<'a>, s: Setup<'a>) -> Result<Run<'a>, String> {
        let (n, n_files) = (toks.n(), toks.n_files());
        let (n_seed, n_singles) = if s.prior.is_some() { (s.seeds.len(), 0) } else { (n_files, n_files) };
        Ok(Run {
            opts: s.opts,
            cuts: s.cuts,
            stack_words: s.stack_words,
            prog,
            toks,
            n,
            n_files,
            trees: s.trees,
            prior: s.prior,
            seeds: s.seeds,
            counts: PageBuf::zeroed(n + 1)?,
            s: PageBuf::zeroed(n + 1)?,
            block_sums: PageBuf::zeroed(phases::n_scan_blocks(n))?,
            recs: s.recs,
            queue: Queue::new(s.unit_cap, n_seed, n_singles, s.threads)?,
            barrier: Barrier::new(s.threads),
            counters: Default::default(),
            deferred: Mutex::new(Vec::new()),
            has_deferred: AtomicBool::new(false),
            unit_failed: AtomicBool::new(false),
            unsupported: AtomicBool::new(false),
            arena: OnceLock::new(),
            body_counts: OnceLock::new(),
            bodies: OnceLock::new(),
            marks: Mutex::new(vec![("start", Instant::now())]),
            pc_counts: Mutex::new(Vec::new()),
            busy: Mutex::new(Vec::new()),
        })
    }

    fn mark(&self, name: &'static str) {
        self.marks.lock().unwrap().push((name, Instant::now()));
    }

    pub fn failed(&self) -> bool {
        self.recs.overflow.load(Ordering::Relaxed) || self.queue.overflow.load(Ordering::Relaxed)
    }
}

/// The phase sequence every worker runs. All early returns depend only on state fixed before a barrier, so all
/// workers leave at the same point.
pub(super) fn work(run: &Run, id: usize, abort: &AtomicBool) {
    macro_rules! sync {
        ($name:expr) => {{
            if !run.barrier.wait(abort) {
                return;
            }
            if id == 0 {
                run.mark($name);
            }
        }};
    }
    let mut w = Worker::new(run.stack_words as usize);
    if run.opts.profile {
        w.pc_counts = vec![0; run.prog.ins.len()];
    }
    if run.prior.is_none() {
        phases::classify_phase(run);
        sync!("classify");
        if id == 0 {
            phases::seed_order(run);
        }
    } else if id == 0 {
        phases::seed_order(run);
    }
    sync!("seed");
    phases::parse_phase(run, &mut w, abort);
    if run.opts.profile {
        let mut all = run.pc_counts.lock().unwrap();
        all.resize(w.pc_counts.len(), 0);
        for (a, b) in all.iter_mut().zip(&w.pc_counts) {
            *a += b;
        }
    }
    sync!("parse");
    if run.failed() {
        return;
    }
    if run.has_deferred.load(Ordering::Relaxed) {
        if id == 0 {
            fixup_files(run, &mut w, &phases::env(run));
        }
        sync!("fixup");
        if run.unsupported.load(Ordering::Relaxed) {
            return;
        }
    }
    phases::scan_sums(run);
    sync!("scan sums");
    if id == 0 {
        let total = phases::total_nodes(run);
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
                rec: mk()?,
            })
        })();
        run.arena.set(ast.expect("arena allocation")).ok();
    }
    phases::scan_write(run);
    sync!("scan");
    let ast = run.arena.get().expect("arena");
    phases::relocate(run, ast);
    sync!("relocate");
    if id == 0 {
        run.body_counts.set(PageBuf::zeroed(phases::n_body_blocks(ast.n_nodes).max(1)).expect("counts")).ok();
    }
    sync!("body alloc");
    let counts = run.body_counts.get().expect("counts");
    phases::body_counts(run, ast, counts);
    sync!("body count");
    if id == 0 {
        let n_bodies: usize = counts.as_slice().iter().map(|&x| x as usize).sum();
        let b = CpuBodies {
            count: n_bodies,
            nodes: PageBuf::zeroed(n_bodies).expect("bodies"),
            units: PageBuf::zeroed(n_bodies).expect("bodies"),
        };
        run.bodies.set(b).ok();
    }
    sync!("body alloc 2");
    phases::body_fill(run, ast, counts, run.bodies.get().expect("bodies"));
    sync!("bodies");
}

/// Worker 0, after the parse barrier: resolves the leftover delimiters of the files that did not match inside
/// themselves, and runs their (empty) file units so the unit table is complete.
fn fixup_files(run: &Run, w: &mut Worker, env: &Env) {
    let mut deferred = std::mem::take(&mut *run.deferred.lock().unwrap());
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
        let desc = [lo, lo, NONE, ENTRY_FILE];
        let r = run_unit::<false>(env, w, desc);
        run.unit_failed.fetch_or(r.err_pos != NONE, Ordering::Relaxed);
        run.queue.finish(*f as u32, desc, r.err_pos, r.err_code, r.steps, r.max_sp);
    }
}
