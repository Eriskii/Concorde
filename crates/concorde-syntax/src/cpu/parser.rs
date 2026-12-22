//! The CPU parser's calls: a header pass from token buffers, body passes on top of it, and the reruns a capacity
//! overflow needs. A call runs its passes over one record pool and makes the arena once, at its end (`run.rs` has
//! what the jobs do): `parse_deep` and `parse_all_bodies` relocate every record once instead of after every pass, and a
//! pass or an arena too small to pay for waking the pool runs on the calling thread.

use super::classify::Tokens;
use super::errors::collect_errors;
use super::program::CpuProgram;
use super::records::{BLK, Records};
use super::run::{Final, Leaf, Pass, Run, Table, arena_job, body_job, header_job, merge_runs};
use super::{CpuAst, CpuBodies, CpuOptions, CpuPositions, CpuStats, CpuTrees, CpuUnits, PhaseTimes, phases};
use crate::bodies::Select;
use crate::parse::ParseError;
use crate::program::Program;
use concorde_cpu::{PageBuf, Pool};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Whether `CONCORDE_CPU_MARKS` diagnostic timing is enabled (cached once per process).
#[inline]
pub(super) fn cpu_marks_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("CONCORDE_CPU_MARKS").is_some())
}

/// Body passes over fewer tokens than this run on the calling thread: waking the pool and its barriers cost more.
const INLINE_BODY_TOKENS: usize = 16384;
/// Arenas of fewer records than this are made on the calling thread.
const INLINE_ARENA_RECORDS: usize = 16384;
/// Body passes `parse_deep` and `parse_all_bodies` run at most (like the GPU's `Parser::parse_all_bodies`).
const MAX_BODY_PASSES: usize = 8;

/// A compiled grammar for the CPU. Cheap to keep around; build it once per process.
pub struct CpuParser<'p> {
    program: &'p Program,
    prog: CpuProgram,
}

/// Everything the CPU path produces for one token stream.
pub struct CpuSyntax {
    pub trees: CpuTrees,
    pub ast: CpuAst,
    /// The unparsed body leaves of `ast`, the table a later `parse_bodies` picks from.
    pub bodies: CpuBodies,
    /// Arena index of the first node starting at each token: the exclusive scan of the per-token node counts.
    pub positions: CpuPositions,
    /// Errors of the call: of its header pass or its body pass, or of all its passes (`parse_deep`,
    /// `parse_all_bodies`, which also report the delimiter errors of the token trees once per pass).
    pub errors: Vec<ParseError>,
    /// Every unit of the last pass as run (the files of a header pass, or the selected bodies, in order, then the
    /// units spawned in the order they were queued).
    pub units: CpuUnits,
    pub stats: CpuStats,
    /// The node record pool and the per-token node counts, which a body pass continues.
    pool: Records,
    counts: PageBuf<u32>,
    /// The body table with what a body pass needs of its entries, in arena order.
    leaves: Vec<Leaf>,
}

impl CpuTrees {
    fn alloc(n: usize, n_files: usize) -> Result<CpuTrees, String> {
        Ok(CpuTrees {
            n,
            n_files,
            class: PageBuf::zeroed(n)?,
            tree_match: PageBuf::zeroed(n)?,
            file_tok: PageBuf::zeroed(n_files + 1)?,
            file_err: PageBuf::zeroed(n_files)?,
        })
    }
}

/// What a finished pass leaves: its units, its errors and the body leaves after it, as runs sorted into arena order.
struct Done {
    units: CpuUnits,
    errors: Vec<ParseError>,
    leaves: Vec<Vec<Leaf>>,
    cuts: (u32, u32, u32),
}

/// What one call has run so far.
#[derive(Default)]
struct Tally {
    reruns: usize,
}

impl<'p> CpuParser<'p> {
    /// Decodes the grammar bytecode (`Parser::program` or `grammar::build()`).
    pub fn new(program: &'p Program) -> Result<Self, String> {
        Ok(CpuParser { program, prog: CpuProgram::new(program)? })
    }

    pub fn program(&self) -> &CpuProgram {
        &self.prog
    }

    /// The grammar this parser decoded.
    pub fn grammar(&self) -> &Program {
        self.program
    }

    /// Maps and touches the memory a parse of about `est_tokens` tokens in `est_files` files will need, spread over
    /// `pool`, so the parse itself does not pay the page faults. Call it as soon as the source size is known (in the
    /// device-boot window, say) and parse afterwards; see [`prefault`](super::prefault).
    pub fn prefault(&self, pool: &Pool, est_tokens: usize, est_files: usize, opts: &CpuOptions) -> Result<(), String> {
        Self::prefault_plan(pool, est_tokens, est_files, opts)
    }

    /// Like [`CpuParser::prefault`] without requiring an already-decoded [`CpuParser`].
    pub fn prefault_plan(pool: &Pool, est_tokens: usize, est_files: usize, opts: &CpuOptions) -> Result<(), String> {
        let cuts = opts.resolve(est_tokens, est_files);
        concorde_cpu::prefault(
            pool,
            &super::reserve::plan(est_tokens, est_files, cuts, pool.threads(), opts.need_rec, opts.need_bodies),
        )
    }

    /// Classifies, matches delimiters and header-parses `toks` on all threads of `pool`: every file, with bodies and
    /// initializers left as opaque leaves (`CpuSyntax::bodies` lists them).
    pub fn parse(&self, pool: &Pool, toks: &Tokens, opts: &CpuOptions) -> Result<CpuSyntax, String> {
        let t_call = Instant::now();
        toks.validate()?;
        let trees = CpuTrees::alloc(toks.n(), toks.n_files())?;
        let mut tally = Tally::default();
        // The header pass's job goes on to make the arena.
        let fin = Final::new(toks.n(), pool.threads())?;
        let (run, done) = self.header(pool, toks, &trees, opts, &mut tally, Some(&fin), false)?;
        let Done { units, errors, leaves, cuts } = done;
        let out = (units, errors, leaves, cuts, 0);
        self.finish(pool, run, &mut tally, out, t_call, Some(fin)).map(|p| p.into(trees))
    }

    /// `parse`, then every body and the bodies of items found inside them until none is left (at most 8 body
    /// passes), as `parse_all_bodies` after `parse` but making the arena once. Returns the result and the number of
    /// body passes; the errors of all passes are collected in the result.
    pub fn parse_deep(&self, pool: &Pool, toks: &Tokens, opts: &CpuOptions) -> Result<(CpuSyntax, usize), String> {
        let t_call = Instant::now();
        toks.validate()?;
        let trees = CpuTrees::alloc(toks.n(), toks.n_files())?;
        let mut tally = Tally::default();
        // The header pass's job goes on to make the arena when it found no body to parse.
        let fin = Final::new(toks.n(), pool.threads())?;
        let (mut run, done) = self.header(pool, toks, &trees, opts, &mut tally, Some(&fin), true)?;
        let out = self.all_bodies(pool, &mut run, done, opts, &mut tally)?;
        let passes = out.4;
        let p = self.finish(pool, run, &mut tally, out, t_call, Some(fin))?;
        Ok((p.into(trees), passes))
    }

    /// Parses the bodies `select` picks from the body table of `prior` (`prior.bodies`) and returns the merged
    /// result: the same arena as the GPU's `Parser::parse_bodies`. The nodes of the pass before are relocated along
    /// with the new ones. `toks` must be the tokens `prior` was parsed from.
    pub fn parse_bodies(
        &self,
        pool: &Pool,
        toks: &Tokens,
        prior: CpuSyntax,
        select: Select,
        opts: &CpuOptions,
    ) -> Result<CpuSyntax, String> {
        let t_call = Instant::now();
        Self::check_prior(toks, &prior)?;
        let CpuSyntax { trees, pool: recs, counts, leaves: table, .. } = prior;
        let (seeds, carried): (Vec<Leaf>, Vec<Leaf>) = match select {
            Select::All => (table, Vec::new()),
            Select::Indices(v) => {
                if let Some(&bad) = v.iter().find(|&&i| i as usize >= table.len()) {
                    return Err(format!("body table index {bad} out of range ({} entries)", table.len()));
                }
                // An entry selected twice is parsed once.
                let mut picked = vec![false; table.len()];
                let seeds = v.iter().filter(|&&i| !std::mem::replace(&mut picked[i as usize], true));
                let seeds = seeds.map(|&i| table[i as usize]).collect();
                (seeds, table.iter().zip(&picked).filter(|e| !*e.1).map(|e| *e.0).collect())
            }
        };
        let mut tally = Tally::default();
        let mut run = Run::new(&self.prog, *toks, &trees, opts.clone(), counts, recs);
        let Done { units, errors, mut leaves, cuts } = self.body_pass(pool, &mut run, &seeds, opts, &mut tally)?;
        // Leaves that were not selected stay leaves (nothing can be added inside a leaf but by parsing it).
        leaves.push(carried);
        let p = self.finish(pool, run, &mut tally, (units, errors, leaves, cuts, 1), t_call, None)?;
        Ok(p.into(trees))
    }

    /// Parses every body, and then the bodies of items found inside them, until none is left (at most 8 passes, like
    /// the GPU's `Parser::parse_all_bodies`). Returns the result and the number of passes; the errors of all passes
    /// are collected in the result. The arena is made once, after the last pass.
    pub fn parse_all_bodies(
        &self,
        pool: &Pool,
        toks: &Tokens,
        prior: CpuSyntax,
        opts: &CpuOptions,
    ) -> Result<(CpuSyntax, usize), String> {
        let t_call = Instant::now();
        Self::check_prior(toks, &prior)?;
        if prior.leaves.is_empty() {
            let mut prior = prior;
            prior.errors.sort_by_key(|e| (e.file, e.token));
            return Ok((prior, 0));
        }
        let CpuSyntax { trees, pool: recs, counts, leaves, errors, units, stats, .. } = prior;
        let mut tally = Tally::default();
        let mut run = Run::new(&self.prog, *toks, &trees, opts.clone(), counts, recs);
        let done = Done { units, errors, leaves: vec![leaves], cuts: stats.cuts };
        let out = self.all_bodies(pool, &mut run, done, opts, &mut tally)?;
        let passes = out.4;
        let p = self.finish(pool, run, &mut tally, out, t_call, None)?;
        Ok((p.into(trees), passes))
    }

    fn check_prior(toks: &Tokens, prior: &CpuSyntax) -> Result<(), String> {
        toks.validate()?;
        if toks.n() != prior.trees.n || toks.n_files() != prior.trees.n_files {
            return Err("parse_bodies: the tokens are not the ones the earlier pass parsed".into());
        }
        Ok(())
    }

    /// The header pass, rerun from scratch with larger capacities until it fits: the call's state and the pass. With
    /// `fin`, its job also makes the arena if the call ends after it (`run::header_job`).
    #[allow(clippy::too_many_arguments)]
    fn header<'a>(
        &'a self,
        pool: &Pool,
        toks: &Tokens<'a>,
        trees: &'a CpuTrees,
        opts: &CpuOptions,
        tally: &mut Tally,
        fin: Option<&Final>,
        deep: bool,
    ) -> Result<(Run<'a>, Done), String> {
        let (n, n_files) = (toks.n(), toks.n_files());
        let cuts = opts.resolve(n, n_files);
        // Deep fragment/body parses (`deep && !file_entry.is_empty()`) emit ~0.7-1.2 AST nodes per token in the first
        // pass (unlike header-only file parses at ~0.22 nodes/token); size `pool_cap` to `n + n / 4 + 8192` so deep
        // body batches do not overflow `recs`, re-fault pages, and rerun the entire pass from scratch.
        let default_cap = if deep && !opts.file_entry.is_empty() { n + n / 4 + 8192 } else { n / 2 + 8192 };
        let mut pool_cap = opts.capacity.map_or(default_cap, |c| c.0);
        let mut unit_cap_scale = 2usize;
        // The order the files run in comes from their sizes in `file_start` (bytes, or tokens).
        let sizes: Vec<u32> = toks.file_start.windows(2).map(|w| w[1] - w[0]).collect();
        let threads = pool.threads();
        // The worker that runs a file classifies its tokens and finds where it starts; the tokens outside every file
        // (none, normally) and the end of the last file are done here.
        let (first, last) = if n == 0 {
            (0, 0)
        } else if toks.lo.is_empty() {
            (toks.file_start[0] as usize, toks.file_start[n_files] as usize)
        } else {
            let first = toks.lo.partition_point(|&l| l < toks.file_start[0]);
            let last = toks.lo.partition_point(|&l| l < toks.file_start[n_files]).max(first);
            (first, last)
        };
        // SAFETY: nothing else holds the token trees yet.
        unsafe {
            trees.file_tok.raw().set(n_files, last as u32);
            super::classify::classify_range(toks, 0, first, trees.class.raw().slice_mut(0, first));
            super::classify::classify_range(toks, last, n, trees.class.raw().slice_mut(last, n));
        }
        loop {
            let estimate = n_files + unit_cap_scale * (n / cuts.2.max(1) as usize + n / cuts.0.max(1) as usize) + 1024;
            let unit_cap = opts.capacity.map_or(estimate, |c| c.1.saturating_mul(unit_cap_scale / 2));
            let recs = Records::new(pool_cap, n + 8192)?;
            let run = Run::new(&self.prog, *toks, trees, opts.clone(), PageBuf::zeroed(n + 1)?, recs);
            let pass = Pass::new(true, cuts, opts.stack_words, threads, Vec::new(), n_files, unit_cap, 0)?;
            phases::plan_seeds(&pass, &sizes);
            run.mark("setup");
            pool.broadcast(&|id| header_job(&run, &pass, fin, deep, id, pool.abort_flag()))?;
            run.mark(if fin.is_some_and(|f| f.arena.get().is_some()) { "relocate" } else { "leaves" });
            if run.recs.overflow.load(Ordering::Relaxed) {
                pool_cap *= 2;
                tally.reruns += 1;
                continue;
            }
            if pass.queue.overflow.load(Ordering::Relaxed) {
                unit_cap_scale *= 4;
                tally.reruns += 1;
                continue;
            }
            if run.unsupported.load(Ordering::Relaxed) {
                return Err("delimiters of different files match across the file boundary; use the GPU path".into());
            }
            let done = self.done(&run, pass);
            return Ok((run, done));
        }
    }

    /// Body passes over the leaves `done` left, while there are any (at most 8): the units of the last pass, the
    /// errors of all passes (those of `done` first), the leaves left, its cuts and the number of passes.
    fn all_bodies(
        &self,
        pool: &Pool,
        run: &mut Run,
        done: Done,
        opts: &CpuOptions,
        tally: &mut Tally,
    ) -> Result<Outcome, String> {
        let Done { mut units, mut errors, mut leaves, mut cuts } = done;
        let mut passes = 0;
        while passes < MAX_BODY_PASSES && leaves.iter().any(|v| !v.is_empty()) {
            // In arena order, so the units are numbered as the body table would number them.
            let seeds = merge_runs(std::mem::take(&mut leaves));
            run.mark("sort");
            let d = self.body_pass(pool, run, &seeds, opts, tally)?;
            errors.extend(d.errors);
            (units, leaves, cuts) = (d.units, d.leaves, d.cuts);
            passes += 1;
        }
        errors.sort_by_key(|e| (e.file, e.token));
        Ok((units, errors, leaves, cuts, passes))
    }

    /// One body pass over `seeds`, rerun with larger capacities until it fits (the records and counts of a failed
    /// attempt are taken back first). Runs on the calling thread when it is small.
    fn body_pass(
        &self,
        pool: &Pool,
        run: &mut Run,
        seeds: &[Leaf],
        opts: &CpuOptions,
        tally: &mut Tally,
    ) -> Result<Done, String> {
        let descs: Vec<[u32; 4]> = seeds.iter().map(Leaf::unit).collect();
        let sizes: Vec<u32> = descs.iter().map(|u| u[1].wrapping_sub(u[0])).collect();
        let sel_tokens: usize = sizes.iter().map(|&s| s as usize).sum();
        let cuts = opts.resolve_bodies(sel_tokens, descs.len());
        let threads = if pool.threads() == 1 || sel_tokens < INLINE_BODY_TOKENS { 1 } else { pool.threads() };
        let mut extra_records = opts.capacity.map_or(sel_tokens + 1024, |c| c.0);
        let mut unit_cap_scale = 2usize;
        let keep = run.recs.blocks();
        loop {
            let estimate = descs.len() + unit_cap_scale * (sel_tokens / cuts.2.max(1) as usize + 1024);
            let unit_cap = opts.capacity.map_or(estimate, |c| c.1.saturating_mul(unit_cap_scale / 2));
            // The pool continues in place; the blocks of the passes before are not touched by a failed attempt.
            let room = extra_records + threads * BLK as usize;
            if !run.recs.continue_pass(keep, room) {
                run.recs = run.recs.grown(keep, room)?;
            }
            let pass =
                Pass::new(false, cuts, opts.body_stack_words, threads, descs.clone(), descs.len(), unit_cap, keep)?;
            phases::plan_seeds(&pass, &sizes);
            run.mark("setup");
            if run.opts.profile || cpu_marks_enabled() {
                run.busy.lock().unwrap().clear();
            }
            let shared: &Run = run;
            if threads > 1 {
                pool.broadcast(&|id| body_job(shared, &pass, id, pool.abort_flag()))?;
            } else {
                body_job(shared, &pass, 0, &AtomicBool::new(false));
            }
            run.mark("leaves");
            let pool_full = run.recs.overflow.load(Ordering::Relaxed);
            if pool_full || pass.queue.overflow.load(Ordering::Relaxed) {
                run.rollback(keep);
                if pool_full {
                    extra_records *= 2;
                } else {
                    unit_cap_scale *= 4;
                }
                tally.reruns += 1;
                continue;
            }
            return Ok(self.done(run, pass));
        }
    }

    /// The units, errors and (unsorted) leaves of a finished pass.
    fn done(&self, run: &Run, pass: Pass) -> Done {
        let (rows, len) = pass.queue.into_rows();
        let units = CpuUnits { rows, len };
        let errors = collect_errors(
            self.program,
            &units,
            run.trees.file_tok.as_slice(),
            run.trees.file_err.as_slice(),
            pass.stack_words,
            pass.unit_failed.load(Ordering::Relaxed),
        );
        run.mark("errors");
        let leaves = pass.leaves.into_iter().map(|l| l.into_inner().unwrap()).collect();
        Done { units, errors, leaves, cuts: pass.cuts }
    }

    /// Makes the arena of the call (on the calling thread when it is small) and the body table, unless the job of
    /// the last pass made it already (`made`, the `Final` the header pass was given).
    fn finish(
        &self,
        pool: &Pool,
        run: Run,
        tally: &mut Tally,
        out: Outcome,
        t_call: Instant,
        made: Option<Final>,
    ) -> Result<Parts, String> {
        let (units, errors, leaves, cuts, passes) = out;
        let fin = match made {
            Some(fin) if fin.arena.get().is_some() => fin,
            made => {
                let records = run.recs.blocks() as usize * BLK as usize;
                let threads = if pool.threads() == 1 || records < INLINE_ARENA_RECORDS { 1 } else { pool.threads() };
                let fin = match made {
                    Some(fin) if threads == pool.threads() => fin,
                    _ => Final::new(run.n, threads)?,
                };
                let table = if run.opts.need_bodies { Table::new(leaves)? } else { Table::empty()? };
                fin.table.set(table).ok();
                run.mark("setup");
                if threads > 1 {
                    pool.broadcast(&|id| arena_job(&run, &fin, None, id, pool.abort_flag()))?;
                } else {
                    arena_job(&run, &fin, None, 0, &AtomicBool::new(false));
                }
                run.mark("relocate");
                fin
            }
        };
        let marks_on = cpu_marks_enabled();
        let t_finish = if marks_on { Some(Instant::now()) } else { None };
        let Final { s, arena, table, .. } = fin;
        let (leaves, bodies) = table.into_inner().expect("body table").into_parts();
        let ast = arena.into_inner().expect("arena");
        let marks = run.marks.into_inner().unwrap();
        let mut ph = PhaseTimes::default();
        if marks_on {
            for w in marks.windows(2) {
                let us = (w[1].1 - w[0].1).as_secs_f64() * 1e6;
                match w[1].0 {
                    "setup" => ph.setup += us,
                    "classify" => ph.classify += us,
                    "parse" => ph.parse += us,
                    "fixup" => ph.fixup += us,
                    "scan sums" | "scan" => ph.scan += us,
                    "relocate" => ph.relocate += us,
                    _ => ph.bodies += us,
                }
            }
        }
        let busy = if run.opts.profile || marks_on {
            std::mem::take(&mut *run.busy.lock().unwrap())
        } else {
            Vec::new()
        };
        let stats = CpuStats {
            threads: pool.threads(),
            units: units.len(),
            n_nodes: ast.n_nodes,
            n_bodies: bodies.count,
            pool_blocks: run.recs.blocks() as usize,
            reruns: tally.reruns,
            cuts,
            worker_busy_us: busy.iter().map(|b| b.0).collect(),
            matching_us: busy.iter().map(|b| b.1).sum(),
            phase_us: ph,
            pc_counts: run.pc_counts.into_inner().unwrap(),
        };
        // Diagnostic: `CONCORDE_CPU_MARKS=1` prints the time between the marks of every job of the call.
        if marks_on {
            let detail: Vec<String> =
                marks.windows(2).map(|w| format!("{} {:.0}", w[1].0, (w[1].1 - w[0].1).as_secs_f64() * 1e6)).collect();
            eprintln!(
                "[cpu marks us] n={} files={} threads={} passes={passes} nodes={} wall {:.0}: {}",
                run.n,
                run.n_files,
                pool.threads(),
                ast.n_nodes,
                t_call.elapsed().as_secs_f64() * 1e6,
                detail.join(", ")
            );
        }
        let n = run.n;
        let Run { recs, counts, .. } = run;
        let mut stats = stats;
        if let Some(tf) = t_finish {
            stats.phase_us.finish = tf.elapsed().as_secs_f64() * 1e6;
        }
        Ok(Parts { ast, bodies, s, n, pool: recs, counts, leaves, errors, units, stats })
    }
}

/// Units, errors, leaves (sorted runs), cuts of the last pass and the number of body passes of a call.
type Outcome = (CpuUnits, Vec<ParseError>, Vec<Vec<Leaf>>, (u32, u32, u32), usize);

/// What a finished call leaves to the caller (the token trees stay with the caller until `into`).
struct Parts {
    ast: CpuAst,
    bodies: CpuBodies,
    s: PageBuf<u32>,
    n: usize,
    pool: Records,
    counts: PageBuf<u32>,
    leaves: Vec<Leaf>,
    errors: Vec<ParseError>,
    units: CpuUnits,
    stats: CpuStats,
}

impl Parts {
    fn into(self, trees: CpuTrees) -> CpuSyntax {
        CpuSyntax {
            trees,
            ast: self.ast,
            bodies: self.bodies,
            positions: CpuPositions { s: self.s, n: self.n },
            errors: self.errors,
            units: self.units,
            stats: self.stats,
            pool: self.pool,
            counts: self.counts,
            leaves: self.leaves,
        }
    }
}
