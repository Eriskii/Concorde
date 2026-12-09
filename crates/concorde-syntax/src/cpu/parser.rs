//! The CPU parser: header passes from token buffers and body passes on top of them, with the reruns a capacity
//! overflow needs. `run.rs` has what one pass does.

use super::classify::Tokens;
use super::errors::collect_errors;
use super::pages::PageBuf;
use super::program::CpuProgram;
use super::records::{BLK, Records};
use super::run::{Prior, Run, Setup, work};
use super::threads::Pool;
use super::{CpuAst, CpuBodies, CpuOptions, CpuPositions, CpuStats, CpuTrees, CpuUnits, PhaseTimes};
use crate::bodies::Select;
use crate::parse::ParseError;
use crate::program::Program;
use std::sync::atomic::Ordering;
use std::time::Instant;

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
    /// Arena index of the first node starting at each token: the exclusive scan of the per-token node counts, which a
    /// later body parse extends.
    pub positions: CpuPositions,
    /// Errors of the last pass (and the delimiter errors of the token trees).
    pub errors: Vec<ParseError>,
    /// Every unit of the last pass as run (the files of a header pass, or the selected bodies, in order, then the
    /// units spawned in the order they were queued).
    pub units: CpuUnits,
    pub stats: CpuStats,
    /// The node record pool, which a body pass appends to.
    pool: Records,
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

/// What a finished pass leaves to the caller (the token trees stay with the caller).
struct Parts {
    ast: CpuAst,
    bodies: CpuBodies,
    s: PageBuf<u32>,
    pool: Records,
    errors: Vec<ParseError>,
    units: CpuUnits,
    stats: CpuStats,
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
        let cuts = opts.resolve(est_tokens, est_files);
        super::pages::prefault(pool, &super::reserve::plan(est_tokens, est_files, cuts, pool.threads()))
    }

    /// Classifies, matches delimiters and header-parses `toks` on all threads of `pool`: every file, with bodies and
    /// initializers left as opaque leaves (`CpuSyntax::bodies` lists them).
    pub fn parse(&self, pool: &Pool, toks: &Tokens, opts: &CpuOptions) -> Result<CpuSyntax, String> {
        toks.validate()?;
        let (n, n_files) = (toks.n(), toks.n_files());
        let cuts = opts.resolve(n, n_files);
        let mut reruns = 0;
        let mut pool_cap = opts.capacity.map_or(n / 2 + 8192, |c| c.0);
        let mut unit_cap_scale = 2usize;
        loop {
            let estimate = n_files + unit_cap_scale * (n / cuts.2.max(1) as usize + n / cuts.0.max(1) as usize) + 1024;
            let unit_cap = opts.capacity.map_or(estimate, |c| c.1.saturating_mul(unit_cap_scale / 2));
            let t_setup = Instant::now();
            let trees = CpuTrees::alloc(n, n_files)?;
            let setup = Setup {
                trees: &trees,
                prior: None,
                seeds: Vec::new(),
                opts: opts.clone(),
                cuts,
                stack_words: opts.stack_words,
                threads: pool.threads(),
                recs: Records::new(pool_cap, n + 8192)?,
                unit_cap,
            };
            let run = Run::new(&self.prog, *toks, setup)?;
            let setup_us = t_setup.elapsed().as_secs_f64() * 1e6;
            pool.broadcast(&|id| work(&run, id, pool.abort_flag()))?;
            match self.verdict(&run, &mut pool_cap, &mut unit_cap_scale, &mut reruns)? {
                Verdict::Rerun => continue,
                Verdict::Done => {}
            }
            let t_finish = Instant::now();
            let mut parts = self.finish(run, reruns, pool.threads());
            parts.stats.phase_us.setup = setup_us;
            parts.stats.phase_us.finish = t_finish.elapsed().as_secs_f64() * 1e6;
            return Ok(assemble(trees, parts, n));
        }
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
        toks.validate()?;
        let n = toks.n();
        if n != prior.trees.n || toks.n_files() != prior.trees.n_files {
            return Err("parse_bodies: the tokens are not the ones the earlier pass parsed".into());
        }
        let table = &prior.bodies;
        let units = &table.units.as_slice()[..table.count];
        let seeds: Vec<[u32; 4]> = match select {
            Select::All => units.to_vec(),
            Select::Indices(v) => {
                if let Some(&bad) = v.iter().find(|&&i| i as usize >= table.count) {
                    return Err(format!("body table index {bad} out of range ({} entries)", table.count));
                }
                v.iter().map(|&i| units[i as usize]).collect()
            }
        };
        let sel_tokens: usize = seeds.iter().map(|u| u[1].wrapping_sub(u[0]) as usize).sum();
        let cuts = opts.resolve_bodies(sel_tokens, seeds.len());
        let mut reruns = 0;
        let (mut extra_records, mut unit_cap_scale) = (opts.capacity.map_or(sel_tokens + 1024, |c| c.0), 2usize);
        let threads = pool.threads();
        let keep_blocks = prior.pool.blocks();
        let mut recs = prior.pool;
        loop {
            let estimate = seeds.len() + unit_cap_scale * (sel_tokens / cuts.2.max(1) as usize + 1024);
            let unit_cap = opts.capacity.map_or(estimate, |c| c.1.saturating_mul(unit_cap_scale / 2));
            let t_setup = Instant::now();
            // The pool continues in place; the blocks of the pass before are not touched by a failed attempt.
            let room = extra_records + threads * BLK as usize;
            if !recs.continue_pass(keep_blocks, room) {
                recs = recs.grown(keep_blocks, room)?;
            }
            let setup = Setup {
                trees: &prior.trees,
                prior: Some(Prior { s: &prior.positions.s, n_nodes: prior.ast.n_nodes }),
                seeds: seeds.clone(),
                opts: opts.clone(),
                cuts,
                stack_words: opts.body_stack_words,
                threads,
                recs,
                unit_cap,
            };
            let run = Run::new(&self.prog, *toks, setup)?;
            let setup_us = t_setup.elapsed().as_secs_f64() * 1e6;
            pool.broadcast(&|id| work(&run, id, pool.abort_flag()))?;
            let mut records = extra_records;
            let verdict = self.verdict(&run, &mut records, &mut unit_cap_scale, &mut reruns)?;
            if let Verdict::Rerun = verdict {
                extra_records = records;
                recs = run.recs;
                continue;
            }
            let t_finish = Instant::now();
            let mut parts = self.finish(run, reruns, threads);
            parts.stats.phase_us.setup = setup_us;
            parts.stats.phase_us.finish = t_finish.elapsed().as_secs_f64() * 1e6;
            return Ok(assemble(prior.trees, parts, n));
        }
    }

    /// Parses every body, and then the bodies of items found inside them, until none is left (at most 8 passes, like
    /// the GPU's `Parser::parse_all_bodies`). Returns the result and the number of passes; the errors of all passes
    /// are collected in the result.
    pub fn parse_all_bodies(
        &self,
        pool: &Pool,
        toks: &Tokens,
        mut cpu: CpuSyntax,
        opts: &CpuOptions,
    ) -> Result<(CpuSyntax, usize), String> {
        let (mut passes, mut errors) = (0, Vec::new());
        while passes < 8 && cpu.bodies.count > 0 {
            errors.append(&mut cpu.errors);
            cpu = self.parse_bodies(pool, toks, cpu, Select::All, opts)?;
            passes += 1;
        }
        errors.append(&mut cpu.errors);
        errors.sort_by_key(|e| (e.file, e.token));
        cpu.errors = errors;
        Ok((cpu, passes))
    }

    /// Whether the pass is final or must be rerun with larger capacities.
    fn verdict(
        &self,
        run: &Run,
        pool_cap: &mut usize,
        unit_scale: &mut usize,
        reruns: &mut usize,
    ) -> Result<Verdict, String> {
        if run.recs.overflow.load(Ordering::Relaxed) {
            *pool_cap *= 2;
            *reruns += 1;
            return Ok(Verdict::Rerun);
        }
        if run.queue.overflow.load(Ordering::Relaxed) {
            *unit_scale *= 4;
            *reruns += 1;
            return Ok(Verdict::Rerun);
        }
        if run.unsupported.load(Ordering::Relaxed) {
            return Err("delimiters of different files match across the file boundary; use the GPU path".into());
        }
        Ok(Verdict::Done)
    }

    fn finish(&self, run: Run, reruns: usize, threads: usize) -> Parts {
        let (rows, len) = run.queue.into_rows();
        let units = CpuUnits { rows, len };
        let errors = collect_errors(
            self.program,
            &units,
            run.trees.file_tok.as_slice(),
            run.trees.file_err.as_slice(),
            run.stack_words,
            run.unit_failed.load(Ordering::Relaxed),
        );
        let marks = run.marks.into_inner().unwrap();
        // Diagnostic: `CONCORDE_CPU_MARKS=1` prints the time between the barriers of every pass.
        if std::env::var_os("CONCORDE_CPU_MARKS").is_some() {
            let detail: Vec<String> =
                marks.windows(2).map(|w| format!("{} {:.0}", w[1].0, (w[1].1 - w[0].1).as_secs_f64() * 1e6)).collect();
            eprintln!("[cpu marks us] {}", detail.join(", "));
        }
        let mut ph = PhaseTimes::default();
        for w in marks.windows(2) {
            let us = (w[1].1 - w[0].1).as_secs_f64() * 1e6;
            match w[1].0 {
                "classify" => ph.classify += us,
                "seed" => ph.seed += us,
                "parse" => ph.parse += us,
                "fixup" => ph.fixup += us,
                "scan sums" | "scan" => ph.scan += us,
                "relocate" | "body alloc" => ph.relocate += us,
                _ => ph.bodies += us,
            }
        }
        let (ast, bodies) = (run.arena.into_inner().unwrap(), run.bodies.into_inner().unwrap());
        let busy = std::mem::take(&mut *run.busy.lock().unwrap());
        let stats = CpuStats {
            threads,
            units: units.len(),
            n_nodes: ast.n_nodes,
            n_bodies: bodies.count,
            pool_blocks: run.recs.blocks() as usize,
            reruns,
            cuts: run.cuts,
            worker_busy_us: busy.iter().map(|b| b.0).collect(),
            matching_us: busy.iter().map(|b| b.1).sum(),
            phase_us: ph,
            pc_counts: run.pc_counts.into_inner().unwrap(),
        };
        Parts { ast, bodies, s: run.s, pool: run.recs, errors, units, stats }
    }
}

enum Verdict {
    Rerun,
    Done,
}

fn assemble(trees: CpuTrees, p: Parts, n: usize) -> CpuSyntax {
    CpuSyntax {
        trees,
        ast: p.ast,
        bodies: p.bodies,
        positions: CpuPositions { s: p.s, n },
        errors: p.errors,
        units: p.units,
        stats: p.stats,
        pool: p.pool,
    }
}
