//! Buffers and encoding of one parser pass: the node pool, the unit levels, the node counts and the relocation
//! into the pre-order arena. Shared by the header pass (`parse.rs`) and the body pass (`bodies.rs`).

use crate::isa::*;
use crate::parse::{Ast, PARSE_TG, ParseError, ParseLimits, ParseParams, ParseResult, ParseStats, Parser};
use crate::shaderdefs::NONE;
use crate::tree::{TokenInput, TokenTrees};
use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext, ops, scan};

/// The node pool: struct-of-arrays of records written by the parser threads in creation order.
pub(crate) struct Pool {
    pub cap: usize,
    pub head: GpuBuffer<u32>,
    /// Parent record, `NONE` for roots.
    pub pref: GpuBuffer<u32>,
    /// First token.
    pub tok: GpuBuffer<u32>,
    /// End token (exclusive).
    pub thi: GpuBuffer<u32>,
    pub pay: GpuBuffer<u32>,
    /// Arena position of the record (written by `syn_rec_pos`).
    pub at: GpuBuffer<u32>,
}

impl Pool {
    pub fn new(ctx: &MetalContext, cap: usize) -> Result<Pool, String> {
        let mk = || ctx.alloc_buffer::<u32>(cap);
        Ok(Pool { cap, head: mk()?, pref: mk()?, tok: mk()?, thi: mk()?, pay: mk()?, at: mk()? })
    }

    /// A pool of capacity `cap` holding the first `used` records of `self`.
    pub fn grown(&self, ctx: &MetalContext, cap: usize, used: usize) -> Result<Pool, String> {
        let mut p = Pool::new(ctx, cap)?;
        let used = used.min(self.cap);
        for (dst, src) in [
            (&mut p.head, &self.head),
            (&mut p.pref, &self.pref),
            (&mut p.tok, &self.tok),
            (&mut p.thi, &self.thi),
            (&mut p.pay, &self.pay),
        ] {
            dst.as_mut_slice()[..used].copy_from_slice(&src.as_slice()[..used]);
        }
        Ok(p)
    }

    pub fn bind(&self, batch: &CommandBatch, first: usize) {
        for (i, b) in [&self.head, &self.pref, &self.tok, &self.thi, &self.pay].into_iter().enumerate() {
            batch.set_buffer(first + i, b);
        }
    }
}

/// What a pass leaves behind for the next one.
pub(crate) struct ParseState {
    pub pool: Pool,
    /// Nodes starting at each token, over everything parsed so far (`n + 1` entries).
    pub counts: GpuBuffer<u32>,
    /// Pool chunks handed out so far (`CTL_CHUNK`).
    pub chunks: usize,
}

impl ParseLimits {
    /// Grows the limits a pass outgrew: the record pool (it had `pool_cap` records), the unit queue and, while below
    /// `max_stack_words`, the stack. Whether any grew (then the pass runs again); the caller checks the levels.
    pub(crate) fn grow_after(&mut self, pass: &Pass, pool_cap: usize) -> bool {
        let ctl = pass.ctl.as_slice();
        let (qtail, records) = (ctl[0] as usize, ctl[1] as usize * CHUNK as usize);
        let mut grow = false;
        if records > pool_cap {
            self.pool_cap = (records.next_multiple_of(4096) * 5 / 4).max(pool_cap * 2);
            grow = true;
        }
        if qtail > self.unit_cap {
            self.unit_cap = (qtail + qtail / 4 + 64).max(self.unit_cap * 2);
            grow = true;
        }
        let stack_overflow = pass.uerr.as_slice()[..qtail.min(pass.uerr.len())].iter().any(|e| e[1] == ERR_STACK);
        if stack_overflow && self.stack_words < self.max_stack_words {
            self.stack_words *= 4;
            grow = true;
        }
        grow
    }
}

/// What one parse attempt reads.
#[derive(Clone, Copy)]
pub(crate) struct Inputs<'a> {
    pub trees: &'a TokenTrees,
    pub tokens: &'a TokenInput<'a>,
    pub lim: &'a ParseLimits,
}

/// Buffers of one parse attempt.
pub(crate) struct Pass {
    /// The command buffer's path budget (at most `isa::PATH_MAX`; `isa::DEEP_PATH` for a deep batch) and pool
    /// (`isa::POOL`; `isa::DEEP_POOL` for each command buffer of a deep batch).
    pub path_budget: u32,
    pub pool_budget: u32,
    pub uq: GpuBuffer<[u32; 4]>,
    pub ctl: GpuBuffer<u32>,
    pub lvl: GpuBuffer<u32>,
    pub args: GpuBuffer<u32>,
    pub uerr: GpuBuffer<[u32; 2]>,
    pub ustat: GpuBuffer<[u32; 2]>,
    pub stack: GpuBuffer<u32>,
    /// Nodes starting at each token, over everything parsed so far (`n + 1` entries).
    pub counts: GpuBuffer<u32>,
    /// Exclusive scan of `counts`.
    pub scan: GpuBuffer<u32>,
    pub total: GpuBuffer<u32>,
    pub arena_args: GpuBuffer<u32>,
    pub ast: Ast,
}

impl Pass {
    /// Fills the command buffer's pool (`ctl[CTL_POOL]`) and its path budget (`CTL_LVLMAX`, `CTL_PATH`, which starts
    /// at what the budget leaves of `PATH_MAX`; docs/GPU-SAFETY.md). Called while encoding the first level and, in a
    /// pass of one command buffer, the relocation: the values written before the commit are the ones the command buffer
    /// starts with. The later command buffers of a deep batch arm theirs on the GPU (`syn_fuel_arm`).
    pub(crate) fn arm_fuel(&self) {
        let mut c = self.ctl.reinterpret::<u32>();
        let path0 = crate::isa::PATH_MAX - self.path_budget.min(crate::isa::PATH_MAX);
        c.as_mut_slice()[5..9].copy_from_slice(&[self.pool_budget, 0, path0, 0]);
    }
}

impl Parser {
    pub(crate) fn alloc_pass(&self, ctx: &MetalContext, n_tokens: usize, lim: &ParseLimits) -> Result<Pass, String> {
        self.alloc_pass_levels(ctx, n_tokens, lim, lim.levels)
    }

    /// `alloc_pass` with room for `levels` levels (several passes in one batch: `deep.rs`).
    pub(crate) fn alloc_pass_levels(
        &self,
        ctx: &MetalContext,
        n_tokens: usize,
        lim: &ParseLimits,
        levels: usize,
    ) -> Result<Pass, String> {
        Ok(Pass {
            path_budget: crate::isa::PATH_MAX,
            pool_budget: crate::isa::POOL,
            uq: ctx.alloc_buffer::<[u32; 4]>(lim.unit_cap)?,
            ctl: ctx.alloc_zeroed::<u32>(crate::isa::CTL_WORDS)?,
            lvl: ctx.alloc_buffer::<u32>(levels + 2)?,
            args: ctx.alloc_buffer::<u32>(3 * (levels + 1))?,
            uerr: ctx.alloc_buffer::<[u32; 2]>(lim.unit_cap)?,
            ustat: ctx.alloc_buffer::<[u32; 2]>(lim.unit_cap)?,
            stack: ctx.alloc_buffer::<u32>(lim.unit_cap * lim.stack_words)?,
            counts: ctx.alloc_buffer::<u32>(n_tokens + 1)?,
            scan: ctx.alloc_buffer::<u32>(n_tokens + 1)?,
            total: ctx.alloc_buffer::<u32>(1)?,
            arena_args: ctx.alloc_buffer::<u32>(3)?,
            ast: Ast::alloc(ctx, lim.nodes_cap)?,
        })
    }

    pub(crate) fn params(&self, inp: &Inputs, pool_cap: usize) -> ParseParams {
        let lim = inp.lim;
        ParseParams {
            n_tokens: inp.tokens.n as u32,
            unit_cap: lim.unit_cap as u32,
            pool_cap: pool_cap as u32,
            stack_words: lim.stack_words as u32,
            split_min: lim.split_min,
            level: 0,
            prog_len: self.program.len() as u32,
            sets_len: self.program.sets.len() as u32,
            jt_len: self.program.jump_tables.len() as u32,
            split_big: lim.split_big,
            chunk: lim.chunk,
            pad: 0,
            entry_pc: self.program.entry_pc,
        }
    }

    /// Encodes the unit levels `from..=to` (planning kernel plus parse kernel per level).
    pub(crate) fn encode_levels(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        p: &Pass,
        pool: &Pool,
        inp: &Inputs,
        levels: std::ops::RangeInclusive<usize>,
    ) {
        let mut params = self.params(inp, pool.cap);
        for level in levels {
            if level == inp.lim.levels {
                self.encode_level(ctx, batch, p, pool, inp, level, None);
                break;
            }
            params.level = level as u32;
            self.encode_level(ctx, batch, p, pool, inp, level, Some(&params));
        }
    }

    /// Encodes level `level`: the planning kernel (which closes the level before: `level` runs over everything queued
    /// since), then, with `params`, the parse kernel over it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_level(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        p: &Pass,
        pool: &Pool,
        inp: &Inputs,
        level: usize,
        params: Option<&ParseParams>,
    ) {
        let (trees, tokens) = (inp.trees, inp.tokens);
        if level == 0 {
            p.arm_fuel();
        }
        batch.bind_pipeline(ctx.pipeline("syn_parse_plan"));
        batch.set_buffer(0, &p.lvl);
        batch.set_buffer(1, &p.ctl);
        batch.set_buffer(2, &p.args);
        batch.set_bytes(3, &[level as u32, inp.lim.unit_cap as u32]);
        batch.dispatch_threads(1, 1);
        let Some(params) = params else { return };
        batch.bind_pipeline(ctx.pipeline("syn_parse"));
        batch.set_buffer(0, &trees.class);
        batch.set_buffer(1, tokens.aux);
        batch.set_buffer(2, &trees.tree_match);
        batch.set_buffer(3, &self.prog);
        batch.set_buffer(4, &self.sets);
        batch.set_buffer(5, &p.uq);
        batch.set_buffer(6, &p.ctl);
        batch.set_buffer(7, &p.stack);
        pool.bind(batch, 8);
        batch.set_buffer(13, &p.uerr);
        batch.set_buffer(14, &p.lvl);
        batch.set_buffer(15, &self.jt);
        batch.set_buffer(16, &p.ustat);
        batch.set_bytes(17, params);
        batch.set_buffer(18, tokens.flags);
        batch.dispatch_threadgroups_indirect(&p.args, 3 * level, PARSE_TG);
    }

    /// Counts the nodes starting at each token: `counts` = `prior` (or zeros) plus one per pool record from
    /// `first_rec`; then positions: `scan` = exclusive scan of `counts`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_counts(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        p: &Pass,
        pool: &Pool,
        prior: Option<&GpuBuffer<u32>>,
        first_rec: usize,
        n: usize,
    ) -> Result<(), String> {
        match prior {
            Some(c) => ops::encode_copy_u32(ctx, batch, c, &p.counts, n + 1)?,
            None => ops::encode_fill_u32(ctx, batch, &p.counts, n + 1, 0)?,
        }
        let pcap = pool.cap as u32;
        batch.bind_pipeline(ctx.pipeline("syn_arena_plan"));
        batch.set_buffer(0, &p.ctl);
        batch.set_buffer(1, &p.arena_args);
        batch.set_bytes(2, &pcap);
        batch.dispatch_threads(1, 1);
        batch.bind_pipeline(ctx.pipeline("syn_count_records"));
        batch.set_buffer(0, &pool.head);
        batch.set_buffer(1, &pool.tok);
        batch.set_buffer(2, &p.counts);
        batch.set_buffer(3, &p.ctl);
        batch.set_bytes(4, &[pcap, first_rec as u32]);
        batch.dispatch_threadgroups_indirect(&p.arena_args, 0, 256);
        scan::encode_scan_u32_total(ctx, batch, &p.counts, &p.scan, &p.total, n + 1)
    }

    /// Scatters the pool records to their pre-order positions.
    pub(crate) fn encode_relocate(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        p: &Pass,
        pool: &Pool,
        ast: &Ast,
        nodes_cap: usize,
    ) {
        let pcap = pool.cap as u32;
        let caps = [pcap, nodes_cap as u32];
        batch.bind_pipeline(ctx.pipeline("syn_rec_pos"));
        batch.set_buffer(0, &pool.head);
        batch.set_buffer(1, &pool.pref);
        batch.set_buffer(2, &pool.tok);
        batch.set_buffer(3, &p.scan);
        batch.set_buffer(4, &pool.at);
        batch.set_buffer(5, &p.ctl);
        batch.set_bytes(6, &pcap);
        batch.dispatch_threadgroups_indirect(&p.arena_args, 0, 256);
        batch.bind_pipeline(ctx.pipeline("syn_relocate"));
        for (i, b) in [&pool.head, &pool.pref, &pool.tok, &pool.thi, &pool.pay, &pool.at].into_iter().enumerate() {
            batch.set_buffer(i, b);
        }
        batch.set_buffer(6, &p.scan);
        for (i, b) in [&ast.head, &ast.parent, &ast.size, &ast.tok_lo, &ast.tok_hi, &ast.payload, &ast.rec]
            .into_iter()
            .enumerate()
        {
            batch.set_buffer(7 + i, b);
        }
        batch.set_buffer(14, &p.ctl);
        batch.set_bytes(15, &caps);
        batch.dispatch_threadgroups_indirect(&p.arena_args, 0, 256);
    }

    /// Runs one pass in a single command batch: `encode_init`, every unit level, the node counts (on top of `prior`, from record `first_rec`), the scan and
    /// the relocation. Returns the GPU time in ms.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_pass(
        &self,
        ctx: &MetalContext,
        pass: &Pass,
        pool: &Pool,
        inp: &Inputs,
        encode_init: impl Fn(&CommandBatch) -> Result<(), String>,
        prior: Option<&GpuBuffer<u32>>,
        first_rec: usize,
    ) -> Result<f64, String> {
        let (lim, n) = (inp.lim, inp.tokens.n);
        let b = ctx.begin_batch()?;
        encode_init(&b)?;
        self.encode_levels(ctx, &b, pass, pool, inp, 0..=lim.levels);
        self.encode_counts(ctx, &b, pass, pool, prior, first_rec, n)?;
        self.encode_relocate(ctx, &b, pass, pool, &pass.ast, lim.nodes_cap);
        let ms = b.commit_and_wait()?;
        Self::check_fuel(pass, Some(ms))?;
        Ok(ms)
    }

    /// `Err` if a kernel loop of the pass ran out of fuel (GPU safety, docs/GPU-SAFETY.md): a record chain walk
    /// (`ctl[CTL_FUEL]`), a unit's budget (`ERR_FUEL`) or the command buffer's pool (`ctl[CTL_POOL]` emptied, also when
    /// a unit ran out of the path budget). Running out is never a syntax error. `CONCORDE_SYN_FUEL=1` prints what the
    /// command buffer took of both, and its GPU time (`gpu_ms`): divided by the path, an upper bound on what one step
    /// of the critical path costs on real input.
    pub(crate) fn check_fuel(pass: &Pass, gpu_ms: Option<f64>) -> Result<(), String> {
        let ctl = pass.ctl.as_slice();
        let budget = pass.path_budget.min(crate::isa::PATH_MAX);
        let path = (ctl[7] as u64 + ctl[6] as u64).saturating_sub((crate::isa::PATH_MAX - budget) as u64);
        if std::env::var_os("CONCORDE_SYN_FUEL").is_some() {
            // The command buffers of a deep batch before the last (`syn_fuel_arm`).
            let used0 = crate::isa::CTL_USED0 as usize;
            for k in 0..crate::isa::CTL_SLOTS as usize {
                let (p, left) = (ctl[used0 + 2 * k], ctl[used0 + 2 * k + 1]);
                if p == 0 && left == 0 {
                    break;
                }
                let p = (p as u64).saturating_sub((crate::isa::PATH_MAX - budget) as u64);
                eprintln!(
                    "[syntax fuel] command buffer {k}: path {p} of {budget} steps, {left} steps of its pool left"
                );
            }
            eprintln!(
                "[syntax fuel] path {path} of {budget} steps (the longest unit of each level, added up), pool {} of {} \
                 steps taken, longest record chain {} of {} links, {}",
                pass.pool_budget - ctl[5].min(pass.pool_budget),
                pass.pool_budget,
                ctl[8],
                crate::isa::REC_WALK_MAX,
                gpu_ms.map_or(String::new(), |ms| format!(
                    "{ms:.2} ms of GPU: at most {:.0} ns per path step",
                    ms * 1e6 / path.max(1) as f64
                ))
            );
        }
        if ctl[4] != 0 {
            return Err(format!(
                "{} {} record chain walks ran out of fuel (syn_rec_pos, syn_deep_queue)",
                crate::deep::FUEL_ERR,
                ctl[4]
            ));
        }
        let units = (ctl[0] as usize).min(pass.uerr.len());
        let out = pass.uerr.as_slice()[..units].iter().filter(|e| e[0] != NONE && e[1] & !0xFFF == ERR_FUEL).count();
        if out != 0 || ctl[5] == 0 {
            return Err(format!(
                "{} the parser ran out of fuel ({out} units out of their budget of at most {} instructions; command \
                 buffer pool {} of {} steps left; path budget {path} of {budget} steps used)",
                crate::deep::FUEL_ERR,
                crate::isa::UNIT_FUEL_MAX,
                ctl[5],
                pass.pool_budget,
            ));
        }
        Ok(())
    }

    /// Only the arena was too small (the pool and the positions are intact): scatters the records again, into an arena
    /// of the node count plus an eighth.
    pub(crate) fn relocate_again(
        &self,
        ctx: &MetalContext,
        pass: &mut Pass,
        pool: &Pool,
        lim: &mut ParseLimits,
    ) -> Result<(), String> {
        let total = pass.total.as_slice()[0] as usize;
        lim.nodes_cap = total + total / 8;
        pass.ast = Ast::alloc(ctx, lim.nodes_cap)?;
        let b = ctx.begin_batch()?;
        pass.arm_fuel();
        self.encode_relocate(ctx, &b, pass, pool, &pass.ast, lim.nodes_cap);
        b.commit_and_wait()?;
        Ok(())
    }

    /// The result of a pass that fit its limits: the arena, the errors and the state the next pass builds on.
    pub(crate) fn finish(
        &self,
        pass: Pass,
        pool: Pool,
        trees: &TokenTrees,
        gpu_ms: f64,
        retries: usize,
        lim: ParseLimits,
    ) -> Result<ParseResult, String> {
        Self::check_fuel(&pass, Some(gpu_ms))?;
        let lvl = pass.lvl.as_slice();
        let ctl = pass.ctl.as_slice();
        let (units, chunks) = (ctl[0] as usize, ctl[1] as usize);
        let errors = self.collect_errors(&pass, trees, units, &lim);
        let n_nodes = pass.total.as_slice()[0] as usize;
        let mut ast = pass.ast;
        ast.n_nodes = n_nodes;
        let stats = ParseStats {
            gpu_ms,
            units,
            level_bounds: lvl.to_vec(),
            unit_steps: (0..units.min(lim.unit_cap))
                .map(|u| (pass.ustat.as_slice()[u][0], pass.uq.as_slice()[u][0], pass.uq.as_slice()[u][1]))
                .collect(),
            max_stack_words: pass.ustat.as_slice()[..units.min(lim.unit_cap)].iter().map(|s| s[1]).max().unwrap_or(0),
            levels_used: (0..=lim.levels).filter(|&l| l < lvl.len() - 1 && lvl[l + 1] > lvl[l]).count(),
            pool_used: chunks * CHUNK as usize,
            retries,
            limits: Some(lim),
            on_cpu: false,
        };
        let counts = pass.counts;
        Ok(ParseResult { ast, errors, stats, state: Some(ParseState { pool, counts, chunks }) })
    }

    pub(crate) fn collect_errors(
        &self,
        pass: &Pass,
        trees: &TokenTrees,
        units: usize,
        lim: &ParseLimits,
    ) -> Vec<ParseError> {
        let file_of = |tok: u32| {
            let ft = trees.file_tok.as_slice();
            ft.partition_point(|&s| s <= tok).saturating_sub(1).min(trees.n_files.saturating_sub(1))
        };
        let mut errors = Vec::new();
        for (f, e, balance) in trees.errors() {
            let what = if balance { "unbalanced delimiters" } else { "unmatched or mismatched delimiter" };
            errors.push(ParseError {
                unit: usize::MAX,
                unit_range: (0, 0),
                file: f,
                token: e,
                message: what.to_string(),
            });
        }
        for (unit, e) in pass.uerr.as_slice()[..units.min(lim.unit_cap)].iter().enumerate() {
            let [pos, code] = *e;
            if pos == NONE {
                continue;
            }
            let message = match code {
                ERR_STACK => format!("parser stack limit of {} words exceeded", lim.stack_words),
                ERR_EMPTY_NODE => "internal: node covers no token".to_string(),
                ERR_WRAP => "internal: nothing to wrap".to_string(),
                ERR_EOF_NODE => "unexpected end of input".to_string(),
                ERR_SKIPG | ERR_ENTER | ERR_EXIT => "unbalanced or unexpected delimiter".to_string(),
                ERR_SKIPX => "expected an expression".to_string(),
                ERR_POOL | ERR_QUEUE => "internal: capacity overflow".to_string(),
                f if f & 0xFFF0_0000 == ERR_FUEL => {
                    format!(
                        "{} {} (out of its instruction budget)",
                        crate::cpu::NO_PROGRESS,
                        self.program.describe(f & 0xF_FFFF)
                    )
                }
                pc => self.program.describe(pc),
            };
            let q = pass.uq.as_slice()[unit];
            let file = file_of(crate::cpu::errors::at_unit(pos, q[0], q[1]));
            errors.push(ParseError { unit, unit_range: (q[0], q[1]), file, token: pos, message });
        }
        errors.sort_by_key(|e| (e.file, e.token));
        errors
    }
}
