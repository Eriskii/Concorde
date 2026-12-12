//! Bodies on demand: the body table and the second parser pass.
//!
//! The body table lists every opaque body leaf of an arena that has not been parsed yet (`FN_BODY`, `CONST_INIT`,
//! `ARRAY_LEN`, `DISCR`, `CONST_ARG`) as a unit descriptor `[tok_lo, tok_hi, owner_record, entry]`, in arena order.
//! The owner is the leaf; the unit's root node becomes its only child. A driver picks the entries it needs
//! (bodies reachable from `main`, say) and `Parser::parse_bodies` parses exactly those: it appends the new nodes to
//! the node pool of the earlier pass and relocates everything into one pre-order arena in which each parsed body
//! sits inside its leaf. Items inside bodies (functions, impls, ...) come out as ordinary item nodes whose own
//! bodies are again opaque leaves: they show up in the next table.

use crate::isa::*;
use crate::parse::{Ast, ParseLimits, ParseResult, Parser};
use crate::pass::{Inputs, Pass};
use crate::tree::{TokenInput, TokenTrees};
use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext, compact};

pub struct BodyTable {
    /// Arena index of each unparsed body leaf (ascending).
    pub nodes: GpuBuffer<u32>,
    /// Unit descriptors, parallel to `nodes`.
    pub units: GpuBuffer<[u32; 4]>,
    /// `count[0]` = number of bodies. Valid after the batch completed.
    pub count: GpuBuffer<u32>,
}

impl BodyTable {
    pub fn len(&self) -> usize {
        self.count.as_slice()[0] as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Which table entries a body pass parses.
#[derive(Clone, Copy)]
pub enum Select<'a> {
    All,
    /// Indices into the table (each at most once).
    Indices(&'a [u32]),
}

/// Encodes the body table of `ast` into `batch`.
pub fn encode_body_table(ctx: &MetalContext, batch: &CommandBatch, ast: &Ast) -> Result<BodyTable, String> {
    let n = ast.n_nodes;
    let flags = ctx.alloc_buffer::<u32>(n)?;
    let nodes = ctx.alloc_buffer::<u32>(n)?;
    let units = ctx.alloc_buffer::<[u32; 4]>(n)?;
    let count = ctx.alloc_buffer::<u32>(1)?;
    let n32 = n as u32;
    batch.bind_pipeline(ctx.pipeline("syn_body_flags"));
    batch.set_buffer(0, &ast.head);
    batch.set_buffer(1, &ast.size);
    batch.set_buffer(2, &flags);
    batch.set_bytes(3, &n32);
    batch.dispatch_threads(n, 256);
    compact::encode_select_indices(ctx, batch, &flags, &nodes, &count, n)?;
    batch.bind_pipeline(ctx.pipeline("syn_body_units"));
    batch.set_buffer(0, &nodes);
    batch.set_buffer(1, &ast.head);
    batch.set_buffer(2, &ast.tok_lo);
    batch.set_buffer(3, &ast.tok_hi);
    batch.set_buffer(4, &ast.rec);
    batch.set_buffer(5, &count);
    batch.set_buffer(6, &units);
    batch.dispatch_threads(n, 256);
    Ok(BodyTable { nodes, units, count })
}

/// Builds the body table in its own batch and waits for it. Returns the table and the GPU time in ms.
pub fn build_body_table(ctx: &MetalContext, ast: &Ast) -> Result<(BodyTable, f64), String> {
    let batch = ctx.begin_batch()?;
    let table = encode_body_table(ctx, &batch, ast)?;
    let ms = batch.commit_and_wait()?;
    Ok((table, ms))
}

impl ParseLimits {
    /// Limits for a body pass over `k` units covering `tokens` tokens.
    pub fn for_bodies(tokens: usize, k: usize, base_pool_records: usize) -> Self {
        let env = |k: &str, d: u32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let unit_cap = k + tokens / 12 + 64;
        let nodes_cap_extra = tokens * 3 / 4 + 1024;
        ParseLimits {
            unit_cap,
            pool_cap: base_pool_records + nodes_cap_extra + unit_cap * CHUNK as usize,
            nodes_cap: 0,
            stack_words: env("CONCORDE_SYN_BODY_STACK", 192) as usize,
            max_stack_words: crate::parse::MAX_STACK_WORDS,
            split_min: 256,
            split_big: env("CONCORDE_SYN_BODY_SPLIT_BIG", 16),
            chunk: env("CONCORDE_SYN_BODY_CHUNK", 8),
            levels: 16,
        }
    }
}

impl Parser {
    /// Parses the selected entries of `table` (built from `prior.ast`) and returns the merged result. `lim` of
    /// `None` picks limits from the size of the selection; capacity overflows are retried with larger ones.
    #[allow(clippy::too_many_arguments)]
    pub fn parse_bodies(
        &self,
        ctx: &MetalContext,
        trees: &TokenTrees,
        tokens: &TokenInput,
        prior: ParseResult,
        table: &BodyTable,
        select: Select,
        lim: Option<ParseLimits>,
    ) -> Result<ParseResult, String> {
        let mut state = prior.state.ok_or("parse_bodies needs the result of a parse (state was dropped)")?;
        let count = table.len();
        let units = table.units.as_slice();
        let (k, sel_buf) = match select {
            Select::All => (count, None),
            Select::Indices(v) => {
                if let Some(&bad) = v.iter().find(|&&i| i as usize >= count) {
                    return Err(format!("body table index {bad} out of range ({count} entries)"));
                }
                (v.len(), Some(ctx.upload_slice(v)?))
            }
        };
        let sel_tokens: usize = match select {
            Select::All => units[..count].iter().map(|u| (u[1] - u[0]) as usize).sum(),
            Select::Indices(v) => v.iter().map(|&i| (units[i as usize][1] - units[i as usize][0]) as usize).sum(),
        };
        let base_total = prior.ast.n_nodes;
        let mut lim = lim.unwrap_or_else(|| ParseLimits::for_bodies(sel_tokens, k, state.chunks * CHUNK as usize));
        lim.nodes_cap = lim.nodes_cap.max(base_total + sel_tokens * 3 / 4 + 1024);
        let n = tokens.n;
        let mut retries = 0;
        let t_start = std::time::Instant::now();
        loop {
            if state.pool.cap < lim.pool_cap {
                state.pool = state.pool.grown(ctx, lim.pool_cap, state.chunks * CHUNK as usize)?;
            }
            let t_pool = t_start.elapsed().as_secs_f64() * 1e3;
            let mut pass: Pass = self.alloc_pass(ctx, n, &lim)?;
            let t_alloc = t_start.elapsed().as_secs_f64() * 1e3;
            pass.ctl.as_mut_slice()[1] = state.chunks as u32;
            let inp = Inputs { trees, tokens, lim: &lim };
            let p = [k as u32, sel_buf.is_some() as u32];
            let dummy = ctx.alloc_buffer::<u32>(1)?;
            let init = |b: &CommandBatch| -> Result<(), String> {
                b.bind_pipeline(ctx.pipeline("syn_body_queue"));
                b.set_buffer(0, &table.units);
                b.set_buffer(1, sel_buf.as_ref().unwrap_or(&dummy));
                b.set_buffer(2, &pass.uq);
                b.set_buffer(3, &pass.ctl);
                b.set_buffer(4, &pass.lvl);
                b.set_bytes(5, &p);
                b.dispatch_threads(k.max(1), 64);
                Ok(())
            };
            let first_rec = state.chunks * CHUNK as usize;
            let gpu_ms = self.run_pass(ctx, &pass, &state.pool, &inp, init, Some(&state.counts), first_rec)?;
            if std::env::var_os("CONCORDE_SYN_TIMING").is_some() {
                eprintln!(
                    "[timing] pool {t_pool:.2} ms, alloc until {t_alloc:.2} ms, batch done at {:.2} ms (gpu {gpu_ms:.2})",
                    t_start.elapsed().as_secs_f64() * 1e3
                );
            }
            let ctl = pass.ctl.as_slice();
            let (qtail, chunks) = (ctl[0] as usize, ctl[1] as usize);
            let lvl = pass.lvl.as_slice();
            let leftover = lvl[lim.levels + 1].saturating_sub(lvl[lim.levels]);
            let mut grow = false;
            if chunks * CHUNK as usize > state.pool.cap {
                lim.pool_cap = ((chunks * CHUNK as usize).next_multiple_of(4096) * 5 / 4).max(state.pool.cap * 2);
                grow = true;
            }
            if qtail > lim.unit_cap {
                lim.unit_cap = (qtail + qtail / 4 + 64).max(lim.unit_cap * 2);
                grow = true;
            }
            if leftover > 0 {
                lim.levels *= 2;
                grow = true;
            }
            let stack_overflow = pass.uerr.as_slice()[..qtail.min(pass.uerr.len())].iter().any(|e| e[1] == ERR_STACK);
            if stack_overflow && lim.stack_words < lim.max_stack_words {
                lim.stack_words *= 4;
                grow = true;
            }
            let total = pass.total.as_slice()[0] as usize;
            if total > lim.nodes_cap && !grow {
                lim.nodes_cap = total + total / 8;
                let mut pass = pass;
                pass.ast = Ast::alloc(ctx, lim.nodes_cap)?;
                let b = ctx.begin_batch()?;
                pass.arm_fuel();
                self.encode_relocate(ctx, &b, &pass, &state.pool, &pass.ast, lim.nodes_cap);
                b.commit_and_wait()?;
                return self.finish(pass, state.pool, trees, qtail, chunks, gpu_ms, retries + 1, lim);
            }
            if grow && retries < 10 {
                retries += 1;
                continue;
            }
            if grow {
                return Err(format!("parser capacities still exceeded after {retries} retries: {lim:?}"));
            }
            return self.finish(pass, state.pool, trees, qtail, chunks, gpu_ms, retries, lim);
        }
    }

    /// Parses every body, and then the bodies of items found inside them, until none is left. Returns the result
    /// and the number of passes; the errors of all passes are collected in the result.
    pub fn parse_all_bodies(
        &self,
        ctx: &MetalContext,
        trees: &TokenTrees,
        tokens: &TokenInput,
        res: ParseResult,
    ) -> Result<(ParseResult, usize), String> {
        self.parse_all_bodies_from(ctx, trees, tokens, res, 0)
    }

    /// `parse_all_bodies` after `done` body passes already ran (`deep.rs`): at most 8 in all.
    pub(crate) fn parse_all_bodies_from(
        &self,
        ctx: &MetalContext,
        trees: &TokenTrees,
        tokens: &TokenInput,
        mut res: ParseResult,
        done: usize,
    ) -> Result<(ParseResult, usize), String> {
        let mut passes = done;
        let mut errors = Vec::new();
        while passes < 8 {
            let (table, _) = build_body_table(ctx, &res.ast)?;
            if table.is_empty() {
                break;
            }
            errors.append(&mut res.errors);
            res = self.parse_bodies(ctx, trees, tokens, res, &table, Select::All, None)?;
            passes += 1;
        }
        errors.append(&mut res.errors);
        errors.sort_by_key(|e| (e.file, e.token));
        res.errors = errors;
        Ok((res, passes))
    }
}
