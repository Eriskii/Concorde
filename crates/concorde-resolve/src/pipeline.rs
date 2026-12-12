//! The header resolution pipeline: one command buffer (plus continuations for long import chains).
//!
//! 1. select item and path nodes from the arena, 2. classify items and number defs / imports / entries (scans),
//! 3. def table, containers, visibilities, 4. name table entries, 5. import records and globs, 6. sort and segment,
//! 7. the import fixpoint in unrolled rounds, 8. header paths (`paths.rs`).

use crate::consts::{slot, st};
use crate::gpu::Gpu;
use crate::input::ResolveInput;
use crate::rounds::{ROUNDS, bind_tab, encode_paths, encode_rounds};
use crate::tables::{Limits, Resolved, bits};
use concorde_gpu::{GpuBuffer, Len, MetalContext, PendingBatch, ops, radix, scan};
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct SelParams {
    has_dead: u32,
    items_cap: u32,
    paths_cap: u32,
    pad: u32,
}

/// Resolves the headers of everything in `input`: defs, containers, name tables, imports. Repeats with larger
/// work-list capacities if one overflowed.
pub fn resolve_headers(ctx: &MetalContext, input: &ResolveInput) -> Result<Resolved, String> {
    resolve_from(ctx, input, Limits::for_nodes(input.arena.head.len()), 0)
}

/// The retries of `resolve_headers` from `retry` on, with capacities `lim`.
fn resolve_from(ctx: &MetalContext, input: &ResolveInput, mut lim: Limits, first: usize) -> Result<Resolved, String> {
    for retry in first..4 {
        let mut r = run(ctx, input, lim)?;
        r.stats.retries = retry;
        if verdict(&r)? {
            return Ok(r);
        }
        lim = lim.doubled();
    }
    Err("resolver work lists still overflow after 4 retries".into())
}

/// Whether a finished run fits its work lists (`false`: run again with larger ones); an error if a loop ran out of
/// fuel.
fn verdict(r: &Resolved) -> Result<bool, String> {
    // Bit 256 of the import overflow word is `res_imp_emit` running out of fuel.
    let xp = r.explicit_pre.as_slice()[r.n_crates];
    let fuel = r.status.as_slice()[st::FUEL] + (xp & 256 != 0) as u32;
    if fuel != 0 {
        return Err(format!("resolver: {fuel} kernel threads ran out of loop fuel (consts::fuel)"));
    }
    Ok(r.status.as_slice()[st::OVERFLOW] | (xp != 0) as u32 == 0)
}

/// `resolve_headers` with its first command buffer committed and not waited for (`resolve_headers_begin`), so the
/// caller can commit work that reads the resolver's tables right behind it on the queue (the header pass and
/// collect, `concorde-front`), with no CPU gap between them.
#[must_use = "a begun resolution must be finished before its tables are read"]
pub struct ResolveBegun {
    pending: Option<PendingBatch>,
    lim: Limits,
    t0: Instant,
}

/// Allocates the tables of a resolution, encodes its first command buffer (selection to header paths, with the first
/// rounds of the import fixpoint) and commits it. The tables are valid after `ResolveBegun::finish`.
pub fn resolve_headers_begin(ctx: &MetalContext, input: &ResolveInput) -> Result<(Resolved, ResolveBegun), String> {
    resolve_headers_begin_reserved(ctx, input, None)
}

/// `resolve_headers_begin` with the limit-sized tables taken from `reserve` where they fit (`crate::reserve`: made
/// ahead and made resident while the CPU still works, so the first command buffer does not wait for them).
pub fn resolve_headers_begin_reserved(
    ctx: &MetalContext,
    input: &ResolveInput,
    reserve: Option<crate::reserve::Reserve>,
) -> Result<(Resolved, ResolveBegun), String> {
    let lim = Limits::for_nodes(input.arena.head.len());
    let (r, pending, t0) = begin(ctx, input, lim, reserve)?;
    Ok((r, ResolveBegun { pending, lim, t0 }))
}

impl ResolveBegun {
    /// Waits for the first command buffer and does the rest of `resolve_headers` (more import rounds, the lenient
    /// pass, a retry with larger work lists). Returns the final tables and whether they are the first command
    /// buffer's: only then is work committed behind it valid (otherwise later buffers rewrote the header path table,
    /// or a retry made new tables, and that work must be done again).
    pub fn finish(self, ctx: &MetalContext, input: &ResolveInput, r: Resolved) -> Result<(Resolved, bool), String> {
        let (r, more) = finish(ctx, input, r, self.pending, self.t0)?;
        if verdict(&r)? {
            return Ok((r, !more));
        }
        Ok((resolve_from(ctx, input, self.lim.doubled(), 1)?, false))
    }

    /// Waits for what was committed, for a caller that fails before `finish`.
    pub fn abandon(self) {
        if let Some(p) = self.pending {
            let _ = p.wait();
        }
    }
}

fn total_buf(ctx: &MetalContext) -> Result<GpuBuffer<u32>, String> {
    ctx.alloc_zeroed(1)
}

/// Stage after which to stop (`CONCORDE_RESOLVE_STOP=1..8`, benchmarks only; 0 = run everything).
fn stop_stage() -> usize {
    std::env::var("CONCORDE_RESOLVE_STOP").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn run(ctx: &MetalContext, input: &ResolveInput, lim: Limits) -> Result<Resolved, String> {
    let (r, pending, t0) = begin(ctx, input, lim, None)?;
    finish(ctx, input, r, pending, t0).map(|(r, _)| r)
}

/// Allocates and encodes the first command buffer and commits it; `None` if `CONCORDE_RESOLVE_STOP` ended the run
/// (already waited for).
fn begin(
    ctx: &MetalContext,
    input: &ResolveInput,
    lim: Limits,
    reserve: Option<crate::reserve::Reserve>,
) -> Result<(Resolved, Option<PendingBatch>, Instant), String> {
    let t_alloc = Instant::now();
    let mut r = Resolved::alloc_from(ctx, input, lim, reserve)?;
    r.stats.alloc_ms = t_alloc.elapsed().as_secs_f64() * 1e3;
    let stop = stop_stage();
    let a = input.arena;
    let nc = r.n_crates;
    let nc32 = nc as u32;
    if let Len::Host(n) = a.n_nodes {
        r.counts.as_mut_slice()[slot::NODES] = n as u32;
    }
    let t0 = Instant::now();
    let batch = ctx.begin_batch()?;
    let g = Gpu { ctx, batch: &batch, counts: &r.counts, args: &r.args };
    let dead = input.dead.unwrap_or(&r.dummy);
    let (tok_ctx, ctx_crate) = match input.hygiene {
        Some(h) => (h.tok_ctx, h.ctx_crate),
        None => (&r.dummy, &r.dummy2),
    };
    let params = r.params;

    // ---- 1. select ------------------------------------------------------------------------------------------
    let n_blocks_cap = a.head.len().div_ceil(1024) + 1;
    let bc_items = ctx.alloc_buffer::<u32>(n_blocks_cap)?;
    let bc_paths = ctx.alloc_buffer::<u32>(n_blocks_cap)?;
    let (t_items, t_paths) = (total_buf(ctx)?, total_buf(ctx)?);
    g.single("res_init", |b| {
        b.set_buffer(0, &r.counts);
        match a.n_nodes {
            Len::Device { count, at, .. } => {
                b.set_buffer_offset(1, count, at * 4);
                b.set_bytes(2, &1u32);
            }
            Len::Host(_) => {
                b.set_buffer(1, &r.dummy);
                b.set_bytes(2, &0u32);
            }
        }
    });
    g.plan();
    let sel = SelParams { has_dead: params.has_dead, items_cap: lim.items as u32, paths_cap: lim.paths as u32, pad: 0 };
    g.dispatch("res_sel_count", slot::BLOCKS, |b| {
        b.set_buffer(0, a.head);
        b.set_buffer(1, a.parent);
        b.set_buffer(2, dead);
        b.set_buffer(3, &bc_items);
        b.set_buffer(4, &bc_paths);
        b.set_bytes(5, &sel);
        b.set_buffer_offset(29, &r.counts, slot::NODES * 4);
    });
    let blocks = Len::device_at(&r.counts, slot::BLOCKS, n_blocks_cap);
    scan::encode_scan_u32_total(ctx, &batch, &bc_items, &bc_items, &t_items, blocks)?;
    scan::encode_scan_u32_total(ctx, &batch, &bc_paths, &bc_paths, &t_paths, blocks)?;
    g.collect(&[(slot::ITEMS, &t_items, 0), (slot::PATHS, &t_paths, 0)]);
    g.plan();
    g.dispatch("res_sel_emit", slot::BLOCKS, |b| {
        b.set_buffer(0, a.head);
        b.set_buffer(1, a.parent);
        b.set_buffer(2, dead);
        b.set_buffer(3, &bc_items);
        b.set_buffer(4, &bc_paths);
        b.set_buffer(5, &r.inode);
        b.set_buffer(6, &r.pnode);
        b.set_bytes(7, &sel);
        b.set_buffer(8, &r.status);
        b.set_buffer_offset(29, &r.counts, slot::NODES * 4);
    });

    if stop == 1 {
        r.stats.gpu_ms.push(batch.commit_and_wait()?);
        r.stats.wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        return Ok((r, None, t0));
    }
    // ---- 2. classify and number ---------------------------------------------------------------------------------
    g.dispatch("res_classify", slot::ITEMS, |b| {
        b.set_buffer(0, a.head);
        b.set_buffer(1, a.parent);
        b.set_buffer(2, a.size);
        b.set_buffer(3, a.payload);
        b.set_buffer(4, &r.inode);
        b.set_buffer(5, &r.crates);
        b.set_buffer(6, &r.wk);
        b.set_buffer(7, &r.iflags);
        b.set_buffer(8, &r.ipar);
        b.set_buffer(9, &r.s_def);
        b.set_buffer(10, &r.s_imp);
        b.set_buffer(11, &r.s_ent);
        b.set_bytes(12, &params);
        b.set_buffer(13, &r.status);
    });
    let items = Len::device_at(&r.counts, slot::ITEMS, lim.items);
    let (t_def, t_imp, t_ent) = (total_buf(ctx)?, total_buf(ctx)?, total_buf(ctx)?);
    scan::encode_scan_u32_total(ctx, &batch, &r.s_def, &r.s_def, &t_def, items)?;
    scan::encode_scan_u32_total(ctx, &batch, &r.s_imp, &r.s_imp, &t_imp, items)?;
    scan::encode_scan_u32_total(ctx, &batch, &r.s_ent, &r.s_ent, &t_ent, items)?;
    g.collect(&[
        (slot::DEFS, &t_def, 0),
        (slot::IMP_REAL, &t_imp, 0),
        (slot::ENTRIES, &t_ent, 0),
        (slot::IMPORTS, &t_imp, nc32),
    ]);
    g.plan();

    if stop == 2 {
        r.stats.gpu_ms.push(batch.commit_and_wait()?);
        r.stats.wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        return Ok((r, None, t0));
    }
    // ---- 3. defs, containers, visibility ---------------------------------------------------------------------
    g.dispatch("res_def_scatter", slot::ITEMS, |b| {
        b.set_buffer(0, a.head);
        b.set_buffer(1, a.parent);
        b.set_buffer(2, a.size);
        b.set_buffer(3, a.payload);
        b.set_buffer(4, &r.inode);
        b.set_buffer(5, &r.crates);
        b.set_buffer(6, &r.cname);
        b.set_buffer(7, &r.wk);
        b.set_buffer(8, &r.iflags);
        b.set_buffer(9, &r.ipar);
        b.set_buffer(10, &r.s_def);
        b.set_buffer(11, &r.dnode);
        b.set_buffer(12, &r.dinfo);
        b.set_bytes(13, &params);
        b.set_buffer(14, &r.status);
    });
    g.dispatch("res_def_parent", slot::DEFS, |b| {
        b.set_buffer(0, a.head);
        b.set_buffer(1, a.parent);
        b.set_buffer(2, a.size);
        b.set_buffer(3, &r.dnode);
        b.set_buffer(4, &r.dinfo);
        b.set_buffer(5, &r.crates);
        b.set_buffer(6, &r.mf_file);
        b.set_buffer(7, &r.mf_decl);
        b.set_buffer(8, &r.d0);
        b.set_buffer(9, &r.s_cont);
        b.set_bytes(10, &params);
        b.set_buffer(11, &r.status);
    });
    let defs = Len::device_at(&r.counts, slot::DEFS, lim.defs);
    let t_cont = total_buf(ctx)?;
    scan::encode_scan_u32_total(ctx, &batch, &r.s_cont, &r.s_cont, &t_cont, defs)?;
    g.collect(&[(slot::CONTS, &t_cont, 0)]);
    g.plan();
    g.dispatch("res_def_module", slot::DEFS, |b| {
        b.set_buffer(0, &r.d0);
        b.set_buffer(1, &r.s_cont);
        b.set_buffer(2, &r.crates);
        b.set_buffer(3, &r.d1);
        b.set_buffer(4, &r.cont_def);
        b.set_buffer(5, &r.cinfo);
        b.set_bytes(6, &params);
        b.set_buffer(7, &r.status);
    });
    g.threads("res_croot", nc, |b| {
        b.set_buffer(0, &r.dnode);
        b.set_buffer(1, &r.d1);
        b.set_buffer(2, &r.crates);
        b.set_buffer(3, &r.croot);
        b.set_buffer(4, &r.croot_def);
        b.set_bytes(5, &params);
        b.set_buffer_offset(30, &r.counts, slot::DEFS * 4);
    });
    g.dispatch("res_def_vis", slot::DEFS, |b| {
        b.set_buffer(0, a.head);
        b.set_buffer(1, a.parent);
        b.set_buffer(2, a.size);
        b.set_buffer(3, a.payload);
        b.set_buffer(4, &r.d0);
        b.set_buffer(5, &r.d1);
        b.set_buffer(6, &r.cinfo);
        b.set_buffer(7, &r.croot);
        b.set_buffer(8, &r.dvis);
        b.set_buffer(9, &r.status);
    });

    if stop == 3 {
        r.stats.gpu_ms.push(batch.commit_and_wait()?);
        r.stats.wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        return Ok((r, None, t0));
    }
    // ---- 4. entries of items -------------------------------------------------------------------------------------
    g.dispatch("res_ent_items", slot::ITEMS, |b| {
        b.set_buffer(0, a.head);
        b.set_buffer(1, a.parent);
        b.set_buffer(2, a.size);
        b.set_buffer(3, a.payload);
        b.set_buffer(4, dead);
        b.set_buffer(5, &r.iflags);
        b.set_buffer(6, &r.s_def);
        b.set_buffer(7, &r.s_ent);
        b.set_buffer(8, &r.d0);
        b.set_buffer(9, &r.d1);
        b.set_buffer(10, &r.dvis);
        b.set_buffer(11, &r.cinfo);
        b.set_buffer(12, &r.croot);
        b.set_buffer(13, &r.croot_def);
        b.set_buffer(14, &r.ext_key);
        b.set_buffer(15, &r.ext_val);
        b.set_buffer(16, &r.ekey);
        b.set_buffer(17, &r.pre_val);
        b.set_buffer(18, &r.pre_vis);
        b.set_bytes(19, &params);
        b.set_buffer(20, &r.status);
        b.set_buffer(21, &r.dyn_ext);
    });

    if stop == 4 {
        r.stats.gpu_ms.push(batch.commit_and_wait()?);
        r.stats.wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        return Ok((r, None, t0));
    }
    // ---- 5. imports ------------------------------------------------------------------------------------------------
    g.dispatch("res_imp_scatter", slot::ITEMS, |b| {
        b.set_buffer(0, &r.iflags);
        b.set_buffer(1, &r.s_imp);
        b.set_buffer(2, &r.imp_item);
    });
    g.dispatch("res_imp_count", slot::IMP_REAL, |b| {
        b.set_buffer(0, a.head);
        b.set_buffer(1, a.parent);
        b.set_buffer(2, a.size);
        b.set_buffer(3, a.payload);
        b.set_buffer(4, &r.inode);
        b.set_buffer(5, &r.imp_item);
        b.set_buffer(6, &r.s_seg);
        b.set_buffer(7, &r.status);
    });
    let imps = Len::device_at(&r.counts, slot::IMP_REAL, lim.imports);
    let t_seg = total_buf(ctx)?;
    scan::encode_scan_u32_total(ctx, &batch, &r.s_seg, &r.s_seg, &t_seg, imps)?;
    g.collect(&[(slot::SEGS, &t_seg, 0)]);
    g.dispatch("res_imp_emit", slot::IMP_REAL, |b| {
        b.set_buffer(0, a.head);
        b.set_buffer(1, a.parent);
        b.set_buffer(2, a.size);
        b.set_buffer(3, a.tok_lo);
        b.set_buffer(4, a.payload);
        b.set_buffer(5, &r.inode);
        b.set_buffer(6, &r.imp_item);
        b.set_buffer(7, &r.ipar);
        b.set_buffer(8, &r.s_ent);
        b.set_buffer(9, &r.s_seg);
        b.set_buffer(10, &r.dnode);
        b.set_buffer(11, &r.d1);
        b.set_buffer(12, &r.cinfo);
        b.set_buffer(13, &r.croot);
        b.set_buffer(14, &r.crates);
        b.set_buffer(15, &r.mf_file);
        b.set_buffer(16, &r.mf_decl);
        b.set_buffer(17, &r.wk);
        b.set_buffer(18, tok_ctx);
        b.set_buffer(19, ctx_crate);
        b.set_buffer(20, &r.segw);
        b.set_buffer(21, &r.imp0);
        b.set_buffer(22, &r.imp1);
        b.set_buffer(23, &r.imp2);
        b.set_buffer(24, &r.ekey);
        b.set_buffer(25, &r.pre_val);
        b.set_buffer(26, &r.pre_vis);
        b.set_buffer(27, &r.explicit_pre);
        b.set_bytes(28, &params);
        b.set_buffer(29, &r.counts);
    });
    g.threads("res_prelude_init", nc, |b| {
        b.set_buffer(0, &r.croot);
        b.set_buffer(1, &r.synth);
        b.set_buffer(2, &r.crates);
        b.set_buffer(3, &r.explicit_pre);
        b.set_buffer(4, &r.imp0);
        b.set_buffer(5, &r.imp1);
        b.set_buffer(6, &r.cprelude);
        b.set_bytes(7, &params);
    });

    if stop == 5 {
        r.stats.gpu_ms.push(batch.commit_and_wait()?);
        r.stats.wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        return Ok((r, None, t0));
    }
    g.single("res_synth_entries", |b| {
        b.set_buffer(0, &r.croot);
        b.set_buffer(1, &r.croot_def);
        b.set_buffer(2, &r.crates);
        b.set_buffer(3, &r.ext_key);
        b.set_buffer(4, &r.ext_val);
        b.set_buffer(5, &r.inject);
        b.set_buffer(6, &r.ekey);
        b.set_buffer(7, &r.pre_val);
        b.set_buffer(8, &r.pre_vis);
        b.set_buffer(9, &r.counts);
        b.set_bytes(10, &params);
    });
    g.plan();

    // ---- 6. sort the entries and the globs --------------------------------------------------------------------------
    let key_bits = bits(lim.conts) + 2 + params.sym_bits;
    let ents = Len::device_at(&r.counts, slot::ENTRIES, lim.entries);
    ops::encode_iota_u32(ctx, &batch, &r.eperm, ents, 0)?;
    radix::encode_radix_sort_u64(ctx, &batch, &r.ekey, &r.eperm, ents, key_bits)?;
    g.dispatch("res_zero_u2", slot::CONTS, |b| {
        b.set_buffer(0, &r.seg);
        b.set_buffer(1, &r.gseg);
    });
    g.dispatch("res_ent_post", slot::ENTRIES, |b| {
        b.set_buffer(0, &r.ekey);
        b.set_buffer(1, &r.eperm);
        b.set_buffer(2, &r.pre_val);
        b.set_buffer(3, &r.pre_vis);
        b.set_buffer(4, &r.eval);
        b.set_buffer(5, &r.evis);
        b.set_buffer(6, &r.epos);
        b.set_buffer(7, &r.seg);
        b.set_bytes(8, &params);
        b.set_buffer(9, &r.status);
    });
    g.dispatch("res_glob_flag", slot::IMP_REAL, |b| {
        b.set_buffer(0, &r.imp0);
        b.set_buffer(1, &r.s_glob);
        b.set_bytes(2, &params);
    });
    let t_glob = total_buf(ctx)?;
    scan::encode_scan_u32_total(ctx, &batch, &r.s_glob, &r.s_glob, &t_glob, imps)?;
    g.collect(&[(slot::GLOBS, &t_glob, 0)]);
    g.plan();
    g.dispatch("res_glob_emit", slot::IMP_REAL, |b| {
        b.set_buffer(0, &r.imp0);
        b.set_buffer(1, &r.s_glob);
        b.set_buffer(2, &r.gkey);
        b.set_buffer(3, &r.gval);
        b.set_bytes(4, &params);
    });
    let globs = Len::device_at(&r.counts, slot::GLOBS, lim.imports);
    radix::encode_radix_sort_u64(ctx, &batch, &r.gkey, &r.gval, globs, bits(lim.conts))?;
    g.dispatch("res_glob_seg", slot::GLOBS, |b| {
        b.set_buffer(0, &r.gkey);
        b.set_buffer(1, &r.gval);
        b.set_buffer(2, &r.imp0);
        b.set_buffer(3, &r.glob0);
        b.set_buffer(4, &r.gseg);
        b.set_buffer(5, &r.gp_of_imp);
    });

    if stop == 6 {
        r.stats.gpu_ms.push(batch.commit_and_wait()?);
        r.stats.wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        return Ok((r, None, t0));
    }
    // ---- 7. the import fixpoint --------------------------------------------------------------------------------------
    encode_rounds(&g, &r, 0);
    if stop == 7 {
        r.stats.gpu_ms.push(batch.commit_and_wait()?);
        r.stats.wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        return Ok((r, None, t0));
    }
    encode_paths(&g, &r, input);
    r.stats.encode_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((r, Some(batch.commit()), t0))
}

/// Waits for the first command buffer, then continues the import fixpoint until a round changes nothing and resolves
/// what is blocked leniently. Returns the tables and whether any command buffer followed the first.
fn finish(
    ctx: &MetalContext,
    input: &ResolveInput,
    mut r: Resolved,
    pending: Option<PendingBatch>,
    t0: Instant,
) -> Result<(Resolved, bool), String> {
    let Some(pending) = pending else { return Ok((r, false)) };
    let gpu_ms = pending.wait()?;
    r.stats.gpu_ms.push(gpu_ms);
    r.stats.wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    let params = r.params;

    let mut done_rounds = ROUNDS;
    let mut more = false;
    loop {
        let (changed, pending) = {
            let s = r.status.as_slice();
            let last = done_rounds - 1;
            (s[st::CHANGED0 + last], s[st::PEND0 + last])
        };
        if pending == 0 || std::env::var_os("CONCORDE_RESOLVE_NO_LENIENT").is_some() {
            break;
        }
        more = true;
        let t1 = Instant::now();
        let batch = ctx.begin_batch()?;
        let g = Gpu { ctx, batch: &batch, counts: &r.counts, args: &r.args };
        if changed != 0 && done_rounds + ROUNDS <= st::ROUNDS_MAX {
            encode_rounds(&g, &r, done_rounds);
            encode_paths(&g, &r, input);
            done_rounds += ROUNDS;
        } else {
            g.single("res_import_final", |b| {
                bind_tab(b, &r);
                b.set_buffer(17, &r.imp0);
                b.set_buffer(18, &r.imp1);
                b.set_buffer(19, &r.segw);
                b.set_buffer(20, &r.istate);
                b.set_buffer(21, &r.epos);
                b.set_buffer(22, &r.gp_of_imp);
                b.set_buffer(23, &r.status);
                b.set_bytes(24, &params);
                b.set_buffer(26, &r.counts);
            });
            encode_paths(&g, &r, input);
            r.stats.lenient_pass = true;
            let ms = batch.commit_and_wait()?;
            r.stats.gpu_ms.push(ms);
            r.stats.wall_ms.push(t1.elapsed().as_secs_f64() * 1e3);
            break;
        }
        let ms = batch.commit_and_wait()?;
        r.stats.gpu_ms.push(ms);
        r.stats.wall_ms.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let s = r.status.as_slice();
    r.stats.rounds = (0..done_rounds).filter(|&i| s[st::CHANGED0 + i] != 0).count();
    Ok((r, more))
}
