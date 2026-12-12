//! Encoding of the import fixpoint rounds and of the header path resolution, plus the shared binding of the lookup
//! tables (`TAB_PARAMS` in `shaders/lookup.metal`).

use crate::consts::{cap, pool, slot, st};
use crate::gpu::Gpu;
use crate::input::ResolveInput;
use crate::tables::Resolved;
use concorde_gpu::CommandBatch;

/// Rounds of the import fixpoint per command buffer.
pub const ROUNDS: usize = 8;

/// Binds the lookup tables at buffers 0..14 (`TAB_PARAMS` in `shaders/imports.metal`).
pub(crate) fn bind_tab(b: &CommandBatch, r: &Resolved) {
    b.set_buffer(0, &r.d1);
    b.set_buffer(1, &r.cinfo);
    b.set_buffer(2, &r.ekey);
    b.set_buffer(3, &r.eval);
    b.set_buffer(4, &r.evis);
    b.set_buffer(5, &r.seg);
    b.set_buffer(6, &r.glob0);
    b.set_buffer(7, &r.gtarget);
    b.set_buffer(8, &r.gseg);
    b.set_buffer(9, &r.cprelude);
    b.set_buffer(10, &r.croot);
    b.set_buffer(11, &r.croot_def);
    b.set_buffer(12, &r.ext_key);
    b.set_buffer(13, &r.ext_val);
    b.set_buffer(14, &r.wk);
    b.set_buffer(15, &r.dyn_ext);
    b.set_buffer(16, &r.status);
}

/// Encodes `ROUNDS` rounds numbered from `first` (`CONCORDE_RESOLVE_ROUNDS` for benchmarks, never past
/// `st::ROUNDS_MAX`: each round has its status words); returns how many.
pub(crate) fn encode_rounds(g: &Gpu, r: &Resolved, first: usize) -> Result<usize, String> {
    let n = std::env::var("CONCORDE_RESOLVE_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(ROUNDS);
    let n = n.max(1).min(st::ROUNDS_MAX.saturating_sub(first));
    let share = pool::round(r.n_nodes_cap as u64);
    for round in first..first + n {
        g.dispatch_parts("res_import_round", slot::IMPORTS, cap::of("ROUND", g.wide), share, |b, part, parts| {
            let mut params = r.params;
            (params.pool, params.part, params.parts) = (g.pool_word() as u32, part, parts);
            bind_tab(b, r);
            b.set_buffer(17, &r.imp0);
            b.set_buffer(18, &r.imp1);
            b.set_buffer(19, &r.segw);
            b.set_buffer(20, &r.istate);
            b.set_buffer(21, &r.epos);
            b.set_buffer(22, &r.gp_of_imp);
            b.set_buffer(23, &r.status);
            b.set_bytes(24, &params);
            b.set_bytes(25, &(round as u32));
        })?;
    }
    Ok(n)
}

/// Encodes one command buffer's share of the lenient pass (`res_import_final`, resumable: `st::FIN_*`).
pub(crate) fn encode_final(g: &Gpu, r: &Resolved) -> Result<(), String> {
    let mut params = r.params;
    params.pool = g.pool_word() as u32;
    g.single("res_import_final", cap::FINAL, pool::FINAL, |b| {
        bind_tab(b, r);
        b.set_buffer(17, &r.imp0);
        b.set_buffer(18, &r.imp1);
        b.set_buffer(19, &r.segw);
        b.set_buffer(20, &r.istate);
        b.set_buffer(21, &r.epos);
        b.set_buffer(22, &r.gp_of_imp);
        b.set_buffer(23, &r.status);
        b.set_bytes(24, &params);
        b.set_buffer(26, &r.counts);
    })
}

const _: () = assert!(slot::DEFS == slot::PATHS + 1, "res_paths reads the path and def counts from adjacent slots");

/// Encodes the header path resolution (reads the final tables, so it must follow the last round), in as many parts as
/// its share needs.
pub(crate) fn encode_paths(g: &Gpu, r: &Resolved, input: &ResolveInput) -> Result<(), String> {
    let a = input.arena;
    let (tok_ctx, ctx_crate) = match input.hygiene {
        Some(h) => (h.tok_ctx, h.ctx_crate),
        None => (&r.dummy, &r.dummy2),
    };
    g.dispatch_parts("res_paths", slot::PATHS, cap::of("PATHS", g.wide), g.share(pool::PATHS), |b, part, parts| {
        let mut params = r.params;
        (params.pool, params.part, params.parts) = (g.pool_word() as u32, part, parts);
        bind_tab(b, r);
        b.set_buffer(17, a.head);
        b.set_buffer(18, a.parent);
        b.set_buffer(19, a.size);
        b.set_buffer(20, a.tok_lo);
        b.set_buffer(21, a.payload);
        b.set_buffer(22, tok_ctx);
        b.set_buffer(23, ctx_crate);
        b.set_buffer(24, &r.d0);
        b.set_buffer(25, &r.pnode);
        b.set_buffer(26, &r.pres);
        b.set_buffer(27, &r.pflags);
        b.set_bytes(28, &params);
        b.set_buffer(29, &r.crates);
    })
}
