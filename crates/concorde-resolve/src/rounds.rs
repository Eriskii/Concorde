//! Encoding of the import fixpoint rounds and of the header path resolution, plus the shared binding of the lookup
//! tables (`TAB_PARAMS` in `shaders/lookup.metal`).

use crate::consts::{cap, pool, slot, st};
use crate::gpu::Gpu;
use crate::input::ResolveInput;
use crate::tables::Resolved;
use concorde_gpu::CommandBatch;

/// Rounds of the import fixpoint per command buffer.
pub const ROUNDS: usize = 8;

/// Binds sequential Metal buffers/bytes/offset-buffers to `CommandBatch` starting at slot `0` (or `start`).
macro_rules! bind {
    ($b:expr; $($rest:tt)+) => {{ let mut _slot: usize = 0; $crate::rounds::bind!(@munch $b, _slot; $($rest)+); let _ = _slot; }};
    ($b:expr, $start:expr; $($rest:tt)+) => {{ let mut _slot: usize = $start; $crate::rounds::bind!(@munch $b, _slot; $($rest)+); let _ = _slot; }};
    (@munch $b:expr, $i:expr;) => {};
    (@munch $b:expr, $i:expr; (bytes $v:expr) $(, $($rest:tt)*)?) => {
        $b.set_bytes($i, $v); $i += 1; $crate::rounds::bind!(@munch $b, $i; $($($rest)*)?);
    };
    (@munch $b:expr, $i:expr; (off $buf:expr, $off:expr) $(, $($rest:tt)*)?) => {
        $b.set_buffer_offset($i, $buf, $off); $i += 1; $crate::rounds::bind!(@munch $b, $i; $($($rest)*)?);
    };
    (@munch $b:expr, $i:expr; (at $slot:expr, $buf:expr, $off:expr) $(, $($rest:tt)*)?) => {
        $b.set_buffer_offset($slot, $buf, $off); $i += 1; $crate::rounds::bind!(@munch $b, $i; $($($rest)*)?);
    };
    (@munch $b:expr, $i:expr; (at_buf $slot:expr, $buf:expr) $(, $($rest:tt)*)?) => {
        $b.set_buffer($slot, $buf); $i += 1; $crate::rounds::bind!(@munch $b, $i; $($($rest)*)?);
    };
    (@munch $b:expr, $i:expr; $buf:expr $(, $($rest:tt)*)?) => {
        $b.set_buffer($i, $buf); $i += 1; $crate::rounds::bind!(@munch $b, $i; $($($rest)*)?);
    };
}
pub(crate) use bind;

/// Binds the lookup tables at buffers 0..16 (`TAB_PARAMS` in `shaders/imports.metal`).
pub(crate) fn bind_tab(b: &CommandBatch, r: &Resolved) {
    bind!(b; &r.d1, &r.cinfo, &r.ekey, &r.eval, &r.evis, &r.seg, &r.glob0, &r.gtarget, &r.gseg,
        &r.cprelude, &r.croot, &r.croot_def, &r.ext_key, &r.ext_val, &r.wk, &r.dyn_ext, &r.status);
}

/// Encodes `ROUNDS` rounds numbered from `first`, never past `st::ROUNDS_MAX` (each round has its status words);
/// returns how many.
pub(crate) fn encode_rounds(g: &Gpu, r: &Resolved, first: usize) -> Result<usize, String> {
    let n = ROUNDS.min(st::ROUNDS_MAX.saturating_sub(first));
    let share = pool::round(r.n_nodes_cap as u64);
    for round in first..first + n {
        g.dispatch_parts("res_import_round", slot::IMPORTS, cap::of("ROUND", g.wide), share, |b, part, parts| {
            let mut params = r.params;
            (params.pool, params.part, params.parts) = (g.pool_word() as u32, part, parts);
            bind_tab(b, r);
            bind!(b, 17; &r.imp0, &r.imp1, &r.segw, &r.istate, &r.epos, &r.gp_of_imp, &r.status,
                (bytes &params), (bytes &(round as u32)));
        })?;
    }
    Ok(n)
}

/// Collects pending import indices (`istate[ik] == 0`) into `r.s_glob` (dead after `res_glob_emit`) for `encode_final`.
/// When `last_round != NONE`, skips automatically unless `CHANGED0[last_round] == 0 && PEND0[last_round] != 0`.
pub(crate) fn encode_pend_collect(g: &Gpu, r: &Resolved, last_round: u32) -> Result<(), String> {
    g.dispatch("res_pend_collect", slot::IMPORTS, 0, 0, |b| {
        bind!(b; &r.istate, &r.s_glob, &r.status, (bytes &last_round));
    })
}

/// Encodes one command buffer's share of the lenient pass (`res_import_final`, resumable: `st::FIN_*`).
/// When `last_round != NONE`, runs inline right after `encode_rounds` if `CHANGED0[last_round] == 0 && PEND0[last_round] != 0`.
pub(crate) fn encode_final(g: &Gpu, r: &Resolved, last_round: u32) -> Result<(), String> {
    g.single("res_import_final", cap::FINAL, pool::FINAL, |b| {
        let mut params = r.params;
        params.pool = g.pool_word() as u32;
        bind_tab(b, r);
        bind!(b, 17; &r.imp0, &r.imp1, &r.segw, &r.istate, &r.epos, &r.gp_of_imp, &r.status,
            (bytes &params), (at_buf 25, &r.s_glob), (at_buf 26, &r.counts));
        b.set_bytes(27, &last_round);
    })
}

const _: () = assert!(slot::DEFS == slot::PATHS + 1, "res_paths reads the path and def counts from adjacent slots");

/// Encodes the header path resolution (reads the final tables, so it must follow the last round), in as many parts as
/// its share needs.
pub(crate) fn encode_paths(g: &Gpu, r: &Resolved, input: &ResolveInput) -> Result<(), String> {
    let a = input.arena;
    let (tok_ctx, ctx_crate) = r.hygiene_bufs(input.hygiene);
    g.dispatch_parts("res_paths", slot::PATHS, cap::of("PATHS", g.wide), g.share(pool::PATHS), |b, part, parts| {
        let mut params = r.params;
        (params.pool, params.part, params.parts) = (g.pool_word() as u32, part, parts);
        bind_tab(b, r);
        bind!(b, 17; a.head, a.parent, a.size, a.tok_lo, a.payload, tok_ctx, ctx_crate,
            &r.d0, &r.pnode, &r.pres, &r.pflags, (bytes &params), &r.crates);
    })
}
