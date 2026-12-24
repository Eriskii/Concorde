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
    (@munch $b:expr, $i:expr; (alias $buf:expr, $off:expr) $(, $($rest:tt)*)?) => {
        $b.set_alias_offset($i, $buf, $off); $i += 1; $crate::rounds::bind!(@munch $b, $i; $($($rest)*)?);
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
    // Each round runs in its own command buffer on the WebGPU bridge, so it cannot borrow the unused shares of the
    // later rounds; `pool::round` is a raw-step bound (one sixth on std), and doubling it covers the per-thread prepay
    // chunk overhead of the first, fully pending round on the harness arena.
    let share = pool::round(r.n_nodes_cap as u64).saturating_mul(2);
    for round in first..first + n {
        g.dispatch_parts("res_import_round", slot::IMPORTS, cap::of("ROUND", g.wide), share, |b, part, parts| {
            let mut params = r.params;
            (params.pool, params.part, params.parts) = (g.pool_word() as u32, part, parts);
            bind_tab(b, r);
            bind!(b, 17; &r.imp0, &r.imp1, &r.segw, &r.istate, &r.epos, &r.gp_of_imp, (alias &r.status, 0),
                (bytes &params), (bytes &(round as u32)));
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
        bind!(b, 17; &r.imp0, &r.imp1, &r.segw, &r.istate, &r.epos, &r.gp_of_imp, (alias &r.status, 0),
            (bytes &params), (at_buf 26, &r.counts));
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
