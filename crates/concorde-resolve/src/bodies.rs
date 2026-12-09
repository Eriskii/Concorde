//! Paths inside bodies, on demand. Give it the arena nodes of parsed body leaves (`FN_BODY`, `CONST_INIT`, ...)
//! and it resolves every path-bearing node inside them: expression and pattern paths, type paths, trait bounds,
//! shorthand field initialisers and patterns, and identifier patterns (a fresh binding, or the constant / unit
//! constructor they name). Locals, block-level items and `use`s and the owner's generics are in scope.
//!
//! The arena must be the one `resolve_headers` ran on, with the bodies already parsed into it (parsing bodies
//! relocates arena nodes, and the header tables are keyed by arena node). Items declared inside bodies get DefIds in
//! `resolve_headers` (no name table entries); see `FORMAT.md`.

use crate::consts::slot;
use crate::input::ArenaView;
use crate::rounds::bind_tab;
use crate::tables::Resolved;
use concorde_gpu::{MetalContext, scan};

/// One resolved node: `res` as in `consts::res` (`LOCAL` payload = the binding's node), `flags`/`rest` as `pf`.
/// Bit 31 of the `flags` of a body's first record means a scope stack overflowed (raise `locals_cap`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyPath {
    pub node: u32,
    pub res: u32,
    pub flags: u32,
}

impl Resolved {
    /// Resolves the paths of `bodies` (arena nodes of body leaves, in the arena `resolve_headers` saw).
    pub fn resolve_bodies(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        bodies: &[u32],
    ) -> Result<Vec<BodyPath>, String> {
        let mut cap = 64usize;
        loop {
            let out = self.resolve_bodies_with(ctx, arena, bodies, cap)?;
            if out.iter().any(|p| p.flags & 0x8000_0000 != 0) && cap < 4096 {
                cap *= 4;
                continue;
            }
            return Ok(out);
        }
    }

    fn resolve_bodies_with(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        bodies: &[u32],
        locals_cap: usize,
    ) -> Result<Vec<BodyPath>, String> {
        if bodies.is_empty() {
            return Ok(vec![]);
        }
        let nb = bodies.len();
        let sizes = arena.size.as_slice();
        let out_cap: usize = bodies.iter().map(|&b| sizes[b as usize] as usize).sum::<usize>().max(1);
        let leaves = ctx.upload_slice(bodies)?;
        let counts = ctx.alloc_zeroed::<u32>(nb)?;
        let total = ctx.alloc_zeroed::<u32>(1)?;
        let bout = ctx.alloc_zeroed::<[u32; 4]>(out_cap)?;
        let locals = ctx.alloc_buffer::<[u32; 4]>(nb * locals_cap)?;
        let mut params = self.params;
        params.n_defs = self.n(slot::DEFS) as u32;
        params.locals_cap = locals_cap as u32;
        let n = nb as u32;
        let batch = ctx.begin_batch()?;
        batch.bind_pipeline(ctx.pipeline("res_body_count"));
        batch.set_buffer(0, arena.head);
        batch.set_buffer(1, arena.size);
        batch.set_buffer(2, &leaves);
        batch.set_buffer(3, &counts);
        batch.set_bytes(30, &n);
        batch.dispatch_threads(nb, 64);
        scan::encode_scan_u32_total(ctx, &batch, &counts, &counts, &total, nb)?;
        batch.bind_pipeline(ctx.pipeline("res_body_paths"));
        bind_tab(&batch, self);
        batch.set_buffer(17, arena.head);
        batch.set_buffer(18, arena.parent);
        batch.set_buffer(19, arena.size);
        batch.set_buffer(20, arena.tok_lo);
        batch.set_buffer(21, arena.payload);
        batch.set_buffer(22, &self.d0);
        batch.set_buffer(23, &self.crates);
        batch.set_buffer(24, &leaves);
        batch.set_buffer(25, &counts);
        batch.set_buffer(26, &bout);
        batch.set_bytes(28, &params);
        batch.set_buffer(29, &locals);
        batch.set_bytes(30, &n);
        batch.dispatch_threads(nb, 32);
        batch.commit_and_wait()?;
        let t = total.as_slice()[0] as usize;
        Ok(bout.as_slice()[..t.min(out_cap)].iter().map(|r| BodyPath { node: r[0], res: r[1], flags: r[2] }).collect())
    }
}
