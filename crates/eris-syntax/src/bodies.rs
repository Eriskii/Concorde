//! The body table: every opaque body node of a parsed arena as a unit descriptor, ready for a later pass that parses
//! only the bodies reachable from `main`.
//!
//! A descriptor is `[tok_lo, tok_hi, owner_ref, entry | jbase << 8]`, the same record the header parser queues for its
//! own units. `owner_ref` is the `(token << 3 | j)` reference of the body node (the parent of the nodes the body unit
//! will create); `jbase` is 1 because the body node itself already occupies `j = 0` at the unit's first token.
//! `entry` selects the start rule: `ENTRY_BODY_BASE + (kind - FN_BODY)` (function block, const initializer, array
//! length, enum discriminant, const argument).
//!
//! Body units can run through the same queue, level loop, node pool and position scan as header units: their nodes
//! start at tokens that the header pass left with a zero node count, so a second scan and relocation yields one
//! pre-order arena in which each body subtree sits inside its body node.

use crate::parse::Ast;
use eris_gpu::{CommandBatch, GpuBuffer, MetalContext, compact};

pub struct BodyTable {
    /// Arena index of each selected body node (ascending).
    pub nodes: GpuBuffer<u32>,
    /// Unit descriptors, parallel to `nodes`.
    pub units: GpuBuffer<[u32; 4]>,
    /// `count[0]` = number of bodies. Valid after the batch completed.
    pub count: GpuBuffer<u32>,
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
    batch.set_buffer(1, &flags);
    batch.set_bytes(2, &n32);
    batch.dispatch_threads(n, 256);
    compact::encode_select_indices(ctx, batch, &flags, &nodes, &count, n)?;
    batch.bind_pipeline(ctx.pipeline("syn_body_units"));
    batch.set_buffer(0, &nodes);
    batch.set_buffer(1, &ast.head);
    batch.set_buffer(2, &ast.tok_lo);
    batch.set_buffer(3, &ast.tok_hi);
    batch.set_buffer(4, &count);
    batch.set_buffer(5, &units);
    batch.dispatch_threads(n, 256);
    Ok(BodyTable { nodes, units, count })
}
