//! T2: the impl index (`shaders/index.metal`). Built after the lowering and predicate stages in a command buffer of
//! its own, from the impl headers alone; coherence is not checked.

use crate::consts::NONE;
use crate::gpu::{Launch, TG};
use crate::input::TyInput;
use crate::reserve::TyAlloc;
use crate::tables::Lowered;
use concorde_gpu::{CommandBatch, GpuBuffer, Len, MetalContext, compact, ops, radix};

/// Mirrors `struct PrepParams` in `shaders/common.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PrepParams {
    has_dead: u32,
    n_nodes: u32,
    pad: [u32; 2],
}

/// Impl flags (`irec0.w`), mirrors `IF_*` in the shader.
pub mod iflag {
    pub const NEG: u32 = 1;
    pub const DEFAULT_IMPL: u32 = 2;
    pub const DEFAULT_ITEMS: u32 = 4;
    pub const UNSAFE: u32 = 8;
    pub const CONST: u32 = 16;
    pub const TRAIT: u32 = 32;
    pub const ERROR: u32 = 64;
}

/// Simplified type of a blanket impl's self type.
pub const SIMP_BLANKET: u32 = u32::MAX;

/// The impl index. Impl records are numbered `0..n_impls` in arena order; trait impls are sorted by
/// `(trait DefId, simplified self type)` (`tkeys = trait << 32 | simp`, `tvals` = record index), with the blanket
/// impls at the end of each trait's segment `trait_lo[t]..trait_hi[t]` (`trait_bl[t]` = first blanket, `NONE` if
/// none). Inherent impls are sorted by simplified self type (`hkeys`, `hvals`).
pub struct ImplIndex {
    pub ilist: GpuBuffer<u32>,
    pub n_impls: GpuBuffer<u32>,
    /// `(impl def, trait def | NONE, self type, flags)` and `(simplified self, trait ref list, arena node, 0)`.
    pub irec0: GpuBuffer<[u32; 4]>,
    pub irec1: GpuBuffer<[u32; 4]>,
    pub tlist: GpuBuffer<u32>,
    pub n_trait: GpuBuffer<u32>,
    pub tkeys: GpuBuffer<u64>,
    pub tvals: GpuBuffer<u32>,
    pub hlist: GpuBuffer<u32>,
    pub n_inherent: GpuBuffer<u32>,
    pub hkeys: GpuBuffer<u32>,
    pub hvals: GpuBuffer<u32>,
    pub trait_lo: GpuBuffer<u32>,
    pub trait_bl: GpuBuffer<u32>,
    pub trait_hi: GpuBuffer<u32>,
    pub trait_special: GpuBuffer<u32>,
    /// Record index of the specialization parent of each impl record (`NONE` if none).
    pub spec_parent: GpuBuffer<u32>,
    /// Positions of the first impl of each distinct sorted key, and how many keys there are.
    pub tseg: GpuBuffer<u32>,
    pub n_tseg: GpuBuffer<u32>,
    pub hseg: GpuBuffer<u32>,
    pub n_hseg: GpuBuffer<u32>,
    pub cap: usize,
}

impl ImplIndex {
    pub(crate) fn alloc(al: &mut TyAlloc<'_>, n_nodes: usize, ndefs: usize) -> Result<Self, String> {
        let cap = n_nodes / 24 + 1024;
        Ok(ImplIndex {
            ilist: al.buf(cap)?,
            n_impls: al.buf(1)?,
            irec0: al.buf(cap)?,
            irec1: al.buf(cap)?,
            tlist: al.buf(cap)?,
            n_trait: al.buf(1)?,
            tkeys: al.buf(cap)?,
            tvals: al.buf(cap)?,
            hlist: al.buf(cap)?,
            n_inherent: al.buf(1)?,
            hkeys: al.buf(cap)?,
            hvals: al.buf(cap)?,
            trait_lo: al.buf(ndefs + 1)?,
            trait_bl: al.buf(ndefs + 1)?,
            trait_hi: al.buf(ndefs + 1)?,
            trait_special: al.buf(ndefs + 1)?,
            spec_parent: al.buf(cap)?,
            tseg: al.buf(cap)?,
            n_tseg: al.buf(1)?,
            hseg: al.buf(cap)?,
            n_hseg: al.buf(1)?,
            cap,
        })
    }
}

fn thr(ctx: &MetalContext, b: &CommandBatch, kernel: &str, n: usize, bind: impl FnOnce(&CommandBatch)) {
    b.bind_pipeline(ctx.pipeline(kernel));
    bind(b);
    b.dispatch_threads(n, TG);
}

pub(crate) fn encode_impl_flags(
    ctx: &MetalContext,
    b: &CommandBatch,
    input: &TyInput,
    l: &Lowered,
) -> Result<(), String> {
    let (r, a, n) = (input.res, input.arena, l.n_nodes);
    let ix = &l.index;
    let cap = ix.cap;
    let ndefs = r.limits.defs;
    let dummy = ctx.alloc_zeroed::<u32>(4)?;
    let dead = input.dead.unwrap_or(&dummy);
    let pp = PrepParams { has_dead: input.dead.is_some() as u32, n_nodes: n as u32, pad: [0; 2] };
    for buf in [&ix.trait_lo, &ix.trait_bl, &ix.trait_hi] {
        ops::encode_fill_u32(ctx, b, buf, ndefs + 1, NONE)?;
    }
    ops::encode_fill_u32(ctx, b, &ix.trait_special, ndefs + 1, 0)?;
    ops::encode_fill_u32(ctx, b, &ix.spec_parent, cap, NONE)?;
    let iflag_buf = ctx.scratch::<u32>(b, n)?;
    thr(ctx, b, "ix_flag", n, |bb| {
        bb.set_buffer(0, a.head);
        bb.set_buffer(1, a.parent);
        bb.set_buffer(2, dead);
        bb.set_buffer(3, &iflag_buf);
        bb.set_bytes(4, &pp);
        l.interner.bind_fuel(bb, "ix_flag");
    });
    compact::encode_select_indices(ctx, b, &iflag_buf, &ix.ilist, &ix.n_impls, n)?;
    thr(ctx, b, "ty_clamp1", 1, |bb| {
        bb.set_buffer(0, &ix.n_impls);
        bb.set_buffer(1, &l.status);
        bb.set_bytes(2, &(cap as u32));
        bb.set_bytes(3, &256u32);
    });
    Ok(())
}

/// The impl index of the flagged impls (`fuel::INDEX`, after `encode_impl_flags`).
pub(crate) fn encode_index(ctx: &MetalContext, b: &CommandBatch, input: &TyInput, l: &Lowered) -> Result<(), String> {
    let (r, a) = (input.res, input.arena);
    let ix = &l.index;
    let cap = ix.cap;
    let ndefs = r.limits.defs;
    let ni = Len::device(&ix.n_impls, cap);
    let il = Launch::plan(ctx, b, ni)?;
    let (tflag, hflag) = (ctx.scratch::<u32>(b, cap)?, ctx.scratch::<u32>(b, cap)?);
    il.run(ctx, b, "ix_rec", 16, |bb| {
        bb.set_buffer(0, &ix.ilist);
        bb.set_buffer(1, a.head);
        bb.set_buffer(2, a.size);
        bb.set_buffer(3, &l.wpos);
        bb.set_buffer(4, &l.out);
        bb.set_buffer(5, &l.ppos);
        bb.set_buffer(6, &r.pres);
        bb.set_buffer(7, &l.interner.ents);
        bb.set_buffer(8, &l.interner.pool);
        bb.set_buffer(9, &l.abits);
        bb.set_buffer(10, &l.dof);
        bb.set_buffer(11, &ix.irec0);
        bb.set_buffer(12, &ix.irec1);
        bb.set_buffer(13, &tflag);
        bb.set_buffer(14, &hflag);
        bb.set_buffer(15, &ix.trait_special);
        l.interner.bind_fuel(bb, "ix_rec");
    });
    // Trait impls: sort by (trait, simplified self type).
    compact::encode_select_indices(ctx, b, &tflag, &ix.tlist, &ix.n_trait, ni)?;
    let nt = Len::device(&ix.n_trait, cap);
    let tl = Launch::plan(ctx, b, nt)?;
    tl.run(ctx, b, "ix_tkeys", 5, |bb| {
        bb.set_buffer(0, &ix.tlist);
        bb.set_buffer(1, &ix.irec0);
        bb.set_buffer(2, &ix.irec1);
        bb.set_buffer(3, &ix.tkeys);
        bb.set_buffer(4, &ix.tvals);
        bb.set_bytes(6, &(ndefs as u32));
    });
    let key_bits = 32 + (usize::BITS - ndefs.max(1).leading_zeros());
    radix::encode_radix_sort_u64(ctx, b, &ix.tkeys, &ix.tvals, nt, key_bits)?;
    let tsegflag = ctx.scratch::<u32>(b, cap)?;
    tl.run(ctx, b, "ix_tbound", 5, |bb| {
        bb.set_buffer(0, &ix.tkeys);
        bb.set_buffer(1, &ix.trait_lo);
        bb.set_buffer(2, &ix.trait_bl);
        bb.set_buffer(3, &ix.trait_hi);
        bb.set_buffer(4, &tsegflag);
        bb.set_bytes(6, &(ndefs as u32));
    });
    compact::encode_select_indices(ctx, b, &tsegflag, &ix.tseg, &ix.n_tseg, nt)?;
    tl.run(ctx, b, "ix_spec", 10, |bb| {
        bb.set_buffer(0, &ix.tkeys);
        bb.set_buffer(1, &ix.tvals);
        bb.set_buffer(2, &ix.irec0);
        bb.set_buffer(3, &ix.irec1);
        bb.set_buffer(4, &ix.trait_lo);
        bb.set_buffer(5, &ix.trait_hi);
        bb.set_buffer(6, &ix.trait_special);
        bb.set_buffer(7, &l.interner.ents);
        bb.set_buffer(8, &l.interner.pool);
        bb.set_buffer(9, &ix.spec_parent);
        bb.set_bytes(11, &(ndefs as u32));
        l.interner.bind_fuel(bb, "ix_spec");
    });
    // Inherent impls: sort by simplified self type.
    compact::encode_select_indices(ctx, b, &hflag, &ix.hlist, &ix.n_inherent, ni)?;
    let nh = Len::device(&ix.n_inherent, cap);
    let hl = Launch::plan(ctx, b, nh)?;
    hl.run(ctx, b, "ix_hkeys", 4, |bb| {
        bb.set_buffer(0, &ix.hlist);
        bb.set_buffer(1, &ix.irec1);
        bb.set_buffer(2, &ix.hkeys);
        bb.set_buffer(3, &ix.hvals);
    });
    radix::encode_radix_sort_u32(ctx, b, &ix.hkeys, &ix.hvals, nh, 32)?;
    let hsegflag = ctx.scratch::<u32>(b, cap)?;
    hl.run(ctx, b, "ix_hbound", 2, |bb| {
        bb.set_buffer(0, &ix.hkeys);
        bb.set_buffer(1, &hsegflag);
    });
    compact::encode_select_indices(ctx, b, &hsegflag, &ix.hseg, &ix.n_hseg, nh)?;
    Ok(())
}
