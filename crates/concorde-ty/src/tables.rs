//! The buffers of one lowering run: capacities, the prepared tables and the results. Everything is documented in
//! `FORMAT.md`; arrays indexed by arena node are `N` long, those indexed by W node `nw` long.

use crate::interner::Interner;
use concorde_gpu::{GpuBuffer, MetalContext};

/// Capacities of the lowering tables (derived from the arena size; overflow is reported and the run repeated).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub nw: usize,
    /// Capacity of W nodes and kid entries added by alias instances.
    pub ninst: usize,
    pub kinst: usize,
    pub ns: usize,
    pub nr: usize,
    pub np: usize,
    pub no: usize,
    pub kids: usize,
}

impl Limits {
    pub fn for_nodes(n: usize) -> Self {
        Limits {
            nw: n * 7 / 20 + 1024,
            ninst: n / 16 + 1024,
            kinst: n / 16 + 1024,
            ns: n / 4 + 1024,
            nr: n / 6 + 1024,
            np: n / 24 + 256,
            no: n / 8 + 256,
            kids: n / 3 + 2048,
        }
    }

    /// W capacity including instances.
    pub fn nwt(&self) -> usize {
        self.nw + self.ninst
    }

    /// Kid capacity including instances.
    pub fn kt(&self) -> usize {
        self.kids + self.kinst
    }

    pub fn doubled(self) -> Self {
        Limits {
            nw: self.nw * 2,
            ninst: self.ninst * 2,
            kinst: self.kinst * 2,
            ns: self.ns * 2,
            nr: self.nr * 2,
            np: self.np * 2,
            no: self.no * 2,
            kids: self.kids * 2,
        }
    }
}

/// Timings and round counts of a lowering run.
#[derive(Clone, Debug, Default)]
pub struct LowerStats {
    pub gpu_ms: Vec<f64>,
    pub wall_ms: Vec<f64>,
    pub rounds: usize,
    pub retries: usize,
    pub encode_ms: f64,
    /// Interner and table allocation (part of `encode_ms`).
    pub alloc_ms: f64,
    /// Encoding time of each rounds batch.
    pub rounds_encode_ms: Vec<f64>,
}

pub struct Lowered {
    pub interner: Interner,
    pub n_nodes: usize,
    pub lim: Limits,
    /// Counts of W nodes, parameter nodes, owner nodes and kid entries (one element each, clamped to the limits).
    pub cw: GpuBuffer<u32>,
    pub cp: GpuBuffer<u32>,
    pub co: GpuBuffer<u32>,
    pub ck: GpuBuffer<u32>,
    /// Predicate sources (arena nodes) and their count; rows and their count (`shaders/preds.metal`).
    pub slist: GpuBuffer<u32>,
    pub cs: GpuBuffer<u32>,
    pub crows: GpuBuffer<u32>,
    pub prow0: GpuBuffer<[u32; 4]>,
    pub prow1: GpuBuffer<[u32; 4]>,
    /// DefIds of the `sized`, `meta_sized` and `pointee_sized` lang items.
    pub lang: GpuBuffer<u32>,
    /// Symbol ids the shaders compare with (`input::TyWellKnown`).
    pub wk: GpuBuffer<u32>,
    /// T2: the impl index.
    pub index: crate::index::ImplIndex,
    /// `[0]` overflow bits (1 identity row, 2 list row, 4 W nodes, 8 parameter nodes, 16 owner nodes, 32 kids),
    /// `[1]` W nodes without a result after the last round.
    pub status: GpuBuffer<u32>,
    pub wlist: GpuBuffer<u32>,
    pub wpos: GpuBuffer<u32>,
    pub wrec: GpuBuffer<[u32; 4]>,
    pub winfo: GpuBuffer<[u32; 4]>,
    pub wkids: GpuBuffer<u32>,
    /// Per kid entry an extra word (see `kids.metal`, dyn types).
    pub wkaux: GpuBuffer<u32>,
    /// Alias instances: the use site + 1 of each copied W node, the copy of the body made for each use site, and
    /// `(static W count, static kid entries, next round start)`.
    pub wenv: GpuBuffer<u32>,
    pub inst_root: GpuBuffer<u32>,
    pub inst_st: GpuBuffer<[u32; 4]>,
    pub kcount: GpuBuffer<u32>,
    pub koff: GpuBuffer<u32>,
    pub wleaf: GpuBuffer<[u32; 4]>,
    pub plist: GpuBuffer<u32>,
    pub olist: GpuBuffer<u32>,
    pub ppos: GpuBuffer<u32>,
    pub ginfo: GpuBuffer<[u32; 4]>,
    pub pidx: GpuBuffer<u32>,
    pub pout: GpuBuffer<u32>,
    pub gident: GpuBuffer<u32>,
    /// The def at an arena node (`NONE` if none).
    pub dof: GpuBuffer<u32>,
    /// Bit per semantic attribute (`consts::attr`) on each item node, and the token of its `lang` string.
    pub abits: GpuBuffer<u32>,
    pub lang_tok: GpuBuffer<u32>,
    pub out: GpuBuffer<u32>,
    pub stats: LowerStats,
}

fn a<T: Copy>(ctx: &MetalContext, n: usize) -> Result<GpuBuffer<T>, String> {
    ctx.alloc_buffer::<T>(n.max(1))
}

impl Lowered {
    pub(crate) fn alloc(
        ctx: &MetalContext,
        n: usize,
        ndefs: usize,
        lim: Limits,
        interner: Interner,
    ) -> Result<Lowered, String> {
        let mut wk = ctx.alloc_zeroed::<u32>(crate::consts::attr::N_SYMS)?;
        Ok(Lowered {
            interner,
            n_nodes: n,
            lim,
            cw: ctx.alloc_zeroed(1)?,
            cp: ctx.alloc_zeroed(1)?,
            co: ctx.alloc_zeroed(1)?,
            ck: ctx.alloc_zeroed(1)?,
            slist: a(ctx, n)?,
            cs: ctx.alloc_zeroed(1)?,
            crows: ctx.alloc_zeroed(1)?,
            prow0: ctx.alloc_zeroed(lim.nr.max(1))?,
            prow1: ctx.alloc_zeroed(lim.nr.max(1))?,
            lang: ctx.alloc_zeroed(4)?,
            index: crate::index::ImplIndex::alloc(ctx, n, ndefs)?,
            wk: {
                wk.zero();
                wk
            },
            status: ctx.alloc_zeroed(8)?,
            wlist: a(ctx, n)?,
            wpos: a(ctx, n)?,
            wrec: ctx.alloc_zeroed(lim.nwt())?,
            winfo: ctx.alloc_zeroed(lim.nwt())?,
            wkids: ctx.alloc_zeroed(lim.kt())?,
            wkaux: ctx.alloc_zeroed(lim.kt())?,
            wenv: ctx.alloc_zeroed(lim.nwt())?,
            inst_root: a(ctx, lim.nwt())?,
            inst_st: ctx.alloc_zeroed(1)?,
            kcount: a(ctx, lim.nw)?,
            koff: a(ctx, lim.nw)?,
            wleaf: ctx.alloc_zeroed(lim.nwt())?,
            plist: a(ctx, n)?,
            olist: a(ctx, n)?,
            ppos: a(ctx, n)?,
            ginfo: a(ctx, n)?,
            pidx: a(ctx, n)?,
            pout: a(ctx, n)?,
            gident: a(ctx, n)?,
            dof: a(ctx, n)?,
            abits: ctx.alloc_zeroed(n.max(1))?,
            lang_tok: a(ctx, n)?,
            out: a(ctx, lim.nwt())?,
            stats: LowerStats::default(),
        })
    }

    pub fn nw(&self) -> usize {
        self.cw.as_slice()[0] as usize
    }
}
