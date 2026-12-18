//! The buffers of one lowering run: capacities, the prepared tables and the results. Everything is documented in
//! `FORMAT.md`; arrays indexed by arena node are `N` long, those indexed by W node `nw` long.

use crate::interner::Interner;
use crate::reserve::TyAlloc;
use concorde_gpu::GpuBuffer;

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
    /// The wide caps and pools (`fuel.rs`): the run after one whose threads ran out of fuel.
    pub wide: bool,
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
            wide: false,
        }
    }

    /// These limits with the wide caps and pools.
    pub fn widened(self) -> Self {
        Limits { wide: true, ..self }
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
            wide: self.wide,
        }
    }
}

/// Timings and round counts of a lowering run.
#[derive(Clone, Debug, Default)]
pub struct LowerStats {
    /// GPU time of each command buffer, in commit order.
    pub gpu_ms: Vec<f64>,
    /// Worst case of each command buffer (`fuel::buffer_ms`), in commit order.
    pub bound_ms: Vec<f64>,
    /// Time since the first command buffer was committed, after each batch of rounds.
    pub wall_ms: Vec<f64>,
    pub rounds: usize,
    pub retries: usize,
    pub encode_ms: f64,
    /// Interner and table allocation (part of `encode_ms`).
    pub alloc_ms: f64,
    /// Encoding time of each rounds batch.
    pub rounds_encode_ms: Vec<f64>,
    /// Tables of a `Reserve` run that did not fit their reserved buffer (allocated as usual).
    pub reserve_misses: usize,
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
    /// `[0]` overflow bits (1 identity row, 2 list row, 4 W nodes, 8 parameter nodes, 16 owner nodes, 32 kids; and
    /// `status::WIDE_PROJ`),
    /// `[1]` W nodes without a result after the last round.
    pub status: GpuBuffer<u32>,
    pub wlist: GpuBuffer<u32>,
    pub wpos: GpuBuffer<u32>,
    pub wrec: GpuBuffer<[u32; 4]>,
    pub winfo: GpuBuffer<[u32; 4]>,
    pub wkids: GpuBuffer<u32>,
    /// Per kid entry an extra word (see `kids.metal`, dyn types).
    pub wkaux: GpuBuffer<u32>,
    /// Instances (`shaders/inst.metal`, twin `inst.rs`): the use site + 1 of each copied W node (0 for static ones),
    /// per use site `(copy of the alias body | NONE, offset of the copies of its missing arguments' defaults | NONE)`,
    /// and `(static W count, static kid entries, next round start)`.
    pub wenv: GpuBuffer<u32>,
    pub winst: GpuBuffer<[u32; 2]>,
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
    /// Active (still-UNSET) W node indices and count across lowering rounds (compacted after each round).
    pub(crate) active: GpuBuffer<u32>,
    pub(crate) cact: GpuBuffer<u32>,
    pub stats: LowerStats,
}

impl Lowered {
    pub(crate) fn alloc(
        al: &mut TyAlloc<'_>,
        n: usize,
        ndefs: usize,
        lim: Limits,
        interner: Interner,
    ) -> Result<Lowered, String> {
        Ok(Lowered {
            interner,
            n_nodes: n,
            lim,
            cw: al.buf(1)?,
            cp: al.buf(1)?,
            co: al.buf(1)?,
            ck: al.buf(1)?,
            slist: al.buf(n.max(1))?,
            cs: al.buf(1)?,
            crows: al.buf(1)?,
            prow0: al.buf(lim.nr.max(1))?,
            prow1: al.buf(lim.nr.max(1))?,
            lang: al.buf(4)?,
            index: crate::index::ImplIndex::alloc(al, n, ndefs)?,
            wk: al.buf(crate::consts::attr::N_SYMS)?,
            status: al.buf(8)?,
            wlist: al.buf(n.max(1))?,
            wpos: al.buf(n.max(1))?,
            wrec: al.buf(lim.nwt())?,
            winfo: al.buf(lim.nwt())?,
            wkids: al.buf(lim.kt())?,
            wkaux: al.buf(lim.kt())?,
            wenv: al.buf(lim.nwt())?,
            winst: al.buf(lim.nwt().max(1))?,
            inst_st: al.buf(1)?,
            kcount: al.buf(lim.nw.max(1))?,
            koff: al.buf(lim.nw.max(1))?,
            wleaf: al.buf(lim.nwt())?,
            plist: al.buf(n.max(1))?,
            olist: al.buf(n.max(1))?,
            ppos: al.buf(n.max(1))?,
            ginfo: al.buf(n.max(1))?,
            pidx: al.buf(n.max(1))?,
            pout: al.buf(n.max(1))?,
            gident: al.buf(n.max(1))?,
            dof: al.buf(n.max(1))?,
            abits: al.buf(n.max(1))?,
            lang_tok: al.buf(n.max(1))?,
            out: al.buf(lim.nwt().max(1))?,
            active: al.buf(lim.nwt().max(1))?,
            cact: al.buf(1)?,
            stats: LowerStats::default(),
        })
    }

    pub fn nw(&self) -> usize {
        self.cw.as_slice()[0] as usize
    }
}

/// Status bits (`Lowered::status[0]`) that are no overflow a retry with larger tables fixes.
pub mod status {
    /// A projection bound's trait ref is wider than a predicate row (`LK`, `put_projection` in `shaders/preds.metal`).
    pub const WIDE_PROJ: u32 = 4096;
}
