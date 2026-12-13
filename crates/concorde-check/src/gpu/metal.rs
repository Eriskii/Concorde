//! The Metal backend of the hybrid loop: the drain (`chk_drain`, one thread per chunk) and the item rules (`chk_fire`,
//! one thread per live item) on the GPU, for one chunk at a time. Tables: the base interner (uploaded once), the
//! types the worker's solver added since (appended before each dispatch), the per-def tables, the chunk's nodes.
//!
//! A drain that reports a status (fuel, a full buffer, an out-of-range read) is redone on the CPU twin from the state
//! before the dispatch. With `verify`, every dispatch is also computed by the twin and compared (`Verify`).

use super::driver::{Backend, Record, Twin, WaveCx, note_drain};
use super::flat::Statics;
use super::out::{CPU, OUT_WORDS, Out};
use super::unify::DrainOut;
use crate::cx::Chk;
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext};
use concorde_ty::solve_cpu::Tcx;

const COMMON: &str = include_str!("../../shaders/check_common.metal");
const RX: &str = include_str!("../../shaders/check_rx.metal");
const RULES: &str = include_str!("../../shaders/check_rules.metal");
const FIELD: &str = include_str!("../../shaders/check_field.metal");
const PAT: &str = include_str!("../../shaders/check_pat.metal");
const UNIFY: &str = include_str!("../../shaders/check_unify.metal");
const RESOLVE: &str = include_str!("../../shaders/check_resolve.metal");

/// The item kernels, run back to back over one item list (each decides its own kinds), and the drain.
pub const FIRE_KERNELS: [&str; 3] = ["chk_fire", "chk_fire_field", "chk_fire_pat"];
pub const KERNELS: [&str; 4] = ["chk_fire", "chk_fire_field", "chk_fire_pat", "chk_drain"];

/// One small library per kernel (`header` from `msl::header`); sources are leaked, they live as long as the context.
pub fn specs(header: &str) -> Vec<LibrarySpec<'static>> {
    let h: &'static str = Box::leak(header.to_string().into_boxed_str());
    let lib = |label: &'static str, parts: &[(&'static str, &'static str)], kernel: &'static [&'static str]| {
        let mut v = vec![("header", h), ("common", COMMON)];
        v.extend_from_slice(parts);
        LibrarySpec { label, sources: Box::leak(v.into_boxed_slice()), kernels: kernel }
    };
    vec![
        lib("concorde-check/rules", &[("rx", RX), ("rules", RULES)], &["chk_fire"]),
        lib("concorde-check/field", &[("rx", RX), ("field", FIELD)], &["chk_fire_field"]),
        lib("concorde-check/pat", &[("rx", RX), ("pat", PAT)], &["chk_fire_pat"]),
        lib("concorde-check/unify", &[("unify", UNIFY)], &["chk_drain"]),
        lib("concorde-check/resolve", &[("resolve", RESOLVE)], &["chk_resolve"]),
    ]
}

/// Mirrors `struct Chunk` in `check_common.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct ChunkD {
    pub(crate) node_off: u32,
    pub(crate) n_nodes: u32,
    pub(crate) var_off: u32,
    pub(crate) n_vars: u32,
    pub(crate) body_off: u32,
    pub(crate) n_bodies: u32,
    pub(crate) ent_off: u32,
    pub(crate) n_delta: u32,
    pub(crate) pool_off: u32,
    pub(crate) pool_dlen: u32,
    pub(crate) phase: u32,
    pub(crate) stack_off: u32,
    pub(crate) stack_cap: u32,
    pub(crate) n_eqs: u32,
    pub(crate) def_off: u32,
    pub(crate) def_cap: u32,
    pub(crate) occ_off: u32,
    pub(crate) occ_cap: u32,
}

/// Mirrors `struct Glob`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Glob {
    pub(crate) n_items: u32,
    pub(crate) n_chunks: u32,
    pub(crate) n_base: u32,
    pub(crate) pool_blen: u32,
    pub(crate) n_defs: u32,
    pub(crate) n_fs: u32,
    pub(crate) n_fld: u32,
    pub(crate) option: u32,
    pub(crate) result: u32,
    pub(crate) boxed: u32,
}

const STACK_CAP: usize = 1 << 16;
const OCC_CAP: usize = 4096;
const DEF_CAP: usize = 4096;

/// Disagreements between the GPU and the twin (all zero is the pass condition).
#[derive(Default, Clone, Debug)]
pub struct Verify {
    pub fires: u64,
    pub items: u64,
    pub item_diffs: u64,
    pub drains: u64,
    pub drain_diffs: u64,
    pub drain_fallbacks: u64,
}

pub struct Metal {
    ctx: MetalContext,
    eb: GpuBuffer<[u32; 4]>,
    pb: GpuBuffer<u32>,
    defs: GpuBuffer<u32>,
    fs: GpuBuffer<u32>,
    fld: GpuBuffer<u32>,
    glob: Glob,
    ed: GpuBuffer<[u32; 4]>,
    pd: GpuBuffer<u32>,
    ed_len: usize,
    pd_len: usize,
    wave: u64,
    ast: GpuBuffer<u32>,
    ty: GpuBuffer<u32>,
    pexp: GpuBuffer<u32>,
    body_ret: GpuBuffer<u32>,
    ivar: GpuBuffer<u32>,
    bm: GpuBuffer<u8>,
    items: GpuBuffer<u32>,
    outs: GpuBuffer<u32>,
    stack: GpuBuffer<u32>,
    occ: GpuBuffer<u32>,
    defer: GpuBuffer<u32>,
    stats: GpuBuffer<u32>,
    chunk: GpuBuffer<ChunkD>,
    pub verify: Option<Verify>,
}

/// The def table the kernels read (`[kind, parent, name, type]` per def), and the globals of `base` and `st`.
pub(super) fn def_tables(base: &Tcx, st: &Statics) -> (Vec<u32>, Glob) {
    let defs = (0..st.def_kind.len()).flat_map(|d| [st.def_kind[d], st.def_parent[d], st.def_name[d], st.ty_of[d]]);
    let glob = Glob {
        n_base: base.ents.len() as u32,
        pool_blen: base.pool.len() as u32,
        n_defs: st.def_kind.len() as u32,
        n_fs: st.fld_start.len() as u32,
        n_fld: st.fld.len() as u32,
        option: st.option,
        result: st.result,
        boxed: st.boxed,
        ..Default::default()
    };
    (defs.collect(), glob)
}

/// Replaces `b` by a buffer of at least `need` elements (a power of two, 1024 at least) when it is smaller.
pub(super) fn grow<T: Copy>(ctx: &MetalContext, b: &mut GpuBuffer<T>, need: usize) -> Result<(), String> {
    if b.len() < need {
        *b = ctx.alloc_buffer::<T>(need.next_power_of_two().max(1024))?;
    }
    Ok(())
}

impl Metal {
    /// `base` is the interner every worker's solver starts from (`Prepared::tcx`).
    pub fn new(base: &Tcx, st: &Statics, verify: bool) -> Result<Metal, String> {
        // Not bounded in GPU time yet (docs/GPU-SAFETY.md, "Unbounded paths"): runs only with CONCORDE_GPU_UNBOUNDED=1.
        concorde_gpu::safety::unbounded(
            "the GPU type check's Metal backend (chk_fire, chk_fire_pat, chk_fire_field, chk_drain)",
        )?;
        let mut ctx = MetalContext::empty()?;
        let header = super::msl::header();
        ctx.add_libraries(&specs(&header))?;
        let (defs, glob) = def_tables(base, st);
        Ok(Metal {
            eb: ctx.upload_slice(&base.ents)?,
            pb: ctx.upload_slice(&base.pool)?,
            defs: ctx.upload_slice(&defs)?,
            fs: ctx.upload_slice(&st.fld_start)?,
            fld: ctx.upload_slice(&st.fld)?,
            glob,
            ed: ctx.alloc_buffer(1 << 16)?,
            pd: ctx.alloc_buffer(1 << 16)?,
            ed_len: 0,
            pd_len: 0,
            wave: u64::MAX,
            ast: ctx.alloc_buffer(1 << 16)?,
            ty: ctx.alloc_buffer(1 << 13)?,
            pexp: ctx.alloc_buffer(1 << 13)?,
            body_ret: ctx.alloc_buffer(1024)?,
            ivar: ctx.alloc_buffer(1 << 14)?,
            bm: ctx.alloc_buffer(1 << 13)?,
            items: ctx.alloc_buffer(8 << 12)?,
            outs: ctx.alloc_buffer(OUT_WORDS << 12)?,
            stack: ctx.alloc_buffer(2 * STACK_CAP)?,
            occ: ctx.alloc_buffer(OCC_CAP)?,
            defer: ctx.alloc_buffer(2 * DEF_CAP)?,
            stats: ctx.alloc_buffer(8)?,
            chunk: ctx.alloc_buffer(1)?,
            ctx,
            verify: verify.then(Verify::default),
        })
    }

    /// Appends the types (and list words) the solver interned since the last dispatch.
    fn sync_types(&mut self, tcx: &Tcx) -> Result<(), String> {
        let (nb, pbl) = (self.glob.n_base as usize, self.glob.pool_blen as usize);
        let (ne, np) = (tcx.ents.len() - nb, tcx.pool.len() - pbl);
        assert!(ne >= self.ed_len && np >= self.pd_len, "the solver's interner shrank without new_solver");
        if self.ed.len() < ne {
            let mut b = self.ctx.alloc_buffer::<[u32; 4]>((2 * ne).max(1 << 16))?;
            b.as_mut_slice()[..self.ed_len].copy_from_slice(&self.ed.as_slice()[..self.ed_len]);
            self.ed = b;
        }
        if self.pd.len() < np {
            let mut b = self.ctx.alloc_buffer::<u32>((2 * np).max(1 << 16))?;
            b.as_mut_slice()[..self.pd_len].copy_from_slice(&self.pd.as_slice()[..self.pd_len]);
            self.pd = b;
        }
        self.ed.as_mut_slice()[self.ed_len..ne].copy_from_slice(&tcx.ents[nb + self.ed_len..]);
        self.pd.as_mut_slice()[self.pd_len..np].copy_from_slice(&tcx.pool[pbl + self.pd_len..]);
        self.ed_len = ne;
        self.pd_len = np;
        Ok(())
    }

    fn chunk_desc(&self, chk: &Chk, n_nodes: usize, n_eqs: usize) -> ChunkD {
        ChunkD {
            n_nodes: n_nodes as u32,
            n_vars: chk.inf.ivar.len() as u32,
            n_bodies: chk.bi.len() as u32,
            n_delta: self.ed_len as u32,
            pool_dlen: self.pd_len as u32,
            phase: chk.phase as u32,
            stack_cap: STACK_CAP as u32,
            n_eqs: n_eqs as u32,
            def_cap: DEF_CAP as u32,
            occ_cap: OCC_CAP as u32,
            ..Default::default()
        }
    }

    fn upload_vars(&mut self, chk: &Chk) -> Result<(), String> {
        let n = chk.inf.ivar.len();
        grow(&self.ctx, &mut self.ivar, n)?;
        self.ivar.as_mut_slice()[..n].copy_from_slice(&chk.inf.ivar);
        Ok(())
    }

    fn load_wave(&mut self, chk: &Chk, w: &WaveCx) -> Result<(), String> {
        if self.wave == w.id {
            return Ok(());
        }
        let a = &w.ast;
        let n = a.len();
        grow(&self.ctx, &mut self.ast, 10 * n)?;
        let dst = self.ast.as_mut_slice();
        for g in 0..n {
            dst[10 * g..10 * g + 10].copy_from_slice(&[
                a.kind[g],
                a.flags[g],
                a.payload[g],
                a.size[g],
                a.parent[g],
                a.res[g],
                a.rest[g],
                a.lit[g],
                a.litval[g],
                a.lit_ty[g],
            ]);
        }
        grow(&self.ctx, &mut self.ty, n)?;
        self.ty.as_mut_slice()[..n].copy_from_slice(&chk.ty[..n]);
        grow(&self.ctx, &mut self.pexp, n)?;
        self.pexp.as_mut_slice()[..n].copy_from_slice(&chk.pexp[..n]);
        grow(&self.ctx, &mut self.body_ret, w.body_ret.len())?;
        self.body_ret.as_mut_slice()[..w.body_ret.len()].copy_from_slice(&w.body_ret);
        grow(&self.ctx, &mut self.bm, n)?;
        self.wave = w.id;
        Ok(())
    }

    fn try_fire(&mut self, chk: &Chk, w: &WaveCx, live: &[u32], rec: &mut Record) -> Result<Vec<Out>, String> {
        self.sync_types(&chk.s.tcx)?;
        self.load_wave(chk, w)?;
        self.upload_vars(chk)?;
        let n = w.ast.len();
        self.bm.as_mut_slice()[..n].copy_from_slice(&chk.bm[..n]);
        grow(&self.ctx, &mut self.items, 8 * live.len())?;
        grow(&self.ctx, &mut self.outs, OUT_WORDS * live.len())?;
        let it = self.items.as_mut_slice();
        for (j, &i) in live.iter().enumerate() {
            let p = chk.pend[i as usize];
            it[8 * j..8 * j + 8].copy_from_slice(&[p.kind as u32, p.body, p.node, p.a, p.b, p.c, 0, 0]);
        }
        self.chunk.as_mut_slice()[0] = self.chunk_desc(chk, n, 0);
        let glob = Glob { n_items: live.len() as u32, n_chunks: 1, ..self.glob };
        let b = self.ctx.begin_batch()?;
        b.bind_pipeline(self.ctx.pipeline(FIRE_KERNELS[0]));
        b.set_buffer(0, &self.eb);
        b.set_buffer(1, &self.ed);
        b.set_buffer(2, &self.pb);
        b.set_buffer(3, &self.pd);
        b.set_buffer(4, &self.ivar);
        b.set_buffer(5, &self.ty);
        b.set_buffer(6, &self.pexp);
        b.set_buffer(7, &self.bm);
        b.set_buffer(8, &self.ast);
        b.set_buffer(9, &self.defs);
        b.set_buffer(10, &self.fs);
        b.set_buffer(11, &self.fld);
        b.set_buffer(12, &self.body_ret);
        b.set_buffer(13, &self.items);
        b.set_buffer(14, &self.chunk);
        b.set_bytes(15, &glob);
        b.set_buffer(16, &self.outs);
        for k in FIRE_KERNELS {
            b.bind_pipeline(self.ctx.pipeline(k));
            b.dispatch_threads(live.len(), 64);
        }
        rec.gpu_ms += b.commit_and_wait()?;
        rec.batches += 1;
        let o = self.outs.as_slice();
        Ok((0..live.len()).map(|j| Out { w: o[OUT_WORDS * j..OUT_WORDS * (j + 1)].try_into().unwrap() }).collect())
    }

    /// `None` when the GPU drain reported a status (the caller redoes it on the CPU).
    fn try_drain(&mut self, chk: &mut Chk, rec: &mut Record) -> Result<Option<DrainOut>, String> {
        self.sync_types(&chk.s.tcx)?;
        self.upload_vars(chk)?;
        let ne = chk.inf.eqs.len();
        if ne > STACK_CAP {
            return Ok(None);
        }
        let st = self.stack.as_mut_slice();
        for (j, &(a, b)) in chk.inf.eqs.iter().enumerate() {
            st[2 * j] = a;
            st[2 * j + 1] = b;
        }
        self.chunk.as_mut_slice()[0] = self.chunk_desc(chk, 0, ne);
        let glob = Glob { n_chunks: 1, ..self.glob };
        let b = self.ctx.begin_batch()?;
        b.bind_pipeline(self.ctx.pipeline("chk_drain"));
        b.set_buffer(0, &self.eb);
        b.set_buffer(1, &self.ed);
        b.set_buffer(2, &self.pb);
        b.set_buffer(3, &self.pd);
        b.set_buffer(4, &self.ivar);
        b.set_buffer(5, &self.stack);
        b.set_buffer(6, &self.occ);
        b.set_buffer(7, &self.defer);
        b.set_buffer(8, &self.chunk);
        b.set_bytes(9, &glob);
        b.set_buffer(10, &self.stats);
        b.dispatch_threads(1, 1);
        let ms = b.commit_and_wait()?;
        rec.gpu_ms += ms;
        rec.gpu_drain_ms += ms;
        rec.batches += 1;
        let s = self.stats.as_slice();
        rec.gpu_drain_steps += s[1] as u64;
        if s[0] != 0 {
            return Ok(None);
        }
        let nv = chk.inf.ivar.len();
        chk.inf.ivar.copy_from_slice(&self.ivar.as_slice()[..nv]);
        chk.inf.eqs.clear();
        chk.inf.queue_drained();
        let d = self.defer.as_slice();
        let deferred = (0..s[4] as usize).map(|j| (d[2 * j], d[2 * j + 1])).collect();
        Ok(Some(DrainOut {
            steps: s[1] as u64,
            mismatches: s[2] as u64,
            max_chain: s[3],
            deferred,
            ..Default::default()
        }))
    }
}

impl Backend for Metal {
    fn drain(&mut self, chk: &mut Chk, rec: &mut Record) {
        if chk.inf.eqs.is_empty() {
            return note_drain(chk, &DrainOut::default(), rec);
        }
        // `chk_drain` and its twin predate const inference variables: a chunk that has any drains on the CPU.
        if !chk.const_vars.is_empty() {
            return Twin.drain(chk, rec);
        }
        let check = self.verify.is_some().then(|| {
            let (mut iv, mut st) = (chk.inf.ivar.clone(), chk.inf.eqs.clone());
            let mut o = DrainOut::default();
            let tys = super::tys::Tys { ents: &chk.s.tcx.ents, pool: &chk.s.tcx.pool };
            super::unify::drain(&tys, &mut iv, &mut st, &mut o);
            (iv, o)
        });
        match self.try_drain(chk, rec).expect("GPU drain") {
            Some(o) => {
                if let (Some(v), Some((iv, t))) = (self.verify.as_mut(), check) {
                    v.drains += 1;
                    let same = iv == chk.inf.ivar
                        && t.deferred == o.deferred
                        && t.steps == o.steps
                        && t.mismatches == o.mismatches
                        && t.max_chain == o.max_chain;
                    v.drain_diffs += !same as u64;
                }
                note_drain(chk, &o, rec);
            }
            None => {
                if let Some(v) = self.verify.as_mut() {
                    v.drain_fallbacks += 1;
                }
                rec.gpu_fallbacks += 1;
                Twin.drain(chk, rec);
            }
        }
    }

    fn fire(&mut self, chk: &Chk, w: &WaveCx, live: &[u32], rec: &mut Record) -> Vec<Out> {
        if live.is_empty() {
            return vec![];
        }
        let outs = self.try_fire(chk, w, live, rec).expect("GPU item rules");
        if let Some(v) = self.verify.as_mut() {
            let twin = Twin.fire(chk, w, live, &mut Record::default());
            v.fires += 1;
            v.items += live.len() as u64;
            for (a, b) in outs.iter().zip(&twin) {
                let same = a.verdict() == b.verdict() && (a.verdict() == CPU || a == b);
                v.item_diffs += !same as u64;
            }
        }
        outs
    }

    fn new_solver(&mut self) {
        self.ed_len = 0;
        self.pd_len = 0;
    }

    fn finish(&mut self, rec: &mut Record) {
        if let Some(v) = &self.verify {
            rec.verify[0] += v.items;
            rec.verify[1] += v.item_diffs;
            rec.verify[2] += v.drains;
            rec.verify[3] += v.drain_diffs;
        }
    }
}
