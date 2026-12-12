//! The GPU side of `gpu::lockstep`: the buffers workers fill (node tables, one slot per worker and group), the
//! requests workers send, and the GPU thread that turns ready submissions into command buffers, up to
//! `Opts::depth` of them in flight.

use super::flat::Statics;
use super::metal::{ChunkD, FIRE_KERNELS, Glob};
use super::out::OUT_WORDS;
use super::resolve;
use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext, PendingBatch};
use concorde_ty::solve_cpu::Tcx;
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

/// What the GPU side did.
#[derive(Default, Clone, Debug)]
pub struct GpuStats {
    /// Metal context, libraries and the static tables.
    pub setup_ms: f64,
    pub gpu_ms: f64,
    pub cmd_buffers: u64,
    pub submits: u64,
    pub items: u64,
    /// Time workers spent waiting for records, and working (CPU drains, fires, uploads), summed over workers.
    pub wait_ms: f64,
    pub cpu_ms: f64,
    /// Chunks checked on the CPU path instead (a solver panic in a worker).
    pub cpu_chunks: usize,
    /// The first GPU error; every round after it was decided on the CPU (the results are complete either way).
    pub error: Option<String>,
}

/// The libraries of the item kernels (give them to `concorde_gpu::boot::prewarm` early: a cold build takes about
/// 140 ms, and the context adopts what the boot threads built).
pub fn specs() -> Vec<concorde_gpu::LibrarySpec<'static>> {
    super::metal::specs(&super::msl::header()).into_iter().filter(|s| !s.kernels.contains(&"chk_drain")).collect()
}

/// Items per command buffer at most (more ready submissions wait for the next one).
const MAX_CMD_ITEMS: usize = 1 << 20;

/// A raw view of a GPU buffer, for worker threads (each slot is written by one worker while the GPU does not use it;
/// the node tables by the worker owning the chunk, in that chunk's range).
#[derive(Clone, Copy)]
pub(super) struct Raw<T> {
    p: *mut T,
    len: usize,
}
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}

impl<T: Copy> Raw<T> {
    pub(super) fn of(b: &mut GpuBuffer<T>) -> Raw<T> {
        let s = b.as_mut_slice();
        Raw { p: s.as_mut_ptr(), len: s.len() }
    }
    /// # Safety: no one else (GPU included) touches `at..at + n` meanwhile.
    pub(super) unsafe fn slice<'x>(self, at: usize, n: usize) -> &'x mut [T] {
        assert!(at + n <= self.len, "slot buffer overflow");
        unsafe { std::slice::from_raw_parts_mut(self.p.add(at), n) }
    }
}

/// The per-node and per-body tables of every chunk (chunk `c`'s nodes start at `node_off[c]`).
#[derive(Clone, Copy)]
pub(super) struct Nodes {
    pub(super) ast: Raw<u32>,
    pub(super) ty: Raw<u32>,
    pub(super) pexp: Raw<u32>,
    pub(super) bm: Raw<u8>,
    pub(super) body_ret: Raw<u32>,
    /// `chk_resolve`'s outputs per node (`gpu::resolve`).
    pub(super) rty: Raw<u32>,
    pub(super) rpe: Raw<u32>,
}

/// Capacities of a slot.
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Caps {
    pub(super) items: usize,
    pub(super) chunks: usize,
    pub(super) ivar: usize,
    pub(super) ed: usize,
    pub(super) pd: usize,
}

impl Caps {
    pub(super) fn covers(&self, o: &Caps) -> bool {
        self.items >= o.items && self.chunks >= o.chunks && self.ivar >= o.ivar && self.ed >= o.ed && self.pd >= o.pd
    }
}

/// A slot's buffers as a worker sees them.
#[derive(Clone, Copy)]
pub(super) struct View {
    pub(super) items: Raw<u32>,
    pub(super) outs: Raw<u32>,
    pub(super) chunks: Raw<ChunkD>,
    pub(super) ivar: Raw<u32>,
    pub(super) ed: Raw<[u32; 4]>,
    pub(super) pd: Raw<u32>,
    pub(super) caps: Caps,
}

pub(super) struct SlotBufs {
    items: GpuBuffer<u32>,
    outs: GpuBuffer<u32>,
    chunks: GpuBuffer<ChunkD>,
    ivar: GpuBuffer<u32>,
    ed: GpuBuffer<[u32; 4]>,
    pd: GpuBuffer<u32>,
    caps: Caps,
}

impl SlotBufs {
    pub(super) fn new(ctx: &MetalContext, c: Caps) -> Result<SlotBufs, String> {
        Ok(SlotBufs {
            items: ctx.alloc_buffer(8 * c.items.max(1))?,
            outs: ctx.alloc_buffer(OUT_WORDS * c.items.max(1))?,
            chunks: ctx.alloc_buffer(c.chunks.max(1))?,
            ivar: ctx.alloc_buffer(c.ivar.max(1))?,
            ed: ctx.alloc_buffer(c.ed.max(1))?,
            pd: ctx.alloc_buffer(c.pd.max(1))?,
            caps: c,
        })
    }

    /// Grows to cover `need`, keeping the type delta (the only contents that outlive a submission).
    pub(super) fn grow(
        &mut self,
        ctx: &MetalContext,
        need: Caps,
        ed_keep: usize,
        pd_keep: usize,
    ) -> Result<(), String> {
        let up = |have: usize, want: usize| if want > have { want.next_power_of_two() } else { have };
        let c = Caps {
            items: up(self.caps.items, need.items),
            chunks: up(self.caps.chunks, need.chunks),
            ivar: up(self.caps.ivar, need.ivar),
            ed: up(self.caps.ed, need.ed),
            pd: up(self.caps.pd, need.pd),
        };
        let mut n = SlotBufs::new(ctx, c)?;
        n.ed.as_mut_slice()[..ed_keep].copy_from_slice(&self.ed.as_slice()[..ed_keep]);
        n.pd.as_mut_slice()[..pd_keep].copy_from_slice(&self.pd.as_slice()[..pd_keep]);
        *self = n;
        Ok(())
    }

    pub(super) fn view(&mut self) -> View {
        View {
            items: Raw::of(&mut self.items),
            outs: Raw::of(&mut self.outs),
            chunks: Raw::of(&mut self.chunks),
            ivar: Raw::of(&mut self.ivar),
            ed: Raw::of(&mut self.ed),
            pd: Raw::of(&mut self.pd),
            caps: self.caps,
        }
    }
}

pub(super) enum Req {
    /// Slot `slot` holds `n_items` items of `n_chunks` chunks: decide them; and resolve the node types of the finished
    /// chunks `res` (`(chunk index in the slot, nodes)`).
    Submit { slot: usize, n_items: usize, n_chunks: usize, res: Vec<(u32, u32)> },
    /// Slot `slot` needs at least these capacities (it is idle), keeping its first `ed`/`pd` delta entries.
    Grow { slot: usize, need: Caps, ed: usize, pd: usize },
    /// A command buffer finished (from its completion handler).
    Landed,
    /// A worker is done (sent when its thread ends, unwinding included): it has no request outstanding.
    Bye,
}

/// Sends `Req::Bye` when dropped.
pub(super) struct Bye(pub(super) Sender<Req>);

impl Drop for Bye {
    fn drop(&mut self) {
        let _ = self.0.send(Req::Bye);
    }
}

/// A submission: slot, items, chunks, finished chunks to resolve.
pub(super) type Sub = (usize, usize, usize, Vec<(u32, u32)>);

/// A command buffer in flight: the submissions it decides.
pub(super) struct Flight {
    pending: PendingBatch,
    subs: Vec<Sub>,
    items: usize,
}

pub(super) enum Rep {
    Done,
    View(View),
    Failed(String),
}

/// The GPU side: the context, the static tables, the node tables and the slots.
pub(super) struct Gpu {
    ctx: MetalContext,
    eb: GpuBuffer<[u32; 4]>,
    pb: GpuBuffer<u32>,
    defs: GpuBuffer<u32>,
    fs: GpuBuffer<u32>,
    fld: GpuBuffer<u32>,
    ast: GpuBuffer<u32>,
    ty: GpuBuffer<u32>,
    pexp: GpuBuffer<u32>,
    bm: GpuBuffer<u8>,
    body_ret: GpuBuffer<u32>,
    rty: GpuBuffer<u32>,
    rpe: GpuBuffer<u32>,
    glob: Glob,
    pub(super) slots: Vec<SlotBufs>,
}

impl Gpu {
    pub(super) fn new(
        base: &Tcx,
        st: &Statics,
        n_nodes: usize,
        n_bodies: usize,
        n_slots: usize,
        c: Caps,
    ) -> Result<Gpu, String> {
        // Not bounded in GPU time yet (docs/GPU-SAFETY.md, "Unbounded paths"): runs only with CONCORDE_GPU_UNBOUNDED=1.
        concorde_gpu::safety::unbounded("the GPU type check (chk_fire, chk_fire_pat, chk_fire_field, chk_resolve)")?;
        let t = Instant::now();
        let mut ctx = MetalContext::empty()?;
        let t_ctx = t.elapsed().as_secs_f64() * 1e3;
        ctx.add_libraries(&specs())?;
        let t_lib = t.elapsed().as_secs_f64() * 1e3;
        let mut defs = Vec::with_capacity(st.def_kind.len() * 4);
        for d in 0..st.def_kind.len() {
            defs.extend_from_slice(&[st.def_kind[d], st.def_parent[d], st.def_name[d], st.ty_of[d]]);
        }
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
        let slots = (0..n_slots).map(|_| SlotBufs::new(&ctx, c)).collect::<Result<Vec<_>, _>>()?;
        if std::env::var_os("CONCORDE_CHECK_GPU_TRACE").is_some() {
            eprintln!(
                "[lockstep] context {t_ctx:.1} ms, libraries {:.1} ms, tables {:.1} ms",
                t_lib - t_ctx,
                t.elapsed().as_secs_f64() * 1e3 - t_lib
            );
        }
        Ok(Gpu {
            eb: ctx.upload_slice(&base.ents)?,
            pb: ctx.upload_slice(&base.pool)?,
            defs: ctx.upload_slice(&defs)?,
            fs: ctx.upload_slice(&st.fld_start)?,
            fld: ctx.upload_slice(&st.fld)?,
            ast: ctx.alloc_buffer(10 * n_nodes.max(1))?,
            ty: ctx.alloc_buffer(n_nodes.max(1))?,
            pexp: ctx.alloc_buffer(n_nodes.max(1))?,
            bm: ctx.alloc_buffer(n_nodes.max(1))?,
            body_ret: ctx.alloc_buffer(n_bodies.max(1))?,
            rty: ctx.alloc_buffer(n_nodes.max(1))?,
            rpe: ctx.alloc_buffer(n_nodes.max(1))?,
            glob,
            slots,
            ctx,
        })
    }

    pub(super) fn nodes(&mut self) -> Nodes {
        Nodes {
            ast: Raw::of(&mut self.ast),
            ty: Raw::of(&mut self.ty),
            pexp: Raw::of(&mut self.pexp),
            bm: Raw::of(&mut self.bm),
            body_ret: Raw::of(&mut self.body_ret),
            rty: Raw::of(&mut self.rty),
            rpe: Raw::of(&mut self.rpe),
        }
    }

    /// One command buffer over the submissions `subs`, encoded, not committed.
    pub(super) fn decide(&self, subs: &[Sub]) -> Result<CommandBatch, String> {
        let b = self.ctx.begin_batch()?;
        for k in FIRE_KERNELS {
            b.bind_pipeline(self.ctx.pipeline(k));
            b.set_buffer(0, &self.eb);
            b.set_buffer(2, &self.pb);
            b.set_buffer(5, &self.ty);
            b.set_buffer(6, &self.pexp);
            b.set_buffer(7, &self.bm);
            b.set_buffer(8, &self.ast);
            b.set_buffer(9, &self.defs);
            b.set_buffer(10, &self.fs);
            b.set_buffer(11, &self.fld);
            b.set_buffer(12, &self.body_ret);
            for &(s, n_items, n_chunks, _) in subs {
                let sl = &self.slots[s];
                let glob = Glob { n_items: n_items as u32, n_chunks: n_chunks as u32, ..self.glob };
                b.set_buffer(1, &sl.ed);
                b.set_buffer(3, &sl.pd);
                b.set_buffer(4, &sl.ivar);
                b.set_buffer(13, &sl.items);
                b.set_buffer(14, &sl.chunks);
                b.set_bytes(15, &glob);
                b.set_buffer(16, &sl.outs);
                b.dispatch_threads(n_items, 64);
            }
        }
        if subs.iter().any(|s| !s.3.is_empty()) {
            b.bind_pipeline(self.ctx.pipeline(resolve::KERNEL));
            b.set_buffer(0, &self.eb);
            b.set_buffer(3, &self.ty);
            b.set_buffer(4, &self.pexp);
            b.set_buffer(7, &self.rty);
            b.set_buffer(8, &self.rpe);
            for (s, .., res) in subs {
                let sl = &self.slots[*s];
                b.set_buffer(1, &sl.ed);
                b.set_buffer(2, &sl.ivar);
                b.set_buffer(5, &sl.chunks);
                for &(chunk, n) in res {
                    b.set_bytes(6, &resolve::RGlob { chunk, n_base: self.glob.n_base });
                    b.dispatch_threads(n as usize, 64);
                }
            }
        }
        Ok(b)
    }
}

/// The GPU thread: serves the workers' requests until every worker said `Bye` and no buffer is in flight. A GPU error
/// is kept in `err` (the first one) and every later submission is answered `Failed`.
#[allow(clippy::too_many_arguments)]
pub(super) fn serve(
    gpu: &mut Gpu,
    req_rx: &Receiver<Req>,
    req_tx: &Sender<Req>,
    rep_tx: &[Sender<Rep>],
    threads: usize,
    depth: usize,
    gs: &mut GpuStats,
    err: &mut Option<String>,
) {
    // The GPU thread: every submission that is ready goes into the next command buffer (several if they
    // hold more than `MAX_CMD_ITEMS` items) as soon as fewer than `depth` buffers are in flight; buffers retire
    // in commit order. After a GPU error nothing more is committed and the workers decide on the CPU.
    let mut queued: Vec<Sub> = vec![];
    let mut flights: VecDeque<Flight> = VecDeque::new();
    let mut byes = 0;
    while byes < threads || !flights.is_empty() || !queued.is_empty() {
        let room = !queued.is_empty() && flights.len() < depth;
        let first = if room { req_rx.try_recv().ok() } else { req_rx.recv().ok() };
        for r in first.into_iter().chain(std::iter::from_fn(|| req_rx.try_recv().ok())) {
            match r {
                Req::Submit { slot, n_items, n_chunks, res } => queued.push((slot, n_items, n_chunks, res)),
                Req::Grow { slot, need, ed, pd } => {
                    let s = &mut gpu.slots[slot];
                    let rep = match s.grow(&gpu.ctx, need, ed, pd) {
                        Ok(()) => Rep::View(s.view()),
                        Err(e) => Rep::Failed(e),
                    };
                    let _ = rep_tx[slot].send(rep);
                }
                Req::Landed => {}
                Req::Bye => byes += 1,
            }
        }
        while flights.front().is_some_and(|f| f.pending.is_complete()) {
            let f = flights.pop_front().unwrap();
            let ok = match f.pending.wait() {
                Ok(ms) => {
                    gs.gpu_ms += ms;
                    gs.cmd_buffers += 1;
                    gs.submits += f.subs.len() as u64;
                    gs.items += f.items as u64;
                    true
                }
                Err(e) => {
                    err.get_or_insert(e);
                    false
                }
            };
            for &(slot, ..) in &f.subs {
                let _ = rep_tx[slot].send(if ok { Rep::Done } else { Rep::Failed(String::new()) });
            }
        }
        while !queued.is_empty() && (err.is_some() || flights.len() < depth) {
            let (mut j, mut items) = (0, 0usize);
            while j < queued.len() && (j == 0 || items + queued[j].1 <= MAX_CMD_ITEMS) {
                items += queued[j].1;
                j += 1;
            }
            let subs: Vec<_> = queued.drain(..j).collect();
            if err.is_none() {
                let landed = req_tx.clone();
                let commit = gpu.decide(&subs).and_then(|b| {
                    b.commit_notify(move || {
                        let _ = landed.send(Req::Landed);
                    })
                });
                match commit {
                    Ok(pending) => {
                        flights.push_back(Flight { pending, subs, items });
                        continue;
                    }
                    Err(e) => *err = Some(e),
                }
            }
            for &(slot, ..) in &subs {
                let _ = rep_tx[slot].send(Rep::Failed(String::new()));
            }
        }
    }
}
