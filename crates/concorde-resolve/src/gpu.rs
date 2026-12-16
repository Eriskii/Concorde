//! Dispatch helpers: counts that live on the GPU and indirect dispatch sized from them, and the chain of command buffers
//! they are encoded into.
//!
//! Every list length of the resolver is a slot of one `counts` buffer. `plan` turns all slots into indirect
//! dispatch records (`args`), `dispatch` binds a slot's count at buffer 30 and launches a kernel over it. Every
//! looping launch names the per-thread cap of its kernel (`consts::cap`) and its share of a pool (`consts::pool`).
//!
//! `Gpu` is a chain of command buffers (`docs/GPU-SAFETY.md`): dispatches go into the current one while its worst case
//! in the conservative class (`crate::bound`) with theirs stays within `safety::TARGET_MS`; the next one that does not
//! fit ends it (committed at once, so the GPU starts on it) and starts the next. A dispatch whose share does not fit
//! beside its own cap is cut into parts (`dispatch_parts`, `Params::part`), each a share that does. Command buffer `k`
//! of the chain charges the pool word `st::POOL0 + k % st::POOLS`; its first dispatch arms it (`res_arm`) with the
//! value the host wrote before the commit (word `k % st::POOLS` of a small buffer of the chain's own, which the GPU only
//! reads) if the word of the buffer before it is still alive, so a thread that runs out of fuel stops the rest of the
//! chain, and the host reads each word after completion (`submit::wait_all`). The host writes the status words only
//! before the chain's first commit (the GPU writes their neighbours while the chain runs).

use crate::bound::{Bound, pool_of};
use crate::consts::{slot, st};
use crate::submit::{At, Sent};
use crate::tables::Resolved;
use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext, safety};
use std::cell::{Ref, RefCell};

pub const TG: usize = 256;
/// Buffer index of the dispatch count in every kernel that has one.
pub const BUF_N: usize = 30;

/// The command buffer being encoded and what the chain committed before it.
struct State {
    /// `None` only between a commit and the next `begin_batch`.
    batch: Option<CommandBatch>,
    bound: Bound,
    /// Its place in the chain (its pool word is `st::POOL0 + k % st::POOLS`).
    k: usize,
    /// Its looping dispatches, and the sum of their shares.
    loops: usize,
    shares: u64,
    /// Pools of its own besides its word (`res_imp_emit`'s), as armed.
    extra: Vec<(At, u32)>,
    sent: Vec<Sent>,
}

/// A chain of command buffers being encoded (see the module docs).
pub struct Gpu<'a> {
    pub ctx: &'a MetalContext,
    pub counts: &'a GpuBuffer<u32>,
    pub counts_aligned: &'a GpuBuffer<u32>,
    pub args: &'a GpuBuffer<u32>,
    /// The status words (the pool words are zeroed before the first commit), and the pool values the host writes before
    /// each commit, which the GPU only reads.
    status: GpuBuffer<u32>,
    values: GpuBuffer<u32>,
    /// The arena size the shares scale with, every pool's limit (`Limits::pool_max`), and whether the caps are wide.
    nodes: u64,
    pool_max: u64,
    pub wide: bool,
    st: RefCell<State>,
}

/// What a chain names its first command buffer before any looping dispatch.
const UNNAMED: &str = "resolver";

impl<'a> Gpu<'a> {
    /// A new chain over the tables of `r`, its first command buffer begun, its pools in `r.status`.
    pub fn begin(ctx: &'a MetalContext, r: &'a Resolved) -> Result<Gpu<'a>, String> {
        let g = Gpu::over(ctx, r, r.status.reinterpret::<u32>(), r.n_nodes_cap as u64)?;
        g.arm_from(&g.status, st::ONE);
        Ok(g)
    }

    /// A new chain over the tables of `r` whose pools live in `status` (a copy of the status words, for the body
    /// resolver), its shares scaled to `nodes` nodes. Its first command buffer arms its pool only where the caller says
    /// (`arm_from`).
    pub fn over(ctx: &'a MetalContext, r: &'a Resolved, status: GpuBuffer<u32>, nodes: u64) -> Result<Gpu<'a>, String> {
        let mut status = status;
        // Nothing of the chain is committed yet, and whatever wrote these words before it is complete.
        status.as_mut_slice()[st::ONE] = 1;
        status.as_mut_slice()[st::POOL0..st::POOL0 + st::POOLS].fill(0);
        let values = ctx.alloc_zeroed::<u32>(st::POOLS * slot::STRIDE)?;
        let batch = ctx.begin_batch()?;
        Ok(Gpu {
            ctx,
            counts: &r.counts,
            counts_aligned: &r.counts_aligned,
            args: &r.args,
            status,
            values,
            nodes,
            pool_max: r.limits.pool_max,
            wide: r.limits.wide,
            st: RefCell::new(State {
                batch: Some(batch),
                bound: Bound::new(UNNAMED),
                k: 0,
                loops: 0,
                shares: 0,
                extra: Vec::new(),
                sent: Vec::new(),
            }),
        })
    }

    /// The command buffer being encoded.
    pub fn batch(&self) -> Ref<'_, CommandBatch> {
        Ref::map(self.st.borrow(), |s| s.batch.as_ref().expect("a command buffer being encoded"))
    }

    /// The status word that holds the pool of the command buffer being encoded.
    pub fn pool_word(&self) -> usize {
        st::POOL0 + self.st.borrow().k % st::POOLS
    }

    /// A dispatch's share of a pool for `steps` steps on the std graph (`consts::pool::share`), on this arena; in a wide
    /// run (after a run whose threads ran out of fuel, maybe because the input is denser than std's) `WIDE` times that.
    pub fn share(&self, steps: u64) -> u64 {
        let s = crate::consts::pool::share(steps, self.nodes);
        if self.wide { s.saturating_mul(crate::consts::pool::WIDE) } else { s }
    }

    /// The most pool a command buffer may hold beside a dispatch of `cap` steps (and nothing else).
    pub(crate) fn room(cap: u32) -> u64 {
        let ms = safety::TARGET_MS - safety::branchy_buffer_ms(&[cap as u64], 0, 0);
        (ms.max(0.0) * 1e3 * safety::STEPS_PER_US / safety::BRANCHY_DERATE) as u64
    }

    /// Parts a dispatch of `cap` steps and a share of `share` is cut into, so that each part's share fits beside it
    /// (leaving 1 step of headroom for `commit_current`'s minimum status pool when an own pool is attached).
    pub fn parts_for(cap: u32, share: u64) -> u32 {
        share.div_ceil(Self::room(cap).saturating_sub(1).max(1)).clamp(1, 1 << 16) as u32
    }

    /// Makes room for a looping dispatch of `kernel` with at most `cap` steps per thread, a share of `share` steps of
    /// the command buffer's pool and maybe a pool of its own (`extra`: where it lives and its steps, written by the
    /// caller): ends the command buffer first if its worst case with them would be over the target. The caller encodes
    /// the dispatch next.
    pub(crate) fn need(
        &self,
        kernel: &'static str,
        cap: u32,
        share: u64,
        extra: Option<(At, u32)>,
    ) -> Result<(), String> {
        if cap == 0 && share == 0 && extra.is_none() {
            return Ok(());
        }
        // A share that does not fit beside its own cap is cut to what does (the pool may then run out: the stage is
        // redone, `pipeline.rs`); `dispatch_parts` cuts it into parts instead.
        let own = extra.map_or(0, |e| e.1 as u64);
        let share = share.min(Self::room(cap).saturating_sub(own));
        let fits = {
            let s = self.st.borrow();
            let pool_now = s.shares.max(1) + s.extra.iter().map(|e| e.1 as u64).sum::<u64>();
            s.loops == 0
                || safety::branchy_buffer_ms(&s.bound.caps, 0, pool_now)
                    + safety::branchy_buffer_ms(&[cap as u64], 0, share + own)
                    <= safety::TARGET_MS
        };
        if !fits {
            self.cut()?;
        }
        let mut s = self.st.borrow_mut();
        if s.loops == 0 {
            s.bound.name = kernel;
        }
        s.bound.cap(cap);
        s.shares += share;
        s.extra.extend(extra);
        s.loops += 1;
        Ok(())
    }

    /// Ends the command buffer being encoded: writes its pool's value, checks its worst case, commits it and begins the
    /// next, whose first dispatch arms its pool from this one's.
    fn cut(&self) -> Result<(), String> {
        let from = self.commit_current()?;
        let mut s = self.st.borrow_mut();
        s.k += 1;
        // The word the next buffer takes was the pool of the one `POOLS` before it: wait for every buffer so far (the
        // host writes the status words only while none of the chain runs), then empty it.
        if s.k >= st::POOLS {
            for x in s.sent.iter_mut() {
                x.settle(self.status.as_slice())?;
            }
            let w = st::POOL0 + s.k % st::POOLS;
            self.status.reinterpret::<u32>().as_mut_slice()[w] = 0;
        }
        s.batch = Some(self.ctx.begin_batch()?);
        s.bound = Bound::new(UNNAMED);
        (s.loops, s.shares) = (0, 0);
        drop(s);
        self.arm_from(&self.status, from);
        Ok(())
    }

    /// Commits the command buffer being encoded (its pool's value written first); returns its pool word.
    fn commit_current(&self) -> Result<usize, String> {
        let mut s = self.st.borrow_mut();
        let w = s.k % st::POOLS;
        let value = pool_of(s.shares.max(1), self.pool_max).max(1);
        let mut bound = std::mem::replace(&mut s.bound, Bound::new(UNNAMED));
        let extra = std::mem::take(&mut s.extra);
        bound.pool = value as u64 + extra.iter().map(|e| e.1 as u64).sum::<u64>();
        if let Err(e) = bound.check() {
            for x in s.sent.drain(..) {
                x.abandon();
            }
            return Err(e);
        }
        // A word of a buffer the GPU only reads (and that no command buffer committed yet has read): the value the
        // first dispatch of this one arms its pool with (256-byte strided for `MTLGPUFamilyMac2` constant bindings).
        self.values.reinterpret::<u32>().as_mut_slice()[w * slot::STRIDE] = value;
        let batch = s.batch.take().expect("a command buffer being encoded");
        let mut pools = vec![(At::Status(st::POOL0 + w), value)];
        pools.extend(extra);
        s.sent.push(Sent::new(bound, pools, batch.commit()));
        Ok(st::POOL0 + w)
    }

    /// Arms the pool word of the command buffer being encoded with its value if word `from` of `buf` is alive (the
    /// body resolver's header pass: from its counting pass's pool, so the paths do not run on a count that ran out).
    pub fn arm_from(&self, buf: &GpuBuffer<u32>, from: usize) {
        let w = self.st.borrow().k % st::POOLS;
        let val_off = w * slot::STRIDE * 4;
        assert!(val_off.is_multiple_of(256), "concorde-resolve constant buffer offset {val_off} must be 256-byte aligned");
        let b = &self.batch();
        b.bind_pipeline(self.ctx.pipeline("res_arm"));
        b.set_buffer_offset(0, buf, from * 4);
        b.set_buffer_offset(1, &self.status, (st::POOL0 + w) * 4);
        b.set_buffer_offset(2, &self.values, val_off);
        b.dispatch_threads(1, 1);
    }

    /// Ends the chain: commits the command buffer being encoded and returns every committed one, in order.
    pub fn finish(self) -> Result<Vec<Sent>, String> {
        self.commit_current()?;
        Ok(self.st.into_inner().sent)
    }

    /// Computes the indirect dispatch records of every slot from the counts written so far.
    pub fn plan(&self) {
        let b = &self.batch();
        b.bind_pipeline(self.ctx.pipeline("res_plan"));
        b.set_buffer(0, self.counts);
        b.set_buffer(1, self.args);
        b.set_bytes(2, &(slot::N as u32));
        b.set_buffer(3, self.counts_aligned);
        b.dispatch_threads(slot::N, 32);
    }

    /// Launches `kernel` over the items of `slot` (threads = count, or threadgroups = count for `slot::BLOCKS`), each
    /// thread with at most `cap` steps and all of them a share of `share` steps of the pool. `bind` sets the kernel's
    /// buffers (the pool at `pool_word()`); the count is bound at buffer 30.
    pub fn dispatch(
        &self,
        kernel: &'static str,
        slot: usize,
        cap: u32,
        share: u64,
        bind: impl FnOnce(&CommandBatch),
    ) -> Result<(), String> {
        self.need(kernel, cap, share, None)?;
        let off = slot * slot::STRIDE * 4;
        assert!(off.is_multiple_of(256), "concorde-resolve constant buffer offset {off} must be 256-byte aligned");
        let b = &self.batch();
        b.bind_pipeline(self.ctx.pipeline(kernel));
        bind(b);
        b.set_buffer_offset(BUF_N, self.counts_aligned, off);
        b.dispatch_threadgroups_indirect(self.args, slot * 4, TG);
        Ok(())
    }

    /// `dispatch` cut into as many parts as its share needs (`parts_for`), part after part (each in the command buffer
    /// it fits in): `bind` gets the part and the number of parts (`Params::part`, `Params::parts`).
    pub fn dispatch_parts(
        &self,
        kernel: &'static str,
        slot: usize,
        cap: u32,
        share: u64,
        bind: impl Fn(&CommandBatch, u32, u32),
    ) -> Result<(), String> {
        let k = Self::parts_for(cap, share);
        for part in 0..k {
            self.dispatch(kernel, slot, cap, share.div_ceil(k as u64), |b| bind(b, part, k))?;
        }
        Ok(())
    }

    /// `n` threads (a host-known count) cut into as many parts as the share needs (`parts_for`), part after part, each
    /// part's threads the first of its range (the kernel adds the start: `part_range`); `bind` gets the part and the
    /// number of parts.
    #[allow(clippy::too_many_arguments)]
    pub fn threads_parts(
        &self,
        kernel: &'static str,
        n: usize,
        tg: usize,
        cap: u32,
        share: u64,
        bind: impl Fn(&CommandBatch, u32, u32),
    ) -> Result<(), String> {
        let k = Self::parts_for(cap, share);
        let per = n.div_ceil(k as usize).max(1);
        for part in 0..k {
            self.need(kernel, cap, share.div_ceil(k as u64), None)?;
            let b = &self.batch();
            b.bind_pipeline(self.ctx.pipeline(kernel));
            bind(b, part, k);
            b.dispatch_threads(per, tg);
        }
        Ok(())
    }

    /// `dispatch` for a kernel with a pool of its own besides the command buffer's (`res_imp_emit`, which has no buffer
    /// slot left for the status words), cut into parts (`parts_for`) when its share exceeds one command buffer's room:
    /// part 0 arms `to.0[to.1]` from the command buffer's status pool, later parts arm it from itself so an emptied
    /// pool stops all subsequent parts.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_own_pool(
        &self,
        kernel: &'static str,
        slot: usize,
        cap: u32,
        share: u64,
        to: (&GpuBuffer<u32>, usize, At),
        bind: impl Fn(&CommandBatch, u32, u32),
    ) -> Result<(), String> {
        let k = Self::parts_for(cap, share);
        let per = share.div_ceil(k as u64);
        for part in 0..k {
            let value = pool_of(per.max(1), self.pool_max).max(1);
            self.need(kernel, cap, 0, Some((to.2, value)))?;
            {
                let w = self.pool_word();
                let b = &self.batch();
                b.bind_pipeline(self.ctx.pipeline("res_arm"));
                if part == 0 {
                    b.set_buffer_offset(0, &self.status, w * 4);
                } else {
                    b.set_buffer_offset(0, to.0, to.1 * 4);
                }
                b.set_buffer_offset(1, to.0, to.1 * 4);
                b.set_bytes(2, &value);
                b.dispatch_threads(1, 1);
            }
            let off = slot * slot::STRIDE * 4;
            assert!(off.is_multiple_of(256), "concorde-resolve constant buffer offset {off} must be 256-byte aligned");
            let b = &self.batch();
            b.bind_pipeline(self.ctx.pipeline(kernel));
            bind(b, part, k);
            b.set_buffer_offset(BUF_N, self.counts_aligned, off);
            b.dispatch_threadgroups_indirect(self.args, slot * 4, TG);
        }
        Ok(())
    }

    /// One thread with at most `cap` steps and a share of `share`, no count.
    pub fn single(
        &self,
        kernel: &'static str,
        cap: u32,
        share: u64,
        bind: impl FnOnce(&CommandBatch),
    ) -> Result<(), String> {
        self.need(kernel, cap, share, None)?;
        let b = &self.batch();
        b.bind_pipeline(self.ctx.pipeline(kernel));
        bind(b);
        b.dispatch_threads(1, 1);
        Ok(())
    }

    /// `threads` threads with a host-known count, each with at most `cap` steps, all of them a share of `share`.
    pub fn threads(
        &self,
        kernel: &'static str,
        threads: usize,
        cap: u32,
        share: u64,
        bind: impl FnOnce(&CommandBatch),
    ) -> Result<(), String> {
        self.need(kernel, cap, share, None)?;
        let b = &self.batch();
        b.bind_pipeline(self.ctx.pipeline(kernel));
        bind(b);
        b.dispatch_threads(threads, TG);
        Ok(())
    }

    /// Copies up to four 1-element totals (scan totals) into count slots, adding a constant to each.
    pub fn collect(&self, items: &[(usize, &GpuBuffer<u32>, u32)]) {
        assert!(items.len() <= 4);
        let b = &self.batch();
        b.bind_pipeline(self.ctx.pipeline("res_collect"));
        b.set_buffer(0, self.counts);
        let (mut slots, mut adds) = ([u32::MAX; 4], [0u32; 4]);
        for i in 0..4 {
            let src = items.get(i).map(|x| x.1).unwrap_or(self.counts);
            if let Some(x) = items.get(i) {
                slots[i] = x.0 as u32;
                adds[i] = x.2;
            }
            b.set_buffer(1 + i, src);
        }
        b.set_bytes(5, &slots);
        b.set_bytes(6, &adds);
        b.set_buffer(7, self.counts_aligned);
        b.dispatch_threads(4, 4);
    }
}
