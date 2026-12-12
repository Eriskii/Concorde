//! Dispatch helpers: counts that live on the GPU and indirect dispatch sized from them.
//!
//! Every list length of the resolver is a slot of one `counts` buffer. `plan` turns all slots into indirect
//! dispatch records (`args`), `dispatch` binds a slot's count at buffer 30 and launches a kernel over it. Every
//! launch names the per-thread cap of its kernel (`consts::cap`, 0 for a kernel without loops), which the command
//! buffer's worst case is computed from (`crate::bound`).

use crate::bound::Bound;
use crate::consts::slot;
use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext};
use std::cell::RefCell;

pub const TG: usize = 256;
/// Buffer index of the dispatch count in every kernel that has one.
pub const BUF_N: usize = 30;

/// One command buffer being encoded.
pub struct Gpu<'a> {
    pub ctx: &'a MetalContext,
    pub batch: CommandBatch,
    pub counts: &'a GpuBuffer<u32>,
    pub args: &'a GpuBuffer<u32>,
    pub bound: RefCell<Bound>,
}

impl<'a> Gpu<'a> {
    /// A new command buffer named `name` (in errors and fuel reports).
    pub fn begin(
        ctx: &'a MetalContext,
        counts: &'a GpuBuffer<u32>,
        args: &'a GpuBuffer<u32>,
        name: &'static str,
    ) -> Result<Gpu<'a>, String> {
        Ok(Gpu { ctx, batch: ctx.begin_batch()?, counts, args, bound: RefCell::new(Bound::new(name)) })
    }

    /// Computes the indirect dispatch records of every slot from the counts written so far.
    pub fn plan(&self) {
        let b = &self.batch;
        b.bind_pipeline(self.ctx.pipeline("res_plan"));
        b.set_buffer(0, self.counts);
        b.set_buffer(1, self.args);
        b.set_bytes(2, &(slot::N as u32));
        b.dispatch_threads(slot::N, 32);
    }

    /// Launches `kernel` over the items of `slot` (threads = count, or threadgroups = count for `slot::BLOCKS`), each
    /// thread with at most `cap` steps. `bind` sets the kernel's buffers; the count is bound at buffer 30.
    pub fn dispatch(&self, kernel: &str, slot: usize, cap: u32, bind: impl FnOnce(&CommandBatch)) {
        let b = &self.batch;
        self.bound.borrow_mut().cap(cap);
        b.bind_pipeline(self.ctx.pipeline(kernel));
        bind(b);
        b.set_buffer_offset(BUF_N, self.counts, slot * 4);
        b.dispatch_threadgroups_indirect(self.args, slot * 4, TG);
    }

    /// One thread with at most `cap` steps, no count.
    pub fn single(&self, kernel: &str, cap: u32, bind: impl FnOnce(&CommandBatch)) {
        self.bound.borrow_mut().cap(cap);
        self.batch.bind_pipeline(self.ctx.pipeline(kernel));
        bind(&self.batch);
        self.batch.dispatch_threads(1, 1);
    }

    /// `threads` threads with a host-known count, each with at most `cap` steps.
    pub fn threads(&self, kernel: &str, threads: usize, cap: u32, bind: impl FnOnce(&CommandBatch)) {
        self.bound.borrow_mut().cap(cap);
        self.batch.bind_pipeline(self.ctx.pipeline(kernel));
        bind(&self.batch);
        self.batch.dispatch_threads(threads, TG);
    }

    /// Arms the pool at word `to.1` of `to.0` with `value` if the pool at word `from.1` of `from.0` is still alive
    /// (`res_arm`): the next command buffer stops at once if this one ran out of fuel.
    pub fn arm(&self, from: (&GpuBuffer<u32>, usize), to: (&GpuBuffer<u32>, usize), value: u32) {
        let b = &self.batch;
        b.bind_pipeline(self.ctx.pipeline("res_arm"));
        b.set_buffer_offset(0, from.0, from.1 * 4);
        b.set_buffer_offset(1, to.0, to.1 * 4);
        b.set_bytes(2, &value);
        b.dispatch_threads(1, 1);
    }

    /// Copies up to four 1-element totals (scan totals) into count slots, adding a constant to each.
    pub fn collect(&self, items: &[(usize, &GpuBuffer<u32>, u32)]) {
        assert!(items.len() <= 4);
        let b = &self.batch;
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
        b.dispatch_threads(4, 4);
    }
}
