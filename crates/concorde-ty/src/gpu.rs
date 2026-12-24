//! Small dispatch helpers: counts that may live on the GPU, with indirect dispatch sized from them.

use crate::input::TyInput;
use concorde_gpu::{CommandBatch, GpuBuffer, Len, MetalContext, ops, scan};
use std::marker::PhantomData;

pub const TG: usize = 256;
pub const BLOCK_ITEMS: usize = 1024;
pub const FAST_SCAN_CAP: usize = BLOCK_ITEMS * BLOCK_ITEMS;

/// Binds `n` as a `constant uint&` at buffer `index` (a host value by `setBytes`, a GPU count by offset).
pub fn bind_len(b: &CommandBatch, index: usize, n: Len<'_>) {
    match n {
        Len::Host(v) => b.set_bytes(index, &(v as u32)),
        Len::Device { count, at, .. } => {
            let off = at * 4;
            assert!(off.is_multiple_of(256), "concorde-ty constant buffer offset {off} must be 256-byte aligned");
            b.set_buffer_offset(index, count, off);
        }
    }
}

/// How to launch the threads of one operation over `n` items: exact for host counts, indirect for GPU counts
/// (one planning dispatch, shared by every kernel and 2-level scan of the operation).
pub struct Launch<'a, 'b> {
    pub n: Len<'a>,
    /// A private plan buffer: never from the shared scratch pool, so the bridge cannot confuse it with a split
    /// `ops_plan_chain` buffer that previously used the same scratch backing.
    args: Option<GpuBuffer<u32>>,
    _batch: PhantomData<&'b CommandBatch>,
}

impl<'a, 'b> Launch<'a, 'b> {
    pub fn plan(ctx: &MetalContext, batch: &'b CommandBatch, n: Len<'a>) -> Result<Self, String> {
        let args = match n {
            Len::Host(_) => None,
            Len::Device { count, at, .. } => {
                let args = ctx.alloc_buffer::<u32>(128)?;
                batch.bind_pipeline(ctx.pipeline("ty_plan"));
                batch.set_buffer_offset(0, count, at * 4);
                batch.set_buffer(1, &args);
                batch.dispatch_threads(1, 1);
                Some(args)
            }
        };
        Ok(Self { n, args, _batch: PhantomData })
    }

    /// Wraps a plan buffer already populated in `ty_plan`'s 128-u32 layout (e.g. `ty_inst_plan`).
    pub fn from_plan(n: Len<'a>, args: GpuBuffer<u32>) -> Self {
        Self { n, args: Some(args), _batch: PhantomData }
    }

    pub fn can_fast_scan(&self) -> bool {
        self.n.capacity() <= FAST_SCAN_CAP
    }

    fn dispatch(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        kernel: &str,
        count_index: usize,
        blocks: bool,
        bind: impl FnOnce(&CommandBatch),
    ) {
        batch.bind_pipeline(ctx.pipeline(kernel));
        bind(batch);
        bind_len(batch, count_index, self.n);
        match (&self.args, blocks) {
            (None, false) => batch.dispatch_threads(self.n.capacity(), TG),
            (Some(args), false) => batch.dispatch_threadgroups_indirect(args, 0, TG),
            (None, true) => {
                let n = self.n.capacity();
                if n > 0 {
                    batch.dispatch_threadgroups(n.div_ceil(BLOCK_ITEMS), TG);
                }
            }
            (Some(args), true) => batch.dispatch_threadgroups_indirect(args, 4, TG),
        }
    }

    /// Binds the pipeline, lets `bind` set the buffers (the count goes to `count_index`), and dispatches 256-thread TGs.
    pub fn run(&self, ctx: &MetalContext, batch: &CommandBatch, kernel: &str, count_index: usize, bind: impl FnOnce(&CommandBatch)) {
        self.dispatch(ctx, batch, kernel, count_index, false, bind);
    }

    /// Dispatches a 1024-item-per-TG (256-thread) block kernel using the precomputed `tg1024` grid at `args[4..7]`.
    pub fn run_blocks(&self, ctx: &MetalContext, batch: &CommandBatch, kernel: &str, count_index: usize, bind: impl FnOnce(&CommandBatch)) {
        self.dispatch(ctx, batch, kernel, count_index, true, bind);
    }

    /// Completes a 2-level 1024-item scan (`l1_always = true` forces 1 TG at L1 so `total[0]` is written even when `n == 0`).
    fn scan_tail(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        data: &GpuBuffer<u32>,
        block_sums: &GpuBuffer<u32>,
        total: &GpuBuffer<u32>,
        l1_always: bool,
    ) {
        let nb = self.n.capacity().div_ceil(BLOCK_ITEMS);
        if self.args.is_none() && self.n.capacity() <= BLOCK_ITEMS {
            return;
        }
        batch.bind_pipeline(ctx.pipeline("scan_u32_blocks"));
        batch.set_buffer(0, block_sums);
        batch.set_buffer(1, block_sums);
        batch.set_buffer(2, total);
        match &self.args {
            None => {
                batch.set_bytes(3, &(nb as u32));
                batch.dispatch_threadgroups(1, TG);
            }
            Some(args) => {
                batch.set_buffer_offset(3, args, 256);
                if l1_always {
                    batch.dispatch_threadgroups(1, TG);
                } else {
                    batch.dispatch_threadgroups_indirect(args, 8, TG);
                }
            }
        }
        batch.bind_pipeline(ctx.pipeline("scan_u32_add_offsets"));
        batch.set_buffer(0, data);
        batch.set_buffer(1, block_sums);
        bind_len(batch, 2, self.n);
        match &self.args {
            None => batch.dispatch_threadgroups(nb, TG),
            Some(args) => batch.dispatch_threadgroups_indirect(args, 12, TG),
        }
    }

    /// Completes a 2-level 1024-item scan after a fused L0 block kernel (which wrote `total[0]` directly when `n <= 1024`).
    pub fn finish_fused_scan(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        data: &GpuBuffer<u32>,
        block_sums: &GpuBuffer<u32>,
        total: &GpuBuffer<u32>,
    ) {
        self.scan_tail(ctx, batch, data, block_sums, total, false);
    }

    /// Exclusive u32 scan with total, reusing this `Launch`'s plan (zero `ops_plan_chain` when `cap <= 1M`).
    /// Always writes `total[0]` even when `n == 0`.
    pub fn scan_u32_total(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        input: &GpuBuffer<u32>,
        output: &GpuBuffer<u32>,
        total: &GpuBuffer<u32>,
    ) -> Result<(), String> {
        if !self.can_fast_scan() {
            return scan::encode_scan_u32_total(ctx, batch, input, output, total, self.n);
        }
        let cap = self.n.capacity();
        if cap == 0 {
            return ops::encode_fill_u32(ctx, batch, total, 1usize, 0);
        }
        if self.args.is_none() && cap <= BLOCK_ITEMS {
            self.run_blocks(ctx, batch, "scan_u32_blocks", 3, |b| {
                b.set_buffer(0, input);
                b.set_buffer(1, output);
                b.set_buffer(2, total);
            });
            return Ok(());
        }
        let block_sums = ctx.scratch::<u32>(batch, cap.div_ceil(BLOCK_ITEMS).max(1))?;
        self.run_blocks(ctx, batch, "scan_u32_blocks", 3, |b| {
            b.set_buffer(0, input);
            b.set_buffer(1, output);
            b.set_buffer(2, &block_sums);
        });
        self.scan_tail(ctx, batch, output, &block_sums, total, true);
        Ok(())
    }

    fn compact(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        flags: &GpuBuffer<u32>,
        count: &GpuBuffer<u32>,
        kernel: &str,
        count_index: usize,
        bind: impl FnOnce(&CommandBatch, &GpuBuffer<u32>),
    ) -> Result<(), String> {
        let offsets = ctx.scratch::<u32>(batch, self.n.capacity().max(1))?;
        self.scan_u32_total(ctx, batch, flags, &offsets, count)?;
        self.run(ctx, batch, kernel, count_index, |b| {
            b.set_buffer(0, flags);
            b.set_buffer(1, &offsets);
            bind(b, &offsets);
        });
        Ok(())
    }

    /// Stream compaction of `src` using `flags` -> `dst` + `count`, reusing this `Launch`'s plan (zero `ops_plan_chain`).
    pub fn select_u32(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        flags: &GpuBuffer<u32>,
        src: &GpuBuffer<u32>,
        dst: &GpuBuffer<u32>,
        count: &GpuBuffer<u32>,
    ) -> Result<(), String> {
        if !self.can_fast_scan() {
            return concorde_gpu::compact::encode_select_u32(ctx, batch, flags, src, dst, count, self.n);
        }
        self.compact(ctx, batch, flags, count, "ops_scatter_kept_u32", 4, |b, _| {
            b.set_buffer(2, src);
            b.set_buffer(3, dst);
        })
    }

    /// Stream compaction of kept indices `0..n` -> `indices` + `count`, reusing this `Launch`'s plan (zero `ops_plan_chain`).
    pub fn select_indices(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        flags: &GpuBuffer<u32>,
        indices: &GpuBuffer<u32>,
        count: &GpuBuffer<u32>,
    ) -> Result<(), String> {
        if !self.can_fast_scan() {
            return concorde_gpu::compact::encode_select_indices(ctx, batch, flags, indices, count, self.n);
        }
        self.compact(ctx, batch, flags, count, "ops_compact_indices", 3, |b, _| b.set_buffer(2, indices))
    }
}

/// Binds `kernel`, lets `bind` set its buffers and dispatches `n` threads.
pub(crate) fn thr(ctx: &MetalContext, b: &CommandBatch, kernel: &str, n: usize, bind: impl FnOnce(&CommandBatch)) {
    b.bind_pipeline(ctx.pipeline(kernel));
    bind(b);
    b.dispatch_threads(n, TG);
}

/// Mirrors `struct PrepParams` in `shaders/common.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct PrepParams {
    has_dead: u32,
    n_nodes: u32,
    pad: [u32; 2],
}

impl PrepParams {
    /// For a dispatch over the `n` arena nodes of `input`.
    pub(crate) fn new(input: &TyInput, n: usize) -> Self {
        PrepParams { has_dead: input.dead.is_some() as u32, n_nodes: n as u32, pad: [0; 2] }
    }
}
