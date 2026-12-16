//! Small dispatch helpers: counts that may live on the GPU, with indirect dispatch sized from them.

use crate::input::TyInput;
use concorde_gpu::{CommandBatch, Len, MetalContext, Scratch};

pub const TG: usize = 256;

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
/// (one planning dispatch, shared by every kernel of the operation).
pub struct Launch<'a, 'b> {
    pub n: Len<'a>,
    args: Option<Scratch<'b, u32>>,
}

impl<'a, 'b> Launch<'a, 'b> {
    pub fn plan(ctx: &MetalContext, batch: &'b CommandBatch, n: Len<'a>) -> Result<Self, String> {
        let args = match n {
            Len::Host(_) => None,
            Len::Device { count, at, .. } => {
                let args = ctx.scratch::<u32>(batch, 4)?;
                batch.bind_pipeline(ctx.pipeline("ty_plan"));
                batch.set_buffer_offset(0, count, at * 4);
                batch.set_buffer(1, &args);
                batch.dispatch_threads(1, 1);
                Some(args)
            }
        };
        Ok(Self { n, args })
    }

    /// Binds the pipeline, lets `bind` set the buffers (the count goes to `count_index`), and dispatches.
    pub fn run(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        kernel: &str,
        count_index: usize,
        bind: impl FnOnce(&CommandBatch),
    ) {
        batch.bind_pipeline(ctx.pipeline(kernel));
        bind(batch);
        bind_len(batch, count_index, self.n);
        match &self.args {
            None => batch.dispatch_threads(self.n.capacity(), TG),
            Some(args) => batch.dispatch_threadgroups_indirect(args, 0, TG),
        }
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
