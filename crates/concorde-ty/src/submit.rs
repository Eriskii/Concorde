//! The command buffers of a lowering run. Each begins its own fuel (`Interner::begin_buffer`), is refused before it is
//! committed if its worst case is over `safety::TARGET_MS` (`Interner::end_buffer`), and is committed while the one
//! before it may still run, so the GPU does not wait for the host between them: at most two are in flight, and since
//! they share tracked buffers the GPU runs them in order.

use crate::interner::Interner;
use concorde_gpu::{CommandBatch, MetalContext, PendingBatch};

pub(crate) struct Submit<'a> {
    ctx: &'a MetalContext,
    pending: Option<PendingBatch>,
    /// GPU time and worst case (`fuel::buffer_ms`) of each command buffer, in commit order.
    pub gpu_ms: Vec<f64>,
    pub bound_ms: Vec<f64>,
}

impl<'a> Submit<'a> {
    pub fn new(ctx: &'a MetalContext) -> Self {
        Submit { ctx, pending: None, gpu_ms: vec![], bound_ms: vec![] }
    }

    /// A new command buffer, its fuel begun.
    pub fn begin(&self, it: &Interner) -> Result<CommandBatch, String> {
        let b = self.ctx.begin_batch()?;
        it.begin_buffer(self.ctx, &b);
        Ok(b)
    }

    /// Checks `b`'s worst case, commits it, and waits for the command buffer before it.
    pub fn commit(&mut self, it: &Interner, b: CommandBatch) -> Result<(), String> {
        self.bound_ms.push(it.end_buffer()?);
        if let Some(p) = self.pending.replace(b.commit()) {
            self.gpu_ms.push(finish(it, p)?);
        }
        Ok(())
    }

    /// Waits for every committed command buffer.
    pub fn wait(&mut self, it: &Interner) -> Result<(), String> {
        if let Some(p) = self.pending.take() {
            self.gpu_ms.push(finish(it, p)?);
        }
        Ok(())
    }
}

impl Drop for Submit<'_> {
    /// An error left a command buffer in flight: it finishes before its tables go away.
    fn drop(&mut self) {
        if let Some(p) = self.pending.take() {
            let _ = p.wait();
        }
    }
}

/// Waits for `p`. A run that ran out of fuel reports that first: its kernels returned early, so a GPU error after it
/// may come from tables they left unwritten.
fn finish(it: &Interner, p: PendingBatch) -> Result<f64, String> {
    p.wait().map_err(|e| match crate::fuel::check(it.fuel.as_slice()) {
        Err(f) => format!("{f} (and then: {e})"),
        Ok(()) => e,
    })
}
