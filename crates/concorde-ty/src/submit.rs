//! The command buffers of a lowering run. Each begins its own fuel (`Interner::begin_buffer`) and is refused before it
//! is committed if its worst case is over `safety::TARGET_MS` (`Interner::end_buffer`). They are committed back to
//! back, so the GPU does not wait for the host between them (since they share tracked buffers the GPU runs them in
//! order; concorde-gpu caps how many of the process's command buffers are in flight); the host waits for all of them
//! only to decide whether the rounds have converged.

use crate::interner::Interner;
use concorde_gpu::{CommandBatch, MetalContext, PendingBatch};

#[derive(Default)]
pub(crate) struct Submit {
    pending: Vec<PendingBatch>,
    /// GPU time and worst case (`fuel::buffer_ms`) of each command buffer, in commit order.
    pub gpu_ms: Vec<f64>,
    pub bound_ms: Vec<f64>,
}

impl Submit {
    pub fn new() -> Self {
        Submit::default()
    }

    /// A new command buffer, its fuel begun.
    pub fn begin(&self, ctx: &MetalContext, it: &Interner) -> Result<CommandBatch, String> {
        let b = ctx.begin_batch()?;
        it.begin_buffer(ctx, &b);
        Ok(b)
    }

    /// Checks `b`'s worst case and commits it.
    pub fn commit(&mut self, it: &Interner, b: CommandBatch) -> Result<(), String> {
        self.bound_ms.push(it.end_buffer()?);
        self.pending.push(b.commit());
        Ok(())
    }

    /// Makes room in `b` for the next group of dispatches (`fuel::Group`): commits `b` and begins a new command buffer
    /// in its place if its worst case with the group would be over `safety::TARGET_MS` (or, with `CONCORDE_TY_SPLIT=1`,
    /// whenever it has a looping dispatch: every group a command buffer of its own, to measure their pools), then adds
    /// the group's share to its pool. No scratch buffer of `b` may be alive across this.
    pub fn fit(
        &mut self,
        ctx: &MetalContext,
        it: &Interner,
        b: &mut CommandBatch,
        group: &crate::fuel::Group,
    ) -> Result<(), String> {
        let (ms, loops) = it.with_group(group);
        if loops && (ms > concorde_gpu::safety::TARGET_MS || split_every_group()) {
            self.bound_ms.push(it.end_buffer()?);
            let full = std::mem::replace(b, self.begin(ctx, it)?);
            self.pending.push(full.commit());
        }
        it.add_share(group);
        Ok(())
    }

    /// Waits for every committed command buffer, in order.
    pub fn wait(&mut self, it: &Interner) -> Result<(), String> {
        let mut err = None;
        for p in std::mem::take(&mut self.pending) {
            match finish(it, p) {
                Ok(ms) => self.gpu_ms.push(ms),
                Err(e) => err = err.or(Some(e)),
            }
        }
        err.map_or(Ok(()), Err)
    }
}

impl Drop for Submit {
    /// An error left command buffers in flight: they finish before their tables go away.
    fn drop(&mut self) {
        for p in self.pending.drain(..) {
            let _ = p.wait();
        }
    }
}

/// `CONCORDE_TY_SPLIT=1`: every group of dispatches in a command buffer of its own (measurements).
fn split_every_group() -> bool {
    static SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SPLIT.get_or_init(|| std::env::var_os("CONCORDE_TY_SPLIT").is_some_and(|v| v == "1"))
}

/// Waits for `p`. A run that ran out of fuel reports that first: its kernels returned early, so a GPU error after it
/// may come from tables they left unwritten.
fn finish(it: &Interner, p: PendingBatch) -> Result<f64, String> {
    p.wait().map_err(|e| match crate::fuel::check(it.fuel.as_slice()) {
        Err(f) => format!("{f} (and then: {e})"),
        Ok(()) => e,
    })
}
