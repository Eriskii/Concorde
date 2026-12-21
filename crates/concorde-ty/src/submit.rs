//! The command buffers of a lowering run. Each begins its own fuel (`Interner::begin_buffer`) and is refused before it
//! is committed if its worst case is over `safety::TARGET_MS` (`Interner::end_buffer`). On Apple the buffers are
//! committed back to back without waiting (shared Metal buffers; the GPU runs them in order); the WebGPU host bridge
//! mirrors host buffers per command batch, so on other vendors `Submit` waits after every committed buffer before
//! beginning the next, keeping the host copies (including the fuel pool flags) current.

use crate::fuel;
use crate::interner::Interner;
use concorde_gpu::{CommandBatch, MetalContext, PendingBatch};
use std::collections::VecDeque;

#[derive(Default)]
pub(crate) struct Submit {
    pending: Vec<PendingBatch>,
    /// Planned `(cut_before, pool)` per group added by `fit`, computed by `Interner::plan_groups`.
    plan: VecDeque<(bool, u64)>,
    /// The pool of the command buffer being encoded (prewritten into `W_POOLV` when it begins).
    cur_pool: u64,
    /// GPU time and worst case (`fuel::buffer_ms`) of each command buffer, in commit order.
    pub gpu_ms: Vec<f64>,
    pub bound_ms: Vec<f64>,
}

impl Submit {
    pub fn new() -> Self {
        Submit::default()
    }

    /// Installs the planned cuts/pools for the groups that will be passed to `fit` before the next `commit`.
    pub fn set_plan(&mut self, plan: Vec<(bool, u64)>) {
        assert!(self.plan.is_empty(), "concorde-ty: Submit::set_plan while a previous plan is unfinished");
        self.plan = plan.into();
    }

    /// A new command buffer, its fuel begun with the planned pool.
    pub fn begin(&mut self, ctx: &MetalContext, it: &Interner) -> Result<CommandBatch, String> {
        let pool = self.plan.front().map_or(fuel::DEFAULT_POOL, |&(_, pool)| pool);
        self.cur_pool = pool;
        let b = ctx.begin_batch()?;
        it.begin_buffer_pool(ctx, &b, pool);
        Ok(b)
    }

    /// Checks `b`'s worst case and commits it.
    pub fn commit(&mut self, it: &Interner, b: CommandBatch) -> Result<(), String> {
        self.bound_ms.push(it.end_buffer_for(self.cur_pool)?);
        self.pending.push(b.commit());
        Ok(())
    }

    /// Makes room in `b` for the next group of dispatches (`fuel::Group`): commits `b` and begins a new command buffer
    /// in its place if its worst case with the group would be over `safety::TARGET_MS`, then adds
    /// the group's share to its pool. No scratch buffer of `b` may be alive across this.
    pub fn fit(
        &mut self,
        ctx: &MetalContext,
        it: &Interner,
        b: &mut CommandBatch,
        group: &crate::fuel::Group,
    ) -> Result<(), String> {
        let (cut, pool) = self
            .plan
            .pop_front()
            .ok_or_else(|| "concorde-ty: Submit::fit without a planned group".to_string())?;
        if cut {
            self.bound_ms.push(it.end_buffer_for(self.cur_pool)?);
            let placeholder = ctx.begin_batch()?;
            let full = std::mem::replace(b, placeholder);
            self.pending.push(full.commit());
            // WebGPU host mirrors are per batch: finish this buffer (downloading its writes to the host copy) before
            // the next batch uploads the shared fuel/status buffers. Apple Metal needs no wait.
            #[cfg(not(target_vendor = "apple"))]
            self.wait(it)?;
            it.begin_buffer_pool(ctx, b, pool);
            self.cur_pool = pool;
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

/// Waits for `p`. A run that ran out of fuel reports that first: its kernels returned early, so a GPU error after it
/// may come from tables they left unwritten.
fn finish(it: &Interner, p: PendingBatch) -> Result<f64, String> {
    p.wait().map_err(|e| match crate::fuel::check(it.fuel.as_slice()) {
        Err(f) => format!("{f} (and then: {e})"),
        Ok(()) => e,
    })
}
