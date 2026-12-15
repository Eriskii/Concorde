//! The `macro_rules!` invocations of a round on all cores: *match and transcribe* every invocation to a plan (one
//! job per invocation, claimed dynamically), scan the plan sizes, then *write* all plans in parallel straight into
//! the reserved end of the token buffer. Job order, not thread timing, fixes the layout of the output, so runs are
//! reproducible. Invocations that need the host (`${concat(..)}`) or fail are left to the serial path.

use super::*;
use crate::builtins::Call;
use crate::expand::{ExpandCaps, ExpandError, plan_rules_with, with_worker_scratch};
use crate::isa::PS_NEEDS_HOST;
use crate::plan::{Cols, PlanOut, write_plan_raw};
use concorde_cpu::RawSlice;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Raw pointer to disjoint worker output slots (`T: Send`, each index written at most once).
#[derive(Clone, Copy)]
struct SyncSlotPtr<T>(*mut T);
// SAFETY: each worker writes strictly disjoint indices of the backing allocation.
unsafe impl<T: Send> Sync for SyncSlotPtr<T> {}
impl<T> SyncSlotPtr<T> {
    #[inline]
    unsafe fn write(&self, i: usize, v: T) {
        // SAFETY: caller guarantees `i` is in bounds and exclusively owned by this worker.
        unsafe { *self.0.add(i) = v };
    }
}

/// Fewer jobs than this run on the calling thread (waking the pool costs more than they take). The item rounds'
/// waves of chained calls have dozens of jobs each: 24 -> 64 made round 0 and the rounds after it about 0.8 ms faster
/// (`examples/expand_timing`, 11 interleaved runs, load 4-5; 48 to 128 alike).
const PAR_MIN: usize = 64;

pub(crate) struct RuleJob {
    pub node: u32,
    /// `node`, or for a chained call (`NONE` node) the node whose expansion holds it.
    pub scope: u32,
    /// First output token of the expansion that holds a chained call, `NONE` for an ordinary one.
    pub chain_of: u32,
    pub m: u32,
    pub call: Call,
    pub ctx_base: u32,
}

pub(crate) enum Planned {
    Done {
        arm: u32,
        plan: PlanOut,
    },
    /// Needs the serial path (`${concat(..)}` creates symbols).
    Host,
    Fail(String),
}

pub(crate) fn error_message(e: ExpandError) -> String {
    match e {
        ExpandError::NoMatch(s) => format!("no rules expected this token in macro call (arm statuses {s:?})"),
        e => format!("{e:?}"),
    }
}

impl Expander {
    /// Runs `work(worker)` on every pool thread, or on this thread if `n` jobs are not worth waking the pool.
    pub(crate) fn par(&self, n: usize, work: &(dyn Fn(usize) + Sync)) {
        if n >= PAR_MIN && self.pool.threads() > 1 {
            self.pool.run_claimed(work);
        } else {
            work(0);
        }
    }

    /// Runs `f(i)` for every `i` in `0..n`, claimed in order by the pool's threads, or on this thread alone if `weight`
    /// jobs of work are not worth waking the pool (as `par`).
    pub(crate) fn par_each(&self, n: usize, weight: usize, f: impl Fn(usize) + Sync) {
        if weight >= PAR_MIN {
            self.pool.for_each_claimed(n, 0, f);
        } else {
            (0..n).for_each(f);
        }
    }

    /// Matches and transcribes every job (no token is written); `defer` leaves template bodies out (`ExpandOptions`).
    pub(crate) fn plan_jobs(&self, jobs: &[RuleJob], defer: bool) -> Vec<Planned> {
        self.plan_jobs_and(jobs, defer, 0, &|| ())
    }

    /// `plan_jobs`, with `also` run by every worker of the same pool job once the jobs are all claimed (it claims
    /// work of its own; `also_n` is how many items it has, for the decision to wake the pool).
    pub(crate) fn plan_jobs_and(
        &self,
        jobs: &[RuleJob],
        defer: bool,
        also_n: usize,
        also: &(dyn Fn() + Sync),
    ) -> Vec<Planned> {
        let n = jobs.len();
        let mut slots: Vec<Option<Planned>> = (0..n).map(|_| None).collect();
        let slot_ptr = SyncSlotPtr(slots.as_mut_ptr());
        let next = AtomicUsize::new(0);
        // Big arguments first: the longest jobs then do not start last.
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(jobs[j as usize].call.args.1 - jobs[j as usize].call.args.0));
        let (prog, toks, src) = (&self.prog, &self.toks, &self.src);
        let work = |_id: usize| {
            with_worker_scratch(|scr| {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= n {
                        break;
                    }
                    let j = order[k] as usize;
                    let job = &jobs[j];
                    let caps = ExpandCaps::default();
                    let r =
                        plan_rules_with(prog, job.m, toks, src, job.call.args, job.ctx_base, scr, caps, None, defer);
                    let p = match r {
                        Ok((arm, plan)) => Planned::Done { arm, plan },
                        Err(ExpandError::Plan(PS_NEEDS_HOST)) => Planned::Host,
                        Err(e) => Planned::Fail(error_message(e)),
                    };
                    // SAFETY: `order` is a permutation of `0..n` and each `k` is claimed once, so slot `j` is unique.
                    unsafe { slot_ptr.write(j, Some(p)) };
                }
            });
            also();
        };
        self.par(n + also_n, &work);
        slots.into_iter().map(Option::unwrap).collect()
    }

    /// Writes the planned expansions at the end of the token buffer, in job order. Returns the first token of each
    /// job's output (`Done` jobs only; the others get the end of the buffer).
    pub(crate) fn write_planned(&mut self, planned: &[Planned]) -> Vec<u32> {
        let base = self.toks.len();
        let mut starts = Vec::with_capacity(planned.len());
        let mut total = 0usize;
        for p in planned {
            starts.push((base + total) as u32);
            if let Planned::Done { plan, .. } = p {
                total += plan.n_tok as usize;
            }
        }
        if total == 0 {
            return starts;
        }
        let t = &mut self.toks;
        t.kind.reserve(total);
        t.flags.reserve(total);
        t.lo.reserve(total);
        t.hi.reserve(total);
        t.aux.reserve(total);
        t.ctx.reserve(total);
        // SAFETY: the capacity was reserved above, the jobs write disjoint ranges of the spare capacity, and the
        // sources (tokens below `base`) are not written while they run.
        let cols = unsafe {
            Cols {
                kind: RawSlice::new(t.kind.as_mut_ptr().add(base), total),
                flags: RawSlice::new(t.flags.as_mut_ptr().add(base), total),
                lo: RawSlice::new(t.lo.as_mut_ptr().add(base), total),
                hi: RawSlice::new(t.hi.as_mut_ptr().add(base), total),
                aux: RawSlice::new(t.aux.as_mut_ptr().add(base), total),
                ctx: RawSlice::new(t.ctx.as_mut_ptr().add(base), total),
            }
        };
        let n = planned.len();
        let src = &self.toks;
        let starts_ref = &starts;
        self.par_each(n, n, |j| {
            if let Planned::Done { plan, .. } = &planned[j] {
                // SAFETY: job `j` owns `starts[j]..starts[j] + plan.n_tok`.
                unsafe { write_plan_raw(&plan.ops, src, &cols, starts_ref[j] as usize - base) };
            }
        });
        let t = &mut self.toks;
        // SAFETY: every token of `base..base + total` was written by exactly one job.
        unsafe {
            t.kind.set_len(base + total);
            t.flags.set_len(base + total);
            t.lo.set_len(base + total);
            t.hi.set_len(base + total);
            t.aux.set_len(base + total);
            t.ctx.set_len(base + total);
        }
        starts
    }
}
