//! The `macro_rules!` invocations of a round on all cores: *match and transcribe* every invocation to a plan (one
//! job per invocation, claimed dynamically), scan the plan sizes, then *write* all plans in parallel straight into
//! the reserved end of the token buffer. Job order, not thread timing, fixes the layout of the output, so runs are
//! reproducible. Invocations that need the host (`${concat(..)}`) or fail are left to the serial path.

use super::*;
use crate::builtins::Call;
use crate::expand::{ExpandCaps, ExpandError, plan_rules_with, with_worker_scratch};
use crate::isa::PS_NEEDS_HOST;
use crate::plan::{Cols, PlanOut, write_plan_raw};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Raw pointer to disjoint worker output slots (`T: Send`, each index written at most once).
pub(crate) struct SyncSlotPtr<T>(*mut T);
impl<T> Clone for SyncSlotPtr<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncSlotPtr<T> {}
// SAFETY: each worker writes strictly disjoint indices of the backing allocation.
unsafe impl<T: Send> Sync for SyncSlotPtr<T> {}
impl<T> SyncSlotPtr<T> {
    #[inline]
    pub(crate) fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(crate) unsafe fn write(&self, i: usize, v: T) {
        // SAFETY: caller guarantees `i` is in bounds and exclusively owned by this worker.
        unsafe { *self.0.add(i) = v };
    }

    #[inline]
    pub(crate) unsafe fn init(&self, i: usize, v: T) {
        // SAFETY: caller guarantees `i` is in bounds, uninitialized, and exclusively owned by this worker.
        unsafe { self.0.add(i).write(v) };
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn get_mut(&self, i: usize) -> &mut T {
        // SAFETY: caller guarantees `i` is in bounds and no other thread accesses slot `i` concurrently.
        unsafe { &mut *self.0.add(i) }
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

    /// Runs `f(i)` for every `i` in `0..n`, claimed in order by `pool`'s threads, or on this thread alone if `weight`
    /// jobs of work are not worth waking the pool.
    pub(crate) fn par_each_on(pool: &concorde_cpu::Pool, n: usize, weight: usize, f: impl Fn(usize) + Sync) {
        if weight >= PAR_MIN {
            pool.for_each_claimed(n, 0, f);
        } else {
            (0..n).for_each(f);
        }
    }

    /// Runs `f(i)` for every `i` in `0..n`, claimed in order by the pool's threads, or on this thread alone if `weight`
    /// jobs of work are not worth waking the pool (as `par`).
    pub(crate) fn par_each(&self, n: usize, weight: usize, f: impl Fn(usize) + Sync) {
        Self::par_each_on(self.pool, n, weight, f);
    }

    /// Maps `0..n` in blocks of `block` items across the pool (or serially if `weight < PAR_MIN`), giving each worker
    /// thread its own persistent state `init()` reused across every block it claims (keeping caches/scratch warm).
    pub(crate) fn par_map_blocks_with<R: Send, S>(
        &self,
        n: usize,
        block: usize,
        weight: usize,
        init: impl Fn() -> S + Sync,
        f: impl Fn(&mut S, usize) -> R + Sync,
    ) -> Vec<R> {
        let mut out: Vec<R> = Vec::with_capacity(n);
        let ptr = SyncSlotPtr::new(out.as_mut_ptr());
        let n_blocks = n.div_ceil(block);
        if weight >= PAR_MIN && self.pool.threads() > 1 && n_blocks > 1 {
            let next = AtomicUsize::new(0);
            self.pool.run_claimed(&|_| {
                let mut st = init();
                loop {
                    let b = next.fetch_add(1, Ordering::Relaxed);
                    if b >= n_blocks {
                        break;
                    }
                    let lo = b * block;
                    let hi = (lo + block).min(n);
                    for i in lo..hi {
                        // SAFETY: block `b` exclusively owns uninitialized slots `lo..hi` in `out`'s reserved capacity.
                        unsafe { ptr.init(i, f(&mut st, i)) };
                    }
                }
            });
        } else {
            let mut st = init();
            for i in 0..n {
                // SAFETY: single-threaded loop initializes `0..n` in `out`'s reserved capacity.
                unsafe { ptr.init(i, f(&mut st, i)) };
            }
        }
        // SAFETY: every slot in `0..n` was initialized by exactly one worker above.
        unsafe { out.set_len(n) };
        out
    }

    /// Maps `0..n` in blocks of `block` items across the pool (or serially if `weight < PAR_MIN`).
    pub(crate) fn par_map_blocks<R: Send>(
        &self,
        n: usize,
        block: usize,
        weight: usize,
        f: impl Fn(usize) -> R + Sync,
    ) -> Vec<R> {
        self.par_map_blocks_with(n, block, weight, || (), |_, i| f(i))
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
        let mut slots: Vec<Planned> = Vec::with_capacity(n);
        let slot_ptr = SyncSlotPtr::new(slots.as_mut_ptr());
        let next = AtomicUsize::new(0);
        // Big arguments first: the longest jobs then do not start last. Claim the largest 256 jobs one-by-one for
        // tight load balance, then claim tiny tail jobs in chunks of 8 to cut 16-core atomic contention.
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_unstable_by_key(|&j| std::cmp::Reverse(jobs[j as usize].call.args.1 - jobs[j as usize].call.args.0));
        const SINGLE_HEAD: usize = 256;
        const TAIL_CHUNK: usize = 8;
        let (prog, toks, src) = (&self.prog, &self.toks, &self.src);
        let work = |_id: usize| {
            with_worker_scratch(|scr| {
                loop {
                    let cur = next.load(Ordering::Relaxed);
                    if cur >= n {
                        break;
                    }
                    let step = if cur < SINGLE_HEAD { 1 } else { TAIL_CHUNK };
                    let k0 = next.fetch_add(step, Ordering::Relaxed);
                    if k0 >= n {
                        break;
                    }
                    let k1 = (k0 + step).min(n);
                    for k in k0..k1 {
                        let j = order[k] as usize;
                        let job = &jobs[j];
                        let caps = ExpandCaps::default();
                        let transparent = prog.macros[job.m as usize][2] & crate::program::MF_TRANSPARENT != 0;
                        let r = plan_rules_with(
                            prog,
                            job.m,
                            toks,
                            src,
                            job.call.args,
                            job.ctx_base,
                            scr,
                            caps,
                            None,
                            defer && !transparent,
                        );
                        let p = match r {
                            Ok((arm, mut plan)) => {
                                if transparent {
                                    plan.make_transparent(toks.ctx[job.call.path_tok as usize]);
                                }
                                Planned::Done { arm, plan }
                            }
                            Err(ExpandError::Plan(PS_NEEDS_HOST)) => Planned::Host,
                            Err(e) => Planned::Fail(error_message(e)),
                        };
                        // SAFETY: `order` is a permutation of `0..n` and each `k` in `k0..k1` is claimed once, so
                        // uninitialized slot `j` in `slots`'s reserved capacity is uniquely initialized here.
                        unsafe { slot_ptr.init(j, p) };
                    }
                }
            });
            also();
        };
        self.par(n + also_n, &work);
        // SAFETY: every index `0..n` was claimed and initialized by exactly one worker above.
        unsafe { slots.set_len(n) };
        slots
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
        let pool = self.pool;
        let (src, cols) = Cols::spare_with_src(&mut self.toks, total);
        let n = planned.len();
        let starts_ref = &starts;
        Self::par_each_on(pool, n, n, |j| {
            if let Planned::Done { plan, .. } = &planned[j] {
                // SAFETY: job `j` owns `starts[j]..starts[j] + plan.n_tok` in `cols`, disjoint from `src` (`0..base`).
                unsafe { write_plan_raw(&plan.ops, src, &cols, starts_ref[j] as usize - base) };
            }
        });
        // SAFETY: every token of `base..base + total` was written by exactly one job.
        unsafe { self.toks.set_len(base + total) };
        starts
    }
}
