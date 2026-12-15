//! The expansions of a round as records (`Out`), and the `macro_rules!` invocations of a round expanded on the pool.

use super::chain::TokCall;
use super::jobs::{Planned, RuleJob, SyncSlotPtr};
use super::*;
use crate::builtins::Call;

/// Longest chain of nested calls expanded in one round (waves, the first included).
pub(super) const MAX_CHAIN: usize = 64;

/// One finished expansion of a round: the output tokens `lo..hi`, what was expanded and how, and the bodies left
/// out of the output.
pub(crate) struct Out {
    pub lo: u32,
    pub hi: u32,
    pub node: u32,
    pub macro_id: u32,
    pub arm: u32,
    pub ctx_base: u32,
    pub args: (u32, u32),
    pub defers: Vec<crate::plan::DeferRec>,
    pub stack: Vec<u32>,
    /// Derived method bodies left out: (token of the placeholder `{`, index in the item's derive list).
    pub derive_defers: Vec<(u32, u32)>,
    /// The node the text of this expansion sits at (`node`, or for a chained call the node of the expansion that
    /// holds it).
    pub scope: u32,
    /// A chained call (see `chain.rs`): the first output token of the expansion that holds it and the first token
    /// of its path; `node` is `NONE` until the parsed tree is searched for the call.
    pub chain_of: u32,
    pub path_tok: u32,
    /// The output is a list of statements (an attribute macro or custom derive on an item in statement position,
    /// `attrs.rs`), parsed with `ENTRY_STMTS`; its roots hang off `node`.
    pub stmts: bool,
}

impl Out {
    pub fn new(lo: u32, hi: u32, node: u32, macro_id: u32, arm: u32, ctx_base: u32, args: (u32, u32)) -> Out {
        Out {
            lo,
            hi,
            node,
            macro_id,
            arm,
            ctx_base,
            args,
            defers: vec![],
            stack: vec![],
            derive_defers: vec![],
            scope: node,
            chain_of: NONE,
            path_tok: NONE,
            stmts: false,
        }
    }
}

/// What the last `expand_call` recorded besides the tokens.
#[derive(Default)]
pub(crate) struct LastExpand {
    pub ctx_base: u32,
    pub args: (u32, u32),
    pub defers: Vec<crate::plan::DeferRec>,
    pub stack: Vec<u32>,
}

impl Expander {
    /// Expands the `macro_rules!` invocations of a round on the pool: hygiene contexts in job order, then
    /// match + transcribe in parallel, then one parallel write of all outputs (see `jobs.rs`). The calls that
    /// the outputs end with are expanded in further waves of the same round (see `chain.rs`), depth first
    /// (`dfs.rs`) unless one of them needs the host.
    pub(super) fn rules_on_cpu(&mut self, rules: &[(u32, u32, Call)], outs: &mut Vec<Out>, st: &mut RoundStats) {
        let span = concorde_cpu::trace::span("rules: hygiene contexts");
        let jobs: Vec<RuleJob> = rules
            .iter()
            .map(|&(node, m, call)| RuleJob {
                node,
                scope: node,
                chain_of: NONE,
                m,
                call,
                ctx_base: self.begin_rules(m, &call),
            })
            .collect();
        drop(span);
        let dfs = if self.opts.depth_first { self.rules_depth_first(&jobs, outs, st) } else { super::dfs::Dfs::Waves };
        let mut first = match dfs {
            super::dfs::Dfs::Done => return,
            super::dfs::Dfs::WavesFrom(x) => x,
            super::dfs::Dfs::Waves => {
                let x = outs.len();
                self.rules_wave(&jobs, outs, st);
                x
            }
        };
        // Wave by wave. After the last one the scan still runs (its calls take their contexts and are left).
        for wave in 1..=MAX_CHAIN {
            let jobs = self.chained_jobs(&outs[first..]);
            if jobs.is_empty() || wave == MAX_CHAIN {
                break;
            }
            first = outs.len();
            self.rules_wave(&jobs, outs, st);
        }
    }

    /// One wave: every job matched and transcribed on the pool, the outputs written in job order, the records pushed
    /// to `outs` (the jobs that need the host expanded here, after the others' outputs).
    fn rules_wave(&mut self, jobs: &[RuleJob], outs: &mut Vec<Out>, st: &mut RoundStats) {
        let span = concorde_cpu::trace::span_with(|| format!("rules: match and transcribe {}", jobs.len()));
        let mut planned = self.plan_jobs(jobs, self.opts.defer_bodies);
        drop(span);
        let span = concorde_cpu::trace::span("rules: write");
        let starts = self.write_planned(&planned);
        drop(span);
        let _span = concorde_cpu::trace::span("rules: records");
        for (j, p) in planned.iter_mut().enumerate() {
            let job = &jobs[j];
            let args = (job.call.args.0 as u32, job.call.args.1 as u32);
            let push = |o: Out, outs: &mut Vec<Out>| {
                let mut o = o;
                o.scope = job.scope;
                o.chain_of = job.chain_of;
                o.path_tok = job.call.path_tok;
                outs.push(o);
            };
            match p {
                Planned::Done { arm, plan } => {
                    let mut o = Out::new(starts[j], starts[j] + plan.n_tok, job.node, job.m, *arm, job.ctx_base, args);
                    o.defers = std::mem::take(&mut plan.defers);
                    o.stack = std::mem::take(&mut plan.stack);
                    push(o, outs);
                    st.invocations += 1;
                }
                Planned::Host => {
                    let start = self.toks.len();
                    match self.expand_call(job.m, &job.call, Some(job.ctx_base), true) {
                        Ok(arm) => {
                            let o = self.out_of(start, job.node, job.m, arm);
                            push(o, outs);
                            st.invocations += 1;
                            st.fallbacks += 1;
                        }
                        Err(msg) => {
                            self.truncate_toks(start);
                            self.diags.push(Diag { node: job.scope, msg });
                            st.failed += 1;
                        }
                    }
                }
                Planned::Fail(msg) => {
                    self.diags.push(Diag { node: job.scope, msg: std::mem::take(msg) });
                    st.failed += 1;
                }
            }
        }
    }

    /// The next wave: the calls at the top level of the outputs `wave` (`chain.rs`), resolved, with their contexts.
    fn chained_jobs(&mut self, wave: &[Out]) -> Vec<RuleJob> {
        let _span = concorde_cpu::trace::span("rules: chained calls");
        let mut jobs = vec![];
        let mut found: Vec<Vec<TokCall>> = (0..wave.len()).map(|_| Vec::new()).collect();
        let slot_ptr = SyncSlotPtr::new(found.as_mut_ptr());
        self.par_each(wave.len(), wave.len(), |x| {
            let v = self.item_calls(wave[x].lo as usize, wave[x].hi as usize);
            // SAFETY: index `x` is claimed once and exclusively owns `found[x]`.
            unsafe { slot_ptr.write(x, v) };
        });
        for (o, calls) in wave.iter().zip(found) {
            for c in calls {
                // Doc comments in the arguments become attributes in a copy (`docs_as_attrs`), which cannot go
                // between this round's outputs: a later round expands the call.
                if self.has_docs(c.args.0, c.args.1) {
                    continue;
                }
                let Some(m) = self.resolve_path(o.scope, &c.segs, false) else { continue };
                if self.macros[m as usize].builtin != 0 || self.pm_is(m) {
                    continue;
                }
                let call = Call { node: NONE, args: c.args, path_tok: c.path_tok };
                jobs.push(RuleJob {
                    node: NONE,
                    scope: o.scope,
                    chain_of: o.lo,
                    m,
                    call,
                    ctx_base: self.begin_rules(m, &call),
                });
            }
        }
        jobs
    }

    /// The record of the expansion that `expand_call` just appended from token `start` on.
    pub(super) fn out_of(&mut self, start: usize, node: u32, m: u32, arm: u32) -> Out {
        let l = std::mem::take(&mut self.last);
        let mut o = Out::new(start as u32, self.toks.len() as u32, node, m, arm, l.ctx_base, l.args);
        o.defers = l.defers;
        o.stack = l.stack;
        o
    }
}
