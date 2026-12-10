//! The macro calls found in parsed bodies, one round at a time (`Expander::expand_in_bodies`). The result must be what
//! expanding every call on its own, in node order, gives: each call allocates hygiene contexts and appends its output
//! tokens as it goes, and builtins also intern symbols and add source text. So:
//!
//! 1. The `macro_rules!` calls are *planned* on the pool (match and transcribe, `jobs.rs`; nothing is written), each
//!    with the context base it will get, predicted from the calls before it: a `macro_rules!` call takes one context
//!    per class of its macro, a builtin one (`Emit::new`), `cfg_select!`, `include!` and the `asm!`s none.
//! 2. Every call is then committed in node order on this thread: a builtin runs as before; a `macro_rules!` call takes
//!    its contexts and its plan is written. A call whose real base is not the predicted one (a builtin that failed
//!    before taking its context) is expanded on this thread, and the calls after it are planned again from there;
//!    the calls the planner hands back (`${concat(..)}`, failures) are expanded on this thread too.
//!
//! Plans depend only on the macro, the argument tokens (all older than the round's output) and the context base, so
//! the tokens, contexts, symbols and source come out byte-identical to the serial order.

use super::jobs::{Planned, RuleJob};
use super::*;
use crate::builtins::{self, Call};
use crate::parse::FragParser;

/// Calls planned in one pass: a failed prediction plans at most this many again.
const PLAN_CHUNK: usize = 4096;

/// One macro call of a round: its node, macro, arguments and the parser entry of its output.
struct BodyCall {
    node: u32,
    m: u32,
    call: Call,
    entry: u32,
}

/// Contexts a builtin call takes (see `builtins::expand_builtin`): one for those that emit through `Emit`, none for
/// the item-position ones and for the ones not implemented (they fail first).
fn builtin_ctxs(id: u32) -> u32 {
    use builtins::*;
    match id {
        BI_CFG_SELECT | BI_INCLUDE | BI_GLOBAL_ASM | BI_ASM | BI_NAKED_ASM => 0,
        BI_STRINGIFY | BI_CONCAT | BI_CFG | BI_LINE | BI_COLUMN | BI_FILE | BI_MODULE_PATH | BI_ENV | BI_OPTION_ENV
        | BI_INCLUDE_STR | BI_INCLUDE_BYTES | BI_CONCAT_IDENTS | BI_COMPILE_ERROR | BI_FORMAT_ARGS
        | BI_FORMAT_ARGS_NL | BI_CONST_FORMAT_ARGS | BI_CORE_PANIC | BI_STD_PANIC | BI_UNREACHABLE | BI_ASSERT => 1,
        _ => 0,
    }
}

impl Expander {
    /// Expands the macro invocations `nodes` (found in parsed bodies): one unit each, parsed with the entry of its
    /// position, linked under its node.
    pub(super) fn expand_macro_nodes(
        &mut self,
        syn: &mut dyn FragParser,
        nodes: Vec<u32>,
        st: &mut BodyStats,
    ) -> Result<(), String> {
        let lo = self.toks.len();
        let mut calls: Vec<BodyCall> = vec![];
        for node in nodes {
            if self.dead[node as usize] != 0 || self.exp_of.contains_key(&node) {
                continue;
            }
            let Some(m) = self.resolve_call(node) else {
                self.body_pending.push(node);
                continue;
            };
            let Some(call) = self.call_of_node(node) else { continue };
            let entry = match self.arena.kind(node as usize) {
                k::TY_MACRO => crate::parse::ENTRY_TYPE,
                k::PAT_MACRO => crate::parse::ENTRY_PAT,
                k::STMT_MACRO => crate::parse::ENTRY_STMTS,
                _ => {
                    let p = self.arena.parent[node as usize];
                    let whole_stmt = p != NONE && matches!(self.arena.kind(p as usize), 101 | 102);
                    if whole_stmt { crate::parse::ENTRY_STMTS } else { crate::parse::ENTRY_EXPR }
                }
            };
            calls.push(BodyCall { node, m, call, entry });
        }
        let mut starts: Vec<u32> = vec![];
        let mut entries: Vec<u32> = vec![];
        let mut jobs: Vec<(u32, u32, u32, Option<u32>)> = vec![]; // (node, macro, arm, format record)
        let mut k = 0;
        // Each pass plans up to `PLAN_CHUNK` calls from `k` on and commits them until a prediction fails; every pass
        // commits at least one call.
        while k < calls.len() {
            let t = std::time::Instant::now();
            let (mut plans, bases) = self.plan_calls(&calls[k..calls.len().min(k + PLAN_CHUNK)]);
            st.rules_ms += t.elapsed().as_secs_f64() * 1e3;
            st.planned_passes += 1;
            let from = k;
            for (i, c) in calls[from..from + plans.len()].iter().enumerate() {
                k += 1;
                let start = self.toks.len();
                self.last_format = None;
                let t = std::time::Instant::now();
                let mut replan = false;
                let r = if self.macros[c.m as usize].builtin != 0 {
                    let r = self.expand_call(c.m, &c.call, None, false);
                    st.builtin_ms += t.elapsed().as_secs_f64() * 1e3;
                    r
                } else {
                    let base = self.begin_rules(c.m, &c.call);
                    let r = match plans[i].take() {
                        Some(Planned::Done { arm, plan }) if base == bases[i] => {
                            self.write_planned(&[Planned::Done { arm, plan }]);
                            Ok(arm)
                        }
                        _ => {
                            replan = base != bases[i];
                            st.serial_rules += 1;
                            self.expand_call(c.m, &c.call, Some(base), false)
                        }
                    };
                    st.rules_ms += t.elapsed().as_secs_f64() * 1e3;
                    r
                };
                match r {
                    Ok(arm) => {
                        starts.push(start as u32);
                        entries.push(c.entry);
                        jobs.push((c.node, c.m, arm, self.last_format.take()));
                        st.invocations += 1;
                    }
                    Err(msg) => {
                        self.truncate_toks(start);
                        self.diags.push(Diag { node: c.node, msg });
                        st.failed += 1;
                    }
                }
                if replan {
                    // The bases of the calls after this one are off: plan them again.
                    break;
                }
            }
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let hi = self.toks.len();
        let t = std::time::Instant::now();
        let parsed = syn.parse_fragments(&self.toks, lo, hi, &starts, &entries)?;
        st.out_parse_ms += t.elapsed().as_secs_f64() * 1e3;
        let t = std::time::Instant::now();
        for e in &parsed.errors {
            let node = jobs.get(e.file).map_or(NONE, |j| j.0);
            self.diags.push(Diag {
                node,
                msg: format!("parse error in expansion: {} (token {})", e.message, e.token + lo as u32),
            });
        }
        let base = self.append_parsed(&parsed.arena, lo as u32, NONE);
        let first_exp = self.expansions.len();
        for &(node, m, arm, _) in &jobs {
            let idx = self.expansions.len() as u32;
            self.expansions.push(Exp { node, macro_id: m, lo: 0, hi: 0, root: NONE, arm, ctx_base: 0, args: (0, 0) });
            self.exp_of.insert(node, idx);
        }
        // The roots are the nodes the parser gave no parent (see `materialize_bodies`).
        for i in base..self.arena.len() {
            if self.arena.parent[i] != NONE {
                continue;
            }
            let j = starts.partition_point(|&s| s <= self.arena.tok_lo[i]) - 1;
            self.arena.parent[i] = jobs[j].0;
            if self.expansions[first_exp + j].root == NONE {
                self.expansions[first_exp + j].root = i as u32;
            }
            if let Some(f) = jobs[j].3 {
                // The array of arguments becomes the `format_args` node.
                if let Some(arr) =
                    (i..self.arena.end(i).min(self.arena.len())).find(|&n| self.arena.kind(n) == k::E_ARRAY)
                {
                    self.arena.head[arr] = k::E_FORMAT_ARGS as u32;
                    self.arena.payload[arr] = f;
                }
            }
        }
        self.kill_scan(vec![(base, self.arena.len())]);
        st.link_ms += t.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// The plans of the `macro_rules!` calls among `calls` (`None` for the builtins), made on the pool with the
    /// context base each is predicted to get (see the module comment), and those bases.
    fn plan_calls(&self, calls: &[BodyCall]) -> (Vec<Option<Planned>>, Vec<u32>) {
        let mut next = self.hyg.ctx.len() as u32;
        let mut bases = Vec::with_capacity(calls.len());
        let mut jobs: Vec<RuleJob> = vec![];
        let mut which: Vec<usize> = vec![];
        for (i, c) in calls.iter().enumerate() {
            bases.push(next);
            let info = &self.macros[c.m as usize];
            if info.builtin != 0 {
                next += builtin_ctxs(info.builtin);
                continue;
            }
            jobs.push(RuleJob { node: c.node, scope: c.node, chain_of: NONE, m: c.m, call: c.call, ctx_base: next });
            which.push(i);
            next += self.prog.macro_classes(c.m).len() as u32;
        }
        let mut plans: Vec<Option<Planned>> = (0..calls.len()).map(|_| None).collect();
        for (p, i) in self.plan_jobs(&jobs, false).into_iter().zip(which) {
            plans[i] = Some(p);
        }
        (plans, bases)
    }

    pub(super) fn call_of_node(&self, node: u32) -> Option<Call> {
        let a = &self.arena;
        let delim = a.children(node as usize).filter(|&c| a.kind(c) == k::DELIM).last()?;
        let seg = a.children(node as usize).find(|&c| a.kind(c) == k::PATH_SEG)?;
        Some(Call { node, args: (a.tok_lo[delim] as usize + 1, a.tok_hi[delim] as usize - 1), path_tok: a.tok_lo[seg] })
    }
}
