//! The proc-macro turn of a round (`round_with`: proc macros go when nothing else is left), on several hosts at once
//! (`PmHost::expand_many`). Every invocation of the turn is prepared in the order the turn expands them (attribute
//! macros on items in node order, then function-like calls, then derives): its hygiene contexts, its input, the items
//! it consumes marked dead. The host runs them side by side, and the turn's expansions are then made in the same order:
//! an item's builtin derives (on the CPU, as each comes), then each proc macro's output appended. Nothing an invocation
//! reads is written by another's output (outputs are parsed at the round's end), so the result is the turn's whatever
//! ran first, and whichever host ran it.
//!
//! A turn with a `macro_rules!` attribute or derive (`Custom::Rules`, whose expansions are made as they come) takes the
//! one-by-one path (`attrs.rs`).

use super::*;
use crate::arena::NONE as NO_NODE;
use crate::builtins::Call;
use crate::driver::attrs::Custom;
use crate::driver::{Diag, Expander, Out, RoundStats};

/// One step of an expansion of the turn.
enum Step {
    /// The output of prepared invocation `j` (`Prep::jobs`).
    Job(usize),
    /// An invocation that could not be prepared.
    Failed(String),
}

/// One expansion of the turn (one `Out`), prepared.
enum Unit {
    /// The derives of `item`: its builtin derives, then its proc-macro derives in list order (`custom_derives`).
    /// `eager`: method bodies made at once (derives before an attribute macro, which consumes the item).
    Derive { item: u32, steps: Vec<Step>, eager: bool },
    /// An attribute macro on `item`: the derives written before it (`derive_first`, made with `dead` as it was before
    /// the turn marked the item, `before`), then its own output.
    Attr { item: u32, m: u32, derives: Option<(Box<Unit>, Vec<u8>)>, step: Step, mixed: u32, stmts: bool },
    /// A function-like call.
    Bang { node: u32, m: u32, args: (u32, u32), step: Step },
}

/// The turn's invocations and expansions, prepared.
#[derive(Default)]
struct Prep {
    jobs: Vec<PmJob>,
    decls: Vec<PmDecl>,
    units: Vec<Unit>,
}

impl Prep {
    fn job(&mut self, d: PmDecl, job: PmJob) -> Step {
        self.jobs.push(job);
        self.decls.push(d);
        Step::Job(self.jobs.len() - 1)
    }
}

impl Expander {
    /// The proc-macro turn of a round: attribute macros, then the function-like calls `calls`, then the derives of
    /// `derives`.
    pub(crate) fn pm_turn(
        &mut self,
        calls: &[(u32, u32, Call)],
        derives: &[u32],
        outs: &mut Vec<Out>,
        st: &mut RoundStats,
    ) {
        if self.pm_turn_has_rules(derives) {
            self.expand_attrs(outs, st, true);
            self.pm_calls(calls, outs, st);
            self.custom_derives(derives, outs, st);
            return;
        }
        let mut p = Prep::default();
        self.pm_prep_attrs(&mut p);
        if calls.len() >= 16 {
            let _span = concorde_cpu::trace::span("pm_turn: prep bang inputs (parallel)");
            const BLOCK: usize = 8;
            let n = calls.len();
            let mut inputs: Vec<Option<Vec<PmTok>>> = (0..n).map(|_| None).collect();
            let slot_ptr = crate::driver::jobs::SyncSlotPtr::new(inputs.as_mut_ptr());
            let n_blocks = n.div_ceil(BLOCK);
            let this: &Expander = &*self;
            this.par_each(n_blocks, n * 4, |b| {
                let lo = b * BLOCK;
                let hi = (lo + BLOCK).min(n);
                for idx in lo..hi {
                    let (_, m, ref call) = calls[idx];
                    let v = this
                        .pm_decl_ref(m)
                        .is_some_and(|d| d.kind == BANG)
                        .then(|| this.pm_tokens(&[input::Piece::Run(call.args.0, call.args.1)]));
                    // SAFETY: block `b` exclusively owns `lo..hi` in `inputs`.
                    unsafe { slot_ptr.write(idx, v) };
                }
            });
            for ((node, m, call), input) in calls.iter().zip(inputs) {
                let step = self.pm_prep_bang_with(&mut p, *node, *m, call, input);
                p.units.push(Unit::Bang { node: *node, m: *m, args: (call.args.0 as u32, call.args.1 as u32), step });
            }
        } else {
            for (node, m, call) in calls {
                let step = self.pm_prep_bang(&mut p, *node, *m, call);
                p.units.push(Unit::Bang { node: *node, m: *m, args: (call.args.0 as u32, call.args.1 as u32), step });
            }
        }
        if derives.len() >= 8 {
            let _span = concorde_cpu::trace::span("pm_turn: prep derive inputs (parallel)");
            self.prescan_uses();
            const BLOCK: usize = 8;
            let n = derives.len();
            type DerivePrep = (Vec<(u32, u32)>, Vec<PmTok>);
            let mut prepped: Vec<DerivePrep> = (0..n).map(|_| (vec![], vec![])).collect();
            let slot_ptr = crate::driver::jobs::SyncSlotPtr::new(prepped.as_mut_ptr());
            let n_blocks = n.div_ceil(BLOCK);
            let this: &Expander = &*self;
            this.par_each(n_blocks, n * 8, |b| {
                let lo = b * BLOCK;
                let hi = (lo + BLOCK).min(n);
                for idx in lo..hi {
                    let item = derives[idx];
                    let pm_list: Vec<(u32, u32)> = this
                        .custom_derives_of(item as usize)
                        .into_iter()
                        .filter_map(|(_, c, path_tok)| match c {
                            Custom::Pm(m) => Some((m, path_tok)),
                            Custom::Rules(_) => None,
                        })
                        .collect();
                    let base_input = if pm_list.is_empty() {
                        vec![]
                    } else {
                        let pieces = this.pm_configured(item as usize, true, NO_NODE);
                        this.pm_tokens(&pieces)
                    };
                    // SAFETY: block `b` exclusively owns `lo..hi` in `prepped`.
                    unsafe { slot_ptr.write(idx, (pm_list, base_input)) };
                }
            });
            for (&item, (pm_list, base_input)) in derives.iter().zip(prepped) {
                let u = self.pm_finish_derive(&mut p, item, pm_list, base_input, false);
                p.units.push(u);
            }
        } else {
            for &item in derives {
                let u = self.pm_prep_derive(&mut p, item, false);
                p.units.push(u);
            }
        }
        let mut results: Vec<Option<Result<PmOut, String>>> = if p.jobs.is_empty() {
            vec![]
        } else {
            let host = self.pm.as_ref().expect("proc macros set up").host.clone();
            self.pm.as_mut().unwrap().invocations += p.jobs.len();
            let mut h = host.lock().unwrap_or_else(|e| e.into_inner());
            let mut cx = super::services::Services { ex: self, node: NO_NODE };
            h.expand_many(&p.jobs, &mut cx).into_iter().map(Some).collect()
        };
        if results.len() != p.jobs.len() {
            results = (0..p.jobs.len()).map(|_| Some(Err("proc-macro host: outputs missing".into()))).collect();
        }
        let Prep { jobs, decls, units } = p;
        let mut done = Done { jobs, decls, results };
        for u in units {
            self.pm_apply(u, &mut done, outs, st);
        }
    }

    /// Whether the turn has a `macro_rules!` attribute or derive (on an item an attribute waits for, or among the
    /// derives of `derives`, or of the items with an attribute).
    fn pm_turn_has_rules(&self, derives: &[u32]) -> bool {
        if self.attr_rule_names.is_empty() && self.derive_rule_names.is_empty() {
            return false;
        }
        let rules = |ex: &Expander, item: u32| {
            ex.custom_derives_of(item as usize).iter().any(|c| matches!(c.1, Custom::Rules(_)))
        };
        derives.iter().any(|&i| rules(self, i))
            || self.attr_pending.iter().any(|&i| {
                self.dead[i as usize] == 0
                    && (matches!(self.attr_macro_of(i as usize), Some((_, Custom::Rules(_), _))) || rules(self, i))
            })
    }

    /// `expand_attrs` on the proc-macro turn, prepared: each item's derives before its attribute, then the attribute.
    fn pm_prep_attrs(&mut self, p: &mut Prep) {
        if self.attr_pending.is_empty() {
            return;
        }
        let mut items = std::mem::take(&mut self.attr_pending);
        items.sort_unstable();
        items.dedup();
        let held_from = self.pm.as_ref().map_or(u16::MAX, |p| p.held_from);
        for item in items {
            let n = item as usize;
            if self.dead[n] != 0 || self.exp_of.contains_key(&item) {
                continue;
            }
            if held_from != u16::MAX && self.crate_of(item) >= held_from {
                self.attr_pending.push(item);
                continue;
            }
            let Some((attr, Custom::Pm(m), content)) = self.attr_macro_of(n) else {
                self.attr_pending.push(item);
                continue;
            };
            let before = self.derives_before(n, attr);
            let stmts = self.stmt_position(n);
            let derives = (!before.is_empty()).then(|| {
                let dead = self.dead[n..self.arena.end(n)].to_vec();
                let u = self.pm_prep_derive(p, item, true);
                for &d in &before {
                    let end = self.arena.end(d as usize);
                    self.dead[d as usize..end].fill(1);
                }
                (Box::new(u), dead)
            });
            let (step, mixed) = self.pm_prep_attr(p, item, attr, m, content);
            p.units.push(Unit::Attr { item, m, derives, step, mixed, stmts });
        }
    }

    /// `pm_attr`, prepared: the job and the expansion's mixed-site context.
    fn pm_prep_attr(&mut self, p: &mut Prep, item: u32, attr: u32, m: u32, (lo, hi): (usize, usize)) -> (Step, u32) {
        let n = item as usize;
        let Some(d) = self.pm_decl(m) else { return (Step::Failed("not a proc macro".into()), 0) };
        let (_, _, path_end) = self.pm_attr_path(lo, hi);
        let args = if path_end < hi && crate::tok::kind::is_open(self.toks.kind[path_end]) {
            vec![input::Piece::Run(path_end + 1, hi - 1)]
        } else {
            vec![]
        };
        let g = self.pm_begin(m, lo as u32, hi as u32);
        let attr_toks = self.pm_tokens(&args);
        let pieces = self.pm_configured(n, false, attr);
        let input = self.pm_tokens(&pieces);
        // The item is consumed: nothing inside it is expanded any more.
        let end = self.arena.end(n);
        self.dead[n + 1..end].fill(1);
        let job = PmJob { index: d.index, globals: g, attr: Some(attr_toks), input, node: item };
        (p.job(d, job), g[2].ctx)
    }

    /// `pm_bang`, prepared (using a pre-converted input token stream when provided).
    fn pm_prep_bang_with(
        &mut self,
        p: &mut Prep,
        node: u32,
        m: u32,
        call: &Call,
        pre_input: Option<Vec<PmTok>>,
    ) -> Step {
        let Some(d) = self.pm_decl(m) else { return Step::Failed("not a proc macro".into()) };
        let g = self.pm_begin(m, call.path_tok, call.args.1 as u32);
        if d.kind != BANG {
            return Step::Failed(format!("`{}` is not a function-like proc macro", d.name));
        }
        let input = pre_input.unwrap_or_else(|| self.pm_tokens(&[input::Piece::Run(call.args.0, call.args.1)]));
        let index = d.index;
        p.job(d, PmJob { index, globals: g, attr: None, input, node })
    }

    /// `pm_bang`, prepared.
    fn pm_prep_bang(&mut self, p: &mut Prep, node: u32, m: u32, call: &Call) -> Step {
        self.pm_prep_bang_with(p, node, m, call, None)
    }

    /// `custom_derives` of one item, prepared: its proc-macro derives' jobs, in list order.
    fn pm_prep_derive(&mut self, p: &mut Prep, item: u32, eager: bool) -> Unit {
        let pm_list: Vec<(u32, u32)> = self
            .custom_derives_of(item as usize)
            .into_iter()
            .filter_map(|(_, c, path_tok)| match c {
                Custom::Pm(m) => Some((m, path_tok)),
                Custom::Rules(_) => None,
            })
            .collect();
        let base_input = if pm_list.is_empty() {
            vec![]
        } else {
            let pieces = self.pm_configured(item as usize, true, NO_NODE);
            self.pm_tokens(&pieces)
        };
        self.pm_finish_derive(p, item, pm_list, base_input, eager)
    }

    /// Allocates hygiene contexts sequentially in exact derive order for an item whose `pm_list` and `base_input`
    /// were already prepared.
    fn pm_finish_derive(
        &mut self,
        p: &mut Prep,
        item: u32,
        pm_list: Vec<(u32, u32)>,
        base_input: Vec<PmTok>,
        eager: bool,
    ) -> Unit {
        let mut steps = Vec::with_capacity(pm_list.len());
        let last = pm_list.len().saturating_sub(1);
        let mut base_input = Some(base_input);
        for (idx, (m, path_tok)) in pm_list.into_iter().enumerate() {
            let Some(d) = self.pm_decl(m) else {
                steps.push(Step::Failed("not a proc macro".into()));
                continue;
            };
            let g = self.pm_begin(m, path_tok, path_tok);
            let input = if idx == last {
                base_input.take().unwrap_or_default()
            } else {
                base_input.as_ref().unwrap().clone()
            };
            let index = d.index;
            steps.push(p.job(d, PmJob { index, globals: g, attr: None, input, node: item }));
        }
        Unit::Derive { item, steps, eager }
    }

    /// One expansion of the turn, made: its output appended, its `Out` recorded.
    fn pm_apply(&mut self, u: Unit, done: &mut Done, outs: &mut Vec<Out>, st: &mut RoundStats) {
        match u {
            Unit::Derive { item, steps, eager } => {
                let defer = self.opts.defer_bodies;
                self.opts.defer_bodies = defer && !eager;
                let before = outs.len();
                let failed = self.derives_on_cpu(&[item], outs);
                self.opts.defer_bodies = defer;
                let mut o = if outs.len() > before {
                    outs.pop().unwrap()
                } else {
                    let at = self.toks.len() as u32;
                    Out::new(at, at, item, NO_NODE, 0, 0, (0, 0))
                };
                let mut ok = failed == 0;
                for s in steps {
                    match self.pm_output(s, done) {
                        Ok(_) => st.derives += 1,
                        Err(msg) => {
                            self.diags.push(Diag { node: item, msg });
                            ok = false;
                        }
                    }
                }
                o.hi = self.toks.len() as u32;
                o.stmts = self.stmt_position(item as usize);
                if !ok {
                    st.failed += 1;
                }
                outs.push(o);
            }
            Unit::Attr { item, m, derives, step, mixed, stmts } => {
                let derived = derives.and_then(|(u, mut dead)| {
                    // The derives see the item as they would have before the turn marked it.
                    let n = item as usize;
                    let end = n + dead.len();
                    self.dead[n..end].swap_with_slice(&mut dead);
                    let before = outs.len();
                    self.pm_apply(*u, done, outs, st);
                    self.dead[n..end].swap_with_slice(&mut dead);
                    (outs.len() > before).then(|| outs.pop()).flatten()
                });
                match self.pm_output(step, done) {
                    Ok((lo, hi)) => {
                        let mut o = Out::new(lo as u32, hi as u32, item, m, 0, mixed, (0, 0));
                        if let Some(d) = derived
                            && d.hi == o.lo
                        {
                            o.lo = d.lo;
                            o.derive_defers = d.derive_defers;
                        }
                        o.stmts = stmts;
                        outs.push(o);
                        st.invocations += 1;
                    }
                    Err(msg) => {
                        self.diags.push(Diag { node: item, msg });
                        st.failed += 1;
                    }
                }
            }
            Unit::Bang { node, m, args, step } => match self.pm_output(step, done) {
                Ok((lo, hi)) => {
                    outs.push(Out::new(lo as u32, hi as u32, node, m, 0, 0, args));
                    st.invocations += 1;
                }
                Err(msg) => {
                    self.diags.push(Diag { node, msg });
                    st.failed += 1;
                }
            },
        }
    }

    /// A step's output appended (`pm_received`, `pm_append`): its token range.
    fn pm_output(&mut self, s: Step, done: &mut Done) -> Result<(usize, usize), String> {
        let j = match s {
            Step::Job(j) => j,
            Step::Failed(msg) => return Err(msg),
        };
        let out = done.results[j].take().unwrap_or_else(|| Err("proc-macro host: an output taken twice".into()));
        let node = done.jobs[j].node;
        let toks = self.pm_received(node, &done.decls[j], out)?;
        self.pm_append(&toks, self.crate_of(node))
    }
}

/// What the host made of the turn's jobs, taken as the expansions are made.
struct Done {
    jobs: Vec<PmJob>,
    decls: Vec<PmDecl>,
    results: Vec<Option<Result<PmOut, String>>>,
}
