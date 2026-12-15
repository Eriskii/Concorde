//! One expansion of a `macro_rules!` / `macro` invocation on the CPU: try the arms in order, build the binding
//! tables of the first that matches, run the transcriber, and append the result to the token buffer.

use crate::bindings::Tables;
use crate::isa::*;
use crate::matcher::{MatchCaps, MatchScratch, match_arm, match_arm_in};
use crate::plan::{DeferRec, Entry, PlanOut, plan_entry, plan_entry_in, plan_entry_into, write_plan};
use crate::program::Program;
use crate::tok::*;

/// Reusable per-worker scratch buffers for `macro_rules!` matching, binding-table construction, and plan generation.
pub struct ExpandScratch {
    pub matcher: MatchScratch,
    pub tab: Tables,
    pub order: Vec<u32>,
    pub statuses: Vec<u32>,
    pub plan: PlanOut,
}

impl Default for ExpandScratch {
    fn default() -> Self {
        ExpandScratch::new(MatchCaps::default())
    }
}

impl ExpandScratch {
    pub fn new(caps: MatchCaps) -> Self {
        ExpandScratch {
            matcher: MatchScratch::new(caps),
            tab: Tables::default(),
            order: vec![],
            statuses: vec![],
            plan: PlanOut::default(),
        }
    }
}

/// Runs `f` with a thread-local reusable `ExpandScratch` (avoiding per-round heap allocations and `stamp` zeroing on
/// persistent pool workers), falling back to a fresh scratch only if re-entrantly borrowed.
pub fn with_worker_scratch<R>(f: impl FnOnce(&mut ExpandScratch) -> R) -> R {
    thread_local! {
        static WORKER_SCR: std::cell::RefCell<ExpandScratch> = std::cell::RefCell::new(ExpandScratch::default());
    }
    WORKER_SCR.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut scr = ExpandScratch::default();
            f(&mut scr)
        }
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpandError {
    /// No arm matched; the status of each arm.
    NoMatch(Vec<u32>),
    /// Matching hit a capacity or a bad program.
    Match(u32),
    /// The transcriber failed (`PS_*`).
    Plan(u32),
}

pub struct Expansion {
    pub arm: u32,
    /// Output tokens `lo..hi` in the buffer.
    pub lo: usize,
    pub hi: usize,
    /// Function bodies left out of the output (only with `defer`), and the stack words they point into.
    pub defers: Vec<DeferRec>,
    pub stack: Vec<u32>,
}

pub const OP_CAP: usize = 1 << 22;

#[derive(Clone, Copy, Debug)]
pub struct ExpandCaps {
    pub tab: usize,
    pub ops: usize,
}

impl Default for ExpandCaps {
    fn default() -> Self {
        ExpandCaps { tab: crate::bindings::TAB_CAP, ops: OP_CAP }
    }
}

/// Expands macro `mac` on the arguments `args.0..args.1`. `ctx_base + class` are the contexts of the definition's
/// tokens in this expansion.
pub fn expand_rules(
    prog: &Program,
    mac: u32,
    t: &mut Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut MatchScratch,
) -> Result<Expansion, ExpandError> {
    expand_rules_caps(prog, mac, t, src, args, ctx_base, scr, ExpandCaps::default())
}

#[allow(clippy::too_many_arguments)]
pub fn expand_rules_caps(
    prog: &Program,
    mac: u32,
    t: &mut Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut MatchScratch,
    caps: ExpandCaps,
) -> Result<Expansion, ExpandError> {
    expand_rules_full(prog, mac, t, src, args, ctx_base, scr, caps, None, false)
}

/// The general form. With `host`, `${concat(..)}` is evaluated (the GPU interpreters defer such invocations to the
/// CPU); with `defer`, function bodies of item-position templates (`T_BODY`) are left out of the output.
#[allow(clippy::too_many_arguments)]
pub fn expand_rules_full(
    prog: &Program,
    mac: u32,
    t: &mut Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut MatchScratch,
    caps: ExpandCaps,
    host: Option<crate::plan::Intern>,
    defer: bool,
) -> Result<Expansion, ExpandError> {
    let (arm, plan) = plan_rules(prog, mac, t, src, args, ctx_base, scr, caps, host, defer)?;
    let lo = t.len();
    write_plan(&plan, t);
    Ok(Expansion { arm, lo, hi: t.len(), defers: plan.defers, stack: plan.stack })
}

/// `expand_rules_full` reusing `ExpandScratch` (matcher, binding tables, arm statuses, and plan ops buffer).
#[allow(clippy::too_many_arguments)]
pub fn expand_rules_full_with(
    prog: &Program,
    mac: u32,
    t: &mut Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut ExpandScratch,
    caps: ExpandCaps,
    host: Option<crate::plan::Intern>,
    defer: bool,
) -> Result<Expansion, ExpandError> {
    let arm = plan_rules_in_with(prog, mac, t, t, src, args, ctx_base, scr, caps, host, defer)?;
    let lo = t.len();
    write_plan(&scr.plan, t);
    let defers = std::mem::take(&mut scr.plan.defers);
    let stack = std::mem::take(&mut scr.plan.stack);
    Ok(Expansion { arm, lo, hi: t.len(), defers, stack })
}

/// Matches the arms of `mac` against the arguments and transcribes the first that matches to a plan, without
/// writing any token (the plan can be written later, and in parallel: `driver::jobs`).
#[allow(clippy::too_many_arguments)]
pub fn plan_rules(
    prog: &Program,
    mac: u32,
    t: &Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut MatchScratch,
    caps: ExpandCaps,
    host: Option<crate::plan::Intern>,
    defer: bool,
) -> Result<(u32, PlanOut), ExpandError> {
    plan_rules_in(prog, mac, t, t, src, args, ctx_base, scr, caps, host, defer)
}

/// `plan_rules` reusing `ExpandScratch` for matching, binding tables, and arm statuses, returning an owned `PlanOut`.
#[allow(clippy::too_many_arguments)]
pub fn plan_rules_with(
    prog: &Program,
    mac: u32,
    t: &Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut ExpandScratch,
    caps: ExpandCaps,
    mut host: Option<crate::plan::Intern>,
    defer: bool,
) -> Result<(u32, PlanOut), ExpandError> {
    scr.statuses.clear();
    for arm in prog.macro_arms(mac) {
        let m = match_arm_in(prog, arm, t, t, src, args.0, args.1, &mut scr.matcher);
        match m.status {
            MS_OK => {
                scr.tab
                    .build_into(&mut scr.order, prog, arm, &scr.matcher.log, m.head, caps.tab)
                    .map_err(ExpandError::Plan)?;
                let plan = plan_entry_in(
                    prog,
                    arm,
                    &scr.tab,
                    t,
                    t,
                    src,
                    ctx_base,
                    caps.ops,
                    host.as_deref_mut().map(|h| h as crate::plan::Intern),
                    defer,
                    &Entry::arm(prog, arm),
                );
                if plan.status != PS_OK {
                    return Err(ExpandError::Plan(plan.status));
                }
                return Ok((arm, plan));
            }
            MS_FAIL | MS_AMBIG => scr.statuses.push(m.status),
            s => return Err(ExpandError::Match(s)),
        }
    }
    Err(ExpandError::NoMatch(scr.statuses.clone()))
}

/// `plan_rules_in` reusing all buffers in `scr` (including `scr.plan.ops`), returning the matched arm index.
#[allow(clippy::too_many_arguments)]
pub fn plan_rules_in_with(
    prog: &Program,
    mac: u32,
    t: &Toks,
    def: &Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut ExpandScratch,
    caps: ExpandCaps,
    mut host: Option<crate::plan::Intern>,
    defer: bool,
) -> Result<u32, ExpandError> {
    scr.statuses.clear();
    for arm in prog.macro_arms(mac) {
        let m = match_arm_in(prog, arm, t, def, src, args.0, args.1, &mut scr.matcher);
        match m.status {
            MS_OK => {
                scr.tab
                    .build_into(&mut scr.order, prog, arm, &scr.matcher.log, m.head, caps.tab)
                    .map_err(ExpandError::Plan)?;
                plan_entry_into(
                    prog,
                    arm,
                    &scr.tab,
                    t,
                    def,
                    src,
                    ctx_base,
                    caps.ops,
                    host.as_deref_mut().map(|h| h as crate::plan::Intern),
                    defer,
                    &Entry::arm(prog, arm),
                    &mut scr.plan,
                );
                if scr.plan.status != PS_OK {
                    return Err(ExpandError::Plan(scr.plan.status));
                }
                return Ok(arm);
            }
            MS_FAIL | MS_AMBIG => scr.statuses.push(m.status),
            s => return Err(ExpandError::Match(s)),
        }
    }
    Err(ExpandError::NoMatch(scr.statuses.clone()))
}

/// `plan_rules` with the arguments in `t` and the macro's definition in `def` (`plan::plan_entry_in`).
#[allow(clippy::too_many_arguments)]
pub fn plan_rules_in(
    prog: &Program,
    mac: u32,
    t: &Toks,
    def: &Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut MatchScratch,
    caps: ExpandCaps,
    mut host: Option<crate::plan::Intern>,
    defer: bool,
) -> Result<(u32, PlanOut), ExpandError> {
    let mut statuses = vec![];
    for arm in prog.macro_arms(mac) {
        let m = match_arm_in(prog, arm, t, def, src, args.0, args.1, scr);
        match m.status {
            MS_OK => {
                let tab = Tables::build(prog, arm, &scr.log, m.head, caps.tab).map_err(ExpandError::Plan)?;
                let plan = plan_entry_in(
                    prog,
                    arm,
                    &tab,
                    t,
                    def,
                    src,
                    ctx_base,
                    caps.ops,
                    host.as_deref_mut().map(|h| h as crate::plan::Intern),
                    defer,
                    &Entry::arm(prog, arm),
                );
                if plan.status != PS_OK {
                    return Err(ExpandError::Plan(plan.status));
                }
                return Ok((arm, plan));
            }
            MS_FAIL | MS_AMBIG => statuses.push(m.status),
            s => return Err(ExpandError::Match(s)),
        }
    }
    Err(ExpandError::NoMatch(statuses))
}

/// `expand_region` reusing `ExpandScratch` (matcher, binding tables, and plan ops buffer).
#[allow(clippy::too_many_arguments)]
pub fn expand_region_with(
    prog: &Program,
    arm: u32,
    t: &mut Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut ExpandScratch,
    rec: &DeferRec,
    stack: &[u32],
) -> Result<(usize, usize), ExpandError> {
    let caps = ExpandCaps::default();
    let m = match_arm(prog, arm, t, src, args.0, args.1, &mut scr.matcher);
    if m.status != MS_OK {
        return Err(ExpandError::Match(m.status));
    }
    scr.tab.build_into(&mut scr.order, prog, arm, &scr.matcher.log, m.head, caps.tab).map_err(ExpandError::Plan)?;
    plan_entry_into(prog, arm, &scr.tab, t, t, src, ctx_base, caps.ops, None, false, &Entry::region(rec, stack), &mut scr.plan);
    if scr.plan.status != PS_OK {
        return Err(ExpandError::Plan(scr.plan.status));
    }
    let lo = t.len();
    write_plan(&scr.plan, t);
    Ok((lo, t.len()))
}

/// Produces the tokens of one deferred region (`rec`, recorded by an expansion of `arm` of `mac` on `args` with
/// `ctx_base`): the match is repeated, then the transcriber runs from the region start to its end. The tokens (the
/// braces and everything between) are appended to `t`; returns their range.
#[allow(clippy::too_many_arguments)]
pub fn expand_region(
    prog: &Program,
    arm: u32,
    t: &mut Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut MatchScratch,
    rec: &DeferRec,
    stack: &[u32],
) -> Result<(usize, usize), ExpandError> {
    let caps = ExpandCaps::default();
    let m = match_arm(prog, arm, t, src, args.0, args.1, scr);
    if m.status != MS_OK {
        return Err(ExpandError::Match(m.status));
    }
    let tab = Tables::build(prog, arm, &scr.log, m.head, caps.tab).map_err(ExpandError::Plan)?;
    let plan = plan_entry(prog, arm, &tab, t, src, ctx_base, caps.ops, None, false, &Entry::region(rec, stack));
    if plan.status != PS_OK {
        return Err(ExpandError::Plan(plan.status));
    }
    let lo = t.len();
    write_plan(&plan, t);
    Ok((lo, t.len()))
}
