//! One expansion of a `macro_rules!` / `macro` invocation on the CPU: try the arms in order, build the binding
//! tables of the first that matches, run the transcriber, and append the result to the token buffer.

use crate::bindings::Tables;
use crate::isa::*;
use crate::matcher::{MatchScratch, match_arm};
use crate::plan::write_plan;
use crate::program::Program;
use crate::tok::*;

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
    expand_rules_host(prog, mac, t, src, args, ctx_base, scr, caps, None)
}

/// With `host`, `${concat(..)}` is evaluated (the GPU interpreters defer such invocations to this).
#[allow(clippy::too_many_arguments)]
pub fn expand_rules_host(
    prog: &Program,
    mac: u32,
    t: &mut Toks,
    src: &Source,
    args: (usize, usize),
    ctx_base: u32,
    scr: &mut MatchScratch,
    caps: ExpandCaps,
    mut host: Option<crate::plan::Intern>,
) -> Result<Expansion, ExpandError> {
    let mut statuses = vec![];
    for arm in prog.macro_arms(mac) {
        let m = match_arm(prog, arm, t, src, args.0, args.1, scr);
        match m.status {
            MS_OK => {
                let tab = Tables::build(prog, arm, &scr.log, m.head, caps.tab).map_err(ExpandError::Plan)?;
                let plan = crate::plan::plan_arm_host(
                    prog,
                    arm,
                    &tab,
                    t,
                    src,
                    ctx_base,
                    caps.ops,
                    host.as_deref_mut().map(|h| h as crate::plan::Intern),
                );
                if plan.status != PS_OK {
                    return Err(ExpandError::Plan(plan.status));
                }
                let lo = t.len();
                write_plan(&plan, t);
                return Ok(Expansion { arm, lo, hi: t.len() });
            }
            MS_FAIL | MS_AMBIG => statuses.push(m.status),
            s => return Err(ExpandError::Match(s)),
        }
    }
    Err(ExpandError::NoMatch(statuses))
}
