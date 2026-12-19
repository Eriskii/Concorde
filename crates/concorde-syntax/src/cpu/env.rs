//! What the interpreter reads and writes besides its own worker state, and what it reports per unit.

use super::look::View;
use concorde_cpu::UnitQueue as Queue;
use super::records::Records;
use std::sync::atomic::AtomicU32;

/// Everything a unit reads or writes besides its own worker state.
pub struct Env<'a> {
    pub v: View<'a>,
    pub prog: &'a super::program::CpuProgram,
    pub aux: &'a [u32],
    /// Nodes starting at each token, added up by every record created in this pass (`n + 1` entries).
    pub counts: &'a [AtomicU32],
    pub recs: &'a Records,
    pub queue: &'a Queue,
    pub split_min: u32,
    pub split_big: u32,
    pub chunk: u32,
    /// Words of explicit stack per unit (`ERR_STACK` beyond that).
    pub stack_cap: u32,
    /// A unit's budget is `isa::unit_fuel_uncapped` (a whole file on the CPU) instead of the GPU's capped one.
    pub uncapped_fuel: bool,
}

/// The per-unit status words (`uerr` and `ustat` on the GPU).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitResult {
    pub err_pos: u32,
    pub err_code: u32,
    pub steps: u32,
    pub max_sp: u32,
}
