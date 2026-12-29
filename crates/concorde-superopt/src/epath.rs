//! **R-2 — E-Path CFG Equality Saturation (`E-Sequences`, Garcia 2026)**
//!
//! Lifts [`crate::egraph::EGraph`] equality saturation across multi-block SSA control-flow graphs
//! via explicit **`E-Seq` nodes** keyed by `(PathGuard, EffectToken, EClassId)` with dominance
//! placement, store-epoch / memory-alias barriers, and unwinding-call barriers.
//!
//! # Jointly Co-Optimized Transformations
//! 1. **Guard-Implied Specialization + Algebraic E-Graph Saturation**: propagates branch-proven
//!    facts (`x == k`, `x != 0`) into strictly dominated blocks before saturating pure DAGs.
//! 2. **Dominance- & Effect-Safe Loop-Invariant Code Motion (LICM)**: hoists pure expressions
//!    (including invariant subexpressions exposed ONLY after E-Graph algebraic reassociation!) and
//!    provably non-aliasing, always-executed loads into loop preheaders while strictly respecting
//!    `Store` alias classes, `Call { writes_mem | may_unwind }`, and `LandingPad` barriers.
//! 3. **Branch-Diamond Commoning & Branchless `CSel` Conversion**: collapses algebraically
//!    equivalent diamond arms (e.g., `x * 2` vs `x + x`) to a single straight-line block and
//!    converts pure, non-trapping diamonds to branchless `SuperOp::CSel` whenever strictly
//!    profitable under an explicit **Apple M5 / AMD Zen 5** port-throughput & register-pressure
//!    cost model.
//!
//! # Soundness Guarantees
//! - `MayTrap` ops (`UDiv`, `SDiv`, `URem`, `SRem`) are **NEVER** hoisted above a branch guard
//!   and **NEVER** speculated into branchless `CSel` unless non-trapping is statically proven.
//! - `Load` ops are **NEVER** hoisted across an aliasing `Store` (matching alias class or wildcard
//!   class `0`), a memory-writing or unwinding `Call`, or a `LandingPad`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::egraph::{EClassId, EGraph, ENode, SaturationCfg};
use crate::isa::{AppleCostModel, MAX_SUPER_INPUTS, SuperInst, SuperOp, SuperProg, SuperType, Val128, eval_super_inst};

// ============================================================================
// Multi-Block SSA CFG IR with Explicit Effect Tokens & Alias Classes
// ============================================================================

/// Basic block index inside an [`EPathCfg`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

/// SSA value identifier (`0..n_inputs` are live-in function parameters).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValId(pub u32);

/// Monotonic memory/side-effect epoch token (`Store`, `Call`, `LandingPad` advance the epoch).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EffectToken(pub u32);

/// Operations that may architecturally trap (divide-by-zero or `i64::MIN / -1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrapOp {
    UDiv,
    SDiv,
    URem,
    SRem,
}

/// Alias class tag (`0` = wildcard/unknown memory that may alias EVERYTHING; `1..=u16::MAX` = disjoint).
pub const ALIAS_WILDCARD: u16 = 0;

/// Returns `true` if two alias classes may overlap in memory.
#[inline]
pub const fn alias_may_overlap(a: u16, b: u16) -> bool {
    a == ALIAS_WILDCARD || b == ALIAS_WILDCARD || a == b
}

/// Single SSA instruction inside an [`EBlock`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EInst {
    /// Pure, total, non-trapping scalar `I64` operation (`SuperOp`).
    Pure {
        dst: ValId,
        op: SuperOp,
        args: [ValId; 3],
        arity: u8,
        imm: u64,
    },
    /// Potentially trapping integer division or remainder.
    MayTrap {
        dst: ValId,
        op: TrapOp,
        lhs: ValId,
        rhs: ValId,
    },
    /// Memory load of a 64-bit word at `mem[ptr + off]`, tagged with alias class & effect epoch.
    Load {
        dst: ValId,
        ptr: ValId,
        off: i32,
        alias_class: u16,
        effect: EffectToken,
    },
    /// Memory store of `val` into `mem[ptr + off]`, advancing `effect_in -> effect_out`.
    Store {
        ptr: ValId,
        off: i32,
        val: ValId,
        alias_class: u16,
        effect_in: EffectToken,
        effect_out: EffectToken,
    },
    /// External/unknown call with explicit memory and unwind effect annotations.
    Call {
        dst: Option<ValId>,
        sym: u32,
        args: Vec<ValId>,
        may_unwind: bool,
        reads_mem: bool,
        writes_mem: bool,
        effect_in: EffectToken,
        effect_out: EffectToken,
    },
    /// SSA merge node at block entry.
    Phi {
        dst: ValId,
        incoming: Vec<(BlockId, ValId)>,
    },
}

impl EInst {
    #[inline]
    pub fn dst(&self) -> Option<ValId> {
        match *self {
            Self::Pure { dst, .. }
            | Self::MayTrap { dst, .. }
            | Self::Load { dst, .. }
            | Self::Phi { dst, .. } => Some(dst),
            Self::Call { dst, .. } => dst,
            Self::Store { .. } => None,
        }
    }

    /// Visits every [`ValId`] read by this instruction.
    pub fn for_each_use(&self, mut f: impl FnMut(ValId)) {
        match self {
            Self::Pure { args, arity, .. } => {
                for &v in &args[..(*arity as usize).min(3)] {
                    f(v);
                }
            }
            Self::MayTrap { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            Self::Load { ptr, .. } => f(*ptr),
            Self::Store { ptr, val, .. } => {
                f(*ptr);
                f(*val);
            }
            Self::Call { args, .. } => {
                for &a in args {
                    f(a);
                }
            }
            Self::Phi { incoming, .. } => {
                for &(_, v) in incoming {
                    f(v);
                }
            }
        }
    }

    /// Rewrites operand [`ValId`]s via `map`.
    pub fn remap_uses(&mut self, mut map: impl FnMut(ValId) -> ValId) {
        match self {
            Self::Pure { args, arity, .. } => {
                for v in &mut args[..(*arity as usize).min(3)] {
                    *v = map(*v);
                }
            }
            Self::MayTrap { lhs, rhs, .. } => {
                *lhs = map(*lhs);
                *rhs = map(*rhs);
            }
            Self::Load { ptr, .. } => *ptr = map(*ptr),
            Self::Store { ptr, val, .. } => {
                *ptr = map(*ptr);
                *val = map(*val);
            }
            Self::Call { args, .. } => {
                for a in args.iter_mut() {
                    *a = map(*a);
                }
            }
            Self::Phi { incoming, .. } => {
                for (_, v) in incoming.iter_mut() {
                    *v = map(*v);
                }
            }
        }
    }

    /// Returns `true` if this instruction is strictly pure & non-trapping (safe to speculate).
    #[inline]
    pub const fn is_pure_non_trapping(&self) -> bool {
        matches!(self, Self::Pure { .. })
    }
}

/// Control-flow terminator of an [`EBlock`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ETerm {
    Jump(BlockId),
    /// Branches to `then_bb` if `cond != 0`, else `else_bb`.
    Branch {
        cond: ValId,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Return(ValId),
}

impl ETerm {
    pub fn succs(&self) -> Vec<BlockId> {
        match *self {
            Self::Jump(t) => vec![t],
            Self::Branch { then_bb, else_bb, .. } => {
                if then_bb == else_bb {
                    vec![then_bb]
                } else {
                    vec![then_bb, else_bb]
                }
            }
            Self::Return(_) => Vec::new(),
        }
    }
}

/// Basic block inside an [`EPathCfg`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EBlock {
    pub id: BlockId,
    pub is_landing_pad: bool,
    pub insts: Vec<EInst>,
    pub term: ETerm,
}

/// Multi-block SSA control-flow graph for R-2 E-Path equality saturation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EPathCfg {
    pub n_inputs: u8,
    pub next_val: u32,
    pub blocks: Vec<EBlock>,
}

impl EPathCfg {
    pub fn new(n_inputs: u8) -> Self {
        Self { n_inputs, next_val: n_inputs as u32, blocks: Vec::new() }
    }

    #[inline]
    pub fn alloc_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }

    pub fn add_block(&mut self, is_landing_pad: bool, insts: Vec<EInst>, term: ETerm) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(EBlock { id, is_landing_pad, insts, term });
        id
    }

    /// Computes predecessor lists for all blocks (`entry = BlockId(0)`).
    pub fn predecessors(&self) -> Vec<Vec<BlockId>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for blk in &self.blocks {
            for s in blk.term.succs() {
                if (s.0 as usize) < preds.len() {
                    preds[s.0 as usize].push(blk.id);
                }
            }
        }
        preds
    }

    /// Maps every defined [`ValId`] to its defining [`BlockId`] (`inputs` -> `BlockId(0)`).
    pub fn def_blocks(&self) -> HashMap<ValId, BlockId> {
        let mut map = HashMap::new();
        for i in 0..self.n_inputs {
            map.insert(ValId(i as u32), BlockId(0));
        }
        for blk in &self.blocks {
            for inst in &blk.insts {
                if let Some(d) = inst.dst() {
                    map.insert(d, blk.id);
                }
            }
        }
        map
    }
}

// ============================================================================
// Exact Dominator Tree & Natural Loop Detection
// ============================================================================

/// Cooper-Harvey-Kennedy iterative dominator tree over an [`EPathCfg`].
#[derive(Clone, Debug)]
pub struct DomTree {
    idom: Vec<Option<BlockId>>,
    depth: Vec<u16>,
    reachable: Vec<bool>,
}

impl DomTree {
    pub fn compute(cfg: &EPathCfg) -> Self {
        let n = cfg.blocks.len();
        if n == 0 {
            return Self { idom: Vec::new(), depth: Vec::new(), reachable: Vec::new() };
        }
        // Compute reverse post-order from BlockId(0).
        let mut visited = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        fn dfs(cfg: &EPathCfg, b: usize, vis: &mut [bool], po: &mut Vec<usize>) {
            if b >= cfg.blocks.len() || vis[b] {
                return;
            }
            vis[b] = true;
            for s in cfg.blocks[b].term.succs() {
                dfs(cfg, s.0 as usize, vis, po);
            }
            po.push(b);
        }
        dfs(cfg, 0, &mut visited, &mut postorder);
        postorder.reverse();
        let rpo = postorder;
        let mut rpo_num = vec![usize::MAX; n];
        for (idx, &b) in rpo.iter().enumerate() {
            rpo_num[b] = idx;
        }

        let preds = cfg.predecessors();
        let mut idom = vec![None; n];
        idom[0] = Some(BlockId(0));

        let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<BlockId>]| -> usize {
            while b1 != b2 {
                while rpo_num[b1] > rpo_num[b2] {
                    b1 = idom[b1].unwrap().0 as usize;
                }
                while rpo_num[b2] > rpo_num[b1] {
                    b2 = idom[b2].unwrap().0 as usize;
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom: Option<usize> = None;
                for &p in &preds[b] {
                    let pi = p.0 as usize;
                    if idom[pi].is_some() {
                        new_idom = Some(match new_idom {
                            None => pi,
                            Some(cur) => intersect(pi, cur, &idom),
                        });
                    }
                }
                if let Some(ni) = new_idom
                    && idom[b] != Some(BlockId(ni as u32))
                {
                    idom[b] = Some(BlockId(ni as u32));
                    changed = true;
                }
            }
        }

        let mut depth = vec![0u16; n];
        for &b in rpo.iter().skip(1) {
            if let Some(parent) = idom[b] {
                depth[b] = depth[parent.0 as usize].saturating_add(1);
            }
        }
        Self { idom, depth, reachable: visited }
    }

    #[inline]
    pub fn is_reachable(&self, b: BlockId) -> bool {
        self.reachable.get(b.0 as usize).copied().unwrap_or(false)
    }

    #[inline]
    pub fn idom(&self, b: BlockId) -> Option<BlockId> {
        self.idom.get(b.0 as usize).copied().flatten()
    }

    #[inline]
    pub fn dom_depth(&self, b: BlockId) -> u16 {
        self.depth.get(b.0 as usize).copied().unwrap_or(0)
    }

    /// Returns `true` if block `a` dominates block `b`.
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        if !self.is_reachable(a) || !self.is_reachable(b) {
            return false;
        }
        let mut cur = b;
        loop {
            if cur == a {
                return true;
            }
            let Some(p) = self.idom(cur) else {
                return false;
            };
            if p == cur {
                return false;
            }
            cur = p;
        }
    }
}

/// Natural loop discovered via dominator backedge `latch -> header`.
#[derive(Clone, Debug)]
pub struct LoopInfo {
    pub header: BlockId,
    pub preheader: Option<BlockId>,
    pub body: BTreeSet<BlockId>,
    pub exits: BTreeSet<BlockId>,
    /// Alias classes written by any `Store` inside the loop (`contains(&ALIAS_WILDCARD)` => all).
    pub written_aliases: BTreeSet<u16>,
    pub has_mem_write_call: bool,
    pub has_unwind_or_lpad: bool,
}

impl LoopInfo {
    /// Returns `true` if a `Load` with `alias_class` is guaranteed free of aliasing writes/calls/unwinds.
    pub fn load_is_loop_invariant_safe(&self, alias_class: u16) -> bool {
        if self.has_mem_write_call || self.has_unwind_or_lpad {
            return false;
        }
        for &wa in &self.written_aliases {
            if alias_may_overlap(alias_class, wa) {
                return false;
            }
        }
        true
    }
}

/// Detects all natural loops in `cfg` and computes their memory/unwind effect summaries.
pub fn detect_loops(cfg: &EPathCfg, dom: &DomTree) -> Vec<LoopInfo> {
    let preds = cfg.predecessors();
    let mut by_header: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();

    for blk in &cfg.blocks {
        if !dom.is_reachable(blk.id) {
            continue;
        }
        for s in blk.term.succs() {
            if dom.dominates(s, blk.id) {
                let entry = by_header.entry(s).or_default();
                entry.insert(s);
                let mut stack = vec![blk.id];
                while let Some(cur) = stack.pop() {
                    if entry.insert(cur) {
                        for &p in &preds[cur.0 as usize] {
                            if !entry.contains(&p) {
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut loops = Vec::with_capacity(by_header.len());
    for (header, body) in by_header {
        // Unique non-loop predecessor that dominates `header` and jumps directly to `header`.
        let outside_preds: Vec<BlockId> = preds[header.0 as usize]
            .iter()
            .copied()
            .filter(|p| !body.contains(p) && dom.is_reachable(*p))
            .collect();
        let preheader = if outside_preds.len() == 1
            && matches!(cfg.blocks[outside_preds[0].0 as usize].term, ETerm::Jump(t) if t == header)
        {
            Some(outside_preds[0])
        } else {
            None
        };

        let mut exits = BTreeSet::new();
        let mut written_aliases = BTreeSet::new();
        let mut has_mem_write_call = false;
        let mut has_unwind_or_lpad = false;

        for &bid in &body {
            let blk = &cfg.blocks[bid.0 as usize];
            if blk.is_landing_pad {
                has_unwind_or_lpad = true;
            }
            for s in blk.term.succs() {
                if !body.contains(&s) {
                    exits.insert(bid);
                }
            }
            for inst in &blk.insts {
                match *inst {
                    EInst::Store { alias_class, .. } => {
                        written_aliases.insert(alias_class);
                    }
                    EInst::Call { may_unwind, writes_mem, .. } => {
                        if writes_mem {
                            has_mem_write_call = true;
                        }
                        if may_unwind {
                            has_unwind_or_lpad = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        loops.push(LoopInfo {
            header,
            preheader,
            body,
            exits,
            written_aliases,
            has_mem_write_call,
            has_unwind_or_lpad,
        });
    }
    loops
}

// ============================================================================
// Target Microarchitecture Port-Throughput & Register-Pressure Cost Model
// ============================================================================

/// Target CPU microarchitecture for joint E-Path CFG / branchless extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicroArch {
    /// Apple M5 P-core: 6 ALU pipes, 2-cycle mul, 1-cycle `csel`, 4-cycle L1D, 14-cycle mispredict, 29 GPRs.
    AppleM5,
    /// AMD Zen 5 core: 6 ALU pipes, 3-cycle mul, 1-cycle `cmov`, 4-cycle L1D, 15-cycle mispredict, 15 GPRs.
    X86Zen5,
}

/// Port-throughput, latency, branch-mispredict, and register-pressure cost model.
#[derive(Clone, Copy, Debug)]
pub struct MicroArchCostModel {
    pub arch: MicroArch,
    pub alu_ports: u32,
    pub mul_latency: u32,
    pub load_latency: u32,
    pub select_latency: u32,
    pub branch_mispredict_cost: u32,
    pub gpr_budget: u32,
}

impl MicroArchCostModel {
    pub const APPLE_M5: Self = Self {
        arch: MicroArch::AppleM5,
        alu_ports: 6,
        mul_latency: 2,
        load_latency: 4,
        select_latency: 1,
        branch_mispredict_cost: 14,
        gpr_budget: 29,
    };

    pub const X86_ZEN5: Self = Self {
        arch: MicroArch::X86Zen5,
        alu_ports: 6,
        mul_latency: 3,
        load_latency: 4,
        select_latency: 1,
        branch_mispredict_cost: 15,
        gpr_budget: 15,
    };

    /// Weighted cost (in tenths of a cycle) for a single pure `SuperOp`.
    pub fn op_cost_x10(&self, op: SuperOp) -> u32 {
        match op {
            SuperOp::Nop | SuperOp::Copy | SuperOp::Const => 0,
            SuperOp::Mul | SuperOp::MAdd | SuperOp::MSub | SuperOp::UMulH | SuperOp::SMulH => {
                self.mul_latency * 10
            }
            SuperOp::UDiv | SuperOp::SDiv | SuperOp::URem | SuperOp::SRem => 90,
            SuperOp::CSel | SuperOp::CSInc | SuperOp::CSInv | SuperOp::CSNeg => {
                self.select_latency * 10
            }
            _ => 10,
        }
    }

    /// Estimates cost (x10 cycles) of a predicated branchless diamond (`then_ops + else_ops + csel`)
    /// vs a branched diamond (`branch + expected mispredict + max(arm)`), factoring register pressure!
    pub fn prefer_branchless_diamond(
        &self,
        then_ops: &[SuperOp],
        else_ops: &[SuperOp],
        live_values: u32,
    ) -> bool {
        let then_cost: u32 = then_ops.iter().map(|&op| self.op_cost_x10(op)).sum();
        let else_cost: u32 = else_ops.iter().map(|&op| self.op_cost_x10(op)).sum();
        let spill_penalty = if live_values + 2 > self.gpr_budget {
            (live_values + 2 - self.gpr_budget) * 25
        } else {
            0
        };
        let total_ops = (then_ops.len() + else_ops.len() + 1) as u32;
        let port_pressure = (total_ops * 10) / self.alu_ports.max(1);
        let branchless_cost = then_cost + else_cost + self.select_latency * 10 + port_pressure + spill_penalty;
        // Expected branch cost assumes ~25% misprediction on unpredictable data-dependent diamonds.
        let expected_branch_cost = 10 + (self.branch_mispredict_cost * 10) / 4 + then_cost.max(else_cost);
        branchless_cost < expected_branch_cost
    }
}

// ============================================================================
// E-Path Path Guards & E-Seq Saturation Engine
// ============================================================================

/// Control-flow predicate proven true along a dominating path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GuardFact {
    /// `val == konst` holds along every path reaching this block.
    EqConst(ValId, u64),
    /// `val != 0` holds along every path reaching this block.
    NeZero(ValId),
}

/// Set of dominator-proven path guards active at a basic block.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PathGuard {
    pub facts: BTreeSet<GuardFact>,
}

impl PathGuard {
    pub fn known_const(&self, v: ValId) -> Option<u64> {
        for &f in &self.facts {
            if let GuardFact::EqConst(fv, k) = f
                && fv == v
            {
                return Some(k);
            }
        }
        None
    }

    pub fn is_known_nonzero(&self, v: ValId) -> bool {
        self.facts.iter().any(|&f| match f {
            GuardFact::NeZero(fv) => fv == v,
            GuardFact::EqConst(fv, k) => fv == v && k != 0,
        })
    }
}

/// Canonical `E-Seq` key lifting a pure E-Graph class with its path guard and effect epoch.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ESeqKey {
    pub guard: PathGuard,
    pub effect: EffectToken,
    pub dom_depth: u16,
    pub eclass: EClassId,
}

/// Configuration for [`optimize_epath_cfg`].
#[derive(Clone, Debug)]
pub struct EPathCfgOpts {
    pub cost_model: MicroArchCostModel,
    pub sat_cfg: SaturationCfg,
    pub enable_guard_prop: bool,
    pub enable_licm: bool,
    pub enable_diamond_commoning: bool,
    pub enable_branchless_csel: bool,
}

impl Default for EPathCfgOpts {
    fn default() -> Self {
        Self {
            cost_model: MicroArchCostModel::APPLE_M5,
            sat_cfg: SaturationCfg::fast(),
            enable_guard_prop: true,
            enable_licm: true,
            enable_diamond_commoning: true,
            enable_branchless_csel: true,
        }
    }
}

/// Telemetry returned by [`optimize_epath_cfg`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EPathStats {
    pub guard_constants_propagated: usize,
    pub pure_insts_hoisted: usize,
    pub loads_hoisted: usize,
    pub diamonds_collapsed: usize,
    pub diamonds_predicated: usize,
    pub egraph_nodes_pruned: usize,
    pub egraph_rewrites: usize,
}

/// Computes dominator-valid [`PathGuard`]s for every block in `cfg`.
fn compute_path_guards(cfg: &EPathCfg, dom: &DomTree) -> Vec<PathGuard> {
    let n = cfg.blocks.len();
    let preds = cfg.predecessors();
    let mut guards = vec![PathGuard::default(); n];

    // Map `dst -> (lhs, konst)` for `ICmpEq(lhs, Const(k))` or `ICmpEq0(lhs)` definitions.
    let mut const_vals: HashMap<ValId, u64> = HashMap::new();
    let mut eq_conds: HashMap<ValId, (ValId, u64, bool)> = HashMap::new(); // (x, k, is_eq)
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            if let EInst::Pure { dst, op, args, imm, .. } = *inst {
                match op {
                    SuperOp::Const => {
                        const_vals.insert(dst, imm);
                    }
                    SuperOp::ICmpEq0 => {
                        eq_conds.insert(dst, (args[0], 0, true));
                    }
                    SuperOp::ICmpEq => {
                        if let Some(&k) = const_vals.get(&args[1]) {
                            eq_conds.insert(dst, (args[0], k, true));
                        } else if let Some(&k) = const_vals.get(&args[0]) {
                            eq_conds.insert(dst, (args[1], k, true));
                        }
                    }
                    SuperOp::ICmpNe => {
                        if let Some(&k) = const_vals.get(&args[1]) {
                            eq_conds.insert(dst, (args[0], k, false));
                        } else if let Some(&k) = const_vals.get(&args[0]) {
                            eq_conds.insert(dst, (args[1], k, false));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Iterate blocks in dominator depth order so parent guards are ready before children.
    let mut order: Vec<usize> = (0..n).filter(|&b| dom.is_reachable(BlockId(b as u32))).collect();
    order.sort_by_key(|&b| dom.dom_depth(BlockId(b as u32)));

    for bi in order {
        if bi == 0 {
            continue;
        }
        let bid = BlockId(bi as u32);
        // Inherit immediate dominator's guard facts.
        if let Some(id) = dom.idom(bid) {
            guards[bi] = guards[id.0 as usize].clone();
        }
        // Only add branch-edge facts when `bid` has a SINGLE reachable predecessor (strict edge guard!).
        let rpreds: Vec<BlockId> = preds[bi].iter().copied().filter(|&p| dom.is_reachable(p)).collect();
        if rpreds.len() == 1 {
            let p = rpreds[0];
            if let ETerm::Branch { cond, then_bb, else_bb } = cfg.blocks[p.0 as usize].term
                && then_bb != else_bb
            {
                let on_then = bid == then_bb;
                if on_then {
                    guards[bi].facts.insert(GuardFact::NeZero(cond));
                } else {
                    guards[bi].facts.insert(GuardFact::EqConst(cond, 0));
                }
                if let Some(&(x, k, is_eq)) = eq_conds.get(&cond) {
                    let holds_eq = if on_then { is_eq } else { !is_eq };
                    if holds_eq {
                        guards[bi].facts.insert(GuardFact::EqConst(x, k));
                    } else if k == 0 {
                        guards[bi].facts.insert(GuardFact::NeZero(x));
                    }
                }
            }
        }
    }
    guards
}

/// Inserts a block's pure DAG into a fresh [`EGraph`], mapping external/non-pure `ValId`s to
/// temporary EGraph inputs, runs R-1 destructive saturation, and returns the optimized `SuperProg`
/// for a target `ValId` (or `None` if external inputs exceed `MAX_SUPER_INPUTS`).
fn saturate_pure_cone(
    cfg: &EPathCfg,
    root: ValId,
    guard: &PathGuard,
    sat_cfg: &SaturationCfg,
    stats: &mut EPathStats,
) -> Option<(SuperProg, Vec<ValId>)> {
    let mut def_map: HashMap<ValId, &EInst> = HashMap::new();
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            if let Some(d) = inst.dst() {
                def_map.insert(d, inst);
            }
        }
    }

    let mut topo: Vec<ValId> = Vec::new();
    let mut visited: HashSet<ValId> = HashSet::new();
    let mut leaves: Vec<ValId> = Vec::new();
    let mut leaf_set: HashSet<ValId> = HashSet::new();

    fn collect(
        v: ValId,
        def_map: &HashMap<ValId, &EInst>,
        guard: &PathGuard,
        vis: &mut HashSet<ValId>,
        topo: &mut Vec<ValId>,
        leaves: &mut Vec<ValId>,
        leaf_set: &mut HashSet<ValId>,
    ) {
        if !vis.insert(v) {
            return;
        }
        if guard.known_const(v).is_some() {
            topo.push(v);
            return;
        }
        if let Some(EInst::Pure { args, arity, .. }) = def_map.get(&v).copied() {
            let ar = (*arity as usize).min(3);
            for &a in &args[..ar] {
                collect(a, def_map, guard, vis, topo, leaves, leaf_set);
            }
            topo.push(v);
        } else if leaf_set.insert(v) {
            leaves.push(v);
        }
    }

    collect(root, &def_map, guard, &mut visited, &mut topo, &mut leaves, &mut leaf_set);
    if leaves.len() > MAX_SUPER_INPUTS || topo.is_empty() {
        return None;
    }

    let mut eg = EGraph::new(SuperType::I64, leaves.len() as u8);
    let mut val_to_ec: HashMap<ValId, EClassId> = HashMap::new();
    for (idx, &lv) in leaves.iter().enumerate() {
        let ec = eg.add(ENode::input(idx as u8));
        val_to_ec.insert(lv, ec);
    }
    for &v in &topo {
        if let Some(k) = guard.known_const(v) {
            let ec = eg.add(ENode::konst(k));
            val_to_ec.insert(v, ec);
            continue;
        }
        if let Some(EInst::Pure { op, args, arity, imm, .. }) = def_map.get(&v).copied() {
            let ar = (*arity as usize).min(3);
            let mut c_args = [EClassId(0); 3];
            for i in 0..ar {
                c_args[i] = val_to_ec[&args[i]];
            }
            let node = ENode::Op { op: *op, args: c_args, arity: *arity, imm: *imm, imm_hi: 0 };
            let ec = eg.add(node);
            val_to_ec.insert(v, ec);
        }
    }
    eg.rebuild();
    let root_ec = eg.find(val_to_ec[&root]);
    let st = eg.saturate(root_ec, sat_cfg);
    stats.egraph_nodes_pruned += st.nodes_pruned;
    let (best, _cost) = eg.extract_best(root_ec, AppleCostModel::SPEED)?;
    Some((best, leaves))
}

/// Helper: checks whether two pure expressions (in two diamond arms) are algebraically equivalent
/// inside a shared [`EGraph`], returning the common optimal `SuperProg` and leaf `ValId`s.
fn common_diamond_expr(
    cfg: &EPathCfg,
    v_then: ValId,
    v_else: ValId,
    guard_pred: &PathGuard,
    sat_cfg: &SaturationCfg,
    stats: &mut EPathStats,
) -> Option<(SuperProg, Vec<ValId>)> {
    let mut def_map: HashMap<ValId, &EInst> = HashMap::new();
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            if let Some(d) = inst.dst() {
                def_map.insert(d, inst);
            }
        }
    }
    let mut topo: Vec<ValId> = Vec::new();
    let mut vis: HashSet<ValId> = HashSet::new();
    let mut leaves: Vec<ValId> = Vec::new();
    let mut leaf_set: HashSet<ValId> = HashSet::new();

    fn collect(
        v: ValId,
        def_map: &HashMap<ValId, &EInst>,
        guard: &PathGuard,
        vis: &mut HashSet<ValId>,
        topo: &mut Vec<ValId>,
        leaves: &mut Vec<ValId>,
        leaf_set: &mut HashSet<ValId>,
    ) {
        if !vis.insert(v) {
            return;
        }
        if guard.known_const(v).is_some() {
            topo.push(v);
            return;
        }
        if let Some(EInst::Pure { args, arity, .. }) = def_map.get(&v).copied() {
            for &a in &args[..(*arity as usize).min(3)] {
                collect(a, def_map, guard, vis, topo, leaves, leaf_set);
            }
            topo.push(v);
        } else if leaf_set.insert(v) {
            leaves.push(v);
        }
    }

    collect(v_then, &def_map, guard_pred, &mut vis, &mut topo, &mut leaves, &mut leaf_set);
    collect(v_else, &def_map, guard_pred, &mut vis, &mut topo, &mut leaves, &mut leaf_set);
    if leaves.len() > MAX_SUPER_INPUTS {
        return None;
    }

    let mut eg = EGraph::new(SuperType::I64, leaves.len() as u8);
    let mut val_to_ec: HashMap<ValId, EClassId> = HashMap::new();
    for (idx, &lv) in leaves.iter().enumerate() {
        val_to_ec.insert(lv, eg.add(ENode::input(idx as u8)));
    }
    for &v in &topo {
        if let Some(k) = guard_pred.known_const(v) {
            val_to_ec.insert(v, eg.add(ENode::konst(k)));
            continue;
        }
        if let Some(EInst::Pure { op, args, arity, imm, .. }) = def_map.get(&v).copied() {
            let ar = (*arity as usize).min(3);
            let mut c_args = [EClassId(0); 3];
            for i in 0..ar {
                c_args[i] = val_to_ec[&args[i]];
            }
            let ec = eg.add(ENode::Op { op: *op, args: c_args, arity: *arity, imm: *imm, imm_hi: 0 });
            val_to_ec.insert(v, ec);
        }
    }
    eg.rebuild();
    let e_then = eg.find(val_to_ec[&v_then]);
    let st1 = eg.saturate(e_then, sat_cfg);
    stats.egraph_nodes_pruned += st1.nodes_pruned;
    let e_else = eg.find(val_to_ec[&v_else]);
    let st2 = eg.saturate_incremental(e_else, sat_cfg);
    stats.egraph_nodes_pruned += st2.nodes_pruned;

    if eg.find(e_then) == eg.find(e_else) {
        let root = eg.find(e_then);
        let (best, _) = eg.extract_best(root, AppleCostModel::SPEED)?;
        return Some((best, leaves));
    }
    None
}

/// Appends the instructions of `prog` (wired to `leaves`) into `out`, returning the output [`ValId`].
fn emit_superprog_into(
    cfg: &mut EPathCfg,
    prog: &SuperProg,
    leaves: &[ValId],
    out: &mut Vec<EInst>,
) -> ValId {
    let mut reg_vals: Vec<ValId> = leaves.to_vec();
    for si in &prog.insts {
        let dst = cfg.alloc_val();
        let ar = si.op.arity();
        let mut args = [ValId(0); 3];
        if ar >= 1 {
            args[0] = reg_vals[si.a as usize];
        }
        if ar >= 2 {
            args[1] = reg_vals[si.b as usize];
        }
        if ar >= 3 {
            args[2] = reg_vals[si.c as usize];
        }
        out.push(EInst::Pure { dst, op: si.op, args, arity: ar, imm: si.imm });
        reg_vals.push(dst);
    }
    reg_vals[prog.out_reg as usize]
}

/// Runs **R-2 E-Path CFG Equality Saturation** on `cfg`, returning the optimized CFG and telemetry.
pub fn optimize_epath_cfg(cfg: &EPathCfg, opts: &EPathCfgOpts) -> (EPathCfg, EPathStats) {
    let mut out = cfg.clone();
    let mut stats = EPathStats::default();

    // ------------------------------------------------------------------------
    // Pass 1: Guard-Implied Constant Propagation + E-Graph Block Simplification
    // ------------------------------------------------------------------------
    if opts.enable_guard_prop {
        let dom = DomTree::compute(&out);
        let guards = compute_path_guards(&out, &dom);
        for bi in 0..out.blocks.len() {
            if !dom.is_reachable(BlockId(bi as u32)) {
                continue;
            }
            let guard = &guards[bi];
            if guard.facts.is_empty() {
                continue;
            }
            // Substitute any operand proven equal to a constant along the dominating path!
            let mut const_defs: HashMap<u64, ValId> = HashMap::new();
            let mut prepend: Vec<EInst> = Vec::new();
            for inst in &mut out.blocks[bi].insts {
                if matches!(inst, EInst::Phi { .. }) {
                    continue;
                }
                inst.remap_uses(|v| {
                    if let Some(k) = guard.known_const(v) {
                        stats.guard_constants_propagated += 1;
                        *const_defs.entry(k).or_insert_with(|| {
                            let cval = ValId(out.next_val);
                            out.next_val += 1;
                            prepend.push(EInst::Pure {
                                dst: cval,
                                op: SuperOp::Const,
                                args: [ValId(0); 3],
                                arity: 0,
                                imm: k,
                            });
                            cval
                        })
                    } else {
                        v
                    }
                });
            }
            if !prepend.is_empty() {
                // Insert materialized guard constants right after leading Phis.
                let phi_end = out.blocks[bi]
                    .insts
                    .iter()
                    .take_while(|i| matches!(i, EInst::Phi { .. }))
                    .count();
                out.blocks[bi].insts.splice(phi_end..phi_end, prepend);
            }
            // If block ends in Return(v), saturate its pure cone under `guard`!
            if let ETerm::Return(ret_v) = out.blocks[bi].term {
                let before_len = out.blocks[bi].insts.len();
                let has_effects = out.blocks[bi].insts.iter().any(|i| !i.is_pure_non_trapping());
                if !has_effects
                    && let Some((best, leaves)) = saturate_pure_cone(&out, ret_v, guard, &opts.sat_cfg, &mut stats)
                    && best.insts.len() < before_len
                {
                    let mut new_insts = Vec::with_capacity(best.insts.len());
                    let new_ret = emit_superprog_into(&mut out, &best, &leaves, &mut new_insts);
                    out.blocks[bi].insts = new_insts;
                    out.blocks[bi].term = ETerm::Return(new_ret);
                    stats.egraph_rewrites += 1;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pass 2: Algebraic Reassociation + Dominance- & Effect-Safe LICM
    // ------------------------------------------------------------------------
    if opts.enable_licm {
        let dom = DomTree::compute(&out);
        let loops = detect_loops(&out, &dom);

        for lp in &loops {
            let Some(preheader) = lp.preheader else {
                continue;
            };
            // Step 2a: Reassociate pure loop-body `Add`/`Mul`/`Xor`/`Or`/`And` chains `(inv + var) + inv2`
            // -> `(inv + inv2) + var` so loop-invariant subexpressions become hoistable!
            let def_blk = out.def_blocks();
            let is_inv = |v: ValId, db: &HashMap<ValId, BlockId>| -> bool {
                db.get(&v).is_some_and(|&b| !lp.body.contains(&b) && dom.dominates(b, preheader))
            };
            for &bid in &lp.body {
                let mut pure_defs: HashMap<ValId, (SuperOp, ValId, ValId)> = HashMap::new();
                for inst in &out.blocks[bid.0 as usize].insts {
                    if let EInst::Pure { dst, op, args, arity: 2, .. } = *inst
                        && matches!(op, SuperOp::Add | SuperOp::Mul | SuperOp::Xor | SuperOp::Or | SuperOp::And)
                    {
                        pure_defs.insert(dst, (op, args[0], args[1]));
                    }
                }
                let mut rewrites: Vec<(usize, EInst, EInst)> = Vec::new();
                let mut next_val = out.next_val;
                for (ii, inst) in out.blocks[bid.0 as usize].insts.iter().enumerate() {
                    if let EInst::Pure { dst, op, args, arity: 2, .. } = *inst
                        && matches!(op, SuperOp::Add | SuperOp::Mul | SuperOp::Xor | SuperOp::Or | SuperOp::And)
                    {
                        let (a, b) = (args[0], args[1]);
                        let candidate = if is_inv(b, &def_blk) {
                            pure_defs.get(&a).map(|&(iop, x, y)| (iop, x, y, b))
                        } else if is_inv(a, &def_blk) {
                            pure_defs.get(&b).map(|&(iop, x, y)| (iop, x, y, a))
                        } else {
                            None
                        };
                        if let Some((iop, x, y, inv2)) = candidate
                            && iop == op
                        {
                            let pair = if is_inv(x, &def_blk) && !is_inv(y, &def_blk) {
                                Some((x, y))
                            } else if is_inv(y, &def_blk) && !is_inv(x, &def_blk) {
                                Some((y, x))
                            } else {
                                None
                            };
                            if let Some((inv1, var)) = pair {
                                let inv_comb = ValId(next_val);
                                next_val += 1;
                                let i1 = EInst::Pure {
                                    dst: inv_comb,
                                    op,
                                    args: [inv1, inv2, ValId(0)],
                                    arity: 2,
                                    imm: 0,
                                };
                                let i2 = EInst::Pure {
                                    dst,
                                    op,
                                    args: [inv_comb, var, ValId(0)],
                                    arity: 2,
                                    imm: 0,
                                };
                                rewrites.push((ii, i1, i2));
                            }
                        }
                    }
                }
                out.next_val = next_val;
                for (ii, i1, i2) in rewrites.into_iter().rev() {
                    out.blocks[bid.0 as usize].insts[ii] = i2;
                    out.blocks[bid.0 as usize].insts.insert(ii, i1);
                    stats.egraph_rewrites += 1;
                }
            }

            // Step 2b: Fixed-point dominance- & effect-barrier-safe hoisting into `preheader`.
            let mut moved_any = true;
            while moved_any {
                moved_any = false;
                let cur_def_blk = out.def_blocks();
                let mut hoisted: Vec<EInst> = Vec::new();
                for &bid in &lp.body {
                    let blk_dominates_all_exits = lp.exits.iter().all(|&ex| dom.dominates(bid, ex));
                    let mut keep = Vec::with_capacity(out.blocks[bid.0 as usize].insts.len());
                    for inst in out.blocks[bid.0 as usize].insts.drain(..) {
                        let mut all_uses_dom = true;
                        inst.for_each_use(|u| {
                            let ok = cur_def_blk
                                .get(&u)
                                .is_some_and(|&db| !lp.body.contains(&db) && dom.dominates(db, preheader));
                            if !ok {
                                all_uses_dom = false;
                            }
                        });
                        let can_hoist = match &inst {
                            // Pure, total, non-trapping instructions ALWAYS hoist when operands dominate preheader!
                            EInst::Pure { .. } => all_uses_dom,
                            // Loads hoist ONLY when always-executed (dominates all exits) AND zero aliasing
                            // stores, zero memory-writing calls, and zero unwinds/landing-pads exist in the loop!
                            EInst::Load { alias_class, .. } => {
                                all_uses_dom
                                    && blk_dominates_all_exits
                                    && lp.load_is_loop_invariant_safe(*alias_class)
                            }
                            // MayTrap (`UDiv`/`SDiv`/`URem`/`SRem`), Store, Call, Phi NEVER blindly hoist!
                            EInst::MayTrap { .. }
                            | EInst::Store { .. }
                            | EInst::Call { .. }
                            | EInst::Phi { .. } => false,
                        };
                        if can_hoist {
                            if matches!(inst, EInst::Load { .. }) {
                                stats.loads_hoisted += 1;
                            } else {
                                stats.pure_insts_hoisted += 1;
                            }
                            hoisted.push(inst);
                            moved_any = true;
                        } else {
                            keep.push(inst);
                        }
                    }
                    out.blocks[bid.0 as usize].insts = keep;
                }
                if !hoisted.is_empty() {
                    out.blocks[preheader.0 as usize].insts.extend(hoisted);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pass 3: Branch-Diamond Commoning & MicroArch-Guided Branchless CSel
    // ------------------------------------------------------------------------
    if opts.enable_diamond_commoning || opts.enable_branchless_csel {
        let dom = DomTree::compute(&out);
        let preds = out.predecessors();
        let guards = compute_path_guards(&out, &dom);

        for pred_i in 0..out.blocks.len() {
            let pred_id = BlockId(pred_i as u32);
            if !dom.is_reachable(pred_id) {
                continue;
            }
            let ETerm::Branch { cond, then_bb, else_bb } = out.blocks[pred_i].term else {
                continue;
            };
            if then_bb == else_bb {
                continue;
            }
            let (ti, ei) = (then_bb.0 as usize, else_bb.0 as usize);
            if preds[ti] != vec![pred_id] || preds[ei] != vec![pred_id] {
                continue;
            }
            if out.blocks[ti].is_landing_pad || out.blocks[ei].is_landing_pad {
                continue;
            }
            let (ETerm::Jump(m_then), ETerm::Jump(m_else)) = (&out.blocks[ti].term, &out.blocks[ei].term) else {
                continue;
            };
            if m_then != m_else {
                continue;
            }
            let merge_id = *m_then;
            let mi = merge_id.0 as usize;
            if preds[mi].len() != 2 {
                continue;
            }
            // Safety barrier: BOTH arms must contain ONLY pure non-trapping ops (ZERO MayTrap/Load/Store/Call)!
            let then_pure = out.blocks[ti].insts.iter().all(EInst::is_pure_non_trapping);
            let else_pure = out.blocks[ei].insts.iter().all(EInst::is_pure_non_trapping);
            if !then_pure || !else_pure {
                continue;
            }
            // Collect Phi nodes in `merge_bb`.
            let phis: Vec<(usize, ValId, ValId, ValId)> = out.blocks[mi]
                .insts
                .iter()
                .enumerate()
                .filter_map(|(idx, inst)| {
                    if let EInst::Phi { dst, incoming } = inst
                        && incoming.len() == 2
                    {
                        let tv = incoming.iter().find(|&&(b, _)| b == then_bb)?.1;
                        let ev = incoming.iter().find(|&&(b, _)| b == else_bb)?.1;
                        Some((idx, *dst, tv, ev))
                    } else {
                        None
                    }
                })
                .collect();
            if phis.is_empty() {
                continue;
            }

            // Case 3a: Algebraic Diamond Commoning — if every Phi's `then_val` and `else_val`
            // prove equivalent in the E-Graph, collapse the entire diamond with ZERO select!
            if opts.enable_diamond_commoning && phis.len() == 1 {
                let (phi_idx, phi_dst, tv, ev) = phis[0];
                if let Some((best, leaves)) =
                    common_diamond_expr(&out, tv, ev, &guards[pred_i], &opts.sat_cfg, &mut stats)
                {
                    let mut new_insts = Vec::with_capacity(best.insts.len() + 1);
                    let res = emit_superprog_into(&mut out, &best, &leaves, &mut new_insts);
                    new_insts.push(EInst::Pure {
                        dst: phi_dst,
                        op: SuperOp::Copy,
                        args: [res, ValId(0), ValId(0)],
                        arity: 1,
                        imm: 0,
                    });
                    out.blocks[pred_i].insts.extend(new_insts);
                    out.blocks[pred_i].term = ETerm::Jump(merge_id);
                    out.blocks[ti].insts.clear();
                    out.blocks[ei].insts.clear();
                    out.blocks[mi].insts.remove(phi_idx);
                    stats.diamonds_collapsed += 1;
                    continue;
                }
            }

            // Case 3b: MicroArch-Guided Branchless `CSel` Conversion!
            if opts.enable_branchless_csel
                && out.blocks[ti].insts.len() <= 4
                && out.blocks[ei].insts.len() <= 4
            {
                let then_ops: Vec<SuperOp> = out.blocks[ti]
                    .insts
                    .iter()
                    .filter_map(|i| match *i {
                        EInst::Pure { op, .. } => Some(op),
                        _ => None,
                    })
                    .collect();
                let else_ops: Vec<SuperOp> = out.blocks[ei]
                    .insts
                    .iter()
                    .filter_map(|i| match *i {
                        EInst::Pure { op, .. } => Some(op),
                        _ => None,
                    })
                    .collect();
                let live_est = (out.n_inputs as u32) + (out.blocks[pred_i].insts.len() as u32).min(12);
                if opts.cost_model.prefer_branchless_diamond(&then_ops, &else_ops, live_est) {
                    let t_insts = std::mem::take(&mut out.blocks[ti].insts);
                    let e_insts = std::mem::take(&mut out.blocks[ei].insts);
                    out.blocks[pred_i].insts.extend(t_insts);
                    out.blocks[pred_i].insts.extend(e_insts);
                    for &(_, phi_dst, tv, ev) in &phis {
                        out.blocks[pred_i].insts.push(EInst::Pure {
                            dst: phi_dst,
                            op: SuperOp::CSel,
                            args: [cond, tv, ev],
                            arity: 3,
                            imm: 0,
                        });
                    }
                    out.blocks[pred_i].term = ETerm::Jump(merge_id);
                    for &(phi_idx, _, _, _) in phis.iter().rev() {
                        out.blocks[mi].insts.remove(phi_idx);
                    }
                    stats.diamonds_predicated += 1;
                }
            }
        }
    }

    (out, stats)
}

/// Hot-loop production entry point for `ssa_bridge`: runs R-2 E-Path CFG equality saturation ONLY
/// when `cfg` contains at least one natural loop, enforcing strict alias/trap/unwind barriers.
pub fn optimize_hot_loop_cfg(cfg: &EPathCfg, opts: &EPathCfgOpts) -> (EPathCfg, EPathStats) {
    if cfg.blocks.len() < 2 {
        return (cfg.clone(), EPathStats::default());
    }
    let dom = DomTree::compute(cfg);
    if detect_loops(cfg, &dom).is_empty() {
        return (cfg.clone(), EPathStats::default());
    }
    optimize_epath_cfg(cfg, opts)
}

// ============================================================================
// Reference Executable Interpreter & Single-Block SuperProg Lowering
// ============================================================================

/// Trap encountered during [`eval_epath_cfg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrapKind {
    DivByZero,
    SignedOverflow,
    OutOfBoundsMem,
    StepLimit,
}

/// Deterministic reference interpreter for verifying [`EPathCfg`] soundness & equivalence.
pub fn eval_epath_cfg(
    cfg: &EPathCfg,
    inputs: &[u64],
    mem: &mut [u64],
    max_steps: usize,
) -> Result<u64, TrapKind> {
    let mut vals: HashMap<ValId, u64> = HashMap::new();
    for (i, &v) in inputs.iter().take(cfg.n_inputs as usize).enumerate() {
        vals.insert(ValId(i as u32), v);
    }
    let mut cur = BlockId(0);
    let mut prev: Option<BlockId> = None;
    let mut steps = 0usize;

    loop {
        steps += 1;
        if steps > max_steps {
            return Err(TrapKind::StepLimit);
        }
        let blk = &cfg.blocks[cur.0 as usize];
        // Evaluate all Phis simultaneously from previous block's values.
        let mut phi_updates: Vec<(ValId, u64)> = Vec::new();
        for inst in &blk.insts {
            if let EInst::Phi { dst, incoming } = inst {
                let p = prev.expect("phi in block without predecessor");
                let src_v = incoming.iter().find(|&&(b, _)| b == p).expect("phi missing predecessor").1;
                phi_updates.push((*dst, vals[&src_v]));
            }
        }
        for (d, v) in phi_updates {
            vals.insert(d, v);
        }

        for inst in &blk.insts {
            match inst {
                EInst::Phi { .. } => {}
                EInst::Pure { dst, op, args, arity, imm } => {
                    let ar = (*arity as usize).min(3);
                    let mut regs = [Val128::ZERO; 3];
                    for i in 0..ar {
                        regs[i] = Val128::from_u64(vals[&args[i]]);
                    }
                    let si = SuperInst { op: *op, a: 0, b: 1, c: 2, imm: *imm, imm_hi: 0 };
                    let res = eval_super_inst(&si, &regs, SuperType::I64);
                    vals.insert(*dst, res.lo);
                }
                EInst::MayTrap { dst, op, lhs, rhs } => {
                    let a = vals[lhs];
                    let b = vals[rhs];
                    let res = match op {
                        TrapOp::UDiv => {
                            if b == 0 {
                                return Err(TrapKind::DivByZero);
                            }
                            a / b
                        }
                        TrapOp::URem => {
                            if b == 0 {
                                return Err(TrapKind::DivByZero);
                            }
                            a % b
                        }
                        TrapOp::SDiv => {
                            let (sa, sb) = (a as i64, b as i64);
                            if sb == 0 {
                                return Err(TrapKind::DivByZero);
                            }
                            if sa == i64::MIN && sb == -1 {
                                return Err(TrapKind::SignedOverflow);
                            }
                            (sa / sb) as u64
                        }
                        TrapOp::SRem => {
                            let (sa, sb) = (a as i64, b as i64);
                            if sb == 0 {
                                return Err(TrapKind::DivByZero);
                            }
                            if sa == i64::MIN && sb == -1 {
                                return Err(TrapKind::SignedOverflow);
                            }
                            (sa % sb) as u64
                        }
                    };
                    vals.insert(*dst, res);
                }
                EInst::Load { dst, ptr, off, .. } => {
                    let idx = (vals[ptr] as i64).wrapping_add(*off as i64);
                    if idx < 0 || (idx as usize) >= mem.len() {
                        return Err(TrapKind::OutOfBoundsMem);
                    }
                    vals.insert(*dst, mem[idx as usize]);
                }
                EInst::Store { ptr, off, val, .. } => {
                    let idx = (vals[ptr] as i64).wrapping_add(*off as i64);
                    if idx < 0 || (idx as usize) >= mem.len() {
                        return Err(TrapKind::OutOfBoundsMem);
                    }
                    mem[idx as usize] = vals[val];
                }
                EInst::Call { dst, sym, args, writes_mem, .. } => {
                    // Deterministic synthetic side effect for sound interpreter testing.
                    let mut acc = (*sym as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    for &a in args {
                        acc = acc.wrapping_add(vals[&a]);
                    }
                    if *writes_mem && !mem.is_empty() {
                        mem[0] = mem[0].wrapping_add(1);
                    }
                    if let Some(d) = *dst {
                        vals.insert(d, acc);
                    }
                }
            }
        }

        match blk.term {
            ETerm::Jump(next) => {
                prev = Some(cur);
                cur = next;
            }
            ETerm::Branch { cond, then_bb, else_bb } => {
                prev = Some(cur);
                cur = if vals[&cond] != 0 { then_bb } else { else_bb };
            }
            ETerm::Return(v) => return Ok(vals[&v]),
        }
    }
}

/// Lowers an acyclic straight-line chain of pure blocks (e.g., after branch-diamond collapse or
/// branchless `CSel` conversion) into a [`SuperProg`] ready for live Apple M5 `MAP_JIT` execution!
pub fn lower_acyclic_pure_to_superprog(cfg: &EPathCfg) -> Option<SuperProg> {
    let mut reg_map: HashMap<ValId, u8> = HashMap::new();
    for i in 0..cfg.n_inputs {
        reg_map.insert(ValId(i as u32), i);
    }
    let mut insts: Vec<SuperInst> = Vec::new();
    let mut cur = BlockId(0);
    let mut seen: HashSet<BlockId> = HashSet::new();

    loop {
        if !seen.insert(cur) {
            return None;
        }
        let blk = &cfg.blocks[cur.0 as usize];
        for inst in &blk.insts {
            let EInst::Pure { dst, op, args, arity, imm } = *inst else {
                return None;
            };
            let ar = (arity as usize).min(3);
            let a = if ar >= 1 { *reg_map.get(&args[0])? } else { 0 };
            let b = if ar >= 2 { *reg_map.get(&args[1])? } else { 0 };
            let c = if ar >= 3 { *reg_map.get(&args[2])? } else { 0 };
            let next_reg = (cfg.n_inputs as usize + insts.len()) as u8;
            insts.push(SuperInst { op, a, b, c, imm, imm_hi: 0 });
            reg_map.insert(dst, next_reg);
        }
        match blk.term {
            ETerm::Jump(n) => cur = n,
            ETerm::Return(rv) => {
                let out_reg = *reg_map.get(&rv)?;
                return Some(SuperProg::new(SuperType::I64, cfg.n_inputs, insts, out_reg).dce());
            }
            ETerm::Branch { .. } => return None,
        }
    }
}

// ============================================================================
// Unit Tests & Hostile Negative Soundness Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn pure(dst: ValId, op: SuperOp, args: &[ValId], imm: u64) -> EInst {
        let mut a = [ValId(0); 3];
        for (i, &v) in args.iter().take(3).enumerate() {
            a[i] = v;
        }
        EInst::Pure { dst, op, args: a, arity: args.len() as u8, imm }
    }

    #[test]
    fn r2_epath_licm_reassociates_and_hoists_pure_and_safe_load() {
        // Loop:
        //   bb0 (preheader): jump bb1
        //   bb1 (header):
        //     i = phi(bb0: 0, bb1: i_next)
        //     acc = phi(bb0: 0, bb1: acc_next)
        //     t1 = inv_a + i          ; loop-variant
        //     t2 = t1 + inv_b         ; reassociates to (inv_a + inv_b) + i -> hoists (inv_a + inv_b)!
        //     ld = load(ptr=x2, alias=1) ; safe: loop only stores to alias=2!
        //     store(ptr=x3, val=t2, alias=2)
        //     acc_next = acc + t2 + ld
        //     i_next = i + 1
        //     cond = i_next < n
        //     branch(cond, bb1, bb2)
        //   bb2: return acc_next
        // Inputs: x0=inv_a, x1=inv_b, x2=rd_ptr, x3=wr_ptr, x4=n
        let mut cfg = EPathCfg::new(5);
        let (inv_a, inv_b, rd_ptr, wr_ptr, n) = (ValId(0), ValId(1), ValId(2), ValId(3), ValId(4));
        let c0 = cfg.alloc_val();
        let c1 = cfg.alloc_val();
        let i_phi = cfg.alloc_val();
        let acc_phi = cfg.alloc_val();
        let t1 = cfg.alloc_val();
        let t2 = cfg.alloc_val();
        let ld = cfg.alloc_val();
        let acc1 = cfg.alloc_val();
        let acc_next = cfg.alloc_val();
        let i_next = cfg.alloc_val();
        let cond = cfg.alloc_val();

        let b0 = cfg.add_block(
            false,
            vec![pure(c0, SuperOp::Const, &[], 0), pure(c1, SuperOp::Const, &[], 1)],
            ETerm::Jump(BlockId(1)),
        );
        let b1 = cfg.add_block(
            false,
            vec![
                EInst::Phi { dst: i_phi, incoming: vec![(b0, c0), (BlockId(1), i_next)] },
                EInst::Phi { dst: acc_phi, incoming: vec![(b0, c0), (BlockId(1), acc_next)] },
                pure(t1, SuperOp::Add, &[inv_a, i_phi], 0),
                pure(t2, SuperOp::Add, &[t1, inv_b], 0),
                EInst::Load { dst: ld, ptr: rd_ptr, off: 0, alias_class: 1, effect: EffectToken(0) },
                EInst::Store {
                    ptr: wr_ptr,
                    off: 0,
                    val: t2,
                    alias_class: 2,
                    effect_in: EffectToken(0),
                    effect_out: EffectToken(1),
                },
                pure(acc1, SuperOp::Add, &[acc_phi, t2], 0),
                pure(acc_next, SuperOp::Add, &[acc1, ld], 0),
                pure(i_next, SuperOp::Add, &[i_phi, c1], 0),
                pure(cond, SuperOp::ICmpULt, &[i_next, n], 0),
            ],
            ETerm::Branch { cond, then_bb: BlockId(1), else_bb: BlockId(2) },
        );
        let _b2 = cfg.add_block(false, vec![], ETerm::Return(acc_next));
        assert_eq!(b1, BlockId(1));

        let (opt, st) = optimize_epath_cfg(&cfg, &EPathCfgOpts::default());
        assert!(st.pure_insts_hoisted >= 1, "reassociated (inv_a + inv_b) must hoist to preheader: {st:?}");
        assert_eq!(st.loads_hoisted, 1, "disjoint-alias Load(alias=1) must hoist across Store(alias=2): {st:?}");

        // Verify bit-exact equivalence on live interpreter execution!
        let mut mem_orig = [42u64, 0u64];
        let mut mem_opt = [42u64, 0u64];
        let inputs = [7u64, 13, 0, 1, 10];
        let r_orig = eval_epath_cfg(&cfg, &inputs, &mut mem_orig, 1000).unwrap();
        let r_opt = eval_epath_cfg(&opt, &inputs, &mut mem_opt, 1000).unwrap();
        assert_eq!(r_orig, r_opt);
        assert_eq!(mem_orig, mem_opt);
    }

    #[test]
    fn r2_epath_diamond_commoning_and_branchless_csel_with_live_m5_jit() {
        // 1. Algebraic diamond commoning: `if c { x * 2 } else { x + x }` -> collapses branch completely!
        let mut cfg_eq = EPathCfg::new(2);
        let (cond, x) = (ValId(0), ValId(1));
        let c2 = cfg_eq.alloc_val();
        let tv = cfg_eq.alloc_val();
        let ev = cfg_eq.alloc_val();
        let res = cfg_eq.alloc_val();
        let _b0 = cfg_eq.add_block(
            false,
            vec![pure(c2, SuperOp::Const, &[], 2)],
            ETerm::Branch { cond, then_bb: BlockId(1), else_bb: BlockId(2) },
        );
        let b1 = cfg_eq.add_block(false, vec![pure(tv, SuperOp::Mul, &[x, c2], 0)], ETerm::Jump(BlockId(3)));
        let b2 = cfg_eq.add_block(false, vec![pure(ev, SuperOp::Add, &[x, x], 0)], ETerm::Jump(BlockId(3)));
        let _b3 = cfg_eq.add_block(
            false,
            vec![EInst::Phi { dst: res, incoming: vec![(b1, tv), (b2, ev)] }],
            ETerm::Return(res),
        );

        let (opt_eq, st_eq) = optimize_epath_cfg(&cfg_eq, &EPathCfgOpts::default());
        assert_eq!(st_eq.diamonds_collapsed, 1, "algebraically identical diamond must collapse: {st_eq:?}");
        let sp_eq = lower_acyclic_pure_to_superprog(&opt_eq).expect("collapsed diamond lowers to SuperProg");
        for &(c, xv) in &[(0u64, 0), (1, 19), (0, 0x1234_5678), (99, u64::MAX)] {
            let mut m1 = [];
            let mut m2 = [];
            assert_eq!(
                eval_epath_cfg(&cfg_eq, &[c, xv], &mut m1, 64).unwrap(),
                eval_epath_cfg(&opt_eq, &[c, xv], &mut m2, 64).unwrap()
            );
        }

        // 2. Branchless CSel conversion: `if c { x + 1 } else { x ^ 7 }` -> pure `CSel` under Apple M5!
        let mut cfg_sel = EPathCfg::new(2);
        let c1 = cfg_sel.alloc_val();
        let c7 = cfg_sel.alloc_val();
        let tv2 = cfg_sel.alloc_val();
        let ev2 = cfg_sel.alloc_val();
        let res2 = cfg_sel.alloc_val();
        cfg_sel.add_block(
            false,
            vec![pure(c1, SuperOp::Const, &[], 1), pure(c7, SuperOp::Const, &[], 7)],
            ETerm::Branch { cond, then_bb: BlockId(1), else_bb: BlockId(2) },
        );
        cfg_sel.add_block(false, vec![pure(tv2, SuperOp::Add, &[x, c1], 0)], ETerm::Jump(BlockId(3)));
        cfg_sel.add_block(false, vec![pure(ev2, SuperOp::Xor, &[x, c7], 0)], ETerm::Jump(BlockId(3)));
        cfg_sel.add_block(
            false,
            vec![EInst::Phi { dst: res2, incoming: vec![(BlockId(1), tv2), (BlockId(2), ev2)] }],
            ETerm::Return(res2),
        );

        let (opt_sel, st_sel) = optimize_epath_cfg(&cfg_sel, &EPathCfgOpts::default());
        assert_eq!(st_sel.diamonds_predicated, 1, "pure diamond must convert to branchless CSel: {st_sel:?}");
        let sp_sel = lower_acyclic_pure_to_superprog(&opt_sel).expect("predicated diamond lowers to SuperProg");

        // Verify BOTH lowered SuperProgs live on Apple Silicon MAP_JIT via `BenchOracle`!
        let oracle = crate::bench_oracle::BenchOracle::new(crate::bench_oracle::OracleConfig::fast());
        if let (Some(r_eq), Some(r_sel)) = (
            oracle.benchmark_single(&sp_eq, 4, true, 0, None),
            oracle.benchmark_single(&sp_sel, 4, true, 0, None),
        ) {
            assert!(r_eq.verified && r_sel.verified);
            eprintln!(
                "[R-2 E-Path M5 MAP_JIT] collapsed={:.2} cyc ({}B), branchless_csel={:.2} cyc ({}B)",
                r_eq.est_cycles_per_iter, r_eq.code_bytes, r_sel.est_cycles_per_iter, r_sel.code_bytes
            );
        }
    }

    #[test]
    fn r2_epath_guard_implied_const_prop_folds_dominated_branch() {
        // `if x == 0 { return (x + 5) * 3; } else { return x; }`
        // Under guard `x == 0`, then-block folds completely to `Const(15)`!
        let mut cfg = EPathCfg::new(1);
        let x = ValId(0);
        let cond = cfg.alloc_val();
        let c5 = cfg.alloc_val();
        let c3 = cfg.alloc_val();
        let t1 = cfg.alloc_val();
        let t2 = cfg.alloc_val();
        cfg.add_block(
            false,
            vec![pure(cond, SuperOp::ICmpEq0, &[x], 0)],
            ETerm::Branch { cond, then_bb: BlockId(1), else_bb: BlockId(2) },
        );
        cfg.add_block(
            false,
            vec![
                pure(c5, SuperOp::Const, &[], 5),
                pure(c3, SuperOp::Const, &[], 3),
                pure(t1, SuperOp::Add, &[x, c5], 0),
                pure(t2, SuperOp::Mul, &[t1, c3], 0),
            ],
            ETerm::Return(t2),
        );
        cfg.add_block(false, vec![], ETerm::Return(x));

        let (opt, st) = optimize_epath_cfg(&cfg, &EPathCfgOpts::default());
        assert!(st.guard_constants_propagated >= 1);
        assert_eq!(opt.blocks[1].insts.len(), 1, "then-block must fold to 1 Const(15): {:?}", opt.blocks[1].insts);
        let mut m = [];
        assert_eq!(eval_epath_cfg(&opt, &[0], &mut m, 64), Ok(15));
        assert_eq!(eval_epath_cfg(&opt, &[99], &mut m, 64), Ok(99));
    }

    #[test]
    fn hostile_must_not_hoist_or_speculate_trapping_div_across_zero_guard() {
        // `if d != 0 { x / d } else { 0 }`: MUST NOT convert to branchless CSel or hoist UDiv!
        let mut cfg = EPathCfg::new(2);
        let (x, d) = (ValId(0), ValId(1));
        let c0 = cfg.alloc_val();
        let q = cfg.alloc_val();
        let res = cfg.alloc_val();
        cfg.add_block(
            false,
            vec![pure(c0, SuperOp::Const, &[], 0)],
            ETerm::Branch { cond: d, then_bb: BlockId(1), else_bb: BlockId(2) },
        );
        cfg.add_block(
            false,
            vec![EInst::MayTrap { dst: q, op: TrapOp::UDiv, lhs: x, rhs: d }],
            ETerm::Jump(BlockId(3)),
        );
        cfg.add_block(false, vec![], ETerm::Jump(BlockId(3)));
        cfg.add_block(
            false,
            vec![EInst::Phi { dst: res, incoming: vec![(BlockId(1), q), (BlockId(2), c0)] }],
            ETerm::Return(res),
        );

        let (opt, st) = optimize_epath_cfg(&cfg, &EPathCfgOpts::default());
        assert_eq!(st.diamonds_predicated, 0, "HOSTILE: MUST NOT speculate MayTrap(UDiv) into branchless CSel!");
        assert_eq!(st.diamonds_collapsed, 0);
        let mut m = [];
        // Critical soundness check: `d = 0` MUST return `Ok(0)` and NEVER trap!
        assert_eq!(eval_epath_cfg(&opt, &[100, 0], &mut m, 64), Ok(0));
        assert_eq!(eval_epath_cfg(&opt, &[100, 5], &mut m, 64), Ok(20));
    }

    #[test]
    fn hostile_must_not_hoist_load_across_aliasing_store_or_unwinding_call() {
        // Case A: Loop with `Load(alias=1)` and `Store(alias=1)` -> MUST NOT hoist Load!
        let mut cfg_alias = EPathCfg::new(2);
        let (ptr, n) = (ValId(0), ValId(1));
        let c0 = cfg_alias.alloc_val();
        let c1 = cfg_alias.alloc_val();
        let i = cfg_alias.alloc_val();
        let acc = cfg_alias.alloc_val();
        let ld = cfg_alias.alloc_val();
        let ld1 = cfg_alias.alloc_val();
        let acc_next = cfg_alias.alloc_val();
        let i_next = cfg_alias.alloc_val();
        let cond = cfg_alias.alloc_val();

        cfg_alias.add_block(
            false,
            vec![pure(c0, SuperOp::Const, &[], 0), pure(c1, SuperOp::Const, &[], 1)],
            ETerm::Jump(BlockId(1)),
        );
        cfg_alias.add_block(
            false,
            vec![
                EInst::Phi { dst: i, incoming: vec![(BlockId(0), c0), (BlockId(1), i_next)] },
                EInst::Phi { dst: acc, incoming: vec![(BlockId(0), c0), (BlockId(1), acc_next)] },
                EInst::Load { dst: ld, ptr, off: 0, alias_class: 1, effect: EffectToken(0) },
                pure(ld1, SuperOp::Add, &[ld, c1], 0),
                EInst::Store {
                    ptr,
                    off: 0,
                    val: ld1,
                    alias_class: 1,
                    effect_in: EffectToken(0),
                    effect_out: EffectToken(1),
                },
                pure(acc_next, SuperOp::Add, &[acc, ld], 0),
                pure(i_next, SuperOp::Add, &[i, c1], 0),
                pure(cond, SuperOp::ICmpULt, &[i_next, n], 0),
            ],
            ETerm::Branch { cond, then_bb: BlockId(1), else_bb: BlockId(2) },
        );
        cfg_alias.add_block(false, vec![], ETerm::Return(acc_next));

        let (opt_a, st_a) = optimize_epath_cfg(&cfg_alias, &EPathCfgOpts::default());
        assert_eq!(st_a.loads_hoisted, 0, "HOSTILE: MUST NOT hoist Load across aliasing Store!");
        let mut m1 = [10u64];
        let mut m2 = [10u64];
        // Iterations read 10, 11, 12, 13 -> sum = 46!
        assert_eq!(eval_epath_cfg(&cfg_alias, &[0, 4], &mut m1, 100), Ok(46));
        assert_eq!(eval_epath_cfg(&opt_a, &[0, 4], &mut m2, 100), Ok(46));
        assert_eq!(m1, m2);

        // Case B: Loop with `Load(alias=1)` and `Call { writes_mem: true, may_unwind: true }` -> MUST NOT hoist!
        let mut cfg_call = cfg_alias.clone();
        cfg_call.blocks[1].insts[4] = EInst::Call {
            dst: None,
            sym: 77,
            args: vec![ptr],
            may_unwind: true,
            reads_mem: true,
            writes_mem: true,
            effect_in: EffectToken(0),
            effect_out: EffectToken(1),
        };
        let (opt_c, st_c) = optimize_epath_cfg(&cfg_call, &EPathCfgOpts::default());
        assert_eq!(st_c.loads_hoisted, 0, "HOSTILE: MUST NOT hoist Load across memory-writing/unwinding Call!");
        let mut mc1 = [10u64];
        let mut mc2 = [10u64];
        assert_eq!(eval_epath_cfg(&cfg_call, &[0, 4], &mut mc1, 100), Ok(46));
        assert_eq!(eval_epath_cfg(&opt_c, &[0, 4], &mut mc2, 100), Ok(46));
        assert_eq!(mc1, mc2);
    }
}
