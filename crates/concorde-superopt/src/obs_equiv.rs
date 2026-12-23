//! Observational-Equivalence Bottom-Up Semantic Enumerator (`10^6x` state-space collapse).
//!
//! Hashes every synthesized sub-expression's 128-bit semantic I/O fingerprint ([`crate::isa::semantic_fingerprint`])
//! over `VecBank` and retains **ONLY the single lowest-cost canonical representative per equivalence class**.
//! Evaluates each new node in O(`eval_vecs`) directly from cached child output vectors (never re-evaluating
//! sub-DAGs), reconstructs shared-DAG [`SuperProg`]s with zero redundant ops, and verifies every target match
//! formally via [`crate::prover::cegis_verify_and_refine`].
//!
//! Supports both scalar ARM64 (`I8`–`I64`) and 128-bit NEON SIMD (`V128`), plus incremental resumption and
//! external seed injection for hours-long portfolio superoptimization.

use std::time::{Duration, Instant};

use concorde_cpu::FxMap;

use crate::isa::{
    AppleCost, AppleCostModel, MAX_SUPER_OPS, SuperInst, SuperOp, SuperProg, SuperType, Val128, VecBank,
    eval_super_inst, matches_bank, semantic_fingerprint,
};
use crate::synth::{SuperProveResult, cegis_verify_and_refine, extract_magic_constants, extract_neon_constants};

/// Configuration for [`ObsEquivEngine`] and [`search_obs_equiv`].
#[derive(Clone, Debug)]
pub struct ObsEquivCfg {
    /// Wall-clock budget in milliseconds for one search call.
    pub budget_ms: u64,
    /// Maximum reconstructed DAG instructions (`1..=MAX_SUPER_OPS`).
    pub max_ops: usize,
    /// Maximum bottom-up tree/DAG depth (`1..=6`).
    pub max_depth: u8,
    /// Maximum distinct semantic equivalence classes retained in memory.
    pub max_classes: usize,
    /// Number of leading `VecBank` vectors used for fast semantic fingerprinting (default 32).
    pub eval_vecs: usize,
    /// Apple Silicon cost model (`SPEED` or `SIZE`).
    pub cost_model: AppleCostModel,
    /// CDCL SAT conflict budget per formal proof.
    pub sat_conflict_budget: u32,
}

impl Default for ObsEquivCfg {
    fn default() -> Self {
        Self {
            budget_ms: 100,
            max_ops: 8,
            max_depth: 4,
            max_classes: 16_384,
            eval_vecs: 32,
            cost_model: AppleCostModel::SPEED,
            sat_conflict_budget: crate::prover::DEFAULT_CONFLICT_BUDGET,
        }
    }
}

/// Telemetry & result returned by [`ObsEquivEngine`].
#[derive(Clone, Debug, Default)]
pub struct ObsEquivReport {
    pub best: Option<(SuperProg, AppleCost)>,
    pub candidates_evaluated: u64,
    pub unique_classes: usize,
    pub collapsed_duplicates: u64,
    pub prover_calls: usize,
    pub prover_proven: usize,
    pub counterexamples_found: usize,
    pub max_depth_reached: u8,
}

#[derive(Clone, Debug)]
enum NodeKind {
    Input(u8),
    Op {
        op: SuperOp,
        a: usize,
        b: usize,
        c: usize,
        imm: u64,
        imm_hi: u64,
    },
}

#[derive(Clone, Debug)]
struct SemNode {
    kind: NodeKind,
    depth: u8,
    /// Lower-bound score used to pick the canonical representative of each semantic class.
    approx_score: u32,
    outputs: Vec<Val128>,
    fp: u128,
}

/// Incremental Observational-Equivalence bottom-up enumerator.
/// Retains discovered semantic classes across rounds so hours-long searches can widen `max_ops`/`max_depth`
/// or inject external lemmas without discarding prior work.
pub struct ObsEquivEngine {
    spec: SuperProg,
    ty: SuperType,
    eval_vecs: usize,
    cost_model: AppleCostModel,
    sat_budget: u32,
    max_ops: usize,
    max_classes: usize,
    target_fp: u128,
    best_cost: AppleCost,
    best_prog: Option<SuperProg>,
    nodes: Vec<SemNode>,
    /// `semantic_fingerprint -> canonical node_id` (always the lowest-cost representative).
    classes: FxMap<u128, usize>,
    /// Node IDs grouped by synthesis depth (`levels[d]`).
    levels: Vec<Vec<usize>>,
    /// Compact scalar immediate & shift palettes derived from `spec` + algebraic harvester.
    scalar_imms: Vec<u64>,
    shifts: Vec<u64>,
    bitfields: Vec<(u8, u8)>,
    neon_consts: Vec<Val128>,
    /// Expansion cursor for resumable level-by-level search.
    cur_depth: u8,
    /// Reusable scratch output buffer.
    scratch_out: Vec<Val128>,
    pub stats: ObsEquivReport,
}

impl ObsEquivEngine {
    /// Initializes a new engine seeded with inputs (`depth = 0`) and algebraic/spec constants (`depth = 0`).
    pub fn new(spec: &SuperProg, bank: &VecBank, cfg: &ObsEquivCfg) -> Self {
        let clean = spec.dce();
        let best_cost = cfg.cost_model.cost(&clean);
        let eval_vecs = cfg.eval_vecs.clamp(8, bank.len().max(1)).min(bank.len().max(1));
        let target_fp = semantic_fingerprint(&bank.expected[..eval_vecs]);

        let scalar_imms = extract_magic_constants(&clean, bank);
        let neon_consts = extract_neon_constants(&clean, bank);
        let shifts = build_shift_palette(&clean);
        let bitfields = build_bitfield_palette(&clean);

        let mut eng = Self {
            ty: clean.ty,
            spec: clean,
            eval_vecs,
            cost_model: cfg.cost_model,
            sat_budget: cfg.sat_conflict_budget,
            max_ops: cfg.max_ops.clamp(1, MAX_SUPER_OPS),
            max_classes: cfg.max_classes.max(256),
            target_fp,
            best_cost,
            best_prog: None,
            nodes: Vec::with_capacity(1024),
            classes: FxMap::default(),
            levels: vec![Vec::new()],
            scalar_imms,
            shifts,
            bitfields,
            neon_consts,
            cur_depth: 1,
            scratch_out: vec![Val128::ZERO; eval_vecs],
            stats: ObsEquivReport::default(),
        };
        eng.seed_level0(bank);
        eng
    }

    fn seed_level0(&mut self, bank: &VecBank) {
        let n_in = self.spec.n_inputs as usize;
        // 1. Live inputs (cost 0).
        for i in 0..n_in {
            let mut outs = Vec::with_capacity(self.eval_vecs);
            for v in 0..self.eval_vecs {
                outs.push(bank.inputs[v][i].mask_for(self.ty));
            }
            let fp = semantic_fingerprint(&outs);
            let id = self.nodes.len();
            self.nodes.push(SemNode {
                kind: NodeKind::Input(i as u8),
                depth: 0,
                approx_score: 0,
                outputs: outs,
                fp,
            });
            self.classes.entry(fp).or_insert(id);
            self.levels[0].push(id);
        }

        // 2. High-value constants at depth 0 so depth 1 immediately discovers `op(x, const)` & `MAdd(x, k, y)`.
        if self.ty.is_scalar() {
            let imms: Vec<u64> = self.scalar_imms.iter().copied().take(16).collect();
            for c in imms {
                let val = Val128::from_u64(c).mask_for(self.ty);
                let outs = vec![val; self.eval_vecs];
                let fp = semantic_fingerprint(&outs);
                let info = AppleCostModel::op_info(SuperOp::Const, self.ty, c);
                let score = if self.cost_model.prefer_size {
                    (info.words as u32) * 40
                } else {
                    info.lat_x10 as u32
                };
                self.register_node(
                    NodeKind::Op { op: SuperOp::Const, a: 0, b: 0, c: 0, imm: c, imm_hi: 0 },
                    0,
                    score,
                    outs,
                    fp,
                );
            }
        } else {
            let consts: Vec<Val128> = self.neon_consts.iter().copied().take(12).collect();
            for v in consts {
                let outs = vec![v; self.eval_vecs];
                let fp = semantic_fingerprint(&outs);
                let info = AppleCostModel::op_info(SuperOp::ConstVec, self.ty, v.lo);
                let score = if self.cost_model.prefer_size {
                    (info.words as u32) * 40
                } else {
                    info.lat_x10 as u32
                };
                self.register_node(
                    NodeKind::Op { op: SuperOp::ConstVec, a: 0, b: 0, c: 0, imm: v.lo, imm_hi: v.hi },
                    0,
                    score,
                    outs,
                    fp,
                );
            }
        }
        self.stats.unique_classes = self.classes.len();
    }

    /// Re-syncs cached node outputs & fingerprints after `VecBank` receives a new CEGIS counterexample at the front.
    pub fn resync_bank(&mut self, bank: &VecBank) {
        self.eval_vecs = self.eval_vecs.min(bank.len().max(1));
        self.target_fp = semantic_fingerprint(&bank.expected[..self.eval_vecs]);
        self.scratch_out.resize(self.eval_vecs, Val128::ZERO);
        self.classes.clear();
        let n_nodes = self.nodes.len();
        let mut regs = [Val128::ZERO; 3];
        for id in 0..n_nodes {
            let kind = self.nodes[id].kind.clone();
            let mut outs = vec![Val128::ZERO; self.eval_vecs];
            match kind {
                NodeKind::Input(i) => {
                    for v in 0..self.eval_vecs {
                        outs[v] = bank.inputs[v][i as usize].mask_for(self.ty);
                    }
                }
                NodeKind::Op { op, a, b, c, imm, imm_hi } => {
                    let ar = op.arity();
                    let si = SuperInst { op, a: 0, b: 1, c: 2, imm, imm_hi };
                    for v in 0..self.eval_vecs {
                        if ar >= 1 {
                            regs[0] = self.nodes[a].outputs[v];
                        }
                        if ar >= 2 {
                            regs[1] = self.nodes[b].outputs[v];
                        }
                        if ar >= 3 {
                            regs[2] = self.nodes[c].outputs[v];
                        }
                        outs[v] = eval_super_inst(&si, &regs, self.ty);
                    }
                }
            }
            let fp = semantic_fingerprint(&outs);
            let score = self.nodes[id].approx_score;
            self.nodes[id].outputs = outs;
            self.nodes[id].fp = fp;
            match self.classes.get(&fp).copied() {
                Some(old) if self.nodes[old].approx_score <= score => {}
                _ => {
                    self.classes.insert(fp, id);
                }
            }
        }
        self.stats.unique_classes = self.classes.len();
    }

    /// Injects an external program (e.g. from E-Graph, MCTS, or STOKE) so its sub-expressions enrich the semantic pool!
    pub fn inject_program(&mut self, prog: &SuperProg, bank: &mut VecBank) {
        if prog.ty != self.ty || prog.n_inputs != self.spec.n_inputs || !prog.is_valid() {
            return;
        }
        let n_in = prog.n_inputs as usize;
        let mut reg_node: Vec<usize> = Vec::with_capacity(n_in + prog.insts.len());
        for i in 0..n_in {
            reg_node.push(i); // inputs were pushed first at indices `0..n_in`
        }
        for inst in &prog.insts {
            let ar = inst.op.arity();
            let a = if ar >= 1 { reg_node[inst.a as usize] } else { 0 };
            let b = if ar >= 2 { reg_node[inst.b as usize] } else { 0 };
            let c = if ar >= 3 { reg_node[inst.c as usize] } else { 0 };
            let nid = self.eval_and_try(inst.op, a, b, c, inst.imm, inst.imm_hi, 1, bank);
            reg_node.push(nid.unwrap_or(0));
        }
    }

    /// Widens the maximum allowed DAG instruction count and class cap (for hours-long scaling).
    pub fn widen(&mut self, new_max_ops: usize, new_max_classes: usize) {
        self.max_ops = new_max_ops.clamp(self.max_ops, MAX_SUPER_OPS);
        self.max_classes = new_max_classes.max(self.max_classes);
    }

    /// Runs bottom-up observational-equivalence enumeration up to `max_depth` or `deadline`.
    pub fn run_until(&mut self, bank: &mut VecBank, max_depth: u8, deadline: Instant) -> ObsEquivReport {
        // Check depth-0 representatives against target first (catches constant/identity in 0 ns!).
        for id in 0..self.nodes.len() {
            if self.nodes[id].fp == self.target_fp {
                self.verify_node(id, bank);
            }
        }

        let max_depth = max_depth.clamp(1, 6);
        while self.cur_depth <= max_depth && Instant::now() < deadline && self.classes.len() < self.max_classes {
            let d = self.cur_depth;
            while self.levels.len() <= d as usize {
                self.levels.push(Vec::new());
            }
            self.expand_depth(d, bank, deadline);
            self.stats.max_depth_reached = self.stats.max_depth_reached.max(d);
            if Instant::now() >= deadline {
                break;
            }
            self.cur_depth += 1;
        }

        self.stats.unique_classes = self.classes.len();
        self.stats.best = self.best_prog.as_ref().map(|p| (p.clone(), self.best_cost));
        self.stats.clone()
    }

    fn expand_depth(&mut self, depth: u8, bank: &mut VecBank, deadline: Instant) {
        let prev_level: Vec<usize> = self.levels[(depth - 1) as usize].clone();
        if prev_level.is_empty() {
            return;
        }
        // All canonical nodes from depths `0..depth`, sorted cheapest-first so better combinations are explored first!
        let mut all_prev: Vec<usize> = Vec::new();
        for l in 0..(depth as usize) {
            all_prev.extend_from_slice(&self.levels[l]);
        }
        all_prev.sort_unstable_by_key(|&id| self.nodes[id].approx_score);
        // Cap fan-out at deeper levels so depth 3..5 stays crisp and diverse.
        let unary_cap = if depth <= 2 { prev_level.len() } else { prev_level.len().min(256) };
        let bin_a_cap = match depth {
            1 => prev_level.len(),
            2 => prev_level.len().min(96),
            3 => prev_level.len().min(40),
            _ => prev_level.len().min(20),
        };
        let bin_b_cap = match depth {
            1 => all_prev.len(),
            2 => all_prev.len().min(96),
            3 => all_prev.len().min(48),
            _ => all_prev.len().min(24),
        };
        let tern_cap = match depth {
            1 => all_prev.len().min(24),
            2 => all_prev.len().min(16),
            _ => all_prev.len().min(10),
        };

        if self.ty.is_scalar() {
            self.expand_scalar(depth, &prev_level[..unary_cap], &prev_level[..bin_a_cap], &all_prev[..bin_b_cap], &all_prev[..tern_cap], bank, deadline);
        } else {
            self.expand_neon(depth, &prev_level[..unary_cap], &prev_level[..bin_a_cap], &all_prev[..bin_b_cap], &all_prev[..tern_cap], bank, deadline);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_scalar(
        &mut self,
        depth: u8,
        unary_pool: &[usize],
        bin_a_pool: &[usize],
        bin_b_pool: &[usize],
        tern_pool: &[usize],
        bank: &mut VecBank,
        deadline: Instant,
    ) {
        let imms: Vec<u64> = self.scalar_imms.iter().copied().take(if depth <= 2 { 16 } else { 8 }).collect();
        let shifts: Vec<u64> = self.shifts.iter().copied().take(if depth <= 2 { 12 } else { 6 }).collect();
        let bfs: Vec<(u8, u8)> = self.bitfields.iter().copied().take(if depth <= 2 { 16 } else { 8 }).collect();

        // 1. Unary scalar ops (`Neg`, `Not`, `Abs`, `Clz`, `Cls`, `Ctz`, `Rbit`, `Popcnt`, `Rev*`, `ICmpEq0`, `ICmpSGe0`).
        const UNARY_OPS: &[SuperOp] = &[
            SuperOp::Neg,
            SuperOp::Not,
            SuperOp::Abs,
            SuperOp::Clz,
            SuperOp::Cls,
            SuperOp::Ctz,
            SuperOp::Rbit,
            SuperOp::Popcnt,
            SuperOp::Rev16,
            SuperOp::Rev32,
            SuperOp::Rev64,
            SuperOp::ICmpEq0,
            SuperOp::ICmpSGe0,
        ];
        for &a in unary_pool {
            if self.classes.len() >= self.max_classes || Instant::now() >= deadline {
                return;
            }
            for &op in UNARY_OPS {
                self.eval_and_try(op, a, 0, 0, 0, 0, depth, bank);
            }
            // Immediate ALU (`AddImm`, `SubImm`, `AndImm`, `OrImm`, `XorImm`).
            for &imm in &imms {
                if imm == 0 {
                    continue;
                }
                for &op in &[SuperOp::AddImm, SuperOp::SubImm, SuperOp::AndImm, SuperOp::OrImm, SuperOp::XorImm] {
                    self.eval_and_try(op, a, 0, 0, imm, 0, depth, bank);
                }
            }
            // Immediate shifts & rotates (`ShlImm`, `LShrImm`, `AShrImm`, `RorImm`).
            for &s in &shifts {
                for &op in &[SuperOp::ShlImm, SuperOp::LShrImm, SuperOp::AShrImm, SuperOp::RorImm] {
                    self.eval_and_try(op, a, 0, 0, s, 0, depth, bank);
                }
            }
            // Bitfield extract (`Ubfx`, `Sbfx`).
            for &(lsb, fw) in &bfs {
                let imm = ((lsb as u64) & 63) | (((fw as u64) & 63) << 8);
                self.eval_and_try(SuperOp::Ubfx, a, 0, 0, imm, 0, depth, bank);
                self.eval_and_try(SuperOp::Sbfx, a, 0, 0, imm, 0, depth, bank);
            }
        }

        // 2. Binary scalar ops (commutative symmetry breaking when both operands are in `prev_level`).
        const BIN_OPS: &[SuperOp] = &[
            SuperOp::Add,
            SuperOp::Sub,
            SuperOp::Mul,
            SuperOp::UMulH,
            SuperOp::SMulH,
            SuperOp::And,
            SuperOp::Or,
            SuperOp::Xor,
            SuperOp::Bic,
            SuperOp::Orn,
            SuperOp::Eon,
            SuperOp::Shl,
            SuperOp::LShr,
            SuperOp::AShr,
            SuperOp::Ror,
            SuperOp::ICmpEq,
            SuperOp::ICmpNe,
            SuperOp::ICmpULt,
            SuperOp::ICmpULe,
            SuperOp::ICmpSLt,
            SuperOp::ICmpSLe,
            SuperOp::MinS,
            SuperOp::MaxS,
            SuperOp::MinU,
            SuperOp::MaxU,
            SuperOp::SatAddU,
            SuperOp::SatSubU,
            SuperOp::SatAddS,
            SuperOp::SatSubS,
        ];
        const SHIFTED_OPS: &[SuperOp] = &[
            SuperOp::AddLsl,
            SuperOp::AddLsr,
            SuperOp::AddAsr,
            SuperOp::SubLsl,
            SuperOp::SubLsr,
            SuperOp::AndLsl,
            SuperOp::OrLsl,
            SuperOp::XorLsl,
            SuperOp::XorLsr,
        ];
        for (ai, &a) in bin_a_pool.iter().enumerate() {
            if (ai & 3) == 0 && (self.classes.len() >= self.max_classes || Instant::now() >= deadline) {
                return;
            }
            let a_depth = self.nodes[a].depth;
            for &b in bin_b_pool {
                let b_depth = self.nodes[b].depth;
                for &op in BIN_OPS {
                    if op.is_commutative() && b_depth == a_depth && b < a {
                        continue;
                    }
                    self.eval_and_try(op, a, b, 0, 0, 0, depth, bank);
                    // For non-commutative ops, also explore `(b, a)` when `b_depth < a_depth`.
                    if !op.is_commutative() && b_depth < a_depth {
                        self.eval_and_try(op, b, a, 0, 0, 0, depth, bank);
                    }
                }
                // ARM64 1-cycle shifted-register ALU + `Extr` (compact shift palette).
                for &s in shifts.iter().take(4) {
                    for &op in SHIFTED_OPS {
                        self.eval_and_try(op, a, b, 0, s, 0, depth, bank);
                    }
                    self.eval_and_try(SuperOp::Extr, a, b, 0, s, 0, depth, bank);
                }
            }
        }

        // 3. Ternary scalar ops (`MAdd`, `MSub`, `CSel`, `CSInc`, `CSInv`, `CSNeg`).
        const TERN_OPS: &[SuperOp] = &[
            SuperOp::MAdd,
            SuperOp::MSub,
            SuperOp::CSel,
            SuperOp::CSInc,
            SuperOp::CSInv,
            SuperOp::CSNeg,
        ];
        for &a in tern_pool {
            if self.classes.len() >= self.max_classes || Instant::now() >= deadline {
                return;
            }
            for &b in tern_pool {
                for &c in tern_pool {
                    if self.nodes[a].depth.max(self.nodes[b].depth).max(self.nodes[c].depth) + 1 != depth {
                        continue;
                    }
                    for &op in TERN_OPS {
                        if matches!(op, SuperOp::MAdd | SuperOp::MSub) && b < a {
                            continue;
                        }
                        self.eval_and_try(op, a, b, c, 0, 0, depth, bank);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_neon(
        &mut self,
        depth: u8,
        unary_pool: &[usize],
        bin_a_pool: &[usize],
        bin_b_pool: &[usize],
        tern_pool: &[usize],
        bank: &mut VecBank,
        deadline: Instant,
    ) {
        const NEON_UNARY: &[SuperOp] = &[
            SuperOp::VecAbs4S,
            SuperOp::VecAbs2D,
            SuperOp::VecNot,
            SuperOp::VecCnt,
            SuperOp::VecAddv16B,
            SuperOp::VecAddv4S,
        ];
        const NEON_SHIFTS: &[SuperOp] = &[
            SuperOp::VecShl4S,
            SuperOp::VecUShr4S,
            SuperOp::VecSShr4S,
            SuperOp::VecShl2D,
        ];
        const NEON_BIN: &[SuperOp] = &[
            SuperOp::VecAdd16B,
            SuperOp::VecAdd8H,
            SuperOp::VecAdd4S,
            SuperOp::VecAdd2D,
            SuperOp::VecSub16B,
            SuperOp::VecSub8H,
            SuperOp::VecSub4S,
            SuperOp::VecSub2D,
            SuperOp::VecMul4S,
            SuperOp::VecMul8H,
            SuperOp::VecSMin4S,
            SuperOp::VecSMax4S,
            SuperOp::VecUMin4S,
            SuperOp::VecUMax4S,
            SuperOp::VecSMin16B,
            SuperOp::VecSMax16B,
            SuperOp::VecUMin16B,
            SuperOp::VecUMax16B,
            SuperOp::VecCmEq16B,
            SuperOp::VecCmEq4S,
            SuperOp::VecCmGt4S,
            SuperOp::VecCmGt2D,
            SuperOp::VecAnd,
            SuperOp::VecOr,
            SuperOp::VecXor,
            SuperOp::VecBic,
            SuperOp::VecPmull,
        ];
        const NEON_TERN: &[SuperOp] = &[SuperOp::VecBsl, SuperOp::VecBit, SuperOp::VecBif, SuperOp::VecEor3];

        for &a in unary_pool {
            if self.classes.len() >= self.max_classes || Instant::now() >= deadline {
                return;
            }
            for &op in NEON_UNARY {
                self.eval_and_try(op, a, 0, 0, 0, 0, depth, bank);
            }
            for &s in &[1u64, 2, 4, 8, 16, 24, 31] {
                for &op in NEON_SHIFTS {
                    self.eval_and_try(op, a, 0, 0, s, 0, depth, bank);
                }
            }
        }
        for &a in bin_a_pool {
            if self.classes.len() >= self.max_classes || Instant::now() >= deadline {
                return;
            }
            let ad = self.nodes[a].depth;
            for &b in bin_b_pool {
                let bd = self.nodes[b].depth;
                for &op in NEON_BIN {
                    if op.is_commutative() && bd == ad && b < a {
                        continue;
                    }
                    self.eval_and_try(op, a, b, 0, 0, 0, depth, bank);
                    if !op.is_commutative() && bd < ad {
                        self.eval_and_try(op, b, a, 0, 0, 0, depth, bank);
                    }
                }
            }
        }
        for &a in tern_pool {
            if self.classes.len() >= self.max_classes || Instant::now() >= deadline {
                return;
            }
            for &b in tern_pool {
                for &c in tern_pool {
                    if self.nodes[a].depth.max(self.nodes[b].depth).max(self.nodes[c].depth) + 1 != depth {
                        continue;
                    }
                    for &op in NEON_TERN {
                        if op == SuperOp::VecEor3 && !(a <= b && b <= c) {
                            continue;
                        }
                        self.eval_and_try(op, a, b, c, 0, 0, depth, bank);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_and_try(
        &mut self,
        op: SuperOp,
        a: usize,
        b: usize,
        c: usize,
        imm: u64,
        imm_hi: u64,
        depth: u8,
        bank: &mut VecBank,
    ) -> Option<usize> {
        self.stats.candidates_evaluated += 1;
        let ar = op.arity();
        let info = AppleCostModel::op_info(op, self.ty, imm);
        let op_step = if self.cost_model.prefer_size {
            (info.words as u32) * 40 + (info.lat_x10 as u32) / 5
        } else {
            info.lat_x10 as u32 + (info.words as u32) * 2
        };
        let mut child_score = 0u32;
        if ar >= 1 {
            child_score = child_score.max(self.nodes[a].approx_score);
        }
        if ar >= 2 {
            child_score = child_score.max(self.nodes[b].approx_score);
        }
        if ar >= 3 {
            child_score = child_score.max(self.nodes[c].approx_score);
        }
        let approx_score = child_score.saturating_add(op_step);
        // Prune expressions already strictly worse than our best proven cost!
        if approx_score >= self.best_cost.score.saturating_add(40) {
            return None;
        }

        let si = SuperInst { op, a: 0, b: 1, c: 2, imm, imm_hi };
        let mut regs = [Val128::ZERO; 3];
        for v in 0..self.eval_vecs {
            if ar >= 1 {
                regs[0] = self.nodes[a].outputs[v];
            }
            if ar >= 2 {
                regs[1] = self.nodes[b].outputs[v];
            }
            if ar >= 3 {
                regs[2] = self.nodes[c].outputs[v];
            }
            self.scratch_out[v] = eval_super_inst(&si, &regs, self.ty);
        }
        let fp = semantic_fingerprint(&self.scratch_out[..self.eval_vecs]);

        // Check target match BEFORE dedup so even if target_fp is already registered we try cheaper DAGs!
        let hits_target = fp == self.target_fp;

        if !hits_target {
            if let Some(&existing) = self.classes.get(&fp) {
                if self.nodes[existing].approx_score <= approx_score {
                    self.stats.collapsed_duplicates += 1;
                    return Some(existing);
                }
            }
        }

        let outs = self.scratch_out[..self.eval_vecs].to_vec();
        let nid = self.register_node(NodeKind::Op { op, a, b, c, imm, imm_hi }, depth, approx_score, outs, fp);
        if hits_target {
            self.verify_node(nid, bank);
        }
        Some(nid)
    }

    fn register_node(
        &mut self,
        kind: NodeKind,
        depth: u8,
        approx_score: u32,
        outputs: Vec<Val128>,
        fp: u128,
    ) -> usize {
        if let Some(&existing) = self.classes.get(&fp) {
            if self.nodes[existing].approx_score <= approx_score {
                self.stats.collapsed_duplicates += 1;
                return existing;
            }
        }
        let id = self.nodes.len();
        self.nodes.push(SemNode { kind, depth, approx_score, outputs, fp });
        self.classes.insert(fp, id);
        while self.levels.len() <= depth as usize {
            self.levels.push(Vec::new());
        }
        self.levels[depth as usize].push(id);
        id
    }

    /// Reconstructs the shared-subexpression DAG rooted at `root_id` into a compact [`SuperProg`].
    fn materialize(&self, root_id: usize) -> Option<SuperProg> {
        let mut node_to_reg: FxMap<usize, u8> = FxMap::default();
        let mut insts: Vec<SuperInst> = Vec::new();
        let n_in = self.spec.n_inputs;

        fn dfs(
            nodes: &[SemNode],
            id: usize,
            n_in: u8,
            max_ops: usize,
            map: &mut FxMap<usize, u8>,
            insts: &mut Vec<SuperInst>,
        ) -> Option<u8> {
            if let Some(&r) = map.get(&id) {
                return Some(r);
            }
            match &nodes[id].kind {
                NodeKind::Input(i) => {
                    map.insert(id, *i);
                    Some(*i)
                }
                NodeKind::Op { op, a, b, c, imm, imm_hi } => {
                    let ar = op.arity();
                    let ra = if ar >= 1 { dfs(nodes, *a, n_in, max_ops, map, insts)? } else { 0 };
                    let rb = if ar >= 2 { dfs(nodes, *b, n_in, max_ops, map, insts)? } else { 0 };
                    let rc = if ar >= 3 { dfs(nodes, *c, n_in, max_ops, map, insts)? } else { 0 };
                    if insts.len() >= max_ops {
                        return None;
                    }
                    let dst = n_in + insts.len() as u8;
                    insts.push(SuperInst { op: *op, a: ra, b: rb, c: rc, imm: *imm, imm_hi: *imm_hi });
                    map.insert(id, dst);
                    Some(dst)
                }
            }
        }

        let out_reg = dfs(&self.nodes, root_id, n_in, self.max_ops, &mut node_to_reg, &mut insts)?;
        let prog = SuperProg::new(self.ty, n_in, insts, out_reg).dce();
        prog.is_valid().then_some(prog)
    }

    fn verify_node(&mut self, node_id: usize, bank: &mut VecBank) {
        let Some(cand) = self.materialize(node_id) else {
            return;
        };
        let cost = self.cost_model.cost(&cand);
        if !cost.is_strictly_better_than(self.best_cost) {
            return;
        }
        if !matches_bank(&cand, bank) {
            return;
        }
        self.stats.prover_calls += 1;
        match cegis_verify_and_refine(&self.spec, &cand, bank, self.sat_budget) {
            SuperProveResult::Proven => {
                self.stats.prover_proven += 1;
                self.best_cost = cost;
                self.best_prog = Some(cand);
            }
            SuperProveResult::Counterexample(_) => {
                self.stats.counterexamples_found += 1;
                self.resync_bank(bank);
            }
            SuperProveResult::Unknown => {}
        }
    }
}

/// One-shot convenience entry point running [`ObsEquivEngine`] for `cfg.budget_ms`.
pub fn search_obs_equiv(spec: &SuperProg, bank: &mut VecBank, cfg: &ObsEquivCfg) -> ObsEquivReport {
    let deadline = Instant::now() + Duration::from_millis(cfg.budget_ms.max(1));
    let mut eng = ObsEquivEngine::new(spec, bank, cfg);
    eng.run_until(bank, cfg.max_depth, deadline)
}

fn build_shift_palette(spec: &SuperProg) -> Vec<u64> {
    let bits = spec.ty.bits().min(64) as u64;
    let sm = spec.ty.shift_mask() as u64;
    let mut out: Vec<u64> = Vec::with_capacity(16);
    let mut push = |s: u64| {
        let s = s & sm;
        if s > 0 && s < bits && !out.contains(&s) {
            out.push(s);
        }
    };
    for inst in &spec.insts {
        match inst.op {
            SuperOp::ShlImm
            | SuperOp::LShrImm
            | SuperOp::AShrImm
            | SuperOp::RorImm
            | SuperOp::Extr
            | SuperOp::AddLsl
            | SuperOp::AddLsr
            | SuperOp::AddAsr
            | SuperOp::SubLsl
            | SuperOp::SubLsr
            | SuperOp::SubAsr
            | SuperOp::AndLsl
            | SuperOp::AndLsr
            | SuperOp::OrLsl
            | SuperOp::OrLsr
            | SuperOp::XorLsl
            | SuperOp::XorLsr => push(inst.imm),
            SuperOp::Ubfx | SuperOp::Sbfx | SuperOp::Bfi => {
                push(inst.bf_lsb() as u64);
                push(inst.bf_width() as u64);
            }
            _ => {}
        }
    }
    for s in [1u64, 2, 3, 4, 7, 8, 15, 16, 24, 31, 32, 48, 63] {
        push(s);
    }
    out
}

fn build_bitfield_palette(spec: &SuperProg) -> Vec<(u8, u8)> {
    let bits = spec.ty.bits().min(64) as u8;
    let mut out: Vec<(u8, u8)> = Vec::new();
    let mut push = |lsb: u8, fw: u8| {
        if lsb < bits && fw >= 1 && (lsb as u16) + (fw as u16) <= (bits as u16) && !out.contains(&(lsb, fw)) {
            out.push((lsb, fw));
        }
    };
    for inst in &spec.insts {
        if matches!(inst.op, SuperOp::Ubfx | SuperOp::Sbfx | SuperOp::Bfi) {
            push(inst.bf_lsb() as u8, inst.bf_width() as u8);
        }
    }
    for &lsb in &[0u8, 1, 4, 8, 16, 24, 32] {
        for &fw in &[1u8, 4, 8, 16, 24, 32] {
            push(lsb, fw);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{SuperProveResult, prove_super_equiv};

    #[test]
    fn obs_equiv_synthesizes_bic_and_neon_bsl_with_semantic_collapse() {
        // 1. Scalar `a & !b` built via `Not(b); And(a, t)` -> collapses to 1-op `Bic(a, b)`!
        let spec = SuperProg::new(
            SuperType::I64,
            2,
            vec![SuperInst::unary(SuperOp::Not, 1), SuperInst::binary(SuperOp::And, 0, 2)],
            3,
        );
        let mut bank = VecBank::generate_for(&spec, 64, 17);
        let cfg = ObsEquivCfg { budget_ms: 400, max_ops: 6, max_depth: 2, ..ObsEquivCfg::default() };
        let rep = search_obs_equiv(&spec, &mut bank, &cfg);
        let (best, cost) = rep.best.expect("obs_equiv must synthesize Bic");
        assert!(cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&spec)));
        assert_eq!(best.insts.len(), 1);
        assert_eq!(best.insts[0].op, SuperOp::Bic);
        assert!(rep.collapsed_duplicates > 0, "observational equivalence must collapse semantic duplicates");
        assert_eq!(prove_super_equiv(&spec, &best, cfg.sat_conflict_budget), SuperProveResult::Proven);

        // 2. 128-bit NEON `(a & b) | (!a & c)` -> collapses to 1-op `VecBsl(a, b, c)`!
        let neon_spec = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::binary(SuperOp::VecAnd, 0, 1),
                SuperInst::binary(SuperOp::VecBic, 2, 0),
                SuperInst::binary(SuperOp::VecOr, 3, 4),
            ],
            5,
        );
        let mut nbank = VecBank::generate_for(&neon_spec, 64, 29);
        let ncfg = ObsEquivCfg { budget_ms: 500, max_ops: 6, max_depth: 2, ..ObsEquivCfg::default() };
        let nrep = search_obs_equiv(&neon_spec, &mut nbank, &ncfg);
        let (nbest, ncost) = nrep.best.expect("obs_equiv must synthesize VecBsl");
        assert!(ncost.is_strictly_better_than(AppleCostModel::SPEED.cost(&neon_spec)));
        assert_eq!(nbest.insts.len(), 1);
        assert_eq!(nbest.insts[0].op, SuperOp::VecBsl);
        assert_eq!(prove_super_equiv(&neon_spec, &nbest, ncfg.sat_conflict_budget), SuperProveResult::Proven);
    }
}
