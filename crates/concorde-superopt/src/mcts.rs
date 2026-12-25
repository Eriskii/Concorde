//! AlphaDev-style PUCT Monte Carlo Tree Search over Apple Silicon ARM64 & 128-bit NEON sequences.
//!
//! Builds straight-line [`SuperProg`]s step-by-step using:
//! - **PUCT selection** blending mean & max backed-up value (`0.6 * Q_mean + 0.4 * Q_max + c_puct * P * sqrt(N) / (1 + n)`)
//! - **Progressive widening** (`k_max = ceil(c_pw * N^alpha)`) to tame high-arity ARM64/NEON action spaces
//! - **Online-learned op-bigram priors** ([`OpBigramPrior`]) seeded with ARM64/NEON idioms and reinforced by every
//!   proven or low-distance discovery across hours-long runs
//! - **Observational-equivalence sibling pruning** (never expands two semantically identical child actions)
//! - **Formal CEGIS verification** via [`crate::prover::cegis_verify_and_refine`] on every zero-distance candidate.

use std::time::{Duration, Instant};

use concorde_cpu::FxSet;

use crate::gpu_eval::{
    GPU_MIN_BATCH, GpuScore, GpuSuperCand, N_FAST_VECS, SharedEvaluator, score_super_batch_unlocked,
};
use crate::isa::{
    AppleCost, AppleCostModel, MAX_CONST_POOL, MAX_SUPER_OPS, MAX_SUPER_REGS, NEON_SEARCH_OPS,
    SCALAR_SEARCH_OPS, SuperArch, SuperInst, SuperOp, SuperProg, SuperType, Val128, VecBank,
    X64_SCALAR_SEARCH_OPS, eval_super_inst, matches_bank, pack_super_insts, pack_super_vecs,
    semantic_fingerprint, unpack_super_cand,
};
use crate::synth::{SuperProveResult, cegis_verify_and_refine, extract_magic_constants, extract_neon_constants};

/// Configuration for [`MctsEngine`] and [`search_mcts`].
#[derive(Clone, Debug)]
pub struct MctsCfg {
    /// Wall-clock budget in milliseconds for one search slice.
    pub budget_ms: u64,
    /// Maximum length of synthesized programs (`1..=MAX_SUPER_OPS`).
    pub max_ops: usize,
    /// Maximum MCTS tree nodes retained before recycling low-value branches.
    pub max_nodes: usize,
    /// PUCT exploration constant `c_puct` (AlphaDev default ~1.4).
    pub c_puct: f64,
    /// Progressive widening multiplier (`children_cap = ceil(pw_c * visits^pw_alpha)`).
    pub pw_c: f64,
    /// Progressive widening exponent (`0.4..0.65`).
    pub pw_alpha: f64,
    /// Fast evaluation vector slice length (`<= bank.len()`).
    pub eval_vecs: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Apple Silicon cost model (`SPEED` or `SIZE`).
    pub cost_model: AppleCostModel,
    /// CDCL SAT conflict budget.
    pub sat_conflict_budget: u32,
}

impl Default for MctsCfg {
    fn default() -> Self {
        Self {
            budget_ms: 100,
            max_ops: 8,
            max_nodes: 32_768,
            c_puct: 1.45,
            pw_c: 2.5,
            pw_alpha: 0.55,
            eval_vecs: 32,
            seed: 0xA1FA_DE70_2026_0001,
            cost_model: AppleCostModel::SPEED,
            sat_conflict_budget: crate::prover::DEFAULT_CONFLICT_BUDGET,
        }
    }
}

/// Telemetry & result returned by [`MctsEngine`].
#[derive(Clone, Debug, Default)]
pub struct MctsReport {
    pub best: Option<(SuperProg, AppleCost)>,
    pub simulations: u64,
    pub nodes_expanded: usize,
    pub best_distance: u64,
    pub prover_calls: usize,
    pub prover_proven: usize,
    pub counterexamples_found: usize,
}

/// Online-learned op-bigram transition policy `P(next_op | prev_op)` for ARM64 & NEON synthesis.
#[derive(Clone, Debug)]
pub struct OpBigramPrior {
    /// Unigram prior weights for the first instruction (`[SuperOp::COUNT]`).
    root: [f32; SuperOp::COUNT],
    /// Bigram transition weights `bigram[prev_op][next_op]`.
    bigram: Vec<[f32; SuperOp::COUNT]>,
}

impl Default for OpBigramPrior {
    fn default() -> Self {
        Self::new_seeded()
    }
}

impl OpBigramPrior {
    /// Creates an ARM64/NEON domain-seeded op-bigram prior table.
    pub fn new_seeded() -> Self {
        let mut p = Self {
            root: [1.0; SuperOp::COUNT],
            bigram: vec![[1.0; SuperOp::COUNT]; SuperOp::COUNT],
        };
        use SuperOp::*;
        // Boost universally high-yield root ops.
        for &op in &[
            Add, Sub, Mul, And, Or, Xor, Bic, Orn, Eon, Neg, Not, AddImm, SubImm, AndImm, OrImm, XorImm, ShlImm,
            LShrImm, AShrImm, RorImm, AddLsl, SubLsl, Ubfx, Sbfx, Clz, Ctz, Rbit, Rev64, MinS, MaxS, MinU, MaxU,
            ICmpEq, ICmpSLt, ICmpULt, VecAdd4S, VecSub4S, VecMul4S, VecAnd, VecOr, VecXor, VecBic, VecBsl, VecEor3,
            VecSMin4S, VecSMax4S, VecCmGt4S, VecCmEq16B, VecCnt,
        ] {
            p.root[op as usize] = 3.0;
        }
        // Classic ARM64 / Hacker's Delight / Granlund-Montgomery / Minotaur NEON bigrams.
        let pairs: &[(SuperOp, &[SuperOp], f32)] = &[
            (Sub, &[And, Xor, Or, Bic, AShrImm, LShrImm, Add, Clz], 4.0),
            (Add, &[And, Xor, Bic, LShrImm, AShrImm, AddLsl, Sub], 3.5),
            (AShrImm, &[Xor, Sub, Add, And, Bic], 4.5),
            (LShrImm, &[Or, Xor, Add, AddLsr, AndImm, Sub, MSub], 4.0),
            (ShlImm, &[Or, Add, Sub, Xor, LShrImm, AShrImm], 3.5),
            (Mul, &[Add, Sub, LShrImm, AShrImm, MAdd, MSub, Xor], 3.5),
            (UMulH, &[LShrImm, Add, Sub, AddLsr, MSub], 5.0),
            (SMulH, &[Add, AShrImm, AddLsr, MSub], 5.0),
            (ICmpEq, &[CSel, CSInc, CSInv, CSNeg, And, Xor], 5.0),
            (ICmpNe, &[CSel, CSInc, CSInv, CSNeg, And, Xor], 5.0),
            (ICmpSLt, &[CSel, CSInc, CSInv, CSNeg, Neg], 5.0),
            (ICmpULt, &[CSel, CSInc, CSInv, CSNeg, Neg], 5.0),
            (ICmpEq0, &[CSel, CSInc, CSInv, CSNeg], 5.0),
            (ICmpSGe0, &[CSel, CSInc, CSInv, CSNeg], 5.0),
            (AndImm, &[Or, Add, Xor, ShlImm, LShrImm, Bfi], 3.5),
            (Rbit, &[Clz, Sub, LShrImm], 4.5),
            (Clz, &[SubImm, AddImm, LShrImm, Xor], 4.0),
            (VecCmGt4S, &[VecBsl, VecBit, VecBif, VecAnd, VecXor, VecBic], 5.0),
            (VecCmGt2D, &[VecBsl, VecBit, VecBif, VecAnd, VecXor, VecBic], 5.0),
            (VecCmEq16B, &[VecBsl, VecBit, VecBif, VecAnd, VecAddv16B], 5.0),
            (VecCmEq4S, &[VecBsl, VecBit, VecBif, VecAnd, VecAddv4S], 5.0),
            (VecCnt, &[VecAddv16B, VecAdd16B], 5.5),
            (VecAnd, &[VecOr, VecXor, VecEor3, VecAdd4S], 3.5),
            (VecXor, &[VecAnd, VecOr, VecEor3, VecShl4S, VecUShr4S], 3.5),
        ];
        for &(prev, nexts, w) in pairs {
            for &nxt in nexts {
                p.bigram[prev as usize][nxt as usize] = w;
            }
        }
        p
    }

    /// Online policy update: reinforces op bigrams observed in a proven or high-value program.
    pub fn learn_from_program(&mut self, prog: &SuperProg, reward: f32) {
        let r = reward.clamp(0.05, 5.0);
        for (idx, inst) in prog.insts.iter().enumerate() {
            let cur = inst.op as usize;
            if idx == 0 {
                self.root[cur] = (self.root[cur] + r).min(64.0);
            } else {
                let prev = prog.insts[idx - 1].op as usize;
                self.bigram[prev][cur] = (self.bigram[prev][cur] + r).min(64.0);
            }
        }
    }

    #[inline]
    pub fn weight(&self, prev: Option<SuperOp>, next: SuperOp) -> f32 {
        match prev {
            None => self.root[next as usize],
            Some(p) => self.bigram[p as usize][next as usize],
        }
    }
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 { 0 } else { (self.next_u64() as usize) % bound }
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

struct MctsNode {
    inst: Option<SuperInst>,
    depth: u8,
    visits: u32,
    total_value: f64,
    max_value: f64,
    prior: f32,
    children: Vec<usize>,
    /// Semantic fingerprints of already-expanded child actions (dedups equivalent siblings).
    child_fps: FxSet<u128>,
    /// Cached output vector of the register written by `inst` (empty for root).
    out_vals: Vec<Val128>,
    /// Distance of `out_vals` to `bank.expected[..eval_vecs]`.
    dist: u64,
}

/// Incremental AlphaDev-style PUCT MCTS synthesizer.
pub struct MctsEngine {
    spec: SuperProg,
    ty: SuperType,
    cfg: MctsCfg,
    eval_vecs: usize,
    best_cost: AppleCost,
    best_prog: Option<SuperProg>,
    best_dist: u64,
    nodes: Vec<MctsNode>,
    pub prior: OpBigramPrior,
    scalar_imms: Vec<u64>,
    neon_consts: Vec<Val128>,
    shifts: Vec<u64>,
    palette: Vec<SuperOp>,
    rng: Rng,
    pub stats: MctsReport,
}

impl MctsEngine {
    pub fn new(spec: &SuperProg, bank: &VecBank, cfg: MctsCfg) -> Self {
        let clean = spec.dce();
        let best_cost = cfg.cost_model.cost(&clean);
        let eval_vecs = cfg.eval_vecs.clamp(8, bank.len().max(1)).min(bank.len().max(1));
        let scalar_imms = extract_magic_constants(&clean, bank);
        let neon_consts = extract_neon_constants(&clean, bank);
        let shifts = collect_shifts(&clean);
        let palette: Vec<SuperOp> = if clean.ty.is_vec() {
            let mut v = NEON_SEARCH_OPS.to_vec();
            v.push(SuperOp::ConstVec);
            v
        } else {
            let base = match cfg.cost_model.arch {
                SuperArch::Arm64 => SCALAR_SEARCH_OPS,
                SuperArch::X86_64 => X64_SCALAR_SEARCH_OPS,
            };
            let mut v = base.to_vec();
            v.push(SuperOp::Const);
            v
        };
        let mut prior = OpBigramPrior::new_seeded();
        // Lightly bias toward ops already appearing in `spec` (preserves domain focus without locking in).
        prior.learn_from_program(&clean, 0.4);

        let root = MctsNode {
            inst: None,
            depth: 0,
            visits: 0,
            total_value: 0.0,
            max_value: 0.0,
            prior: 1.0,
            children: Vec::new(),
            child_fps: FxSet::default(),
            out_vals: Vec::new(),
            dist: u64::MAX,
        };
        let mut eng = Self {
            ty: clean.ty,
            spec: clean,
            eval_vecs,
            best_cost,
            best_prog: None,
            best_dist: u64::MAX,
            nodes: vec![root],
            prior,
            scalar_imms,
            neon_consts,
            shifts,
            palette,
            rng: Rng::new(cfg.seed),
            cfg,
            stats: MctsReport { best_distance: u64::MAX, ..MctsReport::default() },
        };
        // Seed root `child_fps` with input fingerprints so MCTS doesn't waste actions re-computing inputs.
        for i in 0..(eng.spec.n_inputs as usize) {
            let mut iv = Vec::with_capacity(eng.eval_vecs);
            for v in 0..eng.eval_vecs {
                iv.push(bank.inputs[v][i].mask_for(eng.ty));
            }
            let fp = semantic_fingerprint(&iv);
            eng.nodes[0].child_fps.insert(fp);
        }
        eng
    }

    /// Widens the search depth / node cap (for hours-long portfolio scaling).
    pub fn widen(&mut self, new_max_ops: usize, new_max_nodes: usize) {
        self.cfg.max_ops = new_max_ops.clamp(self.cfg.max_ops, MAX_SUPER_OPS);
        self.cfg.max_nodes = new_max_nodes.max(self.cfg.max_nodes);
    }

    /// Runs PUCT MCTS rollouts until `deadline` and returns updated telemetry + best proven program (CPU path).
    pub fn run_until(&mut self, bank: &mut VecBank, deadline: Instant) -> MctsReport {
        self.run_until_with_gpu(bank, deadline, None)
    }

    /// Runs PUCT MCTS rollouts until `deadline`, routing batched multi-step frontier rollouts (`4,096`
    /// candidates/burst) onto the shared Metal GPU `ScoreSlot` ring when `gpu` is active (`eval_vecs <= N_FAST_VECS`)
    /// and falling back seamlessly to CPU otherwise.
    pub fn run_until_with_gpu(
        &mut self,
        bank: &mut VecBank,
        deadline: Instant,
        gpu: Option<&SharedEvaluator>,
    ) -> MctsReport {
        self.eval_vecs = self.eval_vecs.min(bank.len().max(1));
        let max_depth = self.cfg.max_ops.clamp(1, MAX_SUPER_OPS) as u8;

        if self.eval_vecs <= N_FAST_VECS
            && let Some(gpu_ref) = gpu
            && gpu_ref.lock().is_ok_and(|mut ev| ev.has_gpu())
        {
            return self.run_gpu_batched_until(bank, max_depth, deadline, gpu_ref);
        }

        // Reusable prefix register matrix `[reg][vec]` reconstructed along the selected tree path.
        let mut reg_vals: Vec<Vec<Val128>> = Vec::with_capacity(MAX_SUPER_REGS);
        let mut path_insts: Vec<SuperInst> = Vec::with_capacity(MAX_SUPER_OPS);
        let mut path_nodes: Vec<usize> = Vec::with_capacity(MAX_SUPER_OPS + 1);

        let mut iter = 0u64;
        while (iter & 31) != 0 || Instant::now() < deadline {
            iter += 1;
            self.stats.simulations += 1;

            // 1. SELECTION: descend tree via PUCT until hitting a node eligible for progressive widening or leaf.
            path_nodes.clear();
            path_insts.clear();
            let mut cur = 0usize;
            path_nodes.push(cur);

            while self.nodes[cur].depth < max_depth {
                let n_vis = self.nodes[cur].visits;
                let pw_cap = ((self.cfg.pw_c * ((n_vis.max(1) as f64).powf(self.cfg.pw_alpha))).ceil() as usize).max(2);
                if (self.nodes[cur].children.len() < pw_cap && self.nodes.len() < self.cfg.max_nodes)
                    || self.nodes[cur].children.is_empty()
                {
                    break;
                }
                let next = self.select_puct_child(cur);
                cur = next;
                path_nodes.push(cur);
                if let Some(inst) = self.nodes[cur].inst {
                    path_insts.push(inst);
                }
            }

            // Build register values along `path_nodes` (O(depth * eval_vecs), zero re-evaluation!).
            self.load_prefix_regs(&path_nodes, bank, &mut reg_vals);

            // 2. EXPANSION: sample a novel semantically-distinct child instruction under `cur`.
            let leaf = if self.nodes[cur].depth < max_depth && self.nodes.len() < self.cfg.max_nodes {
                if let Some(child_id) = self.expand_one_child(cur, &path_insts, &reg_vals, bank) {
                    path_nodes.push(child_id);
                    if let Some(inst) = self.nodes[child_id].inst {
                        path_insts.push(inst);
                    }
                    reg_vals.push(self.nodes[child_id].out_vals.clone());
                    child_id
                } else {
                    cur
                }
            } else {
                cur
            };

            // 3. EVALUATION & SHORT GUIDED ROLLOUT (1..=2 lookahead steps to estimate subtree potential).
            let mut leaf_dist = self.nodes[leaf].dist;
            if leaf_dist == 0 {
                let out_reg = self.spec.n_inputs + (path_insts.len() as u8) - 1;
                let cand = SuperProg::new(self.ty, self.spec.n_inputs, path_insts.clone(), out_reg);
                self.try_verify_candidate(cand, bank);
            }

            let mut rollout_best_dist = leaf_dist;
            let rem_steps = (max_depth.saturating_sub(self.nodes[leaf].depth) as usize).min(2);
            if rem_steps > 0 && leaf_dist > 0 {
                let mut r_insts = path_insts.clone();
                let mut r_regs = reg_vals.clone();
                let mut prev_op = r_insts.last().map(|i| i.op);
                for _ in 0..rem_steps {
                    let n_regs = r_regs.len() as u8;
                    let (inst, _prior) = self.sample_action(prev_op, n_regs);
                    let outs = self.eval_inst_on_regs(&inst, &r_regs);
                    let d = self.dist_to_expected(&outs, bank);
                    r_insts.push(inst);
                    r_regs.push(outs);
                    prev_op = Some(inst.op);
                    if d < rollout_best_dist {
                        rollout_best_dist = d;
                    }
                    if d == 0 {
                        let out_reg = (r_regs.len() - 1) as u8;
                        let cand = SuperProg::new(self.ty, self.spec.n_inputs, r_insts.clone(), out_reg);
                        self.try_verify_candidate(cand, bank);
                        break;
                    }
                }
            }

            leaf_dist = leaf_dist.min(rollout_best_dist);
            if leaf_dist < self.best_dist {
                self.best_dist = leaf_dist;
                self.stats.best_distance = leaf_dist;
                if !path_insts.is_empty() {
                    let tmp = SuperProg::new(self.ty, self.spec.n_inputs, path_insts.clone(), self.spec.n_inputs + path_insts.len() as u8 - 1);
                    self.prior.learn_from_program(&tmp, 0.25);
                }
            }

            // Smooth normalized reward in `[0, 1]` favoring both low Hamming+arith distance and compact depth.
            let scale = (self.eval_vecs as f64) * (self.ty.bits() as f64) * 0.5;
            let dist_val = 1.0 / (1.0 + (leaf_dist as f64) / scale.max(1.0));
            let depth_bonus = 1.0 - 0.02 * (self.nodes[leaf].depth as f64);
            let value = (dist_val * depth_bonus.max(0.5)).clamp(0.0, 1.0);

            // 4. BACKPROPAGATION along `path_nodes`.
            for &nid in &path_nodes {
                let node = &mut self.nodes[nid];
                node.visits = node.visits.saturating_add(1);
                node.total_value += value;
                if value > node.max_value {
                    node.max_value = value;
                }
            }
        }

        self.stats.nodes_expanded = self.nodes.len();
        self.stats.best = self.best_prog.as_ref().map(|p| (p.clone(), self.best_cost));
        self.stats.clone()
    }

    fn run_gpu_batched_until(
        &mut self,
        bank: &mut VecBank,
        max_depth: u8,
        deadline: Instant,
        gpu_ref: &SharedEvaluator,
    ) -> MctsReport {
        let mut const_pool = [Val128::ZERO; MAX_CONST_POOL];
        if self.ty.is_scalar() {
            for (slot, &c) in const_pool.iter_mut().zip(self.scalar_imms.iter()) {
                *slot = Val128::from_u64(c);
            }
        } else {
            for (slot, &v) in const_pool.iter_mut().zip(self.neon_consts.iter()) {
                *slot = v;
            }
        }
        let mut gpu_vecs = pack_super_vecs(bank, &const_pool, self.eval_vecs);

        const FRONTIER_PATHS: usize = 64;
        const ROLLOUTS_PER_PATH: usize = 64; // 64 * 64 = 4,096 rollouts/burst (~0.6ms on Metal GPU!)
        let mut gpu_cands: Vec<GpuSuperCand> = Vec::with_capacity(FRONTIER_PATHS * ROLLOUTS_PER_PATH);
        let mut cand_owner: Vec<usize> = Vec::with_capacity(FRONTIER_PATHS * ROLLOUTS_PER_PATH);
        let mut gpu_scores: Vec<GpuScore> = Vec::with_capacity(FRONTIER_PATHS * ROLLOUTS_PER_PATH);

        let mut reg_vals: Vec<Vec<Val128>> = Vec::with_capacity(MAX_SUPER_REGS);
        let mut frontier_paths: Vec<(Vec<usize>, Vec<SuperInst>, u64)> = Vec::with_capacity(FRONTIER_PATHS);
        let mut r_insts: Vec<SuperInst> = Vec::with_capacity(MAX_SUPER_OPS);
        let mut seen_zero: FxSet<u64> = FxSet::default();
        let mut zero_hits: Vec<SuperProg> = Vec::with_capacity(16);

        let scale = (self.eval_vecs as f64) * (self.ty.bits() as f64) * 0.5;
        let n_in = self.spec.n_inputs;

        while Instant::now() < deadline {
            frontier_paths.clear();
            gpu_cands.clear();
            cand_owner.clear();

            for pi in 0..FRONTIER_PATHS {
                let mut path_nodes: Vec<usize> = Vec::with_capacity(max_depth as usize + 1);
                let mut path_insts: Vec<SuperInst> = Vec::with_capacity(max_depth as usize);
                let mut cur = 0usize;
                path_nodes.push(cur);

                while self.nodes[cur].depth < max_depth {
                    let n_vis = self.nodes[cur].visits;
                    let pw_cap = ((self.cfg.pw_c * ((n_vis.max(1) as f64).powf(self.cfg.pw_alpha))).ceil() as usize).max(2);
                    if (self.nodes[cur].children.len() < pw_cap && self.nodes.len() < self.cfg.max_nodes)
                        || self.nodes[cur].children.is_empty()
                    {
                        break;
                    }
                    cur = self.select_puct_child(cur);
                    path_nodes.push(cur);
                    if let Some(inst) = self.nodes[cur].inst {
                        path_insts.push(inst);
                    }
                }

                self.load_prefix_regs(&path_nodes, bank, &mut reg_vals);
                let leaf = if self.nodes[cur].depth < max_depth && self.nodes.len() < self.cfg.max_nodes {
                    if let Some(child_id) = self.expand_one_child(cur, &path_insts, &reg_vals, bank) {
                        path_nodes.push(child_id);
                        if let Some(inst) = self.nodes[child_id].inst {
                            path_insts.push(inst);
                        }
                        child_id
                    } else {
                        cur
                    }
                } else {
                    cur
                };

                let leaf_dist = self.nodes[leaf].dist;
                if leaf_dist == 0 && !path_insts.is_empty() {
                    let out_reg = n_in + (path_insts.len() as u8) - 1;
                    let cand = SuperProg::new(self.ty, n_in, path_insts.clone(), out_reg);
                    let ce_b = self.stats.counterexamples_found;
                    self.try_verify_candidate(cand, bank);
                    if self.stats.counterexamples_found > ce_b {
                        self.eval_vecs = self.eval_vecs.min(bank.len().max(1));
                        gpu_vecs = pack_super_vecs(bank, &const_pool, self.eval_vecs);
                    }
                }

                let rem_steps = (max_depth.saturating_sub(self.nodes[leaf].depth) as usize).min(3);
                if rem_steps > 0 && leaf_dist > 0 {
                    for rk in 0..ROLLOUTS_PER_PATH {
                        r_insts.clear();
                        r_insts.extend_from_slice(&path_insts);
                        let steps = 1 + (rk % rem_steps);
                        let mut prev_op = r_insts.last().map(|i| i.op);
                        for _ in 0..steps {
                            if r_insts.len() >= MAX_SUPER_OPS {
                                break;
                            }
                            let n_regs = n_in + r_insts.len() as u8;
                            let (inst, _) = self.sample_action(prev_op, n_regs);
                            prev_op = Some(inst.op);
                            r_insts.push(inst);
                        }
                        if !r_insts.is_empty() {
                            let out_reg = n_in + r_insts.len() as u8 - 1;
                            if let Some(gc) = pack_super_insts(self.ty, &r_insts, out_reg, &const_pool) {
                                gpu_cands.push(gc);
                                cand_owner.push(pi);
                            }
                        }
                    }
                }
                frontier_paths.push((path_nodes, path_insts, leaf_dist));
            }

            // Score all packed PUCT rollout continuations on the Metal GPU ring without holding mutex during wait!
            let mut path_best_dist: Vec<u64> = frontier_paths.iter().map(|p| p.2).collect();
            seen_zero.clear();
            zero_hits.clear();
            if gpu_cands.len() >= GPU_MIN_BATCH {
                score_super_batch_unlocked(gpu_ref, &gpu_cands, &gpu_vecs, &mut gpu_scores);
                self.stats.simulations += gpu_scores.len() as u64;
                for (gi, (&owner, &sc)) in cand_owner.iter().zip(gpu_scores.iter()).enumerate() {
                    let d = sc.bit_err as u64;
                    if d < path_best_dist[owner] {
                        path_best_dist[owner] = d;
                    }
                    if sc.vec_mismatches == 0
                        && let Some(cand) = unpack_super_cand(&gpu_cands[gi], self.ty, n_in, &const_pool)
                    {
                        let h = cand.canonical_hash();
                        if seen_zero.insert(h) {
                            zero_hits.push(cand);
                        }
                    }
                }
            } else {
                self.stats.simulations += frontier_paths.len() as u64;
            }

            // Backpropagate GPU rollout distances up each frontier path & reinforce bigram prior.
            for (pi, (path_nodes, path_insts, _)) in frontier_paths.iter().enumerate() {
                let d = path_best_dist[pi];
                let leaf = *path_nodes.last().unwrap_or(&0);
                if d < self.best_dist {
                    self.best_dist = d;
                    self.stats.best_distance = d;
                    if !path_insts.is_empty() {
                        let tmp = SuperProg::new(self.ty, n_in, path_insts.clone(), n_in + path_insts.len() as u8 - 1);
                        self.prior.learn_from_program(&tmp, 0.25);
                    }
                }
                let dist_val = 1.0 / (1.0 + (d as f64) / scale.max(1.0));
                let depth_bonus = 1.0 - 0.02 * (self.nodes[leaf].depth as f64);
                let value = (dist_val * depth_bonus.max(0.5)).clamp(0.0, 1.0);
                for &nid in path_nodes {
                    let node = &mut self.nodes[nid];
                    node.visits = node.visits.saturating_add(1);
                    node.total_value += value;
                    if value > node.max_value {
                        node.max_value = value;
                    }
                }
            }

            // Formally CEGIS/CDCL-SAT verify every unique zero-mismatch GPU rollout hit!
            let ce_before = self.stats.counterexamples_found;
            for cand in zero_hits.drain(..) {
                if Instant::now() >= deadline {
                    break;
                }
                self.try_verify_candidate(cand, bank);
            }
            if self.stats.counterexamples_found > ce_before {
                self.eval_vecs = self.eval_vecs.min(bank.len().max(1));
                gpu_vecs = pack_super_vecs(bank, &const_pool, self.eval_vecs);
            }
        }

        self.stats.nodes_expanded = self.nodes.len();
        self.stats.best = self.best_prog.as_ref().map(|p| (p.clone(), self.best_cost));
        self.stats.clone()
    }

    fn select_puct_child(&self, parent_id: usize) -> usize {
        let parent = &self.nodes[parent_id];
        let sqrt_n = (parent.visits.max(1) as f64).sqrt();
        let mut best_child = parent.children[0];
        let mut best_score = f64::NEG_INFINITY;
        for &cid in &parent.children {
            let c = &self.nodes[cid];
            let q = if c.visits == 0 {
                0.5
            } else {
                0.6 * (c.total_value / (c.visits as f64)) + 0.4 * c.max_value
            };
            let u = self.cfg.c_puct * (c.prior as f64) * sqrt_n / (1.0 + (c.visits as f64));
            let s = q + u;
            if s > best_score {
                best_score = s;
                best_child = cid;
            }
        }
        best_child
    }

    fn load_prefix_regs(&self, path_nodes: &[usize], bank: &VecBank, reg_vals: &mut Vec<Vec<Val128>>) {
        reg_vals.clear();
        let n_in = self.spec.n_inputs as usize;
        for i in 0..n_in {
            let mut v = Vec::with_capacity(self.eval_vecs);
            for row in 0..self.eval_vecs {
                v.push(bank.inputs[row][i].mask_for(self.ty));
            }
            reg_vals.push(v);
        }
        for &nid in path_nodes.iter().skip(1) {
            reg_vals.push(self.nodes[nid].out_vals.clone());
        }
    }

    fn expand_one_child(
        &mut self,
        parent_id: usize,
        path_insts: &[SuperInst],
        reg_vals: &[Vec<Val128>],
        bank: &VecBank,
    ) -> Option<usize> {
        let prev_op = path_insts.last().map(|i| i.op);
        let n_regs = reg_vals.len() as u8;
        let depth = self.nodes[parent_id].depth + 1;

        // Try up to 6 proposals to find a semantically novel child action (obs-equiv sibling dedup!).
        for _ in 0..6 {
            let (inst, prior) = self.sample_action(prev_op, n_regs);
            let outs = self.eval_inst_on_regs(&inst, reg_vals);
            let fp = semantic_fingerprint(&outs);
            if !self.nodes[parent_id].child_fps.insert(fp) {
                continue;
            }
            let dist = self.dist_to_expected(&outs, bank);
            let cid = self.nodes.len();
            self.nodes.push(MctsNode {
                inst: Some(inst),
                depth,
                visits: 0,
                total_value: 0.0,
                max_value: 0.0,
                prior,
                children: Vec::new(),
                child_fps: FxSet::default(),
                out_vals: outs,
                dist,
            });
            self.nodes[parent_id].children.push(cid);
            return Some(cid);
        }
        None
    }

    /// Samples an ARM64/NEON instruction weighted by `OpBigramPrior` and biased toward recent registers.
    fn sample_action(&mut self, prev_op: Option<SuperOp>, n_regs: u8) -> (SuperInst, f32) {
        let mut total_w = 0.0f64;
        for &op in &self.palette {
            total_w += self.prior.weight(prev_op, op) as f64;
        }
        let mut r = self.rng.next_f64() * total_w;
        let mut chosen = self.palette[0];
        let mut chosen_w = 1.0f32;
        for &op in &self.palette {
            let w = self.prior.weight(prev_op, op);
            r -= w as f64;
            if r <= 0.0 {
                chosen = op;
                chosen_w = w;
                break;
            }
        }
        let prior_prob = (chosen_w as f64 / total_w.max(1e-6)).clamp(0.01, 0.9) as f32;

        // Bias register selection 65% toward the most recently produced register (promotes deep chains!).
        let pick_reg = |rng: &mut Rng, n_regs: u8| -> u8 {
            if n_regs <= 1 {
                0
            } else if (rng.next_u64() % 100) < 45 {
                n_regs - 1
            } else {
                rng.next_usize(n_regs as usize) as u8
            }
        };

        let ar = chosen.arity();
        let mut a = if ar >= 1 { pick_reg(&mut self.rng, n_regs) } else { 0 };
        let mut b = if ar >= 2 { pick_reg(&mut self.rng, n_regs) } else { 0 };
        let c = if ar >= 3 { pick_reg(&mut self.rng, n_regs) } else { 0 };
        if chosen.is_commutative() && ar == 2 && b < a {
            std::mem::swap(&mut a, &mut b);
        }

        let mut imm = 0u64;
        let mut imm_hi = 0u64;
        if chosen == SuperOp::Const {
            if !self.scalar_imms.is_empty() {
                imm = self.scalar_imms[self.rng.next_usize(self.scalar_imms.len())];
            }
        } else if chosen == SuperOp::ConstVec {
            if !self.neon_consts.is_empty() {
                let v = self.neon_consts[self.rng.next_usize(self.neon_consts.len())];
                imm = v.lo;
                imm_hi = v.hi;
            }
        } else if matches!(chosen, SuperOp::Ubfx | SuperOp::Sbfx | SuperOp::Bfi) {
            let bits = self.ty.bits().min(64) as u8;
            let lsb = (self.rng.next_usize(bits as usize)) as u8;
            let fw = (1 + self.rng.next_usize((bits - lsb) as usize)) as u8;
            imm = ((lsb as u64) & 63) | (((fw as u64) & 63) << 8);
        } else if matches!(
            chosen,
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
                | SuperOp::AndAsr
                | SuperOp::OrLsl
                | SuperOp::OrLsr
                | SuperOp::OrAsr
                | SuperOp::XorLsl
                | SuperOp::XorLsr
                | SuperOp::XorAsr
                | SuperOp::VecShl4S
                | SuperOp::VecUShr4S
                | SuperOp::VecSShr4S
                | SuperOp::VecShl2D
        ) {
            imm = if !self.shifts.is_empty() {
                self.shifts[self.rng.next_usize(self.shifts.len())]
            } else {
                1
            };
        } else if chosen.uses_imm() && !self.scalar_imms.is_empty() {
            imm = self.scalar_imms[self.rng.next_usize(self.scalar_imms.len())];
        }

        (SuperInst { op: chosen, a, b, c, imm, imm_hi }, prior_prob)
    }

    fn eval_inst_on_regs(&self, inst: &SuperInst, reg_vals: &[Vec<Val128>]) -> Vec<Val128> {
        let mut out = Vec::with_capacity(self.eval_vecs);
        let mut regs = [Val128::ZERO; 3];
        let ar = inst.op.arity();
        let local_inst = SuperInst { op: inst.op, a: 0, b: 1, c: 2, imm: inst.imm, imm_hi: inst.imm_hi };
        for v in 0..self.eval_vecs {
            if ar >= 1 {
                regs[0] = reg_vals[inst.a as usize][v];
            }
            if ar >= 2 {
                regs[1] = reg_vals[inst.b as usize][v];
            }
            if ar >= 3 {
                regs[2] = reg_vals[inst.c as usize][v];
            }
            out.push(eval_super_inst(&local_inst, &regs, self.ty));
        }
        out
    }

    fn dist_to_expected(&self, outs: &[Val128], bank: &VecBank) -> u64 {
        let mut dist = 0u64;
        for v in 0..self.eval_vecs {
            let got = outs[v];
            let exp = bank.expected[v].mask_for(self.ty);
            let ham = ((got.lo ^ exp.lo).count_ones() + (got.hi ^ exp.hi).count_ones()) as u64;
            let arith = if self.ty.is_scalar() {
                let diff = got.lo.wrapping_sub(exp.lo).min(exp.lo.wrapping_sub(got.lo));
                if diff == 0 { 0 } else { (64 - diff.leading_zeros()) as u64 }
            } else {
                0
            };
            dist = dist.saturating_add(ham * 4 + arith);
        }
        dist
    }

    fn try_verify_candidate(&mut self, cand: SuperProg, bank: &mut VecBank) {
        let cand = cand.dce();
        if !cand.is_valid() {
            return;
        }
        let cost = self.cfg.cost_model.cost(&cand);
        if !cost.is_strictly_better_than(self.best_cost) {
            return;
        }
        if !matches_bank(&cand, bank) {
            return;
        }
        self.stats.prover_calls += 1;
        match cegis_verify_and_refine(&self.spec, &cand, bank, self.cfg.sat_conflict_budget) {
            SuperProveResult::Proven => {
                self.stats.prover_proven += 1;
                self.best_cost = cost;
                self.prior.learn_from_program(&cand, 2.5);
                self.best_prog = Some(cand);
            }
            SuperProveResult::Counterexample(_) => {
                self.stats.counterexamples_found += 1;
            }
            SuperProveResult::Unknown => {}
        }
    }
}

/// One-shot convenience entry point running AlphaDev PUCT MCTS for `cfg.budget_ms`.
pub fn search_mcts(spec: &SuperProg, bank: &mut VecBank, cfg: MctsCfg) -> MctsReport {
    search_mcts_with_gpu(spec, bank, cfg, None)
}

/// One-shot convenience entry point running AlphaDev PUCT MCTS for `cfg.budget_ms`, routing
/// multi-step frontier rollout batches onto the shared Metal GPU `ScoreSlot` ring when `gpu` is active.
pub fn search_mcts_with_gpu(
    spec: &SuperProg,
    bank: &mut VecBank,
    cfg: MctsCfg,
    gpu: Option<&SharedEvaluator>,
) -> MctsReport {
    let deadline = Instant::now() + Duration::from_millis(cfg.budget_ms.max(1));
    let mut eng = MctsEngine::new(spec, bank, cfg);
    eng.run_until_with_gpu(bank, deadline, gpu)
}

fn collect_shifts(spec: &SuperProg) -> Vec<u64> {
    let max_s = if spec.ty.is_vec() { 31 } else { spec.ty.shift_mask() as u64 };
    let mut out = Vec::new();
    for &s in &[1u64, 2, 3, 4, 7, 8, 15, 16, 24, 31, 32, 48, 63] {
        if s <= max_s && !out.contains(&s) {
            out.push(s);
        }
    }
    for inst in &spec.insts {
        if inst.op.uses_imm() {
            let s = inst.imm & max_s;
            if s > 0 && !out.contains(&s) {
                out.push(s);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{SuperProveResult, prove_super_equiv};

    #[test]
    fn mcts_puct_synthesizes_proven_bic_and_updates_bigram_priors() {
        let spec = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::unary(SuperOp::Not, 1),
                SuperInst::binary(SuperOp::And, 0, 2),
                SuperInst::reg_imm(SuperOp::AddImm, 3, 0),
            ],
            4,
        );
        let mut bank = VecBank::generate_for(&spec, 64, 77);
        let cfg = MctsCfg { budget_ms: 350, max_ops: 4, ..MctsCfg::default() };
        let rep = search_mcts(&spec, &mut bank, cfg.clone());
        assert!(rep.simulations > 0 && rep.nodes_expanded > 1);
        let (best, cost) = rep.best.expect("PUCT MCTS must find strictly cheaper proven Bic");
        assert!(cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&spec)));
        assert_eq!(prove_super_equiv(&spec, &best, cfg.sat_conflict_budget), SuperProveResult::Proven);
    }

    #[test]
    fn wave83_mcts_gpu_ring_batched_rollouts_synthesize_proven_bic() {
        let spec = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::unary(SuperOp::Not, 1),
                SuperInst::binary(SuperOp::And, 0, 2),
                SuperInst::reg_imm(SuperOp::AddImm, 3, 0),
            ],
            4,
        );
        let mut bank = VecBank::generate_for(&spec, 64, 83);
        let cfg = MctsCfg { budget_ms: 350, max_ops: 4, ..MctsCfg::default() };
        let gpu = std::sync::Arc::new(std::sync::Mutex::new(crate::gpu_eval::Evaluator::new(true)));
        let rep = search_mcts_with_gpu(&spec, &mut bank, cfg.clone(), Some(&gpu));
        assert!(rep.simulations > 0 && rep.nodes_expanded > 1);
        let (best, cost) = rep.best.expect("GPU/CPU PUCT MCTS must find strictly cheaper proven Bic");
        assert!(cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&spec)));
        assert_eq!(prove_super_equiv(&spec, &best, cfg.sat_conflict_budget), SuperProveResult::Proven);
    }
}
