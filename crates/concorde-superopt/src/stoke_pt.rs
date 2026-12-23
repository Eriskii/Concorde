//! Multi-Island Parallel Tempering (Replica-Exchange) STOKE MCMC Superoptimizer.
//!
//! Combines:
//! - **8-Island Geometric Inverse-Temperature Ladder** (`β = 0.2..25.0`): hot islands escape local minima while
//!   cold islands polish zero-error kernels to minimal Apple Silicon latency/code size
//! - **Exact Metropolis Replica Exchange** between adjacent temperature islands every `swap_interval` steps
//! - **Semantic Sub-DAG Crossover** splicing live SSA prefixes across islands with valid register remapping
//! - **UCB1 Adaptive Mutation Bandits** over 8 structural/semantic mutation operators (opcode swap, operand rewire,
//!   magic-constant/imm perturbation, SSA-safe insert/delete, topological adjacent swap, replace, output retarget)
//! - **Dynamic window widening (`4 -> 8 -> 12 -> 16 -> 24` ops)** & external seed injection for hours-long runs
//! - **Formal CEGIS verification** via [`crate::prover::cegis_verify_and_refine`].

use std::time::{Duration, Instant};

use crate::isa::{
    AppleCost, AppleCostModel, MAX_SUPER_OPS, NEON_SEARCH_OPS, SCALAR_SEARCH_OPS, SuperInst, SuperOp,
    SuperProg, SuperType, Val128, VecBank, eval_prog_cpu, hamming_arith_distance, matches_bank,
};
use crate::synth::{SuperProveResult, cegis_verify_and_refine, extract_magic_constants, extract_neon_constants};

/// Default 8-island geometric inverse-temperature ladder (`β = 0.2..25.0`).
pub const DEFAULT_BETAS: [f64; 8] = [0.2, 0.45, 1.0, 2.2, 4.8, 10.5, 18.0, 25.0];

const N_ARMS: usize = 8;

/// Configuration for [`ParallelTemperingStoke`] and [`search_stoke_pt`].
#[derive(Clone, Debug)]
pub struct StokePtCfg {
    /// Wall-clock budget in milliseconds for one search slice.
    pub budget_ms: u64,
    /// Maximum instruction count allowed per island (`1..=MAX_SUPER_OPS`).
    pub max_ops: usize,
    /// Inverse-temperature ladder (`1..=16` islands; default 8).
    pub betas: Vec<f64>,
    /// Replica-exchange attempt cadence (in steps per island).
    pub swap_interval: u64,
    /// Semantic sub-DAG crossover cadence (in steps per island).
    pub crossover_interval: u64,
    /// Number of leading `VecBank` vectors used for fast MCMC energy evaluation.
    pub eval_vecs: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Apple Silicon cost model (`SPEED` or `SIZE`).
    pub cost_model: AppleCostModel,
    /// CDCL SAT conflict budget per equivalence query.
    pub sat_conflict_budget: u32,
}

impl Default for StokePtCfg {
    fn default() -> Self {
        Self {
            budget_ms: 150,
            max_ops: 12,
            betas: DEFAULT_BETAS.to_vec(),
            swap_interval: 64,
            crossover_interval: 256,
            eval_vecs: 32,
            seed: 0x570C_E977_2026_0001,
            cost_model: AppleCostModel::SPEED,
            sat_conflict_budget: crate::prover::DEFAULT_CONFLICT_BUDGET,
        }
    }
}

/// Telemetry & result returned by [`ParallelTemperingStoke`].
#[derive(Clone, Debug, Default)]
pub struct StokePtReport {
    pub best: Option<(SuperProg, AppleCost)>,
    pub proposals: u64,
    pub accepted: u64,
    pub replica_swaps_attempted: u64,
    pub replica_swaps_accepted: u64,
    pub crossovers_accepted: u64,
    pub best_distance: u64,
    pub prover_calls: usize,
    pub prover_proven: usize,
    pub counterexamples_found: usize,
    pub arm_pulls: [u64; N_ARMS],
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

/// UCB1 adaptive bandit over the 8 STOKE mutation operators.
#[derive(Clone, Debug)]
struct UcbBandit {
    pulls: [u64; N_ARMS],
    rewards: [f64; N_ARMS],
    total: u64,
}

impl Default for UcbBandit {
    fn default() -> Self {
        Self { pulls: [0; N_ARMS], rewards: [0.0; N_ARMS], total: 0 }
    }
}

impl UcbBandit {
    fn select(&self, rng: &mut Rng) -> usize {
        for a in 0..N_ARMS {
            if self.pulls[a] == 0 {
                return a;
            }
        }
        // 15% uniform exploration so mutation diversity never collapses over hours-long runs.
        if (rng.next_u64() % 100) < 15 {
            return rng.next_usize(N_ARMS);
        }
        let ln_t = (self.total.max(1) as f64).ln();
        let mut best_arm = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for a in 0..N_ARMS {
            let n = self.pulls[a] as f64;
            let mean = self.rewards[a] / n;
            let bonus = 1.15 * (ln_t / n).sqrt();
            let score = mean + bonus;
            if score > best_val {
                best_val = score;
                best_arm = a;
            }
        }
        best_arm
    }

    fn record(&mut self, arm: usize, reward: f64) {
        self.pulls[arm] += 1;
        self.rewards[arm] += reward;
        self.total += 1;
    }
}

#[derive(Clone)]
struct Island {
    beta: f64,
    prog: SuperProg,
    dist: u64,
    cost: AppleCost,
    energy: f64,
}

/// Persistent multi-island Parallel Tempering STOKE MCMC engine.
pub struct ParallelTemperingStoke {
    spec: SuperProg,
    ty: SuperType,
    cfg: StokePtCfg,
    eval_vecs: usize,
    best_cost: AppleCost,
    best_prog: Option<SuperProg>,
    best_dist: u64,
    islands: Vec<Island>,
    bandit: UcbBandit,
    palette: Vec<SuperOp>,
    scalar_imms: Vec<u64>,
    neon_consts: Vec<Val128>,
    shifts: Vec<u64>,
    rng: Rng,
    round: u64,
    pub stats: StokePtReport,
}

impl ParallelTemperingStoke {
    /// Creates an 8-island (or `cfg.betas.len()`-island) Parallel Tempering engine seeded from `spec`
    /// plus diverse randomized hot restarts.
    pub fn new(spec: &SuperProg, bank: &VecBank, cfg: StokePtCfg) -> Self {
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
            let mut v = SCALAR_SEARCH_OPS.to_vec();
            v.push(SuperOp::Const);
            v
        };
        let betas = if cfg.betas.is_empty() { DEFAULT_BETAS.to_vec() } else { cfg.betas.clone() };
        let rng = Rng::new(cfg.seed);

        let mut eng = Self {
            ty: clean.ty,
            spec: clean.clone(),
            eval_vecs,
            best_cost,
            best_prog: None,
            best_dist: 0,
            islands: Vec::with_capacity(betas.len()),
            bandit: UcbBandit::default(),
            palette,
            scalar_imms,
            neon_consts,
            shifts,
            rng,
            round: 0,
            cfg,
            stats: StokePtReport::default(),
        };

        // Seed half the islands from `spec` (cold/warm refinement) and half from fresh compact random programs
        // (hot exploration capable of discovering totally alien instruction sequences!).
        for (idx, &beta) in betas.iter().enumerate() {
            let prog = if idx < betas.len() / 2 {
                let len = clean.insts.len().clamp(1, eng.cfg.max_ops.min(4));
                eng.random_program(len)
            } else {
                clean.clone()
            };
            let (dist, cost, energy) = eng.evaluate_energy(&prog, bank);
            eng.islands.push(Island { beta, prog, dist, cost, energy });
        }
        eng
    }

    /// Injects an externally discovered candidate (e.g. from E-Graph, Obs-Equiv, MCTS, or Constant Synth)
    /// into the island pool so Parallel Tempering can refine and recombine it further.
    pub fn inject_seed(&mut self, prog: &SuperProg, bank: &VecBank) {
        if prog.ty != self.ty || prog.n_inputs != self.spec.n_inputs || !prog.is_valid() || self.islands.is_empty() {
            return;
        }
        let (dist, cost, energy) = self.evaluate_energy(prog, bank);
        // Replace the highest-energy island (keeping at least one hot explorer if possible).
        let worst_idx = self
            .islands
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.energy.total_cmp(&b.energy))
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.islands[worst_idx].prog = prog.clone();
        self.islands[worst_idx].dist = dist;
        self.islands[worst_idx].cost = cost;
        self.islands[worst_idx].energy = energy;
    }

    /// Widens the maximum program length dynamically (`4 -> 8 -> 12 -> 16 -> 24`) without resetting state.
    pub fn widen(&mut self, new_max_ops: usize) {
        self.cfg.max_ops = new_max_ops.clamp(self.cfg.max_ops, MAX_SUPER_OPS);
    }

    /// Runs Parallel Tempering MCMC rounds until `deadline`.
    pub fn run_until(&mut self, bank: &mut VecBank, deadline: Instant) -> StokePtReport {
        self.eval_vecs = self.eval_vecs.min(bank.len().max(1));
        let n_islands = self.islands.len();
        if n_islands == 0 {
            return self.stats.clone();
        }
        let swap_iv = self.cfg.swap_interval.max(8);
        let xover_iv = self.cfg.crossover_interval.max(16);

        while (self.round & 15) != 0 || Instant::now() < deadline {
            self.round += 1;

            // 1. One Metropolis-Hastings proposal per island using UCB1-selected mutation operator.
            for idx in 0..n_islands {
                let arm = self.bandit.select(&mut self.rng);
                let cur_prog = self.islands[idx].prog.clone();
                let cur_energy = self.islands[idx].energy;
                let beta = self.islands[idx].beta;

                let Some(cand) = self.mutate(&cur_prog, arm, bank) else {
                    self.bandit.record(arm, 0.0);
                    continue;
                };
                self.stats.proposals += 1;
                let (dist, cost, energy) = self.evaluate_energy(&cand, bank);

                let delta = energy - cur_energy;
                let accept = delta <= 0.0 || self.rng.next_f64() < (-beta * delta).exp();
                let mut reward = 0.0f64;
                if accept {
                    self.stats.accepted += 1;
                    self.islands[idx].prog = cand.clone();
                    self.islands[idx].dist = dist;
                    self.islands[idx].cost = cost;
                    self.islands[idx].energy = energy;
                    if delta < -1e-6 {
                        reward = 1.0;
                    }
                }
                if dist < self.best_dist {
                    self.best_dist = dist;
                    self.stats.best_distance = dist;
                }
                if dist == 0 {
                    reward = reward.max(2.5);
                    if self.try_verify_candidate(cand, bank) {
                        reward = 5.0;
                    }
                }
                self.bandit.record(arm, reward);
            }

            // 2. Metropolis Replica Exchange between adjacent temperature islands!
            if self.round % swap_iv == 0 && n_islands >= 2 {
                let parity = ((self.round / swap_iv) & 1) as usize;
                let mut i = parity;
                while i + 1 < n_islands {
                    self.stats.replica_swaps_attempted += 1;
                    let b0 = self.islands[i].beta;
                    let b1 = self.islands[i + 1].beta;
                    let e0 = self.islands[i].energy;
                    let e1 = self.islands[i + 1].energy;
                    // Exact parallel-tempering detailed balance: `min(1, exp((b0 - b1) * (e0 - e1)))`.
                    let log_acc = (b0 - b1) * (e0 - e1);
                    if log_acc >= 0.0 || self.rng.next_f64() < log_acc.exp() {
                        self.stats.replica_swaps_accepted += 1;
                        let (left, right) = self.islands.split_at_mut(i + 1);
                        std::mem::swap(&mut left[i].prog, &mut right[0].prog);
                        std::mem::swap(&mut left[i].dist, &mut right[0].dist);
                        std::mem::swap(&mut left[i].cost, &mut right[0].cost);
                        std::mem::swap(&mut left[i].energy, &mut right[0].energy);
                    }
                    i += 2;
                }
            }

            // 3. Semantic Sub-DAG Crossover between a strong donor island and a target island!
            if self.round % xover_iv == 0 && n_islands >= 2 {
                self.attempt_crossover(bank);
            }
        }

        self.stats.arm_pulls = self.bandit.pulls;
        self.stats.best = self.best_prog.as_ref().map(|p| (p.clone(), self.best_cost));
        self.stats.clone()
    }

    fn evaluate_energy(&self, prog: &SuperProg, bank: &VecBank) -> (u64, AppleCost, f64) {
        let dist = hamming_arith_distance(prog, bank, self.eval_vecs);
        let cost = self.cfg.cost_model.cost(prog);
        let cost_term = if dist == 0 {
            (cost.score as f64) * 0.05
        } else {
            (cost.score as f64) * 0.002
        };
        let energy = (dist as f64) + cost_term;
        (dist, cost, energy)
    }

    fn try_verify_candidate(&mut self, cand: SuperProg, bank: &mut VecBank) -> bool {
        let cand = cand.dce();
        if !cand.is_valid() {
            return false;
        }
        let cost = self.cfg.cost_model.cost(&cand);
        if !cost.is_strictly_better_than(self.best_cost) {
            return false;
        }
        if !matches_bank(&cand, bank) {
            return false;
        }
        self.stats.prover_calls += 1;
        match cegis_verify_and_refine(&self.spec, &cand, bank, self.cfg.sat_conflict_budget) {
            SuperProveResult::Proven => {
                self.stats.prover_proven += 1;
                self.best_cost = cost;
                self.best_prog = Some(cand.clone());
                // Re-seed the coldest island with the newly proven champion so it keeps pushing even cheaper!
                if let Some(cold) = self.islands.last_mut() {
                    cold.prog = cand;
                    cold.dist = 0;
                    cold.cost = cost;
                    cold.energy = (cost.score as f64) * 0.05;
                }
                true
            }
            SuperProveResult::Counterexample(_) => {
                self.stats.counterexamples_found += 1;
                // Recompute energies across islands now that `bank` includes the new counterexample!
                for idx in 0..self.islands.len() {
                    let p = self.islands[idx].prog.clone();
                    let (d, c, e) = self.evaluate_energy(&p, bank);
                    self.islands[idx].dist = d;
                    self.islands[idx].cost = c;
                    self.islands[idx].energy = e;
                }
                false
            }
            SuperProveResult::Unknown => false,
        }
    }

    /// Semantic Sub-DAG Crossover: splices a prefix from a strong donor island into a recipient island
    /// with valid SSA register remapping, accepting under Metropolis criterion.
    fn attempt_crossover(&mut self, bank: &mut VecBank) {
        let n = self.islands.len();
        // Pick donor from the fitter half of islands and recipient randomly.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| self.islands[a].energy.total_cmp(&self.islands[b].energy));
        let donor_idx = order[self.rng.next_usize((n / 2).max(1))];
        let recip_idx = self.rng.next_usize(n);
        if donor_idx == recip_idx {
            return;
        }
        let donor = &self.islands[donor_idx].prog;
        let recip = &self.islands[recip_idx].prog;
        if donor.insts.is_empty() || recip.insts.is_empty() {
            return;
        }
        let split_d = 1 + self.rng.next_usize(donor.insts.len());
        let split_r = self.rng.next_usize(recip.insts.len());
        let tail_len = recip.insts.len() - split_r;
        let max_ops = self.cfg.max_ops.clamp(1, MAX_SUPER_OPS);
        if split_d + tail_len > max_ops {
            return;
        }
        let n_in = self.spec.n_inputs;
        let mut child_insts: Vec<SuperInst> = Vec::with_capacity(split_d + tail_len);
        child_insts.extend_from_slice(&donor.insts[..split_d]);

        // Map recipient registers `r` into child registers (`< n_in` stay inputs; `< n_in + split_r` wrap into donor).
        let map_reg = |r: u8, cur_lim: u8| -> u8 {
            if r < n_in {
                r
            } else if (r - n_in) < split_r as u8 {
                let d_reg = (r - n_in) % (split_d as u8);
                n_in + d_reg
            } else {
                let rel = (r - n_in) - (split_r as u8);
                let mapped = n_in + (split_d as u8) + rel;
                mapped.min(cur_lim.saturating_sub(1))
            }
        };
        for (k, &orig) in recip.insts[split_r..].iter().enumerate() {
            let lim = n_in + (split_d + k) as u8;
            let mut ni = orig;
            let ar = ni.op.arity();
            if ar >= 1 {
                ni.a = map_reg(ni.a, lim);
            }
            if ar >= 2 {
                ni.b = map_reg(ni.b, lim);
            }
            if ar >= 3 {
                ni.c = map_reg(ni.c, lim);
            }
            child_insts.push(ni);
        }
        let total = n_in + child_insts.len() as u8;
        let out_reg = map_reg(recip.out_reg, total).min(total - 1);
        let child = SuperProg::new(self.ty, n_in, child_insts, out_reg);
        if !child.is_valid() {
            return;
        }
        let (dist, cost, energy) = self.evaluate_energy(&child, bank);
        let cur_energy = self.islands[recip_idx].energy;
        let beta = self.islands[recip_idx].beta;
        let delta = energy - cur_energy;
        if delta <= 0.0 || self.rng.next_f64() < (-beta * delta).exp() {
            self.stats.crossovers_accepted += 1;
            self.islands[recip_idx].prog = child.clone();
            self.islands[recip_idx].dist = dist;
            self.islands[recip_idx].cost = cost;
            self.islands[recip_idx].energy = energy;
            if dist == 0 {
                self.try_verify_candidate(child, bank);
            }
        }
    }

    /// Applies one of the 8 UCB1 mutation arms while guaranteeing 100% SSA validity.
    fn mutate(&mut self, prog: &SuperProg, arm: usize, bank: &VecBank) -> Option<SuperProg> {
        let mut p = prog.clone();
        let n_in = p.n_inputs;
        let max_ops = self.cfg.max_ops.clamp(1, MAX_SUPER_OPS);

        match arm {
            // 0: Opcode swap at random instruction `k`.
            0 => {
                if p.insts.is_empty() {
                    return self.mutate(prog, 3, bank);
                }
                let k = self.rng.next_usize(p.insts.len());
                let lim = n_in + k as u8;
                let new_op = self.palette[self.rng.next_usize(self.palette.len())];
                let mut inst = p.insts[k];
                inst.op = new_op;
                let ar = new_op.arity();
                if ar >= 1 && inst.a >= lim {
                    inst.a = self.rng.next_usize(lim as usize) as u8;
                }
                if ar >= 2 && inst.b >= lim {
                    inst.b = self.rng.next_usize(lim as usize) as u8;
                }
                if ar >= 3 && inst.c >= lim {
                    inst.c = self.rng.next_usize(lim as usize) as u8;
                }
                if new_op.uses_imm() {
                    let (imm, imm_hi) = self.sample_imm_for(new_op);
                    inst.imm = imm;
                    inst.imm_hi = imm_hi;
                }
                p.insts[k] = inst;
            }
            // 1: Operand rewire (`a`, `b`, or `c`).
            1 => {
                if p.insts.is_empty() {
                    return self.mutate(prog, 3, bank);
                }
                let k = self.rng.next_usize(p.insts.len());
                let lim = n_in + k as u8;
                if lim == 0 {
                    return None;
                }
                let ar = p.insts[k].op.arity();
                if ar == 0 {
                    return self.mutate(prog, 2, bank);
                }
                let slot = self.rng.next_usize(ar as usize);
                let new_r = self.rng.next_usize(lim as usize) as u8;
                match slot {
                    0 => p.insts[k].a = new_r,
                    1 => p.insts[k].b = new_r,
                    _ => p.insts[k].c = new_r,
                }
            }
            // 2: Immediate / magic-constant perturbation.
            2 => {
                let imm_idxs: Vec<usize> =
                    p.insts.iter().enumerate().filter(|(_, i)| i.op.uses_imm()).map(|(k, _)| k).collect();
                if imm_idxs.is_empty() {
                    return self.mutate(prog, 0, bank);
                }
                let k = imm_idxs[self.rng.next_usize(imm_idxs.len())];
                let op = p.insts[k].op;
                if op == SuperOp::ConstVec {
                    match self.rng.next_usize(3) {
                        0 if !self.neon_consts.is_empty() => {
                            let v = self.neon_consts[self.rng.next_usize(self.neon_consts.len())];
                            p.insts[k].imm = v.lo;
                            p.insts[k].imm_hi = v.hi;
                        }
                        1 => {
                            let bit = self.rng.next_usize(128);
                            if bit < 64 {
                                p.insts[k].imm ^= 1u64 << bit;
                            } else {
                                p.insts[k].imm_hi ^= 1u64 << (bit - 64);
                            }
                        }
                        _ => {
                            p.insts[k].imm = !p.insts[k].imm;
                            p.insts[k].imm_hi = !p.insts[k].imm_hi;
                        }
                    }
                } else if matches!(op, SuperOp::Ubfx | SuperOp::Sbfx | SuperOp::Bfi) {
                    let (imm, _) = self.sample_imm_for(op);
                    p.insts[k].imm = imm;
                } else {
                    let mask = self.ty.scalar_mask();
                    match self.rng.next_usize(4) {
                        0 => {
                            let (imm, _) = self.sample_imm_for(op);
                            p.insts[k].imm = imm;
                        }
                        1 => p.insts[k].imm = p.insts[k].imm.wrapping_add(1) & mask,
                        2 => p.insts[k].imm = p.insts[k].imm.wrapping_sub(1) & mask,
                        _ => {
                            let bit = self.rng.next_usize(self.ty.bits().min(64) as usize);
                            p.insts[k].imm = (p.insts[k].imm ^ (1u64 << bit)) & mask;
                        }
                    }
                }
            }
            // 3: SSA-safe instruction insertion at random position `k` (shifts downstream regs by `+1`).
            3 => {
                if p.insts.len() >= max_ops {
                    return self.mutate(prog, 4, bank);
                }
                let k = self.rng.next_usize(p.insts.len() + 1);
                let lim = n_in + k as u8;
                let new_inst = self.random_inst(lim);
                p.insts.insert(k, new_inst);
                let thresh = n_in + k as u8;
                for inst in p.insts.iter_mut().skip(k + 1) {
                    let ar = inst.op.arity();
                    if ar >= 1 && inst.a >= thresh {
                        inst.a += 1;
                    }
                    if ar >= 2 && inst.b >= thresh {
                        inst.b += 1;
                    }
                    if ar >= 3 && inst.c >= thresh {
                        inst.c += 1;
                    }
                }
                if p.out_reg >= thresh {
                    p.out_reg += 1;
                }
                // 50% chance to wire the inserted op into the next op or `out_reg` so it takes effect immediately!
                if k + 1 < p.insts.len() && (self.rng.next_u64() & 1) == 0 {
                    let ar = p.insts[k + 1].op.arity();
                    if ar >= 1 {
                        p.insts[k + 1].a = thresh;
                    }
                } else if k + 1 == p.insts.len() {
                    p.out_reg = thresh;
                }
            }
            // 4: SSA-safe instruction deletion at random position `k` (bypasses references to `inst.a`).
            4 => {
                if p.insts.len() <= 1 {
                    return self.mutate(prog, 0, bank);
                }
                let k = self.rng.next_usize(p.insts.len());
                let removed = p.insts.remove(k);
                let removed_reg = n_in + k as u8;
                let fallback = if removed.op.arity() >= 1 && removed.a < removed_reg { removed.a } else { 0 };
                let fix = |r: &mut u8| {
                    if *r == removed_reg {
                        *r = fallback;
                    } else if *r > removed_reg {
                        *r -= 1;
                    }
                };
                for inst in p.insts.iter_mut().skip(k) {
                    let ar = inst.op.arity();
                    if ar >= 1 {
                        fix(&mut inst.a);
                    }
                    if ar >= 2 {
                        fix(&mut inst.b);
                    }
                    if ar >= 3 {
                        fix(&mut inst.c);
                    }
                }
                fix(&mut p.out_reg);
            }
            // 5: Topological adjacent instruction swap (instruction scheduling exploration!).
            5 => {
                if p.insts.len() < 2 {
                    return self.mutate(prog, 1, bank);
                }
                let k = self.rng.next_usize(p.insts.len() - 1);
                let reg_k = n_in + k as u8;
                let reg_k1 = reg_k + 1;
                let nxt = p.insts[k + 1];
                let ar1 = nxt.op.arity();
                let depends_on_k = (ar1 >= 1 && nxt.a == reg_k)
                    || (ar1 >= 2 && nxt.b == reg_k)
                    || (ar1 >= 3 && nxt.c == reg_k);
                if depends_on_k {
                    return self.mutate(prog, 1, bank);
                }
                p.insts.swap(k, k + 1);
                let swap_r = |r: &mut u8| {
                    if *r == reg_k {
                        *r = reg_k1;
                    } else if *r == reg_k1 {
                        *r = reg_k;
                    }
                };
                for inst in p.insts.iter_mut().skip(k + 2) {
                    let ar = inst.op.arity();
                    if ar >= 1 {
                        swap_r(&mut inst.a);
                    }
                    if ar >= 2 {
                        swap_r(&mut inst.b);
                    }
                    if ar >= 3 {
                        swap_r(&mut inst.c);
                    }
                }
                swap_r(&mut p.out_reg);
            }
            // 6: Full single-instruction replacement at random `k`.
            6 => {
                if p.insts.is_empty() {
                    return self.mutate(prog, 3, bank);
                }
                let k = self.rng.next_usize(p.insts.len());
                p.insts[k] = self.random_inst(n_in + k as u8);
            }
            // 7: Smart output retargeting — picks the register in `p` closest to `expected`!
            _ => {
                let total = (n_in as usize) + p.insts.len();
                if total <= 1 {
                    return None;
                }
                let mut best_r = p.out_reg;
                let mut best_d = u64::MAX;
                for r in 0..total {
                    let mut tmp = p.clone();
                    tmp.out_reg = r as u8;
                    let d = hamming_arith_distance(&tmp, bank, self.eval_vecs.min(8));
                    if d < best_d || (d == best_d && r < best_r as usize) {
                        best_d = d;
                        best_r = r as u8;
                    }
                }
                p.out_reg = best_r;
            }
        }

        p.is_valid().then_some(p)
    }

    fn random_program(&mut self, len: usize) -> SuperProg {
        let n_in = self.spec.n_inputs;
        let mut insts = Vec::with_capacity(len);
        for k in 0..len {
            insts.push(self.random_inst(n_in + k as u8));
        }
        let out_reg = if len == 0 { 0 } else { n_in + (len as u8) - 1 };
        SuperProg::new(self.ty, n_in, insts, out_reg)
    }

    fn random_inst(&mut self, lim: u8) -> SuperInst {
        let op = self.palette[self.rng.next_usize(self.palette.len())];
        let ar = op.arity();
        let a = if ar >= 1 && lim > 0 { self.rng.next_usize(lim as usize) as u8 } else { 0 };
        let b = if ar >= 2 && lim > 0 { self.rng.next_usize(lim as usize) as u8 } else { 0 };
        let c = if ar >= 3 && lim > 0 { self.rng.next_usize(lim as usize) as u8 } else { 0 };
        let (imm, imm_hi) = if op.uses_imm() { self.sample_imm_for(op) } else { (0, 0) };
        SuperInst { op, a, b, c, imm, imm_hi }
    }

    fn sample_imm_for(&mut self, op: SuperOp) -> (u64, u64) {
        if op == SuperOp::ConstVec {
            if !self.neon_consts.is_empty() {
                let v = self.neon_consts[self.rng.next_usize(self.neon_consts.len())];
                return (v.lo, v.hi);
            }
            return (0, 0);
        }
        if matches!(op, SuperOp::Ubfx | SuperOp::Sbfx | SuperOp::Bfi) {
            let bits = self.ty.bits().min(64) as u8;
            let lsb = self.rng.next_usize(bits as usize) as u8;
            let fw = (1 + self.rng.next_usize((bits - lsb) as usize)) as u8;
            return (((lsb as u64) & 63) | (((fw as u64) & 63) << 8), 0);
        }
        if matches!(
            op,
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
            let s = if !self.shifts.is_empty() {
                self.shifts[self.rng.next_usize(self.shifts.len())]
            } else {
                1
            };
            return (s, 0);
        }
        if !self.scalar_imms.is_empty() {
            return (self.scalar_imms[self.rng.next_usize(self.scalar_imms.len())], 0);
        }
        (eval_prog_cpu(&self.spec, &[Val128::ZERO; 8]).lo & self.ty.scalar_mask(), 0)
    }
}

/// One-shot convenience entry point running Multi-Island Parallel Tempering STOKE for `cfg.budget_ms`.
pub fn search_stoke_pt(spec: &SuperProg, bank: &mut VecBank, cfg: StokePtCfg) -> StokePtReport {
    let deadline = Instant::now() + Duration::from_millis(cfg.budget_ms.max(1));
    let mut eng = ParallelTemperingStoke::new(spec, bank, cfg);
    eng.run_until(bank, deadline)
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
    fn parallel_tempering_stoke_swaps_replicas_runs_ucb1_and_proves_improvement() {
        // Redundant 4-op sequence computing `(x + x) + x` -> PT-STOKE collapses to `AddLsl(x, x, 1)` or `x + (x << 1)`!
        let spec = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::binary(SuperOp::Add, 0, 0),
                SuperInst::binary(SuperOp::Add, 1, 0),
                SuperInst::reg_imm(SuperOp::XorImm, 2, 0),
                SuperInst::reg_imm(SuperOp::AddImm, 3, 0),
            ],
            4,
        );
        let mut bank = VecBank::generate_for(&spec, 64, 31415);
        let cfg = StokePtCfg {
            budget_ms: 400,
            max_ops: 6,
            swap_interval: 16,
            crossover_interval: 32,
            ..StokePtCfg::default()
        };
        let mut eng = ParallelTemperingStoke::new(&spec, &bank, cfg.clone());
        eng.widen(12);
        let rep = eng.run_until(&mut bank, Instant::now() + Duration::from_millis(cfg.budget_ms));
        assert!(rep.proposals > 100, "must run substantial MCMC proposals");
        assert!(rep.replica_swaps_attempted > 0, "must attempt parallel tempering replica exchanges");
        assert!(rep.arm_pulls.iter().all(|&c| c > 0), "UCB1 must pull every mutation arm: {:?}", rep.arm_pulls);
        let (best, cost) = rep.best.expect("Parallel Tempering STOKE must discover strictly cheaper proven prog");
        assert!(cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&spec)));
        assert_eq!(prove_super_equiv(&spec, &best, cfg.sat_conflict_budget), SuperProveResult::Proven);
    }
}
