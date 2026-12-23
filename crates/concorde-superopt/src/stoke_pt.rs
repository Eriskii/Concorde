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

use concorde_cpu::FxSet;

use crate::gpu_eval::{
    GPU_MIN_BATCH, GPU_STOKE_TRIALS_DENSE, GPU_STOKE_TRIALS_FAST, GpuScore, GpuStokeHit, GpuStokeParams,
    GpuSuperCand, MAX_GPU_STOKE_CANDS, MAX_GPU_STOKE_DENSE_CANDS, MAX_GPU_STOKE_SEEDS, N_FAST_VECS,
    ScoreTicket, SharedEvaluator, StokeMutTicket, collect_score_super_unlocked,
    collect_stoke_mutate_unlocked,
};
use crate::isa::{
    AppleCost, AppleCostModel, MAX_CONST_POOL, MAX_SUPER_OPS, NEON_SEARCH_OPS, SCALAR_SEARCH_OPS, SuperInst,
    SuperOp, SuperProg, SuperType, Val128, VecBank, eval_prog_cpu, hamming_arith_distance, matches_bank,
    pack_super_cand, pack_super_vecs, unpack_super_cand,
};
use crate::synth::{SuperProveResult, cegis_verify_and_refine, extract_magic_constants, extract_neon_constants};

/// Default 8-island geometric inverse-temperature ladder (`β = 0.2..25.0`).
pub const DEFAULT_BETAS: [f64; 8] = [0.2, 0.45, 1.0, 2.2, 4.8, 10.5, 18.0, 25.0];

const N_ARMS: usize = 9;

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

/// Maximum Pareto-diverse proven variants retained per cone for `MAP_JIT` hardware oracle selection.
const MAX_PARETO_VARIANTS: usize = 6;

/// Telemetry & result returned by [`ParallelTemperingStoke`].
#[derive(Clone, Debug, Default)]
pub struct StokePtReport {
    pub best: Option<(SuperProg, AppleCost)>,
    /// Up to `K = 6` distinct SAT-proven Pareto-diverse variants (`score` / `crit_lat_x10` / `words` tradeoffs).
    pub pareto: Vec<(SuperProg, AppleCost)>,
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

    /// Precomputes a 64-entry UCB1 sampling LUT ONCE per GPU batch (eliminating ~500k `ln()`/`sqrt()` calls
    /// per 65k-proposal batch while keeping top-3 exploitation + uniform exploration across all 9 arms!).
    fn build_arm_lut(&self) -> [u8; 64] {
        let mut lut = [0u8; 64];
        let mut unpulled = [0u8; N_ARMS];
        let mut n_un = 0usize;
        for a in 0..N_ARMS {
            if self.pulls[a] == 0 {
                unpulled[n_un] = a as u8;
                n_un += 1;
            }
        }
        if n_un > 0 {
            for (i, slot) in lut.iter_mut().enumerate() {
                *slot = unpulled[i % n_un];
            }
            return lut;
        }
        let ln_t = (self.total.max(1) as f64).ln();
        let mut scored: [(usize, f64); N_ARMS] = [(0, 0.0); N_ARMS];
        for a in 0..N_ARMS {
            let n = self.pulls[a] as f64;
            scored[a] = (a, (self.rewards[a] / n) + 1.15 * (ln_t / n).sqrt());
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top0 = scored[0].0 as u8;
        let top1 = scored[1].0 as u8;
        let top2 = scored[2].0 as u8;
        // 32 slots top-0 (50%), 13 slots top-1 (20%), 8 slots top-2 (12.5%), 11 slots uniform exploration (~17.5%).
        for i in 0..64 {
            lut[i] = if i < 32 {
                top0
            } else if i < 45 {
                top1
            } else if i < 53 {
                top2
            } else {
                ((i - 53) % N_ARMS) as u8
            };
        }
        lut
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
    pareto: Vec<(SuperProg, AppleCost)>,
    best_dist: u64,
    islands: Vec<Island>,
    bandit: UcbBandit,
    palette: Vec<SuperOp>,
    scalar_imms: Vec<u64>,
    neon_consts: Vec<Val128>,
    const_pool: [Val128; MAX_CONST_POOL],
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
        let const_pool = build_gpu_const_pool(clean.ty, &scalar_imms, &neon_consts);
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
            pareto: Vec::with_capacity(MAX_PARETO_VARIANTS),
            best_dist: 0,
            islands: Vec::with_capacity(betas.len()),
            bandit: UcbBandit::default(),
            palette,
            scalar_imms,
            neon_consts,
            const_pool,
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

    /// Runs Parallel Tempering MCMC rounds until `deadline` (CPU path).
    pub fn run_until(&mut self, bank: &mut VecBank, deadline: Instant) -> StokePtReport {
        self.run_until_with_gpu(bank, deadline, None)
    }

    /// Runs Parallel Tempering MCMC rounds until `deadline`. When `gpu` is active (`eval_vecs <= N_FAST_VECS`),
    /// upgrades automatically to GPU-batched multi-proposal population STOKE-PT, generating `2,048-8,192`
    /// mutated proposals across all temperature islands per generation and scoring the entire batch in ONE
    /// Metal GPU `superopt_score_super_batch` dispatch while passing every `vec_mismatches == 0` hit straight
    /// to the CDCL SAT prover!
    pub fn run_until_with_gpu(
        &mut self,
        bank: &mut VecBank,
        deadline: Instant,
        gpu: Option<&SharedEvaluator>,
    ) -> StokePtReport {
        self.eval_vecs = self.eval_vecs.min(bank.len().max(1));
        let n_islands = self.islands.len();
        if n_islands == 0 {
            return self.stats.clone();
        }
        if self.eval_vecs <= N_FAST_VECS
            && let Some(gpu_ref) = gpu
            && gpu_ref.lock().is_ok_and(|mut ev| ev.has_gpu())
        {
            return self.run_gpu_batched_until(bank, deadline, gpu_ref);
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

                let Some(cand) = self.mutate(&cur_prog, arm, bank, false) else {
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
                self.attempt_replica_exchange(parity);
            }

            // 3. Semantic Sub-DAG Crossover between a strong donor island and a target island!
            if self.round % xover_iv == 0 && n_islands >= 2 {
                self.attempt_crossover(bank);
            }
        }

        self.stats.arm_pulls = self.bandit.pulls;
        self.stats.best = self.best_prog.as_ref().map(|p| (p.clone(), self.best_cost));
        self.stats.pareto = self.pareto.clone();
        self.stats.clone()
    }

    fn generate_gpu_batch(
        &mut self,
        bank: &VecBank,
        proposals_per_island: usize,
        gpu_cands: &mut Vec<GpuSuperCand>,
        gpu_meta: &mut Vec<(u8, u8)>,
        cpu_fallback: &mut Vec<(u8, u8, GpuScore, SuperProg)>,
        mut_scratch: &mut SuperProg,
        mut_scratch2: &mut SuperProg,
        base_prog: &mut SuperProg,
    ) {
        let n_islands = self.islands.len();
        gpu_cands.clear();
        gpu_meta.clear();
        cpu_fallback.clear();
        let arm_lut = self.bandit.build_arm_lut();

        for idx in 0..n_islands {
            base_prog.ty = self.islands[idx].prog.ty;
            base_prog.n_inputs = self.islands[idx].prog.n_inputs;
            base_prog.out_reg = self.islands[idx].prog.out_reg;
            base_prog.live_in_types = self.islands[idx].prog.live_in_types;
            base_prog.insts.clear();
            base_prog.insts.extend_from_slice(&self.islands[idx].prog.insts);

            let multi_step_start = (proposals_per_island * 3) / 4;
            for k in 0..proposals_per_island {
                let arm = arm_lut[(self.rng.next_u64() as usize) & 63] as usize;
                if !self.mutate_into(base_prog, mut_scratch, arm, bank, true) {
                    self.bandit.record(arm, 0.0);
                    continue;
                }
                if k >= multi_step_start {
                    let arm2 = arm_lut[(self.rng.next_u64() as usize) & 63] as usize;
                    if self.mutate_into(mut_scratch, mut_scratch2, arm2, bank, true) {
                        std::mem::swap(mut_scratch, mut_scratch2);
                    }
                }
                if let Some(gc) = pack_super_cand(mut_scratch, &self.const_pool) {
                    gpu_cands.push(gc);
                    gpu_meta.push((idx as u8, arm as u8));
                } else {
                    let d = hamming_arith_distance(mut_scratch, bank, self.eval_vecs);
                    cpu_fallback.push((
                        idx as u8,
                        arm as u8,
                        GpuScore {
                            bit_err: d.min(u32::MAX as u64) as u32,
                            vec_mismatches: u32::from(d > 0),
                        },
                        mut_scratch.clone(),
                    ));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process_scored_batch(
        &mut self,
        gpu_cands: &[GpuSuperCand],
        gpu_meta: &[(u8, u8)],
        gpu_scores: &[GpuScore],
        cpu_fallback: &[(u8, u8, GpuScore, SuperProg)],
        bank: &mut VecBank,
        deadline: Instant,
        best_dist_for_island: &mut [u64],
        best_for_island: &mut [Option<(usize, bool, u64, AppleCost, f64)>],
        seen_zero: &mut FxSet<u64>,
        zero_hits: &mut Vec<(usize, SuperProg)>,
    ) -> bool {
        let n_islands = self.islands.len();
        best_dist_for_island.fill(u64::MAX);
        best_for_island.fill(None);
        seen_zero.clear();
        zero_hits.clear();

        // Deterministic per-island selection + immediate zero-error hit harvesting!
        // Only unpack `GpuSuperCand -> SuperProg` & run `AppleCostModel::cost` for genuine island contenders
        // (`dist <= best_dist + 4`) or zero-error hits (`vec_mismatches == 0`), avoiding 32k heap allocs/round!
        for (gi, (&(idx_u8, arm_u8), &sc)) in gpu_meta.iter().zip(gpu_scores.iter()).enumerate() {
            let idx = idx_u8 as usize;
            let arm = arm_u8 as usize;
            self.stats.proposals += 1;
            let dist = sc.bit_err as u64;
            let cur_energy = self.islands[idx].energy;

            if dist < self.best_dist {
                self.best_dist = dist;
                self.stats.best_distance = dist;
            }

            let is_zero = sc.vec_mismatches == 0;
            let is_contender = is_zero || dist <= best_dist_for_island[idx].saturating_add(4);
            if is_contender {
                if let Some(cand) = unpack_super_cand(&gpu_cands[gi], self.ty, self.spec.n_inputs, &self.const_pool) {
                    let (cost, energy) = self.energy_from_dist(&cand, dist);
                    let reward = if is_zero {
                        2.5
                    } else if energy < cur_energy - 1e-6 {
                        1.0
                    } else {
                        0.0
                    };
                    self.bandit.record(arm, reward);

                    if dist < best_dist_for_island[idx] {
                        best_dist_for_island[idx] = dist;
                    }
                    let better = match best_for_island[idx] {
                        None => true,
                        Some((_, _, _, _, best_e)) => energy < best_e,
                    };
                    if better {
                        best_for_island[idx] = Some((gi, false, dist, cost, energy));
                    }
                    if is_zero && self.is_pareto_candidate(cost) {
                        let h = cand.canonical_hash();
                        if seen_zero.insert(h) {
                            zero_hits.push((arm, cand));
                        }
                    }
                } else {
                    self.bandit.record(arm, 0.0);
                }
            } else {
                let approx_e = dist as f64;
                self.bandit.record(arm, if approx_e < cur_energy - 1e-6 { 1.0 } else { 0.0 });
            }
        }

        for (fi, &(idx_u8, arm_u8, sc, ref cand)) in cpu_fallback.iter().enumerate() {
            let idx = idx_u8 as usize;
            let arm = arm_u8 as usize;
            self.stats.proposals += 1;
            let dist = sc.bit_err as u64;
            let (cost, energy) = self.energy_from_dist(cand, dist);
            let cur_energy = self.islands[idx].energy;

            if dist < self.best_dist {
                self.best_dist = dist;
                self.stats.best_distance = dist;
            }
            let reward = if sc.vec_mismatches == 0 {
                2.5
            } else if energy < cur_energy - 1e-6 {
                1.0
            } else {
                0.0
            };
            self.bandit.record(arm, reward);

            if dist < best_dist_for_island[idx] {
                best_dist_for_island[idx] = dist;
            }
            let better = match best_for_island[idx] {
                None => true,
                Some((_, _, _, _, best_e)) => energy < best_e,
            };
            if better {
                best_for_island[idx] = Some((fi, true, dist, cost, energy));
            }
            if sc.vec_mismatches == 0 && self.is_pareto_candidate(cost) {
                let h = cand.canonical_hash();
                if seen_zero.insert(h) {
                    zero_hits.push((arm, cand.clone()));
                }
            }
        }

        // Metropolis-Hastings move per island from its best GPU-scored proposal.
        for idx in 0..n_islands {
            let Some((entry_idx, is_cpu, dist, cost, energy)) = best_for_island[idx] else {
                continue;
            };
            let cur_energy = self.islands[idx].energy;
            let beta = self.islands[idx].beta;
            let delta = energy - cur_energy;
            if delta <= 0.0 || self.rng.next_f64() < (-beta * delta).exp() {
                let winner_prog = if is_cpu {
                    Some(cpu_fallback[entry_idx].3.clone())
                } else {
                    unpack_super_cand(&gpu_cands[entry_idx], self.ty, self.spec.n_inputs, &self.const_pool)
                };
                if let Some(prog) = winner_prog {
                    self.stats.accepted += 1;
                    self.islands[idx].prog = prog;
                    self.islands[idx].dist = dist;
                    self.islands[idx].cost = cost;
                    self.islands[idx].energy = energy;
                }
            }
        }

        // Formally CEGIS/CDCL-SAT verify every unique zero-error GPU hit!
        let ce_before = self.stats.counterexamples_found;
        for (arm, cand) in zero_hits.drain(..) {
            if Instant::now() >= deadline {
                break;
            }
            if self.try_verify_candidate(cand, bank) {
                self.bandit.record(arm, 5.0);
            }
        }

        // Parallel Tempering Replica Exchange & Semantic Sub-DAG Crossover across islands.
        if n_islands >= 2 {
            self.attempt_replica_exchange((self.round & 1) as usize);
            if self.round % 2 == 0 {
                self.attempt_crossover(bank);
            }
        }
        self.stats.counterexamples_found > ce_before
    }

    fn run_gpu_on_device_until(
        &mut self,
        bank: &mut VecBank,
        eff_max_ops: usize,
        deadline: Instant,
        gpu_ref: &SharedEvaluator,
    ) -> StokePtReport {
        let n_islands = self.islands.len().min(MAX_GPU_STOKE_SEEDS);
        let mask = self.ty.scalar_mask();
        let sm = self.ty.shift_mask();

        // Build compact 32-op palette prioritizing ops present in `self.spec` + top ARM64 scalar ops!
        let mut pal: Vec<u32> = Vec::with_capacity(32);
        for inst in &self.spec.insts {
            let code = inst.op.as_u8() as u32;
            if !pal.contains(&code) && pal.len() < 32 {
                pal.push(code);
            }
        }
        for &op in &self.palette {
            let code = op.as_u8() as u32;
            if !pal.contains(&code) && pal.len() < 32 {
                pal.push(code);
            }
        }
        if pal.is_empty() {
            pal.push(SuperOp::Add.as_u8() as u32);
        }

        let mut imms: Vec<u32> = Vec::with_capacity(16);
        for &c in &self.scalar_imms {
            let v = c & mask;
            if (((v as i32) as i64 as u64) & mask) == v {
                let u = v as u32;
                if !imms.contains(&u) && imms.len() < 16 {
                    imms.push(u);
                }
            }
        }
        if imms.is_empty() {
            imms.push(0);
            imms.push(1);
        }

        let mut shifts: Vec<u32> = Vec::with_capacity(16);
        for &s in &self.shifts {
            let sv = (s as u32) & sm;
            if sv > 0 && !shifts.contains(&sv) && shifts.len() < 16 {
                shifts.push(sv);
            }
        }
        if shifts.is_empty() {
            shifts.push(1);
        }

        let mut n_const_pool = 0u32;
        for c in &self.const_pool {
            if c.lo != 0 || c.hi != 0 {
                n_const_pool += 1;
            }
        }

        let mut params = GpuStokeParams {
            n_seeds: n_islands as u32,
            n_cands: if self.eval_vecs > 32 {
                MAX_GPU_STOKE_DENSE_CANDS as u32
            } else {
                MAX_GPU_STOKE_CANDS as u32
            },
            max_ops: eff_max_ops as u32,
            max_keep_dist: 256,
            palette_len: pal.len() as u32,
            imms_len: imms.len() as u32,
            shifts_len: shifts.len() as u32,
            n_const_pool,
            rng_seed: self.rng.next_u64(),
            ..Default::default()
        };
        for (i, &op) in pal.iter().enumerate() {
            params.palette[i] = op;
        }
        for (i, &im) in imms.iter().enumerate() {
            params.imms[i] = im;
        }
        for (i, &sh) in shifts.iter().enumerate() {
            params.shifts[i] = sh;
        }

        let mut gpu_vecs = pack_super_vecs(bank, &self.const_pool, self.eval_vecs);
        let mut seeds: Vec<GpuSuperCand> = Vec::with_capacity(n_islands);
        let mut hits: Vec<GpuStokeHit> = Vec::with_capacity(512);
        let mut best_for_island: Vec<Option<(SuperProg, u64, AppleCost, f64)>> = vec![None; n_islands];
        let mut seen_zero: FxSet<u64> = FxSet::default();
        let mut zero_hits: Vec<SuperProg> = Vec::with_capacity(64);
        let mut in_flight: Option<StokeMutTicket> = None;

        let pack_seeds = |islands: &[Island], const_pool: &[Val128; MAX_CONST_POOL], out: &mut Vec<GpuSuperCand>| {
            out.clear();
            for isl in islands.iter().take(n_islands) {
                if let Some(gc) = pack_super_cand(&isl.prog, const_pool) {
                    out.push(gc);
                }
            }
        };

        let process_hits = |this: &mut Self,
                                hits: &[GpuStokeHit],
                                bank: &mut VecBank,
                                sat_deadline: Instant,
                                best_for_island: &mut [Option<(SuperProg, u64, AppleCost, f64)>],
                                seen_zero: &mut FxSet<u64>,
                                zero_hits: &mut Vec<SuperProg>|
         -> bool {
            for slot in best_for_island.iter_mut() {
                *slot = None;
            }
            seen_zero.clear();
            zero_hits.clear();

            for h in hits {
                let idx = (h.seed_idx as usize).min(n_islands.saturating_sub(1));
                let dist = h.bit_err as u64;
                if dist < this.best_dist {
                    this.best_dist = dist;
                    this.stats.best_distance = dist;
                }
                let Some(cand) = unpack_super_cand(&h.cand, this.ty, this.spec.n_inputs, &this.const_pool) else {
                    continue;
                };
                let (cost, energy) = this.energy_from_dist(&cand, dist);
                let better = match best_for_island[idx] {
                    None => true,
                    Some((_, _, _, best_e)) => energy < best_e,
                };
                if better {
                    best_for_island[idx] = Some((cand.clone(), dist, cost, energy));
                }
                if h.vec_mismatches == 0 && this.is_pareto_candidate(cost) {
                    let ch = cand.canonical_hash();
                    if seen_zero.insert(ch) {
                        zero_hits.push(cand);
                    }
                }
            }

            // Metropolis-Hastings acceptance per island from its best on-GPU mutated hit.
            for idx in 0..n_islands {
                let Some((prog, dist, cost, energy)) = best_for_island[idx].take() else {
                    continue;
                };
                let cur_energy = this.islands[idx].energy;
                let beta = this.islands[idx].beta;
                let delta = energy - cur_energy;
                if delta <= 0.0 || this.rng.next_f64() < (-beta * delta).exp() {
                    this.stats.accepted += 1;
                    this.islands[idx].prog = prog;
                    this.islands[idx].dist = dist;
                    this.islands[idx].cost = cost;
                    this.islands[idx].energy = energy;
                }
            }

            // Formally CEGIS/CDCL-SAT verify Tier-0/Tier-1 zero-error GPU hits (always granting a clean
            // SAT verification window so newly discovered shorter hits are never dropped at deadline!).
            let ce_before = this.stats.counterexamples_found;
            for cand in zero_hits.drain(..) {
                if Instant::now() >= sat_deadline {
                    break;
                }
                let _ = this.try_verify_candidate(cand, bank);
            }

            if n_islands >= 2 {
                this.attempt_replica_exchange((this.round & 1) as usize);
                if this.round % 2 == 0 {
                    this.attempt_crossover(bank);
                }
            }
            this.stats.counterexamples_found > ce_before
        };

        // Depth-1 per worker across 8 shared Metal ring slots (`524k` fast / `131k` dense cands/dispatch,
        // `~4-8 ms`/dispatch): zero GPU queue backlog across 16 workers, 15-20 PT evolution rounds per cone,
        // and clean zero-overshoot completion across all 4 window tiers!
        while Instant::now() < deadline {
            self.round += 1;
            pack_seeds(&self.islands, &self.const_pool, &mut seeds);
            if seeds.is_empty() {
                break;
            }
            params.n_seeds = seeds.len() as u32;
            if self.eval_vecs > 32 {
                params.n_cands = MAX_GPU_STOKE_DENSE_CANDS as u32;
                params.n_trials = GPU_STOKE_TRIALS_DENSE;
            } else {
                params.n_cands = MAX_GPU_STOKE_CANDS as u32;
                params.n_trials = GPU_STOKE_TRIALS_FAST;
            }
            // Dynamically tighten Tier-0 strictly-shorter threshold as STOKE finds shorter proven programs!
            let cur_best_ops = self
                .best_prog
                .as_ref()
                .map_or(self.spec.insts.len(), |p| p.insts.len())
                .min(eff_max_ops)
                .max(1);
            params.target_max_words = cur_best_ops as u32;
            let island_best = self.islands.iter().map(|i| i.dist).min().unwrap_or(self.best_dist);
            params.max_keep_dist = (island_best.min(u32::MAX as u64) as u32).saturating_add(96).clamp(64, 4096);
            params.rng_seed = self.rng.next_u64();

            if let Some(prev_ticket) = in_flight.take() {
                let prev_n = prev_ticket.n_cands as u64;
                let ok = collect_stoke_mutate_unlocked(gpu_ref, prev_ticket, &mut hits).is_ok();
                if deadline.saturating_duration_since(Instant::now()) >= Duration::from_millis(6) {
                    let next_tk = gpu_ref
                        .lock()
                        .ok()
                        .and_then(|mut ev| ev.try_submit_stoke_mutate_score(&seeds, &gpu_vecs, &params));
                    if let Some(tk) = next_tk {
                        in_flight = Some(tk);
                    }
                }
                if ok {
                    self.stats.proposals += prev_n;
                    let sat_dl = deadline.max(Instant::now() + Duration::from_millis(12));
                    let ce_grew = process_hits(
                        self,
                        &hits,
                        bank,
                        sat_dl,
                        &mut best_for_island,
                        &mut seen_zero,
                        &mut zero_hits,
                    );
                    if ce_grew {
                        self.eval_vecs = self.eval_vecs.min(bank.len().max(1));
                        gpu_vecs = pack_super_vecs(bank, &self.const_pool, self.eval_vecs);
                    }
                }
            } else {
                let submitted = gpu_ref
                    .lock()
                    .ok()
                    .and_then(|mut ev| ev.try_submit_stoke_mutate_score(&seeds, &gpu_vecs, &params));
                if let Some(tk) = submitted {
                    in_flight = Some(tk);
                } else {
                    std::thread::yield_now();
                }
            }
        }

        // Drain the final in-flight on-GPU STOKE dispatch and SAT-verify its Tier-0/1 zero-error hits!
        if let Some(last_ticket) = in_flight.take() {
            let last_n = last_ticket.n_cands as u64;
            if collect_stoke_mutate_unlocked(gpu_ref, last_ticket, &mut hits).is_ok() {
                self.stats.proposals += last_n;
                let sat_dl = Instant::now() + Duration::from_millis(20);
                let _ = process_hits(
                    self,
                    &hits,
                    bank,
                    sat_dl,
                    &mut best_for_island,
                    &mut seen_zero,
                    &mut zero_hits,
                );
            }
        }

        self.stats.arm_pulls = self.bandit.pulls;
        self.stats.best = self.best_prog.as_ref().map(|p| (p.clone(), self.best_cost));
        self.stats.pareto = self.pareto.clone();
        self.stats.clone()
    }

    fn run_gpu_batched_until(
        &mut self,
        bank: &mut VecBank,
        deadline: Instant,
        gpu_ref: &SharedEvaluator,
    ) -> StokePtReport {
        // Wave 84/85 Breakthrough: route all scalar cones fitting `tg_insts[128][12]` / `ulong regs[16]` to the
        // multi-trial zero-copy on-GPU `superopt_stoke_mutate_score` kernel (`1.048M` cands/dispatch, 25M–60M+ cands/s!).
        if self.ty.is_scalar()
            && self.spec.n_inputs >= 1
            && (self.spec.n_inputs as usize) <= 8
            && self.spec.insts.len() <= 12
            && (self.spec.n_inputs as usize) + self.spec.insts.len() <= 16
            && pack_super_cand(&self.spec, &self.const_pool).is_some()
        {
            let eff_max = self
                .cfg
                .max_ops
                .min(self.spec.insts.len().saturating_add(2))
                .min(12)
                .min(16 - self.spec.n_inputs as usize);
            if eff_max >= self.spec.insts.len().max(1) {
                return self.run_gpu_on_device_until(bank, eff_max, deadline, gpu_ref);
            }
        }

        let n_islands = self.islands.len();
        let rem = deadline.saturating_duration_since(Instant::now());
        // Saturate Apple Silicon Metal GPU with double-buffered 65k (`eval_vecs <= 32`) / 32k (`eval_vecs > 32`)
        // proposals/dispatch (~3–12 ms << 40 ms << 100 ms Rule-0 budget) overlapping CPU mutation & Metal GPU!
        let target_batch: usize = if self.eval_vecs > 32 {
            if rem >= Duration::from_millis(15) { 32_768 } else { 16_384 }
        } else if rem >= Duration::from_millis(15) {
            65_536
        } else {
            32_768
        }
        .clamp(GPU_MIN_BATCH, 65_536);
        let proposals_per_island = target_batch.div_ceil(n_islands).max(16);
        let total_cap = proposals_per_island * n_islands;

        struct PropBuf {
            gpu_cands: Vec<GpuSuperCand>,
            gpu_meta: Vec<(u8, u8)>,
            cpu_fallback: Vec<(u8, u8, GpuScore, SuperProg)>,
        }
        let mut bufs = [
            PropBuf {
                gpu_cands: Vec::with_capacity(total_cap),
                gpu_meta: Vec::with_capacity(total_cap),
                cpu_fallback: Vec::with_capacity(32),
            },
            PropBuf {
                gpu_cands: Vec::with_capacity(total_cap),
                gpu_meta: Vec::with_capacity(total_cap),
                cpu_fallback: Vec::with_capacity(32),
            },
        ];

        let mut gpu_vecs = pack_super_vecs(bank, &self.const_pool, self.eval_vecs);
        let mut gpu_scores: Vec<GpuScore> = Vec::with_capacity(total_cap);
        let mut mut_scratch = SuperProg::new(self.ty, self.spec.n_inputs, Vec::with_capacity(MAX_SUPER_OPS), 0);
        let mut mut_scratch2 = SuperProg::new(self.ty, self.spec.n_inputs, Vec::with_capacity(MAX_SUPER_OPS), 0);
        let mut base_prog = SuperProg::new(self.ty, self.spec.n_inputs, Vec::with_capacity(MAX_SUPER_OPS), 0);
        let mut best_dist_for_island: Vec<u64> = vec![u64::MAX; n_islands];
        let mut best_for_island: Vec<Option<(usize, bool, u64, AppleCost, f64)>> = vec![None; n_islands];
        let mut seen_zero: FxSet<u64> = FxSet::default();
        let mut zero_hits: Vec<(usize, SuperProg)> = Vec::with_capacity(32);

        let mut in_flight: Option<(usize, ScoreTicket)> = None;
        let mut next_bi = 0usize;

        while Instant::now() < deadline {
            self.round += 1;
            let bi = next_bi;
            next_bi = 1 - bi;

            // 1. CPU generates `32,768` zero-alloc mutations into `bufs[bi]` WHILE Metal GPU runs `in_flight`!
            self.generate_gpu_batch(
                bank,
                proposals_per_island,
                &mut bufs[bi].gpu_cands,
                &mut bufs[bi].gpu_meta,
                &mut bufs[bi].cpu_fallback,
                &mut mut_scratch,
                &mut mut_scratch2,
                &mut base_prog,
            );
            if bufs[bi].gpu_cands.is_empty() && bufs[bi].cpu_fallback.is_empty() {
                break;
            }

            // 2. If a previous batch is already in flight on Metal GPU, collect it (unlocked!) and immediately
            //    submit `bufs[bi]` so the Metal GPU queue stays continuously fed with zero idle bubbles!
            if let Some((prev_bi, prev_ticket)) = in_flight.take() {
                if collect_score_super_unlocked(gpu_ref, prev_ticket, &mut gpu_scores).is_err() {
                    gpu_scores.clear();
                    gpu_scores.extend(crate::gpu_eval::score_super_batch_cpu(&bufs[prev_bi].gpu_cands, &gpu_vecs));
                }
                // Immediately enqueue `bufs[bi]` BEFORE running CPU Metropolis/SAT on `bufs[prev_bi]`!
                if !bufs[bi].gpu_cands.is_empty()
                    && let Ok(mut ev) = gpu_ref.lock()
                    && let Some(t) = ev.try_submit_score_super(&bufs[bi].gpu_cands, &gpu_vecs)
                {
                    in_flight = Some((bi, t));
                }
                let ce_grew = self.process_scored_batch(
                    &bufs[prev_bi].gpu_cands,
                    &bufs[prev_bi].gpu_meta,
                    &gpu_scores,
                    &bufs[prev_bi].cpu_fallback,
                    bank,
                    deadline,
                    &mut best_dist_for_island,
                    &mut best_for_island,
                    &mut seen_zero,
                    &mut zero_hits,
                );
                if ce_grew {
                    self.eval_vecs = self.eval_vecs.min(bank.len().max(1));
                    gpu_vecs = pack_super_vecs(bank, &self.const_pool, self.eval_vecs);
                }
                // If `bufs[bi]` could not be queued asynchronously (e.g. ring temporarily full), score now.
                if in_flight.is_none() {
                    gpu_scores.clear();
                    if !bufs[bi].gpu_cands.is_empty() {
                        match gpu_ref.lock() {
                            Ok(mut ev) => {
                                ev.score_super_batch_into(&bufs[bi].gpu_cands, &gpu_vecs, &mut gpu_scores);
                            }
                            Err(_) => {
                                gpu_scores.extend(crate::gpu_eval::score_super_batch_cpu(&bufs[bi].gpu_cands, &gpu_vecs));
                            }
                        }
                    }
                    let ce_grew2 = self.process_scored_batch(
                        &bufs[bi].gpu_cands,
                        &bufs[bi].gpu_meta,
                        &gpu_scores,
                        &bufs[bi].cpu_fallback,
                        bank,
                        deadline,
                        &mut best_dist_for_island,
                        &mut best_for_island,
                        &mut seen_zero,
                        &mut zero_hits,
                    );
                    if ce_grew2 {
                        self.eval_vecs = self.eval_vecs.min(bank.len().max(1));
                        gpu_vecs = pack_super_vecs(bank, &self.const_pool, self.eval_vecs);
                    }
                }
            } else {
                // Prime the double-buffered pipeline on generation 1 (or synchronous fallback when GPU is off).
                let submitted = if !bufs[bi].gpu_cands.is_empty() {
                    gpu_ref.lock().ok().and_then(|mut ev| ev.try_submit_score_super(&bufs[bi].gpu_cands, &gpu_vecs))
                } else {
                    None
                };
                if let Some(t) = submitted {
                    in_flight = Some((bi, t));
                } else {
                    gpu_scores.clear();
                    if !bufs[bi].gpu_cands.is_empty() {
                        match gpu_ref.lock() {
                            Ok(mut ev) => {
                                ev.score_super_batch_into(&bufs[bi].gpu_cands, &gpu_vecs, &mut gpu_scores);
                            }
                            Err(_) => {
                                gpu_scores.extend(crate::gpu_eval::score_super_batch_cpu(&bufs[bi].gpu_cands, &gpu_vecs));
                            }
                        }
                    }
                    let ce_grew = self.process_scored_batch(
                        &bufs[bi].gpu_cands,
                        &bufs[bi].gpu_meta,
                        &gpu_scores,
                        &bufs[bi].cpu_fallback,
                        bank,
                        deadline,
                        &mut best_dist_for_island,
                        &mut best_for_island,
                        &mut seen_zero,
                        &mut zero_hits,
                    );
                    if ce_grew {
                        self.eval_vecs = self.eval_vecs.min(bank.len().max(1));
                        gpu_vecs = pack_super_vecs(bank, &self.const_pool, self.eval_vecs);
                    }
                }
            }
        }

        // Drain the final in-flight Metal GPU batch cleanly so zero `PendingBatch`es remain!
        if let Some((last_bi, last_ticket)) = in_flight.take() {
            if collect_score_super_unlocked(gpu_ref, last_ticket, &mut gpu_scores).is_err() {
                gpu_scores.clear();
                gpu_scores.extend(crate::gpu_eval::score_super_batch_cpu(&bufs[last_bi].gpu_cands, &gpu_vecs));
            }
            let _ = self.process_scored_batch(
                &bufs[last_bi].gpu_cands,
                &bufs[last_bi].gpu_meta,
                &gpu_scores,
                &bufs[last_bi].cpu_fallback,
                bank,
                deadline + Duration::from_millis(5),
                &mut best_dist_for_island,
                &mut best_for_island,
                &mut seen_zero,
                &mut zero_hits,
            );
        }

        self.stats.arm_pulls = self.bandit.pulls;
        self.stats.best = self.best_prog.as_ref().map(|p| (p.clone(), self.best_cost));
        self.stats.pareto = self.pareto.clone();
        self.stats.clone()
    }

    fn attempt_replica_exchange(&mut self, parity: usize) {
        let n_islands = self.islands.len();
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

    #[inline]
    fn energy_from_dist(&self, prog: &SuperProg, dist: u64) -> (AppleCost, f64) {
        let cost = self.cfg.cost_model.cost(prog);
        let cost_term = if dist == 0 {
            (cost.score as f64) * 0.05
        } else {
            (cost.score as f64) * 0.002
        };
        let energy = (dist as f64) + cost_term;
        (cost, energy)
    }

    fn evaluate_energy(&self, prog: &SuperProg, bank: &VecBank) -> (u64, AppleCost, f64) {
        let dist = hamming_arith_distance(prog, bank, self.eval_vecs);
        let (cost, energy) = self.energy_from_dist(prog, dist);
        (dist, cost, energy)
    }

    #[inline]
    fn is_pareto_candidate(&self, cost: AppleCost) -> bool {
        if cost.is_strictly_better_than(self.best_cost) {
            return true;
        }
        if self.pareto.len() >= MAX_PARETO_VARIANTS {
            return false;
        }
        let orig_cost = self.cfg.cost_model.cost(&self.spec);
        let cap = self.best_cost.score.saturating_add(self.best_cost.score / 8).min(orig_cost.score);
        cost.score <= cap
            && (cost.crit_lat_x10 <= self.best_cost.crit_lat_x10 || cost.code_bytes <= self.best_cost.code_bytes)
    }

    fn record_pareto(&mut self, cand: SuperProg, cost: AppleCost) {
        let h = cand.canonical_hash();
        if self.pareto.iter().any(|(p, _)| p.canonical_hash() == h) {
            return;
        }
        self.pareto.push((cand, cost));
        self.pareto.sort_by(|a, b| {
            a.1.score
                .cmp(&b.1.score)
                .then_with(|| a.1.crit_lat_x10.cmp(&b.1.crit_lat_x10))
                .then_with(|| a.1.code_bytes.cmp(&b.1.code_bytes))
                .then_with(|| a.0.canonical_hash().cmp(&b.0.canonical_hash()))
        });
        self.pareto.truncate(MAX_PARETO_VARIANTS);
    }

    fn try_verify_candidate(&mut self, cand: SuperProg, bank: &mut VecBank) -> bool {
        let cand = cand.dce();
        if !cand.is_valid() {
            return false;
        }
        let cost = self.cfg.cost_model.cost(&cand);
        if !self.is_pareto_candidate(cost) {
            return false;
        }
        let h = cand.canonical_hash();
        if h == self.spec.canonical_hash() || self.pareto.iter().any(|(p, _)| p.canonical_hash() == h) {
            return false;
        }
        if !matches_bank(&cand, bank) {
            return false;
        }
        self.stats.prover_calls += 1;
        match cegis_verify_and_refine(&self.spec, &cand, bank, self.cfg.sat_conflict_budget) {
            SuperProveResult::Proven => {
                self.stats.prover_proven += 1;
                self.record_pareto(cand.clone(), cost);
                if cost.is_strictly_better_than(self.best_cost) {
                    self.best_cost = cost;
                    self.best_prog = Some(cand.clone());
                    // Re-seed the coldest island with the newly proven champion so it keeps pushing even cheaper!
                    if let Some(cold) = self.islands.last_mut() {
                        cold.prog = cand;
                        cold.dist = 0;
                        cold.cost = cost;
                        cold.energy = (cost.score as f64) * 0.05;
                    }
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

    /// Applies one of the 9 UCB1 mutation arms while guaranteeing 100% SSA validity.
    fn mutate(&mut self, prog: &SuperProg, arm: usize, bank: &VecBank, batched: bool) -> Option<SuperProg> {
        let mut out = SuperProg::new(prog.ty, prog.n_inputs, Vec::with_capacity(prog.insts.len() + 1), prog.out_reg);
        self.mutate_into(prog, &mut out, arm, bank, batched).then_some(out)
    }

    /// Zero-allocation in-place variant of [`Self::mutate`] reusing `dst.insts` capacity across 32k-cand batches!
    fn mutate_into(
        &mut self,
        prog: &SuperProg,
        dst: &mut SuperProg,
        arm: usize,
        bank: &VecBank,
        batched: bool,
    ) -> bool {
        dst.ty = prog.ty;
        dst.n_inputs = prog.n_inputs;
        dst.out_reg = prog.out_reg;
        dst.live_in_types = prog.live_in_types;
        dst.insts.clear();
        dst.insts.extend_from_slice(&prog.insts);

        let p = dst;
        let n_in = p.n_inputs;
        let max_ops = self.cfg.max_ops.clamp(1, MAX_SUPER_OPS);

        match arm {
            // 0: Opcode swap at random instruction `k`.
            0 => {
                if p.insts.is_empty() {
                    return self.mutate_into(prog, p, 3, bank, batched);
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
                    return self.mutate_into(prog, p, 3, bank, batched);
                }
                let k = self.rng.next_usize(p.insts.len());
                let lim = n_in + k as u8;
                if lim == 0 {
                    return false;
                }
                let ar = p.insts[k].op.arity();
                if ar == 0 {
                    return self.mutate_into(prog, p, 2, bank, batched);
                }
                let slot = self.rng.next_usize(ar as usize);
                let new_r = self.rng.next_usize(lim as usize) as u8;
                match slot {
                    0 => p.insts[k].a = new_r,
                    1 => p.insts[k].b = new_r,
                    _ => p.insts[k].c = new_r,
                }
            }
            // 2: Immediate / magic-constant perturbation (stack-only index scan, zero heap allocs).
            2 => {
                let mut imm_idxs = [0usize; MAX_SUPER_OPS];
                let mut imm_n = 0usize;
                for (k, inst) in p.insts.iter().enumerate() {
                    if inst.op.uses_imm() && imm_n < MAX_SUPER_OPS {
                        imm_idxs[imm_n] = k;
                        imm_n += 1;
                    }
                }
                if imm_n == 0 {
                    return self.mutate_into(prog, p, 0, bank, batched);
                }
                let k = imm_idxs[self.rng.next_usize(imm_n)];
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
                    return self.mutate_into(prog, p, 4, bank, batched);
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
                    return self.mutate_into(prog, p, 0, bank, batched);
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
                    return self.mutate_into(prog, p, 1, bank, batched);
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
                    return self.mutate_into(prog, p, 1, bank, batched);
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
                    return self.mutate_into(prog, p, 3, bank, batched);
                }
                let k = self.rng.next_usize(p.insts.len());
                p.insts[k] = self.random_inst(n_in + k as u8);
            }
            // 7: Output retargeting — random register in GPU-batched mode (GPU evaluates all registers in parallel),
            //    or greedy nearest register on the scalar CPU path!
            7 => {
                let total = (n_in as usize) + p.insts.len();
                if total <= 1 {
                    return false;
                }
                if batched {
                    let mut r = self.rng.next_usize(total) as u8;
                    if r == p.out_reg {
                        r = ((r as usize + 1) % total) as u8;
                    }
                    p.out_reg = r;
                } else {
                    let mut best_r = p.out_reg;
                    let mut best_d = u64::MAX;
                    let orig_out = p.out_reg;
                    for r in 0..total {
                        p.out_reg = r as u8;
                        let d = hamming_arith_distance(p, bank, self.eval_vecs.min(8));
                        if d < best_d || (d == best_d && r < best_r as usize) {
                            best_d = d;
                            best_r = r as u8;
                        }
                    }
                    let _ = orig_out;
                    p.out_reg = best_r;
                }
            }
            // 8: Targeted Branchless `Select` & Bitfield / Power-of-2 Align-Up Mutation Templates!
            _ => {
                if !self.ty.is_scalar() || p.insts.is_empty() {
                    return self.mutate_into(prog, p, 0, bank, batched);
                }
                let mask = self.ty.scalar_mask();
                let bits = self.ty.bits().min(64);
                let k = self.rng.next_usize(p.insts.len());
                let lim = n_in + k as u8;
                if lim == 0 {
                    return false;
                }
                let cur = p.insts[k];
                match self.rng.next_usize(4) {
                    // 8a: Branchless `Select` template: collapse `CSel` or synthesize `CSInc`/`CSInv`/`CSNeg`/bool-ALU.
                    0 => {
                        let (cond, tv, fv) = if matches!(cur.op, SuperOp::CSel | SuperOp::CSInc | SuperOp::CSInv | SuperOp::CSNeg) {
                            (cur.a.min(lim - 1), cur.b.min(lim - 1), cur.c.min(lim - 1))
                        } else {
                            (
                                self.rng.next_usize(lim as usize) as u8,
                                self.rng.next_usize(lim as usize) as u8,
                                self.rng.next_usize(lim as usize) as u8,
                            )
                        };
                        p.insts[k] = match self.rng.next_usize(9) {
                            0 => SuperInst::ternary(SuperOp::CSInc, cond, tv, fv),
                            1 => SuperInst::ternary(SuperOp::CSInv, cond, tv, fv),
                            2 => SuperInst::ternary(SuperOp::CSNeg, cond, tv, fv),
                            3 => SuperInst::binary(SuperOp::Add, fv, cond),
                            4 => SuperInst::binary(SuperOp::Sub, fv, cond),
                            5 => SuperInst::binary(SuperOp::Or, fv, cond),
                            6 => SuperInst::binary(SuperOp::Xor, fv, cond),
                            7 => {
                                let s = self.sample_imm_for(SuperOp::AddLsl).0 as u8;
                                SuperInst::shifted(SuperOp::AddLsl, fv, cond, s)
                            }
                            _ => {
                                let s = self.sample_imm_for(SuperOp::SubLsl).0 as u8;
                                SuperInst::shifted(SuperOp::SubLsl, fv, cond, s)
                            }
                        };
                    }
                    // 8b: Bitfield extract / insert (`Ubfx` / `Sbfx` / `Bfi`) template.
                    1 => {
                        let a = if cur.op.arity() >= 1 && cur.a < lim {
                            cur.a
                        } else {
                            self.rng.next_usize(lim as usize) as u8
                        };
                        let (bf_imm, _) = self.sample_imm_for(SuperOp::Ubfx);
                        let op = match self.rng.next_usize(3) {
                            0 => SuperOp::Ubfx,
                            1 => SuperOp::Sbfx,
                            _ => SuperOp::Bfi,
                        };
                        let b = if op == SuperOp::Bfi {
                            self.rng.next_usize(lim as usize) as u8
                        } else {
                            0
                        };
                        p.insts[k] = SuperInst { op, a, b, c: 0, imm: bf_imm, imm_hi: 0 };
                    }
                    // 8c: Power-of-2 modulo / align-down / align-up (`(x + (k-1)) & !(k-1)`) template.
                    2 => {
                        let src = if cur.op.arity() >= 1 && cur.a < lim {
                            cur.a
                        } else {
                            self.rng.next_usize(lim as usize) as u8
                        };
                        let shift_opts = [1u32, 2, 3, 4, 5, 6, 8, 12];
                        let s = shift_opts[self.rng.next_usize(shift_opts.len())].min(bits.saturating_sub(1));
                        let lo = (1u64 << s) - 1;
                        let hi = (!lo) & mask;
                        if k + 1 < p.insts.len() && (self.rng.next_u64() & 1) == 0 {
                            // Emit 2-op align-up pair in place: `AddImm(src, k-1); AndImm(reg_k, !(k-1))`.
                            p.insts[k] = SuperInst::reg_imm(SuperOp::AddImm, src, lo);
                            p.insts[k + 1] = SuperInst::reg_imm(SuperOp::AndImm, n_in + k as u8, hi);
                        } else {
                            let imm = if (self.rng.next_u64() & 1) == 0 { hi } else { lo };
                            p.insts[k] = SuperInst::reg_imm(SuperOp::AndImm, src, imm);
                        }
                    }
                    // 8d: Sign/zero-extend collapse (`ZExt`/`SExt` -> `AndImm`/`Sbfx` or canonical width).
                    _ => {
                        let src = if cur.op.arity() >= 1 && cur.a < lim {
                            cur.a
                        } else {
                            self.rng.next_usize(lim as usize) as u8
                        };
                        let widths = [8u32, 16, 32];
                        let w = widths[self.rng.next_usize(widths.len())].min(bits.saturating_sub(1)).max(1);
                        p.insts[k] = if (self.rng.next_u64() & 1) == 0 {
                            SuperInst::reg_imm(SuperOp::AndImm, src, ((1u64 << w) - 1) & mask)
                        } else {
                            SuperInst::bitfield(SuperOp::Sbfx, src, 0, w as u8)
                        };
                    }
                }
            }
        }

        p.is_valid()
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
            let (lsb, fw) = if (self.rng.next_u64() & 1) == 0 {
                // 50% biased toward byte/nibble/spec-shift aligned bitfields (high hit rate on real SSA cones!).
                let lsb = if !self.shifts.is_empty() && (self.rng.next_u64() & 1) == 0 {
                    (self.shifts[self.rng.next_usize(self.shifts.len())] as u8).min(bits.saturating_sub(1))
                } else {
                    let common = [0u8, 1, 4, 8, 16, 24, 32];
                    common[self.rng.next_usize(common.len())].min(bits.saturating_sub(1))
                };
                let max_w = (bits - lsb).max(1);
                let common_w = [1u8, 4, 8, 16, 24, 32];
                let fw = common_w[self.rng.next_usize(common_w.len())].min(max_w).max(1);
                (lsb, fw)
            } else {
                let lsb = self.rng.next_usize(bits as usize) as u8;
                let fw = (1 + self.rng.next_usize((bits - lsb) as usize)) as u8;
                (lsb, fw)
            };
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

/// One-shot convenience entry point running Multi-Island Parallel Tempering STOKE for `cfg.budget_ms` (CPU path).
pub fn search_stoke_pt(spec: &SuperProg, bank: &mut VecBank, cfg: StokePtCfg) -> StokePtReport {
    search_stoke_pt_with_gpu(spec, bank, cfg, None)
}

/// One-shot convenience entry point running Multi-Island Parallel Tempering STOKE for `cfg.budget_ms`
/// with an optional shared Metal GPU [`crate::gpu_eval::Evaluator`] for batched population scoring.
pub fn search_stoke_pt_with_gpu(
    spec: &SuperProg,
    bank: &mut VecBank,
    cfg: StokePtCfg,
    gpu: Option<&SharedEvaluator>,
) -> StokePtReport {
    let deadline = Instant::now() + Duration::from_millis(cfg.budget_ms.max(1));
    let mut eng = ParallelTemperingStoke::new(spec, bank, cfg);
    eng.run_until_with_gpu(bank, deadline, gpu)
}

fn build_gpu_const_pool(ty: SuperType, scalar_imms: &[u64], neon_consts: &[Val128]) -> [Val128; MAX_CONST_POOL] {
    let mut pool = [Val128::ZERO; MAX_CONST_POOL];
    let mut n = 0usize;
    if ty.is_vec() {
        for &v in neon_consts {
            if n >= MAX_CONST_POOL {
                break;
            }
            if v.hi == 0 && ((v.lo as i32) as i64 as u64) == v.lo {
                continue;
            }
            if !pool[..n].contains(&v) {
                pool[n] = v;
                n += 1;
            }
        }
    } else {
        let mask = ty.scalar_mask();
        for &c in scalar_imms {
            if n >= MAX_CONST_POOL {
                break;
            }
            let v = c & mask;
            if (((v as i32) as i64 as u64) & mask) == v {
                continue;
            }
            let val = Val128::from_u64(v);
            if !pool[..n].contains(&val) {
                pool[n] = val;
                n += 1;
            }
        }
    }
    pool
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

        // Exercise `search_stoke_pt_with_gpu` (uses `superopt_score_super_batch` on Metal GPU when enabled, CPU fallback under no-gpu).
        let gpu = std::sync::Arc::new(std::sync::Mutex::new(crate::gpu_eval::Evaluator::new(true)));
        let mut gbank = VecBank::generate_for(&spec, 64, 31415);
        let grep = search_stoke_pt_with_gpu(&spec, &mut gbank, cfg.clone(), Some(&gpu));
        let (gbest, gcost) = grep.best.expect("search_stoke_pt_with_gpu must discover strictly cheaper proven prog");
        assert!(gcost.is_strictly_better_than(AppleCostModel::SPEED.cost(&spec)));
        assert_eq!(prove_super_equiv(&spec, &gbest, cfg.sat_conflict_budget), SuperProveResult::Proven);
    }

    #[test]
    fn wave80_zero_alloc_pack_unpack_roundtrip_bit_exact() {
        let wide_k = 0x1234_5678_9ABC_DEF1u64;
        let mut consts = [Val128::ZERO; MAX_CONST_POOL];
        consts[0] = Val128::from_u64(wide_k);
        let prog = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::konst(wide_k),
                SuperInst::binary(SuperOp::Xor, 0, 2),
                SuperInst::shifted(SuperOp::AddLsl, 3, 1, 3),
                SuperInst::reg_imm(SuperOp::AndImm, 4, !15u64),
            ],
            5,
        );
        let packed = pack_super_cand(&prog, &consts).expect("pack must succeed");
        let unpacked = unpack_super_cand(&packed, SuperType::I64, 2, &consts).expect("unpack must succeed");
        assert_eq!(unpacked.insts, prog.insts);
        assert_eq!(unpacked.out_reg, prog.out_reg);
        assert_eq!(prove_super_equiv(&prog, &unpacked, crate::prover::DEFAULT_CONFLICT_BUDGET), SuperProveResult::Proven);
    }
}
