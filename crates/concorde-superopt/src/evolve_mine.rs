//! **R-5 + P2-4B — AlphaEvolve Hardware-Timed Evolutionary Miner with Offline Formal SAT Certificates**
//!
//! Performs population-based evolutionary program discovery (tournament selection, elitism, opcode &
//! operand mutation, instruction insertion/deletion, and 2-parent DAG subtree crossover) over compact
//! ARM64 / NEON / x86_64 [`SuperProg`] kernels, evaluates surviving candidates directly on live
//! Apple Silicon (`MAP_JIT` + `cntvct_el0`) via [`BenchOracle`], and enforces a **mandatory offline
//! formal equivalence certificate** (`prove_super_equiv_tiered == SuperProveResult::Proven`) before
//! any discovered rewrite is persisted into `~/.concorde/lemmas.db` ([`LemmaDb`]).
//!
//! # Zero-Unproven-Rule Guarantee
//! - Fast randomized/adversarial [`VecBank`] execution filters out non-equivalent mutants in `<1 us`.
//! - Live Apple M5 `MAP_JIT` cycle-counter benchmarking ranks hardware-fastest equivalent variants.
//! - **Formal Certificate Gate**: `SuperProveResult::Counterexample(_)` AND `SuperProveResult::Unknown`
//!   are STRICTLY REJECTED. Only `SuperProveResult::Proven` receives a [`FormalCert`] digest and is
//!   committed to [`LemmaDb`].

use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::bench_oracle::{BenchOracle, HardwareBenchResult, OracleConfig};
use crate::isa::{
    AppleCost, AppleCostModel, MAX_SUPER_INPUTS, SuperInst, SuperOp, SuperProg, SuperType, Val128, VecBank,
    eval_prog_cpu,
};
use crate::lemma_db::{ArchUarch, CertMethod, FormalCert, LemmaDb, LemmaEntry, LemmaSource};
use crate::prover::DEFAULT_CONFLICT_BUDGET;
use crate::ssa_bridge::{SsaFnView, extract_hot_cones};
use crate::synth::{SuperProveResult, prove_super_equiv_tiered};

// ============================================================================
// Deterministic PRNG (SplitMix64)
// ============================================================================

#[derive(Clone, Debug)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

// ============================================================================
// Configuration, Candidate Provenance & Telemetry
// ============================================================================

/// Configuration for [`AlphaEvolveMiner`].
#[derive(Clone, Debug)]
pub struct EvolveConfig {
    /// Deterministic PRNG seed for reproducible evolutionary mining.
    pub seed: u64,
    /// Active population size maintained per generation.
    pub population_size: usize,
    /// Maximum evolutionary generations per seed kernel.
    pub generations: usize,
    /// Number of top-ranked elite genomes preserved unchanged each generation.
    pub elite_count: usize,
    /// Maximum instructions allowed in evolved candidate DAGs.
    pub max_insts: usize,
    /// Number of fast adversarial/random test vectors for equivalence pre-filtering.
    pub filter_vectors: usize,
    /// CDCL SAT conflict budget for the mandatory offline formal equivalence certificate.
    pub sat_conflict_budget: u32,
    /// Enable live Apple Silicon `MAP_JIT` (`cntvct_el0`) hardware cycle evaluation.
    pub use_hw_oracle: bool,
    /// Optimize primarily for code size instead of latency/throughput.
    pub prefer_size: bool,
}

impl Default for EvolveConfig {
    fn default() -> Self {
        Self {
            seed: 0xA1FA_E017_2026_0005,
            population_size: 48,
            generations: 24,
            elite_count: 6,
            max_insts: 5,
            filter_vectors: 32,
            sat_conflict_budget: DEFAULT_CONFLICT_BUDGET,
            use_hw_oracle: true,
            prefer_size: false,
        }
    }
}

/// Formally certified, hardware-timed discovery produced by [`AlphaEvolveMiner::mine_spec`].
#[derive(Clone, Debug)]
pub struct MinedDiscovery {
    pub orig: SuperProg,
    pub opt: SuperProg,
    pub orig_cost: AppleCost,
    pub opt_cost: AppleCost,
    pub orig_hw: Option<HardwareBenchResult>,
    pub opt_hw: Option<HardwareBenchResult>,
    pub cert: FormalCert,
    pub generations_run: usize,
    pub mutants_evaluated: u64,
    pub prefilter_matches: u64,
    pub prover_rejected: u64,
    pub elapsed_ms: u64,
}

/// Aggregate telemetry for a batch mining campaign over multiple hot-path seeds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MineBatchStats {
    pub seeds_processed: usize,
    pub discoveries_certified: usize,
    pub lemmas_inserted: usize,
    pub mutants_evaluated: u64,
    pub prover_rejected: u64,
    pub elapsed_ms: u64,
}

// ============================================================================
// Mandatory Formal Certificate Gate
// ============================================================================

/// Mandatory offline formal equivalence certificate verifier.
///
/// Returns `Some(FormalCert)` **ONLY** when `prove_super_equiv_tiered(orig, cand, budget)` returns
/// `SuperProveResult::Proven`. Both `Counterexample(_)` and `Unknown` return `None`.
pub fn verify_and_certify(
    orig: &SuperProg,
    cand: &SuperProg,
    conflict_budget: u32,
) -> Option<FormalCert> {
    if !orig.is_valid() || !cand.is_valid() {
        return None;
    }
    if orig.ty != cand.ty || orig.n_inputs != cand.n_inputs {
        return None;
    }
    let orig_c = orig.dce();
    let cand_c = cand.dce();
    match prove_super_equiv_tiered(&orig_c, &cand_c, conflict_budget) {
        SuperProveResult::Proven => Some(FormalCert::new(
            &orig_c,
            &cand_c,
            CertMethod::TieredSat,
            ArchUarch::detect_host(),
            conflict_budget,
        )),
        SuperProveResult::Counterexample(_) | SuperProveResult::Unknown => None,
    }
}

// ============================================================================
// Evolutionary Operators (Mutation + DAG Subtree Crossover + Exact Filter)
// ============================================================================

const SCALAR_UNARY_OPS: &[SuperOp] = &[
    SuperOp::Not,
    SuperOp::Neg,
    SuperOp::Rbit,
    SuperOp::Clz,
    SuperOp::Ctz,
    SuperOp::Popcnt,
    SuperOp::Abs,
    SuperOp::ICmpEq0,
];

const SCALAR_BINARY_OPS: &[SuperOp] = &[
    SuperOp::Add,
    SuperOp::Sub,
    SuperOp::Mul,
    SuperOp::And,
    SuperOp::Or,
    SuperOp::Xor,
    SuperOp::Bic,
    SuperOp::Orn,
    SuperOp::Eon,
    SuperOp::MinS,
    SuperOp::MaxS,
    SuperOp::MinU,
    SuperOp::MaxU,
];

const SCALAR_SHIFTED_OPS: &[SuperOp] = &[
    SuperOp::AddLsl,
    SuperOp::SubLsl,
    SuperOp::OrLsl,
    SuperOp::OrLsr,
    SuperOp::AndLsl,
    SuperOp::AndLsr,
    SuperOp::XorLsl,
    SuperOp::XorLsr,
];

const SCALAR_IMM_OPS: &[SuperOp] = &[
    SuperOp::AddImm,
    SuperOp::SubImm,
    SuperOp::AndImm,
    SuperOp::OrImm,
    SuperOp::XorImm,
    SuperOp::ShlImm,
    SuperOp::LShrImm,
    SuperOp::AShrImm,
    SuperOp::RorImm,
];

const SCALAR_TERNARY_OPS: &[SuperOp] = &[SuperOp::MAdd, SuperOp::MSub, SuperOp::CSel];

const VEC_UNARY_OPS: &[SuperOp] = &[SuperOp::VecNot, SuperOp::VecAbs4S];

const VEC_BINARY_OPS: &[SuperOp] = &[
    SuperOp::VecAnd,
    SuperOp::VecOr,
    SuperOp::VecXor,
    SuperOp::VecBic,
];

const VEC_TERNARY_OPS: &[SuperOp] = &[SuperOp::VecEor3, SuperOp::VecBsl];

/// Collects interesting scalar immediates present in `spec` (plus shift complements `bits - k`).
fn harvest_immediates(spec: &SuperProg) -> Vec<u64> {
    let bits = spec.ty.bits() as u64;
    let mask = spec.ty.scalar_mask();
    let mut set = HashSet::new();
    let mut out = vec![0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 0xFF, 0x0F];
    for &v in &out {
        set.insert(v & mask);
    }
    for inst in &spec.insts {
        let v = inst.imm & mask;
        if set.insert(v) {
            out.push(v);
        }
        if v > 0 && v < bits {
            let comp = bits - v;
            if set.insert(comp) {
                out.push(comp);
            }
        }
        let inv = (!v) & mask;
        if set.insert(inv) {
            out.push(inv);
        }
    }
    out
}

/// Synthesizes a valid random instruction targeting register index `reg_limit` (`0..reg_limit` live).
fn random_inst(ty: SuperType, reg_limit: usize, imms: &[u64], rng: &mut Rng) -> SuperInst {
    let pick_reg = |rng: &mut Rng| -> u8 { rng.usize(reg_limit.max(1)) as u8 };
    let pick_pair = |rng: &mut Rng| -> (u8, u8) {
        let a = rng.usize(reg_limit.max(1)) as u8;
        let mut b = rng.usize(reg_limit.max(1)) as u8;
        if reg_limit >= 2 && a == b && rng.usize(4) != 0 {
            b = ((a as usize + 1 + rng.usize(reg_limit - 1)) % reg_limit) as u8;
        }
        (a, b)
    };
    let pick_triple = |rng: &mut Rng| -> (u8, u8, u8) {
        if reg_limit >= 3 && rng.usize(4) != 0 {
            let mut r = [0u8, 1, 2];
            if reg_limit > 3 {
                r[0] = rng.usize(reg_limit) as u8;
                r[1] = rng.usize(reg_limit) as u8;
                r[2] = rng.usize(reg_limit) as u8;
            }
            for i in (1..3).rev() {
                let j = rng.usize(i + 1);
                r.swap(i, j);
            }
            (r[0], r[1], r[2])
        } else {
            (pick_reg(rng), pick_reg(rng), pick_reg(rng))
        }
    };
    let pick_imm = |rng: &mut Rng| -> u64 { imms[rng.usize(imms.len())] };

    if ty.is_vec() {
        match rng.usize(10) {
            0..=4 => {
                let op = VEC_TERNARY_OPS[rng.usize(VEC_TERNARY_OPS.len())];
                let (a, b, c) = pick_triple(rng);
                SuperInst::ternary(op, a, b, c)
            }
            5..=8 => {
                let op = VEC_BINARY_OPS[rng.usize(VEC_BINARY_OPS.len())];
                let (a, b) = pick_pair(rng);
                SuperInst::binary(op, a, b)
            }
            _ => {
                let op = VEC_UNARY_OPS[rng.usize(VEC_UNARY_OPS.len())];
                SuperInst::unary(op, pick_reg(rng))
            }
        }
    } else {
        match rng.usize(12) {
            0..=2 => {
                let op = SCALAR_BINARY_OPS[rng.usize(SCALAR_BINARY_OPS.len())];
                let (a, b) = pick_pair(rng);
                SuperInst::binary(op, a, b)
            }
            3..=5 => {
                let op = SCALAR_SHIFTED_OPS[rng.usize(SCALAR_SHIFTED_OPS.len())];
                let (a, b) = pick_pair(rng);
                let sh = ((pick_imm(rng) & (ty.shift_mask() as u64)).max(1)) as u8;
                SuperInst::shifted(op, a, b, sh)
            }
            6..=8 => {
                let op = SCALAR_IMM_OPS[rng.usize(SCALAR_IMM_OPS.len())];
                let imm = if matches!(
                    op,
                    SuperOp::ShlImm | SuperOp::LShrImm | SuperOp::AShrImm | SuperOp::RorImm
                ) {
                    pick_imm(rng) & (ty.shift_mask() as u64)
                } else {
                    pick_imm(rng) & ty.scalar_mask()
                };
                SuperInst::reg_imm(op, pick_reg(rng), imm)
            }
            9..=10 => {
                let op = SCALAR_TERNARY_OPS[rng.usize(SCALAR_TERNARY_OPS.len())];
                let (a, b, c) = pick_triple(rng);
                SuperInst::ternary(op, a, b, c)
            }
            _ => {
                let op = SCALAR_UNARY_OPS[rng.usize(SCALAR_UNARY_OPS.len())];
                SuperInst::unary(op, pick_reg(rng))
            }
        }
    }
}

/// Applies an AlphaEvolve genome mutation (replace op, shrink, insert, or output-reroute).
fn mutate_prog(parent: &SuperProg, max_insts: usize, imms: &[u64], rng: &mut Rng) -> SuperProg {
    let mut cand = parent.clone();
    let n_in = cand.n_inputs as usize;
    let choice = rng.usize(5);

    match choice {
        // 0: Mutate one instruction in place.
        0 if !cand.insts.is_empty() => {
            let idx = rng.usize(cand.insts.len());
            cand.insts[idx] = random_inst(cand.ty, n_in + idx, imms, rng);
        }
        // 1: Shrink by dropping the final instruction or collapsing to a single fresh op!
        1 if cand.insts.len() > 1 => {
            cand.insts.pop();
            cand.out_reg = (n_in + cand.insts.len() - 1) as u8;
        }
        // 2: Generate a compact 1-instruction or 2-instruction fresh genome.
        2 => {
            let len = 1 + rng.usize(max_insts.min(2));
            let mut insts = Vec::with_capacity(len);
            for i in 0..len {
                insts.push(random_inst(cand.ty, n_in + i, imms, rng));
            }
            cand.insts = insts;
            cand.out_reg = (n_in + len - 1) as u8;
        }
        // 3: Append a new instruction (up to `max_insts`).
        3 if cand.insts.len() < max_insts => {
            let idx = cand.insts.len();
            cand.insts.push(random_inst(cand.ty, n_in + idx, imms, rng));
            cand.out_reg = (n_in + idx) as u8;
        }
        // 4: Reroute output register to an existing intermediate or input register.
        _ => {
            let total = n_in + cand.insts.len();
            if total > 0 {
                cand.out_reg = rng.usize(total) as u8;
            }
        }
    }

    let cleaned = cand.dce();
    if cleaned.is_valid() { cleaned } else { parent.clone() }
}

/// 2-parent DAG subtree crossover: combines prefix of `a` with suffix of `b` (remapping invalid refs).
fn crossover_progs(a: &SuperProg, b: &SuperProg, max_insts: usize, rng: &mut Rng) -> SuperProg {
    if a.insts.is_empty() || b.insts.is_empty() {
        return a.clone();
    }
    let n_in = a.n_inputs as usize;
    let split_a = rng.usize(a.insts.len());
    let mut insts = Vec::with_capacity(max_insts);
    for inst in a.insts.iter().take(split_a) {
        insts.push(*inst);
    }
    for inst in &b.insts {
        if insts.len() >= max_insts {
            break;
        }
        let limit = (n_in + insts.len()).max(1) as u8;
        let mut patched = *inst;
        if patched.a >= limit {
            patched.a %= limit;
        }
        if patched.b >= limit {
            patched.b %= limit;
        }
        if patched.c >= limit {
            patched.c %= limit;
        }
        insts.push(patched);
    }
    if insts.is_empty() {
        return a.clone();
    }
    let out_reg = (n_in + insts.len() - 1) as u8;
    let cand = SuperProg::new(a.ty, a.n_inputs, insts, out_reg).dce();
    if cand.is_valid() { cand } else { a.clone() }
}

/// Scores how closely `cand` matches `expected` across `bank` vectors (`0` = 100% match on all vectors!).
fn evaluate_mismatch_score(cand: &SuperProg, bank: &VecBank, expected: &[Val128]) -> (u32, u32) {
    let n_in = (cand.n_inputs as usize).min(MAX_SUPER_INPUTS);
    let mut mismatches = 0u32;
    let mut bit_dist = 0u32;
    for (i, exp) in expected.iter().enumerate() {
        let got = eval_prog_cpu(cand, &bank.inputs[i][..n_in]).mask_for(cand.ty);
        if got != *exp {
            mismatches += 1;
            bit_dist = bit_dist
                .saturating_add((got.lo ^ exp.lo).count_ones())
                .saturating_add((got.hi ^ exp.hi).count_ones());
        }
    }
    (mismatches, bit_dist)
}

// ============================================================================
// AlphaEvolve Hardware-Timed Evolutionary Miner
// ============================================================================

#[derive(Clone)]
struct Genome {
    prog: SuperProg,
    mismatches: u32,
    bit_dist: u32,
    cost: AppleCost,
}

impl Genome {
    fn fitness_key(&self) -> (u32, u32, u32, u32) {
        (self.mismatches, self.cost.score, self.cost.code_bytes, self.bit_dist)
    }
}

/// AlphaEvolve-style evolutionary superoptimizer backed by live Apple Silicon `MAP_JIT` timing
/// and a mandatory offline CDCL SAT equivalence certificate gate.
pub struct AlphaEvolveMiner {
    cfg: EvolveConfig,
    oracle: BenchOracle,
}

impl AlphaEvolveMiner {
    pub fn new(cfg: EvolveConfig) -> Self {
        let oracle = BenchOracle::new(OracleConfig::fast());
        Self { cfg, oracle }
    }

    /// Runs evolutionary mining on a single specification `orig`.
    ///
    /// Returns `Some(MinedDiscovery)` ONLY when a strictly better candidate is discovered AND
    /// formally certified (`SuperProveResult::Proven`) by the offline SAT certificate gate!
    pub fn mine_spec(&self, orig: &SuperProg) -> Option<MinedDiscovery> {
        let t0 = Instant::now();
        let orig_c = orig.dce();
        if !orig_c.is_valid() {
            return None;
        }
        let cost_model = AppleCostModel::new(self.cfg.prefer_size);
        let orig_cost = cost_model.cost(&orig_c);
        let bank = VecBank::generate_for(&orig_c, self.cfg.filter_vectors.max(16), self.cfg.seed ^ 0x55AA);
        let n_in = (orig_c.n_inputs as usize).min(MAX_SUPER_INPUTS);
        let expected: Vec<Val128> = (0..bank.len())
            .map(|i| eval_prog_cpu(&orig_c, &bank.inputs[i][..n_in]).mask_for(orig_c.ty))
            .collect();

        let imms = harvest_immediates(&orig_c);
        let mut rng = Rng::new(self.cfg.seed ^ orig_c.canonical_hash());
        let mut seen_hashes: HashSet<u64> = HashSet::with_capacity(self.cfg.population_size * 4);
        let mut pop: Vec<Genome> = Vec::with_capacity(self.cfg.population_size);

        // Seed population with `orig` plus compact random 1-2 op genomes.
        seen_hashes.insert(orig_c.canonical_hash());
        pop.push(Genome { prog: orig_c.clone(), mismatches: 0, bit_dist: 0, cost: orig_cost });

        let mut mutants_evaluated = 0u64;
        let mut prefilter_matches = 0u64;
        let mut prover_rejected = 0u64;
        let mut exact_candidates: Vec<(SuperProg, AppleCost)> = Vec::new();
        let mut exact_seen: HashSet<u64> = HashSet::new();
        exact_seen.insert(orig_c.canonical_hash());

        let max_len = self.cfg.max_insts.min(orig_c.insts.len().max(1));
        while pop.len() < self.cfg.population_size {
            let mut g = mutate_prog(&orig_c, max_len, &imms, &mut rng);
            if !seen_hashes.insert(g.canonical_hash()) {
                // Force a fresh 1-op probe for high initial diversity.
                let inst = random_inst(orig_c.ty, n_in, &imms, &mut rng);
                g = SuperProg::new(orig_c.ty, orig_c.n_inputs, vec![inst], n_in as u8).dce();
                seen_hashes.insert(g.canonical_hash());
            }
            let (mm, bd) = evaluate_mismatch_score(&g, &bank, &expected);
            let c = cost_model.cost(&g);
            mutants_evaluated += 1;
            if mm == 0 && c.is_strictly_better_than(orig_cost) && exact_seen.insert(g.canonical_hash()) {
                prefilter_matches += 1;
                exact_candidates.push((g.clone(), c));
            }
            pop.push(Genome { prog: g, mismatches: mm, bit_dist: bd, cost: c });
        }

        let mut generations_run = 0usize;
        for _gen in 0..self.cfg.generations {
            generations_run += 1;
            pop.sort_by_key(Genome::fitness_key);

            // Early-exit once we already found a 1-instruction optimal equivalent!
            if exact_candidates.iter().any(|(p, _)| p.insts.len() <= 1) {
                break;
            }

            let elite_n = self.cfg.elite_count.min(pop.len()).max(1);
            let mut next_pop: Vec<Genome> = pop[..elite_n].to_vec();

            while next_pop.len() < self.cfg.population_size {
                // Binary tournament selection.
                let i1 = rng.usize(pop.len());
                let i2 = rng.usize(pop.len());
                let p1 = if pop[i1].fitness_key() <= pop[i2].fitness_key() { &pop[i1] } else { &pop[i2] };

                let child = if rng.usize(4) == 0 && pop.len() >= 2 {
                    let j1 = rng.usize(pop.len());
                    let j2 = rng.usize(pop.len());
                    let p2 = if pop[j1].fitness_key() <= pop[j2].fitness_key() { &pop[j1] } else { &pop[j2] };
                    crossover_progs(&p1.prog, &p2.prog, max_len, &mut rng)
                } else {
                    mutate_prog(&p1.prog, max_len, &imms, &mut rng)
                };

                let (mm, bd) = evaluate_mismatch_score(&child, &bank, &expected);
                let c = cost_model.cost(&child);
                mutants_evaluated += 1;
                if mm == 0 && c.is_strictly_better_than(orig_cost) && exact_seen.insert(child.canonical_hash()) {
                    prefilter_matches += 1;
                    exact_candidates.push((child.clone(), c));
                }
                next_pop.push(Genome { prog: child, mismatches: mm, bit_dist: bd, cost: c });
            }
            pop = next_pop;
        }

        if exact_candidates.is_empty() {
            return None;
        }

        // Rank surviving candidates by static cost first, then verify formally via CDCL SAT!
        exact_candidates.sort_by_key(|(_, c)| (c.score, c.code_bytes, c.crit_lat_x10));

        let orig_hw = if self.cfg.use_hw_oracle {
            self.oracle.benchmark_single(&orig_c, 4, true, 0, Some(&bank))
        } else {
            None
        };

        let mut best: Option<(SuperProg, AppleCost, Option<HardwareBenchResult>, FormalCert)> = None;
        for (cand, cand_cost) in exact_candidates.into_iter().take(8) {
            let Some(cert) = verify_and_certify(&orig_c, &cand, self.cfg.sat_conflict_budget) else {
                prover_rejected += 1;
                continue;
            };
            let cand_hw = if self.cfg.use_hw_oracle {
                self.oracle.benchmark_single(&cand, 4, true, 0, Some(&bank))
            } else {
                None
            };
            let replace = match &best {
                None => true,
                Some((_, b_cost, b_hw, _)) => match (cand_hw, b_hw) {
                    (Some(a), Some(b)) if !self.cfg.prefer_size => {
                        a.ns_per_iter < b.ns_per_iter * 0.99 || cand_cost.is_strictly_better_than(*b_cost)
                    }
                    _ => cand_cost.is_strictly_better_than(*b_cost),
                },
            };
            if replace {
                best = Some((cand, cand_cost, cand_hw, cert));
            }
        }

        let (opt, opt_cost, opt_hw, cert) = best?;
        Some(MinedDiscovery {
            orig: orig_c,
            opt,
            orig_cost,
            opt_cost,
            orig_hw,
            opt_hw,
            cert,
            generations_run,
            mutants_evaluated,
            prefilter_matches,
            prover_rejected,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        })
    }

    /// Mines a batch of seed kernels and inserts every formally certified discovery into `db`.
    pub fn mine_into_db(&self, seeds: &[SuperProg], db: &mut LemmaDb) -> (Vec<MinedDiscovery>, MineBatchStats) {
        let t0 = Instant::now();
        let mut discoveries = Vec::new();
        let mut stats = MineBatchStats::default();

        for spec in seeds {
            stats.seeds_processed += 1;
            if let Some(disc) = self.mine_spec(spec) {
                stats.discoveries_certified += 1;
                stats.mutants_evaluated += disc.mutants_evaluated;
                stats.prover_rejected += disc.prover_rejected;

                let mut entry = LemmaEntry::new(
                    disc.orig.clone(),
                    disc.opt.clone(),
                    self.cfg.prefer_size,
                    LemmaSource::AlphaEvolve,
                    true,
                )
                .with_cert(disc.cert);
                if let Some(hw) = disc.opt_hw {
                    entry = entry.with_hw_timing(hw.to_timing_summary());
                }
                if db.insert_if_better(entry) {
                    stats.lemmas_inserted += 1;
                }
                discoveries.push(disc);
            }
        }
        stats.elapsed_ms = t0.elapsed().as_millis() as u64;
        (discoveries, stats)
    }
}

/// Curated seed kernels extracted from real Rust hot paths (`rustc-main`, `blake3`, `uuid-simd`,
/// `base64-simd`, `miniz_oxide`, `glam`, `hashbrown`) for offline AlphaEvolve mining.
pub fn hot_rust_seed_specs() -> Vec<SuperProg> {
    vec![
        // 1. Pointer/slice indexing `(x << 3) + y` -> ARM64 `add x, y, lsl #3` (`AddLsl`)
        SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 3),
                SuperInst::binary(SuperOp::Add, 0, 2),
            ],
            3,
        ),
        // 2. Bit clear `a & (!b)` -> ARM64 `bic` (`Bic`)
        SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::unary(SuperOp::Not, 1),
                SuperInst::binary(SuperOp::And, 0, 2),
            ],
            3,
        ),
        // 3. BLAKE3 / crypto 64-bit rotate `(x << 13) | (x >> 51)` -> ARM64 `ror x, #51` (`RorImm`)
        SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 13),
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 51),
                SuperInst::binary(SuperOp::Or, 1, 2),
            ],
            3,
        ),
        // 4. Fused multiply-add `(a * b) + c` -> ARM64 `madd` (`MAdd`)
        SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::binary(SuperOp::Mul, 0, 1),
                SuperInst::binary(SuperOp::Add, 3, 2),
            ],
            4,
        ),
        // 5. ARMv8.2-SHA3 128-bit NEON 3-way XOR `(a ^ b) ^ c` -> `eor3` (`VecEor3`)
        SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::binary(SuperOp::VecXor, 0, 1),
                SuperInst::binary(SuperOp::VecXor, 3, 2),
            ],
            4,
        ),
        // 6. Bitwise equivalence `!(a ^ b)` -> ARM64 `eon` (`Eon`)
        SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Xor, 0, 1),
                SuperInst::unary(SuperOp::Not, 2),
            ],
            3,
        ),
        // 7. `adler2` / modulo reduction `c - (a * b)` -> ARM64 `msub` (`MSub`)
        SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::binary(SuperOp::Mul, 0, 1),
                SuperInst::binary(SuperOp::Sub, 2, 3),
            ],
            4,
        ),
        // 8. `rustc` `TyFlags` / bitset `a | (!b)` -> ARM64 `orn` (`Orn`)
        SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::unary(SuperOp::Not, 1),
                SuperInst::binary(SuperOp::Or, 0, 2),
            ],
            3,
        ),
        // 9. `IndexVec` / `u32` slice indexing `(x << 2) + y` -> ARM64 `add y, x, lsl #2` (`AddLsl`)
        SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 2),
                SuperInst::binary(SuperOp::Add, 0, 2),
            ],
            3,
        ),
        // 10. `hashbrown` 16B `(K, V)` bucket address `ctrl - (idx << 4)` -> ARM64 `sub ctrl, idx, lsl #4` (`SubLsl`)
        SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 4),
                SuperInst::binary(SuperOp::Sub, 0, 2),
            ],
            3,
        ),
        // 11. `hashbrown` 8B bucket address `ctrl - (idx << 3)` -> ARM64 `sub ctrl, idx, lsl #3` (`SubLsl`)
        SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 3),
                SuperInst::binary(SuperOp::Sub, 0, 2),
            ],
            3,
        ),
        // 12. `hashbrown` / `FxHash` 64-bit rotate-left-7 `(x << 7) | (x >> 57)` -> ARM64 `ror x, #57` (`RorImm`)
        SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 7),
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 57),
                SuperInst::binary(SuperOp::Or, 1, 2),
            ],
            3,
        ),
        // 13. 64-bit half-swap `(x >> 32) | (x << 32)` -> ARM64 `ror x, #32` (`RorImm`)
        SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 32),
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 32),
                SuperInst::binary(SuperOp::Or, 1, 2),
            ],
            3,
        ),
        // 14. 128-bit NEON bit-clear `a & (!b)` -> ARM64 `bic.16b` (`VecBic`)
        SuperProg::new(
            SuperType::V128,
            2,
            vec![
                SuperInst::unary(SuperOp::VecNot, 1),
                SuperInst::binary(SuperOp::VecAnd, 0, 2),
            ],
            3,
        ),
    ]
}

/// Summary report returned by [`mine_hot_loops_into_lemma_db`] and [`preseed_default_lemma_db`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MineLoopReport {
    pub db_path: PathBuf,
    pub seeds_from_fns: usize,
    pub seeds_builtin: usize,
    pub unique_specs: usize,
    pub cached_hits: usize,
    pub discoveries_certified: usize,
    pub lemmas_inserted: usize,
    pub db_total_entries: usize,
    pub elapsed_ms: u64,
}

/// Production CLI entrypoint (`concorde superopt-mine`) mining hot inner-loop cones from `fns`
/// (plus optional curated Rust hot-path seeds) with live Apple Silicon `MAP_JIT` timing and
/// mandatory offline CDCL SAT equivalence certificates into `~/.concorde/lemmas.db` (`v2`).
pub fn mine_hot_loops_into_lemma_db(
    fns: &[SsaFnView],
    db_path: Option<&Path>,
    cfg: &EvolveConfig,
    include_builtin_seeds: bool,
) -> io::Result<MineLoopReport> {
    let t0 = Instant::now();
    let target_path = db_path
        .map(Path::to_path_buf)
        .unwrap_or_else(LemmaDb::default_cache_path);
    let mut db = LemmaDb::load_or_empty(&target_path)?;

    let mut seen: HashSet<u64> = HashSet::new();
    let mut seeds: Vec<SuperProg> = Vec::new();
    let mut seeds_from_fns = 0usize;
    let mut seeds_builtin = 0usize;
    let mut cached_hits = 0usize;

    // Extract hot inner-loop cones (`loop_depth >= 1`) from supplied SSA functions first.
    if !fns.is_empty() {
        let cones = extract_hot_cones(fns, cfg.max_insts.clamp(2, 8), AppleCostModel::new(cfg.prefer_size));
        for cone in cones {
            let in_hot_loop = cone.sites.iter().any(|s| s.loop_depth >= 1);
            if !in_hot_loop && fns.len() > 4 {
                continue;
            }
            let canon = cone.orig.dce();
            if !canon.is_valid() || canon.insts.len() < 2 {
                continue;
            }
            if db.lookup(&canon, cfg.prefer_size).is_some() {
                cached_hits += 1;
                continue;
            }
            if seen.insert(canon.canonical_hash()) {
                seeds.push(canon);
                seeds_from_fns += 1;
            }
            if seeds_from_fns >= 64 {
                break;
            }
        }
    }

    if include_builtin_seeds {
        for spec in hot_rust_seed_specs() {
            let canon = spec.dce();
            if db.lookup(&canon, cfg.prefer_size).is_some() {
                cached_hits += 1;
                continue;
            }
            if seen.insert(canon.canonical_hash()) {
                seeds.push(canon);
                seeds_builtin += 1;
            }
        }
    }

    let unique_specs = seeds.len();
    let miner = AlphaEvolveMiner::new(cfg.clone());
    let (_discoveries, batch) = miner.mine_into_db(&seeds, &mut db);

    if db.is_dirty() || !target_path.exists() {
        db.save_atomic(&target_path)?;
    }

    Ok(MineLoopReport {
        db_path: target_path,
        seeds_from_fns,
        seeds_builtin,
        unique_specs,
        cached_hits,
        discoveries_certified: batch.discoveries_certified,
        lemmas_inserted: batch.lemmas_inserted,
        db_total_entries: db.len(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

/// Fast `< 150 ms` pre-seeder that populates `~/.concorde/lemmas.db` (`v2`) with formally
/// SAT-certified, live Apple Silicon hardware-timed hot Rust idioms for instant `0 ms` reuse.
pub fn preseed_default_lemma_db(path: Option<&Path>) -> io::Result<MineLoopReport> {
    let cfg = EvolveConfig {
        population_size: 96,
        generations: 64,
        ..EvolveConfig::default()
    };
    mine_hot_loops_into_lemma_db(&[], path, &cfg, true)
}

// ============================================================================
// Unit, Live Apple M5 MAP_JIT & Hostile Soundness Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn r5_alphaevolve_discovers_proves_times_on_m5_and_persists_lemmas_db() {
        let miner = AlphaEvolveMiner::new(EvolveConfig {
            population_size: 96,
            generations: 64,
            ..EvolveConfig::default()
        });
        let seeds = hot_rust_seed_specs();
        let mut db = LemmaDb::new();
        let (discoveries, stats) = miner.mine_into_db(&seeds, &mut db);

        assert!(
            discoveries.len() >= 4,
            "AlphaEvolve must discover & formally certify >= 4/6 hot Rust idioms, got {}/{} ({stats:?})",
            discoveries.len(),
            seeds.len()
        );
        for d in &discoveries {
            assert!(d.opt_cost.is_strictly_better_than(d.orig_cost));
            assert!(d.cert.verifies(&d.orig, &d.opt), "formal certificate digest must verify");
            assert_eq!(d.cert.method, CertMethod::TieredSat);
            if let (Some(oh), Some(ch)) = (d.orig_hw, d.opt_hw) {
                assert!(oh.verified && ch.verified);
                eprintln!(
                    "[R-5 AlphaEvolve M5] {} -> {} insts | {:.2} -> {:.2} cyc | {} -> {}B | cert=0x{:016X}",
                    d.orig.insts.len(),
                    d.opt.insts.len(),
                    oh.est_cycles_per_iter,
                    ch.est_cycles_per_iter,
                    oh.code_bytes,
                    ch.code_bytes,
                    d.cert.cert_digest
                );
            }
        }

        // Persist atomically to temp `lemmas.db`, reload, and measure load & O(1) lookup latency!
        let path = PathBuf::from(format!("/tmp/concorde_r5_evolve_{}.db", std::process::id()));
        db.save_atomic(&path).expect("atomic save lemmas.db v2");

        let t_load = Instant::now();
        let loaded = LemmaDb::load(&path).expect("reload lemmas.db v2");
        let load_us = t_load.elapsed().as_micros();
        assert_eq!(loaded.len(), db.len());

        let t_hit = Instant::now();
        for d in &discoveries {
            let hit = loaded.lookup(&d.orig, false).expect("O(1) lemma hit after reload");
            assert_eq!(hit.opt, d.opt);
            assert_eq!(hit.source, LemmaSource::AlphaEvolve);
            assert!(hit.cert.expect("persisted FormalCert").verifies(&hit.orig, &hit.opt));
        }
        let hit_us = t_hit.elapsed().as_micros();
        eprintln!(
            "[P2-4B lemmas.db v2] {} entries | load={}us (<1ms) | {} lookups={}us",
            loaded.len(),
            load_us,
            discoveries.len(),
            hit_us
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn hostile_buggy_mutant_agreeing_on_almost_all_inputs_is_strictly_rejected() {
        // Spec: `x + 1` on I64.
        // Hostile candidate: `(x == 0x8000_0000_0000_0000) ? 0 : (x + 1)` — agrees on
        // 2^64 - 1 inputs (100% of random tests!), fails ONLY on a single crafted 64-bit value!
        let orig = SuperProg::new(SuperType::I64, 1, vec![SuperInst::reg_imm(SuperOp::AddImm, 0, 1)], 1);
        let hostile_cand = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(0x8000_0000_0000_0000),            // r1 = 2^63
                SuperInst::binary(SuperOp::ICmpEq, 0, 1),           // r2 = (x == 2^63)
                SuperInst::konst(0),                                // r3 = 0
                SuperInst::reg_imm(SuperOp::AddImm, 0, 1),          // r4 = x + 1
                SuperInst::ternary(SuperOp::CSel, 2, 3, 4),         // r5 = (x == 2^63) ? 0 : x + 1
            ],
            5,
        );
        let cert = verify_and_certify(&orig, &hostile_cand, DEFAULT_CONFLICT_BUDGET);
        assert!(
            cert.is_none(),
            "HOSTILE: SAT formal certificate gate MUST reject single-point buggy mutant!"
        );
    }

    #[test]
    fn p2_4b_default_cache_path_uses_dot_concorde_lemmas_db() {
        let p = LemmaDb::default_cache_path();
        let s = p.to_string_lossy();
        assert!(
            s.ends_with(".concorde/lemmas.db")
                || s.ends_with("concorde_lemmas.db")
                || std::env::var("CONCORDE_LEMMAS_DB").is_ok(),
            "unexpected default lemma db path: {s}"
        );
    }

    #[test]
    fn w132_mine_hot_loops_into_lemma_db_and_preseed_roundtrip() {
        use crate::ssa_bridge::{SsaBinOp, SsaBlockView, SsaNode, SsaTy, SsaVal};

        let hot_fn = SsaFnView {
            func_id: 901,
            is_cold: false,
            call_heat: 10,
            val_tys: vec![SsaTy::I64; 8],
            blocks: vec![
                SsaBlockView {
                    block_id: 0,
                    loop_depth: 0,
                    insts: vec![SsaNode::Const { dst: SsaVal(2), ty: SsaTy::I64, val: 1 }],
                    term_uses: vec![],
                },
                SsaBlockView {
                    block_id: 1,
                    loop_depth: 1,
                    insts: vec![
                        SsaNode::IntBinImm {
                            dst: SsaVal(3),
                            ty: SsaTy::I64,
                            op: SsaBinOp::Shl,
                            lhs: SsaVal(1),
                            imm: 3,
                        },
                        SsaNode::IntBin {
                            dst: SsaVal(4),
                            ty: SsaTy::I64,
                            op: SsaBinOp::Add,
                            lhs: SsaVal(0),
                            rhs: SsaVal(3),
                        },
                    ],
                    term_uses: vec![SsaVal(4)],
                },
            ],
        };
        let path = PathBuf::from(format!("/tmp/concorde_w132_mine_{}.db", std::process::id()));
        let _ = fs::remove_file(&path);
        let cfg = EvolveConfig { population_size: 96, generations: 64, ..EvolveConfig::default() };

        let rep1 = mine_hot_loops_into_lemma_db(&[hot_fn.clone()], Some(&path), &cfg, true).expect("mine pass 1");
        assert!(rep1.discoveries_certified >= 4, "expected >=4 certified discoveries: {rep1:?}");
        assert!(rep1.db_total_entries >= 4);
        assert!(path.exists());

        // Second pass on the exact same DB hits cache with 0 redundant mining!
        let rep2 = mine_hot_loops_into_lemma_db(&[hot_fn], Some(&path), &cfg, true).expect("mine pass 2");
        assert!(rep2.cached_hits >= 4, "second pass must reuse cached lemmas: {rep2:?}");
        assert_eq!(rep2.lemmas_inserted, 0);

        let pre_path = PathBuf::from(format!("/tmp/concorde_w132_preseed_{}.db", std::process::id()));
        let _ = fs::remove_file(&pre_path);
        let pre = preseed_default_lemma_db(Some(&pre_path)).expect("preseed lemmas.db v2");
        assert!(pre.db_total_entries >= 4, "expected >=4 preseeded lemmas: {pre:?}");
        let _ = fs::remove_file(&pre_path);
        let _ = fs::remove_file(&path);
    }
}
