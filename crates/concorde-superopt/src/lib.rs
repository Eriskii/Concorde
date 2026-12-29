//! Concorde CPU + Metal GPU program-search superoptimizer with a mathematically airtight bit-blasted AIG + CDCL
//! SAT/CEGIS equivalence prover.
//!
//! # Guarantees
//! - **Zero unproven rewrites**: every accepted rewrite is formally proven `UNSAT(orig(x) != cand(x))` across all
//!   `2^(width * n_inputs)` inputs (exhaustive for small 8/16-bit domains, bit-blasted AIG + 1-UIP CDCL SAT for
//!   32/64-bit domains). `ProveResult::Unknown` is ALWAYS rejected.
//! - **Deterministic**: fixed PRNG seed, deterministic candidate enumeration order, deterministic GPU match sorting.
//! - **Rule-0 GPU safety**: Metal GPU evaluation honors `CONCORDE_UNITS=no-gpu` and `CONCORDE_GPU_MAX_MS` with a
//!   100% bit-exact CPU fallback.

pub mod bench_oracle;
pub mod bound;
pub mod egraph;
pub mod epath;
pub mod evolve_mine;
pub mod exotic_isa;
pub mod gpu_eval;
pub mod gpu_run;
pub mod isa;
pub mod lemma_db;
pub mod mcts;
pub mod obs_equiv;
pub mod prover;
pub mod search;
pub mod slice;
pub mod ssa_bridge;
pub mod stoke_pt;
pub mod synth;

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use concorde_codegen::ir::{ModuleBuf, Op};
use concorde_codegen::opcodes::*;

pub use evolve_mine::{
    EvolveConfig, MineLoopReport, MinedDiscovery, mine_hot_loops_into_lemma_db, preseed_default_lemma_db,
};
pub use gpu_eval::{Evaluator, GpuScore, SharedEvaluator};
pub use isa::SuperArch;
pub use prover::{DEFAULT_CONFLICT_BUDGET, ProveResult, prove_equiv};
pub use slice::{Cost, Inst, Program, Spec, Width, Window, extract_windows, program_cost, spec_fingerprint};
pub use ssa_bridge::{
    BudgetSpec, ConcretePortfolioEngines, PortfolioCfg, PortfolioRunner, PortfolioStats, SsaBlockView, SsaConePatch,
    SsaFnView, SsaNode, parse_budget_spec, run_portfolio_live, run_portfolio_live_with_engines,
};

/// Configuration for [`superopt_module`] and [`superopt_spec`].
#[derive(Clone, Debug)]
pub struct SuperoptCfg {
    /// Total wall-clock budget in milliseconds across the entire module (`0` = no-op).
    pub budget_ms: u64,
    /// Per-window wall-clock search budget cap in milliseconds.
    pub per_window_ms: u64,
    /// Maximum number of IR ops in an extracted straight-line window (clamped to `2..=12`).
    pub max_window_ops: usize,
    /// Enable STOKE-style MCMC stochastic search on `4..=8`-instruction windows (`-O4` / `-Omax`).
    pub enable_mcmc: bool,
    /// Deterministic PRNG seed for adversarial vector generation and MCMC search.
    pub seed: u64,
    /// Optimize primarily for code size (ARM64 instruction words) instead of latency (cycles).
    pub prefer_size: bool,
    /// Allow lowering ARM64-native proven sequences (e.g. `bic`/`orn`/`eon`/`ror`/`madd`/`csel`/`csneg`/`ubfx`)
    /// through `OP_RAW_A64` (`ModuleBuf::raw_a64`). Set `false` for non-ARM64 targets.
    pub allow_raw_a64: bool,
    /// Use Metal GPU batch evaluation when available (falls back to bit-exact CPU under `CONCORDE_UNITS=no-gpu`).
    pub use_gpu: bool,
    /// CDCL SAT conflict budget per equivalence query.
    pub sat_conflict_budget: u32,
}

impl Default for SuperoptCfg {
    fn default() -> Self {
        Self {
            budget_ms: 500,
            per_window_ms: 50,
            max_window_ops: 8,
            enable_mcmc: false,
            seed: 0xC0C0_DE57_2026_0001,
            prefer_size: false,
            allow_raw_a64: cfg!(target_arch = "aarch64"),
            use_gpu: true,
            sat_conflict_budget: DEFAULT_CONFLICT_BUDGET,
        }
    }
}

impl SuperoptCfg {
    /// Preset for `-O3` / standard budget-bounded superoptimization.
    pub fn o3(budget_ms: u64) -> Self {
        Self { budget_ms, per_window_ms: budget_ms.clamp(10, 40), enable_mcmc: false, ..Self::default() }
    }

    /// Preset for `-O4` / `-Omax` deep search (enables STOKE-style MCMC on 4..=8-op windows).
    pub fn omax(budget_ms: u64) -> Self {
        Self {
            budget_ms,
            per_window_ms: budget_ms.clamp(25, 150),
            max_window_ops: 12,
            enable_mcmc: true,
            ..Self::default()
        }
    }
}

/// Telemetry counters returned by [`superopt_module`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SuperoptStats {
    pub windows_scanned: usize,
    /// Distinct canonical window DAGs deduplicated across the module.
    pub unique_dags: usize,
    /// Repeated window sites resolved via canonical DAG dedup cache without re-searching.
    pub cache_hits: usize,
    pub candidates_tested: u64,
    pub gpu_batches: usize,
    pub prover_calls: usize,
    pub prover_proven: usize,
    pub counterexamples_found: usize,
    pub prover_unknown: usize,
    pub rewrites_applied: usize,
    pub raw_a64_rewrites: usize,
    pub ops_saved: usize,
    pub elapsed_ms: u64,
}

impl SuperoptStats {
    fn add_search(&mut self, o: &SuperoptStats) {
        self.candidates_tested += o.candidates_tested;
        self.gpu_batches += o.gpu_batches;
        self.prover_calls += o.prover_calls;
        self.prover_proven += o.prover_proven;
        self.counterexamples_found += o.counterexamples_found;
        self.prover_unknown += o.prover_unknown;
    }
}

/// Superoptimizes a single standalone [`Spec`], returning a strictly cheaper, formally SAT-proven equivalent
/// [`Program`] if one is discovered within `cfg.per_window_ms`.
pub fn superopt_spec(
    spec: &Spec,
    cfg: &SuperoptCfg,
    eval: &mut Evaluator,
    stats: &mut SuperoptStats,
) -> Option<Program> {
    search::search_spec(spec, cfg, eval, stats)
}

/// Runs the budget-bounded CPU + Metal GPU superoptimizer over all pure straight-line scalar windows in `m`:
/// 1. Extracts all sound windows (pre-Pass-F and post-peephole safe).
/// 2. Deduplicates canonical DAGs across the entire module and prioritizes the hottest repeated DAGs first
///    (proving once, applying to every matching site in microseconds!).
/// 3. Searches unique DAGs in parallel across `concorde_cpu::shared_pool()` (or on Metal GPU for small unique
///    counts) with deterministic per-DAG seeds and strict wall-clock budget.
/// 4. Applies ONLY formally SAT-proven strictly cheaper rewrites in deterministic ascending window order
///    (padding freed slots with `OP_NOP` so block offsets and branch targets never shift).
pub fn superopt_module(m: &mut ModuleBuf, cfg: SuperoptCfg) -> SuperoptStats {
    let t0 = Instant::now();
    let mut stats = SuperoptStats::default();
    if cfg.budget_ms == 0 || m.n_ops < 2 {
        return stats;
    }

    let deadline = t0 + Duration::from_millis(cfg.budget_ms);
    let windows = extract_windows(m, cfg.max_window_ops);
    if windows.is_empty() {
        stats.elapsed_ms = t0.elapsed().as_millis() as u64;
        return stats;
    }
    stats.windows_scanned = windows.len();

    // Deduplicate canonical window DAGs across the entire `ModuleBuf` BEFORE searching.
    struct DagGroup {
        spec: Spec,
        sites: Vec<usize>,
    }
    let mut dag_map: HashMap<Spec, usize> = HashMap::new();
    let mut dags: Vec<DagGroup> = Vec::new();
    for (wi, win) in windows.iter().enumerate() {
        if let Some(&di) = dag_map.get(&win.spec) {
            dags[di].sites.push(wi);
        } else {
            let di = dags.len();
            dag_map.insert(win.spec.clone(), di);
            dags.push(DagGroup { spec: win.spec.clone(), sites: vec![wi] });
        }
    }
    // Prioritize hottest repeated DAGs first (tie-break deterministically by first window index).
    dags.sort_by(|a, b| b.sites.len().cmp(&a.sites.len()).then_with(|| a.sites[0].cmp(&b.sites[0])));

    stats.unique_dags = dags.len();
    stats.cache_hits = windows.len().saturating_sub(dags.len());

    let n_dags = dags.len();
    let results: Vec<Mutex<Option<(Option<Program>, SuperoptStats)>>> =
        (0..n_dags).map(|_| Mutex::new(None)).collect();

    if n_dags <= 2 {
        // Small unique DAG count: run directly with Metal GPU evaluator if enabled.
        let mut eval = Evaluator::new(cfg.use_gpu);
        // (The time until it has the GPU is not part of the budget.)
        let start = Instant::now();
        let deadline = if eval.has_gpu() { deadline + start.elapsed() } else { deadline };
        for (di, dag) in dags.iter().enumerate() {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let rem_ms = deadline.saturating_duration_since(now).as_millis() as u64;
            let mut dag_cfg = cfg.clone();
            dag_cfg.per_window_ms = dag_cfg.per_window_ms.min(rem_ms.max(1));
            dag_cfg.seed = cfg.seed ^ spec_fingerprint(&dag.spec);
            let mut local_stats = SuperoptStats::default();
            let best = search::search_spec(&dag.spec, &dag_cfg, &mut eval, &mut local_stats);
            *results[di].lock().unwrap() = Some((best, local_stats));
        }
    } else {
        // Fan out unique DAG searches across `concorde_cpu::shared_pool()` in parallel (deterministic per-DAG seed)
        // with shared `AtomicBool` early-stop so giant 350k-function modules strictly honor `cfg.budget_ms`.
        let expired = AtomicBool::new(false);
        concorde_cpu::shared_pool().for_each_claimed(n_dags, 2, |di| {
            if expired.load(Ordering::Relaxed) {
                return;
            }
            let now = Instant::now();
            if now >= deadline {
                expired.store(true, Ordering::Relaxed);
                return;
            }
            let rem_ms = deadline.saturating_duration_since(now).as_millis() as u64;
            let dag = &dags[di];
            let mut dag_cfg = cfg.clone();
            dag_cfg.per_window_ms = dag_cfg.per_window_ms.min(rem_ms.max(1));
            dag_cfg.seed = cfg.seed ^ spec_fingerprint(&dag.spec);
            let mut eval = Evaluator::new(false);
            let mut local_stats = SuperoptStats::default();
            let best = search::search_spec(&dag.spec, &dag_cfg, &mut eval, &mut local_stats);
            *results[di].lock().unwrap() = Some((best, local_stats));
        });
    }

    // Map proven rewrites back to every window site and aggregate search stats deterministically.
    let mut win_rewrite: Vec<Option<Program>> = vec![None; windows.len()];
    for (di, slot) in results.into_iter().enumerate() {
        if let Some((best, local_stats)) = slot.into_inner().unwrap() {
            stats.add_search(&local_stats);
            if let Some(prog) = best {
                for &wi in &dags[di].sites {
                    win_rewrite[wi] = Some(prog.clone());
                }
            }
        }
    }

    // Apply all proven rewrites in deterministic ascending window order.
    let mut modified_funcs: Vec<u32> = Vec::new();
    for (win, best_opt) in windows.iter().zip(win_rewrite.into_iter()) {
        let Some(best) = best_opt else {
            continue;
        };
        let win_len = win.op_end - win.op_start;
        // Prefer standard portable IR lowering whenever it fits in fewer ops than the original window.
        let ir_repl = lower_program_to_ir(&best, win);
        if let Some(repl) = ir_repl
            && repl.len() < win_len
        {
            apply_ir_rewrite(m, win, &repl);
            stats.rewrites_applied += 1;
            stats.ops_saved += win_len - repl.len();
            modified_funcs.push(win.func_first_op);
            continue;
        }

        // Otherwise, if ARM64 raw emission is enabled and `best` is strictly cheaper (e.g. `bic`/`orn`/`eon`/
        // `ror`/`madd`/`msub`/`csel`/`csneg`/`ubfx`/`sbfx`), emit a single `OP_RAW_A64` op!
        if cfg.allow_raw_a64
            && let Some(words) = slice::encode_raw_a64(&best, &win.in_slots, win.out_slot)
        {
            let (start, count) = m.add_raw_a64(&words);
            let raw_op = Op { code: OP_RAW_A64, ty: TY_I8, flags: 0, d: 0, a: start, b: count };
            m.bound_words += count as u64;
            apply_ir_rewrite(m, win, &[raw_op]);
            stats.rewrites_applied += 1;
            stats.raw_a64_rewrites += 1;
            stats.ops_saved += win_len.saturating_sub(1);
            modified_funcs.push(win.func_first_op);
        }
    }

    if !modified_funcs.is_empty() {
        m.strip_plan = None;
        if let Some(measured) = m.measured.as_mut() {
            modified_funcs.sort_unstable();
            modified_funcs.dedup();
            for first in modified_funcs {
                measured.forget(first);
            }
        }
    }

    stats.elapsed_ms = t0.elapsed().as_millis() as u64;
    stats
}

fn apply_ir_rewrite(m: &mut ModuleBuf, win: &Window, repl: &[Op]) {
    debug_assert!(repl.len() <= win.op_end - win.op_start);
    let ops = m.ops.as_mut_slice();
    for (i, &op) in repl.iter().enumerate() {
        ops[win.op_start + i] = op;
    }
    let nop = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
    for slot in &mut ops[win.op_start + repl.len()..win.op_end] {
        *slot = nop;
    }
}

/// Lowers a SAT-proven micro-`Program` back into standard `concorde-codegen` IR ops using `win.in_slots`,
/// `win.scratch_slots`, and `win.out_slot`. Returns `None` if any instruction requires an ARM64-only opcode (which
/// can then be lowered via `OP_RAW_A64` when enabled) or needs more temp slots than available.
fn lower_program_to_ir(prog: &Program, win: &Window) -> Option<Vec<Op>> {
    let ty = win.ty;
    let n_in = prog.n_inputs as usize;
    if prog.insts.is_empty() {
        let src_slot = *win.in_slots.get(prog.out_reg as usize)?;
        if src_slot == win.out_slot {
            return Some(Vec::new());
        }
        return Some(vec![Op { code: OP_COPY, ty, flags: 0, d: win.out_slot, a: src_slot, b: 0 }]);
    }

    // Assign frame slots to every virtual register `0..n_in + prog.insts.len()`.
    let mut reg_slot: Vec<u32> = Vec::with_capacity(n_in + prog.insts.len());
    reg_slot.extend_from_slice(&win.in_slots);
    let mut scratch_idx = 0usize;
    let last_idx = prog.insts.len() - 1;
    for i in 0..prog.insts.len() {
        let reg = (n_in + i) as u8;
        if i == last_idx && reg == prog.out_reg {
            reg_slot.push(win.out_slot);
        } else {
            let s = *win.scratch_slots.get(scratch_idx)?;
            scratch_idx += 1;
            reg_slot.push(s);
        }
    }
    if prog.out_reg != (n_in + last_idx) as u8 {
        return None;
    }

    let mut out = Vec::with_capacity(prog.insts.len());
    for (i, inst) in prog.insts.iter().enumerate() {
        let d = reg_slot[n_in + i];
        let a_slot = || *reg_slot.get(inst.a as usize).unwrap_or(&0);
        let b_slot = || *reg_slot.get(inst.b as usize).unwrap_or(&0);
        let ir = match inst.op {
            slice::op::CONST => {
                let v = prog.width.trunc(inst.imm);
                Op { code: OP_CONST, ty, flags: 0, d, a: v as u32, b: (v >> 32) as u32 }
            }
            slice::op::COPY => Op { code: OP_COPY, ty, flags: 0, d, a: a_slot(), b: 0 },
            slice::op::ADD => Op { code: OP_ADD, ty, flags: 0, d, a: a_slot(), b: b_slot() },
            slice::op::SUB => Op { code: OP_SUB, ty, flags: 0, d, a: a_slot(), b: b_slot() },
            slice::op::MUL => Op { code: OP_MUL, ty, flags: 0, d, a: a_slot(), b: b_slot() },
            slice::op::AND => Op { code: OP_AND, ty, flags: 0, d, a: a_slot(), b: b_slot() },
            slice::op::OR => Op { code: OP_OR, ty, flags: 0, d, a: a_slot(), b: b_slot() },
            slice::op::XOR => Op { code: OP_XOR, ty, flags: 0, d, a: a_slot(), b: b_slot() },
            slice::op::LSL => Op { code: OP_SHL, ty, flags: 0, d, a: a_slot(), b: b_slot() },
            slice::op::LSR => Op { code: OP_LSHR, ty, flags: 0, d, a: a_slot(), b: b_slot() },
            slice::op::ASR => Op { code: OP_ASHR, ty, flags: 0, d, a: a_slot(), b: b_slot() },
            slice::op::NEG => Op { code: OP_NEG, ty, flags: 0, d, a: a_slot(), b: 0 },
            slice::op::MVN => Op { code: OP_NOT, ty, flags: 0, d, a: a_slot(), b: 0 },
            slice::op::CLZ if matches!(prog.width, Width::W32 | Width::W64) => {
                Op { code: OP_BITOP, ty, flags: 0, d, a: a_slot(), b: 0 }
            }
            slice::op::RBIT if matches!(prog.width, Width::W32 | Width::W64) => {
                Op { code: OP_BITOP, ty, flags: 1, d, a: a_slot(), b: 0 }
            }
            slice::op::REV if matches!(prog.width, Width::W16 | Width::W32 | Width::W64) => {
                Op { code: OP_BITOP, ty, flags: 2, d, a: a_slot(), b: 0 }
            }
            slice::op::ROR if matches!(prog.width, Width::W32 | Width::W64) => {
                Op { code: OP_BITOP, ty, flags: 3, d, a: a_slot(), b: b_slot() }
            }
            slice::op::ADD_IMM if prog.width.trunc(inst.imm) < 4096 => {
                Op { code: OP_ADDI, ty, flags: 0, d, a: a_slot(), b: inst.imm as u32 }
            }
            slice::op::SUB_IMM if prog.width.trunc(inst.imm) < 4096 => {
                Op { code: OP_SUBI, ty, flags: 0, d, a: a_slot(), b: inst.imm as u32 }
            }
            slice::op::AND_IMM if prog.width.trunc(inst.imm) < 65536 => {
                Op { code: OP_ANDI, ty, flags: 0, d, a: a_slot(), b: inst.imm as u32 }
            }
            slice::op::OR_IMM if prog.width.trunc(inst.imm) < 65536 => {
                Op { code: OP_ORI, ty, flags: 0, d, a: a_slot(), b: inst.imm as u32 }
            }
            slice::op::XOR_IMM if prog.width.trunc(inst.imm) < 65536 => {
                Op { code: OP_XORI, ty, flags: 0, d, a: a_slot(), b: inst.imm as u32 }
            }
            slice::op::LSL_IMM => {
                let s = (inst.imm as u32) & prog.width.shift_mask();
                Op { code: OP_SHLI, ty, flags: 0, d, a: a_slot(), b: s }
            }
            slice::op::LSR_IMM => {
                let s = (inst.imm as u32) & prog.width.shift_mask();
                Op { code: OP_LSHRI, ty, flags: 0, d, a: a_slot(), b: s }
            }
            slice::op::ASR_IMM => {
                let s = (inst.imm as u32) & prog.width.shift_mask();
                Op { code: OP_ASHRI, ty, flags: 0, d, a: a_slot(), b: s }
            }
            _ => return None,
        };
        out.push(ir);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_eval::{eval_batch_cpu, pack_candidate};
    use crate::search::TestBank;
    use crate::slice::{eval_program, op};
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_gpu::MetalContext;

    fn test_cfg() -> SuperoptCfg {
        SuperoptCfg {
            budget_ms: 2_000,
            per_window_ms: 500,
            max_window_ops: 12,
            enable_mcmc: false,
            seed: 42,
            prefer_size: false,
            allow_raw_a64: true,
            use_gpu: true,
            sat_conflict_budget: 50_000,
        }
    }

    fn run_gem(spec: Spec) -> (Program, SuperoptStats) {
        let cfg = test_cfg();
        let mut eval = Evaluator::new(cfg.use_gpu);
        let mut stats = SuperoptStats::default();
        let best = superopt_spec(&spec, &cfg, &mut eval, &mut stats)
            .expect("superoptimizer must discover & SAT-prove a cheaper equivalent program");
        // Independently re-prove equivalence with the SAT prover!
        assert_eq!(
            prove_equiv(&spec, &best, DEFAULT_CONFLICT_BUDGET),
            ProveResult::Proven,
            "returned rewrite MUST be formally SAT-proven"
        );
        assert!(
            program_cost(&best).is_better_than(program_cost(&spec), cfg.prefer_size),
            "returned rewrite must be strictly cheaper: best={:?} vs spec={:?}",
            program_cost(&best),
            program_cost(&spec)
        );
        (best, stats)
    }

    #[test]
    fn discover_and_prove_branchless_abs_32_and_64() {
        for w in [Width::W32, Width::W64] {
            let shift = (w.bits() - 1) as u64;
            // Classic 3-op branchless abs: `m = x >> (w-1); (x ^ m) - m` (cost = 3 cycles, 3 words).
            let spec = Program {
                width: w,
                n_inputs: 1,
                insts: vec![
                    Inst::reg_imm(op::ASR_IMM, 0, shift), // r1 = x >> (w - 1)
                    Inst::binary(op::XOR, 0, 1),          // r2 = x ^ r1
                    Inst::binary(op::SUB, 2, 1),          // r3 = r2 - r1
                ],
                out_reg: 3,
            };
            let (best, stats) = run_gem(spec);
            assert!(best.insts.len() <= 2, "expected 2-op ARM64 cmp+csneg abs, got {:?}", best.insts);
            assert!(stats.prover_proven >= 1);
            // Check concrete edge values including 0, -1, INT_MIN, INT_MAX.
            for x in [0u64, 1, w.mask(), w.sign_bit(), w.sign_bit() - 1, 0x1234_5678] {
                let got = eval_program(&best, &[x, 0, 0, 0]);
                let want = w.sext_i64(x).wrapping_abs() as u64 & w.mask();
                assert_eq!(got, want, "abs mismatch for x={x:#x} at {w:?}");
            }
        }
    }

    #[test]
    fn discover_and_prove_branchless_min_and_max() {
        // Branchless signed min via mask hack: `b ^ ((a ^ b) & -((a < b) as i32))` (5 ops) -> 2 ops (`cmp_slt + csel`)!
        let min_spec = Program {
            width: Width::W32,
            n_inputs: 2,
            insts: vec![
                Inst::binary(op::CMP_SLT, 0, 1), // r2 = (a < b) ? 1 : 0
                Inst::unary(op::NEG, 2),         // r3 = -r2 (0 or -1)
                Inst::binary(op::XOR, 0, 1),     // r4 = a ^ b
                Inst::binary(op::AND, 4, 3),     // r5 = (a ^ b) & mask
                Inst::binary(op::XOR, 1, 5),     // r6 = b ^ r5
            ],
            out_reg: 6,
        };
        let (best_min, _) = run_gem(min_spec);
        assert_eq!(best_min.insts.len(), 2, "expected 2-op cmp+csel min, got {:?}", best_min.insts);

        // Branchless signed max: `a ^ ((a ^ b) & -((a < b) as i32))` (5 ops) -> 2 ops!
        let max_spec = Program {
            width: Width::W32,
            n_inputs: 2,
            insts: vec![
                Inst::binary(op::CMP_SLT, 0, 1),
                Inst::unary(op::NEG, 2),
                Inst::binary(op::XOR, 0, 1),
                Inst::binary(op::AND, 4, 3),
                Inst::binary(op::XOR, 0, 5),
            ],
            out_reg: 6,
        };
        let (best_max, _) = run_gem(max_spec);
        assert_eq!(best_max.insts.len(), 2, "expected 2-op cmp+csel max, got {:?}", best_max.insts);
    }

    #[test]
    fn discover_and_prove_rotate_32_and_64() {
        // `(x << 7) | (x >> 25)` -> 1-op `ror(x, 25)` at 32-bit!
        let rot32 = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![
                Inst::reg_imm(op::LSL_IMM, 0, 7),
                Inst::reg_imm(op::LSR_IMM, 0, 25),
                Inst::binary(op::OR, 1, 2),
            ],
            out_reg: 3,
        };
        let (best32, _) = run_gem(rot32);
        assert_eq!(best32.insts.len(), 1);
        assert_eq!(best32.insts[0].op, op::ROR_IMM);
        assert_eq!(best32.insts[0].imm, 25);

        // `(x << 13) | (x >> 51)` -> 1-op `ror(x, 51)` at 64-bit!
        let rot64 = Program {
            width: Width::W64,
            n_inputs: 1,
            insts: vec![
                Inst::reg_imm(op::LSL_IMM, 0, 13),
                Inst::reg_imm(op::LSR_IMM, 0, 51),
                Inst::binary(op::OR, 1, 2),
            ],
            out_reg: 3,
        };
        let (best64, _) = run_gem(rot64);
        assert_eq!(best64.insts.len(), 1);
        assert_eq!(best64.insts[0].op, op::ROR_IMM);
        assert_eq!(best64.insts[0].imm, 51);
    }

    #[test]
    fn discover_and_prove_bic_orn_eon_and_demorgan() {
        // `a & !b` -> 1-op `BIC(a, b)`
        let bic = Program {
            width: Width::W64,
            n_inputs: 2,
            insts: vec![Inst::unary(op::MVN, 1), Inst::binary(op::AND, 0, 2)],
            out_reg: 3,
        };
        let (b, _) = run_gem(bic);
        assert_eq!(b.insts, vec![Inst::binary(op::BIC, 0, 1)]);

        // `a | !b` -> 1-op `ORN(a, b)`
        let orn = Program {
            width: Width::W64,
            n_inputs: 2,
            insts: vec![Inst::unary(op::MVN, 1), Inst::binary(op::OR, 0, 2)],
            out_reg: 3,
        };
        let (o, _) = run_gem(orn);
        assert_eq!(o.insts, vec![Inst::binary(op::ORN, 0, 1)]);

        // `a ^ !b` -> 1-op `EON(a, b)`
        let eon = Program {
            width: Width::W64,
            n_inputs: 2,
            insts: vec![Inst::unary(op::MVN, 1), Inst::binary(op::XOR, 0, 2)],
            out_reg: 3,
        };
        let (e, _) = run_gem(eon);
        assert_eq!(e.insts.len(), 1);
        assert_eq!(e.insts[0].op, op::EON);

        // De Morgan: `!(!a & !b)` -> 1-op `OR(a, b)`
        let demorgan = Program {
            width: Width::W64,
            n_inputs: 2,
            insts: vec![
                Inst::unary(op::MVN, 0),
                Inst::unary(op::MVN, 1),
                Inst::binary(op::AND, 2, 3),
                Inst::unary(op::MVN, 4),
            ],
            out_reg: 5,
        };
        let (dm, _) = run_gem(demorgan);
        assert_eq!(dm.insts, vec![Inst::binary(op::OR, 0, 1)]);
    }

    #[test]
    fn discover_and_prove_madd_msub_mask_shift_and_const_fold() {
        // `a * b + c` -> 1-op `MADD(a, b, c)` (cuts 4 cycles / 2 words -> 3 cycles / 1 word)
        let madd = Program {
            width: Width::W64,
            n_inputs: 3,
            insts: vec![Inst::binary(op::MUL, 0, 1), Inst::binary(op::ADD, 3, 2)],
            out_reg: 4,
        };
        let (m, _) = run_gem(madd);
        assert_eq!(m.insts, vec![Inst::ternary(op::MADD, 0, 1, 2)]);

        // `c - a * b` -> 1-op `MSUB(a, b, c)`
        let msub = Program {
            width: Width::W64,
            n_inputs: 3,
            insts: vec![Inst::binary(op::MUL, 0, 1), Inst::binary(op::SUB, 2, 3)],
            out_reg: 4,
        };
        let (ms, _) = run_gem(msub);
        assert_eq!(ms.insts, vec![Inst::ternary(op::MSUB, 0, 1, 2)]);

        // Redundant mask fusion: `(x & 0xff) & 0x0f` -> 1-op `x & 0x0f` (or `ubfx(x, 0, 4)`)
        let mask_fuse = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::reg_imm(op::AND_IMM, 0, 0xFF), Inst::reg_imm(op::AND_IMM, 1, 0x0F)],
            out_reg: 2,
        };
        let (mf, _) = run_gem(mask_fuse);
        assert_eq!(mf.insts.len(), 1);

        // Shift fusion: `(x << 3) << 2` -> 1-op `x << 5`
        let shift_fuse = Program {
            width: Width::W64,
            n_inputs: 1,
            insts: vec![Inst::reg_imm(op::LSL_IMM, 0, 3), Inst::reg_imm(op::LSL_IMM, 1, 2)],
            out_reg: 2,
        };
        let (sf, _) = run_gem(shift_fuse);
        assert_eq!(sf.insts, vec![Inst::reg_imm(op::LSL_IMM, 0, 5)]);

        // Bitfield extraction fusion: `(x >> 8) & 0xff` -> 1-op `UBFX(x, 8, 8)`!
        let bf = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::reg_imm(op::LSR_IMM, 0, 8), Inst::reg_imm(op::AND_IMM, 1, 0xFF)],
            out_reg: 2,
        };
        let (ub, _) = run_gem(bf);
        assert_eq!(ub.insts, vec![Inst::bitfield(op::UBFX, 0, 8, 8)]);

        // Identity cancellation: `(x ^ y) ^ y` -> 0-op `out_reg = 0`!
        let xor_cancel = Program {
            width: Width::W64,
            n_inputs: 2,
            insts: vec![Inst::binary(op::XOR, 0, 1), Inst::binary(op::XOR, 2, 1)],
            out_reg: 3,
        };
        let (xc, _) = run_gem(xor_cancel);
        assert!(xc.insts.is_empty() && xc.out_reg == 0);

        // Constant fold chain: `(5 + 7) * 3` -> `Const(36)`!
        let cfold = Program {
            width: Width::W64,
            n_inputs: 1,
            insts: vec![
                Inst::konst(5),
                Inst::konst(7),
                Inst::binary(op::ADD, 1, 2),
                Inst::konst(3),
                Inst::binary(op::MUL, 3, 4),
            ],
            out_reg: 5,
        };
        let (cf, _) = run_gem(cfold);
        assert_eq!(cf.insts, vec![Inst::konst(36)]);
    }

    #[test]
    fn sat_prover_catches_single_input_needle_bugs_and_overflow_edge_cases() {
        // 1. Needle-in-a-haystack 32-bit bug: disagrees on ONLY 1 of 2^32 inputs (`x = 0xDEAD_BEEF`)!
        let orig32 = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::konst(0xDEAD_BEEF), Inst::binary(op::CMP_NE, 0, 1)],
            out_reg: 2,
        };
        let buggy32 = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::konst(1)],
            out_reg: 1,
        };
        assert_eq!(
            prove_equiv(&orig32, &buggy32, DEFAULT_CONFLICT_BUDGET),
            ProveResult::Counterexample([0xDEAD_BEEF, 0, 0, 0])
        );

        // 2. Needle-in-a-haystack 64-bit bug: disagrees on ONLY 1 of 2^64 inputs (`x = 0xCAFE_BABE_1234_5678`)!
        let secret = 0xCAFE_BABE_1234_5678u64;
        let orig64 = Program {
            width: Width::W64,
            n_inputs: 1,
            insts: vec![Inst::konst(secret), Inst::binary(op::CMP_EQ, 0, 1)],
            out_reg: 2,
        };
        let buggy64 = Program {
            width: Width::W64,
            n_inputs: 1,
            insts: vec![Inst::konst(0)],
            out_reg: 1,
        };
        assert_eq!(
            prove_equiv(&orig64, &buggy64, DEFAULT_CONFLICT_BUDGET),
            ProveResult::Counterexample([secret, 0, 0, 0])
        );

        // 3. Signed overflow trap: `(x < x + 1)` vs `1` fails ONLY at `i32::MAX` (`0x7FFF_FFFF`)!
        let ovf_orig = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::reg_imm(op::ADD_IMM, 0, 1), Inst::binary(op::CMP_SLT, 0, 1)],
            out_reg: 2,
        };
        assert_eq!(
            prove_equiv(&ovf_orig, &buggy32, DEFAULT_CONFLICT_BUDGET),
            ProveResult::Counterexample([0x7FFF_FFFF, 0, 0, 0])
        );

        // 4. CEGIS must NEVER rewrite `orig32` (`x != 0xDEAD_BEEF`) to `Const(1)` even though all 64 initial
        //    test vectors evaluate to `1`! The SAT prover MUST catch `0xDEAD_BEEF` and feed it back as a cex!
        let cfg = test_cfg();
        let mut eval = Evaluator::new(false);
        let mut stats = SuperoptStats::default();
        let res = superopt_spec(&orig32, &cfg, &mut eval, &mut stats);
        assert!(stats.counterexamples_found >= 1, "CEGIS must catch the 0xDEAD_BEEF counterexample!");
        if let Some(ref p) = res {
            // If anything was returned (e.g. a genuine 1-op rewrite), it must STILL evaluate to 0 at 0xDEAD_BEEF!
            assert_eq!(eval_program(p, &[0xDEAD_BEEF, 0, 0, 0]), 0);
            assert_eq!(prove_equiv(&orig32, p, DEFAULT_CONFLICT_BUDGET), ProveResult::Proven);
        }
    }

    #[test]
    fn exhaustive_8bit_and_16bit_prover_exactness() {
        // 8-bit: `(x & 0xF0) | (x & 0x0F) == x`
        let orig8 = Program {
            width: Width::W8,
            n_inputs: 1,
            insts: vec![
                Inst::reg_imm(op::AND_IMM, 0, 0xF0),
                Inst::reg_imm(op::AND_IMM, 0, 0x0F),
                Inst::binary(op::OR, 1, 2),
            ],
            out_reg: 3,
        };
        let id8 = Program { width: Width::W8, n_inputs: 1, insts: vec![], out_reg: 0 };
        assert_eq!(prove_equiv(&orig8, &id8, DEFAULT_CONFLICT_BUDGET), ProveResult::Proven);

        // 16-bit: off-by-one mask `x & 0x7FFF` vs `x` -> caught at `0x8000`!
        let id16 = Program { width: Width::W16, n_inputs: 1, insts: vec![], out_reg: 0 };
        let bad16 = Program {
            width: Width::W16,
            n_inputs: 1,
            insts: vec![Inst::reg_imm(op::AND_IMM, 0, 0x7FFF)],
            out_reg: 1,
        };
        assert_eq!(
            prove_equiv(&id16, &bad16, DEFAULT_CONFLICT_BUDGET),
            ProveResult::Counterexample([0x8000, 0, 0, 0])
        );
    }

    #[test]
    fn gpu_and_cpu_batch_eval_are_bit_exact() {
        let spec = Program {
            width: Width::W64,
            n_inputs: 3,
            insts: vec![Inst::binary(op::MUL, 0, 1), Inst::binary(op::ADD, 3, 2)],
            out_reg: 4,
        };
        let bank = TestBank::for_spec(&spec, 99, [0; 4]);
        let test_progs = vec![
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::ternary(op::MADD, 0, 1, 2)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::ternary(op::MSUB, 0, 1, 2)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::binary(op::BIC, 0, 1)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::binary(op::ORN, 0, 1)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::binary(op::EON, 0, 1)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::unary(op::CLZ, 0)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::unary(op::RBIT, 0)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::unary(op::REV, 0)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::reg_imm(op::ROR_IMM, 0, 17)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::bitfield(op::UBFX, 0, 8, 16)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::bitfield(op::SBFX, 0, 8, 16)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::ternary(op::CSNEG, 0, 1, 2)], out_reg: 3 },
            Program { width: Width::W64, n_inputs: 3, insts: vec![Inst::ternary(op::MADD, 1, 0, 2)], out_reg: 3 },
        ];
        let packed: Vec<_> = test_progs.iter().filter_map(|p| pack_candidate(p, &[0; 4])).collect();
        let cpu_hits = eval_batch_cpu(&packed, &bank.gpu_vecs);
        assert_eq!(cpu_hits, vec![0, 12], "both MADD(a,b,c) and MADD(b,a,c) must match on CPU");

        // When Metal GPU is enabled & available in this test environment, assert 100% bit-exact GPU == CPU!
        let mut eval = Evaluator::new(true);
        if eval.has_gpu() {
            let gpu_hits = eval.eval_batch_force_gpu(&packed, &bank.gpu_vecs).expect("GPU batch eval");
            assert_eq!(gpu_hits, cpu_hits, "Metal GPU must match CPU evaluator bit-for-bit!");
        }
    }

    #[test]
    fn superopt_module_end_to_end_ir_and_raw_a64_rewrites() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).expect("ModuleBuf");

        // Function 0: `(x << 3) << 2` -> standard IR rewrite to `x << 5` (saves 1 op!)
        let f0 = m.declare_func();
        {
            let mut fb = FuncBuilder::new(&mut m, f0, 0);
            let x = fb.slot(TY_I64);
            let t = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            fb.op(OP_SHLI, TY_I64, 0, t, x, 3);
            fb.op(OP_SHLI, TY_I64, 0, out, t, 2);
            fb.op(OP_RET, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // Function 1: `a & !b` -> ARM64 `OP_RAW_A64` `bic` sequence (saves 1 op + eliminates temp spill!)
        let f1 = m.declare_func();
        {
            let mut fb = FuncBuilder::new(&mut m, f1, 0);
            let a = fb.slot(TY_I64);
            let b = fb.slot(TY_I64);
            let nb = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_PARAM, TY_I64, 0, a, 0, 0);
            fb.op(OP_PARAM, TY_I64, 0, b, 1, 0);
            fb.op(OP_NOT, TY_I64, 0, nb, b, 0);
            fb.op(OP_AND, TY_I64, 0, out, a, nb);
            fb.op(OP_RET, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        let cfg = SuperoptCfg { allow_raw_a64: true, ..test_cfg() };
        let stats = superopt_module(&mut m, cfg);
        assert_eq!(stats.windows_scanned, 2);
        assert_eq!(stats.rewrites_applied, 2);
        assert_eq!(stats.raw_a64_rewrites, 1);
        assert!(stats.prover_proven >= 2);
        assert!(stats.ops_saved >= 2);
        assert!(!m.raw_a64.is_empty(), "OP_RAW_A64 must populate ModuleBuf::raw_a64");
        assert!(m.ops().iter().any(|o| o.code == OP_SHLI && o.b == 5), "must rewrite to OP_SHLI #5");
        assert!(m.ops().iter().any(|o| o.code == OP_RAW_A64), "must emit OP_RAW_A64 for bic");
    }

    #[test]
    fn stoke_mcmc_4_to_8_op_window_is_deterministic_and_sound() {
        // 5-op redundant algebraic chain: `((a ^ b) + 0) ^ (b | 0)` -> simplifies to `a` (or short proven sequence).
        let spec = Program {
            width: Width::W32,
            n_inputs: 2,
            insts: vec![
                Inst::binary(op::XOR, 0, 1),
                Inst::reg_imm(op::ADD_IMM, 2, 0),
                Inst::reg_imm(op::OR_IMM, 1, 0),
                Inst::binary(op::XOR, 3, 4),
                Inst::reg_imm(op::AND_IMM, 5, 0xFFFF_FFFF),
            ],
            out_reg: 6,
        };
        let cfg = SuperoptCfg::omax(200);
        let mut eval = Evaluator::new(false);
        let mut stats = SuperoptStats::default();
        let best = superopt_spec(&spec, &cfg, &mut eval, &mut stats).expect("must find rewrite");
        assert_eq!(prove_equiv(&spec, &best, DEFAULT_CONFLICT_BUDGET), ProveResult::Proven);
        assert!(best.insts.is_empty() && best.out_reg == 0);
    }

    #[test]
    fn sat_prover_verifies_all_bitops_mul_identities_and_bitfields() {
        // `x * 3 == (x << 1) + x` (32-bit)
        let mul3 = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::konst(3), Inst::binary(op::MUL, 0, 1)],
            out_reg: 2,
        };
        let shl_add = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::reg_imm(op::LSL_IMM, 0, 1), Inst::binary(op::ADD, 1, 0)],
            out_reg: 2,
        };
        assert_eq!(prove_equiv(&mul3, &shl_add, DEFAULT_CONFLICT_BUDGET), ProveResult::Proven);

        // `rbit(rbit(x)) == x` and `rev(rev(x)) == x` (64-bit)
        let id64 = Program { width: Width::W64, n_inputs: 1, insts: vec![], out_reg: 0 };
        let rbit2 = Program {
            width: Width::W64,
            n_inputs: 1,
            insts: vec![Inst::unary(op::RBIT, 0), Inst::unary(op::RBIT, 1)],
            out_reg: 2,
        };
        let rev2 = Program {
            width: Width::W64,
            n_inputs: 1,
            insts: vec![Inst::unary(op::REV, 0), Inst::unary(op::REV, 1)],
            out_reg: 2,
        };
        assert_eq!(prove_equiv(&rbit2, &id64, DEFAULT_CONFLICT_BUDGET), ProveResult::Proven);
        assert_eq!(prove_equiv(&rev2, &id64, DEFAULT_CONFLICT_BUDGET), ProveResult::Proven);

        // `sbfx(x, 8, 8) == ((x << 16) >>a 24)` at 32-bit
        let sbfx_orig = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::reg_imm(op::LSL_IMM, 0, 16), Inst::reg_imm(op::ASR_IMM, 1, 24)],
            out_reg: 2,
        };
        let sbfx_cand = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::bitfield(op::SBFX, 0, 8, 8)],
            out_reg: 1,
        };
        assert_eq!(prove_equiv(&sbfx_orig, &sbfx_cand, DEFAULT_CONFLICT_BUDGET), ProveResult::Proven);

        // `ubfx(x, 8, 8) != sbfx(x, 8, 8)` -> SAT prover finds counterexample with bit 15 set!
        let ubfx_wrong = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::bitfield(op::UBFX, 0, 8, 8)],
            out_reg: 1,
        };
        match prove_equiv(&sbfx_cand, &ubfx_wrong, DEFAULT_CONFLICT_BUDGET) {
            ProveResult::Counterexample(cex) => {
                assert_ne!(eval_program(&sbfx_cand, &cex), eval_program(&ubfx_wrong, &cex));
            }
            other => panic!("expected Counterexample, got {other:?}"),
        }

        // `clz(0) == 64` and `clz(x) <= 64` (64-bit)
        let clz_le64 = Program {
            width: Width::W64,
            n_inputs: 1,
            insts: vec![Inst::unary(op::CLZ, 0), Inst::konst(64), Inst::binary(op::CMP_ULE, 1, 2)],
            out_reg: 3,
        };
        let one64 = Program { width: Width::W64, n_inputs: 1, insts: vec![Inst::konst(1)], out_reg: 1 };
        assert_eq!(prove_equiv(&clz_le64, &one64, DEFAULT_CONFLICT_BUDGET), ProveResult::Proven);
    }

    #[test]
    fn gpu_large_batch_2048_candidates_all_ops_parity() {
        // Build a 2,048-candidate batch exercising all ALU/bitop/shift/select/bitfield ops and assert
        // Metal GPU (when enabled) matches CPU bit-for-bit across all 2,048 candidates x 64 vectors!
        let spec = Program {
            width: Width::W64,
            n_inputs: 3,
            insts: vec![Inst::unary(op::MVN, 1), Inst::binary(op::AND, 0, 3)],
            out_reg: 4,
        };
        let bank = TestBank::for_spec(&spec, 777, [0x0123_4567_89AB_CDEF, 0, 0, 0]);
        let mut cands = Vec::with_capacity(2048);
        let op_cycle = [
            op::ADD, op::SUB, op::MUL, op::AND, op::OR, op::XOR, op::BIC, op::ORN, op::EON, op::LSL, op::LSR,
            op::ASR, op::ROR, op::NEG, op::MVN, op::CLZ, op::RBIT, op::REV, op::MADD, op::MSUB, op::CMP_EQ,
            op::CMP_NE, op::CMP_SLT, op::CMP_ULT, op::CMP_SLE, op::CMP_ULE, op::CSEL, op::CSINC, op::CSINV,
            op::CSNEG, op::ADD_IMM, op::SUB_IMM, op::AND_IMM, op::OR_IMM, op::XOR_IMM, op::LSL_IMM, op::LSR_IMM,
            op::ASR_IMM, op::ROR_IMM, op::UBFX, op::SBFX, op::CMP_SGE0, op::CMP_EQ0, op::ADD_LSL, op::ADD_LSR,
            op::SUB_LSL, op::SUB_LSR, op::AND_LSL, op::AND_LSR, op::OR_LSL, op::OR_LSR, op::XOR_LSL, op::XOR_LSR,
        ];
        for i in 0..2048usize {
            let opc = op_cycle[i % op_cycle.len()];
            let a = (i % 3) as u8;
            let b = ((i / 3) % 3) as u8;
            let c = ((i / 9) % 3) as u8;
            let inst = match opc {
                op::UBFX | op::SBFX => Inst::bitfield(opc, a, ((i % 7) * 8) as u8, 8),
                op::ADD_LSL..=op::XOR_LSR => Inst::shifted_alu(opc, a, b, ((i % 15) + 1) as u8),
                op::LSL_IMM | op::LSR_IMM | op::ASR_IMM | op::ROR_IMM => Inst::reg_imm(opc, a, ((i % 63) + 1) as u64),
                op::ADD_IMM | op::SUB_IMM | op::AND_IMM | op::OR_IMM | op::XOR_IMM => {
                    Inst::reg_imm(opc, a, (i as u64) & 0xFF)
                }
                _ => Inst { op: opc, a, b, c, imm: 0 },
            };
            let p = Program { width: Width::W64, n_inputs: 3, insts: vec![inst], out_reg: 3 };
            cands.push(pack_candidate(&p, &bank.gpu_vecs.consts).expect("pack"));
        }
        let cpu_hits = eval_batch_cpu(&cands, &bank.gpu_vecs);
        assert!(!cpu_hits.is_empty(), "batch must contain matching BIC(0, 1) candidates");
        let mut eval = Evaluator::new(true);
        let (eval_hits, used_gpu) = eval.eval_batch(&cands, &bank.gpu_vecs);
        assert_eq!(eval_hits, cpu_hits, "batch eval must match CPU bit-for-bit (used_gpu={used_gpu})");
        if let Some(err) = eval.gpu_init_error() {
            // Inside a sandboxed environment with no Metal device/XPC, CPU fallback is expected;
            // fail loudly if a Metal device WAS present and our shader failed to compile!
            assert!(
                !err.contains("shader") && !err.contains("library") && !err.contains("compile"),
                "Metal shader compile error in superopt_eval.metal: {err}"
            );
            eprintln!("[superopt test] Metal unavailable in environment ({err}); verified bit-exact CPU fallback");
        } else if !gpu_eval::gpu_disabled_by_env() {
            assert!(used_gpu, "2048-candidate batch should execute on Metal GPU when Metal device is available");
        }
    }

    #[test]
    fn raw_a64_encoder_emits_valid_fused_arm64_words() {
        // Fused branchless abs: `cmp x0, #0; csneg x1, x0, x0, ge` + `ldr`/`str` = 4 words total!
        let abs64 = Program {
            width: Width::W64,
            n_inputs: 1,
            insts: vec![Inst::unary(op::CMP_SGE0, 0), Inst::ternary(op::CSNEG, 1, 0, 0)],
            out_reg: 2,
        };
        let words = slice::encode_raw_a64(&abs64, &[16], 24).expect("encode abs64");
        assert_eq!(words.len(), 4, "ldr + cmp #0 + csneg ge + str = 4 words");
        assert_eq!(words[0], 0xF940_0BE0); // ldr x0, [sp, #16]
        assert_eq!(words[1], 0xF100_001F); // cmp x0, #0
        assert_eq!(words[2], 0xDA80_A402); // csneg x2, x0, x0, ge
        assert_eq!(words[3], 0xF900_0FE2); // str x2, [sp, #24]
    }

    #[test]
    fn live_arm64_jit_superopt_module_end_to_end_bit_exact_and_smaller() {
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 16, blocks: 32 }).expect("ModuleBuf");

        let mut names: Vec<Box<str>> = Vec::new();

        // f0: branchless abs64 (`m = x >> 63; (x ^ m) - m`) -> SAT-proven 2-op `cmp #0; csneg` via OP_RAW_A64!
        let f_abs = m.declare_func();
        names.push("_so_abs64".into());
        {
            let mut fb = FuncBuilder::new(&mut m, f_abs, 0);
            let x = fb.slot(TY_I64);
            let s = fb.slot(TY_I64);
            let t = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            fb.op(OP_ASHRI, TY_I64, 0, s, x, 63);
            fb.op(OP_XOR, TY_I64, 0, t, x, s);
            fb.op(OP_SUB, TY_I64, 0, out, t, s);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // f1: branchless min64 via `OP_ICMP_SLT` + `OP_ZEXT` + mask hack -> SAT-proven 2-op `cmp; csel` via OP_RAW_A64!
        let f_min = m.declare_func();
        names.push("_so_min64".into());
        {
            let mut fb = FuncBuilder::new(&mut m, f_min, 0);
            let a = fb.param(TY_I64, 0);
            let b = fb.param(TY_I64, 1);
            let cmp_b = fb.slot(TY_I8);
            let cmp64 = fb.slot(TY_I64);
            let mask = fb.slot(TY_I64);
            let xab = fb.slot(TY_I64);
            let andv = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_ICMP_SLT, TY_I64, 0, cmp_b, a, b);
            fb.op(OP_ZEXT, TY_I64, TY_I8 as u16, cmp64, cmp_b, 0);
            fb.op(OP_NEG, TY_I64, 0, mask, cmp64, 0);
            fb.op(OP_XOR, TY_I64, 0, xab, a, b);
            fb.op(OP_AND, TY_I64, 0, andv, xab, mask);
            fb.op(OP_XOR, TY_I64, 0, out, b, andv);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // f2: rotate64 `(x << 13) | (x >> 51)` -> SAT-proven 1-op `ror #51` via OP_RAW_A64!
        let f_rot = m.declare_func();
        names.push("_so_rot64".into());
        {
            let mut fb = FuncBuilder::new(&mut m, f_rot, 0);
            let x = fb.slot(TY_I64);
            let l = fb.slot(TY_I64);
            let r = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            fb.op(OP_SHLI, TY_I64, 0, l, x, 13);
            fb.op(OP_LSHRI, TY_I64, 0, r, x, 51);
            fb.op(OP_OR, TY_I64, 0, out, l, r);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // f3: `a & !b` -> SAT-proven 1-op `bic` via OP_RAW_A64!
        let f_bic = m.declare_func();
        names.push("_so_bic64".into());
        {
            let mut fb = FuncBuilder::new(&mut m, f_bic, 0);
            let a = fb.param(TY_I64, 0);
            let b = fb.param(TY_I64, 1);
            let nb = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_NOT, TY_I64, 0, nb, b, 0);
            fb.op(OP_AND, TY_I64, 0, out, a, nb);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // f4: bitfield extraction `(x >> 8) & 0xff` -> SAT-proven 1-op `ubfx x, #8, #8`!
        let f_ubfx = m.declare_func();
        names.push("_so_ubfx64".into());
        {
            let mut fb = FuncBuilder::new(&mut m, f_ubfx, 0);
            let x = fb.slot(TY_I64);
            let s = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            fb.op(OP_LSHRI, TY_I64, 0, s, x, 8);
            fb.op(OP_ANDI, TY_I64, 0, out, s, 0xFF);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // f5: `OP_TRUNC(I16) + OP_ZEXT(I64, I16) + OP_ANDI(0xFF)` -> SAT-proven 1-op `OP_ANDI #0xFF`!
        let f_trunc = m.declare_func();
        names.push("_so_trunc_mask".into());
        {
            let mut fb = FuncBuilder::new(&mut m, f_trunc, 0);
            let x = fb.slot(TY_I64);
            let t16 = fb.slot(TY_I16);
            let z64 = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            fb.op(OP_TRUNC, TY_I16, TY_I64 as u16, t16, x, 0);
            fb.op(OP_ZEXT, TY_I64, TY_I16 as u16, z64, t16, 0);
            fb.op(OP_ANDI, TY_I64, 0, out, z64, 0xFF);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // f6..f9: 4 duplicate copies of `bic64` and `rot64` to prove parallel execution + canonical DAG dedup cache!
        for k in 0..4usize {
            let dup_id = m.declare_func();
            names.push(format!("_so_dup_{k}").into());
            let mut fb = FuncBuilder::new(&mut m, dup_id, 0);
            if k % 2 == 0 {
                let a = fb.param(TY_I64, 0);
                let b = fb.param(TY_I64, 1);
                let nb = fb.slot(TY_I64);
                let out = fb.slot(TY_I64);
                fb.op(OP_NOT, TY_I64, 0, nb, b, 0);
                fb.op(OP_AND, TY_I64, 0, out, a, nb);
                fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            } else {
                let x = fb.slot(TY_I64);
                let l = fb.slot(TY_I64);
                let r = fb.slot(TY_I64);
                let out = fb.slot(TY_I64);
                fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
                fb.op(OP_SHLI, TY_I64, 0, l, x, 13);
                fb.op(OP_LSHRI, TY_I64, 0, r, x, 51);
                fb.op(OP_OR, TY_I64, 0, out, l, r);
                fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            }
            fb.finish();
        }
        m.names = names;

        let jit_cfg = JitConfig { dead_strip: false, ..JitConfig::default() };
        let mut jit_before = JitImage::load(&m, jit_cfg).expect("JitImage::load BEFORE superopt");
        let before_bytes = jit_before.stats.text_bytes;

        let test_pairs: &[(i64, i64)] = &[
            (0, 0),
            (1, -1),
            (-1, 1),
            (i64::MIN, i64::MAX),
            (i64::MAX, i64::MIN),
            (-42, 1337),
            (0x1234_5678_9ABC_DEF0u64 as i64, 0x0F0F_0F0F_F0F0_F0F0u64 as i64),
            (0xDEAD_BEEF_CAFE_BABEu64 as i64, 0x5555_5555_AAAA_AAAAu64 as i64),
        ];
        let fn_names = [
            "_so_abs64",
            "_so_min64",
            "_so_rot64",
            "_so_bic64",
            "_so_ubfx64",
            "_so_trunc_mask",
            "_so_dup_0",
            "_so_dup_1",
            "_so_dup_2",
            "_so_dup_3",
        ];

        let mut expected: Vec<Vec<i64>> = Vec::new();
        for name in &fn_names {
            let h = sym_hash(name);
            let mut vals = Vec::new();
            for &(a, b) in test_pairs {
                vals.push(jit_before.call_i64(h, a, b).expect("call before"));
            }
            expected.push(vals);
        }

        // Run parallel + DAG-deduped `superopt_module`!
        let stats = superopt_module(&mut m, SuperoptCfg { allow_raw_a64: true, ..test_cfg() });
        assert_eq!(stats.windows_scanned, 10);
        assert_eq!(stats.unique_dags, 6, "10 windows must deduplicate to 6 unique DAGs");
        assert_eq!(stats.cache_hits, 4, "4 duplicate windows must hit canonical DAG cache");
        assert_eq!(stats.rewrites_applied, 10, "all 10 windows must be rewritten");
        assert!(stats.raw_a64_rewrites >= 7);
        assert!(stats.ops_saved >= 10);

        // Reload optimized `ModuleBuf` directly into Apple Silicon `MAP_JIT` and execute every function live!
        let mut jit_after = JitImage::load(&m, jit_cfg).expect("JitImage::load AFTER superopt");
        let after_bytes = jit_after.stats.text_bytes;
        eprintln!(
            "[superopt live JIT] text_bytes: {before_bytes}B -> {after_bytes}B (-{}B, -{:.1}%) | windows={} unique={} cache_hits={} rewrites={} raw_a64={} ops_saved={} elapsed={}ms",
            before_bytes.saturating_sub(after_bytes),
            100.0 * (before_bytes.saturating_sub(after_bytes) as f64) / (before_bytes as f64),
            stats.windows_scanned,
            stats.unique_dags,
            stats.cache_hits,
            stats.rewrites_applied,
            stats.raw_a64_rewrites,
            stats.ops_saved,
            stats.elapsed_ms,
        );
        assert!(
            after_bytes < before_bytes,
            "superopt must measurably shrink emitted ARM64 machine code: after={after_bytes}B vs before={before_bytes}B"
        );
        for (fi, name) in fn_names.iter().enumerate() {
            let h = sym_hash(name);
            for (pi, &(a, b)) in test_pairs.iter().enumerate() {
                let got = jit_after.call_i64(h, a, b).expect("call after");
                assert_eq!(
                    got, expected[fi][pi],
                    "live ARM64 JIT mismatch in {name}({a:#x}, {b:#x}): got={got:#x} want={:#x}",
                    expected[fi][pi]
                );
            }
        }
    }

    #[test]
    fn post_peephole_regcache_flags_safety_and_extraction() {
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 8 }).expect("ModuleBuf");

        // Function 0: post-peephole window where Pass F tagged intermediate temp `t` with `FLAG_DEAD_D`!
        // Must STILL extract, SAT-prove `(x << 3) << 2 -> x << 5`, rewrite safely, and execute bit-exact!
        let f0 = m.declare_func();
        {
            let mut fb = FuncBuilder::new(&mut m, f0, 0);
            let x = fb.slot(TY_I64);
            let t = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            fb.op(OP_SHLI, TY_I64, FLAG_DEAD_D, t, x, 3);
            fb.op(OP_SHLI, TY_I64, 0, out, t, 2);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // Function 1: post-peephole function where input `x` is written with `FLAG_REG_ONLY_D` (never stored to stack!)
        // Must be safely SKIPPED by `extract_windows` so superopt NEVER reads stale stack memory!
        let f1 = m.declare_func();
        {
            let mut fb = FuncBuilder::new(&mut m, f1, 0);
            let x = fb.slot(TY_I64);
            let t = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_PARAM, TY_I64, pack_fd(1) | FLAG_REG_ONLY_D, x, 0, 0);
            fb.op(OP_SHLI, TY_I64, pack_ca(1) | FLAG_DEAD_D, t, x, 3);
            fb.op(OP_SHLI, TY_I64, 0, out, t, 2);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }
        m.names = vec!["_pp_safe".into(), "_pp_reg_only".into()];

        let wins = extract_windows(&m, 8);
        assert_eq!(wins.len(), 1, "only f0 (valid stack input + internal FLAG_DEAD_D) should be extracted; f1 skipped");
        assert_eq!(wins[0].func_id, 0);

        let stats = superopt_module(&mut m, test_cfg());
        assert_eq!(stats.rewrites_applied, 1);

        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage");
        for x in [0i64, 1, -1, 7, 12345] {
            assert_eq!(jit.call_i64(sym_hash("_pp_safe"), x, 0).unwrap(), x.wrapping_shl(5));
            assert_eq!(jit.call_i64(sym_hash("_pp_reg_only"), x, 0).unwrap(), x.wrapping_shl(5));
        }
    }

    #[test]
    fn canonical_dag_dedup_300_sites_proven_once_in_milliseconds() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 4096, funcs: 320, blocks: 640 }).expect("ModuleBuf");
        // Emit 300 separate functions containing the exact same 3-op rotate64 DAG `(x << 13) | (x >> 51)`.
        for _ in 0..300 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            let x = fb.slot(TY_I64);
            let l = fb.slot(TY_I64);
            let r = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            fb.op(OP_SHLI, TY_I64, 0, l, x, 13);
            fb.op(OP_LSHRI, TY_I64, 0, r, x, 51);
            fb.op(OP_OR, TY_I64, 0, out, l, r);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }
        let stats = superopt_module(&mut m, test_cfg());
        eprintln!(
            "[superopt 300-site dedup] windows={} unique={} cache_hits={} prover_calls={} rewrites={} ops_saved={} elapsed={}ms",
            stats.windows_scanned,
            stats.unique_dags,
            stats.cache_hits,
            stats.prover_calls,
            stats.rewrites_applied,
            stats.ops_saved,
            stats.elapsed_ms,
        );
        assert_eq!(stats.windows_scanned, 300);
        assert_eq!(stats.unique_dags, 1, "all 300 identical DAGs must collapse to 1 unique search");
        assert_eq!(stats.cache_hits, 299);
        assert_eq!(stats.prover_proven, 1, "must prove ONCE");
        assert_eq!(stats.rewrites_applied, 300, "must apply proven rewrite to ALL 300 sites");
        assert_eq!(stats.ops_saved, 600);
    }

    #[test]
    fn rustc_scale_soundness_guards_frameless_subslot_abi_regs_and_50k_fn_speed() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).expect("ModuleBuf");

        // 1. Frameless leaf (`OP_PROLOGUE` TY_I64 sub 4): MUST be skipped (no stack frame at `sp`)!
        let f_leaf = m.declare_func();
        {
            let mut fb = FuncBuilder::new(&mut m, f_leaf, 0);
            let x = fb.slot(TY_I64);
            let t = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_SHLI, TY_I64, 0, t, x, 3);
            fb.op(OP_SHLI, TY_I64, 0, out, t, 2);
            fb.op(OP_RET, TY_I8, 1, 0, 0, 0);
            fb.finish();
            let pro_idx = m.func_first_op.as_slice()[f_leaf.0 as usize] as usize;
            m.ops.as_mut_slice()[pro_idx].flags = 4; // mark frameless leaf
        }

        // 2. Partial sub-slot read: window writes `t` at slot 16 (`i64`), later op reads slot 20 (`i32`, same 8B granule!)
        let f_subslot = m.declare_func();
        {
            let mut fb = FuncBuilder::new(&mut m, f_subslot, 0);
            let x = fb.slot(TY_I64);
            let t = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            let out2 = fb.slot(TY_I32);
            fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            fb.op(OP_SHLI, TY_I64, 0, t, x, 3);
            fb.op(OP_SHLI, TY_I64, 0, out, t, 2);
            fb.op(OP_COPY, TY_I32, 0, out2, t + 4, 0); // sub-slot read inside `t`'s 8-byte granule!
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // 3. Active `OP_ARG .. OP_CALL` region: `x0..x7` hold outgoing call args, MUST be skipped!
        let f_arg = m.declare_func();
        {
            let mut fb = FuncBuilder::new(&mut m, f_arg, 0);
            let x = fb.slot(TY_I64);
            let t = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
            fb.op(OP_ARG, TY_I64, 0, 0, x, 0); // x0 now live!
            fb.op(OP_SHLI, TY_I64, 0, t, x, 3);
            fb.op(OP_SHLI, TY_I64, 0, out, t, 2);
            fb.op(OP_ARG, TY_I64, 0, 1, out, 0);
            fb.op(OP_CALL, TY_I64, 0, 0, f_leaf.0, 0);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        assert!(
            extract_windows(&m, 8).is_empty(),
            "frameless leaf, sub-slot overlap, and live OP_ARG windows must ALL be safely skipped!"
        );

        // 4. Scale benchmark: 50,000-function module (`300,000` ops, mix of hot repeated idioms + tiny thunks)
        // must extract + dedup + superopt in well under 250 ms in release!
        const N_FNS: usize = 50_000;
        let mut big = ModuleBuf::new(&ctx, Caps { ops: N_FNS * 7, funcs: N_FNS, blocks: N_FNS }).expect("big ModuleBuf");
        for i in 0..N_FNS {
            let fid = big.declare_func();
            let mut fb = FuncBuilder::new(&mut big, fid, 0);
            if i % 5 == 0 {
                let x = fb.slot(TY_I64);
                let l = fb.slot(TY_I64);
                let r = fb.slot(TY_I64);
                let out = fb.slot(TY_I64);
                fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
                fb.op(OP_SHLI, TY_I64, 0, l, x, 13);
                fb.op(OP_LSHRI, TY_I64, 0, r, x, 51);
                fb.op(OP_OR, TY_I64, 0, out, l, r);
                fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            } else {
                let x = fb.slot(TY_I64);
                fb.op(OP_PARAM, TY_I64, 0, x, 0, 0);
                fb.op(OP_RETI, TY_I64, 0, 0, x, 0);
            }
            fb.finish();
        }
        let stats = superopt_module(&mut big, SuperoptCfg::o3(5000));
        eprintln!(
            "[superopt 50k-fn scale] windows={} unique={} cache_hits={} rewrites={} ops_saved={} elapsed={}ms",
            stats.windows_scanned,
            stats.unique_dags,
            stats.cache_hits,
            stats.rewrites_applied,
            stats.ops_saved,
            stats.elapsed_ms,
        );
        assert_eq!(stats.windows_scanned, 10_000);
        assert_eq!(stats.unique_dags, 1);
        assert_eq!(stats.cache_hits, 9_999);
        assert_eq!(stats.rewrites_applied, 10_000);
        assert_eq!(stats.ops_saved, 20_000);
    }

    #[test]
    fn discover_prove_and_jit_execute_wave61_shifted_alu_bitfields_and_frameaddr_safe_extract() {
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;

        // 1. Standalone discovery + SAT proof of all Wave 61 idioms:
        //    `(x << 8) >>u 24 -> UBFX(x, 16, 8)` & `(x << 8) >>a 24 -> SBFX(x, 16, 8)` (32-bit)
        let sh_ubfx = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::reg_imm(op::LSL_IMM, 0, 8), Inst::reg_imm(op::LSR_IMM, 1, 24)],
            out_reg: 2,
        };
        let (u1, _) = run_gem(sh_ubfx);
        assert_eq!(u1.insts, vec![Inst::bitfield(op::UBFX, 0, 16, 8)]);

        let sh_sbfx = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::reg_imm(op::LSL_IMM, 0, 8), Inst::reg_imm(op::ASR_IMM, 1, 24)],
            out_reg: 2,
        };
        let (s1, _) = run_gem(sh_sbfx);
        assert_eq!(s1.insts, vec![Inst::bitfield(op::SBFX, 0, 16, 8)]);

        //    `(x & 0xFF00) >> 8 -> UBFX(x, 8, 8)`
        let mask_sh = Program {
            width: Width::W32,
            n_inputs: 1,
            insts: vec![Inst::reg_imm(op::AND_IMM, 0, 0xFF00), Inst::reg_imm(op::LSR_IMM, 1, 8)],
            out_reg: 2,
        };
        let (u2, _) = run_gem(mask_sh);
        assert_eq!(u2.insts, vec![Inst::bitfield(op::UBFX, 0, 8, 8)]);

        //    `!(x ^ y) -> EON(x, y)` and `(!x) & y -> BIC(y, x)`
        let not_xor = Program {
            width: Width::W64,
            n_inputs: 2,
            insts: vec![Inst::binary(op::XOR, 0, 1), Inst::unary(op::MVN, 2)],
            out_reg: 3,
        };
        let (e1, _) = run_gem(not_xor);
        assert_eq!(e1.insts.len(), 1);
        assert_eq!(e1.insts[0].op, op::EON);

        let not_a_and_b = Program {
            width: Width::W64,
            n_inputs: 2,
            insts: vec![Inst::unary(op::MVN, 0), Inst::binary(op::AND, 2, 1)],
            out_reg: 3,
        };
        let (b1, _) = run_gem(not_a_and_b);
        assert_eq!(b1.insts, vec![Inst::binary(op::BIC, 1, 0)]);

        //    `x * 3 -> ADD_LSL(x, x, 1)`, `x * 5 -> ADD_LSL(x, x, 2)`, `x * 33 -> ADD_LSL(x, x, 5)`!
        for (mul_k, want_s) in [(3u64, 1u8), (5, 2), (9, 3), (33, 5)] {
            let mul_spec = Program {
                width: Width::W64,
                n_inputs: 1,
                insts: vec![Inst::konst(mul_k), Inst::binary(op::MUL, 0, 1)],
                out_reg: 2,
            };
            let (m1, _) = run_gem(mul_spec);
            assert_eq!(m1.insts, vec![Inst::shifted_alu(op::ADD_LSL, 0, 0, want_s)]);
        }

        //    `a + (b << 3)`, `a - (b << 2)`, `a ^ (b >> 17)` (FxHash/xorshift mix!), `a | (b << 8)`
        for (sh_op, alu_op, s, want_op) in [
            (op::LSL_IMM, op::ADD, 3u64, op::ADD_LSL),
            (op::LSR_IMM, op::ADD, 4u64, op::ADD_LSR),
            (op::LSL_IMM, op::SUB, 2u64, op::SUB_LSL),
            (op::LSR_IMM, op::SUB, 5u64, op::SUB_LSR),
            (op::LSL_IMM, op::AND, 4u64, op::AND_LSL),
            (op::LSR_IMM, op::AND, 8u64, op::AND_LSR),
            (op::LSL_IMM, op::OR, 8u64, op::OR_LSL),
            (op::LSR_IMM, op::OR, 7u64, op::OR_LSR),
            (op::LSL_IMM, op::XOR, 13u64, op::XOR_LSL),
            (op::LSR_IMM, op::XOR, 17u64, op::XOR_LSR),
        ] {
            let sp = Program {
                width: Width::W64,
                n_inputs: 2,
                insts: vec![Inst::reg_imm(sh_op, 1, s), Inst::binary(alu_op, 0, 2)],
                out_reg: 3,
            };
            let (got, _) = run_gem(sp);
            assert_eq!(got.insts, vec![Inst::shifted_alu(want_op, 0, 1, s as u8)]);
        }

        // 2. Live Apple Silicon `JitImage` test for ALL shifted-ALU ops + `OP_FRAMEADDR` safe extraction!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 16, blocks: 32 }).expect("ModuleBuf");
        let mut names: Vec<Box<str>> = Vec::new();

        // Function with `OP_FRAMEADDR` elsewhere + `FLAG_DEAD_D` temp -> MUST safely extract & rewrite to `ADD_LSL`!
        let f_fa_ok = m.declare_func();
        names.push("_w61_fa_ok".into());
        {
            let mut fb = FuncBuilder::new(&mut m, f_fa_ok, 0);
            let a = fb.param(TY_I64, 0);
            let b = fb.param(TY_I64, 1);
            let other = fb.slot(TY_I64);
            let ptr = fb.slot(TY_PTR);
            let t = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_FRAMEADDR, TY_PTR, 0, ptr, other, 0);
            fb.op(OP_SHLI, TY_I64, FLAG_DEAD_D, t, b, 3);
            fb.op(OP_ADD, TY_I64, 0, out, a, t);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // Function with `OP_FRAMEADDR` + NON-`FLAG_DEAD_D` temp -> MUST be safely skipped!
        let f_fa_skip = m.declare_func();
        names.push("_w61_fa_skip".into());
        {
            let mut fb = FuncBuilder::new(&mut m, f_fa_skip, 0);
            let a = fb.param(TY_I64, 0);
            let b = fb.param(TY_I64, 1);
            let ptr = fb.slot(TY_PTR);
            let t = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_FRAMEADDR, TY_PTR, 0, ptr, t, 0);
            fb.op(OP_SHLI, TY_I64, 0, t, b, 3);
            fb.op(OP_ADD, TY_I64, 0, out, a, t);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }

        // Function exercising `XOR_LSR` (hash mixing `a ^ (b >> 17)`)!
        let f_mix = m.declare_func();
        names.push("_w61_xor_lsr".into());
        {
            let mut fb = FuncBuilder::new(&mut m, f_mix, 0);
            let a = fb.param(TY_I64, 0);
            let b = fb.param(TY_I64, 1);
            let t = fb.slot(TY_I64);
            let out = fb.slot(TY_I64);
            fb.op(OP_LSHRI, TY_I64, 0, t, b, 17);
            fb.op(OP_XOR, TY_I64, 0, out, a, t);
            fb.op(OP_RETI, TY_I64, 0, 0, out, 0);
            fb.finish();
        }
        m.names = names;

        let stats = superopt_module(&mut m, SuperoptCfg { allow_raw_a64: true, ..test_cfg() });
        assert_eq!(stats.windows_scanned, 2, "must extract _w61_fa_ok and _w61_xor_lsr, skipping _w61_fa_skip");
        assert_eq!(stats.rewrites_applied, 2);
        assert_eq!(stats.raw_a64_rewrites, 2);

        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage");
        for (a, b) in [(0i64, 0i64), (1, 7), (-42, 1337), (0x1234_5678_9ABC_DEF0u64 as i64, 0xFEDC_BA98_7654_3210u64 as i64)] {
            assert_eq!(jit.call_i64(sym_hash("_w61_fa_ok"), a, b).unwrap(), a.wrapping_add(b.wrapping_shl(3)));
            assert_eq!(jit.call_i64(sym_hash("_w61_fa_skip"), a, b).unwrap(), a.wrapping_add(b.wrapping_shl(3)));
            assert_eq!(jit.call_i64(sym_hash("_w61_xor_lsr"), a, b).unwrap(), a ^ (((b as u64) >> 17) as i64));
        }
    }
}
