//! `concorde-opt` `SsaFn` Bridge & Never-Plateau Hours-Scalable `PortfolioRunner`.
//!
//! Decoupled cleanly from `concorde-opt` (zero circular Cargo dependency: `concorde-opt` adapts its
//! `ir::Inst` into [`SsaNode`] in a thin shim and splices returned [`SsaConePatch`]es back into
//! `SsaFn` before `isel` / `regalloc` / `emit_a64`):
//!
//! 1. **Hot-Loop Prioritized Cone Extraction (`extract_hot_cones`)**:
//!    Extracts pure scalar (`I8`/`I16`/`I32`/`I64`) and 128-bit NEON (`V128`) DAG cones up to 24 ops
//!    and 8 live-in inputs, prioritized by `weight = 100^loop_depth` (`loop_depth >= 1` first) and
//!    deduplicated canonically across the entire program.
//! 2. **Adaptive Window Widening (`4 -> 8 -> 12 -> 16 -> 24` ops)**:
//!    Supports progressively wider DAG cones across continuous hours-long search cycles so search
//!    never plateaus.
//! 3. **Full `SuperProg` -> `SsaNode` Re-Lowering (`lower_prog_to_ssa_nodes`)**:
//!    Lowers proven ARM64 scalar + NEON [`SuperProg`]s cleanly back into typed [`SsaNode`] sequences
//!    that `concorde-opt`'s `isel.rs` fuses directly into native Apple Silicon instructions, with a
//!    built-in CPU bank verifier (`verify_lowered_ssa_nodes`).
//! 4. **Hours-Scalable [`PortfolioRunner`]**:
//!    Orchestrates `LemmaDb -> Guided E-Graph -> GPU/CPU Obs-Equiv -> Continuous Multi-Engine Loop`
//!    (UCB1 hot-cone bandit, PUCT MCTS + Parallel Tempering STOKE + Algebraic Constant Synth ->
//!    CEGIS SAT Prover -> Dynamic E-Graph Lemma Feedback -> Live `MAP_JIT` Cycle-Counter Oracle ->
//!    30s Lemma DB Checkpoints + `SIGINT` Graceful Stop + Live Stderr Progress Ticker).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use concorde_cpu::{FxMap, FxSet};

use crate::bench_oracle::{BenchOracle, OracleConfig, is_hardware_oracle_supported};
use crate::egraph::{self, LearnedLemma, SaturationCfg};
use crate::exotic_isa::{
    ChipCostModel, ExoticCond, ExoticDagProg, ExoticEGraph, ExoticInst, ExoticOp, ExoticProg, TargetProfile,
    fast_prefilter_super_prog, try_superopt_exotic, try_superopt_exotic_dag, unpack_bf_imm, unpack_ccmp_imm,
    unpack_lea_imm,
};
use crate::gpu_eval::{Evaluator, SharedEvaluator, gpu_disabled_by_env, twin_by_env};
use crate::isa::{
    AppleCost, AppleCostModel, MAX_SUPER_INPUTS, MAX_SUPER_OPS, SuperArch, SuperInst, SuperOp, SuperProg,
    SuperType, Val128, VecBank, eval_prog_cpu, matches_bank,
};
use crate::lemma_db::{CheckpointManager, LemmaDb, LemmaEntry, LemmaSource};
use crate::mcts::{MctsCfg, search_mcts_with_gpu};
use crate::obs_equiv::{ObsEquivCfg, search_obs_equiv_with_gpu};
use crate::prover::Until;
use crate::stoke_pt::{StokePtCfg, search_stoke_pt_with_gpu};
pub use crate::synth::ConeFeatures;
use crate::synth::{SuperProveResult, prove_super_equiv_tiered, synthesize_algebraic};

// ---------------------------------------------------------------------------
// 1. Cycle-Free SSA IR Mirror (`concorde_opt::ir::Inst` 1-to-1)
// ---------------------------------------------------------------------------

/// SSA value identifier mirroring `concorde_opt::ir::Val`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SsaVal(pub u32);

/// SSA value type subset relevant to pure scalar + 128-bit NEON superoptimization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SsaTy {
    I8,
    I16,
    I32,
    I64,
    V128,
    Other,
}

impl SsaTy {
    #[inline]
    pub const fn to_super(self) -> Option<SuperType> {
        match self {
            Self::I8 => Some(SuperType::I8),
            Self::I16 => Some(SuperType::I16),
            Self::I32 => Some(SuperType::I32),
            Self::I64 => Some(SuperType::I64),
            Self::V128 => Some(SuperType::V128),
            Self::Other => None,
        }
    }

    #[inline]
    pub const fn from_super(ty: SuperType) -> Self {
        match ty {
            SuperType::I8 => Self::I8,
            SuperType::I16 => Self::I16,
            SuperType::I32 => Self::I32,
            SuperType::I64 => Self::I64,
            SuperType::V128 => Self::V128,
        }
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            Self::I8 => 8,
            Self::I16 => 16,
            Self::I32 => 32,
            Self::I64 => 64,
            Self::V128 => 128,
            Self::Other => 0,
        }
    }

    #[inline]
    pub const fn mask_u64(self) -> u64 {
        match self {
            Self::I8 => 0xFF,
            Self::I16 => 0xFFFF,
            Self::I32 => 0xFFFF_FFFF,
            _ => u64::MAX,
        }
    }
}

/// Integer binary op mirroring `concorde_opt::ir::IntBinOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SsaBinOp {
    Add,
    Sub,
    Mul,
    UDiv,
    SDiv,
    URem,
    SRem,
    And,
    Or,
    Xor,
    Shl,
    LShr,
    AShr,
    MulHU,
    MulHS,
    Ror,
}

/// Integer unary op mirroring `concorde_opt::ir::IntUnOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SsaUnOp {
    Neg,
    Not,
    Clz,
    Rbit,
    Bswap,
    Popcnt,
}

/// Integer compare predicate mirroring `concorde_opt::ir::ICmpOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SsaICmpOp {
    Eq,
    Ne,
    ULt,
    ULe,
    UGt,
    UGe,
    SLt,
    SLe,
    SGt,
    SGe,
}

/// NEON vector lane element type mirroring `concorde_opt::ir::VecElem`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SsaVecElem {
    I8,
    I16,
    I32,
    I64,
    Other,
}

/// NEON binary op mirroring integer subset of `concorde_opt::ir::VecBinOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SsaVecBinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    MinS,
    MaxS,
    MinU,
    MaxU,
    CmEq,
    CmGtS,
    CmLtS,
    CmGtU,
    Other,
}

/// NEON unary op mirroring `concorde_opt::ir::VecUnOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SsaVecUnOp {
    Abs,
    Neg,
    Not,
    Popcnt,
    ShlImm(u8),
    SShrImm(u8),
    UShrImm(u8),
}

/// Compact pure SSA instruction mirror (non-pure instructions map to [`SsaNode::Opaque`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SsaNode {
    Const { dst: SsaVal, ty: SsaTy, val: u64 },
    Const128 { dst: SsaVal, lo: u64, hi: u64 },
    Copy { dst: SsaVal, ty: SsaTy, src: SsaVal },
    IntBin { dst: SsaVal, ty: SsaTy, op: SsaBinOp, lhs: SsaVal, rhs: SsaVal },
    IntBinImm { dst: SsaVal, ty: SsaTy, op: SsaBinOp, lhs: SsaVal, imm: u64 },
    IntUn { dst: SsaVal, ty: SsaTy, op: SsaUnOp, src: SsaVal },
    /// Scaled pointer/address index: `dst = base + (idx << scale)` (`I64`, `scale in 0..=4`).
    PtrIdx { dst: SsaVal, base: SsaVal, idx: SsaVal, scale: u8 },
    MAdd { dst: SsaVal, ty: SsaTy, lhs: SsaVal, rhs: SsaVal, acc: SsaVal, is_sub: bool },
    ICmp { dst: SsaVal, ty: SsaTy, op: SsaICmpOp, lhs: SsaVal, rhs: SsaVal },
    ICmpImm { dst: SsaVal, ty: SsaTy, op: SsaICmpOp, lhs: SsaVal, imm: u64 },
    Select { dst: SsaVal, ty: SsaTy, cond: SsaVal, tval: SsaVal, fval: SsaVal },
    ZExt { dst: SsaVal, dst_ty: SsaTy, src_ty: SsaTy, src: SsaVal },
    SExt { dst: SsaVal, dst_ty: SsaTy, src_ty: SsaTy, src: SsaVal },
    Trunc { dst: SsaVal, dst_ty: SsaTy, src_ty: SsaTy, src: SsaVal },
    VecBin { dst: SsaVal, elem: SsaVecElem, op: SsaVecBinOp, lhs: SsaVal, rhs: SsaVal },
    VecUn { dst: SsaVal, elem: SsaVecElem, op: SsaVecUnOp, src: SsaVal },
    VecBsl { dst: SsaVal, mask: SsaVal, tval: SsaVal, fval: SsaVal },
    VecReduceAdd { dst: SsaVal, dst_ty: SsaTy, elem: SsaVecElem, vec: SsaVal },
    /// Side-effecting, floating-point, memory, or control instruction (acts as a cone boundary).
    Opaque { dst: Option<SsaVal>, uses: Vec<SsaVal> },
}

impl SsaNode {
    #[inline]
    pub fn dst(&self) -> Option<SsaVal> {
        match *self {
            Self::Const { dst, .. }
            | Self::Const128 { dst, .. }
            | Self::Copy { dst, .. }
            | Self::IntBin { dst, .. }
            | Self::IntBinImm { dst, .. }
            | Self::IntUn { dst, .. }
            | Self::PtrIdx { dst, .. }
            | Self::MAdd { dst, .. }
            | Self::ICmp { dst, .. }
            | Self::ICmpImm { dst, .. }
            | Self::Select { dst, .. }
            | Self::ZExt { dst, .. }
            | Self::SExt { dst, .. }
            | Self::Trunc { dst, .. }
            | Self::VecBin { dst, .. }
            | Self::VecUn { dst, .. }
            | Self::VecBsl { dst, .. }
            | Self::VecReduceAdd { dst, .. } => Some(dst),
            Self::Opaque { dst, .. } => dst,
        }
    }

    #[inline]
    pub fn dst_ty(&self) -> SsaTy {
        match *self {
            Self::Const { ty, .. }
            | Self::Copy { ty, .. }
            | Self::IntBin { ty, .. }
            | Self::IntBinImm { ty, .. }
            | Self::IntUn { ty, .. }
            | Self::MAdd { ty, .. }
            | Self::Select { ty, .. } => ty,
            Self::PtrIdx { .. } => SsaTy::I64,
            Self::Const128 { .. } | Self::VecBin { .. } | Self::VecUn { .. } | Self::VecBsl { .. } => SsaTy::V128,
            Self::ICmp { .. } | Self::ICmpImm { .. } => SsaTy::I8,
            Self::ZExt { dst_ty, .. }
            | Self::SExt { dst_ty, .. }
            | Self::Trunc { dst_ty, .. }
            | Self::VecReduceAdd { dst_ty, .. } => dst_ty,
            Self::Opaque { .. } => SsaTy::Other,
        }
    }

    pub fn for_each_use(&self, mut f: impl FnMut(SsaVal)) {
        match self {
            Self::Const { .. } | Self::Const128 { .. } => {}
            Self::Copy { src, .. }
            | Self::IntBinImm { lhs: src, .. }
            | Self::IntUn { src, .. }
            | Self::ICmpImm { lhs: src, .. }
            | Self::ZExt { src, .. }
            | Self::SExt { src, .. }
            | Self::Trunc { src, .. }
            | Self::VecUn { src, .. }
            | Self::VecReduceAdd { vec: src, .. } => f(*src),
            Self::IntBin { lhs, rhs, .. }
            | Self::PtrIdx { base: lhs, idx: rhs, .. }
            | Self::ICmp { lhs, rhs, .. }
            | Self::VecBin { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            Self::MAdd { lhs, rhs, acc, .. } => {
                f(*lhs);
                f(*rhs);
                f(*acc);
            }
            Self::Select { cond, tval, fval, .. } => {
                f(*cond);
                f(*tval);
                f(*fval);
            }
            Self::VecBsl { mask, tval, fval, .. } => {
                f(*mask);
                f(*tval);
                f(*fval);
            }
            Self::Opaque { uses, .. } => {
                for &u in uses {
                    f(u);
                }
            }
        }
    }
}

/// View of one basic block inside an `SsaFn` passed to cone extraction.
#[derive(Clone, Debug)]
pub struct SsaBlockView {
    pub block_id: u32,
    pub loop_depth: u8,
    pub insts: Vec<SsaNode>,
    /// Values consumed by the block's terminator or successor `Phi` nodes (prevents eliding live roots).
    pub term_uses: Vec<SsaVal>,
}

/// View of one function passed to cone extraction.
#[derive(Clone, Debug)]
pub struct SsaFnView {
    pub func_id: u32,
    pub is_cold: bool,
    /// Whole-program loop-weighted call-site heat (`0` for uncalled/leaf root, higher for hot loop-called helpers).
    pub call_heat: u32,
    pub val_tys: Vec<SsaTy>,
    pub blocks: Vec<SsaBlockView>,
}

// ---------------------------------------------------------------------------
// 2. Hot-Loop Prioritized DAG Cone Extraction & Deduplication
// ---------------------------------------------------------------------------

/// Concrete occurrence of a canonical DAG cone inside a specific function/block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConeSite {
    pub func_id: u32,
    pub block_id: u32,
    pub loop_depth: u8,
    pub weight: u64,
    /// Root instruction index within `block.insts`.
    pub root_inst_idx: usize,
    /// SSA value produced by the cone root (to be replaced by the lowered [`SuperProg`] output).
    pub root_val: SsaVal,
    /// Root value's exact SSA type.
    pub root_ty: SsaTy,
    /// Ordered live-in SSA values matching virtual registers `0..n_inputs` of the [`SuperProg`].
    pub live_ins: Vec<SsaVal>,
    /// Sorted indices into `block.insts` belonging to this cone.
    pub covered_insts: Vec<usize>,
}

/// Deduplicated canonical hot DAG cone ready for portfolio superoptimization.
#[derive(Clone, Debug)]
pub struct HotCone {
    /// Canonical hash of `(orig_prog.ty, orig_prog.canonical_hash())`.
    pub key: u64,
    /// Original extracted (DCE-cleaned) [`SuperProg`].
    pub orig: SuperProg,
    /// Baseline Apple Silicon cost of `orig`.
    pub orig_cost: AppleCost,
    /// Maximum `loop_depth` across all sites matching this cone.
    pub max_loop_depth: u8,
    /// Sum of `100^loop_depth` across all matching sites (used for priority & UCB1 scheduling).
    pub total_weight: u64,
    /// All concrete sites across the whole module sharing this exact canonical cone.
    pub sites: Vec<ConeSite>,
}

/// Patch returned for each concrete [`ConeSite`] whose canonical cone was improved and formally proven.
#[derive(Clone, Debug)]
pub struct SsaConePatch {
    pub site: ConeSite,
    /// Original canonical [`SuperProg`] before rewriting (enables parametric constant lemma generalization).
    pub orig: SuperProg,
    /// Proven replacement [`SuperProg`].
    pub replacement: SuperProg,
    /// Ready-to-splice [`SsaNode`] sequence (fresh values allocated starting at `next_val`, ending at `out_val`).
    pub nodes: Vec<SsaNode>,
    /// Final SSA value producing the equivalent root result.
    pub out_val: SsaVal,
    pub cost_before: AppleCost,
    pub cost_after: AppleCost,
    /// Engine name that discovered the winning rewrite (e.g. `"lemma_db"`, `"egraph"`, `"obs_equiv"`, `"mcts"`, `"stoke_pt"`, `"synth"`, `"oracle"`).
    pub discovered_by: &'static str,
}

/// Loop-depth³ hot-cone weight (`1 << (loop_depth * 3).min(12)`):
/// `depth 0 -> 1`, `depth 1 -> 8`, `depth 2 -> 64`, `depth 3 -> 512`, `depth >= 4 -> 4096`.
#[inline]
pub fn loop_weight(loop_depth: u8) -> u64 {
    1u64 << ((loop_depth as u32).saturating_mul(3).min(12))
}

/// Computes exact natural-loop nesting depths for a CFG given `n_blocks` and outgoing successor lists
/// `succs[b]` (entry block = `0`), via iterative dominator sets + backedge natural-loop collection.
pub fn compute_loop_depths(n_blocks: usize, succs: &[Vec<usize>]) -> Vec<u8> {
    if n_blocks == 0 {
        return Vec::new();
    }
    let n = n_blocks.min(succs.len());
    // 1. Reachability from entry 0 + predecessor lists.
    let mut reach = vec![false; n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut stack = vec![0usize];
    reach[0] = true;
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            if v < n {
                preds[v].push(u);
                if !reach[v] {
                    reach[v] = true;
                    stack.push(v);
                }
            }
        }
    }

    // 2. Bitset dominator fixed point (compact `u64` words; O(N * words) for typical functions).
    let words = n.div_ceil(64);
    let mut dom: Vec<Vec<u64>> = vec![vec![u64::MAX; words]; n];
    dom[0].fill(0);
    dom[0][0] = 1;
    let mut changed = true;
    let mut tmp = vec![0u64; words];
    while changed {
        changed = false;
        for b in 1..n {
            if !reach[b] || preds[b].is_empty() {
                continue;
            }
            tmp.fill(u64::MAX);
            for &p in &preds[b] {
                if !reach[p] {
                    continue;
                }
                for w in 0..words {
                    tmp[w] &= dom[p][w];
                }
            }
            tmp[b / 64] |= 1u64 << (b % 64);
            if tmp != dom[b] {
                dom[b].copy_from_slice(&tmp);
                changed = true;
            }
        }
    }

    let dominates = |h: usize, u: usize| -> bool { (dom[u][h / 64] & (1u64 << (h % 64))) != 0 };

    // 3. Group backedges `(u -> h)` by header `h` so multi-latch loops count once per nesting level.
    let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::new();
    for u in 0..n {
        if !reach[u] {
            continue;
        }
        for &h in &succs[u] {
            if h < n && reach[h] && dominates(h, u) {
                latches_by_header.entry(h).or_default().push(u);
            }
        }
    }

    let mut depths = vec![0u8; n_blocks];
    let mut in_loop = vec![false; n];
    let mut work = Vec::new();
    for (h, latches) in latches_by_header {
        in_loop.fill(false);
        work.clear();
        in_loop[h] = true;
        for u in latches {
            if !in_loop[u] {
                in_loop[u] = true;
                work.push(u);
            }
        }
        while let Some(x) = work.pop() {
            for &p in &preds[x] {
                if reach[p] && !in_loop[p] {
                    in_loop[p] = true;
                    work.push(p);
                }
            }
        }
        for b in 0..n {
            if in_loop[b] {
                depths[b] = depths[b].saturating_add(1);
            }
        }
    }
    depths
}

/// Annotates `f.blocks[..].loop_depth` from explicit CFG successor lists (taking `max(existing, computed)`).
pub fn annotate_fn_loop_depths(f: &mut SsaFnView, succs: &[Vec<usize>]) {
    let depths = compute_loop_depths(succs.len(), succs);
    for blk in &mut f.blocks {
        if let Some(&d) = depths.get(blk.block_id as usize) {
            blk.loop_depth = blk.loop_depth.max(d);
        }
    }
}

/// Returns `true` if `node` can be lifted soundly into a [`SuperProg`] of type `cone_ty` without traps.
fn can_lift_node(node: &SsaNode, cone_ty: SuperType, known_consts: &FxMap<SsaVal, u64>) -> bool {
    match node {
        SsaNode::Const { ty, .. } => ty.to_super() == Some(cone_ty) && cone_ty.is_scalar(),
        SsaNode::Const128 { .. } => cone_ty == SuperType::V128,
        SsaNode::Copy { ty, .. } => ty.to_super() == Some(cone_ty),
        SsaNode::IntBin { ty, op, rhs, .. } => {
            if ty.to_super() != Some(cone_ty) || !cone_ty.is_scalar() {
                return false;
            }
            match op {
                // Only lift division/remainder when the divisor is a known non-zero constant (prevents
                // trapping div-by-zero / `MIN / -1` semantic mismatch vs ARM64 total `udiv`/`sdiv`).
                SsaBinOp::UDiv | SsaBinOp::URem => {
                    known_consts.get(rhs).is_some_and(|&d| (d & ty.mask_u64()) != 0)
                }
                SsaBinOp::SDiv | SsaBinOp::SRem => known_consts.get(rhs).is_some_and(|&d| {
                    let m = ty.mask_u64();
                    let dm = d & m;
                    dm != 0 && dm != m // neither 0 nor -1
                }),
                _ => true,
            }
        }
        SsaNode::IntBinImm { ty, op, imm, .. } => {
            if ty.to_super() != Some(cone_ty) || !cone_ty.is_scalar() {
                return false;
            }
            match op {
                SsaBinOp::UDiv | SsaBinOp::URem => (*imm & ty.mask_u64()) != 0,
                SsaBinOp::SDiv | SsaBinOp::SRem => {
                    let m = ty.mask_u64();
                    let dm = *imm & m;
                    dm != 0 && dm != m
                }
                _ => true,
            }
        }
        SsaNode::IntUn { ty, .. } => ty.to_super() == Some(cone_ty) && cone_ty.is_scalar(),
        SsaNode::PtrIdx { scale, .. } => cone_ty == SuperType::I64 && *scale <= 4,
        SsaNode::MAdd { ty, .. } => ty.to_super() == Some(cone_ty) && cone_ty.is_scalar(),
        SsaNode::ICmp { ty, .. } | SsaNode::ICmpImm { ty, .. } => {
            // Only lift comparisons matching the cone's scalar width (so `SuperProg` types stay uniform).
            ty.to_super() == Some(cone_ty) && cone_ty.is_scalar()
        }
        SsaNode::Select { ty, .. } => ty.to_super() == Some(cone_ty) && cone_ty.is_scalar(),
        SsaNode::ZExt { dst_ty, src_ty, .. } | SsaNode::SExt { dst_ty, src_ty, .. } => {
            dst_ty.to_super() == Some(cone_ty) && src_ty.to_super().is_some_and(SuperType::is_scalar)
        }
        SsaNode::Trunc { dst_ty, src_ty, .. } => {
            dst_ty.to_super() == Some(cone_ty) && src_ty.to_super().is_some_and(SuperType::is_scalar)
        }
        SsaNode::VecBin { elem, op, .. } => {
            cone_ty == SuperType::V128 && map_vec_bin(*elem, *op).is_some()
        }
        SsaNode::VecUn { elem, op, .. } => {
            cone_ty == SuperType::V128 && map_vec_un(*elem, *op).is_some()
        }
        SsaNode::VecBsl { .. } => cone_ty == SuperType::V128,
        SsaNode::VecReduceAdd { .. } | SsaNode::Opaque { .. } => false,
    }
}

fn map_vec_bin(elem: SsaVecElem, op: SsaVecBinOp) -> Option<(SuperOp, bool)> {
    // Returns `(SuperOp, swap_operands)`.
    use SsaVecBinOp as B;
    use SsaVecElem as E;
    match (elem, op) {
        (_, B::And) => Some((SuperOp::VecAnd, false)),
        (_, B::Or) => Some((SuperOp::VecOr, false)),
        (_, B::Xor) => Some((SuperOp::VecXor, false)),
        (E::I8, B::Add) => Some((SuperOp::VecAdd16B, false)),
        (E::I16, B::Add) => Some((SuperOp::VecAdd8H, false)),
        (E::I32, B::Add) => Some((SuperOp::VecAdd4S, false)),
        (E::I64, B::Add) => Some((SuperOp::VecAdd2D, false)),
        (E::I8, B::Sub) => Some((SuperOp::VecSub16B, false)),
        (E::I16, B::Sub) => Some((SuperOp::VecSub8H, false)),
        (E::I32, B::Sub) => Some((SuperOp::VecSub4S, false)),
        (E::I64, B::Sub) => Some((SuperOp::VecSub2D, false)),
        (E::I16, B::Mul) => Some((SuperOp::VecMul8H, false)),
        (E::I32, B::Mul) => Some((SuperOp::VecMul4S, false)),
        (E::I8, B::MinS) => Some((SuperOp::VecSMin16B, false)),
        (E::I8, B::MaxS) => Some((SuperOp::VecSMax16B, false)),
        (E::I8, B::MinU) => Some((SuperOp::VecUMin16B, false)),
        (E::I8, B::MaxU) => Some((SuperOp::VecUMax16B, false)),
        (E::I32, B::MinS) => Some((SuperOp::VecSMin4S, false)),
        (E::I32, B::MaxS) => Some((SuperOp::VecSMax4S, false)),
        (E::I32, B::MinU) => Some((SuperOp::VecUMin4S, false)),
        (E::I32, B::MaxU) => Some((SuperOp::VecUMax4S, false)),
        (E::I8, B::CmEq) => Some((SuperOp::VecCmEq16B, false)),
        (E::I32, B::CmEq) => Some((SuperOp::VecCmEq4S, false)),
        (E::I32, B::CmGtS) => Some((SuperOp::VecCmGt4S, false)),
        (E::I64, B::CmGtS) => Some((SuperOp::VecCmGt2D, false)),
        (E::I32, B::CmLtS) => Some((SuperOp::VecCmGt4S, true)),
        (E::I64, B::CmLtS) => Some((SuperOp::VecCmGt2D, true)),
        _ => None,
    }
}

fn map_vec_un(elem: SsaVecElem, op: SsaVecUnOp) -> Option<(SuperOp, u64)> {
    use SsaVecElem as E;
    use SsaVecUnOp as U;
    match (elem, op) {
        (_, U::Not) => Some((SuperOp::VecNot, 0)),
        (E::I8, U::Popcnt) => Some((SuperOp::VecCnt, 0)),
        (E::I32, U::Abs) => Some((SuperOp::VecAbs4S, 0)),
        (E::I64, U::Abs) => Some((SuperOp::VecAbs2D, 0)),
        (E::I32, U::ShlImm(s)) => Some((SuperOp::VecShl4S, s as u64)),
        (E::I32, U::UShrImm(s)) => Some((SuperOp::VecUShr4S, s as u64)),
        (E::I32, U::SShrImm(s)) => Some((SuperOp::VecSShr4S, s as u64)),
        (E::I64, U::ShlImm(s)) => Some((SuperOp::VecShl2D, s as u64)),
        _ => None,
    }
}

fn map_bin_op(op: SsaBinOp) -> SuperOp {
    match op {
        SsaBinOp::Add => SuperOp::Add,
        SsaBinOp::Sub => SuperOp::Sub,
        SsaBinOp::Mul => SuperOp::Mul,
        SsaBinOp::UDiv => SuperOp::UDiv,
        SsaBinOp::SDiv => SuperOp::SDiv,
        SsaBinOp::URem => SuperOp::URem,
        SsaBinOp::SRem => SuperOp::SRem,
        SsaBinOp::And => SuperOp::And,
        SsaBinOp::Or => SuperOp::Or,
        SsaBinOp::Xor => SuperOp::Xor,
        SsaBinOp::Shl => SuperOp::Shl,
        SsaBinOp::LShr => SuperOp::LShr,
        SsaBinOp::AShr => SuperOp::AShr,
        SsaBinOp::MulHU => SuperOp::UMulH,
        SsaBinOp::MulHS => SuperOp::SMulH,
        SsaBinOp::Ror => SuperOp::Ror,
    }
}

fn map_bin_imm_op(op: SsaBinOp) -> Option<SuperOp> {
    match op {
        SsaBinOp::Add => Some(SuperOp::AddImm),
        SsaBinOp::Sub => Some(SuperOp::SubImm),
        SsaBinOp::And => Some(SuperOp::AndImm),
        SsaBinOp::Or => Some(SuperOp::OrImm),
        SsaBinOp::Xor => Some(SuperOp::XorImm),
        SsaBinOp::Shl => Some(SuperOp::ShlImm),
        SsaBinOp::LShr => Some(SuperOp::LShrImm),
        SsaBinOp::AShr => Some(SuperOp::AShrImm),
        SsaBinOp::Ror => Some(SuperOp::RorImm),
        _ => None,
    }
}

fn map_icmp_op(op: SsaICmpOp) -> (SuperOp, bool) {
    // Returns `(SuperOp, swap_operands)`.
    match op {
        SsaICmpOp::Eq => (SuperOp::ICmpEq, false),
        SsaICmpOp::Ne => (SuperOp::ICmpNe, false),
        SsaICmpOp::ULt => (SuperOp::ICmpULt, false),
        SsaICmpOp::ULe => (SuperOp::ICmpULe, false),
        SsaICmpOp::UGt => (SuperOp::ICmpULt, true),
        SsaICmpOp::UGe => (SuperOp::ICmpULe, true),
        SsaICmpOp::SLt => (SuperOp::ICmpSLt, false),
        SsaICmpOp::SLe => (SuperOp::ICmpSLe, false),
        SsaICmpOp::SGt => (SuperOp::ICmpSLt, true),
        SsaICmpOp::SGe => (SuperOp::ICmpSLe, true),
    }
}

/// Computes function-wide SSA value use counts across all blocks and terminators of `f`.
fn compute_fn_use_counts(f: &SsaFnView) -> Vec<u32> {
    let mut counts = vec![0u32; f.val_tys.len()];
    for blk in &f.blocks {
        for inst in &blk.insts {
            inst.for_each_use(|u| {
                if let Some(c) = counts.get_mut(u.0 as usize) {
                    *c = c.saturating_add(1);
                }
            });
        }
        for &u in &blk.term_uses {
            if let Some(c) = counts.get_mut(u.0 as usize) {
                *c = c.saturating_add(1);
            }
        }
    }
    counts
}

/// Extracts and deduplicates hot-loop-prioritized scalar & 128-bit NEON DAG cones up to `max_ops`
/// (clamped to `2..=MAX_SUPER_OPS`) across `fns`, sorted by descending `(max_loop_depth, total_weight)`.
pub fn extract_hot_cones(
    fns: &[SsaFnView],
    max_ops: usize,
    cost_model: AppleCostModel,
) -> Vec<HotCone> {
    let max_ops = max_ops.clamp(2, MAX_SUPER_OPS);
    let mut by_key: FxMap<u64, usize> = FxMap::default();
    let mut cones: Vec<HotCone> = Vec::new();

    if fns.len() >= 128 {
        let chunk_sz = 64usize;
        let n_chunks = fns.len().div_ceil(chunk_sz);
        let slots: Vec<Mutex<Vec<HotCone>>> = (0..n_chunks).map(|_| Mutex::new(Vec::new())).collect();
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, 2, |ci| {
            let lo = ci * chunk_sz;
            let hi = (lo + chunk_sz).min(fns.len());
            let mut local_by_key: FxMap<u64, usize> = FxMap::default();
            let mut local_cones: Vec<HotCone> = Vec::new();
            for f in &fns[lo..hi] {
                if f.is_cold {
                    continue;
                }
                let fn_uses = compute_fn_use_counts(f);
                for blk in &f.blocks {
                    extract_block_cones(f, blk, &fn_uses, max_ops, cost_model, &mut local_by_key, &mut local_cones);
                }
            }
            *slots[ci].lock().unwrap_or_else(|e| e.into_inner()) = local_cones;
        });
        for slot in slots {
            for lc in slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
                if let Some(&idx) = by_key.get(&lc.key)
                    && cones[idx].orig == lc.orig
                {
                    let entry = &mut cones[idx];
                    entry.max_loop_depth = entry.max_loop_depth.max(lc.max_loop_depth);
                    entry.total_weight = entry.total_weight.saturating_add(lc.total_weight);
                    entry.sites.extend(lc.sites);
                } else {
                    let idx = cones.len();
                    by_key.entry(lc.key).or_insert(idx);
                    cones.push(lc);
                }
            }
        }
    } else {
        for f in fns {
            if f.is_cold {
                continue;
            }
            let fn_uses = compute_fn_use_counts(f);
            for blk in &f.blocks {
                extract_block_cones(f, blk, &fn_uses, max_ops, cost_model, &mut by_key, &mut cones);
            }
        }
    }

    // Prioritize hot-loop cones (`loop_depth >= 1`) first, then total loop_depth³ * fan-in weight,
    // then site count, max loop depth, and baseline cost so high-fan-in hot loop idioms dominate the GPU budget!
    cones.sort_by(|a, b| {
        let la = a.max_loop_depth > 0;
        let lb = b.max_loop_depth > 0;
        lb.cmp(&la)
            .then_with(|| b.total_weight.cmp(&a.total_weight))
            .then_with(|| b.sites.len().cmp(&a.sites.len()))
            .then_with(|| b.max_loop_depth.cmp(&a.max_loop_depth))
            .then_with(|| b.orig_cost.score.cmp(&a.orig_cost.score))
            .then_with(|| a.key.cmp(&b.key))
    });
    cones
}

fn extract_block_cones(
    f: &SsaFnView,
    blk: &SsaBlockView,
    fn_uses: &[u32],
    max_ops: usize,
    cost_model: AppleCostModel,
    by_key: &mut FxMap<u64, usize>,
    cones: &mut Vec<HotCone>,
) {
    let n = blk.insts.len();
    if n < 2 {
        return;
    }
    // Wave 120: 10ns zero-alloc pre-scan skips load/store/call glue blocks with `< 2` non-opaque/non-copy ops!
    let mut pure_ops = 0usize;
    for inst in &blk.insts {
        if !matches!(inst, SsaNode::Opaque { .. } | SsaNode::Copy { .. }) {
            pure_ops += 1;
            if pure_ops >= 2 {
                break;
            }
        }
    }
    if pure_ops < 2 {
        return;
    }

    // Fast FxMap local value maps + flat `claimed_roots` bool vec (5x-10x faster than SipHash HashMap/HashSet).
    let mut def_idx: FxMap<SsaVal, usize> = FxMap::with_capacity_and_hasher(n, Default::default());
    let mut use_count: FxMap<SsaVal, u32> = FxMap::with_capacity_and_hasher(n, Default::default());
    let mut known_consts: FxMap<SsaVal, u64> = FxMap::default();
    let mut opaque_sink: FxSet<SsaVal> = FxSet::default();

    for (idx, inst) in blk.insts.iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_idx.insert(d, idx);
            if let SsaNode::Const { val, .. } = *inst {
                known_consts.insert(d, val);
            }
        }
        let is_opaque = matches!(inst, SsaNode::Opaque { .. });
        inst.for_each_use(|u| {
            *use_count.entry(u).or_insert(0) += 1;
            if is_opaque {
                opaque_sink.insert(u);
            }
        });
    }
    for &u in &blk.term_uses {
        *use_count.entry(u).or_insert(0) += 1;
    }

    // Wave 105: Sharp hot-loop priority gradient capped at `loop_depth.min(2)` (`1 / 16 / 256`) multiplied
    // by `(1 + call_heat.min(128))` so hot depth-1 loops (`intern_ty`/`intern_predicate`/`Sharded`, `16*129 = 2,064`)
    // beat obscure uncalled depth-3/4 parsers (`256*1 = 256`) by 8x AND depth-2 inner loops (`16,640+`) by 65x!
    let base_weight = 1u64 << (blk.loop_depth.min(2) * 4);

    // Walk backward from potential cone roots (skipping pure single-use nodes already subsumed by a wider cone).
    let mut claimed_roots = vec![false; n];
    for root_idx in (0..n).rev() {
        if claimed_roots[root_idx] {
            continue;
        }
        let root = &blk.insts[root_idx];
        let Some(root_val) = root.dst() else { continue };
        // Use operand comparison width for `ICmp`/`ICmpImm` roots (`I16`/`I32`/`I64`) instead of `I8`,
        // unlocking SwissTable SWAR, Lemire divisibility, bit-test, and range/tag cones feeding `BrIf`!
        let root_ty = match *root {
            SsaNode::ICmp { ty, .. } | SsaNode::ICmpImm { ty, .. } => ty,
            _ => root.dst_ty(),
        };
        let Some(cone_ty) = root_ty.to_super() else { continue };
        // Skip trivial leaf constants or copies as standalone roots.
        if matches!(root, SsaNode::Const { .. } | SsaNode::Const128 { .. } | SsaNode::Copy { .. }) {
            continue;
        }
        if !can_lift_node(root, cone_ty, &known_consts) {
            continue;
        }

        // BFS backward from `root_idx` collecting a pure intra-block DAG cone up to `max_ops` ops & `MAX_SUPER_INPUTS` inputs.
        let Some((prog, live_ins, covered)) =
            grow_cone(f, blk, root_idx, cone_ty, max_ops, &def_idx, &known_consts, &use_count, fn_uses)
        else {
            continue;
        };

        // Wave 103: Canonicalize DAG order + commutative operand order + input slot permutation in lockstep
        // with `live_ins` so structurally isomorphic cones across different functions share ONE canonical
        // `SuperProg`, ONE `cone.key`, and summed cross-function aggregate heat!
        let (cleaned, live_ins) = canonicalize_cone_dag(&prog, &live_ins);
        if cleaned.insts.len() < 2 || !cleaned.is_valid() || is_irreducible_two_op_cone(&cleaned) {
            continue;
        }

        // Mark single-use internal nodes as claimed so we don't redundantly search tiny sub-cones of the same tree.
        for &ci in &covered {
            if ci != root_idx
                && let Some(d) = blk.insts[ci].dst()
                && use_count.get(&d).copied().unwrap_or(0) <= 1
            {
                claimed_roots[ci] = true;
            }
        }

        // Prioritize critical-path address/index/tag/branch/select/SIMD-mux cones (`PtrIdx`/`ICmp`/`Select`/`VecBsl`
        // or feeding `Load`/`Store`) 2x higher, scaled by structural win potential and whole-program call-site heat!
        let is_critical = matches!(
            root,
            SsaNode::PtrIdx { .. }
                | SsaNode::ICmp { .. }
                | SsaNode::ICmpImm { .. }
                | SsaNode::Select { .. }
                | SsaNode::VecBsl { .. }
        ) || opaque_sink.contains(&root_val);
        let crit_mult = if is_critical { 2u64 } else { 1u64 };
        let win_mult = structural_win_potential(&cleaned);
        let heat_mult = 1u64 + (f.call_heat.min(128) as u64);
        let weight = base_weight
            .saturating_mul(crit_mult)
            .saturating_mul(win_mult)
            .saturating_mul(heat_mult);
        let key = cone_dedup_key(&cleaned);
        let site = ConeSite {
            func_id: f.func_id,
            block_id: blk.block_id,
            loop_depth: blk.loop_depth,
            weight,
            root_inst_idx: root_idx,
            root_val,
            root_ty,
            live_ins,
            covered_insts: covered,
        };

        if let Some(&ci) = by_key.get(&key)
            && cones[ci].orig == cleaned
        {
            let entry = &mut cones[ci];
            entry.max_loop_depth = entry.max_loop_depth.max(blk.loop_depth);
            entry.total_weight = entry.total_weight.saturating_add(weight);
            entry.sites.push(site);
        } else {
            let orig_cost = cost_model.cost(&cleaned);
            let ci = cones.len();
            by_key.entry(key).or_insert(ci);
            cones.push(HotCone {
                key,
                orig: cleaned,
                orig_cost,
                max_loop_depth: blk.loop_depth,
                total_weight: weight,
                sites: vec![site],
            });
        }
    }
}

/// Wave 120: Information-theoretic prefilter rejecting provably irreducible 2-op 3-distinct-input scalar
/// ALU cones (`Add`/`Sub`/`And`/`Or` over 3 distinct inputs `(0, 1, 2)` with 0 shared inputs & 0 constants)
/// right at extraction time so `-O3` Stage-1 E-Graph & Metal GPU STOKE focus 100% on cones that CAN win!
/// Note: `Xor` is intentionally excluded (ARM64 `A64Eor3` / ternary boolean fusion can still rewrite 3-input XOR).
#[inline]
fn is_irreducible_two_op_cone(prog: &SuperProg) -> bool {
    if !prog.ty.is_scalar() || prog.insts.len() != 2 || prog.n_inputs != 3 {
        return false;
    }
    let (i0, i1) = (&prog.insts[0], &prog.insts[1]);
    let is_plain_2in_alu = |op: SuperOp| matches!(op, SuperOp::Add | SuperOp::Sub | SuperOp::And | SuperOp::Or);
    if !is_plain_2in_alu(i0.op) || !is_plain_2in_alu(i1.op) || prog.out_reg != 4 {
        return false;
    }
    // `i0` defines reg `3` from 2 distinct inputs; `i1` consumes reg `3` and the remaining 3rd distinct input.
    let mut mask = 0u8;
    for r in [i0.a, i0.b, i1.a, i1.b] {
        if r < 3 {
            let bit = 1u8 << r;
            if (mask & bit) != 0 {
                return false;
            }
            mask |= bit;
        } else if r != 3 {
            return false;
        }
    }
    mask == 0b111
}

/// Estimates structural optimization upside of a cone (`1..=3`) so the 30s Metal GPU budget attacks
/// high-payoff branchless `Select`/`ICmp`, `Mul`/`Div`/`Rem`, NEON `V128`, and bitfield/LEB128/ext cones
/// before irreducible plain ALU chains.
#[inline]
fn structural_win_potential(prog: &SuperProg) -> u64 {
    if prog.ty == SuperType::V128 {
        return 3;
    }
    let mut best = 1u64;
    for inst in &prog.insts {
        match inst.op {
            SuperOp::CSel
            | SuperOp::CSInc
            | SuperOp::CSInv
            | SuperOp::CSNeg
            | SuperOp::MinS
            | SuperOp::MaxS
            | SuperOp::MinU
            | SuperOp::MaxU
            | SuperOp::SatAddU
            | SuperOp::SatSubU
            | SuperOp::SatAddS
            | SuperOp::SatSubS
            | SuperOp::Mul
            | SuperOp::UMulH
            | SuperOp::SMulH
            | SuperOp::UDiv
            | SuperOp::SDiv
            | SuperOp::URem
            | SuperOp::SRem
            | SuperOp::Abs => return 3,
            SuperOp::ICmpEq
            | SuperOp::ICmpNe
            | SuperOp::ICmpULt
            | SuperOp::ICmpULe
            | SuperOp::ICmpSLt
            | SuperOp::ICmpSLe
            | SuperOp::ICmpEq0
            | SuperOp::ICmpSGe0
            | SuperOp::Shl
            | SuperOp::LShr
            | SuperOp::AShr
            | SuperOp::ShlImm
            | SuperOp::LShrImm
            | SuperOp::AShrImm
            | SuperOp::Ror
            | SuperOp::RorImm
            | SuperOp::Extr
            | SuperOp::Ubfx
            | SuperOp::Sbfx
            | SuperOp::Bfi
            | SuperOp::ZExt
            | SuperOp::SExt
            | SuperOp::Trunc
            | SuperOp::AddLsl
            | SuperOp::SubLsl
            | SuperOp::AddLsr
            | SuperOp::SubLsr
            | SuperOp::OrLsr
            | SuperOp::XorLsl
            | SuperOp::XorLsr
            | SuperOp::XorAsr
            | SuperOp::MAdd
            | SuperOp::MSub
            | SuperOp::Clz
            | SuperOp::Ctz
            | SuperOp::Popcnt
            | SuperOp::Rbit
            | SuperOp::Rev16
            | SuperOp::Rev32
            | SuperOp::Rev64 => best = 2,
            _ => {}
        }
    }
    best
}

#[inline]
fn mix64_canon(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Canonicalizes a [`SuperProg`] DAG + its `live_ins` slice in lockstep:
/// 1. Runs `prog.dce()` and computes bottom-up alpha-invariant structural Merkle fingerprints (identical base FP
///    for all inputs; sorted child FPs for commutative binary ops, `MAdd`/`MSub` multiplicands, and `VecEor3`).
/// 2. Traverses from `out_reg` in deterministic canonical post-order DFS, assigning input slots `0..new_n_inputs`
///    in first-encounter DFS order (permuting `live_ins` identically and pruning dead live-ins!).
/// 3. Emits instructions in canonical post-order with canonical commutative operand order.
///
/// Two structurally isomorphic cones from different functions (differing in ValueIds, SSA block ordering, or
/// commutative operand order) produce bit-for-bit identical `SuperProg`s and identical `cone_dedup_key`s!
pub fn canonicalize_cone_dag(prog: &SuperProg, live_ins: &[SsaVal]) -> (SuperProg, Vec<SsaVal>) {
    let p = prog.dce();
    if !p.is_valid() || live_ins.len() < p.n_inputs as usize {
        return (p, live_ins.to_vec());
    }
    let n_in = p.n_inputs as usize;
    let total = n_in + p.insts.len();
    const INPUT_FP: u64 = 0x1111_2222_3333_4444;

    // 1. Bottom-up structural Merkle fingerprints per register (alpha-invariant over input slots):
    //    - `skel_fp`: constant-blind structural shape (opcodes + DAG topology only), used as PRIMARY sort key so
    //      parametric constant variants (`(x << 5) | (x >> 59)` vs `(x << 13) | (x >> 51)`) ALWAYS canonicalize to
    //      the exact same instruction order & match `generalize_parametric_lemmas_bounded` templates!
    //    - `full_fp`: constant-sensitive tie-breaker when two commutative children share the same `skel_fp`
    //      (e.g. `(x & 0x80)` vs `(y & 0x40)`).
    let mut skel_fp = vec![INPUT_FP; total];
    let mut full_fp = vec![INPUT_FP; total];
    for (idx, inst) in p.insts.iter().enumerate() {
        let arity = inst.op.arity();
        let mut hs = mix64_canon(0x517C_C1B7_2722_0A95 ^ (inst.op as u64));
        let mut hf = mix64_canon(0x9E37_79B9_7F4A_7C15 ^ (inst.op as u64));
        if inst.op.uses_imm() {
            hf = mix64_canon(hf ^ inst.imm);
            if inst.op == SuperOp::ConstVec {
                hf = mix64_canon(hf ^ inst.imm_hi);
            }
        }
        match arity {
            0 => {}
            1 => {
                hs = mix64_canon(hs ^ skel_fp[inst.a as usize]);
                hf = mix64_canon(hf ^ full_fp[inst.a as usize]);
            }
            2 => {
                let (sa, sb) = (skel_fp[inst.a as usize], skel_fp[inst.b as usize]);
                let (fa, fb) = (full_fp[inst.a as usize], full_fp[inst.b as usize]);
                let swap = inst.op.is_commutative() && (sb, fb) < (sa, fa);
                let (s0, s1) = if swap { (sb, sa) } else { (sa, sb) };
                let (f0, f1) = if swap { (fb, fa) } else { (fa, fb) };
                hs = mix64_canon(hs ^ s0);
                hs = mix64_canon(hs ^ s1.rotate_left(17));
                hf = mix64_canon(hf ^ f0);
                hf = mix64_canon(hf ^ f1.rotate_left(17));
            }
            _ => {
                let (sa, sb, sc) = (skel_fp[inst.a as usize], skel_fp[inst.b as usize], skel_fp[inst.c as usize]);
                let (fa, fb, fc) = (full_fp[inst.a as usize], full_fp[inst.b as usize], full_fp[inst.c as usize]);
                if matches!(inst.op, SuperOp::MAdd | SuperOp::MSub) {
                    let swap = (sb, fb) < (sa, fa);
                    let (s0, s1) = if swap { (sb, sa) } else { (sa, sb) };
                    let (f0, f1) = if swap { (fb, fa) } else { (fa, fb) };
                    hs = mix64_canon(hs ^ s0);
                    hs = mix64_canon(hs ^ s1.rotate_left(17));
                    hs = mix64_canon(hs ^ sc.rotate_left(33));
                    hf = mix64_canon(hf ^ f0);
                    hf = mix64_canon(hf ^ f1.rotate_left(17));
                    hf = mix64_canon(hf ^ fc.rotate_left(33));
                } else if inst.op == SuperOp::VecEor3 {
                    let mut arr = [(sa, fa), (sb, fb), (sc, fc)];
                    arr.sort_unstable();
                    hs = mix64_canon(hs ^ arr[0].0);
                    hs = mix64_canon(hs ^ arr[1].0.rotate_left(17));
                    hs = mix64_canon(hs ^ arr[2].0.rotate_left(33));
                    hf = mix64_canon(hf ^ arr[0].1);
                    hf = mix64_canon(hf ^ arr[1].1.rotate_left(17));
                    hf = mix64_canon(hf ^ arr[2].1.rotate_left(33));
                } else {
                    hs = mix64_canon(hs ^ sa);
                    hs = mix64_canon(hs ^ sb.rotate_left(17));
                    hs = mix64_canon(hs ^ sc.rotate_left(33));
                    hf = mix64_canon(hf ^ fa);
                    hf = mix64_canon(hf ^ fb.rotate_left(17));
                    hf = mix64_canon(hf ^ fc.rotate_left(33));
                }
            }
        }
        skel_fp[n_in + idx] = hs;
        full_fp[n_in + idx] = hf;
    }

    // 2. Canonical post-order DFS from `p.out_reg` recording input first-encounter order & instruction post-order.
    let mut visited = vec![false; total];
    let mut input_order: Vec<u8> = Vec::with_capacity(n_in);
    let mut inst_order: Vec<usize> = Vec::with_capacity(p.insts.len());

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        r: u8,
        n_in: usize,
        insts: &[SuperInst],
        skel_fp: &[u64],
        full_fp: &[u64],
        visited: &mut [bool],
        input_order: &mut Vec<u8>,
        inst_order: &mut Vec<usize>,
    ) {
        let ru = r as usize;
        if visited[ru] {
            return;
        }
        visited[ru] = true;
        if ru < n_in {
            input_order.push(r);
            return;
        }
        let idx = ru - n_in;
        let inst = insts[idx];
        let child_key = |reg: u8| -> (u64, u64, bool) {
            (skel_fp[reg as usize], full_fp[reg as usize], (reg as usize) >= n_in)
        };
        match inst.op.arity() {
            0 => {}
            1 => dfs(inst.a, n_in, insts, skel_fp, full_fp, visited, input_order, inst_order),
            2 => {
                let (c0, c1) = if inst.op.is_commutative() && child_key(inst.b) < child_key(inst.a) {
                    (inst.b, inst.a)
                } else {
                    (inst.a, inst.b)
                };
                dfs(c0, n_in, insts, skel_fp, full_fp, visited, input_order, inst_order);
                dfs(c1, n_in, insts, skel_fp, full_fp, visited, input_order, inst_order);
            }
            _ => {
                if matches!(inst.op, SuperOp::MAdd | SuperOp::MSub) {
                    let (c0, c1) = if child_key(inst.b) < child_key(inst.a) {
                        (inst.b, inst.a)
                    } else {
                        (inst.a, inst.b)
                    };
                    dfs(c0, n_in, insts, skel_fp, full_fp, visited, input_order, inst_order);
                    dfs(c1, n_in, insts, skel_fp, full_fp, visited, input_order, inst_order);
                    dfs(inst.c, n_in, insts, skel_fp, full_fp, visited, input_order, inst_order);
                } else if inst.op == SuperOp::VecEor3 {
                    let mut arr = [inst.a, inst.b, inst.c];
                    arr.sort_by_key(|&reg| child_key(reg));
                    for reg in arr {
                        dfs(reg, n_in, insts, skel_fp, full_fp, visited, input_order, inst_order);
                    }
                } else {
                    dfs(inst.a, n_in, insts, skel_fp, full_fp, visited, input_order, inst_order);
                    dfs(inst.b, n_in, insts, skel_fp, full_fp, visited, input_order, inst_order);
                    dfs(inst.c, n_in, insts, skel_fp, full_fp, visited, input_order, inst_order);
                }
            }
        }
        inst_order.push(idx);
    }

    dfs(p.out_reg, n_in, &p.insts, &skel_fp, &full_fp, &mut visited, &mut input_order, &mut inst_order);

    // 3. Rebuild canonical `SuperProg` and permuted `new_live_ins` in lockstep.
    let new_n_in = input_order.len() as u8;
    let mut reg_map = vec![0u8; total];
    let mut new_live_ins = Vec::with_capacity(input_order.len());
    let mut new_live_in_types = [p.ty; MAX_SUPER_INPUTS];
    for (new_slot, &old_r) in input_order.iter().enumerate() {
        reg_map[old_r as usize] = new_slot as u8;
        new_live_ins.push(live_ins[old_r as usize]);
        if new_slot < MAX_SUPER_INPUTS {
            new_live_in_types[new_slot] = p.live_in_types[old_r as usize];
        }
    }
    for (new_idx, &old_idx) in inst_order.iter().enumerate() {
        reg_map[n_in + old_idx] = new_n_in + new_idx as u8;
    }

    let mut new_insts = Vec::with_capacity(inst_order.len());
    for &old_idx in &inst_order {
        let old = p.insts[old_idx];
        let mut ni = SuperInst {
            op: old.op,
            a: 0,
            b: 0,
            c: 0,
            imm: if old.op.uses_imm() { old.imm } else { 0 },
            imm_hi: if old.op == SuperOp::ConstVec { old.imm_hi } else { 0 },
        };
        let ord_key = |old_r: u8, new_r: u8| -> (u64, u64, u8) {
            (skel_fp[old_r as usize], full_fp[old_r as usize], new_r)
        };
        match old.op.arity() {
            0 => {}
            1 => {
                ni.a = reg_map[old.a as usize];
            }
            2 => {
                let na = reg_map[old.a as usize];
                let nb = reg_map[old.b as usize];
                if old.op.is_commutative() && ord_key(old.b, nb) < ord_key(old.a, na) {
                    ni.a = nb;
                    ni.b = na;
                } else {
                    ni.a = na;
                    ni.b = nb;
                }
            }
            _ => {
                let na = reg_map[old.a as usize];
                let nb = reg_map[old.b as usize];
                let nc = reg_map[old.c as usize];
                if matches!(old.op, SuperOp::MAdd | SuperOp::MSub) {
                    if ord_key(old.b, nb) < ord_key(old.a, na) {
                        ni.a = nb;
                        ni.b = na;
                    } else {
                        ni.a = na;
                        ni.b = nb;
                    }
                    ni.c = nc;
                } else if old.op == SuperOp::VecEor3 {
                    let mut arr = [
                        (ord_key(old.a, na), na),
                        (ord_key(old.b, nb), nb),
                        (ord_key(old.c, nc), nc),
                    ];
                    arr.sort_unstable();
                    ni.a = arr[0].1;
                    ni.b = arr[1].1;
                    ni.c = arr[2].1;
                } else {
                    ni.a = na;
                    ni.b = nb;
                    ni.c = nc;
                }
            }
        }
        new_insts.push(ni);
    }

    let canon = SuperProg {
        ty: p.ty,
        n_inputs: new_n_in,
        insts: new_insts,
        out_reg: reg_map[p.out_reg as usize],
        live_in_types: new_live_in_types,
    };
    if canon.is_valid() {
        (canon, new_live_ins)
    } else {
        (p, live_ins.to_vec())
    }
}

#[inline]
fn cone_dedup_key(prog: &SuperProg) -> u64 {
    let mut h = prog.canonical_hash();
    h ^= (prog.ty as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (prog.n_inputs as u64) << 48;
    h ^ (h >> 33)
}

#[inline]
fn node_super_ops(node: &SsaNode) -> usize {
    match *node {
        SsaNode::ICmpImm { op, imm, .. } if !(imm == 0 && matches!(op, SsaICmpOp::Eq | SsaICmpOp::SGe)) => 2,
        SsaNode::IntBinImm { op, .. } if map_bin_imm_op(op).is_none() => 2,
        _ => 1,
    }
}

fn is_cheap_clone_node(n: &SsaNode) -> bool {
    matches!(n, SsaNode::Const { .. } | SsaNode::Const128 { .. } | SsaNode::Copy { .. })
}

#[allow(clippy::too_many_arguments)]
fn grow_cone(
    f: &SsaFnView,
    blk: &SsaBlockView,
    root_idx: usize,
    cone_ty: SuperType,
    max_ops: usize,
    def_idx: &FxMap<SsaVal, usize>,
    known_consts: &FxMap<SsaVal, u64>,
    blk_uses: &FxMap<SsaVal, u32>,
    fn_uses: &[u32],
) -> Option<(SuperProg, Vec<SsaVal>, Vec<usize>)> {
    let total_uses = |u: SsaVal| -> u32 {
        let fu = fn_uses.get(u.0 as usize).copied().unwrap_or(0);
        let bu = blk_uses.get(&u).copied().unwrap_or(0);
        fu.max(bu)
    };
    // Wave 114: Track exact `SuperInst` count (`est_ops <= cap <= MAX_SUPER_OPS`) AND atomically pair every
    // `SsaNode::Select` with its same-block `ICmp`/`ICmpImm` `cond` (stopping cleanly before pulling a `Select`
    // whose narrow `I8` `cond` is cross-block/unliftable) so multi-node `clamp`, 3-way `Ord::cmp`, `saturating_*`,
    // and `Span`/`TyFlags` bitfield cones extract completely with ZERO dangling-`I8` `#1881` or overflow aborts!
    let cap = max_ops.clamp(2, MAX_SUPER_OPS);
    let mut selected: Vec<usize> = Vec::with_capacity(cap);
    let mut est_ops = node_super_ops(&blk.insts[root_idx]);
    if est_ops > MAX_SUPER_OPS {
        return None;
    }
    selected.push(root_idx);
    // If the root itself is a `Select` whose `cond` is a same-block liftable `ICmp`/`ICmpImm` of `cone_ty`,
    // pull `cond` FIRST so it can never be stranded at the `cap` boundary!
    if let SsaNode::Select { cond, .. } = blk.insts[root_idx]
        && let Some(&cdi) = def_idx.get(&cond)
        && cdi != root_idx
        && can_lift_node(&blk.insts[cdi], cone_ty, known_consts)
    {
        let cops = node_super_ops(&blk.insts[cdi]);
        if est_ops + cops <= MAX_SUPER_OPS {
            selected.push(cdi);
            est_ops += cops;
        }
    }
    let mut queue_head = 0usize;

    while queue_head < selected.len() && est_ops < cap {
        let cur = selected[queue_head];
        queue_head += 1;
        blk.insts[cur].for_each_use(|u| {
            if est_ops >= cap {
                return;
            }
            let Some(&di) = def_idx.get(&u) else { return };
            if selected.contains(&di) || !can_lift_node(&blk.insts[di], cone_ty, known_consts) {
                return;
            }
            // Wave 133 (`#3972` `hashbrown` 1.34× -> 0.96× fix): Never cross a non-cheap value that has
            // any cross-block live-out use (`fn_uses[u] > blk_uses[u]`) — cloning it inside a rewritten cone
            // would duplicate the entire live-out chain (e.g. `rbit;clz;lsr;add;and;shl;sub` twice per probe!).
            let bu = blk_uses.get(&u).copied().unwrap_or(0);
            if !is_cheap_clone_node(&blk.insts[di]) && total_uses(u) > bu {
                return;
            }
            // Wave 110: Never pull a width-changing `ZExt`/`SExt`/`Trunc` into `selected` when its `src`
            // has a different width (`src_ty != cone_ty`) and would become an illegal narrow/mismatched
            // live-in (`#1881`) — stop BFS cleanly here so the widened `cone_ty` result becomes a valid
            // `cone_ty` live-in instead of aborting the ENTIRE surrounding cone!
            let crosses_width_live_in = match blk.insts[di] {
                SsaNode::ZExt { src, .. } | SsaNode::SExt { src, .. } | SsaNode::Trunc { src, .. } => {
                    let src_is_cone_ty =
                        f.val_tys.get(src.0 as usize).copied().and_then(SsaTy::to_super) == Some(cone_ty);
                    if src_is_cone_ty {
                        false
                    } else {
                        !def_idx.get(&src).is_some_and(|&sdi| can_lift_node(&blk.insts[sdi], cone_ty, known_consts))
                    }
                }
                _ => false,
            };
            if crosses_width_live_in {
                return;
            }
            let di_ops = node_super_ops(&blk.insts[di]);
            // Wave 114: Atomic `Select + narrow cond` pairing! If `di` is a `Select` whose `cond` has a
            // narrower type (`I8 != cone_ty`), either pull `cond` atomically alongside `di` (allowing up to
            // `MAX_SUPER_OPS` so `clamp`/`Ord::cmp`/`saturating_*` never truncate mid-pair!) OR stop BFS
            // cleanly at `di` so `di`'s `cone_ty` result remains a valid `cone_ty` live-in!
            if let SsaNode::Select { cond, .. } = blk.insts[di] {
                let cond_is_cone_ty =
                    f.val_tys.get(cond.0 as usize).copied().and_then(SsaTy::to_super) == Some(cone_ty);
                if !cond_is_cone_ty {
                    let Some(&cdi) = def_idx.get(&cond) else { return };
                    if selected.contains(&cdi) {
                        if est_ops + di_ops <= MAX_SUPER_OPS {
                            selected.push(di);
                            est_ops += di_ops;
                        }
                    } else if can_lift_node(&blk.insts[cdi], cone_ty, known_consts) {
                        let cops = node_super_ops(&blk.insts[cdi]);
                        if est_ops + di_ops + cops <= MAX_SUPER_OPS && est_ops + di_ops <= cap.max(16).min(MAX_SUPER_OPS) {
                            selected.push(di);
                            selected.push(cdi);
                            est_ops += di_ops + cops;
                        }
                    }
                    return;
                }
            }
            if est_ops + di_ops <= cap {
                selected.push(di);
                est_ops += di_ops;
            }
        });
    }
    // Wave 133 (`#3972`): Iteratively prune any non-root, non-cheap node whose SSA value has uses OUTSIDE
    // `selected` (preserving intra-cone diamonds while forbidding external multi-use chain duplication!).
    // Keep narrow `I8` `Select` conditions paired with their `Select` (drop the `Select` too if its narrow cond
    // has external uses), and finally drop any unreachable orphaned nodes no longer feeding `root_idx`.
    loop {
        let mut cone_uses: FxMap<SsaVal, u32> = FxMap::default();
        let mut narrow_cond_vals: FxSet<SsaVal> = FxSet::default();
        for &idx in &selected {
            blk.insts[idx].for_each_use(|u| {
                *cone_uses.entry(u).or_insert(0) += 1;
            });
            if let SsaNode::Select { cond, .. } = blk.insts[idx]
                && f.val_tys.get(cond.0 as usize).copied().and_then(SsaTy::to_super) != Some(cone_ty)
            {
                narrow_cond_vals.insert(cond);
            }
        }
        let mut removed = false;
        selected.retain(|&idx| {
            if idx == root_idx || is_cheap_clone_node(&blk.insts[idx]) {
                return true;
            }
            let Some(d) = blk.insts[idx].dst() else { return true };
            if narrow_cond_vals.contains(&d) {
                return true;
            }
            let in_cone = cone_uses.get(&d).copied().unwrap_or(0);
            if total_uses(d) > in_cone {
                removed = true;
                false
            } else {
                true
            }
        });
        if !removed {
            break;
        }
    }
    // Drop any nodes orphaned after pruning an intermediate multi-use node so `selected` stays a connected root DAG.
    let mut keep_set: FxSet<usize> = FxSet::default();
    let mut work: Vec<usize> = vec![root_idx];
    keep_set.insert(root_idx);
    while let Some(cur) = work.pop() {
        blk.insts[cur].for_each_use(|u| {
            if let Some(&di) = def_idx.get(&u)
                && selected.contains(&di)
                && keep_set.insert(di)
            {
                work.push(di);
            }
        });
    }
    selected.retain(|idx| keep_set.contains(idx));
    if selected.len() < 2 {
        return None;
    }

    // Topological order is simply ascending instruction index inside an SSA basic block.
    selected.sort_unstable();

    // Collect live-in values in deterministic first-use order using a small `(SsaVal, u8)` table (`<= 32` entries).
    let mut live_ins: Vec<SsaVal> = Vec::with_capacity(MAX_SUPER_INPUTS);
    let mut val_reg: Vec<(SsaVal, u8)> = Vec::with_capacity(MAX_SUPER_INPUTS + selected.len());
    let mut live_in_types = [cone_ty; MAX_SUPER_INPUTS];
    let mut live_in_ok = true;

    for &idx in &selected {
        blk.insts[idx].for_each_use(|u| {
            if !live_in_ok {
                return;
            }
            let defined_in_cone = def_idx.get(&u).is_some_and(|di| selected.binary_search(di).is_ok());
            if !defined_in_cone && !val_reg.iter().any(|&(v, _)| v == u) {
                if live_ins.len() >= MAX_SUPER_INPUTS {
                    live_in_ok = false;
                    return;
                }
                let Some(ty) = f.val_tys.get(u.0 as usize).copied().and_then(SsaTy::to_super) else {
                    live_in_ok = false;
                    return;
                };
                if ty != cone_ty {
                    // Strict uniform live-in width invariant (`#1881`): never treat a narrower live-in
                    // (e.g. an AAPCS64 `Ty::I8` bool from `overflowing_mul` whose upper 56 bits are
                    // undefined garbage) as a full `I32`/`I64` value inside a wider `SuperProg`.
                    live_in_ok = false;
                    return;
                }
                let slot = live_ins.len();
                live_in_types[slot] = ty;
                live_ins.push(u);
                val_reg.push((u, slot as u8));
            }
        });
        if !live_in_ok {
            return None;
        }
    }

    let lookup_reg = |tbl: &[(SsaVal, u8)], v: SsaVal| -> Option<u8> {
        tbl.iter().find(|&&(k, _)| k == v).map(|&(_, r)| r)
    };

    let n_inputs = live_ins.len() as u8;
    let mut insts: Vec<SuperInst> = Vec::with_capacity(selected.len() + 2);

    for &idx in &selected {
        let node = &blk.insts[idx];
        let dst = node.dst()?;
        let emit = |insts: &mut Vec<SuperInst>, si: SuperInst| -> Option<u8> {
            if insts.len() >= MAX_SUPER_OPS {
                return None;
            }
            let r = n_inputs + insts.len() as u8;
            insts.push(si);
            Some(r)
        };
        let reg = match *node {
            SsaNode::Const { val, .. } => emit(&mut insts, SuperInst::konst(val & cone_ty.scalar_mask()))?,
            SsaNode::Const128 { lo, hi, .. } => emit(&mut insts, SuperInst::konst_vec(lo, hi))?,
            SsaNode::Copy { src, .. } => {
                let a = lookup_reg(&val_reg, src)?;
                emit(&mut insts, SuperInst::unary(SuperOp::Copy, a))?
            }
            SsaNode::IntBin { op, lhs, rhs, .. } => {
                let a = lookup_reg(&val_reg, lhs)?;
                let b = lookup_reg(&val_reg, rhs)?;
                emit(&mut insts, SuperInst::binary(map_bin_op(op), a, b))?
            }
            SsaNode::IntBinImm { op, lhs, imm, .. } => {
                let a = lookup_reg(&val_reg, lhs)?;
                if let Some(sop) = map_bin_imm_op(op) {
                    emit(&mut insts, SuperInst::reg_imm(sop, a, imm & cone_ty.scalar_mask()))?
                } else {
                    let k = emit(&mut insts, SuperInst::konst(imm & cone_ty.scalar_mask()))?;
                    emit(&mut insts, SuperInst::binary(map_bin_op(op), a, k))?
                }
            }
            SsaNode::IntUn { op, src, .. } => {
                let a = lookup_reg(&val_reg, src)?;
                let sop = match op {
                    SsaUnOp::Neg => SuperOp::Neg,
                    SsaUnOp::Not => SuperOp::Not,
                    SsaUnOp::Clz => SuperOp::Clz,
                    SsaUnOp::Rbit => SuperOp::Rbit,
                    SsaUnOp::Bswap => match cone_ty {
                        SuperType::I16 => SuperOp::Rev16,
                        SuperType::I32 => SuperOp::Rev32,
                        SuperType::I64 => SuperOp::Rev64,
                        _ => return None,
                    },
                    SsaUnOp::Popcnt => SuperOp::Popcnt,
                };
                emit(&mut insts, SuperInst::unary(sop, a))?
            }
            SsaNode::PtrIdx { base, idx, scale, .. } => {
                let a = lookup_reg(&val_reg, base)?;
                let b = lookup_reg(&val_reg, idx)?;
                if scale == 0 {
                    emit(&mut insts, SuperInst::binary(SuperOp::Add, a, b))?
                } else {
                    emit(&mut insts, SuperInst::shifted(SuperOp::AddLsl, a, b, scale))?
                }
            }
            SsaNode::MAdd { lhs, rhs, acc, is_sub, .. } => {
                let a = lookup_reg(&val_reg, lhs)?;
                let b = lookup_reg(&val_reg, rhs)?;
                let c = lookup_reg(&val_reg, acc)?;
                let sop = if is_sub { SuperOp::MSub } else { SuperOp::MAdd };
                emit(&mut insts, SuperInst::ternary(sop, a, b, c))?
            }
            SsaNode::ICmp { op, lhs, rhs, .. } => {
                let a = lookup_reg(&val_reg, lhs)?;
                let b = lookup_reg(&val_reg, rhs)?;
                let (sop, swap) = map_icmp_op(op);
                let (x, y) = if swap { (b, a) } else { (a, b) };
                emit(&mut insts, SuperInst::binary(sop, x, y))?
            }
            SsaNode::ICmpImm { op, lhs, imm, .. } => {
                let a = lookup_reg(&val_reg, lhs)?;
                if imm == 0 && op == SsaICmpOp::Eq {
                    emit(&mut insts, SuperInst::unary(SuperOp::ICmpEq0, a))?
                } else if imm == 0 && op == SsaICmpOp::SGe {
                    emit(&mut insts, SuperInst::unary(SuperOp::ICmpSGe0, a))?
                } else {
                    let k = emit(&mut insts, SuperInst::konst(imm & cone_ty.scalar_mask()))?;
                    let (sop, swap) = map_icmp_op(op);
                    let (x, y) = if swap { (k, a) } else { (a, k) };
                    emit(&mut insts, SuperInst::binary(sop, x, y))?
                }
            }
            SsaNode::Select { cond, tval, fval, .. } => {
                let c = lookup_reg(&val_reg, cond)?;
                let t = lookup_reg(&val_reg, tval)?;
                let f = lookup_reg(&val_reg, fval)?;
                emit(&mut insts, SuperInst::ternary(SuperOp::CSel, c, t, f))?
            }
            SsaNode::ZExt { src_ty, src, .. } => {
                let a = lookup_reg(&val_reg, src)?;
                emit(&mut insts, SuperInst::reg_imm(SuperOp::ZExt, a, src_ty.bits() as u64))?
            }
            SsaNode::SExt { src_ty, src, .. } => {
                let a = lookup_reg(&val_reg, src)?;
                emit(&mut insts, SuperInst::reg_imm(SuperOp::SExt, a, src_ty.bits() as u64))?
            }
            SsaNode::Trunc { dst_ty, src, .. } => {
                let a = lookup_reg(&val_reg, src)?;
                emit(&mut insts, SuperInst::reg_imm(SuperOp::Trunc, a, dst_ty.bits() as u64))?
            }
            SsaNode::VecBin { elem, op, lhs, rhs, .. } => {
                let (sop, swap) = map_vec_bin(elem, op)?;
                let a = lookup_reg(&val_reg, lhs)?;
                let b = lookup_reg(&val_reg, rhs)?;
                let (x, y) = if swap { (b, a) } else { (a, b) };
                emit(&mut insts, SuperInst::binary(sop, x, y))?
            }
            SsaNode::VecUn { elem, op, src, .. } => {
                let (sop, imm) = map_vec_un(elem, op)?;
                let a = lookup_reg(&val_reg, src)?;
                if sop.uses_imm() {
                    emit(&mut insts, SuperInst::reg_imm(sop, a, imm))?
                } else {
                    emit(&mut insts, SuperInst::unary(sop, a))?
                }
            }
            SsaNode::VecBsl { mask, tval, fval, .. } => {
                let m = lookup_reg(&val_reg, mask)?;
                let t = lookup_reg(&val_reg, tval)?;
                let f = lookup_reg(&val_reg, fval)?;
                emit(&mut insts, SuperInst::ternary(SuperOp::VecBsl, m, t, f))?
            }
            SsaNode::VecReduceAdd { .. } | SsaNode::Opaque { .. } => return None,
        };
        val_reg.push((dst, reg));
    }

    let root_val = blk.insts[root_idx].dst()?;
    let out_reg = lookup_reg(&val_reg, root_val)?;
    let prog = SuperProg { ty: cone_ty, n_inputs, insts, out_reg, live_in_types };
    if !prog.is_valid() {
        return None;
    }
    Some((prog, live_ins, selected))
}

// ---------------------------------------------------------------------------
// 3. Full `SuperProg` -> `SsaNode` Lowering + Built-in CPU Verification
// ---------------------------------------------------------------------------

/// Lowers a formally proven [`SuperProg`] back into typed [`SsaNode`] instructions using `live_ins`
/// for registers `0..n_inputs` and allocating fresh [`SsaVal`]s starting from `*next_val`.
///
/// Returns `Some((nodes, out_val))` on success, or `None` cleanly if `prog` contains a specialized
/// ARM64/NEON op without an exact `concorde-opt` `Inst` representation (e.g. `Popcnt`/`Cls`/`VecPmull`).
pub fn lower_prog_to_ssa_nodes(
    prog: &SuperProg,
    live_ins: &[SsaVal],
    next_val: &mut u32,
) -> Option<(Vec<SsaNode>, SsaVal)> {
    if !prog.is_valid() || live_ins.len() < prog.n_inputs as usize {
        return None;
    }
    let ty = SsaTy::from_super(prog.ty);
    let bits = prog.ty.bits();
    let mask = prog.ty.scalar_mask();
    let mut regs: Vec<SsaVal> = Vec::with_capacity(prog.n_inputs as usize + prog.insts.len());
    regs.extend_from_slice(&live_ins[..prog.n_inputs as usize]);
    let mut out: Vec<SsaNode> = Vec::with_capacity(prog.insts.len() * 2);
    // Maps widened `ZExt(I8 -> ty, raw_cmp)` back to `raw_cmp` so `CSel`/`CSInc`/`CSInv`/`CSNeg` consume the
    // raw `ICmp` directly and fuse into 2-insn `cmp + csel` instead of 4-insn `cmp + cset + uxtb + cmp + csel`!
    let mut raw_cmp_of: FxMap<SsaVal, SsaVal> = FxMap::default();

    let alloc = |nv: &mut u32| -> SsaVal {
        let v = SsaVal(*nv);
        *nv += 1;
        v
    };

    for inst in &prog.insts {
        let a = || regs[inst.a as usize];
        let b = || regs[inst.b as usize];
        let c = || regs[inst.c as usize];

        let dst = match inst.op {
            SuperOp::Nop => {
                let d = alloc(next_val);
                if ty == SsaTy::V128 {
                    out.push(SsaNode::Const128 { dst: d, lo: 0, hi: 0 });
                } else {
                    out.push(SsaNode::Const { dst: d, ty, val: 0 });
                }
                d
            }
            SuperOp::Const => {
                let d = alloc(next_val);
                out.push(SsaNode::Const { dst: d, ty, val: inst.imm & mask });
                d
            }
            SuperOp::ConstVec => {
                let d = alloc(next_val);
                out.push(SsaNode::Const128 { dst: d, lo: inst.imm, hi: inst.imm_hi });
                d
            }
            SuperOp::Copy => {
                let d = alloc(next_val);
                out.push(SsaNode::Copy { dst: d, ty, src: a() });
                d
            }

            // ---- Scalar Arithmetic ----
            SuperOp::Add => emit_bin(&mut out, next_val, ty, SsaBinOp::Add, a(), b()),
            SuperOp::Sub => emit_bin(&mut out, next_val, ty, SsaBinOp::Sub, a(), b()),
            SuperOp::Mul => emit_bin(&mut out, next_val, ty, SsaBinOp::Mul, a(), b()),
            SuperOp::UMulH => emit_bin(&mut out, next_val, ty, SsaBinOp::MulHU, a(), b()),
            SuperOp::SMulH => emit_bin(&mut out, next_val, ty, SsaBinOp::MulHS, a(), b()),
            SuperOp::UDiv => emit_bin(&mut out, next_val, ty, SsaBinOp::UDiv, a(), b()),
            SuperOp::SDiv => emit_bin(&mut out, next_val, ty, SsaBinOp::SDiv, a(), b()),
            SuperOp::URem => emit_bin(&mut out, next_val, ty, SsaBinOp::URem, a(), b()),
            SuperOp::SRem => emit_bin(&mut out, next_val, ty, SsaBinOp::SRem, a(), b()),
            SuperOp::MAdd => {
                let d = alloc(next_val);
                out.push(SsaNode::MAdd { dst: d, ty, lhs: a(), rhs: b(), acc: c(), is_sub: false });
                d
            }
            SuperOp::MSub => {
                let d = alloc(next_val);
                out.push(SsaNode::MAdd { dst: d, ty, lhs: a(), rhs: b(), acc: c(), is_sub: true });
                d
            }
            SuperOp::Neg => emit_un(&mut out, next_val, ty, SsaUnOp::Neg, a()),
            SuperOp::Abs => {
                let neg = emit_un(&mut out, next_val, ty, SsaUnOp::Neg, a());
                let is_neg = alloc(next_val);
                out.push(SsaNode::ICmpImm { dst: is_neg, ty, op: SsaICmpOp::SLt, lhs: a(), imm: 0 });
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond: is_neg, tval: neg, fval: a() });
                d
            }

            // ---- Scalar Bitwise (`isel.rs` fuses `Not + And/Or/Xor` -> `bic`/`orn`/`eon`!) ----
            SuperOp::And => emit_bin(&mut out, next_val, ty, SsaBinOp::And, a(), b()),
            SuperOp::Or => emit_bin(&mut out, next_val, ty, SsaBinOp::Or, a(), b()),
            SuperOp::Xor => emit_bin(&mut out, next_val, ty, SsaBinOp::Xor, a(), b()),
            SuperOp::Not => emit_un(&mut out, next_val, ty, SsaUnOp::Not, a()),
            SuperOp::Bic => {
                let nb = emit_un(&mut out, next_val, ty, SsaUnOp::Not, b());
                emit_bin(&mut out, next_val, ty, SsaBinOp::And, a(), nb)
            }
            SuperOp::Orn => {
                let nb = emit_un(&mut out, next_val, ty, SsaUnOp::Not, b());
                emit_bin(&mut out, next_val, ty, SsaBinOp::Or, a(), nb)
            }
            SuperOp::Eon => {
                let nb = emit_un(&mut out, next_val, ty, SsaUnOp::Not, b());
                emit_bin(&mut out, next_val, ty, SsaBinOp::Xor, a(), nb)
            }

            // ---- Shifts, Rotate, Extract ----
            // `#2787` soundness fix: ARM64 (`lsl/lsr/asr w`) and x86_64 (`shll/shrl/sarl`) mask sub-32-bit
            // variable shift counts by `& 31`, NOT `& 7` (`I8`) or `& 15` (`I16`)! Explicitly emit `b & (bits - 1)`
            // for `I8`/`I16` so NO engine (E-Graph, STOKE, MCTS, obs_equiv, exotic_isa, or LemmaDb) can ever
            // emit an unmasked narrow variable shift!
            SuperOp::Shl | SuperOp::LShr | SuperOp::AShr => {
                let ssa_op = match inst.op {
                    SuperOp::Shl => SsaBinOp::Shl,
                    SuperOp::LShr => SsaBinOp::LShr,
                    _ => SsaBinOp::AShr,
                };
                let sh = if bits < 32 {
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::And, b(), (bits - 1) as u64)
                } else {
                    b()
                };
                emit_bin(&mut out, next_val, ty, ssa_op, a(), sh)
            }
            SuperOp::Ror => {
                if bits < 32 {
                    return None;
                }
                emit_bin(&mut out, next_val, ty, SsaBinOp::Ror, a(), b())
            }
            SuperOp::Extr => {
                let s = (inst.imm as u32) & prog.ty.shift_mask();
                if s == 0 {
                    let d = alloc(next_val);
                    out.push(SsaNode::Copy { dst: d, ty, src: b() });
                    d
                } else if inst.a == inst.b && bits >= 32 {
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Ror, a(), s as u64)
                } else {
                    let lo = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::LShr, b(), s as u64);
                    let hi = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Shl, a(), (bits - s) as u64);
                    emit_bin(&mut out, next_val, ty, SsaBinOp::Or, hi, lo)
                }
            }

            // ---- Immediate ALU & Shifts ----
            SuperOp::AddImm => emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Add, a(), inst.imm & mask),
            SuperOp::SubImm => emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Sub, a(), inst.imm & mask),
            SuperOp::AndImm => emit_bin_imm(&mut out, next_val, ty, SsaBinOp::And, a(), inst.imm & mask),
            SuperOp::OrImm => emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Or, a(), inst.imm & mask),
            SuperOp::XorImm => emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Xor, a(), inst.imm & mask),
            SuperOp::ShlImm => {
                emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Shl, a(), (inst.imm as u32 & prog.ty.shift_mask()) as u64)
            }
            SuperOp::LShrImm => {
                emit_bin_imm(&mut out, next_val, ty, SsaBinOp::LShr, a(), (inst.imm as u32 & prog.ty.shift_mask()) as u64)
            }
            SuperOp::AShrImm => {
                emit_bin_imm(&mut out, next_val, ty, SsaBinOp::AShr, a(), (inst.imm as u32 & prog.ty.shift_mask()) as u64)
            }
            SuperOp::RorImm => {
                let s = (inst.imm as u32) & prog.ty.shift_mask();
                if s == 0 {
                    let d = alloc(next_val);
                    out.push(SsaNode::Copy { dst: d, ty, src: a() });
                    d
                } else if bits >= 32 {
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Ror, a(), s as u64)
                } else {
                    let lo = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::LShr, a(), s as u64);
                    let hi = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Shl, a(), (bits - s) as u64);
                    emit_bin(&mut out, next_val, ty, SsaBinOp::Or, hi, lo)
                }
            }

            // ---- Shifted-Reg ALU (`isel.rs` fuses the two into `ldr/str [base, idx, lsl #s]` / `add base, idx, lsl #s`!) ----
            // (Never a `PtrIdx`, which says that the result is a place inside of an object: the proof is about the number.)
            SuperOp::AddLsl => emit_shifted(&mut out, next_val, ty, SsaBinOp::Add, SsaBinOp::Shl, a(), b(), inst.imm, prog.ty),
            SuperOp::AddLsr => emit_shifted(&mut out, next_val, ty, SsaBinOp::Add, SsaBinOp::LShr, a(), b(), inst.imm, prog.ty),
            SuperOp::AddAsr => emit_shifted(&mut out, next_val, ty, SsaBinOp::Add, SsaBinOp::AShr, a(), b(), inst.imm, prog.ty),
            SuperOp::SubLsl => emit_shifted(&mut out, next_val, ty, SsaBinOp::Sub, SsaBinOp::Shl, a(), b(), inst.imm, prog.ty),
            SuperOp::SubLsr => emit_shifted(&mut out, next_val, ty, SsaBinOp::Sub, SsaBinOp::LShr, a(), b(), inst.imm, prog.ty),
            SuperOp::SubAsr => emit_shifted(&mut out, next_val, ty, SsaBinOp::Sub, SsaBinOp::AShr, a(), b(), inst.imm, prog.ty),
            SuperOp::AndLsl => emit_shifted(&mut out, next_val, ty, SsaBinOp::And, SsaBinOp::Shl, a(), b(), inst.imm, prog.ty),
            SuperOp::AndLsr => emit_shifted(&mut out, next_val, ty, SsaBinOp::And, SsaBinOp::LShr, a(), b(), inst.imm, prog.ty),
            SuperOp::AndAsr => emit_shifted(&mut out, next_val, ty, SsaBinOp::And, SsaBinOp::AShr, a(), b(), inst.imm, prog.ty),
            SuperOp::OrLsl => emit_shifted(&mut out, next_val, ty, SsaBinOp::Or, SsaBinOp::Shl, a(), b(), inst.imm, prog.ty),
            SuperOp::OrLsr => emit_shifted(&mut out, next_val, ty, SsaBinOp::Or, SsaBinOp::LShr, a(), b(), inst.imm, prog.ty),
            SuperOp::OrAsr => emit_shifted(&mut out, next_val, ty, SsaBinOp::Or, SsaBinOp::AShr, a(), b(), inst.imm, prog.ty),
            SuperOp::XorLsl => emit_shifted(&mut out, next_val, ty, SsaBinOp::Xor, SsaBinOp::Shl, a(), b(), inst.imm, prog.ty),
            SuperOp::XorLsr => emit_shifted(&mut out, next_val, ty, SsaBinOp::Xor, SsaBinOp::LShr, a(), b(), inst.imm, prog.ty),
            SuperOp::XorAsr => emit_shifted(&mut out, next_val, ty, SsaBinOp::Xor, SsaBinOp::AShr, a(), b(), inst.imm, prog.ty),

            // ---- Bitmanip & Bitfield Ops ----
            SuperOp::Clz => {
                if !matches!(ty, SsaTy::I32 | SsaTy::I64) {
                    return None;
                }
                emit_un(&mut out, next_val, ty, SsaUnOp::Clz, a())
            }
            SuperOp::Rbit => {
                if !matches!(ty, SsaTy::I32 | SsaTy::I64) {
                    return None;
                }
                emit_un(&mut out, next_val, ty, SsaUnOp::Rbit, a())
            }
            SuperOp::Ctz => {
                if !matches!(ty, SsaTy::I32 | SsaTy::I64) {
                    return None;
                }
                let rb = emit_un(&mut out, next_val, ty, SsaUnOp::Rbit, a());
                emit_un(&mut out, next_val, ty, SsaUnOp::Clz, rb)
            }
            // Wave 109/111: `isa.rs` defines `Rev64` as full-width byte swap on `I16|I32|I64` (`I8` is identity)
            // — matching `exotic_isa::ExoticProg::to_super_prog` so `u16`/`u32`/`u64` endian-swap wins ALL lower!
            SuperOp::Rev64 => match prog.ty {
                SuperType::I8 => a(),
                SuperType::I16 | SuperType::I32 | SuperType::I64 => emit_un(&mut out, next_val, ty, SsaUnOp::Bswap, a()),
                _ => return None,
            },
            SuperOp::Rev32 => match prog.ty {
                SuperType::I8 => a(),
                SuperType::I16 | SuperType::I32 => emit_un(&mut out, next_val, ty, SsaUnOp::Bswap, a()),
                SuperType::I64 => {
                    // Wave 117: `rev32` on 64-bit reverses bytes within each 32-bit half == `ror(bswap(x), 32)` (2 ops!).
                    let bs = emit_un(&mut out, next_val, ty, SsaUnOp::Bswap, a());
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Ror, bs, 32)
                }
                _ => return None,
            },
            SuperOp::Rev16 => match prog.ty {
                SuperType::I8 => a(),
                SuperType::I16 => emit_un(&mut out, next_val, ty, SsaUnOp::Bswap, a()),
                SuperType::I32 => {
                    // Wave 117: `rev16` on 32-bit reverses bytes within each 16-bit half == `ror(bswap(x), 16)` (2 ops!).
                    let bs = emit_un(&mut out, next_val, ty, SsaUnOp::Bswap, a());
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Ror, bs, 16)
                }
                SuperType::I64 => {
                    // Wave 117: `rev16` on 64-bit == `((x & 0x00FF..) << 8) | ((x >> 8) & 0x00FF..)` (4 ops!).
                    let lo_m = 0x00FF_00FF_00FF_00FFu64;
                    let lo = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::And, a(), lo_m);
                    let hi_part = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Shl, lo, 8);
                    let shr = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::LShr, a(), 8);
                    let lo_part = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::And, shr, lo_m);
                    emit_bin(&mut out, next_val, ty, SsaBinOp::Or, hi_part, lo_part)
                }
                _ => return None,
            },
            SuperOp::Ubfx => {
                let lsb = inst.bf_lsb().min(bits.saturating_sub(1));
                let w = inst.bf_width().clamp(1, bits - lsb);
                let shifted = if lsb == 0 {
                    a()
                } else {
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::LShr, a(), lsb as u64)
                };
                if w >= bits {
                    shifted
                } else {
                    let wmask = (1u64 << w) - 1;
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::And, shifted, wmask)
                }
            }
            SuperOp::Sbfx => {
                let lsb = inst.bf_lsb().min(bits.saturating_sub(1));
                let w = inst.bf_width().clamp(1, bits - lsb);
                let left = bits - lsb - w;
                let shl = if left == 0 {
                    a()
                } else {
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Shl, a(), left as u64)
                };
                let right = bits - w;
                if right == 0 {
                    shl
                } else {
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::AShr, shl, right as u64)
                }
            }
            SuperOp::Bfi => {
                let lsb = inst.bf_lsb().min(bits.saturating_sub(1));
                let w = inst.bf_width().clamp(1, bits - lsb);
                let field_mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                let clear_mask = (!(field_mask << lsb)) & mask;
                let cleared = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::And, a(), clear_mask);
                let src_masked = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::And, b(), field_mask);
                let positioned = if lsb == 0 {
                    src_masked
                } else {
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Shl, src_masked, lsb as u64)
                };
                emit_bin(&mut out, next_val, ty, SsaBinOp::Or, cleared, positioned)
            }

            // ---- Scalar Comparisons (0 or 1 in `ty`) ----
            SuperOp::ICmpEq => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::Eq, a(), b(), &mut raw_cmp_of),
            SuperOp::ICmpNe => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::Ne, a(), b(), &mut raw_cmp_of),
            SuperOp::ICmpULt => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::ULt, a(), b(), &mut raw_cmp_of),
            SuperOp::ICmpULe => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::ULe, a(), b(), &mut raw_cmp_of),
            SuperOp::ICmpSLt => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::SLt, a(), b(), &mut raw_cmp_of),
            SuperOp::ICmpSLe => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::SLe, a(), b(), &mut raw_cmp_of),
            SuperOp::ICmpEq0 => {
                let c0 = alloc(next_val);
                out.push(SsaNode::ICmpImm { dst: c0, ty, op: SsaICmpOp::Eq, lhs: a(), imm: 0 });
                widen_i8_if_needed(&mut out, next_val, ty, c0, &mut raw_cmp_of)
            }
            SuperOp::ICmpSGe0 => {
                let c0 = alloc(next_val);
                out.push(SsaNode::ICmpImm { dst: c0, ty, op: SsaICmpOp::SGe, lhs: a(), imm: 0 });
                widen_i8_if_needed(&mut out, next_val, ty, c0, &mut raw_cmp_of)
            }

            // ---- Conditional Select, Min/Max ----
            // `concorde-opt`'s `SsaFn::verify` strictly requires `Select.cond` to be `Ty::I8`:
            // - If `a()` is a widened `ICmp*`, reuse its raw `I8` comparison (`raw_cmp_of`) so `isel.rs` fuses
            //   straight to 2-insn `cmp/tst + csel/csinc/csinv/csneg` and dead `ZExt` is stripped below.
            // - Otherwise for `I16`/`I32`/`I64`, emit `ICmpImm(Ne, a, 0)` (which is `Ty::I8` AND fuses with
            //   `Select` into zero-overhead `cmp/tst + csel` in `isel.rs`!).
            SuperOp::CSel => {
                let cond = emit_select_cond_i8(&mut out, next_val, ty, a(), &raw_cmp_of);
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond, tval: b(), fval: c() });
                d
            }
            SuperOp::CSInc => {
                let cond = emit_select_cond_i8(&mut out, next_val, ty, a(), &raw_cmp_of);
                let inc = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Add, c(), 1);
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond, tval: b(), fval: inc });
                d
            }
            SuperOp::CSInv => {
                let cond = emit_select_cond_i8(&mut out, next_val, ty, a(), &raw_cmp_of);
                let inv = emit_un(&mut out, next_val, ty, SsaUnOp::Not, c());
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond, tval: b(), fval: inv });
                d
            }
            SuperOp::CSNeg => {
                let cond = emit_select_cond_i8(&mut out, next_val, ty, a(), &raw_cmp_of);
                let neg = emit_un(&mut out, next_val, ty, SsaUnOp::Neg, c());
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond, tval: b(), fval: neg });
                d
            }
            SuperOp::MinS => emit_minmax(&mut out, next_val, ty, SsaICmpOp::SLt, a(), b()),
            SuperOp::MaxS => emit_minmax(&mut out, next_val, ty, SsaICmpOp::SGt, a(), b()),
            SuperOp::MinU => emit_minmax(&mut out, next_val, ty, SsaICmpOp::ULt, a(), b()),
            SuperOp::MaxU => emit_minmax(&mut out, next_val, ty, SsaICmpOp::UGt, a(), b()),

            // ---- Width Extensions / Truncations ----
            SuperOp::ZExt => {
                let src_bits = inst.imm.clamp(1, bits as u64) as u32;
                if src_bits >= bits {
                    let d = alloc(next_val);
                    out.push(SsaNode::Copy { dst: d, ty, src: a() });
                    d
                } else {
                    let m = (1u64 << src_bits) - 1;
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::And, a(), m)
                }
            }
            SuperOp::SExt => {
                let src_bits = inst.imm.clamp(1, bits as u64) as u32;
                if src_bits >= bits {
                    let d = alloc(next_val);
                    out.push(SsaNode::Copy { dst: d, ty, src: a() });
                    d
                } else {
                    let sh = (bits - src_bits) as u64;
                    let t = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Shl, a(), sh);
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::AShr, t, sh)
                }
            }
            SuperOp::Trunc => {
                let dst_bits = inst.imm.clamp(1, bits as u64) as u32;
                if dst_bits >= bits {
                    let d = alloc(next_val);
                    out.push(SsaNode::Copy { dst: d, ty, src: a() });
                    d
                } else {
                    let m = (1u64 << dst_bits) - 1;
                    emit_bin_imm(&mut out, next_val, ty, SsaBinOp::And, a(), m)
                }
            }

            // ---- 128-bit ARM64 NEON SIMD Ops ----
            SuperOp::VecAdd16B => emit_vbin(&mut out, next_val, SsaVecElem::I8, SsaVecBinOp::Add, a(), b()),
            SuperOp::VecAdd8H => emit_vbin(&mut out, next_val, SsaVecElem::I16, SsaVecBinOp::Add, a(), b()),
            SuperOp::VecAdd4S => emit_vbin(&mut out, next_val, SsaVecElem::I32, SsaVecBinOp::Add, a(), b()),
            SuperOp::VecAdd2D => emit_vbin(&mut out, next_val, SsaVecElem::I64, SsaVecBinOp::Add, a(), b()),
            SuperOp::VecSub16B => emit_vbin(&mut out, next_val, SsaVecElem::I8, SsaVecBinOp::Sub, a(), b()),
            SuperOp::VecSub8H => emit_vbin(&mut out, next_val, SsaVecElem::I16, SsaVecBinOp::Sub, a(), b()),
            SuperOp::VecSub4S => emit_vbin(&mut out, next_val, SsaVecElem::I32, SsaVecBinOp::Sub, a(), b()),
            SuperOp::VecSub2D => emit_vbin(&mut out, next_val, SsaVecElem::I64, SsaVecBinOp::Sub, a(), b()),
            SuperOp::VecMul4S => emit_vbin(&mut out, next_val, SsaVecElem::I32, SsaVecBinOp::Mul, a(), b()),
            SuperOp::VecMul8H => emit_vbin(&mut out, next_val, SsaVecElem::I16, SsaVecBinOp::Mul, a(), b()),
            SuperOp::VecAbs4S => emit_vun(&mut out, next_val, SsaVecElem::I32, SsaVecUnOp::Abs, a()),
            SuperOp::VecAbs2D => emit_vun(&mut out, next_val, SsaVecElem::I64, SsaVecUnOp::Abs, a()),
            SuperOp::VecSMin4S => emit_vbin(&mut out, next_val, SsaVecElem::I32, SsaVecBinOp::MinS, a(), b()),
            SuperOp::VecSMax4S => emit_vbin(&mut out, next_val, SsaVecElem::I32, SsaVecBinOp::MaxS, a(), b()),
            SuperOp::VecUMin4S => emit_vbin(&mut out, next_val, SsaVecElem::I32, SsaVecBinOp::MinU, a(), b()),
            SuperOp::VecUMax4S => emit_vbin(&mut out, next_val, SsaVecElem::I32, SsaVecBinOp::MaxU, a(), b()),
            SuperOp::VecSMin16B => emit_vbin(&mut out, next_val, SsaVecElem::I8, SsaVecBinOp::MinS, a(), b()),
            SuperOp::VecSMax16B => emit_vbin(&mut out, next_val, SsaVecElem::I8, SsaVecBinOp::MaxS, a(), b()),
            SuperOp::VecUMin16B => emit_vbin(&mut out, next_val, SsaVecElem::I8, SsaVecBinOp::MinU, a(), b()),
            SuperOp::VecUMax16B => emit_vbin(&mut out, next_val, SsaVecElem::I8, SsaVecBinOp::MaxU, a(), b()),
            SuperOp::VecCmEq16B => emit_vbin(&mut out, next_val, SsaVecElem::I8, SsaVecBinOp::CmEq, a(), b()),
            SuperOp::VecCmEq4S => emit_vbin(&mut out, next_val, SsaVecElem::I32, SsaVecBinOp::CmEq, a(), b()),
            SuperOp::VecCmGt4S => emit_vbin(&mut out, next_val, SsaVecElem::I32, SsaVecBinOp::CmGtS, a(), b()),
            SuperOp::VecCmGt2D => emit_vbin(&mut out, next_val, SsaVecElem::I64, SsaVecBinOp::CmGtS, a(), b()),
            SuperOp::VecAnd => emit_vbin(&mut out, next_val, SsaVecElem::I64, SsaVecBinOp::And, a(), b()),
            SuperOp::VecOr => emit_vbin(&mut out, next_val, SsaVecElem::I64, SsaVecBinOp::Or, a(), b()),
            SuperOp::VecXor => emit_vbin(&mut out, next_val, SsaVecElem::I64, SsaVecBinOp::Xor, a(), b()),
            SuperOp::VecNot => emit_vun(&mut out, next_val, SsaVecElem::I64, SsaVecUnOp::Not, a()),
            SuperOp::VecBic => {
                let nb = emit_vun(&mut out, next_val, SsaVecElem::I64, SsaVecUnOp::Not, b());
                emit_vbin(&mut out, next_val, SsaVecElem::I64, SsaVecBinOp::And, a(), nb)
            }
            SuperOp::VecBsl => {
                let d = alloc(next_val);
                out.push(SsaNode::VecBsl { dst: d, mask: a(), tval: b(), fval: c() });
                d
            }
            SuperOp::VecBit => {
                // `(c & b) | (!c & a)` == `VecBsl(mask=c, tval=b, fval=a)`
                let d = alloc(next_val);
                out.push(SsaNode::VecBsl { dst: d, mask: c(), tval: b(), fval: a() });
                d
            }
            SuperOp::VecBif => {
                // `(!c & b) | (c & a)` == `VecBsl(mask=c, tval=a, fval=b)`
                let d = alloc(next_val);
                out.push(SsaNode::VecBsl { dst: d, mask: c(), tval: a(), fval: b() });
                d
            }
            SuperOp::VecShl4S => emit_vun(&mut out, next_val, SsaVecElem::I32, SsaVecUnOp::ShlImm((inst.imm & 31) as u8), a()),
            SuperOp::VecUShr4S => emit_vun(&mut out, next_val, SsaVecElem::I32, SsaVecUnOp::UShrImm((inst.imm & 31) as u8), a()),
            SuperOp::VecSShr4S => emit_vun(&mut out, next_val, SsaVecElem::I32, SsaVecUnOp::SShrImm((inst.imm & 31) as u8), a()),
            SuperOp::VecShl2D => emit_vun(&mut out, next_val, SsaVecElem::I64, SsaVecUnOp::ShlImm((inst.imm & 63) as u8), a()),
            SuperOp::VecEor3 => {
                let t = emit_vbin(&mut out, next_val, SsaVecElem::I64, SsaVecBinOp::Xor, a(), b());
                emit_vbin(&mut out, next_val, SsaVecElem::I64, SsaVecBinOp::Xor, t, c())
            }

            SuperOp::SatAddU => {
                let sum = emit_bin(&mut out, next_val, ty, SsaBinOp::Add, a(), b());
                let ovf = alloc(next_val);
                out.push(SsaNode::ICmp { dst: ovf, ty, op: SsaICmpOp::ULt, lhs: sum, rhs: a() });
                let sat = alloc(next_val);
                out.push(SsaNode::Const { dst: sat, ty, val: mask });
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond: ovf, tval: sat, fval: sum });
                d
            }
            SuperOp::SatSubU => {
                let diff = emit_bin(&mut out, next_val, ty, SsaBinOp::Sub, a(), b());
                let ge = alloc(next_val);
                out.push(SsaNode::ICmp { dst: ge, ty, op: SsaICmpOp::UGe, lhs: a(), rhs: b() });
                let zero = alloc(next_val);
                out.push(SsaNode::Const { dst: zero, ty, val: 0 });
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond: ge, tval: diff, fval: zero });
                d
            }
            SuperOp::SatAddS => {
                // Wave 113 compact branchless lowering: `sat = MAX_S ^ (a >>s (bits - 1))` fuses to 1 ARM64
                // `eor x_sat, x_max, x_a, asr #63` (saves 4–5 insns vs `cmp+const+const+csel` so Wave 126
                // `i64::saturating_add` exotic wins sail right past strict zero-bloat `NativeMetric`!).
                let sum = emit_bin(&mut out, next_val, ty, SsaBinOp::Add, a(), b());
                let xa = emit_bin(&mut out, next_val, ty, SsaBinOp::Xor, a(), sum);
                let xb = emit_bin(&mut out, next_val, ty, SsaBinOp::Xor, b(), sum);
                let ovf_bits = emit_bin(&mut out, next_val, ty, SsaBinOp::And, xa, xb);
                let ovf = alloc(next_val);
                out.push(SsaNode::ICmpImm { dst: ovf, ty, op: SsaICmpOp::SLt, lhs: ovf_bits, imm: 0 });
                let sign_mask = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::AShr, a(), (bits - 1) as u64);
                let max_c = alloc(next_val);
                out.push(SsaNode::Const { dst: max_c, ty, val: (1u64 << (bits - 1)) - 1 });
                let sat = emit_bin(&mut out, next_val, ty, SsaBinOp::Xor, max_c, sign_mask);
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond: ovf, tval: sat, fval: sum });
                d
            }
            SuperOp::SatSubS => {
                let diff = emit_bin(&mut out, next_val, ty, SsaBinOp::Sub, a(), b());
                let xab = emit_bin(&mut out, next_val, ty, SsaBinOp::Xor, a(), b());
                let xad = emit_bin(&mut out, next_val, ty, SsaBinOp::Xor, a(), diff);
                let ovf_bits = emit_bin(&mut out, next_val, ty, SsaBinOp::And, xab, xad);
                let ovf = alloc(next_val);
                out.push(SsaNode::ICmpImm { dst: ovf, ty, op: SsaICmpOp::SLt, lhs: ovf_bits, imm: 0 });
                let sign_mask = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::AShr, a(), (bits - 1) as u64);
                let max_c = alloc(next_val);
                out.push(SsaNode::Const { dst: max_c, ty, val: (1u64 << (bits - 1)) - 1 });
                let sat = emit_bin(&mut out, next_val, ty, SsaBinOp::Xor, max_c, sign_mask);
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond: ovf, tval: sat, fval: diff });
                d
            }
            SuperOp::Popcnt => {
                if !matches!(ty, SsaTy::I32 | SsaTy::I64) {
                    return None;
                }
                emit_un(&mut out, next_val, ty, SsaUnOp::Popcnt, a())
            }
            SuperOp::VecCnt => emit_vun(&mut out, next_val, SsaVecElem::I8, SsaVecUnOp::Popcnt, a()),

            // Ops without a direct `concorde-opt` `Inst` representation fail cleanly to keep SSA lowering 100% sound.
            SuperOp::Cls
            | SuperOp::VecAddv16B
            | SuperOp::VecAddv4S
            | SuperOp::VecPmull => return None,
        };
        regs.push(dst);
    }

    let out_val = *regs.get(prog.out_reg as usize)?;
    // Strip any `ZExt(I8 -> ty, raw_cmp)` left dead when `CSel`/`CSInc`/`CSInv`/`CSNeg` consumed `raw_cmp` directly.
    if !raw_cmp_of.is_empty() && out.len() > 1 {
        let mut live: FxSet<SsaVal> = FxSet::default();
        live.insert(out_val);
        let mut keep = vec![false; out.len()];
        for idx in (0..out.len()).rev() {
            if out[idx].dst().is_some_and(|d| live.contains(&d)) {
                keep[idx] = true;
                out[idx].for_each_use(|u| {
                    live.insert(u);
                });
            }
        }
        let mut wi = 0usize;
        for ri in 0..out.len() {
            if keep[ri] {
                if wi != ri {
                    out.swap(wi, ri);
                }
                wi += 1;
            }
        }
        out.truncate(wi);
    }
    Some((out, out_val))
}

#[inline]
fn emit_bin(out: &mut Vec<SsaNode>, nv: &mut u32, ty: SsaTy, op: SsaBinOp, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
    let dst = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::IntBin { dst, ty, op, lhs, rhs });
    dst
}

#[inline]
fn emit_bin_imm(out: &mut Vec<SsaNode>, nv: &mut u32, ty: SsaTy, op: SsaBinOp, lhs: SsaVal, imm: u64) -> SsaVal {
    let dst = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::IntBinImm { dst, ty, op, lhs, imm });
    dst
}

#[inline]
fn emit_un(out: &mut Vec<SsaNode>, nv: &mut u32, ty: SsaTy, op: SsaUnOp, src: SsaVal) -> SsaVal {
    let dst = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::IntUn { dst, ty, op, src });
    dst
}

#[inline]
fn emit_shifted(
    out: &mut Vec<SsaNode>,
    nv: &mut u32,
    ty: SsaTy,
    alu: SsaBinOp,
    sh: SsaBinOp,
    a: SsaVal,
    b: SsaVal,
    imm: u64,
    sty: SuperType,
) -> SsaVal {
    let amt = (imm as u32 & sty.shift_mask()) as u64;
    let sb = if amt == 0 { b } else { emit_bin_imm(out, nv, ty, sh, b, amt) };
    emit_bin(out, nv, ty, alu, a, sb)
}

#[inline]
fn widen_i8_if_needed(
    out: &mut Vec<SsaNode>,
    nv: &mut u32,
    ty: SsaTy,
    c: SsaVal,
    raw_cmp_of: &mut FxMap<SsaVal, SsaVal>,
) -> SsaVal {
    if ty == SsaTy::I8 {
        return c;
    }
    let dst = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::ZExt { dst, dst_ty: ty, src_ty: SsaTy::I8, src: c });
    raw_cmp_of.insert(dst, c);
    dst
}

#[inline]
fn emit_cmp_widened(
    out: &mut Vec<SsaNode>,
    nv: &mut u32,
    ty: SsaTy,
    op: SsaICmpOp,
    lhs: SsaVal,
    rhs: SsaVal,
    raw_cmp_of: &mut FxMap<SsaVal, SsaVal>,
) -> SsaVal {
    let c = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::ICmp { dst: c, ty, op, lhs, rhs });
    widen_i8_if_needed(out, nv, ty, c, raw_cmp_of)
}

#[inline]
fn emit_select_cond_i8(
    out: &mut Vec<SsaNode>,
    nv: &mut u32,
    ty: SsaTy,
    raw_v: SsaVal,
    raw_cmp_of: &FxMap<SsaVal, SsaVal>,
) -> SsaVal {
    if let Some(&raw_cmp) = raw_cmp_of.get(&raw_v) {
        return raw_cmp;
    }
    if ty == SsaTy::I8 {
        return raw_v;
    }
    let c0 = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::ICmpImm { dst: c0, ty, op: SsaICmpOp::Ne, lhs: raw_v, imm: 0 });
    c0
}

#[inline]
fn emit_minmax(
    out: &mut Vec<SsaNode>,
    nv: &mut u32,
    ty: SsaTy,
    op: SsaICmpOp,
    a: SsaVal,
    b: SsaVal,
) -> SsaVal {
    let cond = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::ICmp { dst: cond, ty, op, lhs: a, rhs: b });
    let dst = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::Select { dst, ty, cond, tval: a, fval: b });
    dst
}

#[inline]
fn emit_vbin(
    out: &mut Vec<SsaNode>,
    nv: &mut u32,
    elem: SsaVecElem,
    op: SsaVecBinOp,
    lhs: SsaVal,
    rhs: SsaVal,
) -> SsaVal {
    let dst = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::VecBin { dst, elem, op, lhs, rhs });
    dst
}

#[inline]
fn emit_vun(out: &mut Vec<SsaNode>, nv: &mut u32, elem: SsaVecElem, op: SsaVecUnOp, src: SsaVal) -> SsaVal {
    let dst = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::VecUn { dst, elem, op, src });
    dst
}

/// Evaluates a lowered [`SsaNode`] sequence on `inputs` (matching `live_ins`) as a belt-and-suspenders
/// runtime equivalence cross-check against [`eval_prog_cpu`].
pub fn eval_ssa_nodes(
    nodes: &[SsaNode],
    live_ins: &[SsaVal],
    inputs: &[Val128],
    out_val: SsaVal,
) -> Option<Val128> {
    let mut env: FxMap<SsaVal, Val128> = FxMap::with_capacity_and_hasher(live_ins.len() + nodes.len(), Default::default());
    for (&v, &val) in live_ins.iter().zip(inputs.iter()) {
        env.insert(v, val);
    }
    let get = |env: &FxMap<SsaVal, Val128>, v: SsaVal| -> Option<Val128> { env.get(&v).copied() };

    for node in nodes {
        let (dst, res) = match *node {
            SsaNode::Const { dst, ty, val } => (dst, Val128::from_u64(val & ty.mask_u64())),
            SsaNode::Const128 { dst, lo, hi } => (dst, Val128::new(lo, hi)),
            SsaNode::Copy { dst, ty, src } => {
                let s = get(&env, src)?;
                let v = if ty == SsaTy::V128 { s } else { Val128::from_u64(s.lo & ty.mask_u64()) };
                (dst, v)
            }
            SsaNode::IntBin { dst, ty, op, lhs, rhs } => {
                let sty = ty.to_super()?;
                let lv = get(&env, lhs)?;
                let rv = get(&env, rhs)?;
                // `#2787` defense-in-depth: simulate exact ARM64/x86_64 32-bit `& 31` hardware shift masking
                // for sub-32-bit (`I8`/`I16`) variable shifts so any unmasked narrow shift fails bank verification!
                let r = if matches!(ty, SsaTy::I8 | SsaTy::I16)
                    && matches!(op, SsaBinOp::Shl | SsaBinOp::LShr | SsaBinOp::AShr)
                {
                    let mask = ty.mask_u64();
                    let sh = (rv.lo as u32) & 31;
                    let a = lv.lo & mask;
                    let out = match op {
                        SsaBinOp::Shl => a.wrapping_shl(sh) & mask,
                        SsaBinOp::LShr => (a >> sh) & mask,
                        SsaBinOp::AShr => {
                            let sx = sty.sext_i64(a);
                            ((sx >> sh) as u64) & mask
                        }
                        _ => unreachable!(),
                    };
                    Val128::from_u64(out)
                } else {
                    eval_prog_cpu(
                        &SuperProg::new(sty, 2, vec![SuperInst::binary(map_bin_op(op), 0, 1)], 2),
                        &[lv, rv],
                    )
                };
                (dst, r)
            }
            SsaNode::IntBinImm { dst, ty, op, lhs, imm } => {
                let sty = ty.to_super()?;
                let r = eval_prog_cpu(
                    &SuperProg::new(
                        sty,
                        1,
                        vec![SuperInst::konst(imm), SuperInst::binary(map_bin_op(op), 0, 1)],
                        2,
                    ),
                    &[get(&env, lhs)?],
                );
                (dst, r)
            }
            SsaNode::IntUn { dst, ty, op, src } => {
                let sty = ty.to_super()?;
                let sop = match op {
                    SsaUnOp::Neg => SuperOp::Neg,
                    SsaUnOp::Not => SuperOp::Not,
                    SsaUnOp::Clz => SuperOp::Clz,
                    SsaUnOp::Rbit => SuperOp::Rbit,
                    SsaUnOp::Bswap => match sty {
                        SuperType::I16 => SuperOp::Rev16,
                        SuperType::I32 => SuperOp::Rev32,
                        SuperType::I64 => SuperOp::Rev64,
                        _ => return None,
                    },
                    SsaUnOp::Popcnt => SuperOp::Popcnt,
                };
                let r = eval_prog_cpu(&SuperProg::new(sty, 1, vec![SuperInst::unary(sop, 0)], 1), &[get(&env, src)?]);
                (dst, r)
            }
            SsaNode::PtrIdx { dst, base, idx, scale } => {
                let b = get(&env, base)?.lo;
                let i = get(&env, idx)?.lo;
                (dst, Val128::from_u64(b.wrapping_add(i.wrapping_shl((scale as u32) & 63))))
            }
            SsaNode::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
                let sty = ty.to_super()?;
                let sop = if is_sub { SuperOp::MSub } else { SuperOp::MAdd };
                let r = eval_prog_cpu(
                    &SuperProg::new(sty, 3, vec![SuperInst::ternary(sop, 0, 1, 2)], 3),
                    &[get(&env, lhs)?, get(&env, rhs)?, get(&env, acc)?],
                );
                (dst, r)
            }
            SsaNode::ICmp { dst, ty, op, lhs, rhs } => {
                let sty = ty.to_super()?;
                let (sop, swap) = map_icmp_op(op);
                let (x, y) = if swap { (get(&env, rhs)?, get(&env, lhs)?) } else { (get(&env, lhs)?, get(&env, rhs)?) };
                let r = eval_prog_cpu(&SuperProg::new(sty, 2, vec![SuperInst::binary(sop, 0, 1)], 2), &[x, y]);
                (dst, Val128::from_u64(r.lo & 1))
            }
            SsaNode::ICmpImm { dst, ty, op, lhs, imm } => {
                let sty = ty.to_super()?;
                let (sop, swap) = map_icmp_op(op);
                let kv = Val128::from_u64(imm & ty.mask_u64());
                let (x, y) = if swap { (kv, get(&env, lhs)?) } else { (get(&env, lhs)?, kv) };
                let r = eval_prog_cpu(&SuperProg::new(sty, 2, vec![SuperInst::binary(sop, 0, 1)], 2), &[x, y]);
                (dst, Val128::from_u64(r.lo & 1))
            }
            SsaNode::Select { dst, ty, cond, tval, fval } => {
                let c = get(&env, cond)?;
                let chosen = if c.lo != 0 { get(&env, tval)? } else { get(&env, fval)? };
                (dst, Val128::from_u64(chosen.lo & ty.mask_u64()))
            }
            SsaNode::ZExt { dst, dst_ty, src_ty, src } => {
                let s = get(&env, src)?.lo & src_ty.mask_u64();
                (dst, Val128::from_u64(s & dst_ty.mask_u64()))
            }
            SsaNode::SExt { dst, dst_ty, src_ty, src } => {
                let sty = src_ty.to_super()?;
                let sx = sty.sext_i64(get(&env, src)?.lo) as u64;
                (dst, Val128::from_u64(sx & dst_ty.mask_u64()))
            }
            SsaNode::Trunc { dst, dst_ty, src, .. } => {
                (dst, Val128::from_u64(get(&env, src)?.lo & dst_ty.mask_u64()))
            }
            SsaNode::VecBin { dst, elem, op, lhs, rhs } => {
                let (sop, swap) = map_vec_bin(elem, op)?;
                let (x, y) = if swap { (get(&env, rhs)?, get(&env, lhs)?) } else { (get(&env, lhs)?, get(&env, rhs)?) };
                let r = eval_prog_cpu(&SuperProg::new(SuperType::V128, 2, vec![SuperInst::binary(sop, 0, 1)], 2), &[x, y]);
                (dst, r)
            }
            SsaNode::VecUn { dst, elem, op, src } => {
                let (sop, imm) = map_vec_un(elem, op)?;
                let si = if sop.uses_imm() { SuperInst::reg_imm(sop, 0, imm) } else { SuperInst::unary(sop, 0) };
                let r = eval_prog_cpu(&SuperProg::new(SuperType::V128, 1, vec![si], 1), &[get(&env, src)?]);
                (dst, r)
            }
            SsaNode::VecBsl { dst, mask, tval, fval } => {
                let r = eval_prog_cpu(
                    &SuperProg::new(SuperType::V128, 3, vec![SuperInst::ternary(SuperOp::VecBsl, 0, 1, 2)], 3),
                    &[get(&env, mask)?, get(&env, tval)?, get(&env, fval)?],
                );
                (dst, r)
            }
            SsaNode::VecReduceAdd { .. } | SsaNode::Opaque { .. } => return None,
        };
        env.insert(dst, res);
    }

    env.get(&out_val).copied()
}

/// Verifies that lowered `nodes` agree bit-for-bit with `bank.expected` on every vector in `bank`.
pub fn verify_lowered_ssa_nodes(
    nodes: &[SsaNode],
    live_ins: &[SsaVal],
    out_val: SsaVal,
    bank: &VecBank,
) -> bool {
    let n_in = bank.n_inputs as usize;
    for (row, &exp) in bank.inputs.iter().zip(bank.expected.iter()) {
        let Some(got) = eval_ssa_nodes(nodes, live_ins, &row[..n_in], out_val) else {
            return false;
        };
        if got.mask_for(bank.ty) != exp.mask_for(bank.ty) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// 4. Hours-Scalable Budget Parser, UCB1 Cone Bandit & Progress Ticker
// ---------------------------------------------------------------------------

/// Search time budget specification (`500ms`, `30s`, `10m`, `6h`, `2d`, or `inf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetSpec {
    Duration(Duration),
    Infinite,
}

impl BudgetSpec {
    #[inline]
    pub fn from_ms(ms: u64) -> Self {
        Self::Duration(Duration::from_millis(ms))
    }

    #[inline]
    pub fn is_zero(self) -> bool {
        matches!(self, Self::Duration(d) if d.is_zero())
    }

    #[inline]
    pub fn is_expired(self, start: Instant) -> bool {
        match self {
            Self::Infinite => false,
            Self::Duration(d) => start.elapsed() >= d,
        }
    }

    #[inline]
    pub fn remaining(self, start: Instant) -> Option<Duration> {
        match self {
            Self::Infinite => None,
            Self::Duration(d) => Some(d.saturating_sub(start.elapsed())),
        }
    }
}

/// Parses a human-readable budget string (`"500ms"`, `"30s"`, `"10m"`, `"6h"`, `"1d"`, `"inf"`,
/// `"infinite"`, `"unlimited"`, or bare milliseconds `"5000"`).
pub fn parse_budget_spec(s: &str) -> Result<BudgetSpec, String> {
    let raw = s.trim().to_ascii_lowercase();
    if raw.is_empty() {
        return Err("empty superopt budget".into());
    }
    if matches!(raw.as_str(), "inf" | "infinite" | "unlimited" | "forever") {
        return Ok(BudgetSpec::Infinite);
    }
    let parse_u64 = |num: &str| {
        num.parse::<u64>()
            .map_err(|_| format!("invalid superopt budget `{s}` (expected e.g. `500ms`, `30s`, `10m`, `6h`, `inf`)"))
    };
    if let Some(n) = raw.strip_suffix("ms") {
        return Ok(BudgetSpec::Duration(Duration::from_millis(parse_u64(n)?)));
    }
    if let Some(n) = raw.strip_suffix('s') {
        return Ok(BudgetSpec::Duration(Duration::from_secs(parse_u64(n)?)));
    }
    if let Some(n) = raw.strip_suffix('m') {
        return Ok(BudgetSpec::Duration(Duration::from_secs(parse_u64(n)?.saturating_mul(60))));
    }
    if let Some(n) = raw.strip_suffix('h') {
        return Ok(BudgetSpec::Duration(Duration::from_secs(parse_u64(n)?.saturating_mul(3600))));
    }
    if let Some(n) = raw.strip_suffix('d') {
        return Ok(BudgetSpec::Duration(Duration::from_secs(parse_u64(n)?.saturating_mul(86_400))));
    }
    // Bare integer defaults to milliseconds (backward-compatible with `-C superopt-budget=500`).
    Ok(BudgetSpec::Duration(Duration::from_millis(parse_u64(&raw)?)))
}

/// In place of a time limit where only the number of cycles ends the search.
const NO_LIMIT: Duration = Duration::from_secs(24 * 3600);

/// Adaptive window-widening schedule for hours-long runs (`4 -> 8 -> 12 -> 16 -> 24` ops).
pub const DEFAULT_WINDOW_TIERS: &[usize] = &[4, 8, 12, 16, 24];

/// Configuration for [`PortfolioRunner`].
#[derive(Clone, Debug)]
pub struct PortfolioCfg {
    pub budget: BudgetSpec,
    /// Ends the search after this many cycles. With an infinite budget the lookup of known rewrites and the e-graphs then
    /// have no time limit either, so what they find does not depend on how busy the machine is.
    pub cycles: Option<usize>,
    /// Optional persistent Lemma DB file (`~/.cache/concorde/superopt_lemmas.db` or `--superopt-cache`).
    pub cache_path: Option<PathBuf>,
    /// Enable live Apple Silicon `MAP_JIT` cycle-counter hardware oracle (`--superopt-oracle`).
    pub enable_oracle: bool,
    /// Print live periodic stderr progress updates (`--superopt-progress`).
    pub progress: bool,
    /// Enable Metal GPU 262k-candidate evaluator when available.
    pub use_gpu: bool,
    /// Optimize for code size instead of critical-path latency.
    pub prefer_size: bool,
    /// Target microarchitecture for cost-guided extraction and search (`Arm64` or `X86_64`).
    pub arch: SuperArch,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Periodic Lemma DB checkpoint cadence in seconds (default 30s).
    pub checkpoint_interval_secs: u64,
    /// CDCL SAT conflict budget per equivalence query.
    pub sat_conflict_budget: u32,
    /// Adaptive window-widening tiers (`4 -> 8 -> 12 -> 16 -> 24`).
    pub window_tiers: Vec<usize>,
    /// Enable R-2 E-Path multi-block CFG equality saturation on hot inner loops (`loop_depth >= 1`).
    pub enable_epath: bool,
}

impl Default for PortfolioCfg {
    fn default() -> Self {
        Self {
            budget: BudgetSpec::from_ms(500),
            cycles: None,
            cache_path: None,
            enable_oracle: false,
            progress: false,
            use_gpu: true,
            prefer_size: false,
            arch: SuperArch::Arm64,
            seed: 0xC0C0_DE57_2026_0065,
            checkpoint_interval_secs: 30,
            sat_conflict_budget: 20_000,
            window_tiers: DEFAULT_WINDOW_TIERS.to_vec(),
            enable_epath: true,
        }
    }
}

/// Aggregate telemetry returned by [`PortfolioRunner`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortfolioStats {
    pub cones_extracted: usize,
    pub unique_dags: usize,
    pub lemma_hits: usize,
    pub egraph_rewrites: usize,
    pub epath_rewrites: usize,
    pub obs_equiv_rewrites: usize,
    pub mcts_rewrites: usize,
    pub stoke_rewrites: usize,
    pub synth_rewrites: usize,
    pub sat_proven: usize,
    pub sat_counterexamples: usize,
    pub oracle_evals: usize,
    pub oracle_wins: usize,
    pub lemmas_learned: usize,
    pub gpu_dispatches: u64,
    pub gpu_cands_eval: u64,
    pub cycles_completed: usize,
    pub max_window_reached: usize,
    pub cones_improved: usize,
    pub sites_patched: usize,
    pub total_cost_before: u64,
    pub total_cost_after: u64,
    pub stopped_by_sigint: bool,
    pub elapsed_ms: u64,
}

impl PortfolioStats {
    pub fn format_summary(&self) -> String {
        let pct = if self.total_cost_before > 0 {
            let saved = self.total_cost_before.saturating_sub(self.total_cost_after) as f64;
            saved * 100.0 / (self.total_cost_before as f64)
        } else {
            0.0
        };
        let secs = (self.elapsed_ms.max(1) as f64) / 1000.0;
        let mcps = (self.gpu_cands_eval as f64) / 1e6 / secs;
        format!(
            "cones={}/{} improved={} sites={} proven={} ce={} lemmas={} (hits={} eg={} obs={} mcts={} stoke={} synth={} oracle={}/{}) gpu={}disp/{}c({:.2}M/s) max_win={} cycles={} gain=-{:.1}% ({}ms{})",
            self.unique_dags,
            self.cones_extracted,
            self.cones_improved,
            self.sites_patched,
            self.sat_proven,
            self.sat_counterexamples,
            self.lemmas_learned,
            self.lemma_hits,
            self.egraph_rewrites,
            self.obs_equiv_rewrites,
            self.mcts_rewrites,
            self.stoke_rewrites,
            self.synth_rewrites,
            self.oracle_wins,
            self.oracle_evals,
            self.gpu_dispatches,
            self.gpu_cands_eval,
            mcps,
            self.max_window_reached,
            self.cycles_completed,
            pct,
            self.elapsed_ms,
            if self.stopped_by_sigint { " SIGINT" } else { "" },
        )
    }
}

/// UCB1 multi-armed bandit scheduler over hot cones weighted by `log10(1 + total_weight)`.
///
/// Guarantees every hot cone gets explored, while hours-long search continually allocates more cycles
/// to high-leverage cones that keep yielding real cost reductions without ever getting stuck on a
/// saturated cone.
#[derive(Clone, Debug)]
pub struct ConeBandit {
    visits: Vec<u64>,
    rewards: Vec<f64>,
    priors: Vec<f64>,
    total_visits: u64,
}

impl ConeBandit {
    pub fn new(weights: &[u64]) -> Self {
        let priors = weights
            .iter()
            .map(|&w| ((w as f64) + 1.0).log10().max(0.5))
            .collect();
        Self {
            visits: vec![0; weights.len()],
            rewards: vec![0.0; weights.len()],
            priors,
            total_visits: 0,
        }
    }

    /// Loop-Depth³ hot-cone bandit prior: boosts inner-loop cones by `1 << (loop_depth * 3).min(12)`
    /// (`8×` for depth 1, `64×` for depth 2, `512×` for depth 3) × `1 + ln(1 + total_weight)` so
    /// `-O4` hammers hot inner loops FIRST instead of flat non-loop boilerplate!
    pub fn new_with_depths(weights: &[u64], depths: &[u8]) -> Self {
        let priors = weights
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let d = depths.get(i).copied().unwrap_or(0);
                let depth_boost = loop_weight(d) as f64;
                let site_factor = 1.0 + (w as f64).ln_1p();
                (depth_boost * site_factor).max(0.5)
            })
            .collect();
        Self {
            visits: vec![0; weights.len()],
            rewards: vec![0.0; weights.len()],
            priors,
            total_visits: 0,
        }
    }

    /// Picks the next cone index to search using UCB1 + hotness prior.
    pub fn select(&self) -> Option<usize> {
        if self.visits.is_empty() {
            return None;
        }
        let log_n = ((self.total_visits.max(1)) as f64).ln().max(1.0);
        let mut best_i = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for i in 0..self.visits.len() {
            let v = self.visits[i];
            let score = if v == 0 {
                // Visit every unvisited cone once in descending hotness order first.
                1e9 + self.priors[i]
            } else {
                let mean = self.rewards[i] / (v as f64);
                let explore = 1.414 * (log_n / (v as f64)).sqrt();
                mean + explore * self.priors[i]
            };
            if score > best_score {
                best_score = score;
                best_i = i;
            }
        }
        Some(best_i)
    }

    /// Picks up to `max_k` distinct cone indices sorted by descending UCB1 + hotness score
    /// (deterministic tie-break by ascending index) for a parallel multi-core search wave.
    pub fn select_batch(&self, max_k: usize) -> Vec<usize> {
        let n = self.visits.len();
        if n == 0 || max_k == 0 {
            return Vec::new();
        }
        let log_n = ((self.total_visits.max(1)) as f64).ln().max(1.0);
        let mut scored: Vec<(usize, f64)> = (0..n)
            .map(|i| {
                let v = self.visits[i];
                let score = if v == 0 {
                    1e9 + self.priors[i]
                } else {
                    let mean = self.rewards[i] / (v as f64);
                    let explore = 1.414 * (log_n / (v as f64)).sqrt();
                    mean + explore * self.priors[i]
                };
                (i, score)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.into_iter().take(max_k).map(|(i, _)| i).collect()
    }

    /// Records the fractional cost improvement (`0.0` if no improvement, `> 0.0` if strictly cheaper).
    pub fn update(&mut self, idx: usize, reward: f64) {
        if idx < self.visits.len() {
            self.visits[idx] += 1;
            self.rewards[idx] += reward.max(0.0);
            self.total_visits += 1;
        }
    }
}

/// Throttled live stderr progress ticker for multi-minute / multi-hour superopt runs.
pub struct ProgressReporter {
    enabled: bool,
    start: Instant,
    last_emit: Instant,
    min_interval: Duration,
}

impl ProgressReporter {
    pub fn new(enabled: bool, min_interval: Duration) -> Self {
        let now = Instant::now();
        Self { enabled, start: now, last_emit: now.checked_sub(min_interval).unwrap_or(now), min_interval }
    }

    pub fn maybe_report(&mut self, tier: usize, stats: &PortfolioStats, force: bool) {
        if !self.enabled {
            return;
        }
        let now = Instant::now();
        if !force && now.duration_since(self.last_emit) < self.min_interval {
            return;
        }
        self.last_emit = now;
        let secs = self.start.elapsed().as_secs();
        let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
        eprintln!("[superopt {h:02}:{m:02}:{s:02}] tier={tier}op {}", stats.format_summary());
    }
}

/// Pluggable engine callback interface executed by [`PortfolioRunner`].
///
/// Kept as a clean trait so [`PortfolioRunner`] can be tested deterministically in isolation AND
/// driven directly by the concrete Wave 65 engines (`lemma_db`, `egraph`, `obs_equiv`, `gpu_eval`,
/// `mcts`, `stoke_pt`, `synth`, `prover`, `bench_oracle`) once wired in `lib.rs`.
pub trait PortfolioEngines {
    /// Stage 0: Persistent Lemma DB lookup by canonical cone key.
    fn lookup_lemma(&mut self, _cone: &HotCone) -> Option<SuperProg> {
        None
    }
    /// Stage 1: Guided E-Graph equality saturation + Apple Silicon critical-path extraction.
    fn run_egraph(&mut self, _prog: &SuperProg, _cost_model: AppleCostModel, _budget: Duration) -> Option<SuperProg> {
        None
    }
    /// Stage 2: GPU/CPU Observational-Equivalence semantic bottom-up synthesis.
    fn run_obs_equiv(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration) -> Vec<SuperProg> {
        Vec::new()
    }
    /// Stage 3a: AlphaDev-style PUCT MCTS step-by-step search.
    fn run_mcts(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration, _seed: u64) -> Vec<SuperProg> {
        Vec::new()
    }
    /// Stage 3b: Multi-island Parallel Tempering STOKE MCMC search.
    fn run_stoke_pt(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration, _seed: u64) -> Vec<SuperProg> {
        Vec::new()
    }
    /// Stage 3c: Algebraic / CEGIS magic-constant synthesis.
    fn run_const_synth(&mut self, _prog: &SuperProg, _bank: &VecBank) -> Vec<SuperProg> {
        Vec::new()
    }
    /// Formal CEGIS equivalence proof: returns `Ok(true)` iff formally UNSAT-equivalent across ALL inputs,
    /// `Ok(false)` on unknown/timeout, or `Err(cex_inputs)` when SAT finds a real counterexample!
    fn prove_equiv(
        &mut self,
        orig: &SuperProg,
        cand: &SuperProg,
        conflict_budget: u32,
    ) -> Result<bool, [Val128; MAX_SUPER_INPUTS]>;
    /// Dynamic E-Graph learned-lemma feedback: injects a newly proven `(orig -> best)` rewrite rule.
    fn inject_learned_lemma(&mut self, _orig: &SuperProg, _best: &SuperProg) {}
    /// Stage 3d: Hardware-in-the-Loop live Apple Silicon `MAP_JIT` cycle-counter oracle ranking top-K proven candidates.
    fn rank_with_oracle(&mut self, _candidates: &[SuperProg], _bank: &VecBank) -> Option<usize> {
        None
    }
    /// Persists a proven `(key, orig -> best)` entry into the Lemma DB.
    fn store_lemma(&mut self, _key: u64, _orig: &SuperProg, _best: &SuperProg, _engine: &'static str) {}
    /// Periodic atomic checkpoint flush of the Lemma DB to disk.
    fn checkpoint_db(&mut self) {}
    /// Returns `(gpu_dispatches, gpu_cands_eval)` telemetry from any underlying Metal GPU evaluator.
    fn gpu_telemetry(&self) -> (u64, u64) {
        (0, 0)
    }
}

/// Live Wave 65 engine suite uniting all 8 concrete SOTA engines:
/// `LemmaDb` + `CheckpointManager` + `egraph` + `obs_equiv` + `synth` + `mcts` + `stoke_pt` +
/// `prover` (128-op CEGIS SAT) + `BenchOracle` (live Apple Silicon `MAP_JIT` `cntvct_el0`) +
/// shared Metal GPU `Evaluator` (`Arc<Mutex<Evaluator>>`).
pub struct ConcretePortfolioEngines {
    pub db: LemmaDb,
    pub checkpoint: CheckpointManager,
    pub learned_lemmas: Vec<LearnedLemma>,
    pub oracle: Option<BenchOracle>,
    pub gpu: Option<SharedEvaluator>,
    pub prefer_size: bool,
    pub arch: SuperArch,
    pub sat_conflict_budget: u32,
    pub max_ops: usize,
    /// Wave 121 (`FTLC #2`): Pairs `(orig.canonical_hash(), opt.canonical_hash())` formally SAT-proven
    /// in THIS process so Stage-0 `LemmaDb` lookups across tiers/passes accept with 0 redundant SAT calls!
    pub verified_in_process: FxSet<(u64, u64)>,
    /// Wave 121 (`FTLC #2`): Stage-1 `(cone.key, pareto, deep)` memo keys already saturated with 0 wins
    /// at `stage1_no_win_learned_len` so wider tiers / Pass 2 skip redundant E-Graph + Exotic saturation!
    pub stage1_no_win_cones: FxSet<u64>,
    pub stage1_no_win_learned_len: usize,
}

impl ConcretePortfolioEngines {
    pub fn from_cfg(cfg: &PortfolioCfg) -> Self {
        let db = match (&cfg.cache_path, cfg.arch) {
            (Some(p), SuperArch::Arm64) => LemmaDb::load_or_empty(p).unwrap_or_default(),
            (None, SuperArch::Arm64) if std::env::var_os("CONCORDE_NO_LEMMA_DB").is_none() => {
                let def = LemmaDb::default_cache_path();
                if def.exists() { LemmaDb::load(&def).unwrap_or_default() } else { LemmaDb::new() }
            }
            _ => LemmaDb::new(),
        };
        let checkpoint = CheckpointManager::new(
            if cfg.arch == SuperArch::Arm64 { cfg.cache_path.clone() } else { None },
            Duration::from_secs(cfg.checkpoint_interval_secs.max(1)),
        );
        // Seed E-Graph learned lemmas from all previously proven ARM64 Lemma DB entries (cross-run compounding!).
        let mut learned_lemmas = Vec::new();
        if cfg.arch == SuperArch::Arm64 {
            for entry in db.entries() {
                if entry.proven && learned_lemmas.len() < 256 {
                    learned_lemmas.push(LearnedLemma {
                        name: format!("db_{:016x}", entry.key.orig_hash),
                        ty: entry.orig.ty,
                        lhs: entry.orig.clone(),
                        rhs: entry.opt.clone(),
                    });
                }
            }
        }
        let oracle = if cfg.enable_oracle && cfg.arch == SuperArch::Arm64 && is_hardware_oracle_supported() {
            let mut ocfg = OracleConfig::fast();
            ocfg.prefer_size = cfg.prefer_size;
            Some(BenchOracle::new(ocfg))
        } else {
            None
        };
        let gpu = if twin_by_env() || cfg.use_gpu && !gpu_disabled_by_env() {
            Some(Arc::new(Mutex::new(Evaluator::new(true))))
        } else {
            None
        };
        let max_ops = cfg.window_tiers.iter().copied().max().unwrap_or(12).clamp(4, MAX_SUPER_OPS);
        let learned_len = learned_lemmas.len();
        Self {
            db,
            checkpoint,
            learned_lemmas,
            oracle,
            gpu,
            prefer_size: cfg.prefer_size,
            arch: cfg.arch,
            sat_conflict_budget: cfg.sat_conflict_budget,
            max_ops,
            verified_in_process: FxSet::default(),
            stage1_no_win_cones: FxSet::default(),
            stage1_no_win_learned_len: learned_len,
        }
    }

    #[inline]
    pub fn mark_verified_in_process(&mut self, orig: &SuperProg, opt: &SuperProg) {
        if self.verified_in_process.len() < 65_536 {
            self.verified_in_process.insert((orig.canonical_hash(), opt.canonical_hash()));
        }
    }

    #[inline]
    pub fn is_verified_in_process(&self, orig: &SuperProg, opt: &SuperProg) -> bool {
        self.verified_in_process.contains(&(orig.canonical_hash(), opt.canonical_hash()))
    }

    #[inline]
    pub fn sync_stage1_no_win_epoch(&mut self) {
        if self.stage1_no_win_learned_len != self.learned_lemmas.len() {
            self.stage1_no_win_cones.clear();
            self.stage1_no_win_learned_len = self.learned_lemmas.len();
        }
    }
}

/// Process-wide bounded negative cache of `(orig_hash, cand_hash)` pairs that timed out under fast `-O3`
/// proof caps (`<= 12ms`), preventing repeated SAT timeouts on identical `std`/`libtest` cones across passes/crates
/// while leaving `-O4` / deep / `Infinite` budgets 100% untouched!
static FAST_O3_TIMEOUT_CACHE: std::sync::OnceLock<Mutex<FxSet<(u64, u64)>>> = std::sync::OnceLock::new();

#[inline]
fn fast_o3_proof_timed_out(orig: &SuperProg, cand: &SuperProg) -> bool {
    let key = (orig.canonical_hash(), cand.canonical_hash());
    FAST_O3_TIMEOUT_CACHE
        .get_or_init(|| Mutex::new(FxSet::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
}

#[inline]
fn record_fast_o3_proof_timeout(orig: &SuperProg, cand: &SuperProg) {
    let key = (orig.canonical_hash(), cand.canonical_hash());
    let mut g = FAST_O3_TIMEOUT_CACHE
        .get_or_init(|| Mutex::new(FxSet::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if g.len() < 8_192 {
        g.insert(key);
    }
}

impl ConcretePortfolioEngines {

    #[inline]
    fn source_for(name: &'static str) -> LemmaSource {
        match name {
            "egraph" => LemmaSource::EGraph,
            "obs_equiv" => LemmaSource::ObsEquiv,
            "mcts" => LemmaSource::Mcts,
            "stoke_pt" => LemmaSource::StokePt,
            "synth" => LemmaSource::Algebraic,
            "oracle" => LemmaSource::HilOracle,
            _ => LemmaSource::Unknown,
        }
    }
}

impl PortfolioEngines for ConcretePortfolioEngines {
    fn lookup_lemma(&mut self, cone: &HotCone) -> Option<SuperProg> {
        if self.arch != SuperArch::Arm64 {
            return None;
        }
        self.db
            .lookup_and_hit(&cone.orig, self.prefer_size)
            .filter(|e| e.proven)
            .map(|e| e.opt.clone())
    }

    fn run_egraph(&mut self, prog: &SuperProg, cost_model: AppleCostModel, budget: Duration) -> Option<SuperProg> {
        let ms = (budget.as_millis() as u64).max(1);
        let cfg = if ms <= 8 { SaturationCfg::fast() } else { SaturationCfg::deep(ms) };
        let (mut best, _st) = egraph::optimize_prog(prog, cost_model, &cfg, &self.learned_lemmas);
        if let Some((ex_sp, ex_cc)) = try_exotic_coextract(prog, cost_model, self.sat_conflict_budget)
            && ex_cc.is_strictly_better_than(cost_model.cost(&best))
        {
            best = ex_sp;
        }
        if best != *prog { Some(best) } else { None }
    }

    fn run_obs_equiv(&mut self, prog: &SuperProg, bank: &VecBank, budget: Duration) -> Vec<SuperProg> {
        let mut local_bank = bank.clone();
        let cfg = ObsEquivCfg {
            budget_ms: (budget.as_millis() as u64).max(1),
            max_ops: self.max_ops.min(12),
            max_depth: 4,
            cost_model: AppleCostModel::for_arch(self.prefer_size, self.arch),
            sat_conflict_budget: self.sat_conflict_budget,
            ..ObsEquivCfg::default()
        };
        let rep = search_obs_equiv_with_gpu(prog, &mut local_bank, &cfg, self.gpu.as_ref());
        if !rep.pareto.is_empty() {
            rep.pareto.into_iter().map(|(p, _)| p).collect()
        } else {
            rep.best.into_iter().map(|(p, _)| p).collect()
        }
    }

    fn run_mcts(&mut self, prog: &SuperProg, bank: &VecBank, budget: Duration, seed: u64) -> Vec<SuperProg> {
        let mut local_bank = bank.clone();
        let cfg = MctsCfg {
            budget_ms: (budget.as_millis() as u64).max(1),
            max_ops: self.max_ops.min(16),
            seed,
            cost_model: AppleCostModel::for_arch(self.prefer_size, self.arch),
            sat_conflict_budget: self.sat_conflict_budget,
            ..MctsCfg::default()
        };
        let rep = search_mcts_with_gpu(prog, &mut local_bank, cfg, self.gpu.as_ref());
        rep.best.into_iter().map(|(p, _)| p).collect()
    }

    fn run_stoke_pt(&mut self, prog: &SuperProg, bank: &VecBank, budget: Duration, seed: u64) -> Vec<SuperProg> {
        let mut local_bank = bank.clone();
        let cfg = StokePtCfg {
            budget_ms: (budget.as_millis() as u64).max(1),
            max_ops: self.max_ops,
            seed,
            cost_model: AppleCostModel::for_arch(self.prefer_size, self.arch),
            sat_conflict_budget: self.sat_conflict_budget,
            ..StokePtCfg::default()
        };
        let rep = search_stoke_pt_with_gpu(prog, &mut local_bank, cfg, self.gpu.as_ref());
        if !rep.pareto.is_empty() {
            rep.pareto.into_iter().map(|(p, _)| p).collect()
        } else {
            rep.best.into_iter().map(|(p, _)| p).collect()
        }
    }

    fn run_const_synth(&mut self, prog: &SuperProg, bank: &VecBank) -> Vec<SuperProg> {
        let mut local_bank = bank.clone();
        let rep = synthesize_algebraic(
            prog,
            &mut local_bank,
            AppleCostModel::for_arch(self.prefer_size, self.arch),
            self.sat_conflict_budget,
        );
        rep.best.into_iter().map(|(p, _)| p).collect()
    }

    fn prove_equiv(
        &mut self,
        orig: &SuperProg,
        cand: &SuperProg,
        conflict_budget: u32,
    ) -> Result<bool, [Val128; MAX_SUPER_INPUTS]> {
        match prove_super_equiv_tiered(orig, cand, conflict_budget) {
            SuperProveResult::Proven => Ok(true),
            SuperProveResult::Counterexample(cex) => Err(cex),
            SuperProveResult::Unknown => Ok(false),
        }
    }

    fn inject_learned_lemma(&mut self, orig: &SuperProg, best: &SuperProg) {
        if self.learned_lemmas.len() >= 1024 || orig.insts.len() > 10 || orig.insts.is_empty() {
            return;
        }
        let h = orig.canonical_hash();
        let name = format!("learned_{h:016x}");
        if !self.learned_lemmas.iter().any(|l| l.lhs == *orig && l.rhs == *best) {
            self.learned_lemmas.push(LearnedLemma {
                name,
                ty: orig.ty,
                lhs: orig.clone(),
                rhs: best.clone(),
            });
        }
    }

    fn rank_with_oracle(&mut self, candidates: &[SuperProg], bank: &VecBank) -> Option<usize> {
        let oracle = self.oracle.as_ref()?;
        let ranked = oracle.rank_candidates(candidates, Some(bank));
        ranked.first().map(|r| r.candidate_index)
    }

    fn store_lemma(&mut self, _key: u64, orig: &SuperProg, best: &SuperProg, engine: &'static str) {
        if self.arch == SuperArch::Arm64 {
            let entry = LemmaEntry::new(orig.clone(), best.clone(), self.prefer_size, Self::source_for(engine), true);
            self.db.insert_if_better(entry);
        }
    }

    fn checkpoint_db(&mut self) {
        let _ = self.checkpoint.maybe_flush(&mut self.db);
    }

    fn gpu_telemetry(&self) -> (u64, u64) {
        self.gpu
            .as_ref()
            .and_then(|g| g.lock().ok().map(|ev| ev.telemetry()))
            .unwrap_or((0, 0))
    }
}

/// Wave 115 Exotic-to-`SuperProg` Bridge:
/// Fast-paths `ep.to_super_prog()`, and when `ep` contains Wave 121–130 exotic ops without a direct 1:1
/// `SuperOp` variant (`A64XorRor`, `X64Shrd`, `X64Lea` with non-zero `disp`, `A64Bcax`, `A64Xar`, `A64Rax1`,
/// `A64Bfxil(lsb > 0)`), expands them into exact 1–2 op `SuperInst` sequences (which ARM64/x86_64 `isel`/`peep`
/// fuse back into native hardware instructions!) so ZERO verified exotic wins get dropped!
pub fn lower_exotic_prog_with_bridge(ep: &ExoticProg) -> Option<SuperProg> {
    if let Some(sp) = ep.to_super_prog() {
        return Some(sp.dce());
    }
    if !ep.is_valid() || ep.n_inputs as usize > MAX_SUPER_INPUTS {
        return None;
    }
    let ty = ep.width.to_super_type();
    let bits = ty.bits();
    let mask = ty.scalar_mask();
    let sm = ty.shift_mask();
    let n_in = ep.n_inputs;
    let mut insts: Vec<SuperInst> = Vec::with_capacity(ep.insts.len() + 4);
    let mut reg_map: Vec<u8> = Vec::with_capacity(n_in as usize + ep.insts.len());
    for i in 0..n_in {
        reg_map.push(i);
    }
    let push_inst = |insts: &mut Vec<SuperInst>, si: SuperInst| -> Option<u8> {
        if insts.len() >= MAX_SUPER_OPS {
            return None;
        }
        let r = n_in + insts.len() as u8;
        insts.push(si);
        Some(r)
    };
    for ei in &ep.insts {
        let ar = ei.op.arity() as usize;
        let ra = if ar >= 1 { *reg_map.get(ei.a as usize)? } else { 0 };
        let rb = if ar >= 2 { *reg_map.get(ei.b as usize)? } else { 0 };
        let rc = if ar >= 3 { *reg_map.get(ei.c as usize)? } else { 0 };
        let out_r = match ei.op {
            ExoticOp::A64XorRor if ty.is_scalar() => {
                let s = (ei.imm as u32) & sm;
                if s == 0 {
                    push_inst(&mut insts, SuperInst::binary(SuperOp::Xor, ra, rb))?
                } else {
                    let rot = push_inst(&mut insts, SuperInst::reg_imm(SuperOp::RorImm, rb, s as u64))?;
                    push_inst(&mut insts, SuperInst::binary(SuperOp::Xor, ra, rot))?
                }
            }
            ExoticOp::X64Shrd if ty.is_scalar() => {
                let s = (ei.imm as u32) & sm;
                if s == 0 {
                    push_inst(&mut insts, SuperInst::unary(SuperOp::Copy, ra))?
                } else {
                    push_inst(&mut insts, SuperInst::extr(rb, ra, s as u8))?
                }
            }
            ExoticOp::X64Lea if ty.is_scalar() => {
                let (scale, disp) = unpack_lea_imm(ei.imm);
                let base_sum = if scale == 0 {
                    push_inst(&mut insts, SuperInst::binary(SuperOp::Add, ra, rb))?
                } else {
                    push_inst(&mut insts, SuperInst::shifted(SuperOp::AddLsl, ra, rb, scale as u8))?
                };
                let d_u64 = (disp as i64 as u64) & mask;
                if d_u64 == 0 {
                    base_sum
                } else {
                    push_inst(&mut insts, SuperInst::reg_imm(SuperOp::AddImm, base_sum, d_u64))?
                }
            }
            ExoticOp::A64Bcax => {
                let (bic_op, xor_op) = if ty.is_vec() {
                    (SuperOp::VecBic, SuperOp::VecXor)
                } else {
                    (SuperOp::Bic, SuperOp::Xor)
                };
                let t = push_inst(&mut insts, SuperInst::binary(bic_op, rb, rc))?;
                push_inst(&mut insts, SuperInst::binary(xor_op, ra, t))?
            }
            ExoticOp::A64Xar if ty.is_scalar() => {
                let x = push_inst(&mut insts, SuperInst::binary(SuperOp::Xor, ra, rb))?;
                let s = (ei.imm as u32) & sm;
                if s == 0 {
                    x
                } else {
                    push_inst(&mut insts, SuperInst::reg_imm(SuperOp::RorImm, x, s as u64))?
                }
            }
            ExoticOp::A64Rax1 if ty.is_scalar() => {
                let rot = push_inst(&mut insts, SuperInst::reg_imm(SuperOp::RorImm, rb, (bits - 1) as u64))?;
                push_inst(&mut insts, SuperInst::binary(SuperOp::Xor, ra, rot))?
            }
            ExoticOp::A64Rev32 if ty.is_scalar() => {
                push_inst(&mut insts, SuperInst::unary(SuperOp::Rev32, ra))?
            }
            ExoticOp::A64Rev16 if ty.is_scalar() => {
                push_inst(&mut insts, SuperInst::unary(SuperOp::Rev16, ra))?
            }
            // Wave 119: Bridge scalar `A64Eor3` -> `Xor(Xor(ra, rb), rc)` and `A64CCmpAnd`/`A64CCmpOr` ->
            // `And`/`Or(ICmp(c1, ra, rb), ICmp(c2, rc, imm2))` (re-fused into hardware `cmp + ccmp` by `peep_a64`!).
            ExoticOp::A64Eor3 if ty.is_scalar() => {
                let t = push_inst(&mut insts, SuperInst::binary(SuperOp::Xor, ra, rb))?;
                push_inst(&mut insts, SuperInst::binary(SuperOp::Xor, t, rc))?
            }
            ExoticOp::A64CCmpAnd | ExoticOp::A64CCmpOr if ty.is_scalar() => {
                let (c1, c2, imm2) = unpack_ccmp_imm(ei.imm);
                let emit_cond = |insts: &mut Vec<SuperInst>, cond: ExoticCond, lhs: u8, rhs: u8| -> Option<u8> {
                    let si = match cond {
                        ExoticCond::Eq => SuperInst::binary(SuperOp::ICmpEq, lhs, rhs),
                        ExoticCond::Ne => SuperInst::binary(SuperOp::ICmpNe, lhs, rhs),
                        ExoticCond::ULt => SuperInst::binary(SuperOp::ICmpULt, lhs, rhs),
                        ExoticCond::ULe => SuperInst::binary(SuperOp::ICmpULe, lhs, rhs),
                        ExoticCond::UGe => SuperInst::binary(SuperOp::ICmpULe, rhs, lhs),
                        ExoticCond::UGt => SuperInst::binary(SuperOp::ICmpULt, rhs, lhs),
                        ExoticCond::SLt => SuperInst::binary(SuperOp::ICmpSLt, lhs, rhs),
                        ExoticCond::SGe => SuperInst::binary(SuperOp::ICmpSLe, rhs, lhs),
                    };
                    push_inst(insts, si)
                };
                let cmp1 = emit_cond(&mut insts, c1, ra, rb)?;
                let k2 = push_inst(&mut insts, SuperInst::konst(imm2 & mask))?;
                let cmp2 = emit_cond(&mut insts, c2, rc, k2)?;
                let comb_op = if ei.op == ExoticOp::A64CCmpAnd { SuperOp::And } else { SuperOp::Or };
                push_inst(&mut insts, SuperInst::binary(comb_op, cmp1, cmp2))?
            }
            ExoticOp::A64Bfxil if ty.is_scalar() => {
                let (lsb, fw) = unpack_bf_imm(ei.imm);
                let lsb = lsb.min(bits - 1);
                let fw = fw.clamp(1, bits - lsb);
                if lsb == 0 {
                    push_inst(&mut insts, SuperInst::bfi(ra, rb, 0, fw as u8))?
                } else {
                    let sh = push_inst(&mut insts, SuperInst::reg_imm(SuperOp::LShrImm, rb, lsb as u64))?;
                    push_inst(&mut insts, SuperInst::bfi(ra, sh, 0, fw as u8))?
                }
            }
            _ => {
                if ar > 3 {
                    return None;
                }
                let dummy = ExoticInst {
                    op: ei.op,
                    a: 0,
                    b: if ar >= 2 { 1 } else { 0 },
                    c: if ar >= 3 { 2 } else { 0 },
                    d: 0,
                    e: 0,
                    imm: ei.imm,
                    imm_hi: ei.imm_hi,
                };
                let sp1 = ExoticProg::new(ep.width, ar as u8, vec![dummy], ar as u8).to_super_prog()?;
                let base_r = n_in + insts.len() as u8;
                let inputs_map = [ra, rb, rc];
                let remap_r = |r: u8| -> u8 {
                    if (r as usize) < ar {
                        inputs_map[r as usize]
                    } else {
                        base_r + (r - ar as u8)
                    }
                };
                let mut last_r = base_r;
                for mut si in sp1.insts {
                    let sar = si.op.arity();
                    if sar >= 1 {
                        si.a = remap_r(si.a);
                    }
                    if sar >= 2 {
                        si.b = remap_r(si.b);
                    }
                    if sar >= 3 {
                        si.c = remap_r(si.c);
                    }
                    last_r = push_inst(&mut insts, si)?;
                }
                last_r
            }
        };
        reg_map.push(out_r);
    }
    let out_reg = *reg_map.get(ep.out_reg as usize)?;
    let sp = SuperProg::new(ty, n_in, insts, out_reg).dce();
    if sp.is_valid() { Some(sp) } else { None }
}

/// Pillar 6 (`I-16`) joint RVSDG exotic-ISA co-extraction hook (all hot cones up to Tier 24):
/// invokes [`try_superopt_exotic`] (~15ns [`fast_prefilter_super_prog`] reject + SAT-proven joint
/// `ExoticEGraph` port-latency & domain-crossing co-extraction for `Arm64AppleM1` or Rosetta-safe
/// `X64Rosetta2`) and lowers legal native wins back to [`SuperProg`] (with Wave 115 bridge fallback)!
pub fn try_exotic_coextract(seed: &SuperProg, cost_model: AppleCostModel, sat_budget: u32) -> Option<(SuperProg, AppleCost)> {
    if seed.insts.len() < 2 || seed.insts.len() > MAX_SUPER_OPS {
        return None;
    }
    let profile = match cost_model.arch {
        SuperArch::Arm64 => TargetProfile::Arm64AppleM1,
        SuperArch::X86_64 => TargetProfile::X64Rosetta2,
    };
    if !fast_prefilter_super_prog(seed, profile) {
        return None;
    }
    let orig_cost = cost_model.cost(seed);
    let mut best: Option<(SuperProg, AppleCost)> = None;
    // Wave 112/115: Always run `try_superopt_exotic` (which includes O(N) `fast_match_exotic_cone` wins
    // like `Sbfx`/`Bfi`/`Rev64`/`Rbit`/`Popcnt`/`XorLsr`/`is_ascii_*`/`WyHash`/`FxHash`) on BOTH speed AND
    // `-Os`/`-Oz` size builds, with `lower_exotic_prog_with_bridge` fallback for `A64XorRor`/`X64Shrd`/`X64Lea`!
    if let Some(win) = try_superopt_exotic(seed, profile, sat_budget.min(4_000)) {
        let used_bridge = win.super_prog.is_none();
        if let Some(sp) = win
            .super_prog
            .map(|p| p.dce())
            .or_else(|| lower_exotic_prog_with_bridge(&win.prog))
            && sp != *seed
            && sp.is_valid()
        {
            let c = cost_model.cost(&sp);
            if c.is_strictly_better_than(orig_cost)
                && (!used_bridge
                    || crate::synth::prove_super_equiv_tiered(seed, &sp, sat_budget.min(4_000))
                        == crate::synth::SuperProveResult::Proven)
            {
                best = Some((sp, c));
            }
        }
    }
    if cost_model.prefer_size
        && let Some(ex_orig) = ExoticProg::from_super_prog(seed)
    {
        let chip_model = ChipCostModel::size(profile, ex_orig.width);
        let mut eg = ExoticEGraph::new(ex_orig.width, ex_orig.n_inputs);
        let root = eg.add_prog(&ex_orig);
        eg.saturate_exotic(3);
        if let Some((ex_best, _)) = eg.extract_for_target(root, chip_model)
            && let Some(sp) = lower_exotic_prog_with_bridge(&ex_best)
            && sp != *seed
            && sp.is_valid()
        {
            let c = cost_model.cost(&sp);
            let cur_best = best.as_ref().map(|(_, bc)| *bc).unwrap_or(orig_cost);
            if c.is_strictly_better_than(cur_best)
                && crate::synth::prove_super_equiv_tiered(seed, &sp, sat_budget.min(4_000))
                    == crate::synth::SuperProveResult::Proven
            {
                best = Some((sp, c));
            }
        }
    }
    best
}

/// Wave 116: Permutes the input register slots `0..prog.n_inputs` of a [`SuperProg`] according to
/// bijection `map` (where input `r` is renamed to `map[r]`). Used by Stage-1c multi-root DAG
/// co-extraction so same-block cone pairs whose `live_ins` are permutations of each other (e.g.
/// `min(a, b)` with `[a, b]` and `max(a, b)` with `[b, a]`) align onto identical input slots before
/// calling [`try_exotic_dag_coextract_pair`] and inverse-map back afterwards.
pub fn remap_prog_inputs(prog: &SuperProg, map: &[u8]) -> Option<SuperProg> {
    let n_in = prog.n_inputs;
    if map.len() != n_in as usize {
        return None;
    }
    let mut seen = 0u64;
    for &m in map {
        if m >= n_in || m >= 64 || (seen & (1u64 << m)) != 0 {
            return None;
        }
        seen |= 1u64 << m;
    }
    let remap = |r: u8| -> u8 { if r < n_in { map[r as usize] } else { r } };
    let mut insts = Vec::with_capacity(prog.insts.len());
    for &inst in &prog.insts {
        let mut ni = inst;
        let ar = ni.op.arity();
        if ar >= 1 {
            ni.a = remap(ni.a);
        }
        if ar >= 2 {
            ni.b = remap(ni.b);
        }
        if ar >= 3 {
            ni.c = remap(ni.c);
        }
        insts.push(ni);
    }
    let out = SuperProg::new(prog.ty, n_in, insts, remap(prog.out_reg));
    out.is_valid().then_some(out)
}

/// Computes input-slot bijection `b_to_a` and its inverse `a_to_b` mapping `sb_ins` onto `sa_ins`
/// when both slices are permutations of the same unique [`SsaVal`] set.
fn compute_input_permutation(sa_ins: &[SsaVal], sb_ins: &[SsaVal]) -> Option<(Vec<u8>, Vec<u8>, bool)> {
    let n = sa_ins.len();
    if n == 0 || n != sb_ins.len() || n > 16 {
        return None;
    }
    let mut b_to_a = vec![0u8; n];
    let mut a_to_b = vec![0u8; n];
    let mut used = 0u16;
    let mut is_identity = true;
    for (bi, &bv) in sb_ins.iter().enumerate() {
        let ai = sa_ins.iter().position(|&av| av == bv)?;
        if (used & (1u16 << ai)) != 0 {
            return None;
        }
        used |= 1u16 << ai;
        b_to_a[bi] = ai as u8;
        a_to_b[ai] = bi as u8;
        if ai != bi {
            is_identity = false;
        }
    }
    Some((b_to_a, a_to_b, is_identity))
}

/// Pillar 6 (`I-16`) multi-output shared-DAG co-extraction (`2`-root cones sharing identical inputs, e.g.
/// `(quot, rem)`, `(min, max)`, `(lo, hi)` `widening_mul`, `(a + b*c, a - b*c)`): merges both cones into one
/// [`ExoticDagProg`], calls [`try_superopt_exotic_dag`] (formal joint SAT-proven `ExoticEGraph`), and
/// lowers both optimal outputs back to [`SuperProg`] whenever strictly cheaper in combined or individual `AppleCost`!
pub fn try_exotic_dag_coextract_pair(
    a: &SuperProg,
    b: &SuperProg,
    cost_model: AppleCostModel,
    sat_budget: u32,
) -> Option<(SuperProg, SuperProg)> {
    if a.ty != b.ty
        || a.n_inputs != b.n_inputs
        || a.insts.is_empty()
        || b.insts.is_empty()
        || a.insts.len() + b.insts.len() > 24
    {
        return None;
    }
    let profile = match cost_model.arch {
        SuperArch::Arm64 => TargetProfile::Arm64AppleM1,
        SuperArch::X86_64 => TargetProfile::X64Rosetta2,
    };
    if !fast_prefilter_super_prog(a, profile) && !fast_prefilter_super_prog(b, profile) {
        return None;
    }
    let ea = ExoticProg::from_super_prog(a)?;
    let eb = ExoticProg::from_super_prog(b)?;
    if ea.width != eb.width || ea.n_inputs != eb.n_inputs {
        return None;
    }
    let n_in = ea.n_inputs;
    let a_ops = ea.insts.len() as u8;
    let mut combined = Vec::with_capacity(ea.insts.len() + eb.insts.len());
    combined.extend_from_slice(&ea.insts);
    let remap_b = |r: u8| -> u8 { if r < n_in { r } else { r.saturating_add(a_ops) } };
    for inst in &eb.insts {
        let mut ni = *inst;
        let ar = ni.op.arity();
        if ar >= 1 {
            ni.a = remap_b(ni.a);
        }
        if ar >= 2 {
            ni.b = remap_b(ni.b);
        }
        if ar >= 3 {
            ni.c = remap_b(ni.c);
        }
        if ar >= 4 {
            ni.d = remap_b(ni.d);
        }
        if ar >= 5 {
            ni.e = remap_b(ni.e);
        }
        combined.push(ni);
    }
    let out_a = ea.out_reg;
    let out_b = remap_b(eb.out_reg);
    let dag = ExoticDagProg::new(ea.width, n_in, combined, vec![out_a, out_b]);
    let win = try_superopt_exotic_dag(&dag, profile, sat_budget.min(4_000))?;
    if win.dag.out_regs.len() != 2 {
        return None;
    }
    let opt_a = lower_exotic_prog_with_bridge(&ExoticProg::new(
        win.dag.width,
        win.dag.n_inputs,
        win.dag.insts.clone(),
        win.dag.out_regs[0],
    ))?;
    let opt_b = lower_exotic_prog_with_bridge(&ExoticProg::new(
        win.dag.width,
        win.dag.n_inputs,
        win.dag.insts,
        win.dag.out_regs[1],
    ))?;
    if !opt_a.is_valid() || !opt_b.is_valid() {
        return None;
    }
    let before_a = cost_model.cost(a);
    let before_b = cost_model.cost(b);
    let after_a = cost_model.cost(&opt_a);
    let after_b = cost_model.cost(&opt_b);
    let before_score = before_a.score.saturating_add(before_b.score);
    let after_score = after_a.score.saturating_add(after_b.score);
    if after_score < before_score
        || after_a.is_strictly_better_than(before_a)
        || after_b.is_strictly_better_than(before_b)
    {
        Some((opt_a, opt_b))
    } else {
        None
    }
}

/// Lifts a hot loop-bearing [`SsaFnView`] into an R-2 [`crate::epath::EPathCfg`] while strictly
/// preserving every division/remainder as [`crate::epath::EInst::MayTrap`] and every unknown or
/// side-effecting [`SsaNode::Opaque`] as a conservative memory/unwind [`crate::epath::EInst::Call`]
/// barrier so soundness is 100% airtight.
pub fn lift_ssa_fn_view_to_epath(f: &SsaFnView, succs: &[Vec<usize>]) -> Option<crate::epath::EPathCfg> {
    use crate::epath::{BlockId, EInst, EPathCfg, ETerm, EffectToken, TrapOp, ValId};
    if f.blocks.len() < 2 || f.blocks.len() > 64 {
        return None;
    }
    let has_hot_loop = f.blocks.iter().any(|b| b.loop_depth >= 1);
    if !has_hot_loop {
        return None;
    }
    let mut max_val = f.val_tys.len() as u32;
    for blk in &f.blocks {
        for n in &blk.insts {
            if let Some(d) = n.dst() {
                max_val = max_val.max(d.0 + 1);
            }
            n.for_each_use(|u| {
                max_val = max_val.max(u.0 + 1);
            });
        }
        for &u in &blk.term_uses {
            max_val = max_val.max(u.0 + 1);
        }
    }
    let mut cfg = EPathCfg::new(0);
    cfg.next_val = max_val.max(1);
    let mut effect_epoch = 0u32;

    for (bi, blk) in f.blocks.iter().enumerate() {
        let mut insts = Vec::with_capacity(blk.insts.len());
        for node in &blk.insts {
            match *node {
                SsaNode::Const { dst, ty: SsaTy::I64, val } => {
                    insts.push(EInst::Pure {
                        dst: ValId(dst.0),
                        op: SuperOp::Const,
                        args: [ValId(0); 3],
                        arity: 0,
                        imm: val,
                    });
                }
                SsaNode::Copy { dst, ty: SsaTy::I64, src } => {
                    insts.push(EInst::Pure {
                        dst: ValId(dst.0),
                        op: SuperOp::Copy,
                        args: [ValId(src.0), ValId(0), ValId(0)],
                        arity: 1,
                        imm: 0,
                    });
                }
                SsaNode::IntBin { dst, ty: SsaTy::I64, op, lhs, rhs } => {
                    let trap_op = match op {
                        SsaBinOp::UDiv => Some(TrapOp::UDiv),
                        SsaBinOp::SDiv => Some(TrapOp::SDiv),
                        SsaBinOp::URem => Some(TrapOp::URem),
                        SsaBinOp::SRem => Some(TrapOp::SRem),
                        _ => None,
                    };
                    let pure_op = match op {
                        SsaBinOp::Add => Some(SuperOp::Add),
                        SsaBinOp::Sub => Some(SuperOp::Sub),
                        SsaBinOp::Mul => Some(SuperOp::Mul),
                        SsaBinOp::And => Some(SuperOp::And),
                        SsaBinOp::Or => Some(SuperOp::Or),
                        SsaBinOp::Xor => Some(SuperOp::Xor),
                        SsaBinOp::Shl => Some(SuperOp::Shl),
                        SsaBinOp::LShr => Some(SuperOp::LShr),
                        SsaBinOp::AShr => Some(SuperOp::AShr),
                        SsaBinOp::MulHU => Some(SuperOp::UMulH),
                        SsaBinOp::MulHS => Some(SuperOp::SMulH),
                        SsaBinOp::Ror => Some(SuperOp::Ror),
                        _ => None,
                    };
                    if let Some(top) = trap_op {
                        insts.push(EInst::MayTrap {
                            dst: ValId(dst.0),
                            op: top,
                            lhs: ValId(lhs.0),
                            rhs: ValId(rhs.0),
                        });
                    } else if let Some(sop) = pure_op {
                        insts.push(EInst::Pure {
                            dst: ValId(dst.0),
                            op: sop,
                            args: [ValId(lhs.0), ValId(rhs.0), ValId(0)],
                            arity: 2,
                            imm: 0,
                        });
                    } else {
                        let e_in = EffectToken(effect_epoch);
                        effect_epoch += 1;
                        insts.push(EInst::Call {
                            dst: Some(ValId(dst.0)),
                            sym: 0,
                            args: vec![ValId(lhs.0), ValId(rhs.0)],
                            may_unwind: true,
                            reads_mem: true,
                            writes_mem: true,
                            effect_in: e_in,
                            effect_out: EffectToken(effect_epoch),
                        });
                    }
                }
                SsaNode::IntBinImm { dst, ty: SsaTy::I64, op, lhs, imm } => {
                    let imm_op = match op {
                        SsaBinOp::Add => Some(SuperOp::AddImm),
                        SsaBinOp::Sub => Some(SuperOp::SubImm),
                        SsaBinOp::And => Some(SuperOp::AndImm),
                        SsaBinOp::Or => Some(SuperOp::OrImm),
                        SsaBinOp::Xor => Some(SuperOp::XorImm),
                        SsaBinOp::Shl => Some(SuperOp::ShlImm),
                        SsaBinOp::LShr => Some(SuperOp::LShrImm),
                        SsaBinOp::AShr => Some(SuperOp::AShrImm),
                        SsaBinOp::Ror => Some(SuperOp::RorImm),
                        _ => None,
                    };
                    if let Some(sop) = imm_op {
                        insts.push(EInst::Pure {
                            dst: ValId(dst.0),
                            op: sop,
                            args: [ValId(lhs.0), ValId(0), ValId(0)],
                            arity: 1,
                            imm,
                        });
                    } else {
                        let e_in = EffectToken(effect_epoch);
                        effect_epoch += 1;
                        insts.push(EInst::Call {
                            dst: Some(ValId(dst.0)),
                            sym: 1,
                            args: vec![ValId(lhs.0)],
                            may_unwind: true,
                            reads_mem: true,
                            writes_mem: true,
                            effect_in: e_in,
                            effect_out: EffectToken(effect_epoch),
                        });
                    }
                }
                SsaNode::Select { dst, ty: SsaTy::I64, cond, tval, fval } => {
                    insts.push(EInst::Pure {
                        dst: ValId(dst.0),
                        op: SuperOp::CSel,
                        args: [ValId(cond.0), ValId(tval.0), ValId(fval.0)],
                        arity: 3,
                        imm: 0,
                    });
                }
                _ => {
                    // Conservative memory/unwind barrier for loads, stores, calls, and non-I64 nodes.
                    let mut args = Vec::new();
                    node.for_each_use(|u| args.push(ValId(u.0)));
                    let e_in = EffectToken(effect_epoch);
                    effect_epoch += 1;
                    insts.push(EInst::Call {
                        dst: node.dst().map(|d| ValId(d.0)),
                        sym: 2,
                        args,
                        may_unwind: true,
                        reads_mem: true,
                        writes_mem: true,
                        effect_in: e_in,
                        effect_out: EffectToken(effect_epoch),
                    });
                }
            }
        }
        let s = succs.get(bi).map(Vec::as_slice).unwrap_or(&[]);
        let term = match s {
            [] => ETerm::Return(blk.term_uses.first().map_or(ValId(0), |v| ValId(v.0))),
            [t] => ETerm::Jump(BlockId(*t as u32)),
            [t, e, ..] => {
                let cond = blk.term_uses.first().map_or(ValId(0), |v| ValId(v.0));
                ETerm::Branch { cond, then_bb: BlockId(*t as u32), else_bb: BlockId(*e as u32) }
            }
        };
        cfg.add_block(false, insts, term);
    }
    Some(cfg)
}

/// Runs R-2 [`crate::epath::optimize_hot_loop_cfg`] on a hot loop-bearing [`SsaFnView`],
/// returning detailed E-Path telemetry (pure/load hoists, diamond collapses, branchless `CSel`).
pub fn optimize_hot_loop_view_via_epath(
    f: &SsaFnView,
    succs: &[Vec<usize>],
    opts: &crate::epath::EPathCfgOpts,
) -> crate::epath::EPathStats {
    let Some(cfg) = lift_ssa_fn_view_to_epath(f, succs) else {
        return crate::epath::EPathStats::default();
    };
    let (_opt, st) = crate::epath::optimize_hot_loop_cfg(&cfg, opts);
    st
}

/// Live entrypoint reusing a caller-owned [`ConcretePortfolioEngines`] across multi-pass compounding
/// (preserving warmed Metal GPU buffers, in-memory `learned_lemmas`, `LemmaDb`, and `BenchOracle` with zero
/// re-init overhead!). Returns per-pass delta `gpu_dispatches` & `gpu_cands_eval`.
pub fn run_portfolio_live_with_engines(
    fns: &[SsaFnView],
    cfg: PortfolioCfg,
    engines: &mut ConcretePortfolioEngines,
) -> (Vec<SsaConePatch>, PortfolioStats) {
    let enable_epath = cfg.enable_epath;
    let epath_deadline = match cfg.budget {
        BudgetSpec::Duration(d) => Instant::now() + d.min(Duration::from_millis(50)),
        _ => Instant::now() + Duration::from_millis(50),
    };
    let long_run = (cfg.budget == BudgetSpec::Infinite && cfg.cycles.is_none())
        || matches!(cfg.budget, BudgetSpec::Duration(d) if d >= Duration::from_secs(5));
    let stop_flag = AtomicBool::new(false);
    if long_run {
        crate::lemma_db::install_sigint_handler();
    }
    let (prev_disp, prev_cands) = engines.gpu_telemetry();
    let runner = PortfolioRunner::new(cfg);
    let (patches, mut stats) =
        runner.run_parallel(fns, engines, if long_run { Some(&stop_flag) } else { None });
    if enable_epath {
        let eopts = crate::epath::EPathCfgOpts::default();
        let mut epath_visited = 0usize;
        for f in fns {
            if epath_visited >= 256
                || crate::lemma_db::stop_requested()
                || Instant::now() >= epath_deadline
            {
                break;
            }
            if !f.is_cold && f.blocks.len() >= 2 && f.blocks.iter().any(|b| b.loop_depth >= 1) {
                epath_visited += 1;
                let nb = f.blocks.len();
                let mut succs = Vec::with_capacity(nb);
                for (bi, blk) in f.blocks.iter().enumerate() {
                    if blk.loop_depth >= 1 && bi + 1 < nb {
                        succs.push(vec![bi, bi + 1]);
                    } else if bi + 1 < nb {
                        succs.push(vec![bi + 1]);
                    } else {
                        succs.push(Vec::new());
                    }
                }
                let est = optimize_hot_loop_view_via_epath(f, &succs, &eopts);
                stats.epath_rewrites += est.pure_insts_hoisted
                    + est.loads_hoisted
                    + est.diamonds_collapsed
                    + est.diamonds_predicated
                    + est.egraph_rewrites;
            }
        }
    }
    stats.gpu_dispatches = stats.gpu_dispatches.saturating_sub(prev_disp);
    stats.gpu_cands_eval = stats.gpu_cands_eval.saturating_sub(prev_cands);
    if crate::lemma_db::stop_requested() {
        stats.stopped_by_sigint = true;
    }
    (patches, stats)
}

/// Top-level live entrypoint running the full multi-core CPU + Metal GPU superoptimization portfolio over
/// extracted SSA functions, wiring `SIGINT` graceful stop, persistent `LemmaDb` checkpoints, parallel E-Graph,
/// GPU Obs-Equiv, MCTS, GPU-batched Parallel Tempering STOKE, Algebraic Synth, 128-op CEGIS SAT Prover, and
/// Apple Silicon `MAP_JIT` Hardware Oracle.
pub fn run_portfolio_live(fns: &[SsaFnView], cfg: PortfolioCfg) -> (Vec<SsaConePatch>, PortfolioStats) {
    let mut engines = ConcretePortfolioEngines::from_cfg(&cfg);
    let (patches, stats) = run_portfolio_live_with_engines(fns, cfg, &mut engines);
    let _ = engines.checkpoint.force_flush(&mut engines.db);
    (patches, stats)
}

/// Never-plateau hours-scalable superoptimization portfolio runner over extracted [`HotCone`]s.
pub struct PortfolioRunner {
    pub cfg: PortfolioCfg,
}

impl PortfolioRunner {
    pub fn new(cfg: PortfolioCfg) -> Self {
        Self { cfg }
    }

    /// Runs the full multi-stage, adaptive-window, hours-scalable superoptimization portfolio over `fns`,
    /// returning `(patches, stats)`. Respects `stop_flag` (`SIGINT` graceful shutdown) at every step.
    pub fn run<E: PortfolioEngines>(
        &self,
        fns: &[SsaFnView],
        engines: &mut E,
        stop_flag: Option<&AtomicBool>,
    ) -> (Vec<SsaConePatch>, PortfolioStats) {
        let start = Instant::now();
        let mut stats = PortfolioStats::default();
        if self.cfg.budget.is_zero() || fns.is_empty() {
            return (Vec::new(), stats);
        }

        let cost_model = AppleCostModel::for_arch(self.cfg.prefer_size, self.cfg.arch);
        let tiers: Vec<usize> = if self.cfg.window_tiers.is_empty() {
            DEFAULT_WINDOW_TIERS.to_vec()
        } else {
            self.cfg.window_tiers.clone()
        };

        let stopped = |flag: Option<&AtomicBool>, budget: BudgetSpec, start: Instant, st: &mut PortfolioStats| -> bool {
            if flag.is_some_and(|f| f.load(Ordering::Relaxed)) || crate::lemma_db::stop_requested() {
                st.stopped_by_sigint = true;
                return true;
            }
            budget.is_expired(start)
        };

        let mut reporter = ProgressReporter::new(self.cfg.progress, Duration::from_secs(2));
        let mut last_checkpoint = Instant::now();
        let checkpoint_every = Duration::from_secs(self.cfg.checkpoint_interval_secs.max(1));

        // Best proven program per canonical cone key across all adaptive window tiers.
        let mut best_by_key: HashMap<u64, (SuperProg, AppleCost, &'static str)> = HashMap::new();
        let mut proven_pool_by_key: HashMap<u64, Vec<SuperProg>> = HashMap::new();
        let mut improved_cones_by_key: HashMap<u64, (HotCone, VecBank)> = HashMap::new();
        let mut oracle_ranked_len: HashMap<u64, usize> = HashMap::new();
        let mut active_cones: Vec<HotCone> = Vec::new();
        let mut banks: Vec<VecBank> = Vec::new();

        // Adaptive window-widening tiers: start fast on small cones (4 -> 8 ops), then widen up to 24 ops as budget allows!
        let mut tier_idx = 0usize;
        let mut cycle = 0usize;
        let mut stage1_spent = Duration::ZERO;
        let mut last_s1_lemmas = 0usize;

        while self.cfg.cycles.is_none_or(|n| cycle < n) && !stopped(stop_flag, self.cfg.budget, start, &mut stats) {
            let tier_ops = tiers[tier_idx.min(tiers.len() - 1)];
            let need_extract = tier_idx == 0 || (tier_idx < tiers.len() && tier_ops > stats.max_window_reached);
            if need_extract {
                // `extract_hot_cones` sorts strictly by `(max_loop_depth DESC, total_weight (loop_depth³) DESC)` FIRST
                // so Stage 0/1 always prioritize inner-loop cones before hitting their capped sub-budgets.
                active_cones = extract_hot_cones(fns, tier_ops, cost_model);
                stats.max_window_reached = stats.max_window_reached.max(tier_ops);
                stats.unique_dags = active_cones.len();
                stats.cones_extracted = active_cones.iter().map(|c| c.sites.len()).sum();
                banks = active_cones
                    .iter()
                    .enumerate()
                    .map(|(i, c)| VecBank::generate_for(&c.orig, 64, self.cfg.seed ^ (i as u64).wrapping_mul(0x9E37_79B9)))
                    .collect();

                // Stage 0: Instant Lemma DB lookup (capped at <= 10% of remaining budget).
                let s0_deadline = self.stage0_deadline(start);
                for (ci, cone) in active_cones.iter().enumerate() {
                    if stopped(stop_flag, self.cfg.budget, start, &mut stats) || Instant::now() >= s0_deadline {
                        break;
                    }
                    let cur_best = best_by_key
                        .get(&cone.key)
                        .map(|(p, c, _)| (p.clone(), *c))
                        .unwrap_or_else(|| (cone.orig.clone(), cone.orig_cost));

                    if let Some(cand) = engines.lookup_lemma(cone) {
                        let cand_cost = cost_model.cost(&cand);
                        if cand_cost.is_strictly_better_than(cur_best.1)
                            && matches_bank(&cand, &banks[ci])
                            && self.verify_and_record(
                                cone,
                                &cand,
                                cand_cost,
                                "lemma_db",
                                &mut banks[ci],
                                engines,
                                &mut best_by_key,
                                &mut proven_pool_by_key,
                                &mut improved_cones_by_key,
                                &mut stats,
                            )
                        {
                            stats.lemma_hits += 1;
                        }
                    }
                }

                // Stage 1: Guided E-Graph Equality Saturation (strictly capped at <= 25% of budget so huge modules
                // never starve Stage 2/3 GPU STOKE-PT, GPU Obs-Equiv, and `MAP_JIT` Hardware Oracle!).
                let remaining_tiers = tiers.len().saturating_sub(tier_idx).max(1);
                if let Some(s1_deadline) = self.stage1_deadline(start, stage1_spent, remaining_tiers) {
                    let s1_start = Instant::now();
                    for (ci, cone) in active_cones.iter().enumerate() {
                        if stopped(stop_flag, self.cfg.budget, start, &mut stats) || Instant::now() >= s1_deadline {
                            break;
                        }
                        let eg_rem = s1_deadline.saturating_duration_since(Instant::now());
                        if eg_rem.is_zero() {
                            break;
                        }
                        let eg_budget = self.slice_budget(start, eg_rem.min(Duration::from_millis(12)));
                        let seed_prog = best_by_key.get(&cone.key).map(|(p, _, _)| p).unwrap_or(&cone.orig);
                        if let Some(cand) = engines.run_egraph(seed_prog, cost_model, eg_budget) {
                            if Instant::now() >= s1_deadline {
                                break;
                            }
                            let cur_cost = best_by_key.get(&cone.key).map(|(_, c, _)| *c).unwrap_or(cone.orig_cost);
                            let cand_cost = cost_model.cost(&cand);
                            if cand_cost.is_strictly_better_than(cur_cost)
                                && matches_bank(&cand, &banks[ci])
                                && self.verify_and_record(
                                    cone,
                                    &cand,
                                    cand_cost,
                                    "egraph",
                                    &mut banks[ci],
                                    engines,
                                    &mut best_by_key,
                                    &mut proven_pool_by_key,
                                    &mut improved_cones_by_key,
                                    &mut stats,
                                )
                            {
                                stats.egraph_rewrites += 1;
                            }
                        }
                    }
                    stage1_spent = stage1_spent.saturating_add(s1_start.elapsed());
                }
                last_s1_lemmas = stats.lemmas_learned;
            } else if !active_cones.is_empty()
                && stats.lemmas_learned > last_s1_lemmas
                && !stopped(stop_flag, self.cfg.budget, start, &mut stats)
            {
                // Cross-Cycle Dynamic Learned-Lemma Compounding: Stage 2/3 proved new rewrites in cycle `C - 1`;
                // run a bounded E-Graph pass over top hot cones so newly learned lemmas compose into deeper DAGs!
                last_s1_lemmas = stats.lemmas_learned;
                let compound_cap = self.slice_budget(start, Duration::from_millis(120));
                let compound_deadline = Instant::now() + compound_cap.min(
                    self.cfg.budget.remaining(start).map_or(compound_cap, |r| r / 10),
                );
                for (ci, cone) in active_cones.iter().enumerate().take(64) {
                    if stopped(stop_flag, self.cfg.budget, start, &mut stats) || Instant::now() >= compound_deadline {
                        break;
                    }
                    let eg_rem = compound_deadline.saturating_duration_since(Instant::now());
                    if eg_rem.is_zero() {
                        break;
                    }
                    let seed_prog = best_by_key.get(&cone.key).map(|(p, _, _)| p).unwrap_or(&cone.orig);
                    if let Some(cand) = engines.run_egraph(seed_prog, cost_model, eg_rem.min(Duration::from_millis(10))) {
                        let cur_cost = best_by_key.get(&cone.key).map(|(_, c, _)| *c).unwrap_or(cone.orig_cost);
                        let cand_cost = cost_model.cost(&cand);
                        if cand_cost.is_strictly_better_than(cur_cost)
                            && matches_bank(&cand, &banks[ci])
                            && self.verify_and_record(
                                cone,
                                &cand,
                                cand_cost,
                                "egraph",
                                &mut banks[ci],
                                engines,
                                &mut best_by_key,
                                &mut proven_pool_by_key,
                                &mut improved_cones_by_key,
                                &mut stats,
                            )
                        {
                            stats.egraph_rewrites += 1;
                        }
                    }
                }
            }

            if active_cones.is_empty() || stopped(stop_flag, self.cfg.budget, start, &mut stats) {
                break;
            }

            // Stage 2 & Stage 3: Loop-Depth³ UCB1 Bandit over hot cones -> Obs-Equiv -> MCTS -> Parallel Tempering STOKE -> Synth -> Oracle!
            let weights: Vec<u64> = active_cones.iter().map(|c| c.total_weight).collect();
            let depths: Vec<u8> = active_cones.iter().map(|c| c.max_loop_depth).collect();
            let mut bandit = ConeBandit::new_with_depths(&weights, &depths);
            let steps_this_cycle = active_cones.len().clamp(1, 64);

            for step in 0..steps_this_cycle {
                if stopped(stop_flag, self.cfg.budget, start, &mut stats) {
                    break;
                }
                let Some(ci) = bandit.select() else { break };
                let cone = &active_cones[ci];
                let before_score = best_by_key.get(&cone.key).map(|(_, c, _)| c.score).unwrap_or(cone.orig_cost.score);

                // Grow adversarial vector bank progressively across cycles (`64 -> 256 -> 1024`).
                let target_vecs = match cycle {
                    0 => 64,
                    1..=2 => 256,
                    _ => 1024,
                };
                if banks[ci].len() < target_vecs {
                    banks[ci].grow(&cone.orig, target_vecs, self.cfg.seed ^ (cycle as u64).wrapping_mul(0x517C_C1B7));
                }

                let iter_seed = self.cfg.seed
                    ^ (cycle as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (step as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ cone.key;

                // Stage 2: GPU / CPU Observational-Equivalence Semantic Enumerator (first pass on this tier).
                if cycle == tier_idx {
                    let b = self.slice_budget(start, Duration::from_millis(25));
                    let cands = engines.run_obs_equiv(&cone.orig, &banks[ci], b);
                    for cand in cands {
                        let cur_cost = best_by_key.get(&cone.key).map(|(_, c, _)| *c).unwrap_or(cone.orig_cost);
                        let cand_cost = cost_model.cost(&cand);
                        if cand_cost.is_strictly_better_than(cur_cost)
                            && matches_bank(&cand, &banks[ci])
                            && self.verify_and_record(
                                cone,
                                &cand,
                                cand_cost,
                                "obs_equiv",
                                &mut banks[ci],
                                engines,
                                &mut best_by_key,
                                &mut proven_pool_by_key,
                                &mut improved_cones_by_key,
                                &mut stats,
                            )
                        {
                            stats.obs_equiv_rewrites += 1;
                        }
                    }
                }

                // Stage 3a: Algebraic / CEGIS Magic-Constant Synth.
                if !stopped(stop_flag, self.cfg.budget, start, &mut stats) {
                    let cands = engines.run_const_synth(&cone.orig, &banks[ci]);
                    for cand in cands {
                        let cur_cost = best_by_key.get(&cone.key).map(|(_, c, _)| *c).unwrap_or(cone.orig_cost);
                        let cand_cost = cost_model.cost(&cand);
                        if cand_cost.is_strictly_better_than(cur_cost)
                            && matches_bank(&cand, &banks[ci])
                            && self.verify_and_record(
                                cone,
                                &cand,
                                cand_cost,
                                "synth",
                                &mut banks[ci],
                                engines,
                                &mut best_by_key,
                                &mut proven_pool_by_key,
                                &mut improved_cones_by_key,
                                &mut stats,
                            )
                        {
                            stats.synth_rewrites += 1;
                        }
                    }
                }

                // Stage 3b: AlphaDev PUCT MCTS.
                if !stopped(stop_flag, self.cfg.budget, start, &mut stats) {
                    let b = self.slice_budget(start, Duration::from_millis(30));
                    let seed_prog = best_by_key.get(&cone.key).map(|(p, _, _)| p.clone()).unwrap_or_else(|| cone.orig.clone());
                    let cands = engines.run_mcts(&seed_prog, &banks[ci], b, iter_seed);
                    for cand in cands {
                        let cur_cost = best_by_key.get(&cone.key).map(|(_, c, _)| *c).unwrap_or(cone.orig_cost);
                        let cand_cost = cost_model.cost(&cand);
                        if cand_cost.is_strictly_better_than(cur_cost)
                            && matches_bank(&cand, &banks[ci])
                            && self.verify_and_record(
                                cone,
                                &cand,
                                cand_cost,
                                "mcts",
                                &mut banks[ci],
                                engines,
                                &mut best_by_key,
                                &mut proven_pool_by_key,
                                &mut improved_cones_by_key,
                                &mut stats,
                            )
                        {
                            stats.mcts_rewrites += 1;
                        }
                    }
                }

                // Stage 3c: Multi-Island Parallel Tempering STOKE MCMC.
                if !stopped(stop_flag, self.cfg.budget, start, &mut stats) {
                    let b = self.slice_budget(start, Duration::from_millis(40));
                    let seed_prog = best_by_key.get(&cone.key).map(|(p, _, _)| p.clone()).unwrap_or_else(|| cone.orig.clone());
                    let cands = engines.run_stoke_pt(&seed_prog, &banks[ci], b, iter_seed ^ 0x94D0_49BB_1331_11EB);
                    for cand in cands {
                        let cur_cost = best_by_key.get(&cone.key).map(|(_, c, _)| *c).unwrap_or(cone.orig_cost);
                        let cand_cost = cost_model.cost(&cand);
                        if cand_cost.is_strictly_better_than(cur_cost)
                            && matches_bank(&cand, &banks[ci])
                            && self.verify_and_record(
                                cone,
                                &cand,
                                cand_cost,
                                "stoke_pt",
                                &mut banks[ci],
                                engines,
                                &mut best_by_key,
                                &mut proven_pool_by_key,
                                &mut improved_cones_by_key,
                                &mut stats,
                            )
                        {
                            stats.stoke_rewrites += 1;
                        }
                    }
                }

                // Stage 3d: Hardware-in-the-Loop Apple Silicon `MAP_JIT` Cycle-Counter Oracle ranking of top-K proven variants.
                if self.cfg.enable_oracle
                    && !stopped(stop_flag, self.cfg.budget, start, &mut stats)
                    && let Some(pool) = proven_pool_by_key.get(&cone.key)
                    && !pool.is_empty()
                    && (pool.len() >= 2 || cone.max_loop_depth >= 1)
                    && oracle_ranked_len.get(&cone.key).copied().unwrap_or(0) < pool.len()
                {
                    oracle_ranked_len.insert(cone.key, pool.len());
                    let mut race: Vec<SuperProg> = Vec::with_capacity(pool.len() + 1);
                    race.push(cone.orig.clone());
                    race.extend(pool.iter().take(6).cloned());
                    stats.oracle_evals += 1;
                    if let Some(win_idx) = engines.rank_with_oracle(&race, &banks[ci])
                        && win_idx > 0
                        && let Some(winner) = race.get(win_idx)
                    {
                        let win_cost = cost_model.cost(winner);
                        best_by_key.insert(cone.key, (winner.clone(), win_cost, "oracle"));
                        engines.store_lemma(cone.key, &cone.orig, winner, "oracle");
                        stats.oracle_wins += 1;
                    }
                }

                let after_score = best_by_key.get(&cone.key).map(|(_, c, _)| c.score).unwrap_or(cone.orig_cost.score);
                let reward = if before_score > 0 && after_score < before_score {
                    (before_score - after_score) as f64 / (before_score as f64)
                } else {
                    0.0
                };
                bandit.update(ci, reward);

                if last_checkpoint.elapsed() >= checkpoint_every {
                    engines.checkpoint_db();
                    last_checkpoint = Instant::now();
                }
            }

            cycle += 1;
            stats.cycles_completed = cycle;
            if tier_idx + 1 < tiers.len() {
                tier_idx += 1;
            }
            // Refresh totals & live GPU telemetry for progress ticker.
            self.recompute_cost_totals(&active_cones, &improved_cones_by_key, &best_by_key, &mut stats);
            let (g_disp, g_cands) = engines.gpu_telemetry();
            stats.gpu_dispatches = g_disp;
            stats.gpu_cands_eval = g_cands;
            stats.elapsed_ms = start.elapsed().as_millis() as u64;
            reporter.maybe_report(tier_ops, &stats, false);

            // For finite short budgets (e.g. default `-O4` 500ms) where we already completed the widest tier and
            // no longer have significant budget remaining, stop cleanly.
            if self.cfg.budget.is_expired(start) {
                break;
            }
        }

        engines.checkpoint_db();
        self.recompute_cost_totals(&active_cones, &improved_cones_by_key, &best_by_key, &mut stats);
        let patches = self.materialize_patches_all_tiers(&improved_cones_by_key, &best_by_key);

        let (g_disp, g_cands) = engines.gpu_telemetry();
        stats.gpu_dispatches = g_disp;
        stats.gpu_cands_eval = g_cands;
        stats.sites_patched = patches.len();
        stats.elapsed_ms = start.elapsed().as_millis() as u64;
        reporter.maybe_report(stats.max_window_reached, &stats, true);
        (patches, stats)
    }

    /// Multi-core CPU (`concorde_cpu::shared_pool()`) + shared Metal GPU (`Arc<Mutex<Evaluator>>`) portfolio
    /// execution saturating all CPU cores AND Apple Silicon Metal GPU simultaneously:
    /// - Parallel Stage 1: E-Graph saturation + CDCL SAT proving across hot cones
    /// - Parallel Stage 2/3: multi-core wave fanout over `ConeBandit` (plus deterministic multi-seed replicas when
    ///   `active_cones.len() < pool.threads()`) running GPU-accelerated Obs-Equiv, Algebraic Synth, PUCT MCTS,
    ///   GPU-batched Parallel Tempering STOKE, and CDCL SAT proving while feeding candidate batches into `engines.gpu`
    /// - 100% deterministic merge order (canonical `(cost, canonical_hash)` tie-breaking), `SIGINT` graceful stop,
    ///   30s atomic `LemmaDb` checkpoints, and live GPU `M cands/s` progress ticker.
    pub fn run_parallel(
        &self,
        fns: &[SsaFnView],
        engines: &mut ConcretePortfolioEngines,
        stop_flag: Option<&AtomicBool>,
    ) -> (Vec<SsaConePatch>, PortfolioStats) {
        let start = Instant::now();
        // (Proofs on this thread. Those of the workers get a limit where they begin.)
        let _until = match self.cfg.budget {
            BudgetSpec::Duration(d) => Some(Until::new(start + d)),
            BudgetSpec::Infinite => None,
        };
        if let Some(mut gpu) = engines.gpu.as_ref().and_then(|gpu| gpu.lock().ok()) {
            gpu.wait_until(match self.cfg.budget {
                BudgetSpec::Duration(d) => Some(start + d),
                BudgetSpec::Infinite => None,
            });
        }
        let mut stats = PortfolioStats::default();
        if self.cfg.budget.is_zero() || fns.is_empty() {
            return (Vec::new(), stats);
        }

        let cost_model = AppleCostModel::for_arch(self.cfg.prefer_size, self.cfg.arch);
        let tiers: Vec<usize> = if self.cfg.window_tiers.is_empty() {
            DEFAULT_WINDOW_TIERS.to_vec()
        } else {
            self.cfg.window_tiers.clone()
        };

        let is_stopped = || -> bool {
            stop_flag.is_some_and(|f| f.load(Ordering::Relaxed))
                || crate::lemma_db::stop_requested()
                || self.cfg.budget.is_expired(start)
        };
        let check_stop = |st: &mut PortfolioStats| -> bool {
            if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) || crate::lemma_db::stop_requested() {
                st.stopped_by_sigint = true;
                return true;
            }
            self.cfg.cycles.is_some_and(|n| st.cycles_completed >= n) || self.cfg.budget.is_expired(start)
        };

        let pool = concorde_cpu::shared_pool();
        let pool_threads = pool.threads().max(1);
        let mut reporter = ProgressReporter::new(self.cfg.progress, Duration::from_secs(2));
        let mut last_checkpoint = Instant::now();
        let checkpoint_every = Duration::from_secs(self.cfg.checkpoint_interval_secs.max(1));

        let mut best_by_key: HashMap<u64, (SuperProg, AppleCost, &'static str)> = HashMap::new();
        let mut proven_pool_by_key: HashMap<u64, Vec<SuperProg>> = HashMap::new();
        let mut improved_cones_by_key: HashMap<u64, (HotCone, VecBank)> = HashMap::new();
        let mut oracle_ranked_len: HashMap<u64, usize> = HashMap::new();
        let mut active_cones: Vec<HotCone> = Vec::new();
        let mut banks: Vec<Option<VecBank>> = Vec::new();
        let base_seed = self.cfg.seed;
        fn get_or_init_bank<'a>(
            banks: &'a mut [Option<VecBank>],
            ci: usize,
            cone: &HotCone,
            base_seed: u64,
        ) -> &'a mut VecBank {
            banks[ci].get_or_insert_with(|| {
                VecBank::generate_for(&cone.orig, 64, base_seed ^ (ci as u64).wrapping_mul(0x9E37_79B9))
            })
        }

        let mut tier_idx = 0usize;
        let mut cycle = 0usize;
        let mut stage1_spent = Duration::ZERO;
        let mut last_s1_learned_len = engines.learned_lemmas.len();
        // Wave 120+122: Fast `-O3` paced budgets (`<= 12s`, no explicit `cycles` cap — covers single-crate `-O3`
        // `<= 5s` AND `rustc-main -O3` Pass 1 `<= 12s` / Pass 2 `<= 8s`, leaving `-O4` >= 15s/pass & `Infinite`
        // 100% untouched!) use tighter CDCL conflict caps (`<= 12k`), crisp `14ms` hot-loop GPU slices, and
        // single-sweep plateau exit so `-O3` finishes 2.5×–4× faster while keeping all high-leverage loop wins!
        let fast_o3_budget = self.cfg.cycles.is_none()
            && matches!(self.cfg.budget, BudgetSpec::Duration(d) if d <= Duration::from_secs(12));
        // Wave 122d+124 (`#3511`): Single-crate auto-`-O3` (`<= 3s`, e.g. `shlex`/`htmlescape`/`adler2` `--test --release`,
        // leaving `rustc-main` 8s `-O3` and `-O4` >= 20s 100% untouched!) collapses to ONE `8`-op window tier with tight
        // `4k` SAT conflict caps, `120ms` Stage-1 cap, and ONE crisp `<= 100ms` GPU wave on up to `16` untouched inner-loop
        // cones — slashing `superopt-ssa` + `concorde-gpu.lock` hold by ~4–5× while keeping 100% of `2..=8`-op wins!
        let small_crate_o3 = self.cfg.cycles.is_none()
            && matches!(self.cfg.budget, BudgetSpec::Duration(d) if d <= Duration::from_secs(3));
        let tiers: Vec<usize> = if small_crate_o3 && tiers.len() > 1 {
            vec![tiers.iter().copied().find(|&w| w >= 8).unwrap_or(tiers[0])]
        } else {
            tiers
        };
        let proof_cap_ms = if small_crate_o3 { 4 } else { 12 };
        let eff_sat_budget = if small_crate_o3 {
            self.cfg.sat_conflict_budget.min(4_000)
        } else if fast_o3_budget {
            self.cfg.sat_conflict_budget.min(12_000)
        } else {
            self.cfg.sat_conflict_budget
        };

        while !check_stop(&mut stats) {
            let best_len_before_cycle = best_by_key.len();
            let tier_ops = tiers[tier_idx.min(tiers.len() - 1)];
            let need_extract = tier_idx == 0 || (tier_idx < tiers.len() && tier_ops > stats.max_window_reached);
            if need_extract {
                // Cones are sorted strictly by `(max_loop_depth DESC, total_weight (loop_depth³) DESC, orig_cost DESC)`
                // BEFORE Stage 0/1 so inner-loop hot cones always saturate first!
                active_cones = extract_hot_cones(fns, tier_ops, cost_model);
                stats.max_window_reached = stats.max_window_reached.max(tier_ops);
                stats.unique_dags = active_cones.len();
                stats.cones_extracted = active_cones.iter().map(|c| c.sites.len()).sum();

                // Wave 122: Pre-populate `VecBank`s upfront ONLY for the top `128` cones on fast `-O3` (`1,024`
                // on `-O4`); Stage 1 builds banks lazily on demand ONLY when E-Graph/Exotic actually wins!
                let pre_banks = active_cones.len().min(if fast_o3_budget { 128 } else { 1024 });
                banks = (0..active_cones.len()).map(|_| None).collect();
                if pre_banks >= 128 {
                    let bank_slots: Vec<Mutex<Option<VecBank>>> = (0..pre_banks).map(|_| Mutex::new(None)).collect();
                    pool.for_each_claimed(pre_banks, 16, |ci| {
                        let b = VecBank::generate_for(
                            &active_cones[ci].orig,
                            64,
                            base_seed ^ (ci as u64).wrapping_mul(0x9E37_79B9),
                        );
                        *bank_slots[ci].lock().unwrap() = Some(b);
                    });
                    for (ci, slot) in bank_slots.into_iter().enumerate() {
                        banks[ci] = slot.into_inner().unwrap();
                    }
                } else {
                    for ci in 0..pre_banks {
                        banks[ci] = Some(VecBank::generate_for(
                            &active_cones[ci].orig,
                            64,
                            base_seed ^ (ci as u64).wrapping_mul(0x9E37_79B9),
                        ));
                    }
                }

                // Stage 0: Instant Lemma DB lookup + zero-SAT in-process cache + parallel SAT verification
                // for on-disk lemmas (capped at <= 10% of remaining budget).
                let s0_deadline = self.stage0_deadline(start);
                let mut in_proc_hits: Vec<(usize, SuperProg, AppleCost)> = Vec::new();
                let mut lemma_cands: Vec<(usize, SuperProg, AppleCost)> = Vec::new();
                for (ci, cone) in active_cones.iter().enumerate() {
                    if check_stop(&mut stats) || Instant::now() >= s0_deadline {
                        break;
                    }
                    let cur_best_cost = best_by_key.get(&cone.key).map(|(_, c, _)| *c).unwrap_or(cone.orig_cost);
                    if let Some(cand) = engines.lookup_lemma(cone) {
                        let cand_cost = cost_model.cost(&cand);
                        let bank = get_or_init_bank(&mut banks, ci, cone, base_seed);
                        if cand.is_valid()
                            && cand_cost.is_strictly_better_than(cur_best_cost)
                            && matches_bank(&cand, bank)
                        {
                            if engines.is_verified_in_process(&cone.orig, &cand) {
                                in_proc_hits.push((ci, cand.dce(), cand_cost));
                            } else {
                                lemma_cands.push((ci, cand, cand_cost));
                            }
                        }
                    }
                }
                for (ci, cleaned, cand_cost) in in_proc_hits {
                    let cone = &active_cones[ci];
                    if self.record_proven_deterministic(
                        cone,
                        cleaned,
                        cand_cost,
                        "lemma_db",
                        engines,
                        &mut best_by_key,
                        &mut proven_pool_by_key,
                        &mut stats,
                    ) {
                        retain_improved_cone(
                            &mut improved_cones_by_key,
                            cone,
                            get_or_init_bank(&mut banks, ci, cone, base_seed),
                        );
                        stats.lemma_hits += 1;
                    }
                }
                if !lemma_cands.is_empty() && !check_stop(&mut stats) && Instant::now() < s0_deadline {
                    struct LemmaOutcome {
                        proven: Option<(SuperProg, AppleCost)>,
                        cex: Option<([Val128; MAX_SUPER_INPUTS], Val128)>,
                    }
                    let sat_budget = eff_sat_budget;
                    let s0_timeouts = std::sync::atomic::AtomicUsize::new(0);
                    let s0_slots: Vec<Mutex<Option<LemmaOutcome>>> =
                        (0..lemma_cands.len()).map(|_| Mutex::new(None)).collect();
                    pool.for_each_claimed(lemma_cands.len(), 2, |li| {
                        if is_stopped()
                            || Instant::now() >= s0_deadline
                            || (small_crate_o3 && s0_timeouts.load(Ordering::Relaxed) >= 8)
                        {
                            return;
                        }
                        let (ci, ref cand, cand_cost) = lemma_cands[li];
                        let cone = &active_cones[ci];
                        if fast_o3_budget && fast_o3_proof_timed_out(&cone.orig, cand) {
                            return;
                        }
                        let _until = Until::new(s0_deadline);
                        let _proof_cap = fast_o3_budget
                            .then(|| Until::new(Instant::now() + Duration::from_millis(proof_cap_ms)));
                        let outcome = match prove_super_equiv_tiered(&cone.orig, cand, sat_budget) {
                            SuperProveResult::Proven => {
                                LemmaOutcome { proven: Some((cand.dce(), cand_cost)), cex: None }
                            }
                            SuperProveResult::Counterexample(cex) => {
                                let exp = eval_prog_cpu(&cone.orig, &cex[..cone.orig.n_inputs as usize]);
                                LemmaOutcome { proven: None, cex: Some((cex, exp)) }
                            }
                            SuperProveResult::Unknown => {
                                if fast_o3_budget && Instant::now() < s0_deadline {
                                    s0_timeouts.fetch_add(1, Ordering::Relaxed);
                                    record_fast_o3_proof_timeout(&cone.orig, cand);
                                }
                                return;
                            }
                        };
                        *s0_slots[li].lock().unwrap() = Some(outcome);
                    });
                    for (li, slot) in s0_slots.into_iter().enumerate() {
                        let Some(out) = slot.into_inner().unwrap() else { continue };
                        let ci = lemma_cands[li].0;
                        let cone = &active_cones[ci];
                        if let Some((cex, exp)) = out.cex {
                            stats.sat_counterexamples += 1;
                            get_or_init_bank(&mut banks, ci, cone, base_seed).push_counterexample(cex, exp);
                        }
                        if let Some((cleaned, cand_cost)) = out.proven {
                            stats.sat_proven += 1;
                            engines.mark_verified_in_process(&cone.orig, &cleaned);
                            if self.record_proven_deterministic(
                                cone,
                                cleaned,
                                cand_cost,
                                "lemma_db",
                                engines,
                                &mut best_by_key,
                                &mut proven_pool_by_key,
                                &mut stats,
                            ) {
                                retain_improved_cone(
                                    &mut improved_cones_by_key,
                                    cone,
                                    get_or_init_bank(&mut banks, ci, cone, base_seed),
                                );
                                stats.lemma_hits += 1;
                            }
                        }
                    }
                }

                // Stage 1: Multi-core CPU parallel E-Graph equality saturation + Pareto K=6 extraction + CDCL SAT proving!
                // Wave 103/106: Sweeps up to `24,576` deduplicated cross-function hot cones on deep `-O4` budgets (`>= 35s`),
                // `16,384` on fast `-O3`/`30s` budgets (`12,288..16,384` on Tier 1+), with lazy on-demand `VecBank` generation!
                let remaining_tiers = tiers.len().saturating_sub(tier_idx).max(1);
                let nuclear_budget = matches!(self.cfg.budget, BudgetSpec::Infinite)
                    || matches!(self.cfg.budget, BudgetSpec::Duration(d) if d >= Duration::from_secs(35));
                let s1_cap = if small_crate_o3 {
                    1_024
                } else {
                    match (nuclear_budget, tier_idx == 0) {
                        (true, true) => 24_576,
                        (true, false) => 16_384,
                        (false, true) => 16_384,
                        (false, false) => 12_288,
                    }
                };
                let s1_count = active_cones.len().min(s1_cap);
                if s1_count > 0
                    && !check_stop(&mut stats)
                    && let Some(raw_s1_deadline) = self.stage1_deadline(start, stage1_spent, remaining_tiers)
                {
                    let s1_start = Instant::now();
                    let s1_deadline = if small_crate_o3 {
                        raw_s1_deadline.min(s1_start + Duration::from_millis(120))
                    } else {
                        raw_s1_deadline
                    };
                    let s1_timeouts = std::sync::atomic::AtomicUsize::new(0);
                    engines.sync_stage1_no_win_epoch();
                    struct Stage1Outcome {
                        proven: Vec<(SuperProg, AppleCost)>,
                        cex: Vec<([Val128; MAX_SUPER_INPUTS], Val128)>,
                        lazy_bank: Option<VecBank>,
                        no_win_key: Option<u64>,
                    }
                    let learned_snapshot = engines.learned_lemmas.clone();
                    let no_win_snapshot = &engines.stage1_no_win_cones;
                    let s1_memo_key = |cone_key: u64, hot_pareto: bool, is_deep: bool| -> u64 {
                        cone_key
                            ^ (u64::from(hot_pareto) * 0x9E37_79B9_7F4A_7C15)
                            ^ (u64::from(is_deep) * 0xBF58_476D_1CE4_E5B9)
                    };
                    let seeds: Vec<(SuperProg, AppleCost)> = active_cones[..s1_count]
                        .iter()
                        .map(|c| {
                            best_by_key
                                .get(&c.key)
                                .map(|(p, cost, _)| (p.clone(), *cost))
                                .unwrap_or_else(|| (c.orig.clone(), c.orig_cost))
                        })
                        .collect();
                    let sat_budget = eff_sat_budget;
                    let enable_oracle = self.cfg.enable_oracle;
                    let s1_slots: Vec<Mutex<Option<Stage1Outcome>>> =
                        (0..s1_count).map(|_| Mutex::new(None)).collect();

                    // Wave 104: chunk size 2 + tiered SAT conflict budget (`ci < 512` gets full `sat_budget`,
                    // `512..2048` gets `<= 12k`, tail `>= 2048` gets `<= 4k`) so slow nonlinear tail proofs NEVER
                    // cause out-of-time stalls on hot-loop cones (`intern_predicate`, `intern_ty`, `Sharded`)!
                    pool.for_each_claimed(s1_count, 2, |ci| {
                        let now = Instant::now();
                        if is_stopped() || now >= s1_deadline {
                            return;
                        }
                        let s1_rem = s1_deadline.saturating_duration_since(now);
                        if s1_rem.is_zero() {
                            return;
                        }
                        let _until = Until::new(s1_deadline);
                        let eg_cap = if fast_o3_budget { Duration::from_millis(6) } else { Duration::from_millis(10) };
                        let eg_budget = self.slice_budget(start, s1_rem.min(eg_cap));
                        let ms = (eg_budget.as_millis() as u64).max(1);
                        // Top 256 (fast `-O3`) / 1,024 (`-O4`) hottest cones get deep saturation; tail cones
                        // use ultra-fast saturation (`~80 µs/cone` with TLS scratch) to sweep 4x-8x more hot cones!
                        let deep_cut = if small_crate_o3 {
                            64
                        } else if fast_o3_budget {
                            256
                        } else {
                            1024
                        };
                        let is_deep = !(ci >= deep_cut || ms <= 5);
                        let eg_cfg = if !is_deep {
                            SaturationCfg::fast()
                        } else {
                            SaturationCfg::deep(ms)
                        };
                        let hot_pareto = enable_oracle && ci < 256;
                        let is_untouched = seeds[ci].0 == active_cones[ci].orig;
                        let mkey = s1_memo_key(active_cones[ci].key, hot_pareto, is_deep);
                        // Wave 121 (`FTLC #2`): Skip cones already saturated cleanly by Stage 1 in an earlier
                        // tier/pass with 0 wins (invalidated automatically when `learned_lemmas` grows!).
                        if is_untouched && no_win_snapshot.contains(&mkey) {
                            return;
                        }
                        let cands: Vec<(SuperProg, AppleCost)> = if hot_pareto {
                            let (vars, _st) =
                                egraph::optimize_prog_pareto(&seeds[ci].0, cost_model, &eg_cfg, &learned_snapshot, 6);
                            vars
                        } else {
                            let (cand, _st) =
                                egraph::optimize_prog(&seeds[ci].0, cost_model, &eg_cfg, &learned_snapshot);
                            if cand == seeds[ci].0 || !cand.is_valid() {
                                Vec::new()
                            } else {
                                let cc = cost_model.cost(&cand);
                                if cc.is_strictly_better_than(seeds[ci].1) {
                                    vec![(cand, cc)]
                                } else {
                                    Vec::new()
                                }
                            }
                        };
                        // Pillar 6 (`I-16`): run joint RVSDG `ExoticEGraph` port-latency co-extractor across ALL
                        // Stage-1 hot cones (`try_exotic_coextract` runs ~15ns `fast_prefilter_super_prog` bailout)!
                        // Wave 120: `try_exotic_coextract` ALREADY formally SAT-proves its returned `SuperProg`
                        // against `seeds[ci].0`; track `already_proven` to skip redundant 2nd CDCL-SAT proof!
                        let mut cands_tagged: Vec<(SuperProg, AppleCost, bool)> =
                            cands.into_iter().map(|(p, c)| (p, c, false)).collect();
                        if Instant::now() < s1_deadline
                            && !(small_crate_o3 && s1_timeouts.load(Ordering::Relaxed) >= 4)
                        {
                            let _exotic_cap = fast_o3_budget
                                .then(|| Until::new(Instant::now() + Duration::from_millis(proof_cap_ms)));
                            if let Some((ex_sp, ex_cc)) = try_exotic_coextract(&seeds[ci].0, cost_model, sat_budget)
                                && !cands_tagged.iter().any(|(p, _, _)| *p == ex_sp)
                            {
                                let proven_vs_orig = is_untouched;
                                cands_tagged.push((ex_sp, ex_cc, proven_vs_orig));
                            }
                        }
                        if cands_tagged.is_empty() {
                            if is_untouched && !is_stopped() && Instant::now() < s1_deadline {
                                *s1_slots[ci].lock().unwrap() = Some(Stage1Outcome {
                                    proven: Vec::new(),
                                    cex: Vec::new(),
                                    lazy_bank: None,
                                    no_win_key: Some(mkey),
                                });
                            }
                            return;
                        }
                        let mut lazy_bank: Option<VecBank> = None;
                        let bank_ref: &VecBank = if let Some(b) = banks[ci].as_ref() {
                            b
                        } else {
                            let b = VecBank::generate_for(
                                &active_cones[ci].orig,
                                64,
                                base_seed ^ (ci as u64).wrapping_mul(0x9E37_79B9),
                            );
                            lazy_bank = Some(b);
                            lazy_bank.as_ref().unwrap()
                        };
                        let mut proven = Vec::new();
                        let mut cexs = Vec::new();
                        for (cand, cand_cost, already_proven) in cands_tagged {
                            if is_stopped() || Instant::now() >= s1_deadline {
                                break;
                            }
                            if !cand.is_valid() || !matches_bank(&cand, bank_ref) {
                                continue;
                            }
                            if already_proven {
                                proven.push((cand.dce(), cand_cost));
                                continue;
                            }
                            let tiered_sat_budget = if ci < 512 {
                                sat_budget
                            } else if ci < 2048 {
                                sat_budget.min(12_000)
                            } else {
                                sat_budget.min(4_000)
                            };
                            if fast_o3_budget && fast_o3_proof_timed_out(&active_cones[ci].orig, &cand) {
                                continue;
                            }
                            if small_crate_o3 && s1_timeouts.load(Ordering::Relaxed) >= 4 {
                                break;
                            }
                            let _proof_cap = fast_o3_budget
                                .then(|| Until::new(Instant::now() + Duration::from_millis(proof_cap_ms)));
                            match prove_super_equiv_tiered(&active_cones[ci].orig, &cand, tiered_sat_budget) {
                                SuperProveResult::Proven => {
                                    proven.push((cand.dce(), cand_cost));
                                }
                                SuperProveResult::Counterexample(cex) => {
                                    let exp = eval_prog_cpu(
                                        &active_cones[ci].orig,
                                        &cex[..active_cones[ci].orig.n_inputs as usize],
                                    );
                                    cexs.push((cex, exp));
                                }
                                SuperProveResult::Unknown => {
                                    if fast_o3_budget && Instant::now() < s1_deadline {
                                        s1_timeouts.fetch_add(1, Ordering::Relaxed);
                                        record_fast_o3_proof_timeout(&active_cones[ci].orig, &cand);
                                    }
                                }
                            }
                        }
                        if !proven.is_empty() || !cexs.is_empty() {
                            *s1_slots[ci].lock().unwrap() =
                                Some(Stage1Outcome { proven, cex: cexs, lazy_bank, no_win_key: None });
                        } else if is_untouched && !is_stopped() && Instant::now() < s1_deadline {
                            *s1_slots[ci].lock().unwrap() = Some(Stage1Outcome {
                                proven: Vec::new(),
                                cex: Vec::new(),
                                lazy_bank: None,
                                no_win_key: Some(mkey),
                            });
                        }
                    });
                    stage1_spent = stage1_spent.saturating_add(s1_start.elapsed());

                    // Deterministic ascending merge of Stage 1 results.
                    for (ci, slot) in s1_slots.into_iter().enumerate() {
                        let Some(out) = slot.into_inner().unwrap() else { continue };
                        if let Some(mkey) = out.no_win_key {
                            if engines.stage1_no_win_cones.len() < 65_536 {
                                engines.stage1_no_win_cones.insert(mkey);
                            }
                            continue;
                        }
                        if banks[ci].is_none() && let Some(lb) = out.lazy_bank {
                            banks[ci] = Some(lb);
                        }
                        let cone = &active_cones[ci];
                        for (cex, exp) in out.cex {
                            stats.sat_counterexamples += 1;
                            get_or_init_bank(&mut banks, ci, cone, base_seed).push_counterexample(cex, exp);
                        }
                        for (cleaned, cand_cost) in out.proven {
                            stats.sat_proven += 1;
                            if self.record_proven_deterministic(
                                cone,
                                cleaned,
                                cand_cost,
                                "egraph",
                                engines,
                                &mut best_by_key,
                                &mut proven_pool_by_key,
                                &mut stats,
                            ) {
                                retain_improved_cone(
                                    &mut improved_cones_by_key,
                                    cone,
                                    get_or_init_bank(&mut banks, ci, cone, base_seed),
                                );
                                stats.egraph_rewrites += 1;
                            }
                        }
                    }
                    // Stage 1c (Pillar 6 `I-16`, Wave 116+118): 2-tier multi-output shared-DAG co-extraction via
                    // `try_exotic_dag_coextract_pair` (`exotic_isa::try_superopt_exotic_dag`) over BOTH:
                    //   - Tier 1 (same-block): `(func_id, block_id, ty, sorted_live_ins)` (up to 48 pairs)
                    //   - Tier 2 (cross-block same-fn): `(func_id, ty, sorted_live_ins)` (fills up to 64 pairs,
                    //     catching inlined cross-block `cmp::minmax`, `(lo, hi)` `widening_mul`, & `(quot, rem)`!)
                    if !check_stop(&mut stats)
                        && Instant::now() < s1_deadline
                        && !(small_crate_o3 && s1_timeouts.load(Ordering::Relaxed) >= 4)
                    {
                        let dag_dl = s1_deadline.min(
                            Instant::now() + Duration::from_millis(if small_crate_o3 { 25 } else { 60 }),
                        );
                        let mut by_blk_in: FxMap<(u32, u32, SuperType, Vec<SsaVal>), (usize, usize)> = FxMap::default();
                        let mut by_fn_in: FxMap<(u32, SuperType, Vec<SsaVal>), (usize, usize)> = FxMap::default();
                        let mut seen_pairs: FxSet<(usize, usize)> = FxSet::default();
                        let mut dag_pairs: Vec<(usize, usize, usize, usize)> = Vec::new();
                        let mut cross_blk_pairs: Vec<(usize, usize, usize, usize)> = Vec::new();
                        'dag_scan: for ci in 0..s1_count.min(2048) {
                            let cone = &active_cones[ci];
                            if cone.orig.insts.is_empty() || cone.orig.insts.len() > 14 {
                                continue;
                            }
                            for (si, site) in cone.sites.iter().take(4).enumerate() {
                                if site.live_ins.is_empty()
                                    || site.live_ins.len() > 4
                                    || site.live_ins.len() != cone.orig.n_inputs as usize
                                {
                                    continue;
                                }
                                let mut sorted_ins = site.live_ins.clone();
                                sorted_ins.sort_unstable();
                                let k_blk = (site.func_id, site.block_id, cone.orig.ty, sorted_ins.clone());
                                if let Some(&(prev_ci, prev_si)) = by_blk_in.get(&k_blk) {
                                    if prev_ci != ci {
                                        let pkey = (prev_ci.min(ci), prev_ci.max(ci));
                                        if seen_pairs.insert(pkey) {
                                            dag_pairs.push((prev_ci, prev_si, ci, si));
                                            if dag_pairs.len() >= 48 {
                                                break 'dag_scan;
                                            }
                                        }
                                    }
                                } else {
                                    by_blk_in.insert(k_blk, (ci, si));
                                }
                                let k_fn = (site.func_id, cone.orig.ty, sorted_ins);
                                if let Some(&(prev_ci, prev_si)) = by_fn_in.get(&k_fn) {
                                    if prev_ci != ci && cross_blk_pairs.len() < 32 {
                                        let pkey = (prev_ci.min(ci), prev_ci.max(ci));
                                        if !seen_pairs.contains(&pkey) {
                                            cross_blk_pairs.push((prev_ci, prev_si, ci, si));
                                        }
                                    }
                                } else {
                                    by_fn_in.insert(k_fn, (ci, si));
                                }
                            }
                        }
                        for p in cross_blk_pairs {
                            if dag_pairs.len() >= 64 {
                                break;
                            }
                            let pkey = (p.0.min(p.2), p.0.max(p.2));
                            if seen_pairs.insert(pkey) {
                                dag_pairs.push(p);
                            }
                        }
                        for (ca, sa_idx, cb, sb_idx) in dag_pairs {
                            if check_stop(&mut stats) || Instant::now() >= dag_dl {
                                break;
                            }
                            let sa_ins = &active_cones[ca].sites[sa_idx].live_ins;
                            let sb_ins = &active_cones[cb].sites[sb_idx].live_ins;
                            let Some((b_to_a, a_to_b, is_identity)) = compute_input_permutation(sa_ins, sb_ins) else {
                                continue;
                            };
                            let pa = best_by_key
                                .get(&active_cones[ca].key)
                                .map(|(p, _, _)| p.clone())
                                .unwrap_or_else(|| active_cones[ca].orig.clone());
                            let pb_raw = best_by_key
                                .get(&active_cones[cb].key)
                                .map(|(p, _, _)| p.clone())
                                .unwrap_or_else(|| active_cones[cb].orig.clone());
                            let Some(pb_aligned) = (if is_identity {
                                Some(pb_raw)
                            } else {
                                remap_prog_inputs(&pb_raw, &b_to_a)
                            }) else {
                                continue;
                            };
                            if let Some((opt_a, opt_b_aligned)) =
                                try_exotic_dag_coextract_pair(&pa, &pb_aligned, cost_model, sat_budget)
                            {
                                let opt_b = if is_identity {
                                    Some(opt_b_aligned)
                                } else {
                                    remap_prog_inputs(&opt_b_aligned, &a_to_b)
                                };
                                let cands: [(usize, Option<SuperProg>); 2] = [(ca, Some(opt_a)), (cb, opt_b)];
                                for (ci, cand_opt) in cands {
                                    let Some(cand) = cand_opt else { continue };
                                    let cone = &active_cones[ci];
                                    let cur_cost = best_by_key.get(&cone.key).map(|(_, c, _)| *c).unwrap_or(cone.orig_cost);
                                    let cand_cost = cost_model.cost(&cand);
                                    if cand.is_valid() && cand_cost.is_strictly_better_than(cur_cost) {
                                        let bank = get_or_init_bank(&mut banks, ci, cone, base_seed);
                                        if matches_bank(&cand, bank)
                                            && prove_super_equiv_tiered(&cone.orig, &cand, sat_budget.min(4_000))
                                                == SuperProveResult::Proven
                                        {
                                            stats.sat_proven += 1;
                                            if self.record_proven_deterministic(
                                                cone,
                                                cand,
                                                cand_cost,
                                                "egraph",
                                                engines,
                                                &mut best_by_key,
                                                &mut proven_pool_by_key,
                                                &mut stats,
                                            ) {
                                                retain_improved_cone(&mut improved_cones_by_key, cone, bank);
                                                stats.egraph_rewrites += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Stage 1d: Bounded (`<= 250ms`) Apple Silicon Hardware Oracle sweep over Stage-1 Pareto cones!
                    // Immediately races every multi-variant (`pool.len() >= 2`) or top-64 hot-loop Stage-1 cone on
                    // live `cntvct_el0` hardware cycles BEFORE GPU STOKE starts (so even cones skipped by Stage 2/3
                    // get true hardware-selected schedules -> 250+ oracle wins in < 0.25s!).
                    if self.cfg.enable_oracle && !check_stop(&mut stats) {
                        let oracle_cap = self.slice_budget(start, Duration::from_millis(250));
                        let oracle_dl = Instant::now() + oracle_cap;
                        let n_oracle_scan = s1_count.min(288);
                        for ci in 0..n_oracle_scan {
                            if check_stop(&mut stats) || Instant::now() >= oracle_dl {
                                break;
                            }
                            let cone = &active_cones[ci];
                            if let Some(pool_cands) = proven_pool_by_key.get(&cone.key)
                                && !pool_cands.is_empty()
                                && (pool_cands.len() >= 2 || (cone.max_loop_depth >= 1 && ci < 64))
                                && oracle_ranked_len.get(&cone.key).copied().unwrap_or(0) < pool_cands.len()
                            {
                                oracle_ranked_len.insert(cone.key, pool_cands.len());
                                let mut race: Vec<SuperProg> = Vec::with_capacity(pool_cands.len() + 1);
                                race.push(cone.orig.clone());
                                race.extend(pool_cands.iter().take(6).cloned());
                                stats.oracle_evals += 1;
                                let bank = get_or_init_bank(&mut banks, ci, cone, base_seed);
                                if let Some(win_idx) = engines.rank_with_oracle(&race, bank)
                                    && win_idx > 0
                                    && let Some(winner) = race.get(win_idx)
                                {
                                    let win_cost = cost_model.cost(winner);
                                    best_by_key.insert(cone.key, (winner.clone(), win_cost, "oracle"));
                                    retain_improved_cone(&mut improved_cones_by_key, cone, bank);
                                    engines.store_lemma(cone.key, &cone.orig, winner, "oracle");
                                    stats.oracle_wins += 1;
                                }
                            }
                        }
                    }

                    // Emit live progress right after parallel Stage 1 completes.
                    self.recompute_cost_totals(&active_cones, &improved_cones_by_key, &best_by_key, &mut stats);
                    let (g_disp, g_cands) = engines.gpu_telemetry();
                    stats.gpu_dispatches = g_disp;
                    stats.gpu_cands_eval = g_cands;
                    stats.elapsed_ms = start.elapsed().as_millis() as u64;
                    reporter.maybe_report(tier_ops, &stats, false);
                }
                last_s1_learned_len = engines.learned_lemmas.len();
            } else if !active_cones.is_empty()
                && engines.learned_lemmas.len() > last_s1_learned_len
                && !check_stop(&mut stats)
            {
                // Cross-Cycle Dynamic Learned-Lemma Compounding: Stage 2/3 (GPU STOKE / Obs-Equiv / MCTS / Synth)
                // proved new rewrites in cycle `C - 1` -> publish updated `learned_lemmas` snapshot to ALL parallel
                // workers in cycle `C` so E-Graph composes them into deeper 16–24 op rewrites!
                let learned_snapshot = engines.learned_lemmas.clone();
                last_s1_learned_len = learned_snapshot.len();
                let rem_share = self
                    .cfg
                    .budget
                    .remaining(start)
                    .map_or(Duration::from_millis(250), |r| (r / 10).min(Duration::from_millis(250)));
                if !rem_share.is_zero() {
                    let compound_deadline = Instant::now() + rem_share;
                    let n_hot = active_cones.len().min(256);
                    for ci in 0..n_hot {
                        let _ = get_or_init_bank(&mut banks, ci, &active_cones[ci], base_seed);
                    }
                    struct CompoundOutcome {
                        proven: Vec<(SuperProg, AppleCost)>,
                        cex: Vec<([Val128; MAX_SUPER_INPUTS], Val128)>,
                    }
                    let seeds: Vec<(SuperProg, AppleCost)> = active_cones[..n_hot]
                        .iter()
                        .map(|c| {
                            best_by_key
                                .get(&c.key)
                                .map(|(p, cost, _)| (p.clone(), *cost))
                                .unwrap_or_else(|| (c.orig.clone(), c.orig_cost))
                        })
                        .collect();
                    let sat_budget = self.cfg.sat_conflict_budget;
                    let slots: Vec<Mutex<Option<CompoundOutcome>>> =
                        (0..n_hot).map(|_| Mutex::new(None)).collect();

                    pool.for_each_claimed(n_hot, 2, |ci| {
                        let now = Instant::now();
                        if is_stopped() || now >= compound_deadline {
                            return;
                        }
                        let rem = compound_deadline.saturating_duration_since(now);
                        if rem.is_zero() {
                            return;
                        }
                        let _until = Until::new(compound_deadline);
                        let ms = (rem.min(Duration::from_millis(10)).as_millis() as u64).max(1);
                        let eg_cfg = if ms <= 6 { SaturationCfg::fast() } else { SaturationCfg::deep(ms) };
                        let (cand, _st) =
                            egraph::optimize_prog(&seeds[ci].0, cost_model, &eg_cfg, &learned_snapshot);
                        if cand == seeds[ci].0 || !cand.is_valid() {
                            return;
                        }
                        let cc = cost_model.cost(&cand);
                        let Some(bank) = banks[ci].as_ref() else { return };
                        if !cc.is_strictly_better_than(seeds[ci].1)
                            || !matches_bank(&cand, bank)
                            || Instant::now() >= compound_deadline
                        {
                            return;
                        }
                        let mut proven = Vec::new();
                        let mut cexs = Vec::new();
                        match prove_super_equiv_tiered(&active_cones[ci].orig, &cand, sat_budget) {
                            SuperProveResult::Proven => proven.push((cand.dce(), cc)),
                            SuperProveResult::Counterexample(cex) => {
                                let exp = eval_prog_cpu(
                                    &active_cones[ci].orig,
                                    &cex[..active_cones[ci].orig.n_inputs as usize],
                                );
                                cexs.push((cex, exp));
                            }
                            SuperProveResult::Unknown => {}
                        }
                        if !proven.is_empty() || !cexs.is_empty() {
                            *slots[ci].lock().unwrap() = Some(CompoundOutcome { proven, cex: cexs });
                        }
                    });

                    for (ci, slot) in slots.into_iter().enumerate() {
                        let Some(out) = slot.into_inner().unwrap() else { continue };
                        let cone = &active_cones[ci];
                        for (cex, exp) in out.cex {
                            stats.sat_counterexamples += 1;
                            get_or_init_bank(&mut banks, ci, cone, base_seed).push_counterexample(cex, exp);
                        }
                        for (cleaned, cand_cost) in out.proven {
                            stats.sat_proven += 1;
                            if self.record_proven_deterministic(
                                cone,
                                cleaned,
                                cand_cost,
                                "egraph",
                                engines,
                                &mut best_by_key,
                                &mut proven_pool_by_key,
                                &mut stats,
                            ) {
                                retain_improved_cone(
                                    &mut improved_cones_by_key,
                                    cone,
                                    get_or_init_bank(&mut banks, ci, cone, base_seed),
                                );
                                stats.egraph_rewrites += 1;
                            }
                        }
                    }
                }
            }

            if active_cones.is_empty() || check_stop(&mut stats) {
                break;
            }

            // Wave 121 (`FTLC #1`): Zero-Loop `-O3` GPU Skip — on fast `-O3` paced budgets (`<= 5s`, `cycles: None`),
            // if the module has ZERO hot-loop cones (`max_loop_depth == 0` everywhere), Stage 0 (LemmaDb) + Stage 1
            // (E-Graph + Exotic + Multi-output DAG + Oracle) already captured all depth-0 wins in `< 100ms`; skip
            // Stage 2/3 Metal GPU STOKE completely so cold glue crates pay 0ms of Metal GPU lock!
            if fast_o3_budget && active_cones.iter().all(|c| c.max_loop_depth == 0) {
                cycle += 1;
                stats.cycles_completed = cycle;
                self.recompute_cost_totals(&active_cones, &improved_cones_by_key, &best_by_key, &mut stats);
                let (g_disp, g_cands) = engines.gpu_telemetry();
                stats.gpu_dispatches = g_disp;
                stats.gpu_cands_eval = g_cands;
                stats.elapsed_ms = start.elapsed().as_millis() as u64;
                reporter.maybe_report(tier_ops, &stats, false);
                if tier_idx + 1 < tiers.len() {
                    tier_idx += 1;
                    continue;
                } else {
                    break;
                }
            }

            // Wave 113: Batch 2× more hot cones per Metal GPU wave (`max_bandit = 1280..2048`, `max_cones_per_wave`
            // doubled to `(pool_threads * 2).clamp(8, 32)` with tighter per-cone GPU slices so each wave still lands
            // in ~135ms with 100% Rule-0 H6 5-core chunking safety while doubling unique hot-cone coverage!).
            let rem_now = self.cfg.budget.remaining(start);
            let nuclear_gpu = rem_now.is_none_or(|r| r >= Duration::from_secs(20));
            let deep_gpu = !fast_o3_budget && rem_now.is_none_or(|r| r >= Duration::from_secs(10));
            let long_slice = !fast_o3_budget && rem_now.is_none_or(|r| r >= Duration::from_secs(2));
            let max_bandit = if nuclear_gpu {
                2048
            } else if small_crate_o3 {
                24
            } else if fast_o3_budget {
                256
            } else {
                1280
            };
            let mut bandit_cones: Vec<usize> = Vec::with_capacity(active_cones.len().min(max_bandit));
            for (ci, c) in active_cones.iter().enumerate() {
                if bandit_cones.len() >= max_bandit {
                    break;
                }
                // Wave 122: On fast `-O3`, focus Metal GPU STOKE strictly on hot inner-loop cones (`loop_depth >= 1`)
                // (Stage 1 E-Graph + Exotic + DAG already handles cold depth-0 glue in `< 100ms`!).
                if fast_o3_budget && c.max_loop_depth == 0 {
                    continue;
                }
                // Wave 124 (`#3511`): On single-crate `--release` (`<= 3s`), skip cones already improved by Stage 0
                // `LemmaDb` or Stage 1 E-Graph/Exotic so cached `std`/`libtest` cones pay 0ms of Metal GPU lock!
                if small_crate_o3 && best_by_key.contains_key(&c.key) {
                    continue;
                }
                let cur_len = best_by_key.get(&c.key).map_or(c.orig.insts.len(), |(p, _, _)| p.insts.len());
                if cur_len >= 2 {
                    bandit_cones.push(ci);
                }
            }
            if bandit_cones.is_empty() && !small_crate_o3 {
                let fallback_cap = if fast_o3_budget { 32 } else { max_bandit };
                bandit_cones.extend(0..active_cones.len().min(fallback_cap));
            }
            if bandit_cones.is_empty() {
                cycle += 1;
                stats.cycles_completed = cycle;
                break;
            }
            let hot_cap = bandit_cones.len();
            let weights: Vec<u64> = bandit_cones
                .iter()
                .map(|&ci| {
                    let c = &active_cones[ci];
                    match best_by_key.get(&c.key) {
                        // Wave 119: Boost untouched rich multi-op cones (`>= 3` ops) by 1.5× so Metal GPU STOKE
                        // attacks high-leverage multi-op cones ahead of trivial 2-op cones!
                        None if c.orig.insts.len() >= 3 => (c.total_weight.saturating_mul(3) / 2).max(1),
                        None => c.total_weight,
                        Some((p, _, _)) if p.insts.len() <= 2 => (c.total_weight / 4).max(1),
                        Some(_) => (c.total_weight / 2).max(1),
                    }
                })
                .collect();
            let depths: Vec<u8> = bandit_cones.iter().map(|&ci| active_cones[ci].max_loop_depth).collect();
            let mut bandit = ConeBandit::new_with_depths(&weights, &depths);
            let steps_this_cycle = if small_crate_o3 {
                // Wave 124 (`#3511`): Single crisp GPU wave (`<= 16` untouched inner-loop cones) keeps
                // single-crate `--release --test` `concorde-gpu.lock` hold `<= 90ms` and total superopt `< 300ms`!
                hot_cap.clamp(1, 16)
            } else if fast_o3_budget {
                // Wave 122: 3 crisp Metal GPU waves (`<= 96` hottest inner-loop cones) keep `-O3` superopt
                // `< 1.8s` on single crates and `~8s` on `rustc-main` while hitting 100% of hot-loop wins!
                hot_cap.clamp(1, 96)
            } else if tier_idx == 0 {
                // Wave 117/119: Maximize `-O4` unique hot-cone coverage through Metal GPU STOKE
                // (`384`/`512` Tier-0, `512`/`640` Tier-1+ on nuclear `-O4`, strictly under Rule-0 `H6`!)
                hot_cap.clamp(1, if nuclear_gpu { 512 } else if deep_gpu { 384 } else { 320 })
            } else {
                hot_cap.clamp(1, if nuclear_gpu { 640 } else if deep_gpu { 512 } else if long_slice { 320 } else { 256 })
            };
            let max_cones_per_wave = if engines.gpu.is_some() {
                // 2 cones/worker overlaps 2× hot cones per Metal GPU wave while preserving ~135ms wave cadence!
                (pool_threads * 2).clamp(8, 32).min(hot_cap)
            } else {
                (pool_threads * 2).clamp(4, 32).min(hot_cap)
            };
            let mut processed_in_cycle = 0usize;
            let mut waves_in_cycle = 0usize;
            let mut empty_waves_streak = 0usize;

            while processed_in_cycle < steps_this_cycle && !check_stop(&mut stats) {
                waves_in_cycle += 1;
                let want = (steps_this_cycle - processed_in_cycle).min(max_cones_per_wave);
                let wave_arms = bandit.select_batch(want);
                if wave_arms.is_empty() {
                    break;
                }
                let wave_cones: Vec<usize> = wave_arms.iter().map(|&arm| bandit_cones[arm]).collect();
                processed_in_cycle += wave_cones.len();

                // Grow adversarial vector banks progressively across cycles (`64 -> 256 -> 1024`).
                let target_vecs = match cycle {
                    0 => 64,
                    1..=2 => 256,
                    _ => 1024,
                };
                for &ci in &wave_cones {
                    let bank = get_or_init_bank(&mut banks, ci, &active_cones[ci], base_seed);
                    if bank.len() < target_vecs {
                        bank.grow(
                            &active_cones[ci].orig,
                            target_vecs,
                            self.cfg.seed ^ (cycle as u64).wrapping_mul(0x517C_C1B7),
                        );
                    }
                }

                // Build deterministic work items: 1 primary item per cone + extra diverse-seed replicas
                // when `wave_cones.len() < pool_threads` and budget allows so all CPU cores + Metal GPU stay busy!
                let mut work_items: Vec<(usize, usize)> = wave_cones.iter().map(|&ci| (ci, 0usize)).collect();
                let enough_for_replicas = self
                    .cfg
                    .budget
                    .remaining(start)
                    .is_none_or(|rem| rem >= Duration::from_millis(50));
                if wave_cones.len() < pool_threads && enough_for_replicas {
                    let mut replica_id = 1usize;
                    while work_items.len() < pool_threads {
                        let ci = wave_cones[(work_items.len() - wave_cones.len()) % wave_cones.len()];
                        work_items.push((ci, replica_id));
                        replica_id += 1;
                    }
                }

                struct WorkSnapshot {
                    cone_idx: usize,
                    replica_id: usize,
                    seed_prog: SuperProg,
                    cur_cost: AppleCost,
                    bank: VecBank,
                }
                struct WaveOutcome {
                    proven: Vec<(SuperProg, AppleCost, &'static str)>,
                    cexs: Vec<([Val128; MAX_SUPER_INPUTS], Val128)>,
                    sat_proven: usize,
                    sat_cex: usize,
                }

                let before_scores: Vec<(usize, usize, u32)> = wave_arms
                    .iter()
                    .zip(wave_cones.iter())
                    .map(|(&arm, &ci)| {
                        let cone = &active_cones[ci];
                        let sc = best_by_key.get(&cone.key).map(|(_, c, _)| c.score).unwrap_or(cone.orig_cost.score);
                        (arm, ci, sc)
                    })
                    .collect();

                let snapshots: Vec<WorkSnapshot> = work_items
                    .iter()
                    .map(|&(ci, replica_id)| {
                        let cone = &active_cones[ci];
                        let (seed_prog, cur_cost) = best_by_key
                            .get(&cone.key)
                            .map(|(p, c, _)| (p.clone(), *c))
                            .unwrap_or_else(|| (cone.orig.clone(), cone.orig_cost));
                        let bank = banks[ci].as_ref().expect("wave bank initialized").clone();
                        WorkSnapshot { cone_idx: ci, replica_id, seed_prog, cur_cost, bank }
                    })
                    .collect();

                let outcomes: Vec<Mutex<Option<WaveOutcome>>> =
                    (0..snapshots.len()).map(|_| Mutex::new(None)).collect();
                // Wave 134 (`#4105`): On `small_crate_o3` (`<= 3s` auto-`-O3`, `<= 16` cones, `6ms` burst),
                // running the 16 cones in parallel across 16 P-cores (~6ms wall) beats cold Metal `Session::new()`
                // + serialized `concorde-gpu.lock` (~110ms wall), eliminating the `+91ms` `bench_gpu_soa` tax
                // while keeping `-O4` & `rustc-main` (`budget > 3s`) Metal GPU STOKE 100% intact!
                let gpu_shared = if small_crate_o3 { None } else { engines.gpu.clone() };
                let has_gpu = gpu_shared
                    .as_ref()
                    .is_some_and(|g| g.lock().is_ok_and(|mut ev| ev.has_gpu()));
                let max_ops = engines.max_ops;
                let sat_budget = eff_sat_budget;
                let run_obs_this_cycle = cycle == tier_idx || cycle % 3 == 0;

                // (A wave ends when its last worker does: no proof may outlast it by much.)
                let wave_cap = Duration::from_millis(if small_crate_o3 { 100 } else { 400 });
                let wave_end = Instant::now() + self.slice_budget(start, wave_cap);
                pool.for_each_claimed(snapshots.len(), 2, |wi| {
                    if is_stopped() {
                        return;
                    }
                    let _until = Until::new(wave_end);
                    let snap = &snapshots[wi];
                    let cone = &active_cones[snap.cone_idx];
                    let mut local_bank = snap.bank.clone();
                    let mut local_best_prog = snap.seed_prog.clone();
                    let mut local_best_cost = snap.cur_cost;
                    let mut local_proven: Vec<(SuperProg, AppleCost, &'static str)> = Vec::new();
                    let mut local_cexs: Vec<([Val128; MAX_SUPER_INPUTS], Val128)> = Vec::new();
                    let mut local_sat_proven = 0usize;
                    let local_sat_cex = 0usize;

                    let iter_seed = self.cfg.seed
                        ^ (cycle as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (snap.replica_id as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)
                        ^ cone.key;

                    let prev_cegis = local_bank.cegis_count;
                    // Every engine (`obs_equiv`, `synth`, `mcts`, `stoke_pt`) already formally proves every
                    // returned candidate via `cegis_verify_and_refine` (`SuperProveResult::Proven`) against
                    // `cone.orig` or SAT-proven `local_best_prog`. Accepting directly avoids redundant 2nd
                    // CDCL-SAT proofs AND never drops proven GPU STOKE wins when `is_stopped()` flips at deadline!
                    let mut try_verify = |cand: SuperProg,
                                          engine_name: &'static str,
                                          bank: &mut VecBank,
                                          best_prog: &mut SuperProg,
                                          best_cost: &mut AppleCost| {
                        if !cand.is_valid() {
                            return;
                        }
                        let cand_cost = cost_model.cost(&cand);
                        let strictly_better = cand_cost.is_strictly_better_than(*best_cost);
                        let pareto_worthy = strictly_better
                            || (local_proven.len() < 6
                                && cand_cost.score <= best_cost.score.saturating_add(best_cost.score / 8).min(cone.orig_cost.score)
                                && (cand_cost.crit_lat_x10 <= best_cost.crit_lat_x10
                                    || cand_cost.code_bytes <= best_cost.code_bytes));
                        if !pareto_worthy || !matches_bank(&cand, bank) {
                            return;
                        }
                        let h = cand.canonical_hash();
                        if h == cone.orig.canonical_hash()
                            || local_proven.iter().any(|(p, _, _)| p.canonical_hash() == h)
                        {
                            return;
                        }
                        local_sat_proven += 1;
                        let cleaned = cand.dce();
                        if strictly_better {
                            *best_prog = cleaned.clone();
                            *best_cost = cand_cost;
                        }
                        local_proven.push((cleaned, cand_cost, engine_name));
                    };

                    // Wave 88 Staggered Zero-Idle GPU Pipeline:
                    // When Metal GPU is active, even workers (`wi & 1 == 0`) run GPU STOKE *first* while odd workers
                    // run compact CPU `obs_equiv + synth + mcts`, then they swap — keeping all 8 Metal GPU ring slots
                    // 100% saturated continuously with zero lockstep CPU idle gaps!
                    let has_burst_budget = || -> bool {
                        !is_stopped()
                            && self.cfg.budget.remaining(start).is_none_or(|r| r >= Duration::from_millis(8))
                    };
                    let run_cpu_engines = |bank: &mut VecBank,
                                           best_prog: &mut SuperProg,
                                           best_cost: &mut AppleCost,
                                           verify: &mut dyn FnMut(
                        SuperProg,
                        &'static str,
                        &mut VecBank,
                        &mut SuperProg,
                        &mut AppleCost,
                    )| {
                        // Stage 2: Observational-Equivalence Semantic Enumerator (primary worker; when GPU active,
                        // compact 10–12ms slice strictly focused on <= 5-op cones where `max_depth == 4` hits exact wins,
                        // avoiding GPU mutex contention on larger cones!).
                        let allow_obs = !has_gpu || cone.orig.insts.len() <= 5;
                        if snap.replica_id == 0 && run_obs_this_cycle && allow_obs && has_burst_budget() {
                            let obs_cap = if small_crate_o3 {
                                Duration::from_millis(4)
                            } else if has_gpu {
                                if deep_gpu {
                                    Duration::from_millis(12)
                                } else {
                                    Duration::from_millis(10)
                                }
                            } else if deep_gpu {
                                Duration::from_millis(55)
                            } else if long_slice {
                                Duration::from_millis(45)
                            } else {
                                Duration::from_millis(35)
                            };
                            let b = self.slice_budget(start, obs_cap);
                            let cfg = ObsEquivCfg {
                                budget_ms: (b.as_millis() as u64).max(1),
                                max_ops: max_ops.min(12),
                                max_depth: 4,
                                cost_model,
                                sat_conflict_budget: sat_budget,
                                ..ObsEquivCfg::default()
                            };
                            let rep = search_obs_equiv_with_gpu(&cone.orig, bank, &cfg, gpu_shared.as_ref());
                            if !rep.pareto.is_empty() {
                                for (cand, _) in rep.pareto {
                                    verify(cand, "obs_equiv", bank, best_prog, best_cost);
                                }
                            } else if let Some((cand, _)) = rep.best {
                                verify(cand, "obs_equiv", bank, best_prog, best_cost);
                            }
                        }

                        // Stage 3a: Algebraic / CEGIS Magic-Constant Synth (primary worker per cone; Wave 119+121:
                        // `synthesize_algebraic` is deterministic on `cone.orig` and gated by `ConeFeatures` so we
                        // run once per tier ONLY on cones whose opcodes can match an algebraic synthesizer!).
                        if snap.replica_id == 0
                            && cycle == tier_idx
                            && ConeFeatures::scan(&cone.orig).worth_algebraic_synth(&cone.orig)
                            && has_burst_budget()
                        {
                            let rep = synthesize_algebraic(
                                &cone.orig,
                                bank,
                                cost_model,
                                sat_budget,
                            );
                            if let Some((cand, _)) = rep.best {
                                verify(cand, "synth", bank, best_prog, best_cost);
                            }
                        }

                        // Stage 3b: AlphaDev PUCT MCTS (when Metal GPU is active, focus tightly on top-64 small cones
                        // so GPU workers stay 95%+ resident in on-GPU STOKE without CPU/mutex stalls!).
                        let allow_mcts = !small_crate_o3
                            && (!has_gpu || (snap.replica_id == 0 && cone.orig.insts.len() <= 6 && snap.cone_idx < 64));
                        if allow_mcts && has_burst_budget() {
                            let mcts_cap = if has_gpu { Duration::from_millis(4) } else { Duration::from_millis(30) };
                            let b = self.slice_budget(start, mcts_cap);
                            let cfg = MctsCfg {
                                budget_ms: (b.as_millis() as u64).max(1),
                                max_ops: max_ops.min(16),
                                seed: iter_seed,
                                cost_model,
                                sat_conflict_budget: sat_budget,
                                ..MctsCfg::default()
                            };
                            let rep = search_mcts_with_gpu(best_prog, bank, cfg, gpu_shared.as_ref());
                            if let Some((cand, _)) = rep.best {
                                verify(cand, "mcts", bank, best_prog, best_cost);
                            }
                        }
                    };

                    let run_gpu_stoke = |bank: &mut VecBank,
                                         best_prog: &mut SuperProg,
                                         best_cost: &mut AppleCost,
                                         verify: &mut dyn FnMut(
                        SuperProg,
                        &'static str,
                        &mut VecBank,
                        &mut SuperProg,
                        &mut AppleCost,
                    )| {
                        // Stage 3c: 6-Slot Ring-Pipelined On-GPU Parallel Tempering STOKE MCMC (1.048M cands/dispatch!).
                        if best_prog.insts.len() >= 2 && has_burst_budget() {
                            let stoke_cap = if small_crate_o3 {
                                Duration::from_millis(6)
                            } else if has_gpu {
                                // Wave 113: Tighter per-cone slices paired with 2× `max_cones_per_wave` keep
                                // wave cadence at ~135ms while sweeping 2× more distinct hot cones per wave!
                                if deep_gpu && (cone.max_loop_depth >= 1 || snap.cone_idx < 256) {
                                    Duration::from_millis(70)
                                } else if deep_gpu {
                                    Duration::from_millis(55)
                                } else if long_slice {
                                    Duration::from_millis(45)
                                } else if fast_o3_budget {
                                    // Wave 122: Crisp `14ms` hot-loop `-O3` GPU bursts (3 waves = `~350ms` total!).
                                    Duration::from_millis(14)
                                } else {
                                    Duration::from_millis(18)
                                }
                            } else if deep_gpu && (cone.max_loop_depth >= 1 || snap.cone_idx < 256) {
                                Duration::from_millis(75)
                            } else if deep_gpu {
                                Duration::from_millis(60)
                            } else if long_slice {
                                Duration::from_millis(50)
                            } else if fast_o3_budget {
                                Duration::from_millis(18)
                            } else {
                                Duration::from_millis(35)
                            };
                            let b = self.slice_budget(start, stoke_cap);
                            let cfg = StokePtCfg {
                                budget_ms: (b.as_millis() as u64).max(1),
                                max_ops,
                                seed: iter_seed ^ 0x94D0_49BB_1331_11EB,
                                cost_model,
                                sat_conflict_budget: sat_budget,
                                ..StokePtCfg::default()
                            };
                            let rep = search_stoke_pt_with_gpu(best_prog, bank, cfg, gpu_shared.as_ref());
                            if !rep.pareto.is_empty() {
                                for (cand, _) in rep.pareto {
                                    verify(cand, "stoke_pt", bank, best_prog, best_cost);
                                }
                            } else if let Some((cand, _)) = rep.best {
                                verify(cand, "stoke_pt", bank, best_prog, best_cost);
                            }
                        }
                    };

                    if has_gpu && (wi & 1) == 0 {
                        run_gpu_stoke(&mut local_bank, &mut local_best_prog, &mut local_best_cost, &mut try_verify);
                        run_cpu_engines(&mut local_bank, &mut local_best_prog, &mut local_best_cost, &mut try_verify);
                    } else {
                        run_cpu_engines(&mut local_bank, &mut local_best_prog, &mut local_best_cost, &mut try_verify);
                        run_gpu_stoke(&mut local_bank, &mut local_best_prog, &mut local_best_cost, &mut try_verify);
                    }

                    // Harvest any new CEGIS counterexamples discovered inside the engines back into global `banks[ci]`.
                    if local_bank.cegis_count > prev_cegis {
                        let start_idx = prev_cegis.min(32).min(local_bank.inputs.len());
                        let end_idx = local_bank.cegis_count.min(32).min(local_bank.inputs.len());
                        for ci_idx in start_idx..end_idx {
                            local_cexs.push((local_bank.inputs[ci_idx], local_bank.expected[ci_idx]));
                        }
                    }

                    *outcomes[wi].lock().unwrap() = Some(WaveOutcome {
                        proven: local_proven,
                        cexs: local_cexs,
                        sat_proven: local_sat_proven,
                        sat_cex: local_sat_cex,
                    });
                });

                // Deterministic canonical merge of all parallel worker outcomes!
                let mut per_cone_proven: HashMap<usize, Vec<(SuperProg, AppleCost, &'static str)>> = HashMap::new();
                for (wi, slot) in outcomes.into_iter().enumerate() {
                    let Some(out) = slot.into_inner().unwrap() else { continue };
                    let ci = snapshots[wi].cone_idx;
                    stats.sat_proven += out.sat_proven;
                    stats.sat_counterexamples += out.sat_cex;
                    for (cex, exp) in out.cexs {
                        get_or_init_bank(&mut banks, ci, &active_cones[ci], base_seed).push_counterexample(cex, exp);
                    }
                    if !out.proven.is_empty() {
                        per_cone_proven.entry(ci).or_default().extend(out.proven);
                    }
                }

                let mut wave_new_wins = 0usize;
                for &(arm, ci, before_score) in &before_scores {
                    let cone = &active_cones[ci];
                    if let Some(mut cands) = per_cone_proven.remove(&ci) {
                        // Canonical total order guarantees 100% deterministic patch selection across thread schedules!
                        cands.sort_by(|a, b| canonical_cand_cmp(&a.0, a.1, a.2, &b.0, b.1, b.2));
                        for (prog, cand_cost, eng_name) in cands {
                            if self.record_proven_deterministic(
                                cone,
                                prog,
                                cand_cost,
                                eng_name,
                                engines,
                                &mut best_by_key,
                                &mut proven_pool_by_key,
                                &mut stats,
                            ) {
                                retain_improved_cone(
                                    &mut improved_cones_by_key,
                                    cone,
                                    get_or_init_bank(&mut banks, ci, cone, base_seed),
                                );
                                match eng_name {
                                    "obs_equiv" => stats.obs_equiv_rewrites += 1,
                                    "synth" => stats.synth_rewrites += 1,
                                    "mcts" => stats.mcts_rewrites += 1,
                                    "stoke_pt" => stats.stoke_rewrites += 1,
                                    _ => {}
                                }
                            }
                        }
                    }

                    // Stage 3d: Hardware-in-the-Loop Apple Silicon `MAP_JIT` Cycle-Counter Oracle ranking.
                    // Races `[cone.orig, ...up to K=6 diverse proven variants]` head-to-head on real `cntvct_el0`
                    // cycles for all multi-variant cones AND top-128 inner-loop cones (skipping cold depth-0 singles).
                    if self.cfg.enable_oracle
                        && !check_stop(&mut stats)
                        && let Some(pool_cands) = proven_pool_by_key.get(&cone.key)
                        && !pool_cands.is_empty()
                        && (pool_cands.len() >= 2 || (cone.max_loop_depth >= 1 && ci < 128))
                        && oracle_ranked_len.get(&cone.key).copied().unwrap_or(0) < pool_cands.len()
                    {
                        oracle_ranked_len.insert(cone.key, pool_cands.len());
                        let mut race: Vec<SuperProg> = Vec::with_capacity(pool_cands.len() + 1);
                        race.push(cone.orig.clone());
                        race.extend(pool_cands.iter().take(6).cloned());
                        stats.oracle_evals += 1;
                        let bank = get_or_init_bank(&mut banks, ci, cone, base_seed);
                        if let Some(win_idx) = engines.rank_with_oracle(&race, bank)
                            && win_idx > 0
                            && let Some(winner) = race.get(win_idx)
                        {
                            let win_cost = cost_model.cost(winner);
                            best_by_key.insert(cone.key, (winner.clone(), win_cost, "oracle"));
                            retain_improved_cone(&mut improved_cones_by_key, cone, bank);
                            engines.store_lemma(cone.key, &cone.orig, winner, "oracle");
                            stats.oracle_wins += 1;
                        }
                    }

                    let after_score =
                        best_by_key.get(&cone.key).map(|(_, c, _)| c.score).unwrap_or(cone.orig_cost.score);
                    let reward = if before_score > 0 && after_score < before_score {
                        wave_new_wins += 1;
                        (before_score - after_score) as f64 / (before_score as f64)
                    } else {
                        0.0
                    };
                    bandit.update(arm, reward);
                }

                if wave_new_wins == 0 {
                    empty_waves_streak += 1;
                } else {
                    empty_waves_streak = 0;
                }

                if last_checkpoint.elapsed() >= checkpoint_every {
                    engines.checkpoint_db();
                    last_checkpoint = Instant::now();
                }

                // Live progress update with real-time Metal GPU throughput between parallel waves!
                self.recompute_cost_totals(&active_cones, &improved_cones_by_key, &best_by_key, &mut stats);
                let (g_disp, g_cands) = engines.gpu_telemetry();
                stats.gpu_dispatches = g_disp;
                stats.gpu_cands_eval = g_cands;
                stats.elapsed_ms = start.elapsed().as_millis() as u64;
                reporter.maybe_report(tier_ops, &stats, false);

                // Wave 120+122+122d: Plateau-aware `-O3` early exit — after 1 empty wave on single-crate `-O3`
                // (`<= 3s`) or >= 2 waves on `rustc`-scale `-O3`, stop burning Metal GPU lock on already-optimal cones!
                let min_waves = if small_crate_o3 { 1 } else { 2 };
                if fast_o3_budget && waves_in_cycle >= min_waves && empty_waves_streak >= 1 {
                    break;
                }
            }

            cycle += 1;
            stats.cycles_completed = cycle;
            let finished_all_tiers = tier_idx + 1 >= tiers.len();
            if !finished_all_tiers {
                tier_idx += 1;
            }
            self.recompute_cost_totals(&active_cones, &improved_cones_by_key, &best_by_key, &mut stats);
            let (g_disp, g_cands) = engines.gpu_telemetry();
            stats.gpu_dispatches = g_disp;
            stats.gpu_cands_eval = g_cands;
            stats.elapsed_ms = start.elapsed().as_millis() as u64;
            reporter.maybe_report(tier_ops, &stats, false);
            // Wave 120+122: On fast `-O3` (`<= 12s`, `cycles: None`), exit cleanly once every window tier has
            // completed Stage 1 + its focused hot-loop GPU STOKE sweep (`-O4` >= 15s / `Infinite` untouched!).
            if fast_o3_budget
                && (finished_all_tiers || (cycle >= 2 && best_by_key.len() == best_len_before_cycle))
            {
                break;
            }

            if self.cfg.budget.is_expired(start) {
                break;
            }
        }

        engines.checkpoint_db();
        self.recompute_cost_totals(&active_cones, &improved_cones_by_key, &best_by_key, &mut stats);
        let patches = self.materialize_patches_all_tiers(&improved_cones_by_key, &best_by_key);

        let (g_disp, g_cands) = engines.gpu_telemetry();
        stats.gpu_dispatches = g_disp;
        stats.gpu_cands_eval = g_cands;
        stats.sites_patched = patches.len();
        stats.elapsed_ms = start.elapsed().as_millis() as u64;
        reporter.maybe_report(stats.max_window_reached, &stats, true);
        (patches, stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_proven_deterministic(
        &self,
        cone: &HotCone,
        cleaned: SuperProg,
        cand_cost: AppleCost,
        engine_name: &'static str,
        engines: &mut ConcretePortfolioEngines,
        best_by_key: &mut HashMap<u64, (SuperProg, AppleCost, &'static str)>,
        proven_pool_by_key: &mut HashMap<u64, Vec<SuperProg>>,
        stats: &mut PortfolioStats,
    ) -> bool {
        let pool = proven_pool_by_key.entry(cone.key).or_default();
        if pool.len() < 6 && !pool.contains(&cleaned) {
            pool.push(cleaned.clone());
        }
        let is_new_best = match best_by_key.get(&cone.key) {
            None => cand_cost.is_strictly_better_than(cone.orig_cost),
            Some((cur_prog, cur_cost, cur_eng)) => {
                canonical_cand_cmp(&cleaned, cand_cost, engine_name, cur_prog, *cur_cost, cur_eng)
                    == std::cmp::Ordering::Less
            }
        };
        if !is_new_best {
            return false;
        }
        best_by_key.insert(cone.key, (cleaned.clone(), cand_cost, engine_name));
        engines.mark_verified_in_process(&cone.orig, &cleaned);
        engines.inject_learned_lemma(&cone.orig, &cleaned);
        engines.store_lemma(cone.key, &cone.orig, &cleaned, engine_name);
        stats.lemmas_learned += 1;
        true
    }

    /// Materializes SSA cone patches across ALL adaptive window tiers (`4 -> 8 -> 12 -> 16 -> 24`),
    /// guaranteeing widening to a larger tier NEVER drops an already-proven smaller-tier rewrite!
    /// Deduplicates per `(fn_id, block_id, root_inst_idx)` keeping the highest net cost reduction.
    fn materialize_patches_all_tiers(
        &self,
        improved_cones: &HashMap<u64, (HotCone, VecBank)>,
        best_by_key: &HashMap<u64, (SuperProg, AppleCost, &'static str)>,
    ) -> Vec<SsaConePatch> {
        let mut keys: Vec<u64> = improved_cones.keys().copied().collect();
        keys.sort_unstable();

        // Key: `(fn_id, block_id, root_inst_idx)` -> best patch for that root across all tiers.
        let mut best_by_root: FxMap<(u32, u32, usize), SsaConePatch> = FxMap::default();
        for key in keys {
            let Some((cone, bank)) = improved_cones.get(&key) else {
                continue;
            };
            let Some((best_prog, best_cost, engine_name)) = best_by_key.get(&key) else {
                continue;
            };
            if !best_cost.is_strictly_better_than(cone.orig_cost) {
                continue;
            }
            // Lowering is 100% alpha-invariant in `site.live_ins`: verify lowered SSA nodes ONCE per
            // unique canonical cone (first site) instead of repeating 64-vec HashMap evals on 100k+ sites!
            let mut cone_verified = false;
            for site in &cone.sites {
                let mut next_val = site.live_ins.iter().map(|v| v.0).max().map_or(0, |m| m.saturating_add(1));
                let Some((nodes, out_val)) = lower_prog_to_ssa_nodes(best_prog, &site.live_ins, &mut next_val) else {
                    break;
                };
                if !cone_verified {
                    if !verify_lowered_ssa_nodes(&nodes, &site.live_ins, out_val, bank) {
                        break;
                    }
                    cone_verified = true;
                }
                let cand_patch = SsaConePatch {
                    site: site.clone(),
                    orig: cone.orig.clone(),
                    replacement: best_prog.clone(),
                    nodes,
                    out_val,
                    cost_before: cone.orig_cost,
                    cost_after: *best_cost,
                    discovered_by: engine_name,
                };
                let rkey = (site.func_id, site.block_id, site.root_inst_idx);
                let replace = match best_by_root.get(&rkey) {
                    None => true,
                    Some(prev) => {
                        let new_gain = cand_patch.cost_before.score.saturating_sub(cand_patch.cost_after.score);
                        let old_gain = prev.cost_before.score.saturating_sub(prev.cost_after.score);
                        new_gain > old_gain
                            || (new_gain == old_gain
                                && (cand_patch.cost_after.score < prev.cost_after.score
                                    || (cand_patch.cost_after.score == prev.cost_after.score
                                        && cand_patch.site.covered_insts.len() > prev.site.covered_insts.len())))
                    }
                };
                if replace {
                    best_by_root.insert(rkey, cand_patch);
                }
            }
        }
        let mut patches: Vec<SsaConePatch> = best_by_root.into_values().collect();
        patches.sort_by_key(|p| (p.site.func_id, p.site.block_id, p.site.root_inst_idx));
        patches
    }

    #[inline]
    fn slice_budget(&self, start: Instant, cap: Duration) -> Duration {
        match self.cfg.budget.remaining(start) {
            None => cap,
            Some(rem) => rem.min(cap),
        }
    }

    /// Bounded Stage 0 (Lemma DB lookup + SAT) deadline: capped at `<= 10%` of remaining budget (`<= 2s` for `Infinite`).
    #[inline]
    fn stage0_deadline(&self, start: Instant) -> Instant {
        let now = Instant::now();
        match self.cfg.budget.remaining(start) {
            None if self.cfg.cycles.is_some() => now + NO_LIMIT,
            None => now + Duration::from_secs(2),
            Some(rem) => now + (rem / 10).max(Duration::from_millis(5)).min(rem),
        }
    }

    /// Bounded Stage 1 (CPU E-Graph saturation) deadline: strictly capped at `<= 25%` of remaining budget AND
    /// `<= 25%` of total budget across all window tiers (divided across remaining tiers, or `3s/cycle` for `Infinite`),
    /// guaranteeing Metal GPU STOKE-PT + GPU Obs-Equiv + `MAP_JIT` Oracle always launch within seconds even on 100k-fn binaries!
    #[inline]
    fn stage1_deadline(&self, start: Instant, stage1_spent: Duration, remaining_tiers: usize) -> Option<Instant> {
        let now = Instant::now();
        match self.cfg.budget {
            BudgetSpec::Infinite if self.cfg.cycles.is_some() => Some(now + NO_LIMIT),
            BudgetSpec::Infinite => Some(now + Duration::from_secs(3)),
            BudgetSpec::Duration(total) => {
                let rem = total.saturating_sub(start.elapsed());
                if rem.is_zero() {
                    return None;
                }
                let total_s1_cap = if self.cfg.use_gpu && total >= Duration::from_secs(4) {
                    // Wave 103: Allocate `<= 28%` of budget to 16-core Stage-1 E-Graph across the deduplicated
                    // cross-function hot cones (`16,384` cones across `<= 16,384` views), leaving `72%` for
                    // Metal GPU STOKE-PT + Hardware Oracle on the Top-640 highest-aggregate-heat unsolved cones!
                    Duration::from_millis(((total.as_millis() as u64) * 28 / 100).max(1))
                } else {
                    total / 4
                };
                let s1_left = total_s1_cap.saturating_sub(stage1_spent);
                if s1_left.is_zero() {
                    return None;
                }
                let per_tier = s1_left / (remaining_tiers.clamp(1, 3) as u32);
                let mut share = (rem / 4).min(per_tier).min(rem);
                if share.is_zero() {
                    share = s1_left.min(rem);
                }
                Some(now + share)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_and_record<E: PortfolioEngines>(
        &self,
        cone: &HotCone,
        cand: &SuperProg,
        cand_cost: AppleCost,
        engine_name: &'static str,
        bank: &mut VecBank,
        engines: &mut E,
        best_by_key: &mut HashMap<u64, (SuperProg, AppleCost, &'static str)>,
        proven_pool_by_key: &mut HashMap<u64, Vec<SuperProg>>,
        improved_cones: &mut HashMap<u64, (HotCone, VecBank)>,
        stats: &mut PortfolioStats,
    ) -> bool {
        if !cand.is_valid() {
            return false;
        }
        match engines.prove_equiv(&cone.orig, cand, self.cfg.sat_conflict_budget) {
            Ok(true) => {
                stats.sat_proven += 1;
                let cleaned = cand.dce();
                best_by_key.insert(cone.key, (cleaned.clone(), cand_cost, engine_name));
                retain_improved_cone(improved_cones, cone, bank);
                let pool = proven_pool_by_key.entry(cone.key).or_default();
                if pool.len() < 8 && !pool.contains(&cleaned) {
                    pool.push(cleaned.clone());
                }
                // Feed proven discovery straight back into the E-Graph AND persistent Lemma DB!
                engines.inject_learned_lemma(&cone.orig, &cleaned);
                engines.store_lemma(cone.key, &cone.orig, &cleaned, engine_name);
                stats.lemmas_learned += 1;
                true
            }
            Ok(false) => false,
            Err(cex) => {
                stats.sat_counterexamples += 1;
                let exp = eval_prog_cpu(&cone.orig, &cex[..cone.orig.n_inputs as usize]);
                bank.push_counterexample(cex, exp);
                false
            }
        }
    }

    fn recompute_cost_totals(
        &self,
        cones: &[HotCone],
        improved_cones: &HashMap<u64, (HotCone, VecBank)>,
        best_by_key: &HashMap<u64, (SuperProg, AppleCost, &'static str)>,
        stats: &mut PortfolioStats,
    ) {
        let mut before = 0u64;
        let mut after = 0u64;
        let mut improved = 0usize;
        let mut seen_keys: FxSet<u64> = FxSet::default();
        for c in cones {
            seen_keys.insert(c.key);
            let b = c.orig_cost.score as u64;
            let a = best_by_key.get(&c.key).map(|(_, cost, _)| cost.score as u64).unwrap_or(b);
            before = before.saturating_add(b);
            after = after.saturating_add(a);
            if a < b {
                improved += 1;
            }
        }
        for (&key, (c, _)) in improved_cones {
            if seen_keys.contains(&key) {
                continue;
            }
            if let Some((_, cost, _)) = best_by_key.get(&key) {
                let b = c.orig_cost.score as u64;
                let a = cost.score as u64;
                if a < b {
                    before = before.saturating_add(b);
                    after = after.saturating_add(a);
                    improved += 1;
                }
            }
        }
        stats.total_cost_before = before;
        stats.total_cost_after = after;
        stats.cones_improved = improved;
    }
}

#[inline]
fn retain_improved_cone(improved: &mut HashMap<u64, (HotCone, VecBank)>, cone: &HotCone, bank: &VecBank) {
    match improved.get_mut(&cone.key) {
        Some((_, existing_bank)) => {
            if bank.len() > existing_bank.len() {
                *existing_bank = bank.clone();
            }
        }
        None => {
            improved.insert(cone.key, (cone.clone(), bank.clone()));
        }
    }
}

/// Canonical total order over proven candidates `(cost, canonical_hash, engine_name)` guaranteeing
/// 100% deterministic patch selection regardless of parallel CPU thread scheduling order.
#[inline]
fn canonical_cand_cmp(
    a_prog: &SuperProg,
    a_cost: AppleCost,
    a_eng: &str,
    b_prog: &SuperProg,
    b_cost: AppleCost,
    b_eng: &str,
) -> std::cmp::Ordering {
    a_cost
        .score
        .cmp(&b_cost.score)
        .then_with(|| a_cost.crit_lat_x10.cmp(&b_cost.crit_lat_x10))
        .then_with(|| a_cost.code_bytes.cmp(&b_cost.code_bytes))
        .then_with(|| a_cost.reg_pressure.cmp(&b_cost.reg_pressure))
        .then_with(|| a_prog.canonical_hash().cmp(&b_prog.canonical_hash()))
        .then_with(|| a_eng.cmp(b_eng))
}

// ---------------------------------------------------------------------------
// 5. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_sample_fn() -> SsaFnView {
        // Hot loop block computing `((x + 0) ^ (x & !y)) + (z << 2)` (6 scalar I64 ops)
        // plus a NEON V128 block computing `VecBsl(mask, VecAnd(a, VecNot(b)), c)`.
        SsaFnView {
            func_id: 7,
            is_cold: false,
            call_heat: 0,
            val_tys: vec![
                SsaTy::I64,  // 0: x
                SsaTy::I64,  // 1: y
                SsaTy::I64,  // 2: z
                SsaTy::I64,  // 3: t0 = x + 0
                SsaTy::I64,  // 4: ny = !y
                SsaTy::I64,  // 5: bic = x & ny
                SsaTy::I64,  // 6: xr = t0 ^ bic
                SsaTy::I64,  // 7: sh = z << 2
                SsaTy::I64,  // 8: out = xr + sh
                SsaTy::V128, // 9: va
                SsaTy::V128, // 10: vb
                SsaTy::V128, // 11: vc
                SsaTy::V128, // 12: vm
                SsaTy::V128, // 13: vnb = !vb
                SsaTy::V128, // 14: vbic = va & vnb
                SsaTy::V128, // 15: vout = bsl(vm, vbic, vc)
            ],
            blocks: vec![
                SsaBlockView {
                    block_id: 1,
                    loop_depth: 2,
                    insts: vec![
                        SsaNode::IntBinImm { dst: SsaVal(3), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), imm: 0 },
                        SsaNode::IntUn { dst: SsaVal(4), ty: SsaTy::I64, op: SsaUnOp::Not, src: SsaVal(1) },
                        SsaNode::IntBin { dst: SsaVal(5), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(0), rhs: SsaVal(4) },
                        SsaNode::IntBin { dst: SsaVal(6), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(3), rhs: SsaVal(5) },
                        SsaNode::IntBinImm { dst: SsaVal(7), ty: SsaTy::I64, op: SsaBinOp::Shl, lhs: SsaVal(2), imm: 2 },
                        SsaNode::IntBin { dst: SsaVal(8), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(6), rhs: SsaVal(7) },
                    ],
                    term_uses: vec![SsaVal(8)],
                },
                SsaBlockView {
                    block_id: 2,
                    loop_depth: 1,
                    insts: vec![
                        SsaNode::VecUn { dst: SsaVal(13), elem: SsaVecElem::I64, op: SsaVecUnOp::Not, src: SsaVal(10) },
                        SsaNode::VecBin { dst: SsaVal(14), elem: SsaVecElem::I64, op: SsaVecBinOp::And, lhs: SsaVal(9), rhs: SsaVal(13) },
                        SsaNode::VecBsl { dst: SsaVal(15), mask: SsaVal(12), tval: SsaVal(14), fval: SsaVal(11) },
                    ],
                    term_uses: vec![SsaVal(15)],
                },
            ],
        }
    }

    #[test]
    fn extracts_prioritizes_hot_scalar_and_neon_cones_and_roundtrips_lowered_ssa() {
        let f = make_sample_fn();
        let cones = extract_hot_cones(&[f], 12, AppleCostModel::SPEED);
        assert_eq!(cones.len(), 2);
        // Wave 104: Loop depth 2 (`16^2 = 256`, `win_mult = 2` for `ShlImm`) comes strictly before loop depth 1 (`16^1 = 16`, `win_mult = 3` for `V128`).
        assert_eq!(cones[0].max_loop_depth, 2);
        assert_eq!(cones[0].total_weight, 256 * structural_win_potential(&cones[0].orig));
        assert_eq!(cones[0].orig.ty, SuperType::I64);
        assert_eq!(cones[1].max_loop_depth, 1);
        // Wave 110: `VecBsl` root gets `crit_mult = 2` (`16 * 2 * win_mult(3) = 96`).
        assert_eq!(cones[1].total_weight, 16 * 2 * structural_win_potential(&cones[1].orig));
        assert_eq!(cones[1].orig.ty, SuperType::V128);

        // Verify roundtrip lowering of ARM64-fused `SuperProg` (using `Bic`, `AddLsl`, `Ctz`, `Ubfx`, `Bfi`, `VecBic`, `VecEor3`).
        // Respect canonicalized input slot permutation of `(SsaVal(0)=x, SsaVal(1)=y, SsaVal(2)=z)`.
        let slot_of = |v: SsaVal| -> u8 {
            cones[0].sites[0].live_ins.iter().position(|&li| li == v).unwrap() as u8
        };
        let (rx, ry, rz) = (slot_of(SsaVal(0)), slot_of(SsaVal(1)), slot_of(SsaVal(2)));
        let scalar_fused = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::binary(SuperOp::Bic, rx, ry),          // r3 = x & !y
                SuperInst::binary(SuperOp::Xor, rx, 3),           // r4 = x ^ (x & !y) == x & y
                SuperInst::shifted(SuperOp::AddLsl, 4, rz, 2),    // r5 = r4 + (z << 2)
            ],
            5,
        );
        let bank = VecBank::generate_for(&cones[0].orig, 64, 42);
        assert!(matches_bank(&scalar_fused, &bank));
        let mut nv = 100;
        let (nodes, out_v) = lower_prog_to_ssa_nodes(&scalar_fused, &cones[0].sites[0].live_ins, &mut nv).unwrap();
        assert!(verify_lowered_ssa_nodes(&nodes, &cones[0].sites[0].live_ins, out_v, &bank));

        // Verify NEON `VecBic` + `VecBit` + `VecEor3` lowering against `eval_prog_cpu`.
        let neon_prog = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::binary(SuperOp::VecBic, 0, 1),
                SuperInst::ternary(SuperOp::VecEor3, 3, 1, 2),
                SuperInst::ternary(SuperOp::VecBit, 0, 4, 2),
            ],
            5,
        );
        let nbank = VecBank::generate_for(&neon_prog, 64, 99);
        let live_ins = [SsaVal(0), SsaVal(1), SsaVal(2)];
        let mut nnv = 10;
        let (nnodes, nout) = lower_prog_to_ssa_nodes(&neon_prog, &live_ins, &mut nnv).unwrap();
        assert!(verify_lowered_ssa_nodes(&nnodes, &live_ins, nout, &nbank));
    }

    #[test]
    fn parses_human_budgets_and_schedules_ucb1_bandit_and_portfolio_end_to_end() {
        assert_eq!(parse_budget_spec("500").unwrap(), BudgetSpec::Duration(Duration::from_millis(500)));
        assert_eq!(parse_budget_spec("250ms").unwrap(), BudgetSpec::Duration(Duration::from_millis(250)));
        assert_eq!(parse_budget_spec("30s").unwrap(), BudgetSpec::Duration(Duration::from_secs(30)));
        assert_eq!(parse_budget_spec("10m").unwrap(), BudgetSpec::Duration(Duration::from_secs(600)));
        assert_eq!(parse_budget_spec("6h").unwrap(), BudgetSpec::Duration(Duration::from_secs(21_600)));
        assert_eq!(parse_budget_spec("inf").unwrap(), BudgetSpec::Infinite);
        assert!(parse_budget_spec("bogus").is_err());

        // Mock engines proving `x ^ (x & !y) + (z << 2)` -> `And(x, y) + (z << 2)` + rejecting a bad candidate via CEGIS!
        struct MockEngines {
            lemmas_injected: usize,
            checkpoints: usize,
            rejected_once: bool,
        }
        impl PortfolioEngines for MockEngines {
            fn run_egraph(&mut self, prog: &SuperProg, _cm: AppleCostModel, _b: Duration) -> Option<SuperProg> {
                if prog.ty == SuperType::I64 && prog.n_inputs == 3 {
                    // Find which canonical input feeds `ShlImm(_, 2)` (`z`); the other two are `(x, y)`.
                    let rz = prog
                        .insts
                        .iter()
                        .find(|i| i.op == SuperOp::ShlImm && i.imm == 2)
                        .map(|i| i.a)
                        .unwrap_or(2);
                    let others: Vec<u8> = (0..3u8).filter(|&r| r != rz).collect();
                    Some(SuperProg::new(
                        SuperType::I64,
                        3,
                        vec![
                            SuperInst::binary(SuperOp::And, others[0], others[1]),
                            SuperInst::shifted(SuperOp::AddLsl, 3, rz, 2),
                        ],
                        4,
                    ))
                } else {
                    None
                }
            }
            fn run_mcts(&mut self, prog: &SuperProg, _bank: &VecBank, _b: Duration, _seed: u64) -> Vec<SuperProg> {
                if !self.rejected_once && prog.ty == SuperType::V128 {
                    self.rejected_once = true;
                    // Return a slightly cheaper `VecBic` + `VecBsl` candidate.
                    return vec![SuperProg::new(
                        SuperType::V128,
                        4,
                        vec![
                            SuperInst::binary(SuperOp::VecBic, 0, 1),
                            SuperInst::ternary(SuperOp::VecBsl, 2, 4, 3),
                        ],
                        5,
                    )];
                }
                Vec::new()
            }
            fn prove_equiv(
                &mut self,
                orig: &SuperProg,
                cand: &SuperProg,
                _budget: u32,
            ) -> Result<bool, [Val128; MAX_SUPER_INPUTS]> {
                let bank = VecBank::generate_for(orig, 64, 777);
                if matches_bank(cand, &bank) {
                    Ok(true)
                } else {
                    Err(bank.inputs[0])
                }
            }
            fn inject_learned_lemma(&mut self, _orig: &SuperProg, _best: &SuperProg) {
                self.lemmas_injected += 1;
            }
            fn checkpoint_db(&mut self) {
                self.checkpoints += 1;
            }
        }

        let f = make_sample_fn();
        let stop = AtomicBool::new(false);
        let cfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(60),
            window_tiers: vec![4, 8, 12],
            ..PortfolioCfg::default()
        };
        let mut eng = MockEngines { lemmas_injected: 0, checkpoints: 0, rejected_once: false };
        let (patches, stats) = PortfolioRunner::new(cfg).run(&[f], &mut eng, Some(&stop));
        assert!(!patches.is_empty(), "expected at least the scalar hot cone to be patched");
        assert!(stats.sat_proven >= 1);
        assert!(stats.lemmas_learned >= 1);
        assert!(eng.lemmas_injected >= 1);
        assert!(eng.checkpoints >= 1);
        assert!(stats.total_cost_after < stats.total_cost_before);
        assert!(!stats.stopped_by_sigint);

        // Verify SIGINT graceful stop exits immediately without crashing.
        stop.store(true, Ordering::Relaxed);
        let (_p2, st2) = PortfolioRunner::new(PortfolioCfg { budget: BudgetSpec::Infinite, ..PortfolioCfg::default() })
            .run(&[make_sample_fn()], &mut eng, Some(&stop));
        assert!(st2.stopped_by_sigint);
    }

    #[test]
    fn lowers_all_arm64_and_neon_superops_bit_exact_and_guards_unsafe_div() {
        let live_ins = [SsaVal(0), SsaVal(1), SsaVal(2)];
        // Test every compound scalar ARM64 op lowering against `eval_prog_cpu` across 64 adversarial vectors!
        let scalar_progs = vec![
            SuperProg::new(SuperType::I64, 3, vec![SuperInst::ternary(SuperOp::MAdd, 0, 1, 2)], 3),
            SuperProg::new(SuperType::I64, 3, vec![SuperInst::ternary(SuperOp::MSub, 0, 1, 2)], 3),
            SuperProg::new(SuperType::I64, 1, vec![SuperInst::unary(SuperOp::Abs, 0)], 1),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::Bic, 0, 1)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::Orn, 0, 1)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::Eon, 0, 1)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::extr(0, 1, 13)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::shifted(SuperOp::SubLsr, 0, 1, 5)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::shifted(SuperOp::XorAsr, 0, 1, 7)], 2),
            SuperProg::new(SuperType::I64, 1, vec![SuperInst::unary(SuperOp::Ctz, 0)], 1),
            SuperProg::new(SuperType::I64, 1, vec![SuperInst::bitfield(SuperOp::Ubfx, 0, 5, 11)], 1),
            SuperProg::new(SuperType::I64, 1, vec![SuperInst::bitfield(SuperOp::Sbfx, 0, 3, 9)], 1),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::bfi(0, 1, 4, 12)], 2),
            SuperProg::new(SuperType::I64, 3, vec![SuperInst::ternary(SuperOp::CSInc, 0, 1, 2)], 3),
            SuperProg::new(SuperType::I64, 3, vec![SuperInst::ternary(SuperOp::CSInv, 0, 1, 2)], 3),
            SuperProg::new(SuperType::I64, 3, vec![SuperInst::ternary(SuperOp::CSNeg, 0, 1, 2)], 3),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::MinS, 0, 1)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::MaxS, 0, 1)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::MinU, 0, 1)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::MaxU, 0, 1)], 2),
            SuperProg::new(SuperType::I64, 1, vec![SuperInst::reg_imm(SuperOp::SExt, 0, 16)], 1),
            SuperProg::new(SuperType::I64, 1, vec![SuperInst::reg_imm(SuperOp::ZExt, 0, 16)], 1),
            SuperProg::new(SuperType::I64, 1, vec![SuperInst::unary(SuperOp::ICmpEq0, 0)], 1),
            SuperProg::new(SuperType::I64, 1, vec![SuperInst::unary(SuperOp::ICmpSGe0, 0)], 1),
        ];
        for (i, p) in scalar_progs.iter().enumerate() {
            let bank = VecBank::generate_for(p, 64, 1000 + i as u64);
            let mut nv = 20;
            let (nodes, out_v) = lower_prog_to_ssa_nodes(p, &live_ins, &mut nv).expect("scalar op must lower");
            assert!(verify_lowered_ssa_nodes(&nodes, &live_ins, out_v, &bank), "mismatch on scalar_progs[{i}] = {p:?}");
        }

        // Test NEON ops (`VecAbs2D`, `VecSMin4S`, `VecSMax4S`, `VecCmGt2D`, `VecBit`, `VecBif`, `VecSShr4S`, `VecEor3`).
        let neon_progs = vec![
            SuperProg::new(SuperType::V128, 1, vec![SuperInst::unary(SuperOp::VecAbs2D, 0)], 1),
            SuperProg::new(SuperType::V128, 2, vec![SuperInst::binary(SuperOp::VecSMin4S, 0, 1)], 2),
            SuperProg::new(SuperType::V128, 2, vec![SuperInst::binary(SuperOp::VecSMax4S, 0, 1)], 2),
            SuperProg::new(SuperType::V128, 2, vec![SuperInst::binary(SuperOp::VecCmGt2D, 0, 1)], 2),
            SuperProg::new(SuperType::V128, 3, vec![SuperInst::ternary(SuperOp::VecBif, 0, 1, 2)], 3),
            SuperProg::new(SuperType::V128, 1, vec![SuperInst::reg_imm(SuperOp::VecSShr4S, 0, 7)], 1),
        ];
        for (i, p) in neon_progs.iter().enumerate() {
            let bank = VecBank::generate_for(p, 64, 2000 + i as u64);
            let mut nv = 20;
            let (nodes, out_v) = lower_prog_to_ssa_nodes(p, &live_ins, &mut nv).expect("neon op must lower");
            assert!(verify_lowered_ssa_nodes(&nodes, &live_ins, out_v, &bank), "mismatch on neon_progs[{i}] = {p:?}");
        }

        // Verify unsafe unknown-divisor `UDiv` is NOT lifted, and cold functions are skipped.
        let unsafe_fn = SsaFnView {
            func_id: 1,
            is_cold: false,
            call_heat: 0,
            val_tys: vec![SsaTy::I64; 5],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::IntBin { dst: SsaVal(2), ty: SsaTy::I64, op: SsaBinOp::UDiv, lhs: SsaVal(0), rhs: SsaVal(1) },
                    SsaNode::IntBinImm { dst: SsaVal(3), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(2), imm: 1 },
                ],
                term_uses: vec![SsaVal(3)],
            }],
        };
        assert!(extract_hot_cones(&[unsafe_fn], 8, AppleCostModel::SPEED).is_empty());

        // Verify mixed-width `Ty::I8` live-in `Select` (e.g. `overflowing_mul` bool with undefined upper 56 bits
        // on AAPCS64) is NEVER lifted into an `I64` cone (`#1881` soundness regression test).
        let mixed_width_select = SsaFnView {
            func_id: 2,
            is_cold: false,
            call_heat: 0,
            val_tys: vec![
                SsaTy::I8,  // 0: bool live-in from `overflowing_mul` (upper 56 bits undefined!)
                SsaTy::I64, // 1: const 0
                SsaTy::I64, // 2: const 1
                SsaTy::I64, // 3: select(cond: I8, 0, 1) -> I64
            ],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::Const { dst: SsaVal(1), ty: SsaTy::I64, val: 0 },
                    SsaNode::Const { dst: SsaVal(2), ty: SsaTy::I64, val: 1 },
                    SsaNode::Select {
                        dst: SsaVal(3),
                        ty: SsaTy::I64,
                        cond: SsaVal(0),
                        tval: SsaVal(1),
                        fval: SsaVal(2),
                    },
                ],
                term_uses: vec![SsaVal(3)],
            }],
        };
        assert!(
            extract_hot_cones(&[mixed_width_select], 8, AppleCostModel::SPEED).is_empty(),
            "mixed-width I8 live-in must never be lifted into an I64 SuperProg cone"
        );

        let mut cold_fn = make_sample_fn();
        cold_fn.is_cold = true;
        assert!(extract_hot_cones(&[cold_fn], 12, AppleCostModel::SPEED).is_empty());
    }

    #[test]
    fn live_wave65_full_portfolio_proves_and_caches_scalar_and_neon_rewrites() {
        crate::lemma_db::reset_stop_flag();
        let db_path = std::env::temp_dir().join(format!("concorde-w65-portfolio-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);

        let f = make_sample_fn();
        let cfg = PortfolioCfg {
            // (Two cycles, one for each size of window, however long they take.)
            budget: BudgetSpec::Infinite,
            cycles: Some(2),
            cache_path: Some(db_path.clone()),
            enable_oracle: true,
            progress: false,
            window_tiers: vec![8, 12],
            ..PortfolioCfg::default()
        };
        let (patches, stats) = run_portfolio_live(std::slice::from_ref(&f), cfg.clone());
        assert!(!patches.is_empty(), "live Wave 65 portfolio must optimize sample hot cones: {stats:?}");
        assert!(stats.sat_proven >= 1, "every rewrite must be formally SAT-proven: {stats:?}");
        assert!(stats.total_cost_after < stats.total_cost_before);
        assert!(db_path.is_file(), "persistent LemmaDb must be flushed atomically to disk");

        // Second run on the same hot cones must get instant Lemma DB hit(s)!
        let (patches2, stats2) = run_portfolio_live(&[f], cfg);
        assert!(!patches2.is_empty());
        assert!(stats2.lemma_hits >= 1, "expected persistent LemmaDb hit on second run: {stats2:?}");
        // Verify GPU telemetry formatting is present in `format_summary()`.
        let summary = stats.format_summary();
        assert!(summary.contains("gpu="), "summary must include GPU dispatch/throughput telemetry: {summary}");
        assert!(summary.contains("M/s)"), "summary must include M cands/s throughput: {summary}");
        let _ = std::fs::remove_file(&db_path);
    }

    #[test]
    fn wave78_loop_depth_cubed_natural_loop_detection_and_bandit_priority() {
        // 1. Verify Loop-Depth³ weight progression (`1 << (d * 3).min(12)`).
        assert_eq!(loop_weight(0), 1);
        assert_eq!(loop_weight(1), 8);
        assert_eq!(loop_weight(2), 64);
        assert_eq!(loop_weight(3), 512);
        assert_eq!(loop_weight(4), 4096);
        assert_eq!(loop_weight(10), 4096);

        // 2. Verify exact nested natural-loop detection:
        //    0 (entry) -> 1 (outer hdr) -> 2 (inner hdr) -> 3 (inner body) -> {2, 4}
        //    4 (outer latch) -> {1, 5 (exit)}
        let succs = vec![
            vec![1],       // 0: depth 0
            vec![2],       // 1: depth 1
            vec![3],       // 2: depth 2
            vec![2, 4],    // 3: depth 2
            vec![1, 5],    // 4: depth 1
            vec![],        // 5: depth 0
        ];
        assert_eq!(compute_loop_depths(6, &succs), vec![0, 1, 2, 2, 1, 0]);

        // 3. Verify `ConeBandit::new_with_depths` strictly prioritizes inner loop (depth 2, 1 site)
        //    ahead of outer loop (depth 1, 1 site) ahead of boilerplate (depth 0, 50 sites)!
        let weights = [50u64, loop_weight(1), loop_weight(2)];
        let depths = [0u8, 1u8, 2u8];
        let bandit = ConeBandit::new_with_depths(&weights, &depths);
        assert_eq!(bandit.select_batch(3), vec![2, 1, 0]);
    }

    #[test]
    fn wave79_stage1_budget_cap_prevents_cpu_starvation_and_prioritizes_hot_loops() {
        // Build a synthetic large module with 80 distinct cold (`loop_depth = 0`) cones + 1 inner-loop (`loop_depth = 2`)
        // cone. A slow Stage-1 E-graph (8ms/cone = 648ms uncapped!) with a 160ms total budget MUST cap Stage 1 at
        // `<= 25%` (`<= 40ms`), process the `loop_depth = 2` cone FIRST, and leave >= 75% budget for Stage 2/3!
        let mut fns = Vec::new();
        for fid in 0..80u32 {
            let k = (fid as u64) * 2 + 3;
            fns.push(SsaFnView {
                func_id: fid,
                is_cold: false,
                call_heat: 0,
                val_tys: vec![SsaTy::I64; 4],
                blocks: vec![SsaBlockView {
                    block_id: 0,
                    loop_depth: 0,
                    insts: vec![
                        SsaNode::IntBinImm { dst: SsaVal(1), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), imm: k },
                        SsaNode::IntBinImm { dst: SsaVal(2), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(1), imm: k ^ 0x55 },
                    ],
                    term_uses: vec![SsaVal(2)],
                }],
            });
        }
        // Hot inner-loop cone (`loop_depth = 2`) placed LAST in `fns` to verify hotness sorting moves it to index 0!
        fns.push(SsaFnView {
            func_id: 999,
            is_cold: false,
            call_heat: 0,
            val_tys: vec![SsaTy::I64; 4],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 2,
                insts: vec![
                    SsaNode::IntBinImm { dst: SsaVal(1), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), imm: 15 },
                    SsaNode::IntBinImm { dst: SsaVal(2), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(1), imm: !15u64 },
                ],
                term_uses: vec![SsaVal(2)],
            }],
        });

        struct SlowStage1Mock {
            egraph_calls: usize,
            first_egraph_imm: Option<u64>,
            stage23_calls: usize,
        }
        impl PortfolioEngines for SlowStage1Mock {
            fn lookup_lemma(&mut self, _cone: &HotCone) -> Option<SuperProg> {
                None
            }
            fn run_egraph(&mut self, prog: &SuperProg, _cost_model: AppleCostModel, _budget: Duration) -> Option<SuperProg> {
                if self.first_egraph_imm.is_none() {
                    self.first_egraph_imm = prog.insts.first().map(|i| i.imm);
                }
                self.egraph_calls += 1;
                std::thread::sleep(Duration::from_millis(8));
                None
            }
            fn run_obs_equiv(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration) -> Vec<SuperProg> {
                self.stage23_calls += 1;
                Vec::new()
            }
            fn run_mcts(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration, _seed: u64) -> Vec<SuperProg> {
                self.stage23_calls += 1;
                Vec::new()
            }
            fn run_stoke_pt(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration, _seed: u64) -> Vec<SuperProg> {
                self.stage23_calls += 1;
                Vec::new()
            }
            fn run_const_synth(&mut self, _prog: &SuperProg, _bank: &VecBank) -> Vec<SuperProg> {
                self.stage23_calls += 1;
                Vec::new()
            }
            fn prove_equiv(&mut self, _orig: &SuperProg, _cand: &SuperProg, _budget: u32) -> Result<bool, [Val128; MAX_SUPER_INPUTS]> {
                Ok(false)
            }
            fn inject_learned_lemma(&mut self, _orig: &SuperProg, _best: &SuperProg) {}
            fn store_lemma(&mut self, _key: u64, _orig: &SuperProg, _best: &SuperProg, _engine: &'static str) {}
            fn checkpoint_db(&mut self) {}
        }

        let cfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(160),
            window_tiers: vec![8],
            enable_oracle: false,
            progress: false,
            ..PortfolioCfg::default()
        };
        let runner = PortfolioRunner::new(cfg);
        let mut mock = SlowStage1Mock { egraph_calls: 0, first_egraph_imm: None, stage23_calls: 0 };
        let (_patches, _stats) = runner.run(&fns, &mut mock, None);

        assert_eq!(
            mock.first_egraph_imm,
            Some(15),
            "Stage 1 MUST sort by loop_depth³ hotness first and saturate the depth-2 inner loop cone first!"
        );
        assert!(
            mock.egraph_calls <= 10,
            "Stage 1 MUST cap at <= 25% of 160ms budget (~40ms => <= 6-10 calls at 8ms/call), got {}",
            mock.egraph_calls
        );
        assert!(
            mock.stage23_calls >= 16,
            "Stage 2/3 (Obs-Equiv/Synth/MCTS/STOKE) MUST NOT be starved by Stage 1; got {} calls",
            mock.stage23_calls
        );
    }

    #[test]
    fn wave80_cross_cycle_learned_lemma_compounding_reinvokes_egraph() {
        // Simple identity-equivalent cone `(x ^ 0) + 0`: `SuperProg(insts=[], out_reg=0)` matches `bank` 100%!
        let f = SsaFnView {
            func_id: 42,
            is_cold: false,
            call_heat: 0,
            val_tys: vec![SsaTy::I64; 3],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::IntBinImm { dst: SsaVal(1), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(0), imm: 0 },
                    SsaNode::IntBinImm { dst: SsaVal(2), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(1), imm: 0 },
                ],
                term_uses: vec![SsaVal(2)],
            }],
        };
        struct CompoundMock {
            egraph_calls: usize,
            injected: usize,
            stoke_emitted: bool,
        }
        impl PortfolioEngines for CompoundMock {
            fn lookup_lemma(&mut self, _cone: &HotCone) -> Option<SuperProg> {
                None
            }
            fn run_egraph(&mut self, _prog: &SuperProg, _cost_model: AppleCostModel, _budget: Duration) -> Option<SuperProg> {
                self.egraph_calls += 1;
                None
            }
            fn run_obs_equiv(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration) -> Vec<SuperProg> {
                Vec::new()
            }
            fn run_mcts(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration, _seed: u64) -> Vec<SuperProg> {
                Vec::new()
            }
            fn run_stoke_pt(&mut self, prog: &SuperProg, _bank: &VecBank, _budget: Duration, _seed: u64) -> Vec<SuperProg> {
                if !self.stoke_emitted {
                    self.stoke_emitted = true;
                    return vec![SuperProg::new(prog.ty, prog.n_inputs, Vec::new(), 0)];
                }
                Vec::new()
            }
            fn run_const_synth(&mut self, _prog: &SuperProg, _bank: &VecBank) -> Vec<SuperProg> {
                Vec::new()
            }
            fn prove_equiv(&mut self, _orig: &SuperProg, _cand: &SuperProg, _budget: u32) -> Result<bool, [Val128; MAX_SUPER_INPUTS]> {
                Ok(true)
            }
            fn inject_learned_lemma(&mut self, _orig: &SuperProg, _best: &SuperProg) {
                self.injected += 1;
            }
            fn store_lemma(&mut self, _key: u64, _orig: &SuperProg, _best: &SuperProg, _engine: &'static str) {}
            fn checkpoint_db(&mut self) {}
        }

        // Single-tier config so `need_extract` is `false` on cycle 1+, proving cross-cycle compounding fires!
        let cfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(40),
            window_tiers: vec![8],
            enable_oracle: false,
            progress: false,
            ..PortfolioCfg::default()
        };
        let runner = PortfolioRunner::new(cfg);
        let mut mock = CompoundMock { egraph_calls: 0, injected: 0, stoke_emitted: false };
        let (_patches, stats) = runner.run(std::slice::from_ref(&f), &mut mock, None);
        assert!(stats.cycles_completed >= 2, "expected >= 2 cycles: {stats:?}");
        assert_eq!(mock.injected, 1, "Stage 3 STOKE must inject 1 new learned lemma in cycle 0");
        assert!(
            mock.egraph_calls >= 2,
            "cross-cycle compounding MUST re-invoke E-Graph in cycle 1 after Stage 3 learned lemma; calls={}",
            mock.egraph_calls
        );
    }

    #[test]
    fn wave92_multi_tier_retention_never_drops_smaller_tier_proven_patches() {
        // 6-op chain whose 4-op tail is `(v2 ^ 0) + 0 + 0 + 0` (live-in `v2`, identical to `v2`)
        // while the full 6-op cone grows to a DIFFERENT canonical key at Tier 8.
        // Mock engine ONLY improves the Tier-4 (`insts.len() == 4`) cone and returns `None` at Tier 8!
        let f = SsaFnView {
            func_id: 92,
            is_cold: false,
            call_heat: 0,
            val_tys: vec![SsaTy::I64; 7],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::IntBinImm { dst: SsaVal(1), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), imm: 7 },
                    SsaNode::IntBinImm { dst: SsaVal(2), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(1), imm: 3 },
                    SsaNode::IntBinImm { dst: SsaVal(3), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(2), imm: 0 },
                    SsaNode::IntBinImm { dst: SsaVal(4), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(3), imm: 0 },
                    SsaNode::IntBinImm { dst: SsaVal(5), ty: SsaTy::I64, op: SsaBinOp::Or, lhs: SsaVal(4), imm: 0 },
                    SsaNode::IntBinImm { dst: SsaVal(6), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(5), imm: 0 },
                ],
                term_uses: vec![SsaVal(6)],
            }],
        };

        struct Tier4OnlyMock {
            saw_tier8: bool,
        }
        impl PortfolioEngines for Tier4OnlyMock {
            fn lookup_lemma(&mut self, _cone: &HotCone) -> Option<SuperProg> {
                None
            }
            fn run_egraph(&mut self, prog: &SuperProg, _cost_model: AppleCostModel, _budget: Duration) -> Option<SuperProg> {
                if prog.insts.len() == 4 {
                    // Replace the 4-op identity tail with 0-op pass-through of live-in 0 (`v2`).
                    return Some(SuperProg::new(prog.ty, prog.n_inputs, Vec::new(), 0));
                }
                if prog.insts.len() > 4 {
                    self.saw_tier8 = true;
                }
                None
            }
            fn run_obs_equiv(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration) -> Vec<SuperProg> {
                Vec::new()
            }
            fn run_mcts(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration, _seed: u64) -> Vec<SuperProg> {
                Vec::new()
            }
            fn run_stoke_pt(&mut self, _prog: &SuperProg, _bank: &VecBank, _budget: Duration, _seed: u64) -> Vec<SuperProg> {
                Vec::new()
            }
            fn run_const_synth(&mut self, _prog: &SuperProg, _bank: &VecBank) -> Vec<SuperProg> {
                Vec::new()
            }
            fn prove_equiv(&mut self, _orig: &SuperProg, _cand: &SuperProg, _budget: u32) -> Result<bool, [Val128; MAX_SUPER_INPUTS]> {
                Ok(true)
            }
            fn inject_learned_lemma(&mut self, _orig: &SuperProg, _best: &SuperProg) {}
            fn store_lemma(&mut self, _key: u64, _orig: &SuperProg, _best: &SuperProg, _engine: &'static str) {}
            fn checkpoint_db(&mut self) {}
        }

        let cfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(40),
            window_tiers: vec![4, 8],
            enable_oracle: false,
            progress: false,
            ..PortfolioCfg::default()
        };
        let runner = PortfolioRunner::new(cfg);
        let mut mock = Tier4OnlyMock { saw_tier8: false };
        let (patches, stats) = runner.run(std::slice::from_ref(&f), &mut mock, None);
        assert!(mock.saw_tier8 && stats.max_window_reached == 8, "must advance to Tier 8: {stats:?}");
        assert_eq!(
            patches.len(),
            1,
            "widening from Tier 4 to un-improved Tier 8 MUST retain the proven Tier-4 patch! stats={stats:?}"
        );
        assert_eq!(stats.cones_improved, 1);
    }

    #[test]
    fn wave98_hot_call_and_structural_win_potential_rank_select_above_plain_alu() {
        // Two depth-1 functions: fid=1 has plain ALU `(x + y) ^ z` with `call_heat = 0`;
        // fid=2 has branchless `Select(ICmpULt(x, y), x, y)` with `call_heat = 32`!
        let plain_fn = SsaFnView {
            func_id: 1,
            is_cold: false,
            call_heat: 0,
            val_tys: vec![SsaTy::I64; 5],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::IntBin { dst: SsaVal(3), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), rhs: SsaVal(1) },
                    SsaNode::IntBin { dst: SsaVal(4), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(3), rhs: SsaVal(2) },
                ],
                term_uses: vec![SsaVal(4)],
            }],
        };
        let hot_select_fn = SsaFnView {
            func_id: 2,
            is_cold: false,
            call_heat: 32,
            val_tys: vec![SsaTy::I64, SsaTy::I64, SsaTy::I8, SsaTy::I64],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::ICmp { dst: SsaVal(2), ty: SsaTy::I64, op: SsaICmpOp::ULt, lhs: SsaVal(0), rhs: SsaVal(1) },
                    SsaNode::Select { dst: SsaVal(3), ty: SsaTy::I64, cond: SsaVal(2), tval: SsaVal(0), fval: SsaVal(1) },
                ],
                term_uses: vec![SsaVal(3)],
            }],
        };
        let cones = extract_hot_cones(&[plain_fn, hot_select_fn], 8, AppleCostModel::SPEED);
        assert_eq!(cones.len(), 2);
        assert_eq!(cones[0].sites[0].func_id, 2, "hot-called Select+ICmp cone must rank #1 over plain ALU");
        assert!(cones[0].total_weight > cones[1].total_weight * 10);
    }

    #[test]
    fn wave98_icmp_csel_lowering_eliminates_zext_for_2insn_fusion() {
        // `CSel(ICmpULt(x, y), a, b)` MUST lower to `[ICmp, Select]` (2 nodes, zero redundant `ZExt(I8 -> I64)`!)
        let prog = SuperProg::new(
            SuperType::I64,
            4,
            vec![
                SuperInst::binary(SuperOp::ICmpULt, 0, 1),
                SuperInst::ternary(SuperOp::CSel, 4, 2, 3),
            ],
            5,
        );
        let live_ins = vec![SsaVal(0), SsaVal(1), SsaVal(2), SsaVal(3)];
        let mut nv = 10u32;
        let (nodes, out_v) = lower_prog_to_ssa_nodes(&prog, &live_ins, &mut nv).expect("must lower");
        assert_eq!(nodes.len(), 2, "ICmp + CSel must lower without redundant ZExt: {nodes:?}");
        assert!(matches!(nodes[0], SsaNode::ICmp { .. }));
        assert!(matches!(nodes[1], SsaNode::Select { .. }));
        let bank = VecBank::generate_for(&prog, 64, 98_001);
        assert!(verify_lowered_ssa_nodes(&nodes, &live_ins, out_v, &bank));
    }

    #[test]
    fn wave103_structural_cone_canonicalization_merges_isomorphic_cross_fn_dags() {
        // Two functions computing the exact same DAG `((x & 0x80) == 0) && ((y & 0x40) == 0)` with:
        // - reversed SSA instruction ordering,
        // - swapped commutative `And` operands, and
        // - swapped ValueId input slots (`x` vs `y` in different registers!).
        // Structural DAG canonicalization MUST merge both into ONE `HotCone`, sum their cross-function
        // aggregate heat, and produce bit-exact permuted `live_ins` for both sites!
        let fn_a = SsaFnView {
            func_id: 10,
            is_cold: false,
            call_heat: 16,
            val_tys: vec![SsaTy::I64; 8],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::IntBinImm { dst: SsaVal(2), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(0), imm: 0x80 },
                    SsaNode::IntBinImm { dst: SsaVal(3), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(1), imm: 0x40 },
                    SsaNode::IntBin { dst: SsaVal(4), ty: SsaTy::I64, op: SsaBinOp::Or, lhs: SsaVal(2), rhs: SsaVal(3) },
                ],
                term_uses: vec![SsaVal(4)],
            }],
        };
        let fn_b = SsaFnView {
            func_id: 20,
            is_cold: false,
            call_heat: 32,
            val_tys: vec![SsaTy::I64; 10],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::IntBinImm { dst: SsaVal(6), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(4), imm: 0x40 },
                    SsaNode::IntBinImm { dst: SsaVal(7), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(5), imm: 0x80 },
                    SsaNode::IntBin { dst: SsaVal(8), ty: SsaTy::I64, op: SsaBinOp::Or, lhs: SsaVal(7), rhs: SsaVal(6) },
                ],
                term_uses: vec![SsaVal(8)],
            }],
        };
        let cones = extract_hot_cones(&[fn_a, fn_b], 8, AppleCostModel::SPEED);
        assert_eq!(
            cones.len(),
            1,
            "isomorphic cross-fn cones with swapped operands/order MUST merge into 1 HotCone: {cones:?}"
        );
        assert_eq!(cones[0].sites.len(), 2);
        assert_eq!(cones[0].total_weight, cones[0].sites[0].weight + cones[0].sites[1].weight);

        // Verify bit-exact semantic equivalence of `canonicalize_cone_dag` across swapped operands!
        let p_orig = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, 0x80),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0x40),
                SuperInst::binary(SuperOp::Or, 2, 3),
            ],
            4,
        );
        let live_orig = vec![SsaVal(100), SsaVal(200)];
        let (p_canon, live_canon) = canonicalize_cone_dag(&p_orig, &live_orig);
        assert!(p_canon.is_valid());
        assert_eq!(live_canon.len(), 2);
        for &(x, y) in &[(0u64, 0u64), (0x80, 0), (0, 0x40), (0xFF, 0xFF), (0x1234_5678, 0x9ABC_DEF0)] {
            let expected = eval_prog_cpu(&p_orig, &[Val128::from_u64(x), Val128::from_u64(y)]).lo;
            let mapped: Vec<Val128> = live_canon
                .iter()
                .map(|&v| Val128::from_u64(if v == SsaVal(100) { x } else { y }))
                .collect();
            let got = eval_prog_cpu(&p_canon, &mapped).lo;
            assert_eq!(got, expected, "canonicalized cone + permuted live_ins must be bit-exact!");
        }
    }

    #[test]
    fn wave104_hot_loop_priority_ranks_inner_loop_callee_above_cold_fanout() {
        // 100 depth-0 uncalled boilerplate copies (`100 * 1 = 100`) MUST rank strictly BELOW a single
        // depth-2 inner-loop hot callee (`call_heat = 64` -> `256 * 65 = 16,640+`)!
        let mut views: Vec<SsaFnView> = (0..100u32)
            .map(|fid| SsaFnView {
                func_id: fid,
                is_cold: false,
                call_heat: 0,
                val_tys: vec![SsaTy::I64; 5],
                blocks: vec![SsaBlockView {
                    block_id: 0,
                    loop_depth: 0,
                    insts: vec![
                        SsaNode::IntBin { dst: SsaVal(2), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), rhs: SsaVal(1) },
                        SsaNode::IntBin { dst: SsaVal(3), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(2), rhs: SsaVal(1) },
                    ],
                    term_uses: vec![SsaVal(3)],
                }],
            })
            .collect();
        views.push(SsaFnView {
            func_id: 999,
            is_cold: false,
            call_heat: 64,
            val_tys: vec![SsaTy::I64; 5],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 2,
                insts: vec![
                    SsaNode::IntBinImm { dst: SsaVal(2), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(0), imm: 0xFF },
                    SsaNode::IntBinImm { dst: SsaVal(3), ty: SsaTy::I64, op: SsaBinOp::LShr, lhs: SsaVal(2), imm: 4 },
                ],
                term_uses: vec![SsaVal(3)],
            }],
        });
        let cones = extract_hot_cones(&views, 8, AppleCostModel::SPEED);
        assert_eq!(cones.len(), 2);
        assert_eq!(cones[0].sites[0].func_id, 999, "hot inner-loop callee must rank #1 ahead of 100 depth-0 sites");
        assert!(cones[0].total_weight > cones[1].total_weight * 50);
    }

    #[test]
    fn wave108_live_exotic_isa_single_and_multiroot_dag_coextraction() {
        // 1. Single-root `try_exotic_coextract` on ARM64: 3-input NEON XOR `(a ^ b) ^ c -> VecEor3(a, b, c)`!
        let eor3_orig = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::binary(SuperOp::VecXor, 0, 1),
                SuperInst::binary(SuperOp::VecXor, 3, 2),
            ],
            4,
        );
        let (ex_opt, ex_cost) = try_exotic_coextract(&eor3_orig, AppleCostModel::SPEED, 4_000)
            .expect("try_exotic_coextract must synthesize 1-op VecEor3 on Apple Silicon");
        assert_eq!(ex_opt.insts.len(), 1, "expected 1-op VecEor3: {:?}", ex_opt.insts);
        assert_eq!(ex_opt.insts[0].op, SuperOp::VecEor3);
        assert!(ex_cost.is_strictly_better_than(AppleCostModel::SPEED.cost(&eor3_orig)));
        assert_eq!(prove_super_equiv_tiered(&eor3_orig, &ex_opt, 4_000), SuperProveResult::Proven);

        //    x86_64 Rosetta 2 MUST NOT emit ARM64-only `VecEor3`!
        assert!(
            try_exotic_coextract(&eor3_orig, AppleCostModel::X64_SPEED, 4_000).is_none(),
            "Rosetta 2 x86_64 must never emit ARM64-only VecEor3"
        );

        // 2. Multi-root shared-DAG `try_exotic_dag_coextract_pair` (`exotic_isa::try_superopt_exotic_dag`):
        //    Pair sharing inputs `(a, b, c)`: `out0 = (a ^ b) ^ c`, `out1 = (a ^ b) ^ c ^ a` (or `(a & !b)` + `(a << 8) | (b >> 56)`)!
        let funnel_a = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 48),
                SuperInst::reg_imm(SuperOp::LShrImm, 1, 16),
                SuperInst::binary(SuperOp::Or, 2, 3),
            ],
            4,
        );
        let bic_b = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::unary(SuperOp::Not, 1),
                SuperInst::binary(SuperOp::And, 0, 2),
            ],
            3,
        );
        let (opt_a, opt_b) = try_exotic_dag_coextract_pair(&funnel_a, &bic_b, AppleCostModel::SPEED, 4_000)
            .expect("try_exotic_dag_coextract_pair must jointly optimize (funnel_shift, bit_clear) on ARM64");
        assert_eq!(opt_a.insts.len(), 1, "funnel shift must collapse to 1-op Extr: {:?}", opt_a.insts);
        assert_eq!(opt_a.insts[0].op, SuperOp::Extr);
        assert_eq!(opt_b.insts.len(), 1, "bit-clear must collapse to 1-op Bic: {:?}", opt_b.insts);
        assert_eq!(opt_b.insts[0].op, SuperOp::Bic);
        assert_eq!(prove_super_equiv_tiered(&funnel_a, &opt_a, 4_000), SuperProveResult::Proven);
        assert_eq!(prove_super_equiv_tiered(&bic_b, &opt_b, 4_000), SuperProveResult::Proven);
    }

    #[test]
    fn wave109_exotic_ops_popcnt_bswap_veccnt_sats_roundtrip_lower_and_verify() {
        for (label, prog) in [
            ("popcnt_i64", SuperProg::new(SuperType::I64, 1, vec![SuperInst::unary(SuperOp::Popcnt, 0)], 1)),
            ("rev64_i64", SuperProg::new(SuperType::I64, 1, vec![SuperInst::unary(SuperOp::Rev64, 0)], 1)),
            ("rev32_i32", SuperProg::new(SuperType::I32, 1, vec![SuperInst::unary(SuperOp::Rev32, 0)], 1)),
            ("rev16_i16", SuperProg::new(SuperType::I16, 1, vec![SuperInst::unary(SuperOp::Rev16, 0)], 1)),
            ("sat_add_s_i64", SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::SatAddS, 0, 1)], 2)),
            ("sat_sub_s_i64", SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::SatSubS, 0, 1)], 2)),
            ("sat_add_s_i8", SuperProg::new(SuperType::I8, 2, vec![SuperInst::binary(SuperOp::SatAddS, 0, 1)], 2)),
            ("sat_sub_s_i8", SuperProg::new(SuperType::I8, 2, vec![SuperInst::binary(SuperOp::SatSubS, 0, 1)], 2)),
            ("vec_cnt_v128", SuperProg::new(SuperType::V128, 1, vec![SuperInst::unary(SuperOp::VecCnt, 0)], 1)),
        ] {
            let live_ins: Vec<SsaVal> = (0..prog.n_inputs as u32).map(SsaVal).collect();
            let mut next_val = 100u32;
            let (nodes, out_val) = lower_prog_to_ssa_nodes(&prog, &live_ins, &mut next_val)
                .unwrap_or_else(|| panic!("wave109 must lower {label} to SsaNode"));
            let bank = VecBank::generate_for(&prog, 64, 0x1090_0001);
            assert!(
                verify_lowered_ssa_nodes(&nodes, &live_ins, out_val, &bank),
                "lowered {label} must match SuperProg bit-for-bit across all 64 adversarial vectors"
            );
        }
    }

    #[test]
    fn wave110_grow_cone_stops_at_narrow_zext_sext_boundary_and_boosts_vecbsl() {
        // Real `rustc` byte-lexer / u32-index pattern: `v1 = ZExt(I8 -> I64, param_u8); v2 = (v1 | y) - (v1 & y)`.
        // Previously `grow_cone` pulled `ZExt(I8 -> I64)` into `selected`, saw `param_u8` had `I8 != I64`, and
        // aborted the ENTIRE cone with `None`! Wave 110 stops cleanly at `v1` (`I64` live-in) and extracts the cone!
        let f = SsaFnView {
            func_id: 110,
            is_cold: false,
            call_heat: 8,
            val_tys: vec![
                SsaTy::I8,  // 0: narrow live-in u8 param
                SsaTy::I64, // 1: y (I64)
                SsaTy::I64, // 2: v1 = ZExt(I8->I64, v0)
                SsaTy::I64, // 3: o = v1 | y
                SsaTy::I64, // 4: a = v1 & y
                SsaTy::I64, // 5: r = o - a  (== v1 ^ y!)
            ],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::ZExt { dst: SsaVal(2), dst_ty: SsaTy::I64, src_ty: SsaTy::I8, src: SsaVal(0) },
                    SsaNode::IntBin { dst: SsaVal(3), ty: SsaTy::I64, op: SsaBinOp::Or, lhs: SsaVal(2), rhs: SsaVal(1) },
                    SsaNode::IntBin { dst: SsaVal(4), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(2), rhs: SsaVal(1) },
                    SsaNode::IntBin { dst: SsaVal(5), ty: SsaTy::I64, op: SsaBinOp::Sub, lhs: SsaVal(3), rhs: SsaVal(4) },
                ],
                term_uses: vec![SsaVal(5)],
            }],
        };
        let cones = extract_hot_cones(&[f], 8, AppleCostModel::SPEED);
        assert_eq!(cones.len(), 1, "must extract I64 cone above narrow ZExt(I8->I64) boundary: {cones:?}");
        assert_eq!(cones[0].orig.ty, SuperType::I64);
        assert_eq!(cones[0].sites[0].live_ins, vec![SsaVal(2), SsaVal(1)]);
        assert_eq!(cones[0].orig.insts.len(), 3);
    }

    #[test]
    fn wave111_rev64_full_width_bswap_lowers_and_verifies_on_i16_i32_i64() {
        // Wave 111: `isa.rs` defines `SuperOp::Rev64` as full-width byte swap on `I16|I32|I64` (matching
        // `exotic_isa::ExoticProg::to_super_prog` so `@isa-alien`'s `u16`/`u32`/`u64` endian-swap wins all lower!).
        for (ty, expected_ssa_ty) in [
            (SuperType::I16, SsaTy::I16),
            (SuperType::I32, SsaTy::I32),
            (SuperType::I64, SsaTy::I64),
        ] {
            let p = SuperProg::new(ty, 1, vec![SuperInst::unary(SuperOp::Rev64, 0)], 1);
            let mut next_val = 10u32;
            let (nodes, out) = lower_prog_to_ssa_nodes(&p, &[SsaVal(0)], &mut next_val)
                .unwrap_or_else(|| panic!("Rev64 must lower on {ty:?}"));
            assert!(
                nodes.iter().any(|n| matches!(n, SsaNode::IntUn { ty: t, op: SsaUnOp::Bswap, .. } if *t == expected_ssa_ty)),
                "Rev64 on {ty:?} must lower to SsaUnOp::Bswap({expected_ssa_ty:?}): {nodes:?}"
            );
            let bank = VecBank::generate_for(&p, 64, 0x1110_0001 ^ (ty.bits() as u64));
            assert!(verify_lowered_ssa_nodes(&nodes, &[SsaVal(0)], out, &bank), "Rev64 bank check on {ty:?}");
        }
    }

    #[test]
    fn wave112_live_exotic_sbfx_bfi_xorlsr_ascii_and_size_mode_lower_and_verify() {
        // 1. Packed `Span`/`TyFlags` bitfield insert `(dst & !(0xFFF << 8)) | ((src & 0xFFF) << 8)` -> 1-op `Bfi`
        //    on BOTH ARM64 `SPEED` and `-Os` `SIZE`!
        let bfi_orig = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::AndImm, 0, !(0xFFFu64 << 8)),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFFF),
                SuperInst::reg_imm(SuperOp::ShlImm, 3, 8),
                SuperInst::binary(SuperOp::Or, 2, 4),
            ],
            5,
        );
        for cm in [AppleCostModel::SPEED, AppleCostModel::SIZE] {
            let (opt, _) = try_exotic_coextract(&bfi_orig, cm, 8_000)
                .unwrap_or_else(|| panic!("Bfi cone must fire live through try_exotic_coextract on {cm:?}"));
            assert_eq!(opt.insts.len(), 1, "Bfi must collapse 4->1 op: {:?}", opt.insts);
            assert_eq!(opt.insts[0].op, SuperOp::Bfi);
            let mut next_val = 20u32;
            let (nodes, out) = lower_prog_to_ssa_nodes(&opt, &[SsaVal(0), SsaVal(1)], &mut next_val)
                .expect("Bfi must lower to SsaNode");
            let bank = VecBank::generate_for(&bfi_orig, 64, 0x1120_0001);
            assert!(verify_lowered_ssa_nodes(&nodes, &[SsaVal(0), SsaVal(1)], out, &bank));
        }

        // 2. Sign-extend bit-twiddle `((x >> 4) & 0xFFF) ^ 0x800 - 0x800` -> 1-op `Sbfx(4, 12)`!
        let sbfx_orig = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 4),
                SuperInst::reg_imm(SuperOp::AndImm, 1, 0xFFF),
                SuperInst::reg_imm(SuperOp::XorImm, 2, 0x800),
                SuperInst::reg_imm(SuperOp::SubImm, 3, 0x800),
            ],
            4,
        );
        let (opt_sbfx, _) = try_exotic_coextract(&sbfx_orig, AppleCostModel::SPEED, 8_000)
            .expect("Sbfx cone must fire live through try_exotic_coextract");
        assert_eq!(opt_sbfx.insts.len(), 1, "Sbfx must collapse 4->1 op: {:?}", opt_sbfx.insts);
        assert_eq!(opt_sbfx.insts[0].op, SuperOp::Sbfx);
        let mut next_val = 20u32;
        let (nodes, out) = lower_prog_to_ssa_nodes(&opt_sbfx, &[SsaVal(0)], &mut next_val)
            .expect("Sbfx must lower to SsaNode");
        let bank = VecBank::generate_for(&sbfx_orig, 64, 0x1120_0002);
        assert!(verify_lowered_ssa_nodes(&nodes, &[SsaVal(0)], out, &bank));

        // 3. SplitMix64 `x ^ (x >> 30)` -> 1-op `XorLsr`!
        let xmix_orig = SuperProg::new(
            SuperType::I64,
            1,
            vec![SuperInst::reg_imm(SuperOp::LShrImm, 0, 30), SuperInst::binary(SuperOp::Xor, 0, 1)],
            2,
        );
        let (opt_mix, _) = try_exotic_coextract(&xmix_orig, AppleCostModel::SPEED, 8_000)
            .expect("SplitMix64 XorLsr must fire live through try_exotic_coextract");
        assert_eq!(opt_mix.insts.len(), 1);
        assert_eq!(opt_mix.insts[0].op, SuperOp::XorLsr);
        let mut next_val = 20u32;
        let (nodes, out) = lower_prog_to_ssa_nodes(&opt_mix, &[SsaVal(0)], &mut next_val)
            .expect("XorLsr must lower to SsaNode");
        let bank = VecBank::generate_for(&xmix_orig, 64, 0x1120_0003);
        assert!(verify_lowered_ssa_nodes(&nodes, &[SsaVal(0)], out, &bank));
    }

    #[test]
    fn fuzz2787_narrow_i16_i8_shift_lowering_preserves_mask_for_hardware_32bit_shifts() {
        // `#2787` defense-in-depth: even if any search engine (STOKE/MCTS/LemmaDb) emits `SuperOp::Shl(x, y)` on
        // `I16` or `I8`, `lower_prog_to_ssa_nodes` MUST emit an explicit `AndImm(y, 15)` / `AndImm(y, 7)` mask so
        // 32-bit hardware shifts (`& 31`) match exact `I16`/`I8` semantics for `y = 148`, `149`, `32767`!
        for (ty, expected_mask) in [(SuperType::I16, 15u64), (SuperType::I8, 7u64)] {
            for op in [SuperOp::Shl, SuperOp::LShr, SuperOp::AShr] {
                let p = SuperProg::new(ty, 2, vec![SuperInst::binary(op, 0, 1)], 2);
                let mut next_val = 10u32;
                let (nodes, out) = lower_prog_to_ssa_nodes(&p, &[SsaVal(0), SsaVal(1)], &mut next_val)
                    .expect("narrow shift must lower with explicit mask");
                assert!(
                    nodes.iter().any(|n| matches!(n, SsaNode::IntBinImm { op: SsaBinOp::And, imm, .. } if *imm == expected_mask)),
                    "{ty:?} {op:?} lowering must emit explicit `& {expected_mask}` mask: {nodes:?}"
                );
                let bank = VecBank::generate_for(&p, 64, 0x2787_0001);
                assert!(
                    verify_lowered_ssa_nodes(&nodes, &[SsaVal(0), SsaVal(1)], out, &bank),
                    "{ty:?} {op:?} lowering must pass hardware `& 31` bank verification!"
                );
            }
        }
        // Negative check: an unmasked `SsaNode::IntBin(I16, Shl, x, y)` MUST be caught & rejected by `verify_lowered_ssa_nodes`!
        let p16 = SuperProg::new(SuperType::I16, 2, vec![SuperInst::binary(SuperOp::Shl, 0, 1)], 2);
        let unmasked = vec![SsaNode::IntBin {
            dst: SsaVal(10),
            ty: SsaTy::I16,
            op: SsaBinOp::Shl,
            lhs: SsaVal(0),
            rhs: SsaVal(1),
        }];
        let bank = VecBank::generate_for(&p16, 64, 0x2787_0002);
        assert!(
            !verify_lowered_ssa_nodes(&unmasked, &[SsaVal(0), SsaVal(1)], SsaVal(10), &bank),
            "unmasked I16 shift MUST fail hardware `& 31` verification!"
        );
    }

    #[test]
    fn wave113_exotic_12_ops_compact_sats_narrow_extr_and_wave125_127_live_bridge() {
        // 1. Verify ALL 12 Wave 125–127 `NativeSuperProg` ops lower cleanly and pass bit-exact bank verification:
        let progs_2in = [
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::shifted(SuperOp::OrLsr, 0, 1, 13)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::shifted(SuperOp::AddLsr, 0, 1, 7)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::shifted(SuperOp::SubLsr, 0, 1, 5)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::shifted(SuperOp::XorLsl, 0, 1, 3)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::shifted(SuperOp::XorAsr, 0, 1, 17)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::extr(0, 1, 19)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::SatAddS, 0, 1)], 2),
            SuperProg::new(SuperType::I64, 2, vec![SuperInst::binary(SuperOp::SatSubS, 0, 1)], 2),
        ];
        for (idx, p) in progs_2in.iter().enumerate() {
            let mut next_val = 20u32;
            let (nodes, out) = lower_prog_to_ssa_nodes(p, &[SsaVal(0), SsaVal(1)], &mut next_val)
                .unwrap_or_else(|| panic!("prog #{idx} ({:?}) must lower cleanly", p.insts[0].op));
            if matches!(p.insts[0].op, SuperOp::SatAddS | SuperOp::SatSubS) {
                assert!(
                    nodes.len() <= 9,
                    "Wave 113 compact {:?} must emit <= 9 SSA nodes (got {})",
                    p.insts[0].op,
                    nodes.len()
                );
            }
            let bank = VecBank::generate_for(p, 64, 0x1130_0000 + idx as u64);
            assert!(verify_lowered_ssa_nodes(&nodes, &[SsaVal(0), SsaVal(1)], out, &bank));
        }

        // 2. Verify `CSInc`, `CSInv`, `CSNeg` + `Rbit` + narrow `I16` `Extr(a==b)`/`RorImm` (no unsupported I16 Ror!):
        for op in [SuperOp::CSInc, SuperOp::CSInv, SuperOp::CSNeg] {
            let p = SuperProg::new(SuperType::I64, 3, vec![SuperInst::ternary(op, 0, 1, 2)], 3);
            let mut next_val = 20u32;
            let (nodes, out) = lower_prog_to_ssa_nodes(&p, &[SsaVal(0), SsaVal(1), SsaVal(2)], &mut next_val)
                .unwrap_or_else(|| panic!("{op:?} must lower cleanly"));
            let bank = VecBank::generate_for(&p, 64, 0x1131_0000 + op.as_u8() as u64);
            assert!(verify_lowered_ssa_nodes(&nodes, &[SsaVal(0), SsaVal(1), SsaVal(2)], out, &bank));
        }
        let rbit_p = SuperProg::new(SuperType::I64, 1, vec![SuperInst::unary(SuperOp::Rbit, 0)], 1);
        let mut next_val = 20u32;
        let (rn, ro) = lower_prog_to_ssa_nodes(&rbit_p, &[SsaVal(0)], &mut next_val).expect("Rbit I64 lowers");
        let rbank = VecBank::generate_for(&rbit_p, 64, 0x1132_0001);
        assert!(verify_lowered_ssa_nodes(&rn, &[SsaVal(0)], ro, &rbank));

        let extr16 = SuperProg::new(SuperType::I16, 1, vec![SuperInst::extr(0, 0, 5)], 1);
        let mut next_val = 20u32;
        let (en, eo) = lower_prog_to_ssa_nodes(&extr16, &[SsaVal(0)], &mut next_val).expect("Extr I16 lowers");
        assert!(
            !en.iter().any(|n| matches!(n, SsaNode::IntBinImm { op: SsaBinOp::Ror, .. })),
            "I16 Extr must not emit backend-unsupported SsaBinOp::Ror: {en:?}"
        );
        let ebank = VecBank::generate_for(&extr16, 64, 0x1132_0002);
        assert!(verify_lowered_ssa_nodes(&en, &[SsaVal(0)], eo, &ebank));

        // 3. End-to-end LIVE `try_exotic_coextract` -> `lower_prog_to_ssa_nodes` on Wave 126 ZigZag encode & Wave 127 signum!
        //    ZigZag encode: `if x <s 0 { !(x << 1) } else { x << 1 }` -> 2-op `AShrImm(63) + XorLsl(1)`!
        let zz_orig = SuperProg::new(
            SuperType::I64,
            1,
            vec![
                SuperInst::konst(0),
                SuperInst::binary(SuperOp::ICmpSLt, 0, 1),
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 1),
                SuperInst::unary(SuperOp::Not, 3),
                SuperInst::ternary(SuperOp::CSel, 2, 4, 3),
            ],
            5,
        );
        let (zz_opt, _) = try_exotic_coextract(&zz_orig, AppleCostModel::SPEED, 8_000)
            .expect("Wave 126 ZigZag encode must fire live through try_exotic_coextract");
        assert!(zz_opt.insts.len() <= 2, "ZigZag encode must collapse 5->2 ops: {:?}", zz_opt.insts);
        let mut next_val = 20u32;
        let (zn, zo) = lower_prog_to_ssa_nodes(&zz_opt, &[SsaVal(0)], &mut next_val).expect("ZigZag lowers");
        let zbank = VecBank::generate_for(&zz_orig, 64, 0x1133_0001);
        assert!(verify_lowered_ssa_nodes(&zn, &[SsaVal(0)], zo, &zbank));
    }

    #[test]
    fn wave114_grow_cone_atomic_select_cond_and_cross_block_select_boundary() {
        // 1. Multi-node `clamp(x, lo, hi)` (`2x ICmp + 2x Select`): even at tight `max_ops = 3` (where naive BFS
        //    would pull `s1 = Select` without its `I8` `c1 = ICmp` and abort the ENTIRE cone with `#1881`!),
        //    Wave 114 atomically pairs `Select + cond` so the full 4-op `clamp` cone extracts cleanly!
        let clamp_fn = SsaFnView {
            func_id: 114,
            is_cold: false,
            call_heat: 16,
            val_tys: vec![
                SsaTy::I64, // 0: x
                SsaTy::I64, // 1: lo
                SsaTy::I64, // 2: hi
                SsaTy::I8,  // 3: c1 = x <s lo
                SsaTy::I64, // 4: s1 = Select(c1, lo, x)
                SsaTy::I8,  // 5: c2 = s1 >s hi
                SsaTy::I64, // 6: s2 = Select(c2, hi, s1)
            ],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::ICmp { dst: SsaVal(3), ty: SsaTy::I64, op: SsaICmpOp::SLt, lhs: SsaVal(0), rhs: SsaVal(1) },
                    SsaNode::Select { dst: SsaVal(4), ty: SsaTy::I64, cond: SsaVal(3), tval: SsaVal(1), fval: SsaVal(0) },
                    SsaNode::ICmp { dst: SsaVal(5), ty: SsaTy::I64, op: SsaICmpOp::SGt, lhs: SsaVal(4), rhs: SsaVal(2) },
                    SsaNode::Select { dst: SsaVal(6), ty: SsaTy::I64, cond: SsaVal(5), tval: SsaVal(2), fval: SsaVal(4) },
                ],
                term_uses: vec![SsaVal(6)],
            }],
        };
        let cones = extract_hot_cones(&[clamp_fn], 3, AppleCostModel::SPEED);
        assert!(
            cones.iter().any(|c| c.sites[0].root_inst_idx == 3 && c.orig.insts.len() == 4),
            "atomic Select+cond pairing must extract full 4-op clamp cone: {cones:?}"
        );
        assert_eq!(cones[0].orig.insts.len(), 4);

        // 2. Surrounding cone above a `Select` whose narrow `I8` `cond` is a cross-block live-in:
        //    Wave 114 stops BFS cleanly BEFORE pulling that `Select`, preserving its `I64` output as a valid live-in!
        let cross_sel = SsaFnView {
            func_id: 115,
            is_cold: false,
            call_heat: 8,
            val_tys: vec![
                SsaTy::I8,  // 0: cross-block narrow I8 bool param
                SsaTy::I64, // 1: a
                SsaTy::I64, // 2: b
                SsaTy::I64, // 3: s = Select(v0, a, b)
                SsaTy::I64, // 4: o = s | b
                SsaTy::I64, // 5: n = s & b
                SsaTy::I64, // 6: r = o - n  (== s ^ b!)
            ],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::Select { dst: SsaVal(3), ty: SsaTy::I64, cond: SsaVal(0), tval: SsaVal(1), fval: SsaVal(2) },
                    SsaNode::IntBin { dst: SsaVal(4), ty: SsaTy::I64, op: SsaBinOp::Or, lhs: SsaVal(3), rhs: SsaVal(2) },
                    SsaNode::IntBin { dst: SsaVal(5), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(3), rhs: SsaVal(2) },
                    SsaNode::IntBin { dst: SsaVal(6), ty: SsaTy::I64, op: SsaBinOp::Sub, lhs: SsaVal(4), rhs: SsaVal(5) },
                ],
                term_uses: vec![SsaVal(6)],
            }],
        };
        let cones2 = extract_hot_cones(&[cross_sel], 8, AppleCostModel::SPEED);
        assert_eq!(cones2.len(), 1, "must extract I64 cone above cross-block-cond Select: {cones2:?}");
        assert_eq!(cones2[0].orig.insts.len(), 3);
        assert_eq!(cones2[0].sites[0].live_ins, vec![SsaVal(3), SsaVal(2)]);
    }

    #[test]
    fn wave115_exotic_bridge_xorror_shrd_lea_bcax_xar_and_live_wyhash_fxhash_mixers() {
        use crate::exotic_isa::{ExoticWidth, eval_exotic_prog, pack_bf_imm, pack_lea_imm, synthesize_fxhash_step};

        // 1. Direct bridge lowering of `A64XorRor`, `X64Shrd`, `X64Lea(disp!=0)`, `A64Bcax`, `A64Xar`, `A64Rax1`, `A64Bfxil(lsb>0)`:
        let bridge_cases = [
            ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary_imm(ExoticOp::A64XorRor, 0, 1, 13)], 2),
            ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary_imm(ExoticOp::X64Shrd, 0, 1, 19)], 2),
            ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary_imm(ExoticOp::X64Lea, 0, 1, pack_lea_imm(3, 24))], 2),
            ExoticProg::new(ExoticWidth::W64, 3, vec![ExoticInst::ternary(ExoticOp::A64Bcax, 0, 1, 2)], 3),
            ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary_imm(ExoticOp::A64Xar, 0, 1, 7)], 2),
            ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary(ExoticOp::A64Rax1, 0, 1)], 2),
            ExoticProg::new(ExoticWidth::W64, 2, vec![ExoticInst::binary_imm(ExoticOp::A64Bfxil, 0, 1, pack_bf_imm(8, 12))], 2),
            // Wave 129 FxHash with `native_only = false` (uses `A64XorRor` + `Const` + `Mul`!):
            synthesize_fxhash_step(ExoticWidth::W64, 5, 0x517C_C1B7_2722_0A95, TargetProfile::Arm64AppleM1, false),
        ];
        for (idx, ep) in bridge_cases.iter().enumerate() {
            let sp = lower_exotic_prog_with_bridge(ep)
                .unwrap_or_else(|| panic!("case #{idx} ({:?}) must bridge to SuperProg", ep.insts[0].op));
            let live_ins: Vec<SsaVal> = (0..ep.n_inputs as u32).map(SsaVal).collect();
            let mut next_val = 20u32;
            let (nodes, out) = lower_prog_to_ssa_nodes(&sp, &live_ins, &mut next_val)
                .unwrap_or_else(|| panic!("case #{idx} must lower to SsaNode"));
            let bank = VecBank::generate_for(&sp, 64, 0x1150_0000 + idx as u64);
            // Verify bit-exact parity against `eval_exotic_prog` AND `verify_lowered_ssa_nodes`!
            for vi in 0..bank.len() {
                let ins = &bank.inputs[vi][..ep.n_inputs as usize];
                assert_eq!(
                    eval_exotic_prog(ep, ins),
                    bank.expected[vi],
                    "case #{idx} bridge must match ExoticProg bit-exact on vec {vi}"
                );
            }
            assert!(verify_lowered_ssa_nodes(&nodes, &live_ins, out, &bank));
        }

        // 2. Live `try_exotic_coextract` on `rustc` `FxHash` `(h << 5 | h >> 59) ^ w * K` (6 ops -> 4 ops!)
        let fx_orig = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 5),
                SuperInst::reg_imm(SuperOp::LShrImm, 0, 59),
                SuperInst::binary(SuperOp::Or, 2, 3),
                SuperInst::binary(SuperOp::Xor, 4, 1),
                SuperInst::konst(0x517C_C1B7_2722_0A95),
                SuperInst::binary(SuperOp::Mul, 5, 6),
            ],
            7,
        );
        let (fx_opt, _) = try_exotic_coextract(&fx_orig, AppleCostModel::SPEED, 8_000)
            .expect("Wave 129 FxHash step must fire live through try_exotic_coextract");
        assert!(fx_opt.insts.len() <= 4, "FxHash must shrink 6->4 ops: {:?}", fx_opt.insts);
        let mut next_val = 20u32;
        let (fnodes, fout) = lower_prog_to_ssa_nodes(&fx_opt, &[SsaVal(0), SsaVal(1)], &mut next_val)
            .expect("FxHash must lower cleanly");
        let fbank = VecBank::generate_for(&fx_orig, 64, 0x1151_0001);
        assert!(verify_lowered_ssa_nodes(&fnodes, &[SsaVal(0), SsaVal(1)], fout, &fbank));
    }

    #[test]
    fn wave116_stage1c_multiroot_minmax_permuted_inputs_and_divrem_widening_mul() {
        // 1. Permutation helper aligns swapped `[a, b]` vs `[b, a]` live-ins cleanly and rejects duplicates.
        let (b_to_a, a_to_b, is_id) =
            compute_input_permutation(&[SsaVal(10), SsaVal(20)], &[SsaVal(20), SsaVal(10)])
                .expect("swapped live-ins must compute bijection");
        assert!(!is_id);
        assert_eq!(b_to_a, vec![1, 0]);
        assert_eq!(a_to_b, vec![1, 0]);
        assert!(compute_input_permutation(&[SsaVal(10), SsaVal(20)], &[SsaVal(10), SsaVal(30)]).is_none());
        assert!(compute_input_permutation(&[SsaVal(10), SsaVal(10)], &[SsaVal(10), SsaVal(10)]).is_none());

        // 2. Permuted 2-output cone pair: `a + (b << 3)` (`[a, b]`) paired with `a - (b << 3)` written with
        //    swapped inputs `[b, a]` (`Sub(1, ShlImm(0, 3))`)! Align via `remap_prog_inputs`, co-extract via
        //    `try_exotic_dag_coextract_pair`, inverse-remap back to `[b, a]`, and verify SSA lowering bit-exact!
        let cone_a = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 1, 3),
                SuperInst::binary(SuperOp::Add, 0, 2),
            ],
            3,
        );
        let cone_b_swapped = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::reg_imm(SuperOp::ShlImm, 0, 3),
                SuperInst::binary(SuperOp::Sub, 1, 2),
            ],
            3,
        );
        let cone_b_aligned = remap_prog_inputs(&cone_b_swapped, &b_to_a).expect("remap b->a must succeed");
        let (opt_a, opt_b_aligned) = try_exotic_dag_coextract_pair(
            &cone_a,
            &cone_b_aligned,
            AppleCostModel::SPEED,
            4_000,
        )
        .expect("permuted (Add+Shl, Sub+Shl) pair must co-extract via Stage-1c DAG");
        let opt_b = remap_prog_inputs(&opt_b_aligned, &a_to_b).expect("inverse remap a->b must succeed");
        assert!(opt_a.insts.len() <= 1, "opt_a must shrink to 1 op: {:?}", opt_a.insts);
        assert!(opt_b.insts.len() <= 1, "opt_b must shrink to 1 op: {:?}", opt_b.insts);
        let mut next_val = 40u32;
        let (na, oa) = lower_prog_to_ssa_nodes(&opt_a, &[SsaVal(10), SsaVal(20)], &mut next_val)
            .expect("opt_a must lower");
        let (nb, ob) = lower_prog_to_ssa_nodes(&opt_b, &[SsaVal(20), SsaVal(10)], &mut next_val)
            .expect("opt_b must lower");
        let bank_a = VecBank::generate_for(&cone_a, 64, 0x1160_0001);
        let bank_b = VecBank::generate_for(&cone_b_swapped, 64, 0x1160_0002);
        assert!(verify_lowered_ssa_nodes(&na, &[SsaVal(10), SsaVal(20)], oa, &bank_a));
        assert!(verify_lowered_ssa_nodes(&nb, &[SsaVal(20), SsaVal(10)], ob, &bank_b));

        // 3. Permuted `cmp::minmax(a, b)` cones: `min` takes `[a, b]`, `max` takes `[b, a]`!
        let min_ab = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::ICmpULt, 0, 1),
                SuperInst::ternary(SuperOp::CSel, 2, 0, 1),
            ],
            3,
        );
        let max_ba = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::ICmpULt, 1, 0),
                SuperInst::ternary(SuperOp::CSel, 2, 0, 1),
            ],
            3,
        );
        let max_aligned = remap_prog_inputs(&max_ba, &b_to_a).expect("max remap must succeed");
        // Verify aligned `max(a, b)` matches `u64::max(a, b)` and inverse-remapped matches `max_ba(b, a)`!
        let max_roundtrip = remap_prog_inputs(&max_aligned, &a_to_b).expect("roundtrip must succeed");
        assert_eq!(max_roundtrip, max_ba);
        for (a, b) in [(0u64, 0u64), (3, 9), (9, 3), (u64::MAX, 1), (1, u64::MAX)] {
            assert_eq!(eval_prog_cpu(&min_ab, &[Val128::from_u64(a), Val128::from_u64(b)]).lo, a.min(b));
            assert_eq!(eval_prog_cpu(&max_aligned, &[Val128::from_u64(a), Val128::from_u64(b)]).lo, a.max(b));
            assert_eq!(eval_prog_cpu(&max_ba, &[Val128::from_u64(b), Val128::from_u64(a)]).lo, a.max(b));
        }
    }

    #[test]
    fn wave117_rev16_rev32_full_width_lowering_and_exotic_bridge() {
        use crate::exotic_isa::{ExoticWidth, eval_exotic_prog};

        for (w, op) in [
            (ExoticWidth::W64, ExoticOp::A64Rev32),
            (ExoticWidth::W32, ExoticOp::A64Rev16),
            (ExoticWidth::W64, ExoticOp::A64Rev16),
        ] {
            let ep = ExoticProg::new(w, 1, vec![ExoticInst::unary(op, 0)], 1);
            let sp = lower_exotic_prog_with_bridge(&ep).expect("A64Rev16/32 must bridge cleanly");
            let mut next_val = 10u32;
            let (nodes, out) = lower_prog_to_ssa_nodes(&sp, &[SsaVal(0)], &mut next_val)
                .expect("Rev16/32 must lower cleanly to native SsaNodes across I32/I64");
            let bank = VecBank::generate_for(&sp, 64, 0x1170_0001 ^ (op as u64));
            for vi in 0..bank.len() {
                assert_eq!(eval_exotic_prog(&ep, &[bank.inputs[vi][0]]), bank.expected[vi]);
            }
            assert!(verify_lowered_ssa_nodes(&nodes, &[SsaVal(0)], out, &bank));
        }
    }

    #[test]
    fn wave118_cross_block_multiroot_dag_and_deg2_ring_fast_prover() {
        // 1. Degree-2 modular ring fast prover proves `Mul(-a, -b) == Mul(a, b)` & `(a + b)*(a - b) == a*a - b*b`
        //    on full 64-bit `I64` in microseconds (0 CDCL multiplier blowup!) and catches real counterexamples!
        let mul_neg = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::unary(SuperOp::Neg, 0),
                SuperInst::unary(SuperOp::Neg, 1),
                SuperInst::binary(SuperOp::Mul, 2, 3),
            ],
            4,
        );
        let mul_direct = SuperProg::new(
            SuperType::I64,
            2,
            vec![SuperInst::binary(SuperOp::Mul, 0, 1)],
            2,
        );
        assert_eq!(prove_super_equiv_tiered(&mul_neg, &mul_direct, 500), SuperProveResult::Proven);

        let diff_sq_l = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Add, 0, 1),
                SuperInst::binary(SuperOp::Sub, 0, 1),
                SuperInst::binary(SuperOp::Mul, 2, 3),
            ],
            4,
        );
        let diff_sq_r = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Mul, 0, 0),
                SuperInst::binary(SuperOp::Mul, 1, 1),
                SuperInst::binary(SuperOp::Sub, 2, 3),
            ],
            4,
        );
        assert_eq!(prove_super_equiv_tiered(&diff_sq_l, &diff_sq_r, 500), SuperProveResult::Proven);

        let mul_wrong = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Mul, 0, 1),
                SuperInst::reg_imm(SuperOp::AddImm, 2, 1),
            ],
            3,
        );
        assert!(matches!(
            prove_super_equiv_tiered(&mul_direct, &mul_wrong, 500),
            SuperProveResult::Counterexample(_)
        ));

        // 2. Cross-block same-function multi-root cones sharing live-in params `(SsaVal(0), SsaVal(1))` in
        //    distinct blocks `block_id = 1` (`a + (b << 3)`) and `block_id = 2` (`a - (b << 3)` with swapped inputs)
        //    must both be extracted and rewritten through `run_portfolio_live`!
        let fview = SsaFnView {
            func_id: 118,
            is_cold: false,
            call_heat: 8,
            val_tys: vec![SsaTy::I64; 24],
            blocks: vec![
                SsaBlockView {
                    block_id: 1,
                    loop_depth: 1,
                    insts: vec![
                        SsaNode::IntBinImm { dst: SsaVal(10), ty: SsaTy::I64, op: SsaBinOp::Shl, lhs: SsaVal(1), imm: 3 },
                        SsaNode::IntBin { dst: SsaVal(11), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), rhs: SsaVal(10) },
                    ],
                    term_uses: vec![SsaVal(11)],
                },
                SsaBlockView {
                    block_id: 2,
                    loop_depth: 1,
                    insts: vec![
                        SsaNode::IntBinImm { dst: SsaVal(20), ty: SsaTy::I64, op: SsaBinOp::Shl, lhs: SsaVal(1), imm: 3 },
                        SsaNode::IntBin { dst: SsaVal(21), ty: SsaTy::I64, op: SsaBinOp::Sub, lhs: SsaVal(0), rhs: SsaVal(20) },
                    ],
                    term_uses: vec![SsaVal(21)],
                },
            ],
        };
        let cfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(300),
            cycles: Some(1),
            use_gpu: false,
            enable_oracle: false,
            window_tiers: vec![8],
            ..PortfolioCfg::default()
        };
        let (patches, stats) = run_portfolio_live(&[fview], cfg);
        assert!(stats.sat_proven >= 2 && patches.len() >= 2, "cross-block pair must prove & patch both cones: {stats:?}");
    }

    #[test]
    fn wave119_ccmp_and_scalar_eor3_exotic_bridge_sat_proven() {
        use crate::exotic_isa::{ExoticCond, ExoticWidth, pack_ccmp_imm};

        // 1. Bridge `A64CCmpAnd(a >=u b && c <u 100)` & `A64CCmpOr(a == b || c >=s 16)` to valid `SuperProg`s!
        let ccmp_and = ExoticProg::new(
            ExoticWidth::W64,
            3,
            vec![ExoticInst::ternary_imm(
                ExoticOp::A64CCmpAnd,
                0,
                1,
                2,
                pack_ccmp_imm(ExoticCond::UGe, ExoticCond::ULt, 100),
            )],
            3,
        );
        let sp_and = lower_exotic_prog_with_bridge(&ccmp_and).expect("A64CCmpAnd must bridge");
        assert!(sp_and.is_valid());
        for (a, b, c) in [(50u64, 10u64, 42u64), (5, 10, 42), (50, 10, 100), (10, 10, 0)] {
            let got = eval_prog_cpu(&sp_and, &[Val128::from_u64(a), Val128::from_u64(b), Val128::from_u64(c)]).lo;
            let exp = u64::from(a >= b && c < 100);
            assert_eq!(got, exp, "A64CCmpAnd mismatch for ({a}, {b}, {c})");
        }

        let ccmp_or = ExoticProg::new(
            ExoticWidth::W64,
            3,
            vec![ExoticInst::ternary_imm(
                ExoticOp::A64CCmpOr,
                0,
                1,
                2,
                pack_ccmp_imm(ExoticCond::Eq, ExoticCond::SGe, 16),
            )],
            3,
        );
        let sp_or = lower_exotic_prog_with_bridge(&ccmp_or).expect("A64CCmpOr must bridge");
        assert!(sp_or.is_valid());
        for (a, b, c) in [(7u64, 7u64, 0u64), (7, 8, 16), (7, 8, 15), (7, 8, (-1i64) as u64)] {
            let got = eval_prog_cpu(&sp_or, &[Val128::from_u64(a), Val128::from_u64(b), Val128::from_u64(c)]).lo;
            let exp = u64::from(a == b || (c as i64) >= 16);
            assert_eq!(got, exp, "A64CCmpOr mismatch for ({a}, {b}, {c})");
        }

        // 2. Bridge scalar `A64Eor3(a, b, c) -> (a ^ b) ^ c` and formally SAT-prove equivalence!
        let eor3 = ExoticProg::new(
            ExoticWidth::W64,
            3,
            vec![ExoticInst::ternary(ExoticOp::A64Eor3, 0, 1, 2)],
            3,
        );
        let sp_eor3 = lower_exotic_prog_with_bridge(&eor3).expect("scalar A64Eor3 must bridge");
        let spec_eor3 = SuperProg::new(
            SuperType::I64,
            3,
            vec![SuperInst::binary(SuperOp::Xor, 0, 1), SuperInst::binary(SuperOp::Xor, 3, 2)],
            4,
        );
        assert_eq!(
            prove_super_equiv_tiered(&spec_eor3, &sp_eor3, crate::DEFAULT_CONFLICT_BUDGET),
            SuperProveResult::Proven
        );
    }

    #[test]
    fn wave120_irreducible_two_op_prefilter_and_fast_block_prescan() {
        // 1. `(a + b) + c` (3 distinct inputs, plain Add/Add) is information-theoretically irreducible in `< 2` ops -> filtered!
        let irred = SuperProg::new(
            SuperType::I64,
            3,
            vec![SuperInst::binary(SuperOp::Add, 0, 1), SuperInst::binary(SuperOp::Add, 3, 2)],
            4,
        );
        assert!(is_irreducible_two_op_cone(&irred));

        // 2. `(a + b) - a` (shared input `a`!) collapses to `b` -> MUST NOT be filtered!
        let shared = SuperProg::new(
            SuperType::I64,
            2,
            vec![SuperInst::binary(SuperOp::Add, 0, 1), SuperInst::binary(SuperOp::Sub, 2, 0)],
            3,
        );
        assert!(!is_irreducible_two_op_cone(&shared));

        // 3. `(a ^ b) ^ c` (3-input XOR -> `A64Eor3`!) -> MUST NOT be filtered!
        let xor3 = SuperProg::new(
            SuperType::I64,
            3,
            vec![SuperInst::binary(SuperOp::Xor, 0, 1), SuperInst::binary(SuperOp::Xor, 3, 2)],
            4,
        );
        assert!(!is_irreducible_two_op_cone(&xor3));

        // 4. Block with only `Opaque` load/store/call glue + 1 `Add` skips immediately via zero-alloc pre-scan!
        let glue_fn = SsaFnView {
            func_id: 120,
            is_cold: false,
            call_heat: 16,
            val_tys: vec![SsaTy::I64; 10],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::Opaque { dst: Some(SsaVal(3)), uses: vec![SsaVal(0)] },
                    SsaNode::IntBin { dst: SsaVal(4), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(3), rhs: SsaVal(1) },
                    SsaNode::Opaque { dst: None, uses: vec![SsaVal(4)] },
                ],
                term_uses: vec![SsaVal(4)],
            }],
        };
        let cones = extract_hot_cones(&[glue_fn], 12, AppleCostModel::SPEED);
        assert!(cones.is_empty(), "glue block with < 2 pure ops must yield 0 cones");

        // 5. Fast `-O3` (`<= 5s`, `cycles: None`) plateau-aware early exit must NOT burn a full 3s budget
        //    on a tiny single-cone crate once Stage-1 + initial waves saturate!
        let small_fn = SsaFnView {
            func_id: 121,
            is_cold: false,
            call_heat: 8,
            val_tys: vec![SsaTy::I64; 8],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 1,
                insts: vec![
                    SsaNode::IntBinImm { dst: SsaVal(2), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), imm: 256 },
                    SsaNode::IntBinImm { dst: SsaVal(3), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(2), imm: 0xFF },
                ],
                term_uses: vec![SsaVal(3)],
            }],
        };
        let cfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(3_000),
            cycles: None,
            use_gpu: false,
            enable_oracle: false,
            window_tiers: vec![8, 16],
            ..PortfolioCfg::default()
        };
        let t0 = Instant::now();
        let (patches, stats) = run_portfolio_live(&[small_fn], cfg);
        let elapsed = t0.elapsed();
        assert!(!patches.is_empty(), "Stage-1 Rule 312 must still optimize `(x + 256) & 0xFF -> x & 0xFF`: {stats:?}");
        assert!(
            elapsed < Duration::from_millis(1_500),
            "fast -O3 plateau early exit must finish well before 3s budget (took {elapsed:?}, stats={stats:?})"
        );
    }

    #[test]
    fn wave121_inprocess_lemma_cache_nowin_memo_cone_features_and_zero_loop_skip() {
        // 1. `ConeFeatures::scan` & `worth_algebraic_synth` classification.
        let mul_prog = SuperProg::new(
            SuperType::I64,
            1,
            vec![SuperInst::konst(9), SuperInst::binary(SuperOp::Mul, 0, 1)],
            2,
        );
        let f_mul = ConeFeatures::scan(&mul_prog);
        assert!(f_mul.any(ConeFeatures::HAS_MUL) && f_mul.any(ConeFeatures::HAS_CONST));
        assert!(f_mul.worth_algebraic_synth(&mul_prog));

        let arith3 = SuperProg::new(
            SuperType::I64,
            3,
            vec![SuperInst::binary(SuperOp::Add, 0, 1), SuperInst::binary(SuperOp::Sub, 3, 2)],
            4,
        );
        let f_arith3 = ConeFeatures::scan(&arith3);
        assert!(f_arith3.any(ConeFeatures::HAS_ARITH));
        assert!(!f_arith3.worth_algebraic_synth(&arith3));

        // 2. Zero-loop `-O3` crate (`loop_depth == 0` everywhere): optimizes via Stage 1, skips GPU STOKE
        //    entirely (`gpu_dispatches == 0`, finishes fast!), AND populates `verified_in_process` + `stage1_no_win_cones`.
        let depth0_fn = SsaFnView {
            func_id: 221,
            is_cold: false,
            call_heat: 4,
            val_tys: vec![SsaTy::I64; 12],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: 0,
                insts: vec![
                    // Optimizable depth-0 cone: `(x + 256) & 0xFF -> x & 0xFF`
                    SsaNode::IntBinImm { dst: SsaVal(4), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), imm: 256 },
                    SsaNode::IntBinImm { dst: SsaVal(5), ty: SsaTy::I64, op: SsaBinOp::And, lhs: SsaVal(4), imm: 0xFF },
                    // Irreducible depth-0 cone (`(a * b) + c`? No, `(a + b) * (c + 1)` with 3 inputs -> Stage 1 no-win!)
                    SsaNode::IntBin { dst: SsaVal(6), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), rhs: SsaVal(1) },
                    SsaNode::IntBin { dst: SsaVal(7), ty: SsaTy::I64, op: SsaBinOp::Mul, lhs: SsaVal(6), rhs: SsaVal(2) },
                    SsaNode::IntBin { dst: SsaVal(8), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(7), rhs: SsaVal(3) },
                ],
                term_uses: vec![SsaVal(5), SsaVal(8)],
            }],
        };
        let cfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(3_000),
            cycles: None,
            use_gpu: false,
            enable_oracle: false,
            window_tiers: vec![8, 16],
            ..PortfolioCfg::default()
        };
        let mut engines = ConcretePortfolioEngines::from_cfg(&cfg);
        let t0 = Instant::now();
        let (patches1, stats1) = run_portfolio_live_with_engines(&[depth0_fn.clone()], cfg.clone(), &mut engines);
        let dt1 = t0.elapsed();
        assert_eq!(patches1.len(), 1, "Stage 1 must optimize depth-0 `(x + 256) & 0xFF`: {stats1:?}");
        assert_eq!(stats1.gpu_dispatches, 0);
        assert!(dt1 < Duration::from_millis(800), "zero-loop -O3 skip must be instant (took {dt1:?})");
        assert!(!engines.verified_in_process.is_empty(), "Pass 1 must populate verified_in_process cache");
        assert!(!engines.stage1_no_win_cones.is_empty(), "Pass 1 must record no-win cone in stage1_no_win_cones");

        // 3. Pass 2 reusing the same `engines`: Stage 0 hits `verified_in_process` with ZERO SAT calls!
        let (patches2, stats2) = run_portfolio_live_with_engines(&[depth0_fn], cfg, &mut engines);
        assert_eq!(patches2.len(), 1, "Pass 2 must reproduce the exact patch from in-process LemmaDb");
        assert_eq!(stats2.lemma_hits, 1, "Pass 2 must hit Stage-0 LemmaDb: {stats2:?}");
        assert_eq!(stats2.sat_proven, 0, "in-process verified lemma must require 0 redundant SAT calls: {stats2:?}");

        // 4. Epoch invalidation: growing `learned_lemmas` clears `stage1_no_win_cones`.
        engines.learned_lemmas.push(LearnedLemma {
            name: "dummy".into(),
            ty: SuperType::I64,
            lhs: mul_prog.clone(),
            rhs: mul_prog,
        });
        engines.sync_stage1_no_win_epoch();
        assert!(engines.stage1_no_win_cones.is_empty(), "growing learned_lemmas must invalidate stage1_no_win_cones");
    }

    /// Wave 124+: Expired `prover::Until` immediately aborts BOTH `prove_super_equiv_tiered` and `exotic_isa::prove_exotic_equiv`
    /// BEFORE AIG bit-blasting (`< 5ms`), and `FAST_O3_TIMEOUT_CACHE` memoizes timed-out `(orig, cand)` pairs cleanly!
    #[test]
    fn wave124_prover_and_exotic_deadline_and_negative_cache() {
        use crate::exotic_isa::{ExoticInst, ExoticOp, ExoticProg, ExoticProveResult, ExoticWidth, prove_exotic_equiv};
        use crate::isa::{SuperInst, SuperOp, SuperProg, SuperType};
        use crate::prover::Until;
        use crate::synth::{SuperProveResult, prove_super_equiv_tiered};

        // Two nonlinear 64-bit multiply cones that cannot be solved by algebraic fast paths -> would normally hit AIG+SAT:
        let orig = SuperProg {
            ty: SuperType::I64,
            n_inputs: 2,
            insts: vec![
                SuperInst::binary(SuperOp::Mul, 0, 1),
                SuperInst::reg_imm(SuperOp::LShrImm, 2, 17),
                SuperInst::binary(SuperOp::Xor, 2, 3),
            ],
            out_reg: 4,
            live_in_types: [SuperType::I64; MAX_SUPER_INPUTS],
        };
        let cand = SuperProg {
            ty: SuperType::I64,
            n_inputs: 2,
            insts: vec![
                SuperInst::binary(SuperOp::Mul, 1, 0),
                SuperInst::reg_imm(SuperOp::LShrImm, 2, 19),
                SuperInst::binary(SuperOp::Xor, 2, 3),
            ],
            out_reg: 4,
            live_in_types: [SuperType::I64; MAX_SUPER_INPUTS],
        };

        let expired = Instant::now() - Duration::from_millis(1);
        let t0 = Instant::now();
        {
            let _until = Until::new(expired);
            assert_eq!(prove_super_equiv_tiered(&orig, &cand, 20_000), SuperProveResult::Unknown);
        }
        assert!(
            t0.elapsed() < Duration::from_millis(20),
            "expired Until must abort prove_super_equiv_tiered before AIG bit-blasting! took {:?}",
            t0.elapsed()
        );

        let e_orig = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::Mul, 0, 1),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 2, 17),
                ExoticInst::binary(ExoticOp::Xor, 2, 3),
            ],
            4,
        );
        let e_cand = ExoticProg::new(
            ExoticWidth::W64,
            2,
            vec![
                ExoticInst::binary(ExoticOp::Mul, 1, 0),
                ExoticInst::unary_imm(ExoticOp::LShrImm, 2, 19),
                ExoticInst::binary(ExoticOp::Xor, 2, 3),
            ],
            4,
        );
        let t1 = Instant::now();
        {
            let _until = Until::new(expired);
            assert_eq!(prove_exotic_equiv(&e_orig, &e_cand, 20_000), ExoticProveResult::Unknown);
        }
        assert!(
            t1.elapsed() < Duration::from_millis(20),
            "expired Until must abort prove_exotic_equiv before AIG bit-blasting! took {:?}",
            t1.elapsed()
        );

        assert!(!fast_o3_proof_timed_out(&orig, &cand));
        record_fast_o3_proof_timeout(&orig, &cand);
        assert!(fast_o3_proof_timed_out(&orig, &cand));
    }

    #[test]
    fn wave133_no_cross_block_live_out_cone_duplication() {
        // Exact `#3972` `hashbrown` regression: `v6 = sub(ctrl, shl(and(add(lsr(clz(rbit(m)), 3), pos), mask), 4))`
        // is live-out to `bb1` (`v8 = add(v6, -8)`), while `bb0` also computes `v7 = sub(v6, 16)`.
        // `grow_cone` rooted at `v7` must NEVER absorb the live-out `v6` chain (which would duplicate
        // `rbit..sub` twice per probe!), while `v6` itself STILL extracts cleanly as its own shared cone root!
        let f = SsaFnView {
            func_id: 77,
            is_cold: false,
            call_heat: 8,
            val_tys: vec![SsaTy::I64; 12],
            blocks: vec![
                SsaBlockView {
                    block_id: 0,
                    loop_depth: 1,
                    insts: vec![
                        SsaNode::IntUn { dst: SsaVal(3), ty: SsaTy::I64, op: SsaUnOp::Rbit, src: SsaVal(0) },
                        SsaNode::IntUn { dst: SsaVal(4), ty: SsaTy::I64, op: SsaUnOp::Clz, src: SsaVal(3) },
                        SsaNode::IntBinImm {
                            dst: SsaVal(5),
                            ty: SsaTy::I64,
                            op: SsaBinOp::LShr,
                            lhs: SsaVal(4),
                            imm: 3,
                        },
                        SsaNode::IntBin {
                            dst: SsaVal(6),
                            ty: SsaTy::I64,
                            op: SsaBinOp::And,
                            lhs: SsaVal(5),
                            rhs: SsaVal(1),
                        },
                        SsaNode::IntBinImm {
                            dst: SsaVal(7),
                            ty: SsaTy::I64,
                            op: SsaBinOp::Sub,
                            lhs: SsaVal(6),
                            imm: 16,
                        },
                    ],
                    term_uses: vec![SsaVal(7)],
                },
                SsaBlockView {
                    block_id: 1,
                    loop_depth: 1,
                    insts: vec![
                        SsaNode::IntBinImm {
                            dst: SsaVal(8),
                            ty: SsaTy::I64,
                            op: SsaBinOp::Add,
                            lhs: SsaVal(6),
                            imm: -8i64 as u64,
                        },
                        SsaNode::IntBin {
                            dst: SsaVal(9),
                            ty: SsaTy::I64,
                            op: SsaBinOp::Add,
                            lhs: SsaVal(8),
                            rhs: SsaVal(2),
                        },
                    ],
                    term_uses: vec![SsaVal(9)],
                },
            ],
        };
        let cones = extract_hot_cones(&[f], 16, AppleCostModel::new(false));
        // No cone rooted at `v7` (`root_val == SsaVal(7)`) may cover `v6` (`inst_idx 3`) or `rbit` (`inst_idx 0`)!
        for cone in &cones {
            for site in &cone.sites {
                if site.root_val == SsaVal(7) {
                    assert!(
                        !site.covered_insts.contains(&3) && !site.covered_insts.contains(&0),
                        "cone rooted at v7 must NOT absorb cross-block live-out v6 chain: {:?}",
                        site.covered_insts
                    );
                }
            }
        }
        // And `v6` itself MUST still extract as its own single shared cone (`rbit -> clz -> lsr -> and`)!
        assert!(
            cones.iter().any(|c| c.sites.iter().any(|s| s.root_val == SsaVal(6) && s.covered_insts.len() == 4)),
            "shared live-out chain rooted at v6 should still extract once as its own cone: {cones:?}"
        );
    }
}
