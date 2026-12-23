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

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::bench_oracle::{BenchOracle, OracleConfig, is_hardware_oracle_supported};
use crate::egraph::{self, LearnedLemma, SaturationCfg};
use crate::isa::{
    AppleCost, AppleCostModel, MAX_SUPER_INPUTS, MAX_SUPER_OPS, SuperInst, SuperOp, SuperProg,
    SuperType, Val128, VecBank, eval_prog_cpu, matches_bank,
};
use crate::lemma_db::{CheckpointManager, LemmaDb, LemmaEntry, LemmaSource};
use crate::mcts::{MctsCfg, search_mcts};
use crate::obs_equiv::{ObsEquivCfg, search_obs_equiv};
use crate::stoke_pt::{StokePtCfg, search_stoke_pt};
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

#[inline]
pub fn loop_weight(loop_depth: u8) -> u64 {
    100u64.saturating_pow(loop_depth.min(6) as u32)
}

/// Returns `true` if `node` can be lifted soundly into a [`SuperProg`] of type `cone_ty` without traps.
fn can_lift_node(node: &SsaNode, cone_ty: SuperType, known_consts: &HashMap<SsaVal, u64>) -> bool {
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

/// Extracts and deduplicates hot-loop-prioritized scalar & 128-bit NEON DAG cones up to `max_ops`
/// (clamped to `2..=MAX_SUPER_OPS`) across `fns`, sorted by descending `(max_loop_depth, total_weight)`.
pub fn extract_hot_cones(
    fns: &[SsaFnView],
    max_ops: usize,
    cost_model: AppleCostModel,
) -> Vec<HotCone> {
    let max_ops = max_ops.clamp(2, MAX_SUPER_OPS);
    let mut by_key: HashMap<u64, usize> = HashMap::new();
    let mut cones: Vec<HotCone> = Vec::new();

    for f in fns {
        if f.is_cold {
            continue;
        }
        for blk in &f.blocks {
            extract_block_cones(f, blk, max_ops, cost_model, &mut by_key, &mut cones);
        }
    }

    // Prioritize hot-loop cones (`loop_depth >= 1`) first, then total hotness weight, then baseline cost.
    cones.sort_by(|a, b| {
        b.max_loop_depth
            .cmp(&a.max_loop_depth)
            .then_with(|| b.total_weight.cmp(&a.total_weight))
            .then_with(|| b.orig_cost.score.cmp(&a.orig_cost.score))
            .then_with(|| a.key.cmp(&b.key))
    });
    cones
}

fn extract_block_cones(
    f: &SsaFnView,
    blk: &SsaBlockView,
    max_ops: usize,
    cost_model: AppleCostModel,
    by_key: &mut HashMap<u64, usize>,
    cones: &mut Vec<HotCone>,
) {
    let n = blk.insts.len();
    if n < 2 {
        return;
    }

    // Map local value definitions to their instruction index and track intra-block use counts + known constants.
    let mut def_idx: HashMap<SsaVal, usize> = HashMap::with_capacity(n);
    let mut use_count: HashMap<SsaVal, u32> = HashMap::with_capacity(n);
    let mut known_consts: HashMap<SsaVal, u64> = HashMap::new();

    for (idx, inst) in blk.insts.iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_idx.insert(d, idx);
            if let SsaNode::Const { val, .. } = *inst {
                known_consts.insert(d, val);
            }
        }
        inst.for_each_use(|u| {
            *use_count.entry(u).or_insert(0) += 1;
        });
    }
    for &u in &blk.term_uses {
        *use_count.entry(u).or_insert(0) += 1;
    }

    let weight = loop_weight(blk.loop_depth);

    // Walk backward from potential cone roots (skipping pure single-use nodes already subsumed by a wider cone).
    let mut claimed_roots: HashSet<usize> = HashSet::new();
    for root_idx in (0..n).rev() {
        if claimed_roots.contains(&root_idx) {
            continue;
        }
        let root = &blk.insts[root_idx];
        let Some(root_val) = root.dst() else { continue };
        let root_ty = root.dst_ty();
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
            grow_cone(f, blk, root_idx, cone_ty, max_ops, &def_idx, &known_consts)
        else {
            continue;
        };

        // Require at least 2 real instructions in the DCE-cleaned cone so trivial 1-op nodes don't flood search.
        let cleaned = prog.dce();
        if cleaned.insts.len() < 2 || !cleaned.is_valid() {
            continue;
        }

        // Mark single-use internal nodes as claimed so we don't redundantly search tiny sub-cones of the same tree.
        for &ci in &covered {
            if ci != root_idx
                && let Some(d) = blk.insts[ci].dst()
                && use_count.get(&d).copied().unwrap_or(0) <= 1
            {
                claimed_roots.insert(ci);
            }
        }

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

        if let Some(&ci) = by_key.get(&key) {
            let entry = &mut cones[ci];
            entry.max_loop_depth = entry.max_loop_depth.max(blk.loop_depth);
            entry.total_weight = entry.total_weight.saturating_add(weight);
            entry.sites.push(site);
        } else {
            let orig_cost = cost_model.cost(&cleaned);
            let ci = cones.len();
            by_key.insert(key, ci);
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

#[inline]
fn cone_dedup_key(prog: &SuperProg) -> u64 {
    let mut h = prog.canonical_hash();
    h ^= (prog.ty as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (prog.n_inputs as u64) << 48;
    h ^ (h >> 33)
}

fn grow_cone(
    f: &SsaFnView,
    blk: &SsaBlockView,
    root_idx: usize,
    cone_ty: SuperType,
    max_ops: usize,
    def_idx: &HashMap<SsaVal, usize>,
    known_consts: &HashMap<SsaVal, u64>,
) -> Option<(SuperProg, Vec<SsaVal>, Vec<usize>)> {
    // Collect candidate node indices via BFS backward from `root_idx`, stopping at `max_ops` (reserving slack for
    // binary-imm materialization when needed).
    let mut selected: Vec<usize> = vec![root_idx];
    let mut selected_set: HashSet<usize> = HashSet::new();
    selected_set.insert(root_idx);
    let mut queue_head = 0usize;

    while queue_head < selected.len() && selected.len() < max_ops {
        let cur = selected[queue_head];
        queue_head += 1;
        let mut uses = Vec::new();
        blk.insts[cur].for_each_use(|u| uses.push(u));
        for u in uses {
            if selected.len() >= max_ops {
                break;
            }
            if let Some(&di) = def_idx.get(&u)
                && !selected_set.contains(&di)
                && can_lift_node(&blk.insts[di], cone_ty, known_consts)
            {
                selected_set.insert(di);
                selected.push(di);
            }
        }
    }

    // Topological order is simply ascending instruction index inside an SSA basic block.
    selected.sort_unstable();

    // Collect live-in values in deterministic first-use order.
    let mut live_ins: Vec<SsaVal> = Vec::new();
    let mut val_to_reg: HashMap<SsaVal, u8> = HashMap::new();
    let mut live_in_types = [cone_ty; MAX_SUPER_INPUTS];

    for &idx in &selected {
        let mut uses = Vec::new();
        blk.insts[idx].for_each_use(|u| uses.push(u));
        for u in uses {
            let defined_in_cone = def_idx.get(&u).is_some_and(|di| selected_set.contains(di));
            if !defined_in_cone && !val_to_reg.contains_key(&u) {
                if live_ins.len() >= MAX_SUPER_INPUTS {
                    return None;
                }
                let slot = live_ins.len();
                let ty = f
                    .val_tys
                    .get(u.0 as usize)
                    .copied()
                    .and_then(SsaTy::to_super)?;
                if ty != cone_ty {
                    // Strict uniform live-in width invariant (`#1881`): never treat a narrower live-in
                    // (e.g. an AAPCS64 `Ty::I8` bool from `overflowing_mul` whose upper 56 bits are
                    // undefined garbage) as a full `I32`/`I64` value inside a wider `SuperProg`.
                    return None;
                }
                live_in_types[slot] = ty;
                live_ins.push(u);
                val_to_reg.insert(u, slot as u8);
            }
        }
    }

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
                let a = *val_to_reg.get(&src)?;
                emit(&mut insts, SuperInst::unary(SuperOp::Copy, a))?
            }
            SsaNode::IntBin { op, lhs, rhs, .. } => {
                let a = *val_to_reg.get(&lhs)?;
                let b = *val_to_reg.get(&rhs)?;
                emit(&mut insts, SuperInst::binary(map_bin_op(op), a, b))?
            }
            SsaNode::IntBinImm { op, lhs, imm, .. } => {
                let a = *val_to_reg.get(&lhs)?;
                if let Some(sop) = map_bin_imm_op(op) {
                    emit(&mut insts, SuperInst::reg_imm(sop, a, imm & cone_ty.scalar_mask()))?
                } else {
                    let k = emit(&mut insts, SuperInst::konst(imm & cone_ty.scalar_mask()))?;
                    emit(&mut insts, SuperInst::binary(map_bin_op(op), a, k))?
                }
            }
            SsaNode::IntUn { op, src, .. } => {
                let a = *val_to_reg.get(&src)?;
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
                };
                emit(&mut insts, SuperInst::unary(sop, a))?
            }
            SsaNode::MAdd { lhs, rhs, acc, is_sub, .. } => {
                let a = *val_to_reg.get(&lhs)?;
                let b = *val_to_reg.get(&rhs)?;
                let c = *val_to_reg.get(&acc)?;
                let sop = if is_sub { SuperOp::MSub } else { SuperOp::MAdd };
                emit(&mut insts, SuperInst::ternary(sop, a, b, c))?
            }
            SsaNode::ICmp { op, lhs, rhs, .. } => {
                let a = *val_to_reg.get(&lhs)?;
                let b = *val_to_reg.get(&rhs)?;
                let (sop, swap) = map_icmp_op(op);
                let (x, y) = if swap { (b, a) } else { (a, b) };
                emit(&mut insts, SuperInst::binary(sop, x, y))?
            }
            SsaNode::ICmpImm { op, lhs, imm, .. } => {
                let a = *val_to_reg.get(&lhs)?;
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
                let c = *val_to_reg.get(&cond)?;
                let t = *val_to_reg.get(&tval)?;
                let f = *val_to_reg.get(&fval)?;
                emit(&mut insts, SuperInst::ternary(SuperOp::CSel, c, t, f))?
            }
            SsaNode::ZExt { src_ty, src, .. } => {
                let a = *val_to_reg.get(&src)?;
                emit(&mut insts, SuperInst::reg_imm(SuperOp::ZExt, a, src_ty.bits() as u64))?
            }
            SsaNode::SExt { src_ty, src, .. } => {
                let a = *val_to_reg.get(&src)?;
                emit(&mut insts, SuperInst::reg_imm(SuperOp::SExt, a, src_ty.bits() as u64))?
            }
            SsaNode::Trunc { dst_ty, src, .. } => {
                let a = *val_to_reg.get(&src)?;
                emit(&mut insts, SuperInst::reg_imm(SuperOp::Trunc, a, dst_ty.bits() as u64))?
            }
            SsaNode::VecBin { elem, op, lhs, rhs, .. } => {
                let (sop, swap) = map_vec_bin(elem, op)?;
                let a = *val_to_reg.get(&lhs)?;
                let b = *val_to_reg.get(&rhs)?;
                let (x, y) = if swap { (b, a) } else { (a, b) };
                emit(&mut insts, SuperInst::binary(sop, x, y))?
            }
            SsaNode::VecUn { elem, op, src, .. } => {
                let (sop, imm) = map_vec_un(elem, op)?;
                let a = *val_to_reg.get(&src)?;
                if sop.uses_imm() {
                    emit(&mut insts, SuperInst::reg_imm(sop, a, imm))?
                } else {
                    emit(&mut insts, SuperInst::unary(sop, a))?
                }
            }
            SsaNode::VecBsl { mask, tval, fval, .. } => {
                let m = *val_to_reg.get(&mask)?;
                let t = *val_to_reg.get(&tval)?;
                let f = *val_to_reg.get(&fval)?;
                emit(&mut insts, SuperInst::ternary(SuperOp::VecBsl, m, t, f))?
            }
            SsaNode::VecReduceAdd { .. } | SsaNode::Opaque { .. } => return None,
        };
        val_to_reg.insert(dst, reg);
    }

    let root_val = blk.insts[root_idx].dst()?;
    let out_reg = *val_to_reg.get(&root_val)?;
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
                let zero = alloc(next_val);
                out.push(SsaNode::Const { dst: zero, ty, val: 0 });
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
            SuperOp::Shl => emit_bin(&mut out, next_val, ty, SsaBinOp::Shl, a(), b()),
            SuperOp::LShr => emit_bin(&mut out, next_val, ty, SsaBinOp::LShr, a(), b()),
            SuperOp::AShr => emit_bin(&mut out, next_val, ty, SsaBinOp::AShr, a(), b()),
            SuperOp::Ror => emit_bin(&mut out, next_val, ty, SsaBinOp::Ror, a(), b()),
            SuperOp::Extr => {
                let s = (inst.imm as u32) & prog.ty.shift_mask();
                if s == 0 {
                    let d = alloc(next_val);
                    out.push(SsaNode::Copy { dst: d, ty, src: b() });
                    d
                } else if inst.a == inst.b {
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
                emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Ror, a(), (inst.imm as u32 & prog.ty.shift_mask()) as u64)
            }

            // ---- Shifted-Reg ALU (`isel.rs` fuses `Shl/LShr/AShr + Add/Sub/And/Or/Xor` -> 1-cycle ARM64 shifted ALU!) ----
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
            SuperOp::Clz => emit_un(&mut out, next_val, ty, SsaUnOp::Clz, a()),
            SuperOp::Rbit => emit_un(&mut out, next_val, ty, SsaUnOp::Rbit, a()),
            SuperOp::Ctz => {
                let rb = emit_un(&mut out, next_val, ty, SsaUnOp::Rbit, a());
                emit_un(&mut out, next_val, ty, SsaUnOp::Clz, rb)
            }
            SuperOp::Rev64 if prog.ty == SuperType::I64 => emit_un(&mut out, next_val, ty, SsaUnOp::Bswap, a()),
            SuperOp::Rev32 if prog.ty == SuperType::I32 => emit_un(&mut out, next_val, ty, SsaUnOp::Bswap, a()),
            SuperOp::Rev16 if prog.ty == SuperType::I16 => emit_un(&mut out, next_val, ty, SsaUnOp::Bswap, a()),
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
            SuperOp::ICmpEq => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::Eq, a(), b()),
            SuperOp::ICmpNe => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::Ne, a(), b()),
            SuperOp::ICmpULt => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::ULt, a(), b()),
            SuperOp::ICmpULe => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::ULe, a(), b()),
            SuperOp::ICmpSLt => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::SLt, a(), b()),
            SuperOp::ICmpSLe => emit_cmp_widened(&mut out, next_val, ty, SsaICmpOp::SLe, a(), b()),
            SuperOp::ICmpEq0 => {
                let c0 = alloc(next_val);
                out.push(SsaNode::ICmpImm { dst: c0, ty, op: SsaICmpOp::Eq, lhs: a(), imm: 0 });
                widen_i8_if_needed(&mut out, next_val, ty, c0)
            }
            SuperOp::ICmpSGe0 => {
                let c0 = alloc(next_val);
                out.push(SsaNode::ICmpImm { dst: c0, ty, op: SsaICmpOp::SGe, lhs: a(), imm: 0 });
                widen_i8_if_needed(&mut out, next_val, ty, c0)
            }

            // ---- Conditional Select, Min/Max ----
            SuperOp::CSel => {
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond: a(), tval: b(), fval: c() });
                d
            }
            SuperOp::CSInc => {
                let inc = emit_bin_imm(&mut out, next_val, ty, SsaBinOp::Add, c(), 1);
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond: a(), tval: b(), fval: inc });
                d
            }
            SuperOp::CSInv => {
                let inv = emit_un(&mut out, next_val, ty, SsaUnOp::Not, c());
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond: a(), tval: b(), fval: inv });
                d
            }
            SuperOp::CSNeg => {
                let neg = emit_un(&mut out, next_val, ty, SsaUnOp::Neg, c());
                let d = alloc(next_val);
                out.push(SsaNode::Select { dst: d, ty, cond: a(), tval: b(), fval: neg });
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

            // Ops without a direct `concorde-opt` `Inst` representation fail cleanly to keep SSA lowering 100% sound.
            SuperOp::Cls
            | SuperOp::Popcnt
            | SuperOp::Rev16
            | SuperOp::Rev32
            | SuperOp::Rev64
            | SuperOp::SatAddU
            | SuperOp::SatSubU
            | SuperOp::SatAddS
            | SuperOp::SatSubS
            | SuperOp::VecCnt
            | SuperOp::VecAddv16B
            | SuperOp::VecAddv4S
            | SuperOp::VecPmull => return None,
        };
        regs.push(dst);
    }

    let out_val = *regs.get(prog.out_reg as usize)?;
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
fn widen_i8_if_needed(out: &mut Vec<SsaNode>, nv: &mut u32, ty: SsaTy, c: SsaVal) -> SsaVal {
    if ty == SsaTy::I8 {
        return c;
    }
    let dst = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::ZExt { dst, dst_ty: ty, src_ty: SsaTy::I8, src: c });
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
) -> SsaVal {
    let c = SsaVal(*nv);
    *nv += 1;
    out.push(SsaNode::ICmp { dst: c, ty, op, lhs, rhs });
    widen_i8_if_needed(out, nv, ty, c)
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
    let mut env: HashMap<SsaVal, Val128> = HashMap::with_capacity(live_ins.len() + nodes.len());
    for (&v, &val) in live_ins.iter().zip(inputs.iter()) {
        env.insert(v, val);
    }
    let get = |env: &HashMap<SsaVal, Val128>, v: SsaVal| -> Option<Val128> { env.get(&v).copied() };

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
                let r = eval_prog_cpu(
                    &SuperProg::new(sty, 2, vec![SuperInst::binary(map_bin_op(op), 0, 1)], 2),
                    &[get(&env, lhs)?, get(&env, rhs)?],
                );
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
                };
                let r = eval_prog_cpu(&SuperProg::new(sty, 1, vec![SuperInst::unary(sop, 0)], 1), &[get(&env, src)?]);
                (dst, r)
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

/// Adaptive window-widening schedule for hours-long runs (`4 -> 8 -> 12 -> 16 -> 24` ops).
pub const DEFAULT_WINDOW_TIERS: &[usize] = &[4, 8, 12, 16, 24];

/// Configuration for [`PortfolioRunner`].
#[derive(Clone, Debug)]
pub struct PortfolioCfg {
    pub budget: BudgetSpec,
    /// Optional persistent Lemma DB file (`~/.cache/concorde/superopt_lemmas.db` or `--superopt-cache`).
    pub cache_path: Option<PathBuf>,
    /// Enable live Apple Silicon `MAP_JIT` cycle-counter hardware oracle (`--superopt-oracle`).
    pub enable_oracle: bool,
    /// Print live periodic stderr progress updates (`--superopt-progress`).
    pub progress: bool,
    /// Enable Metal GPU 262k-candidate evaluator when available.
    pub use_gpu: bool,
    /// Optimize for ARM64 code size instead of Apple Silicon critical-path latency.
    pub prefer_size: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Periodic Lemma DB checkpoint cadence in seconds (default 30s).
    pub checkpoint_interval_secs: u64,
    /// CDCL SAT conflict budget per equivalence query.
    pub sat_conflict_budget: u32,
    /// Adaptive window-widening tiers (`4 -> 8 -> 12 -> 16 -> 24`).
    pub window_tiers: Vec<usize>,
}

impl Default for PortfolioCfg {
    fn default() -> Self {
        Self {
            budget: BudgetSpec::from_ms(500),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            use_gpu: true,
            prefer_size: false,
            seed: 0xC0C0_DE57_2026_0065,
            checkpoint_interval_secs: 30,
            sat_conflict_budget: 20_000,
            window_tiers: DEFAULT_WINDOW_TIERS.to_vec(),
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
    pub obs_equiv_rewrites: usize,
    pub mcts_rewrites: usize,
    pub stoke_rewrites: usize,
    pub synth_rewrites: usize,
    pub sat_proven: usize,
    pub sat_counterexamples: usize,
    pub oracle_evals: usize,
    pub oracle_wins: usize,
    pub lemmas_learned: usize,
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
        format!(
            "cones={}/{} improved={} sites={} proven={} ce={} lemmas={} (hits={} eg={} obs={} mcts={} stoke={} synth={} oracle={}/{}) max_win={} cycles={} gain=-{:.1}% ({}ms{})",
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
}

/// Live Wave 65 engine suite uniting all 8 concrete SOTA engines:
/// `LemmaDb` + `CheckpointManager` + `egraph` + `obs_equiv` + `synth` + `mcts` + `stoke_pt` +
/// `prover` (128-op CEGIS SAT) + `BenchOracle` (live Apple Silicon `MAP_JIT` `cntvct_el0`).
pub struct ConcretePortfolioEngines {
    pub db: LemmaDb,
    pub checkpoint: CheckpointManager,
    pub learned_lemmas: Vec<LearnedLemma>,
    pub oracle: Option<BenchOracle>,
    pub prefer_size: bool,
    pub sat_conflict_budget: u32,
    pub max_ops: usize,
}

impl ConcretePortfolioEngines {
    pub fn from_cfg(cfg: &PortfolioCfg) -> Self {
        let db = match &cfg.cache_path {
            Some(p) => LemmaDb::load_or_empty(p).unwrap_or_default(),
            None => LemmaDb::new(),
        };
        let checkpoint = CheckpointManager::new(
            cfg.cache_path.clone(),
            Duration::from_secs(cfg.checkpoint_interval_secs.max(1)),
        );
        // Seed E-Graph learned lemmas from all previously proven Lemma DB entries (cross-run compounding!).
        let mut learned_lemmas = Vec::new();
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
        let oracle = if cfg.enable_oracle && is_hardware_oracle_supported() {
            let mut ocfg = OracleConfig::fast();
            ocfg.prefer_size = cfg.prefer_size;
            Some(BenchOracle::new(ocfg))
        } else {
            None
        };
        let max_ops = cfg.window_tiers.iter().copied().max().unwrap_or(12).clamp(4, MAX_SUPER_OPS);
        Self {
            db,
            checkpoint,
            learned_lemmas,
            oracle,
            prefer_size: cfg.prefer_size,
            sat_conflict_budget: cfg.sat_conflict_budget,
            max_ops,
        }
    }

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
        self.db
            .lookup_and_hit(&cone.orig, self.prefer_size)
            .filter(|e| e.proven)
            .map(|e| e.opt.clone())
    }

    fn run_egraph(&mut self, prog: &SuperProg, cost_model: AppleCostModel, budget: Duration) -> Option<SuperProg> {
        let ms = (budget.as_millis() as u64).max(1);
        let cfg = if ms <= 8 { SaturationCfg::fast() } else { SaturationCfg::deep(ms) };
        let (best, _st) = egraph::optimize_prog(prog, cost_model, &cfg, &self.learned_lemmas);
        if best != *prog { Some(best) } else { None }
    }

    fn run_obs_equiv(&mut self, prog: &SuperProg, bank: &VecBank, budget: Duration) -> Vec<SuperProg> {
        let mut local_bank = bank.clone();
        let cfg = ObsEquivCfg {
            budget_ms: (budget.as_millis() as u64).max(1),
            max_ops: self.max_ops.min(12),
            max_depth: 4,
            cost_model: AppleCostModel::new(self.prefer_size),
            sat_conflict_budget: self.sat_conflict_budget,
            ..ObsEquivCfg::default()
        };
        let rep = search_obs_equiv(prog, &mut local_bank, &cfg);
        rep.best.into_iter().map(|(p, _)| p).collect()
    }

    fn run_mcts(&mut self, prog: &SuperProg, bank: &VecBank, budget: Duration, seed: u64) -> Vec<SuperProg> {
        let mut local_bank = bank.clone();
        let cfg = MctsCfg {
            budget_ms: (budget.as_millis() as u64).max(1),
            max_ops: self.max_ops.min(16),
            seed,
            cost_model: AppleCostModel::new(self.prefer_size),
            sat_conflict_budget: self.sat_conflict_budget,
            ..MctsCfg::default()
        };
        let rep = search_mcts(prog, &mut local_bank, cfg);
        rep.best.into_iter().map(|(p, _)| p).collect()
    }

    fn run_stoke_pt(&mut self, prog: &SuperProg, bank: &VecBank, budget: Duration, seed: u64) -> Vec<SuperProg> {
        let mut local_bank = bank.clone();
        let cfg = StokePtCfg {
            budget_ms: (budget.as_millis() as u64).max(1),
            max_ops: self.max_ops,
            seed,
            cost_model: AppleCostModel::new(self.prefer_size),
            sat_conflict_budget: self.sat_conflict_budget,
            ..StokePtCfg::default()
        };
        let rep = search_stoke_pt(prog, &mut local_bank, cfg);
        rep.best.into_iter().map(|(p, _)| p).collect()
    }

    fn run_const_synth(&mut self, prog: &SuperProg, bank: &VecBank) -> Vec<SuperProg> {
        let mut local_bank = bank.clone();
        let rep = synthesize_algebraic(
            prog,
            &mut local_bank,
            AppleCostModel::new(self.prefer_size),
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
        if self.learned_lemmas.len() >= 512 {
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
        let entry = LemmaEntry::new(orig.clone(), best.clone(), self.prefer_size, Self::source_for(engine), true);
        self.db.insert_if_better(entry);
    }

    fn checkpoint_db(&mut self) {
        let _ = self.checkpoint.maybe_flush(&mut self.db);
    }
}

/// Top-level live entrypoint running the full Wave 65 SOTA superoptimization portfolio over extracted SSA functions,
/// wiring `SIGINT` graceful stop, persistent `LemmaDb` checkpoints, E-Graph, Obs-Equiv, MCTS, Parallel Tempering STOKE,
/// Algebraic Synth, 128-op CEGIS SAT Prover, and Apple Silicon `MAP_JIT` Hardware Oracle.
pub fn run_portfolio_live(fns: &[SsaFnView], cfg: PortfolioCfg) -> (Vec<SsaConePatch>, PortfolioStats) {
    // Install async-signal-safe SIGINT handler for multi-second / hours-long / infinite runs.
    let long_run = matches!(cfg.budget, BudgetSpec::Infinite)
        || matches!(cfg.budget, BudgetSpec::Duration(d) if d >= Duration::from_secs(5));
    let mut engines = ConcretePortfolioEngines::from_cfg(&cfg);
    let stop_flag = AtomicBool::new(false);
    if long_run {
        crate::lemma_db::install_sigint_handler();
    }
    let runner = PortfolioRunner::new(cfg);
    let (patches, mut stats) = runner.run(fns, &mut engines, if long_run { Some(&stop_flag) } else { None });
    if crate::lemma_db::stop_requested() {
        stats.stopped_by_sigint = true;
    }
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

        let cost_model = AppleCostModel::new(self.cfg.prefer_size);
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
        let mut active_cones: Vec<HotCone> = Vec::new();
        let mut banks: Vec<VecBank> = Vec::new();

        // Adaptive window-widening tiers: start fast on small cones (4 -> 8 ops), then widen up to 24 ops as budget allows!
        let mut tier_idx = 0usize;
        let mut cycle = 0usize;

        while !stopped(stop_flag, self.cfg.budget, start, &mut stats) {
            let tier_ops = tiers[tier_idx.min(tiers.len() - 1)];
            let need_extract = tier_idx == 0 || (tier_idx < tiers.len() && tier_ops > stats.max_window_reached);
            if need_extract {
                active_cones = extract_hot_cones(fns, tier_ops, cost_model);
                stats.max_window_reached = stats.max_window_reached.max(tier_ops);
                stats.unique_dags = active_cones.len();
                stats.cones_extracted = active_cones.iter().map(|c| c.sites.len()).sum();
                banks = active_cones
                    .iter()
                    .enumerate()
                    .map(|(i, c)| VecBank::generate_for(&c.orig, 64, self.cfg.seed ^ (i as u64).wrapping_mul(0x9E37_79B9)))
                    .collect();

                // Stage 0 & Stage 1: Instant Lemma DB lookup + Guided E-Graph pass over newly extracted cones.
                for (ci, cone) in active_cones.iter().enumerate() {
                    if stopped(stop_flag, self.cfg.budget, start, &mut stats) {
                        break;
                    }
                    let cur_best = best_by_key
                        .get(&cone.key)
                        .map(|(p, c, _)| (p.clone(), *c))
                        .unwrap_or_else(|| (cone.orig.clone(), cone.orig_cost));

                    // Stage 0: Persistent Lemma DB lookup (verified against current bank + SAT).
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
                                &mut stats,
                            )
                        {
                            stats.lemma_hits += 1;
                        }
                    }

                    // Stage 1: Guided E-Graph Equality Saturation.
                    let eg_budget = self.slice_budget(start, Duration::from_millis(20));
                    let seed_prog = best_by_key.get(&cone.key).map(|(p, _, _)| p).unwrap_or(&cone.orig);
                    if let Some(cand) = engines.run_egraph(seed_prog, cost_model, eg_budget) {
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

            // Stage 2 & Stage 3: UCB1 Bandit over hot cones -> Obs-Equiv -> MCTS -> Parallel Tempering STOKE -> Synth -> Oracle!
            let weights: Vec<u64> = active_cones.iter().map(|c| c.total_weight).collect();
            let mut bandit = ConeBandit::new(&weights);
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
                    && pool.len() >= 2
                {
                    stats.oracle_evals += 1;
                    if let Some(win_idx) = engines.rank_with_oracle(pool, &banks[ci])
                        && let Some(winner) = pool.get(win_idx)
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
            // Refresh totals for live progress ticker.
            self.recompute_cost_totals(&active_cones, &best_by_key, &mut stats);
            reporter.maybe_report(tier_ops, &stats, false);

            // For finite short budgets (e.g. default `-O4` 500ms) where we already completed the widest tier and
            // no longer have significant budget remaining, stop cleanly.
            if self.cfg.budget.is_expired(start) {
                break;
            }
        }

        engines.checkpoint_db();
        self.recompute_cost_totals(&active_cones, &best_by_key, &mut stats);

        // Materialize verified `SsaConePatch`es for every improved canonical cone!
        let mut patches: Vec<SsaConePatch> = Vec::new();
        for (ci, cone) in active_cones.iter().enumerate() {
            let Some((best_prog, best_cost, engine_name)) = best_by_key.get(&cone.key) else {
                continue;
            };
            if !best_cost.is_strictly_better_than(cone.orig_cost) {
                continue;
            }
            for site in &cone.sites {
                let mut next_val = site.live_ins.iter().map(|v| v.0).max().map_or(0, |m| m.saturating_add(1));
                let Some((nodes, out_val)) = lower_prog_to_ssa_nodes(best_prog, &site.live_ins, &mut next_val) else {
                    continue;
                };
                if !verify_lowered_ssa_nodes(&nodes, &site.live_ins, out_val, &banks[ci]) {
                    continue;
                }
                patches.push(SsaConePatch {
                    site: site.clone(),
                    replacement: best_prog.clone(),
                    nodes,
                    out_val,
                    cost_before: cone.orig_cost,
                    cost_after: *best_cost,
                    discovered_by: engine_name,
                });
            }
        }

        stats.sites_patched = patches.len();
        stats.elapsed_ms = start.elapsed().as_millis() as u64;
        reporter.maybe_report(stats.max_window_reached, &stats, true);
        (patches, stats)
    }

    #[inline]
    fn slice_budget(&self, start: Instant, cap: Duration) -> Duration {
        match self.cfg.budget.remaining(start) {
            None => cap,
            Some(rem) => rem.min(cap),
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
        best_by_key: &HashMap<u64, (SuperProg, AppleCost, &'static str)>,
        stats: &mut PortfolioStats,
    ) {
        let mut before = 0u64;
        let mut after = 0u64;
        let mut improved = 0usize;
        for c in cones {
            let b = c.orig_cost.score as u64;
            let a = best_by_key.get(&c.key).map(|(_, cost, _)| cost.score as u64).unwrap_or(b);
            before = before.saturating_add(b);
            after = after.saturating_add(a);
            if a < b {
                improved += 1;
            }
        }
        stats.total_cost_before = before;
        stats.total_cost_after = after;
        stats.cones_improved = improved;
    }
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
        // Loop depth 2 (`weight = 10_000`) comes strictly before loop depth 1 (`weight = 100`).
        assert_eq!(cones[0].max_loop_depth, 2);
        assert_eq!(cones[0].total_weight, 10_000);
        assert_eq!(cones[0].orig.ty, SuperType::I64);
        assert_eq!(cones[1].max_loop_depth, 1);
        assert_eq!(cones[1].orig.ty, SuperType::V128);

        // Verify roundtrip lowering of ARM64-fused `SuperProg` (using `Bic`, `AddLsl`, `Ctz`, `Ubfx`, `Bfi`, `VecBic`, `VecEor3`).
        let scalar_fused = SuperProg::new(
            SuperType::I64,
            3,
            vec![
                SuperInst::binary(SuperOp::Bic, 0, 1),          // r3 = x & !y
                SuperInst::binary(SuperOp::Xor, 0, 3),          // r4 = x ^ (x & !y) == x & y
                SuperInst::shifted(SuperOp::AddLsl, 4, 2, 2),   // r5 = r4 + (z << 2)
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
                    Some(SuperProg::new(
                        SuperType::I64,
                        3,
                        vec![
                            SuperInst::binary(SuperOp::And, 0, 1),
                            SuperInst::shifted(SuperOp::AddLsl, 3, 2, 2),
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
            budget: BudgetSpec::from_ms(120),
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
        let (patches2, stats2) = run_portfolio_live(&[f], PortfolioCfg { budget: BudgetSpec::from_ms(60), ..cfg });
        assert!(!patches2.is_empty());
        assert!(stats2.lemma_hits >= 1, "expected persistent LemmaDb hit on second run: {stats2:?}");
        let _ = std::fs::remove_file(&db_path);
    }
}
