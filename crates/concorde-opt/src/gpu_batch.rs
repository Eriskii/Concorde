//! P1-3: Flat-SoA unified-memory batch IR and Apple Silicon Metal GPU small-function optimizer.
//!
//! ~85% of compiled Rust functions are small and acyclic (`<= 4` basic blocks, `<= 64` SSA values,
//! `<= 64` instructions). Instead of allocating millions of per-function heap `Vec`s on CPU, this
//! module packs eligible functions directly into contiguous Structure-of-Arrays (SoA)
//! `MTLResourceOptions::StorageModeShared` unified-memory buffers (`FlatSsaBatch`) and dispatches
//! three Metal compute kernels (`sccp_const_fold`, `instcombine`, `dce_liveness`) back-to-back in
//! a single `CommandBatch` — 1 GPU thread per function across 10,000+ functions simultaneously.
//!
//! On hosts without a Metal GPU or when `CONCORDE_UNITS` contains `no-gpu`, the exact same
//! `FlatSsaBatch` buffers run through a bit-identical CPU reference implementation.

use std::time::Instant;

use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext};

use crate::ir::{
    AbiReg, Block, BlockId, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp, Phi, SlotId, SsaFn,
    Terminator, Ty, Val,
};

/// Maximum basic blocks per GPU-eligible small acyclic function.
pub const MAX_BLOCKS: usize = 4;
/// Maximum total instructions per GPU-eligible function.
pub const MAX_INSTS: usize = 64;
/// Maximum SSA values per GPU-eligible function (fits liveness + const masks in a single `u64`).
pub const MAX_VALS: usize = 64;
/// Maximum `Phi` nodes per GPU-eligible function.
pub const MAX_PHIS: usize = 16;
/// Maximum incoming predecessor edges per `Phi` node.
pub const MAX_PHI_ARGS: usize = 4;
/// Maximum return values per `Terminator::Ret`.
pub const MAX_RETS: usize = 2;

const INVALID_VAL: u16 = u16::MAX;
const INVALID_BB: u8 = u8::MAX;
const TG_SIZE: usize = 64;

// --- FlatInst opcodes (shared identically between Rust and MSL) ---
const OP_CONST: u8 = 0;
const OP_COPY: u8 = 1;
const OP_PARAM: u8 = 2;
const OP_STACK_ADDR: u8 = 3;
const OP_GLOBAL_ADDR: u8 = 4;
const OP_PARAM_ADDR: u8 = 5;
const OP_INT_BIN: u8 = 6;
const OP_INT_BIN_IMM: u8 = 7;
const OP_INT_UN: u8 = 8;
const OP_ICMP: u8 = 9;
const OP_ICMP_IMM: u8 = 10;
const OP_SELECT: u8 = 11;
const OP_ZEXT: u8 = 12;
const OP_SEXT: u8 = 13;
const OP_TRUNC: u8 = 14;
const OP_BITCAST: u8 = 15;
const OP_PTR_IDX: u8 = 16;
const OP_LOAD: u8 = 17;
const OP_LOAD_IDX: u8 = 18;
const OP_STORE: u8 = 19;
const OP_STORE_IDX: u8 = 20;
const OP_SLOT_LOAD: u8 = 21;
const OP_SLOT_STORE: u8 = 22;

// --- FlatInst flags ---
const INST_FLAG_DEAD: u32 = 1 << 0;
const INST_FLAG_SIDE_EFFECT: u32 = 1 << 1;

// --- FlatPhi flags ---
const PHI_FLAG_DEAD: u8 = 1 << 0;
const PHI_FLAG_FOLDED_CONST: u8 = 1 << 1;

// --- FlatBlock terminator kinds ---
const TERM_JUMP: u8 = 0;
const TERM_BR_IF: u8 = 1;
const TERM_BR_ICMP: u8 = 2;
const TERM_BR_ICMP_IMM: u8 = 3;
const TERM_RET: u8 = 4;
const TERM_TRAP: u8 = 5;
const TERM_UNREACHABLE: u8 = 6;

// --- FlatBlock flags ---
const BB_FLAG_COLD: u8 = 1 << 0;

// --- Compact GlobalKind tag stored in high 32 bits of `FlatInst::aux` ---
const GK_DATA: u32 = 0;
const GK_RODATA: u32 = 1;
const GK_FUNC: u32 = 2;
const GK_EXT_DATA_GOT: u32 = 3;
const GK_TLS: u32 = 4;

/// Per-function descriptor in a [`FlatSsaBatch`] (32 bytes, 4-byte aligned, zero padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatFnDesc {
    pub inst_off: u32,
    pub inst_len: u32,
    pub bb_off: u32,
    pub bb_len: u32,
    pub phi_off: u32,
    pub phi_len: u32,
    pub val_off: u32,
    pub val_len: u32,
}

/// Per-basic-block descriptor in a [`FlatSsaBatch`] (48 bytes, 8-byte aligned, zero padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatBlock {
    pub term_imm: u64,
    pub inst_off: u32,
    pub inst_len: u32,
    pub phi_off: u32,
    pub phi_len: u32,
    pub term_kind: u8,
    pub term_ty: u8,
    pub term_op: u8,
    pub ret_len: u8,
    pub succ0: u8,
    pub succ1: u8,
    pub reachable: u8,
    pub flags: u8,
    pub term_a: u16,
    pub term_b: u16,
    pub ret_vals: [u16; MAX_RETS],
    pub ret_regs: [u16; MAX_RETS],
    pub ret_tys: [u8; MAX_RETS],
    pub loop_depth: u16,
}

/// Flat 32-byte POD instruction (8-byte aligned, zero padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatInst {
    pub imm: u64,
    pub aux: u64,
    pub flags: u32,
    pub dst: u16,
    pub a: u16,
    pub b: u16,
    pub c: u16,
    pub opcode: u8,
    pub subop: u8,
    pub ty: u8,
    pub src_ty: u8,
}

/// Flat 32-byte POD `Phi` node (8-byte aligned, zero implicit padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatPhi {
    pub folded_const: u64,
    pub arg_val: [u16; MAX_PHI_ARGS],
    pub pred_bb: [u8; MAX_PHI_ARGS],
    pub dst: u16,
    pub ty: u8,
    pub n_args: u8,
    pub flags: u8,
    pub _pad: [u8; 7],
}

/// Per-function optimization counters emitted by the GPU/CPU passes (24 bytes, zero padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatOptStats {
    pub consts_folded: u32,
    pub insts_simplified: u32,
    pub insts_killed: u32,
    pub branches_folded: u32,
    pub phis_folded: u32,
    pub changed: u32,
}

const _: () = {
    assert!(std::mem::size_of::<FlatFnDesc>() == 32);
    assert!(std::mem::size_of::<FlatBlock>() == 48);
    assert!(std::mem::size_of::<FlatInst>() == 32);
    assert!(std::mem::size_of::<FlatPhi>() == 32);
    assert!(std::mem::size_of::<FlatOptStats>() == 24);
};

/// Summary telemetry for a batched small-function optimization run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuBatchReport {
    pub total_fns: usize,
    pub eligible_fns: usize,
    pub used_gpu: bool,
    pub pack_ms: f64,
    pub exec_ms: f64,
    pub unpack_ms: f64,
    pub total_ms: f64,
    pub consts_folded: u64,
    pub insts_simplified: u64,
    pub insts_killed: u64,
    pub branches_folded: u64,
    pub phis_folded: u64,
    pub fns_changed: u64,
}

/// Unified-memory SoA container holding a batch of eligible small acyclic functions.
///
/// Backed by `concorde_gpu::GpuBuffer<T>` (`MTLStorageModeShared` on Apple Silicon — zero
/// CPU<->GPU copy; 16-KiB page-aligned host memory on host-only fallback contexts).
pub struct FlatSsaBatch {
    pub fns: GpuBuffer<FlatFnDesc>,
    pub blocks: GpuBuffer<FlatBlock>,
    pub insts: GpuBuffer<FlatInst>,
    pub phis: GpuBuffer<FlatPhi>,
    pub val_tys: GpuBuffer<u8>,
    pub stats: GpuBuffer<FlatOptStats>,
    /// Indices into the caller's `&mut [SsaFn]` slice corresponding to `fns[0..num_fns]`.
    pub orig_indices: Vec<usize>,
}

impl FlatSsaBatch {
    /// Number of packed eligible functions in this batch.
    #[inline]
    pub fn num_fns(&self) -> usize {
        self.orig_indices.len()
    }

    /// True if zero eligible functions were packed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.orig_indices.is_empty()
    }

    /// Sums per-function counters from `self.stats`.
    pub fn aggregate_stats(&self) -> (u64, u64, u64, u64, u64, u64) {
        let mut cf = 0u64;
        let mut simp = 0u64;
        let mut kill = 0u64;
        let mut br = 0u64;
        let mut phi = 0u64;
        let mut chg = 0u64;
        for s in self.stats.as_slice() {
            cf += s.consts_folded as u64;
            simp += s.insts_simplified as u64;
            kill += s.insts_killed as u64;
            br += s.branches_folded as u64;
            phi += s.phis_folded as u64;
            chg += u64::from(s.changed != 0);
        }
        (cf, simp, kill, br, phi, chg)
    }
}

/// Metal library specification for the P1-3 small-function optimizer kernels.
pub const SPEC: LibrarySpec<'static> = LibrarySpec {
    label: "concorde-opt/gpu_batch",
    sources: &[("gpu_batch.metal", GPU_BATCH_METAL)],
    kernels: &["sccp_const_fold", "instcombine", "dce_liveness"],
};

/// Registers the P1-3 Metal compute kernels lazily with `ctx`. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&[SPEC])
}

/// Returns `false` when `CONCORDE_UNITS` disables GPU execution (`no-gpu`).
pub fn gpu_enabled() -> bool {
    if !concorde_cpu::Capabilities::global().has_gpu() {
        return false;
    }
    match std::env::var("CONCORDE_UNITS") {
        Ok(val) => !val.split(',').any(|tok| tok.trim() == "no-gpu"),
        Err(_) => true,
    }
}

// --- Enum encoding helpers ---

#[inline]
fn encode_ty(ty: Ty) -> u8 {
    ty as u8
}

#[inline]
fn decode_ty(code: u8) -> Ty {
    match code {
        0 => Ty::I8,
        1 => Ty::I16,
        2 => Ty::I32,
        3 => Ty::I64,
        4 => Ty::I128,
        5 => Ty::F32,
        6 => Ty::F64,
        7 => Ty::Ptr,
        8 => Ty::V128,
        _ => Ty::I64,
    }
}

#[inline]
fn ty_is_scalar_gpr(code: u8) -> bool {
    matches!(code, 0 | 1 | 2 | 3 | 7)
}

#[inline]
fn ty_bits(code: u8) -> u32 {
    match code {
        0 => 8,
        1 => 16,
        2 | 5 => 32,
        _ => 64,
    }
}

#[inline]
fn ty_mask(code: u8) -> u64 {
    match code {
        0 => 0xFF,
        1 => 0xFFFF,
        2 | 5 => 0xFFFF_FFFF,
        _ => u64::MAX,
    }
}

#[inline]
fn encode_abi_reg(reg: AbiReg) -> Option<u16> {
    match reg {
        AbiReg::Gpr(r) => Some(r as u16),
        AbiReg::GprSext(r) => Some(0x0100 | (r as u16)),
        AbiReg::Fpr(r) => Some(0x0200 | (r as u16)),
        AbiReg::Stack { off, packed } if off < 0x3FFF => {
            let p = if packed { 0x4000 } else { 0 };
            Some(0x8000 | p | (off as u16))
        }
        AbiReg::Stack { .. } => None,
    }
}

#[inline]
fn decode_abi_reg(code: u16) -> AbiReg {
    if code & 0x8000 != 0 {
        let packed = (code & 0x4000) != 0;
        let off = (code & 0x3FFF) as u32;
        AbiReg::Stack { off, packed }
    } else {
        match code >> 8 {
            0 => AbiReg::Gpr((code & 0xFF) as u8),
            1 => AbiReg::GprSext((code & 0xFF) as u8),
            _ => AbiReg::Fpr((code & 0xFF) as u8),
        }
    }
}

#[inline]
fn encode_int_bin(op: IntBinOp) -> u8 {
    match op {
        IntBinOp::Add => 0,
        IntBinOp::Sub => 1,
        IntBinOp::Mul => 2,
        IntBinOp::UDiv => 3,
        IntBinOp::SDiv => 4,
        IntBinOp::URem => 5,
        IntBinOp::SRem => 6,
        IntBinOp::And => 7,
        IntBinOp::Or => 8,
        IntBinOp::Xor => 9,
        IntBinOp::Shl => 10,
        IntBinOp::LShr => 11,
        IntBinOp::AShr => 12,
        IntBinOp::MulHU => 13,
        IntBinOp::MulHS => 14,
        IntBinOp::Ror => 15,
    }
}

#[inline]
fn decode_int_bin(code: u8) -> IntBinOp {
    match code {
        0 => IntBinOp::Add,
        1 => IntBinOp::Sub,
        2 => IntBinOp::Mul,
        3 => IntBinOp::UDiv,
        4 => IntBinOp::SDiv,
        5 => IntBinOp::URem,
        6 => IntBinOp::SRem,
        7 => IntBinOp::And,
        8 => IntBinOp::Or,
        9 => IntBinOp::Xor,
        10 => IntBinOp::Shl,
        11 => IntBinOp::LShr,
        12 => IntBinOp::AShr,
        13 => IntBinOp::MulHU,
        14 => IntBinOp::MulHS,
        _ => IntBinOp::Ror,
    }
}

#[inline]
fn encode_int_un(op: IntUnOp) -> u8 {
    match op {
        IntUnOp::Neg => 0,
        IntUnOp::Not => 1,
        IntUnOp::Clz => 2,
        IntUnOp::Rbit => 3,
        IntUnOp::Bswap => 4,
        IntUnOp::Popcnt => 5,
    }
}

#[inline]
fn decode_int_un(code: u8) -> IntUnOp {
    match code {
        0 => IntUnOp::Neg,
        1 => IntUnOp::Not,
        2 => IntUnOp::Clz,
        3 => IntUnOp::Rbit,
        4 => IntUnOp::Bswap,
        _ => IntUnOp::Popcnt,
    }
}

#[inline]
fn encode_icmp(op: ICmpOp) -> u8 {
    match op {
        ICmpOp::Eq => 0,
        ICmpOp::Ne => 1,
        ICmpOp::ULt => 2,
        ICmpOp::ULe => 3,
        ICmpOp::UGt => 4,
        ICmpOp::UGe => 5,
        ICmpOp::SLt => 6,
        ICmpOp::SLe => 7,
        ICmpOp::SGt => 8,
        ICmpOp::SGe => 9,
    }
}

#[inline]
fn decode_icmp(code: u8) -> ICmpOp {
    match code {
        0 => ICmpOp::Eq,
        1 => ICmpOp::Ne,
        2 => ICmpOp::ULt,
        3 => ICmpOp::ULe,
        4 => ICmpOp::UGt,
        5 => ICmpOp::UGe,
        6 => ICmpOp::SLt,
        7 => ICmpOp::SLe,
        8 => ICmpOp::SGt,
        _ => ICmpOp::SGe,
    }
}

#[inline]
fn encode_global_kind(kind: GlobalKind) -> u64 {
    let (tag, id) = match kind {
        GlobalKind::Data(x) => (GK_DATA, x),
        GlobalKind::Rodata(x) => (GK_RODATA, x),
        GlobalKind::Func(x) => (GK_FUNC, x),
        GlobalKind::ExtDataGot(x) => (GK_EXT_DATA_GOT, x),
        GlobalKind::Tls(x) => (GK_TLS, x),
    };
    ((tag as u64) << 32) | (id as u64)
}

#[inline]
fn decode_global_kind(aux: u64) -> GlobalKind {
    let tag = (aux >> 32) as u32;
    let id = aux as u32;
    match tag {
        GK_DATA => GlobalKind::Data(id),
        GK_RODATA => GlobalKind::Rodata(id),
        GK_FUNC => GlobalKind::Func(id),
        GK_EXT_DATA_GOT => GlobalKind::ExtDataGot(id),
        _ => GlobalKind::Tls(id),
    }
}

/// Checks whether a single `Inst` is representable in the GPU Flat-SoA IR.
fn inst_eligible(inst: &Inst) -> bool {
    match *inst {
        Inst::Const { ty, .. } | Inst::Copy { ty, .. } => ty.is_scalar_gpr() || ty.is_float(),
        Inst::Param { ty, reg, .. } => {
            (ty.is_scalar_gpr() || ty.is_float()) && encode_abi_reg(reg).is_some()
        }
        Inst::StackAddr { .. } | Inst::GlobalAddr { .. } | Inst::ParamAddr { .. } => true,
        Inst::IntBin { ty, .. } | Inst::IntBinImm { ty, .. } | Inst::IntUn { ty, .. } => {
            ty.is_scalar_gpr()
        }
        Inst::ICmp { ty, .. } | Inst::ICmpImm { ty, .. } => ty.is_scalar_gpr(),
        Inst::Select { ty, .. } => ty.is_scalar_gpr() || ty.is_float(),
        Inst::ZExt { dst_ty, src_ty, .. }
        | Inst::SExt { dst_ty, src_ty, .. }
        | Inst::Trunc { dst_ty, src_ty, .. } => dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr(),
        Inst::Bitcast { dst_ty, .. } => dst_ty.is_scalar_gpr() || dst_ty.is_float(),
        Inst::PtrIdx { .. } => true,
        Inst::Load { ty, .. }
        | Inst::LoadIdx { ty, .. }
        | Inst::Store { ty, .. }
        | Inst::StoreIdx { ty, .. }
        | Inst::SlotLoad { ty, .. }
        | Inst::SlotStore { ty, .. } => ty.is_scalar_gpr() || ty.is_float(),
        _ => false,
    }
}

/// Checks whether a `Terminator` is representable and strictly forward-DAG (`succ > bb_idx`).
fn term_eligible(term: &Terminator, bb_idx: usize, n_blocks: usize) -> bool {
    match term {
        Terminator::Jump(b) => {
            let s = b.index();
            s > bb_idx && s < n_blocks
        }
        Terminator::BrIf { then_bb, else_bb, .. } => {
            let t = then_bb.index();
            let e = else_bb.index();
            t > bb_idx && t < n_blocks && e > bb_idx && e < n_blocks
        }
        Terminator::BrICmp { ty, then_bb, else_bb, .. }
        | Terminator::BrICmpImm { ty, then_bb, else_bb, .. } => {
            let t = then_bb.index();
            let e = else_bb.index();
            ty.is_scalar_gpr() && t > bb_idx && t < n_blocks && e > bb_idx && e < n_blocks
        }
        Terminator::Ret(vals) => {
            vals.len() <= MAX_RETS
                && vals.iter().all(|&(reg, ty, _)| {
                    (ty.is_scalar_gpr() || ty.is_float()) && encode_abi_reg(reg).is_some()
                })
        }
        Terminator::Trap | Terminator::Unreachable => true,
        Terminator::Switch { .. } | Terminator::TailCall { .. } => false,
    }
}

/// Returns `true` if `f` is a small, strictly-acyclic function eligible for P1-3 GPU batching.
pub fn is_eligible(f: &SsaFn) -> bool {
    let n_blocks = f.blocks.len();
    if n_blocks == 0 || n_blocks > MAX_BLOCKS {
        return false;
    }
    let n_vals = f.val_ty.len();
    if n_vals == 0 || n_vals > MAX_VALS {
        return false;
    }
    let mut total_insts = 0usize;
    let mut total_phis = 0usize;
    for (bb_idx, bb) in f.blocks.iter().enumerate() {
        total_insts += bb.insts.len();
        total_phis += bb.phis.len();
        if total_insts > MAX_INSTS || total_phis > MAX_PHIS {
            return false;
        }
        if !term_eligible(&bb.term, bb_idx, n_blocks) {
            return false;
        }
        for phi in &bb.phis {
            if phi.args.len() > MAX_PHI_ARGS || (!phi.ty.is_scalar_gpr() && !phi.ty.is_float()) {
                return false;
            }
            if phi.dst.index() >= n_vals {
                return false;
            }
            for &(pred, v) in &phi.args {
                if pred.index() >= bb_idx || v.index() >= n_vals {
                    return false;
                }
            }
        }
        for inst in &bb.insts {
            if !inst_eligible(inst) {
                return false;
            }
            let mut ok = true;
            inst.for_each_def(|v| {
                if v.index() >= n_vals {
                    ok = false;
                }
            });
            inst.for_each_use(|v| {
                if v.index() >= n_vals {
                    ok = false;
                }
            });
            if !ok {
                return false;
            }
        }
        let mut ok = true;
        bb.term.for_each_use(|v| {
            if v.index() >= n_vals {
                ok = false;
            }
        });
        if !ok {
            return false;
        }
    }
    true
}

fn pack_inst(inst: &Inst) -> FlatInst {
    let mut fi = FlatInst {
        imm: 0,
        aux: 0,
        flags: if inst.has_side_effects() { INST_FLAG_SIDE_EFFECT } else { 0 },
        dst: INVALID_VAL,
        a: INVALID_VAL,
        b: INVALID_VAL,
        c: INVALID_VAL,
        opcode: 0,
        subop: 0,
        ty: 0,
        src_ty: 0,
    };
    match *inst {
        Inst::Const { dst, ty, val } => {
            fi.opcode = OP_CONST;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.imm = val;
        }
        Inst::Copy { dst, ty, src } => {
            fi.opcode = OP_COPY;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = src.0 as u16;
        }
        Inst::Param { dst, ty, reg } => {
            fi.opcode = OP_PARAM;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.aux = encode_abi_reg(reg).unwrap_or(0) as u64;
        }
        Inst::StackAddr { dst, slot, off } => {
            fi.opcode = OP_STACK_ADDR;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(Ty::Ptr);
            fi.imm = off as i64 as u64;
            fi.aux = slot.0 as u64;
        }
        Inst::GlobalAddr { dst, kind } => {
            fi.opcode = OP_GLOBAL_ADDR;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(Ty::Ptr);
            fi.aux = encode_global_kind(kind);
        }
        Inst::ParamAddr { dst, off } => {
            fi.opcode = OP_PARAM_ADDR;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(Ty::Ptr);
            fi.imm = off as u64;
        }
        Inst::IntBin { dst, ty, op, lhs, rhs } => {
            fi.opcode = OP_INT_BIN;
            fi.subop = encode_int_bin(op);
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = lhs.0 as u16;
            fi.b = rhs.0 as u16;
        }
        Inst::IntBinImm { dst, ty, op, lhs, imm } => {
            fi.opcode = OP_INT_BIN_IMM;
            fi.subop = encode_int_bin(op);
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = lhs.0 as u16;
            fi.imm = imm;
            if op.may_trap_by(ty, imm) {
                fi.flags |= INST_FLAG_SIDE_EFFECT;
            }
        }
        Inst::IntUn { dst, ty, op, src } => {
            fi.opcode = OP_INT_UN;
            fi.subop = encode_int_un(op);
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = src.0 as u16;
        }
        Inst::ICmp { dst, ty, op, lhs, rhs } => {
            fi.opcode = OP_ICMP;
            fi.subop = encode_icmp(op);
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = lhs.0 as u16;
            fi.b = rhs.0 as u16;
        }
        Inst::ICmpImm { dst, ty, op, lhs, imm } => {
            fi.opcode = OP_ICMP_IMM;
            fi.subop = encode_icmp(op);
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = lhs.0 as u16;
            fi.imm = imm;
        }
        Inst::Select { dst, ty, cond, tval, fval } => {
            fi.opcode = OP_SELECT;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = cond.0 as u16;
            fi.b = tval.0 as u16;
            fi.c = fval.0 as u16;
        }
        Inst::ZExt { dst, dst_ty, src_ty, src } => {
            fi.opcode = OP_ZEXT;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(dst_ty);
            fi.src_ty = encode_ty(src_ty);
            fi.a = src.0 as u16;
        }
        Inst::SExt { dst, dst_ty, src_ty, src } => {
            fi.opcode = OP_SEXT;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(dst_ty);
            fi.src_ty = encode_ty(src_ty);
            fi.a = src.0 as u16;
        }
        Inst::Trunc { dst, dst_ty, src_ty, src } => {
            fi.opcode = OP_TRUNC;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(dst_ty);
            fi.src_ty = encode_ty(src_ty);
            fi.a = src.0 as u16;
        }
        Inst::Bitcast { dst, dst_ty, src } => {
            fi.opcode = OP_BITCAST;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(dst_ty);
            fi.a = src.0 as u16;
        }
        Inst::PtrIdx { dst, base, idx, scale } => {
            fi.opcode = OP_PTR_IDX;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(Ty::Ptr);
            fi.a = base.0 as u16;
            fi.b = idx.0 as u16;
            fi.subop = scale;
        }
        Inst::Load { dst, ty, ptr, off } => {
            fi.opcode = OP_LOAD;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = ptr.0 as u16;
            fi.imm = off as i64 as u64;
        }
        Inst::LoadIdx { dst, ty, base, idx, scale } => {
            fi.opcode = OP_LOAD_IDX;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = base.0 as u16;
            fi.b = idx.0 as u16;
            fi.subop = scale;
        }
        Inst::Store { ty, ptr, off, val } => {
            fi.opcode = OP_STORE;
            fi.ty = encode_ty(ty);
            fi.a = ptr.0 as u16;
            fi.b = val.0 as u16;
            fi.imm = off as i64 as u64;
        }
        Inst::StoreIdx { ty, base, idx, scale, val } => {
            fi.opcode = OP_STORE_IDX;
            fi.ty = encode_ty(ty);
            fi.a = base.0 as u16;
            fi.b = idx.0 as u16;
            fi.c = val.0 as u16;
            fi.subop = scale;
        }
        Inst::SlotLoad { dst, ty, slot, off } => {
            fi.opcode = OP_SLOT_LOAD;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.aux = slot.0 as u64;
            fi.imm = off as u64;
        }
        Inst::SlotStore { ty, slot, off, val } => {
            fi.opcode = OP_SLOT_STORE;
            fi.ty = encode_ty(ty);
            fi.a = val.0 as u16;
            fi.aux = slot.0 as u64;
            fi.imm = off as u64;
        }
        _ => unreachable!("pack_inst called on ineligible instruction"),
    }
    fi
}

fn unpack_inst(fi: &FlatInst) -> Inst {
    let dst = Val(fi.dst as u32);
    let a = Val(fi.a as u32);
    let b = Val(fi.b as u32);
    let c = Val(fi.c as u32);
    let ty = decode_ty(fi.ty);
    match fi.opcode {
        OP_CONST => Inst::Const { dst, ty, val: fi.imm },
        OP_COPY => Inst::Copy { dst, ty, src: a },
        OP_PARAM => Inst::Param { dst, ty, reg: decode_abi_reg(fi.aux as u16) },
        OP_STACK_ADDR => Inst::StackAddr { dst, slot: SlotId(fi.aux as u32), off: fi.imm as i32 },
        OP_GLOBAL_ADDR => Inst::GlobalAddr { dst, kind: decode_global_kind(fi.aux) },
        OP_PARAM_ADDR => Inst::ParamAddr { dst, off: fi.imm as u32 },
        OP_INT_BIN => Inst::IntBin { dst, ty, op: decode_int_bin(fi.subop), lhs: a, rhs: b },
        OP_INT_BIN_IMM => {
            Inst::IntBinImm { dst, ty, op: decode_int_bin(fi.subop), lhs: a, imm: fi.imm }
        }
        OP_INT_UN => Inst::IntUn { dst, ty, op: decode_int_un(fi.subop), src: a },
        OP_ICMP => Inst::ICmp { dst, ty, op: decode_icmp(fi.subop), lhs: a, rhs: b },
        OP_ICMP_IMM => Inst::ICmpImm { dst, ty, op: decode_icmp(fi.subop), lhs: a, imm: fi.imm },
        OP_SELECT => Inst::Select { dst, ty, cond: a, tval: b, fval: c },
        OP_ZEXT => Inst::ZExt { dst, dst_ty: ty, src_ty: decode_ty(fi.src_ty), src: a },
        OP_SEXT => Inst::SExt { dst, dst_ty: ty, src_ty: decode_ty(fi.src_ty), src: a },
        OP_TRUNC => Inst::Trunc { dst, dst_ty: ty, src_ty: decode_ty(fi.src_ty), src: a },
        OP_BITCAST => Inst::Bitcast { dst, dst_ty: ty, src: a },
        OP_PTR_IDX => Inst::PtrIdx { dst, base: a, idx: b, scale: fi.subop },
        OP_LOAD => Inst::Load { dst, ty, ptr: a, off: fi.imm as i32 },
        OP_LOAD_IDX => Inst::LoadIdx { dst, ty, base: a, idx: b, scale: fi.subop },
        OP_STORE => Inst::Store { ty, ptr: a, off: fi.imm as i32, val: b },
        OP_STORE_IDX => Inst::StoreIdx { ty, base: a, idx: b, scale: fi.subop, val: c },
        OP_SLOT_LOAD => Inst::SlotLoad { dst, ty, slot: SlotId(fi.aux as u32), off: fi.imm as u32 },
        OP_SLOT_STORE => Inst::SlotStore { ty, slot: SlotId(fi.aux as u32), off: fi.imm as u32, val: a },
        _ => unreachable!("invalid FlatInst opcode {}", fi.opcode),
    }
}

/// Packs every eligible small acyclic function in `fns` directly into zero-copy unified-memory
/// SoA `GpuBuffer`s owned by `ctx` (using a single pass to compute exact sizes, then writing
/// straight into `StorageModeShared` memory with zero intermediate heap `Vec`s per function).
pub fn pack_small_fns(ctx: &MetalContext, fns: &[SsaFn]) -> Result<FlatSsaBatch, String> {
    let mut orig_indices = Vec::new();
    let mut total_blocks = 0usize;
    let mut total_insts = 0usize;
    let mut total_phis = 0usize;
    let mut total_vals = 0usize;

    for (idx, f) in fns.iter().enumerate() {
        if is_eligible(f) {
            orig_indices.push(idx);
            total_blocks += f.blocks.len();
            total_vals += f.val_ty.len();
            for bb in &f.blocks {
                total_insts += bb.insts.len();
                total_phis += bb.phis.len();
            }
        }
    }

    let n_fns = orig_indices.len();
    let mut fn_buf = ctx.alloc_buffer::<FlatFnDesc>(n_fns.max(1))?;
    let mut bb_buf = ctx.alloc_buffer::<FlatBlock>(total_blocks.max(1))?;
    let mut inst_buf = ctx.alloc_buffer::<FlatInst>(total_insts.max(1))?;
    let mut phi_buf = ctx.alloc_buffer::<FlatPhi>(total_phis.max(1))?;
    let mut val_buf = ctx.alloc_buffer::<u8>(total_vals.max(1))?;
    let mut stat_buf = ctx.alloc_zeroed::<FlatOptStats>(n_fns.max(1))?;
    fn_buf.truncate(n_fns);
    bb_buf.truncate(total_blocks);
    inst_buf.truncate(total_insts);
    phi_buf.truncate(total_phis);
    val_buf.truncate(total_vals);
    stat_buf.truncate(n_fns);

    let fn_s = fn_buf.as_mut_slice();
    let bb_s = bb_buf.as_mut_slice();
    let inst_s = inst_buf.as_mut_slice();
    let phi_s = phi_buf.as_mut_slice();
    let val_s = val_buf.as_mut_slice();

    let mut cur_bb = 0usize;
    let mut cur_inst = 0usize;
    let mut cur_phi = 0usize;
    let mut cur_val = 0usize;

    for (slot, &orig_idx) in orig_indices.iter().enumerate() {
        let f = &fns[orig_idx];
        let fn_bb_off = cur_bb;
        let fn_inst_off = cur_inst;
        let fn_phi_off = cur_phi;
        let fn_val_off = cur_val;

        for &ty in &f.val_ty {
            val_s[cur_val] = encode_ty(ty);
            cur_val += 1;
        }

        for bb in &f.blocks {
            let bb_inst_off = cur_inst;
            for inst in &bb.insts {
                inst_s[cur_inst] = pack_inst(inst);
                cur_inst += 1;
            }
            let bb_phi_off = cur_phi;
            for phi in &bb.phis {
                let mut fp = FlatPhi {
                    folded_const: 0,
                    arg_val: [INVALID_VAL; MAX_PHI_ARGS],
                    pred_bb: [INVALID_BB; MAX_PHI_ARGS],
                    dst: phi.dst.0 as u16,
                    ty: encode_ty(phi.ty),
                    n_args: phi.args.len() as u8,
                    flags: 0,
                    _pad: [0; 7],
                };
                for (k, &(pred, val)) in phi.args.iter().enumerate() {
                    fp.pred_bb[k] = pred.0 as u8;
                    fp.arg_val[k] = val.0 as u16;
                }
                phi_s[cur_phi] = fp;
                cur_phi += 1;
            }

            let mut fb = FlatBlock {
                term_imm: 0,
                inst_off: bb_inst_off as u32,
                inst_len: bb.insts.len() as u32,
                phi_off: bb_phi_off as u32,
                phi_len: bb.phis.len() as u32,
                term_kind: TERM_UNREACHABLE,
                term_ty: 0,
                term_op: 0,
                ret_len: 0,
                succ0: INVALID_BB,
                succ1: INVALID_BB,
                reachable: 1,
                flags: if bb.is_cold { BB_FLAG_COLD } else { 0 },
                term_a: INVALID_VAL,
                term_b: INVALID_VAL,
                ret_vals: [INVALID_VAL; MAX_RETS],
                ret_regs: [0; MAX_RETS],
                ret_tys: [0; MAX_RETS],
                loop_depth: bb.loop_depth,
            };
            match &bb.term {
                Terminator::Jump(target) => {
                    fb.term_kind = TERM_JUMP;
                    fb.succ0 = target.0 as u8;
                }
                Terminator::BrIf { cond, then_bb, else_bb } => {
                    fb.term_kind = TERM_BR_IF;
                    fb.term_a = cond.0 as u16;
                    fb.succ0 = then_bb.0 as u8;
                    fb.succ1 = else_bb.0 as u8;
                }
                Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                    fb.term_kind = TERM_BR_ICMP;
                    fb.term_ty = encode_ty(*ty);
                    fb.term_op = encode_icmp(*op);
                    fb.term_a = lhs.0 as u16;
                    fb.term_b = rhs.0 as u16;
                    fb.succ0 = then_bb.0 as u8;
                    fb.succ1 = else_bb.0 as u8;
                }
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                    fb.term_kind = TERM_BR_ICMP_IMM;
                    fb.term_ty = encode_ty(*ty);
                    fb.term_op = encode_icmp(*op);
                    fb.term_a = lhs.0 as u16;
                    fb.term_imm = *imm;
                    fb.succ0 = then_bb.0 as u8;
                    fb.succ1 = else_bb.0 as u8;
                }
                Terminator::Ret(vals) => {
                    fb.term_kind = TERM_RET;
                    fb.ret_len = vals.len() as u8;
                    for (k, &(reg, ty, v)) in vals.iter().enumerate() {
                        fb.ret_regs[k] = encode_abi_reg(reg).unwrap_or(0);
                        fb.ret_tys[k] = encode_ty(ty);
                        fb.ret_vals[k] = v.0 as u16;
                    }
                }
                Terminator::Trap => fb.term_kind = TERM_TRAP,
                Terminator::Unreachable => fb.term_kind = TERM_UNREACHABLE,
                _ => unreachable!("pack_small_fns saw ineligible terminator"),
            }
            bb_s[cur_bb] = fb;
            cur_bb += 1;
        }

        fn_s[slot] = FlatFnDesc {
            inst_off: fn_inst_off as u32,
            inst_len: (cur_inst - fn_inst_off) as u32,
            bb_off: fn_bb_off as u32,
            bb_len: f.blocks.len() as u32,
            phi_off: fn_phi_off as u32,
            phi_len: (cur_phi - fn_phi_off) as u32,
            val_off: fn_val_off as u32,
            val_len: f.val_ty.len() as u32,
        };
    }

    Ok(FlatSsaBatch {
        fns: fn_buf,
        blocks: bb_buf,
        insts: inst_buf,
        phis: phi_buf,
        val_tys: val_buf,
        stats: stat_buf,
        orig_indices,
    })
}

/// Unpacks an optimized [`FlatSsaBatch`] back into the corresponding `SsaFn`s in-place, pruning
/// dead instructions, dead phis, and unreachable blocks while preserving exact SSA validity.
pub fn unpack_into_fns(batch: &FlatSsaBatch, fns: &mut [SsaFn]) {
    let fn_s = batch.fns.as_slice();
    let bb_s = batch.blocks.as_slice();
    let inst_s = batch.insts.as_slice();
    let phi_s = batch.phis.as_slice();

    for (slot, &orig_idx) in batch.orig_indices.iter().enumerate() {
        let desc = fn_s[slot];
        let bb_base = desc.bb_off as usize;
        let bb_len = desc.bb_len as usize;

        let mut old_to_new = [INVALID_BB; MAX_BLOCKS];
        let mut new_count = 0u8;
        for b in 0..bb_len {
            if bb_s[bb_base + b].reachable != 0 {
                old_to_new[b] = new_count;
                new_count += 1;
            }
        }

        // Compute surviving predecessor bitmasks (indexed by old block id) so pruned branches
        // never leave dangling predecessor entries inside surviving `Phi` nodes.
        let mut pred_mask = [0u8; MAX_BLOCKS];
        for b in 0..bb_len {
            let fb = &bb_s[bb_base + b];
            if fb.reachable == 0 {
                continue;
            }
            match fb.term_kind {
                TERM_JUMP => {
                    if (fb.succ0 as usize) < bb_len {
                        pred_mask[fb.succ0 as usize] |= 1u8 << b;
                    }
                }
                TERM_BR_IF | TERM_BR_ICMP | TERM_BR_ICMP_IMM => {
                    if (fb.succ0 as usize) < bb_len {
                        pred_mask[fb.succ0 as usize] |= 1u8 << b;
                    }
                    if (fb.succ1 as usize) < bb_len {
                        pred_mask[fb.succ1 as usize] |= 1u8 << b;
                    }
                }
                _ => {}
            }
        }

        let mut new_blocks = Vec::with_capacity(new_count as usize);
        for b in 0..bb_len {
            let fb = &bb_s[bb_base + b];
            if fb.reachable == 0 {
                continue;
            }
            let mut phis = Vec::new();
            let mut insts = Vec::new();

            let p0 = fb.phi_off as usize;
            let p1 = p0 + fb.phi_len as usize;
            for fp in &phi_s[p0..p1] {
                if (fp.flags & PHI_FLAG_DEAD) != 0 {
                    continue;
                }
                if (fp.flags & PHI_FLAG_FOLDED_CONST) != 0 {
                    insts.push(Inst::Const {
                        dst: Val(fp.dst as u32),
                        ty: decode_ty(fp.ty),
                        val: fp.folded_const,
                    });
                    continue;
                }
                let mut args = Vec::with_capacity(fp.n_args as usize);
                let mut seen_preds = 0u8;
                for k in 0..(fp.n_args as usize) {
                    let old_p = fp.pred_bb[k] as usize;
                    if old_p < bb_len && (pred_mask[b] & (1u8 << old_p)) != 0 {
                        let bit = 1u8 << old_p;
                        if (seen_preds & bit) == 0 {
                            seen_preds |= bit;
                            args.push((BlockId(old_to_new[old_p] as u32), Val(fp.arg_val[k] as u32)));
                        }
                    }
                }
                phis.push(Phi { dst: Val(fp.dst as u32), ty: decode_ty(fp.ty), args });
            }

            let i0 = fb.inst_off as usize;
            let i1 = i0 + fb.inst_len as usize;
            for fi in &inst_s[i0..i1] {
                if (fi.flags & INST_FLAG_DEAD) != 0 {
                    continue;
                }
                insts.push(unpack_inst(fi));
            }

            let map_bb = |old: u8| BlockId(old_to_new[old as usize] as u32);
            let term = match fb.term_kind {
                TERM_JUMP => Terminator::Jump(map_bb(fb.succ0)),
                TERM_BR_IF => Terminator::BrIf {
                    cond: Val(fb.term_a as u32),
                    then_bb: map_bb(fb.succ0),
                    else_bb: map_bb(fb.succ1),
                },
                TERM_BR_ICMP => Terminator::BrICmp {
                    ty: decode_ty(fb.term_ty),
                    op: decode_icmp(fb.term_op),
                    lhs: Val(fb.term_a as u32),
                    rhs: Val(fb.term_b as u32),
                    then_bb: map_bb(fb.succ0),
                    else_bb: map_bb(fb.succ1),
                },
                TERM_BR_ICMP_IMM => Terminator::BrICmpImm {
                    ty: decode_ty(fb.term_ty),
                    op: decode_icmp(fb.term_op),
                    lhs: Val(fb.term_a as u32),
                    imm: fb.term_imm,
                    then_bb: map_bb(fb.succ0),
                    else_bb: map_bb(fb.succ1),
                },
                TERM_RET => {
                    let mut rets = Vec::with_capacity(fb.ret_len as usize);
                    for k in 0..(fb.ret_len as usize) {
                        rets.push((
                            decode_abi_reg(fb.ret_regs[k]),
                            decode_ty(fb.ret_tys[k]),
                            Val(fb.ret_vals[k] as u32),
                        ));
                    }
                    Terminator::Ret(rets)
                }
                TERM_TRAP => Terminator::Trap,
                _ => Terminator::Unreachable,
            };

            new_blocks.push(Block {
                phis,
                insts,
                term,
                loop_depth: fb.loop_depth,
                is_cold: (fb.flags & BB_FLAG_COLD) != 0,
            });
        }

        fns[orig_idx].blocks = new_blocks;
    }
}

/// Dispatches the 3 Metal compute kernels (`sccp_const_fold`, `instcombine`, `dce_liveness`)
/// back-to-back in a single `CommandBatch` over `batch`. Returns hardware GPU execution time (ms).
pub fn dispatch_gpu(ctx: &mut MetalContext, batch: &mut FlatSsaBatch) -> Result<f64, String> {
    if batch.is_empty() {
        return Ok(0.0);
    }
    if !ctx.has_device() {
        return Err("MetalContext has no GPU device".to_string());
    }
    register(ctx)?;
    let n_fns = batch.num_fns() as u32;
    let cmd = ctx.begin_batch()?;

    for kernel in ["sccp_const_fold", "instcombine", "dce_liveness"] {
        cmd.bind_pipeline(ctx.pipeline(kernel));
        cmd.set_buffer(0, &batch.fns);
        cmd.set_buffer(1, &batch.blocks);
        cmd.set_buffer(2, &batch.insts);
        cmd.set_buffer(3, &batch.phis);
        cmd.set_buffer(4, &batch.val_tys);
        cmd.set_buffer(5, &batch.stats);
        cmd.set_bytes(6, &n_fns);
        cmd.dispatch_threads(batch.num_fns(), TG_SIZE);
    }

    cmd.commit_and_wait()
}

// ============================================================================
// Bit-Exact CPU Reference Oracle (mirrors the 3 MSL kernels 1-for-1)
// ============================================================================

#[inline]
fn cpu_sext_i64(ty: u8, v: u64) -> i64 {
    match ty {
        0 => (v as u8 as i8) as i64,
        1 => (v as u16 as i16) as i64,
        2 => (v as u32 as i32) as i64,
        _ => v as i64,
    }
}

#[inline]
fn cpu_min_signed(ty: u8) -> i64 {
    match ty {
        0 => i8::MIN as i64,
        1 => i16::MIN as i64,
        2 => i32::MIN as i64,
        _ => i64::MIN,
    }
}

fn cpu_eval_int_bin(ty: u8, op: u8, lhs: u64, rhs: u64) -> Option<u64> {
    if !ty_is_scalar_gpr(ty) {
        return None;
    }
    let mask = ty_mask(ty);
    let bits = ty_bits(ty);
    let a = lhs & mask;
    let b = rhs & mask;
    let sh = (b as u32) & (bits - 1);
    let res = match op {
        0 => a.wrapping_add(b),
        1 => a.wrapping_sub(b),
        2 => a.wrapping_mul(b),
        3 => {
            if b == 0 {
                return None;
            }
            a / b
        }
        4 => {
            let sa = cpu_sext_i64(ty, a);
            let sb = cpu_sext_i64(ty, b);
            if sb == 0 || (sa == cpu_min_signed(ty) && sb == -1) {
                return None;
            }
            sa.wrapping_div(sb) as u64
        }
        5 => {
            if b == 0 {
                return None;
            }
            a % b
        }
        6 => {
            let sa = cpu_sext_i64(ty, a);
            let sb = cpu_sext_i64(ty, b);
            if sb == 0 || (sa == cpu_min_signed(ty) && sb == -1) {
                return None;
            }
            sa.wrapping_rem(sb) as u64
        }
        7 => a & b,
        8 => a | b,
        9 => a ^ b,
        10 => a.wrapping_shl(sh),
        11 => a.wrapping_shr(sh),
        12 => (cpu_sext_i64(ty, a).wrapping_shr(sh)) as u64,
        13 => match ty {
            2 => (((a as u32) as u64) * ((b as u32) as u64)) >> 32,
            3 | 7 => (((a as u128) * (b as u128)) >> 64) as u64,
            _ => return None,
        },
        14 => match ty {
            2 => ((((a as u32 as i32) as i64) * ((b as u32 as i32) as i64)) >> 32) as u32 as u64,
            3 | 7 => ((((a as i64) as i128) * ((b as i64) as i128)) >> 64) as u64,
            _ => return None,
        },
        15 => {
            if sh == 0 {
                a
            } else {
                (a >> sh) | (a << (bits - sh))
            }
        }
        _ => return None,
    };
    Some(res & mask)
}

fn cpu_eval_int_un(ty: u8, op: u8, src: u64) -> Option<u64> {
    if !ty_is_scalar_gpr(ty) {
        return None;
    }
    let mask = ty_mask(ty);
    let a = src & mask;
    let res = match op {
        0 => a.wrapping_neg(),
        1 => !a,
        2 => match ty {
            0 => (a as u8).leading_zeros() as u64,
            1 => (a as u16).leading_zeros() as u64,
            2 => (a as u32).leading_zeros() as u64,
            _ => a.leading_zeros() as u64,
        },
        3 => match ty {
            0 => (a as u8).reverse_bits() as u64,
            1 => (a as u16).reverse_bits() as u64,
            2 => (a as u32).reverse_bits() as u64,
            _ => a.reverse_bits(),
        },
        4 => match ty {
            0 => a,
            1 => (a as u16).swap_bytes() as u64,
            2 => (a as u32).swap_bytes() as u64,
            _ => a.swap_bytes(),
        },
        5 => a.count_ones() as u64,
        _ => return None,
    };
    Some(res & mask)
}

fn cpu_eval_icmp(ty: u8, op: u8, lhs: u64, rhs: u64) -> Option<u64> {
    if !ty_is_scalar_gpr(ty) {
        return None;
    }
    let mask = ty_mask(ty);
    let a = lhs & mask;
    let b = rhs & mask;
    let sa = cpu_sext_i64(ty, a);
    let sb = cpu_sext_i64(ty, b);
    let r = match op {
        0 => a == b,
        1 => a != b,
        2 => a < b,
        3 => a <= b,
        4 => a > b,
        5 => a >= b,
        6 => sa < sb,
        7 => sa <= sb,
        8 => sa > sb,
        9 => sa >= sb,
        _ => return None,
    };
    Some(u64::from(r))
}

#[inline]
fn cpu_swap_icmp(op: u8) -> u8 {
    match op {
        0 => 0,
        1 => 1,
        2 => 4,
        3 => 5,
        4 => 2,
        5 => 3,
        6 => 8,
        7 => 9,
        8 => 6,
        _ => 7,
    }
}

#[inline]
fn cpu_resolve_alias(alias: &[u8; MAX_VALS], v: u16) -> u16 {
    if v == INVALID_VAL || (v as usize) >= MAX_VALS {
        return v;
    }
    let a = alias[v as usize];
    if a == INVALID_BB { v } else { a as u16 }
}

fn cpu_rewrite_inst_uses(fi: &mut FlatInst, alias: &[u8; MAX_VALS]) {
    match fi.opcode {
        OP_COPY | OP_INT_BIN_IMM | OP_INT_UN | OP_ICMP_IMM | OP_ZEXT | OP_SEXT | OP_TRUNC
        | OP_BITCAST | OP_LOAD | OP_SLOT_STORE => {
            fi.a = cpu_resolve_alias(alias, fi.a);
        }
        OP_INT_BIN | OP_ICMP | OP_PTR_IDX | OP_LOAD_IDX | OP_STORE => {
            fi.a = cpu_resolve_alias(alias, fi.a);
            fi.b = cpu_resolve_alias(alias, fi.b);
        }
        OP_SELECT | OP_STORE_IDX => {
            fi.a = cpu_resolve_alias(alias, fi.a);
            fi.b = cpu_resolve_alias(alias, fi.b);
            fi.c = cpu_resolve_alias(alias, fi.c);
        }
        _ => {}
    }
}

fn cpu_rewrite_term_uses(fb: &mut FlatBlock, alias: &[u8; MAX_VALS]) {
    match fb.term_kind {
        TERM_BR_IF | TERM_BR_ICMP_IMM => {
            fb.term_a = cpu_resolve_alias(alias, fb.term_a);
        }
        TERM_BR_ICMP => {
            fb.term_a = cpu_resolve_alias(alias, fb.term_a);
            fb.term_b = cpu_resolve_alias(alias, fb.term_b);
        }
        TERM_RET => {
            for k in 0..(fb.ret_len as usize) {
                fb.ret_vals[k] = cpu_resolve_alias(alias, fb.ret_vals[k]);
            }
        }
        _ => {}
    }
}

fn sccp_const_fold_fn_cpu(
    desc: FlatFnDesc,
    blocks: &mut [FlatBlock],
    insts: &mut [FlatInst],
    phis: &mut [FlatPhi],
    val_tys: &[u8],
    stats: &mut FlatOptStats,
) {
    let bb_base = desc.bb_off as usize;
    let bb_len = desc.bb_len as usize;
    let val_base = desc.val_off as usize;
    let mut reach_mask: u8 = 1u8;
    let mut edge_reach = [0u8; MAX_BLOCKS];
    let mut const_mask: u64 = 0u64;
    let mut const_val = [0u64; MAX_VALS];
    let mut alias = [INVALID_BB; MAX_VALS];

    for b in 0..bb_len {
        let is_reach = (reach_mask & (1u8 << b)) != 0;
        blocks[bb_base + b].reachable = u8::from(is_reach);
        if !is_reach {
            continue;
        }

        let p0 = blocks[bb_base + b].phi_off as usize;
        let p1 = p0 + blocks[bb_base + b].phi_len as usize;
        for fp in &mut phis[p0..p1] {
            let mut n_reach = 0u32;
            let mut all_const = true;
            let mut same_const = true;
            let mut first_const = 0u64;
            let mut same_val = true;
            let mut first_val = INVALID_VAL;

            for k in 0..(fp.n_args as usize) {
                let pred = fp.pred_bb[k];
                if pred >= MAX_BLOCKS as u8 || (edge_reach[b] & (1u8 << pred)) == 0 {
                    continue;
                }
                let v = cpu_resolve_alias(&alias, fp.arg_val[k]);
                fp.arg_val[k] = v;
                let v_is_const = v < MAX_VALS as u16 && (const_mask & (1u64 << v)) != 0;
                if n_reach == 0 {
                    first_val = v;
                    if v_is_const {
                        first_const = const_val[v as usize];
                    } else {
                        all_const = false;
                    }
                } else {
                    if v != first_val {
                        same_val = false;
                    }
                    if !v_is_const {
                        all_const = false;
                    } else if all_const && const_val[v as usize] != first_const {
                        same_const = false;
                    }
                }
                n_reach += 1;
            }

            if n_reach > 0 && all_const && same_const {
                fp.flags |= PHI_FLAG_FOLDED_CONST;
                fp.folded_const = first_const;
                const_mask |= 1u64 << fp.dst;
                const_val[fp.dst as usize] = first_const;
                stats.phis_folded += 1;
                stats.changed = 1;
            } else if n_reach > 0 && same_val && first_val != INVALID_VAL {
                alias[fp.dst as usize] = first_val as u8;
                stats.phis_folded += 1;
                stats.changed = 1;
            }
        }

        let i0 = blocks[bb_base + b].inst_off as usize;
        let i1 = i0 + blocks[bb_base + b].inst_len as usize;
        for fi in &mut insts[i0..i1] {
            if (fi.flags & INST_FLAG_DEAD) != 0 {
                continue;
            }
            cpu_rewrite_inst_uses(fi, &alias);

            match fi.opcode {
                OP_CONST => {
                    if ty_is_scalar_gpr(fi.ty) {
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = fi.imm & ty_mask(fi.ty);
                    }
                }
                OP_COPY => {
                    let src = fi.a;
                    if src < MAX_VALS as u16 && (const_mask & (1u64 << src)) != 0 && ty_is_scalar_gpr(fi.ty) {
                        let c = const_val[src as usize] & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.a = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = c;
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    } else if src < MAX_VALS as u16 {
                        alias[fi.dst as usize] = src as u8;
                    }
                }
                OP_INT_BIN => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    let b_c = fi.b < MAX_VALS as u16 && (const_mask & (1u64 << fi.b)) != 0;
                    if a_c && b_c {
                        if let Some(c) =
                            cpu_eval_int_bin(fi.ty, fi.subop, const_val[fi.a as usize], const_val[fi.b as usize])
                        {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.b = INVALID_VAL;
                            fi.imm = c;
                            fi.flags &= !INST_FLAG_SIDE_EFFECT;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_INT_BIN_IMM => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c {
                        if let Some(c) = cpu_eval_int_bin(fi.ty, fi.subop, const_val[fi.a as usize], fi.imm) {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            fi.flags &= !INST_FLAG_SIDE_EFFECT;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_INT_UN => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c {
                        if let Some(c) = cpu_eval_int_un(fi.ty, fi.subop, const_val[fi.a as usize]) {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_ICMP => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    let b_c = fi.b < MAX_VALS as u16 && (const_mask & (1u64 << fi.b)) != 0;
                    if a_c && b_c {
                        if let Some(c) =
                            cpu_eval_icmp(fi.ty, fi.subop, const_val[fi.a as usize], const_val[fi.b as usize])
                        {
                            let dst_ty = val_tys[val_base + fi.dst as usize];
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.ty = dst_ty;
                            fi.a = INVALID_VAL;
                            fi.b = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_ICMP_IMM => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c {
                        if let Some(c) = cpu_eval_icmp(fi.ty, fi.subop, const_val[fi.a as usize], fi.imm) {
                            let dst_ty = val_tys[val_base + fi.dst as usize];
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.ty = dst_ty;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_SELECT => {
                    let cond_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if cond_c {
                        let chosen = if const_val[fi.a as usize] != 0 { fi.b } else { fi.c };
                        if chosen < MAX_VALS as u16
                            && (const_mask & (1u64 << chosen)) != 0
                            && ty_is_scalar_gpr(fi.ty)
                        {
                            let c = const_val[chosen as usize] & ty_mask(fi.ty);
                            fi.opcode = OP_CONST;
                            fi.a = INVALID_VAL;
                            fi.b = INVALID_VAL;
                            fi.c = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                        } else {
                            fi.opcode = OP_COPY;
                            fi.a = chosen;
                            fi.b = INVALID_VAL;
                            fi.c = INVALID_VAL;
                            if chosen < MAX_VALS as u16 {
                                alias[fi.dst as usize] = chosen as u8;
                            }
                        }
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    } else if fi.b == fi.c {
                        let chosen = fi.b;
                        fi.opcode = OP_COPY;
                        fi.a = chosen;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        if chosen < MAX_VALS as u16 {
                            alias[fi.dst as usize] = chosen as u8;
                        }
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    }
                }
                OP_ZEXT | OP_TRUNC => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c && ty_is_scalar_gpr(fi.ty) && ty_is_scalar_gpr(fi.src_ty) {
                        let c = (const_val[fi.a as usize] & ty_mask(fi.src_ty)) & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.src_ty = 0;
                        fi.a = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = c;
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    }
                }
                OP_SEXT => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c && ty_is_scalar_gpr(fi.ty) && ty_is_scalar_gpr(fi.src_ty) {
                        let c = (cpu_sext_i64(fi.src_ty, const_val[fi.a as usize]) as u64) & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.src_ty = 0;
                        fi.a = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = c;
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    }
                }
                OP_BITCAST => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c && ty_is_scalar_gpr(fi.ty) {
                        let c = const_val[fi.a as usize] & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.a = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = c;
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    }
                }
                _ => {}
            }
        }

        let fb = &mut blocks[bb_base + b];
        cpu_rewrite_term_uses(fb, &alias);
        let b_bit = 1u8 << b;
        match fb.term_kind {
            TERM_JUMP => {
                if (fb.succ0 as usize) < bb_len {
                    reach_mask |= 1u8 << fb.succ0;
                    edge_reach[fb.succ0 as usize] |= b_bit;
                }
            }
            TERM_BR_IF => {
                if fb.term_a < MAX_VALS as u16 && (const_mask & (1u64 << fb.term_a)) != 0 {
                    let taken = if const_val[fb.term_a as usize] != 0 { fb.succ0 } else { fb.succ1 };
                    fb.term_kind = TERM_JUMP;
                    fb.term_a = INVALID_VAL;
                    fb.succ0 = taken;
                    fb.succ1 = INVALID_BB;
                    if (taken as usize) < bb_len {
                        reach_mask |= 1u8 << taken;
                        edge_reach[taken as usize] |= b_bit;
                    }
                    stats.branches_folded += 1;
                    stats.changed = 1;
                } else {
                    if (fb.succ0 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ0;
                        edge_reach[fb.succ0 as usize] |= b_bit;
                    }
                    if (fb.succ1 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ1;
                        edge_reach[fb.succ1 as usize] |= b_bit;
                    }
                }
            }
            TERM_BR_ICMP => {
                let a_c = fb.term_a < MAX_VALS as u16 && (const_mask & (1u64 << fb.term_a)) != 0;
                let b_c = fb.term_b < MAX_VALS as u16 && (const_mask & (1u64 << fb.term_b)) != 0;
                if a_c && b_c {
                    if let Some(res) = cpu_eval_icmp(
                        fb.term_ty,
                        fb.term_op,
                        const_val[fb.term_a as usize],
                        const_val[fb.term_b as usize],
                    ) {
                        let taken = if res != 0 { fb.succ0 } else { fb.succ1 };
                        fb.term_kind = TERM_JUMP;
                        fb.term_a = INVALID_VAL;
                        fb.term_b = INVALID_VAL;
                        fb.succ0 = taken;
                        fb.succ1 = INVALID_BB;
                        if (taken as usize) < bb_len {
                            reach_mask |= 1u8 << taken;
                            edge_reach[taken as usize] |= b_bit;
                        }
                        stats.branches_folded += 1;
                        stats.changed = 1;
                    } else {
                        if (fb.succ0 as usize) < bb_len {
                            reach_mask |= 1u8 << fb.succ0;
                            edge_reach[fb.succ0 as usize] |= b_bit;
                        }
                        if (fb.succ1 as usize) < bb_len {
                            reach_mask |= 1u8 << fb.succ1;
                            edge_reach[fb.succ1 as usize] |= b_bit;
                        }
                    }
                } else {
                    if (fb.succ0 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ0;
                        edge_reach[fb.succ0 as usize] |= b_bit;
                    }
                    if (fb.succ1 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ1;
                        edge_reach[fb.succ1 as usize] |= b_bit;
                    }
                }
            }
            TERM_BR_ICMP_IMM => {
                let a_c = fb.term_a < MAX_VALS as u16 && (const_mask & (1u64 << fb.term_a)) != 0;
                if a_c {
                    if let Some(res) =
                        cpu_eval_icmp(fb.term_ty, fb.term_op, const_val[fb.term_a as usize], fb.term_imm)
                    {
                        let taken = if res != 0 { fb.succ0 } else { fb.succ1 };
                        fb.term_kind = TERM_JUMP;
                        fb.term_a = INVALID_VAL;
                        fb.succ0 = taken;
                        fb.succ1 = INVALID_BB;
                        if (taken as usize) < bb_len {
                            reach_mask |= 1u8 << taken;
                            edge_reach[taken as usize] |= b_bit;
                        }
                        stats.branches_folded += 1;
                        stats.changed = 1;
                    } else {
                        if (fb.succ0 as usize) < bb_len {
                            reach_mask |= 1u8 << fb.succ0;
                            edge_reach[fb.succ0 as usize] |= b_bit;
                        }
                        if (fb.succ1 as usize) < bb_len {
                            reach_mask |= 1u8 << fb.succ1;
                            edge_reach[fb.succ1 as usize] |= b_bit;
                        }
                    }
                } else {
                    if (fb.succ0 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ0;
                        edge_reach[fb.succ0 as usize] |= b_bit;
                    }
                    if (fb.succ1 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ1;
                        edge_reach[fb.succ1 as usize] |= b_bit;
                    }
                }
            }
            _ => {}
        }
    }
}

fn instcombine_fn_cpu(
    desc: FlatFnDesc,
    blocks: &mut [FlatBlock],
    insts: &mut [FlatInst],
    phis: &mut [FlatPhi],
    val_tys: &[u8],
    stats: &mut FlatOptStats,
) {
    let bb_base = desc.bb_off as usize;
    let bb_len = desc.bb_len as usize;
    let val_base = desc.val_off as usize;
    let mut const_mask: u64 = 0u64;
    let mut const_val = [0u64; MAX_VALS];
    let mut alias = [INVALID_BB; MAX_VALS];
    let mut un_op = [INVALID_BB; MAX_VALS];
    let mut un_src = [INVALID_BB; MAX_VALS];

    for b in 0..bb_len {
        if blocks[bb_base + b].reachable == 0 {
            continue;
        }
        let p0 = blocks[bb_base + b].phi_off as usize;
        let p1 = p0 + blocks[bb_base + b].phi_len as usize;
        for fp in &mut phis[p0..p1] {
            if (fp.flags & PHI_FLAG_DEAD) != 0 {
                continue;
            }
            if (fp.flags & PHI_FLAG_FOLDED_CONST) != 0 {
                const_mask |= 1u64 << fp.dst;
                const_val[fp.dst as usize] = fp.folded_const;
                continue;
            }
            for k in 0..(fp.n_args as usize) {
                fp.arg_val[k] = cpu_resolve_alias(&alias, fp.arg_val[k]);
            }
        }

        let i0 = blocks[bb_base + b].inst_off as usize;
        let i1 = i0 + blocks[bb_base + b].inst_len as usize;
        for fi in &mut insts[i0..i1] {
            if (fi.flags & INST_FLAG_DEAD) != 0 {
                continue;
            }
            cpu_rewrite_inst_uses(fi, &alias);

            // Commutative IntBin with constant operand -> canonical IntBinImm.
            if fi.opcode == OP_INT_BIN && ty_is_scalar_gpr(fi.ty) {
                let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                let b_c = fi.b < MAX_VALS as u16 && (const_mask & (1u64 << fi.b)) != 0;
                let is_comm = matches!(fi.subop, 0 | 2 | 7 | 8 | 9);
                if b_c && !a_c {
                    let imm = const_val[fi.b as usize] & ty_mask(fi.ty);
                    let traps = match fi.subop {
                        3 | 5 => imm == 0,
                        4 | 6 => imm == 0 || imm == ty_mask(fi.ty),
                        _ => false,
                    };
                    fi.opcode = OP_INT_BIN_IMM;
                    fi.b = INVALID_VAL;
                    fi.imm = imm;
                    if !traps {
                        fi.flags &= !INST_FLAG_SIDE_EFFECT;
                    }
                    stats.insts_simplified += 1;
                    stats.changed = 1;
                } else if a_c && !b_c && is_comm {
                    let imm = const_val[fi.a as usize] & ty_mask(fi.ty);
                    fi.opcode = OP_INT_BIN_IMM;
                    fi.a = fi.b;
                    fi.b = INVALID_VAL;
                    fi.imm = imm;
                    fi.flags &= !INST_FLAG_SIDE_EFFECT;
                    stats.insts_simplified += 1;
                    stats.changed = 1;
                }
            }

            // ICmp with constant operand -> canonical ICmpImm.
            if fi.opcode == OP_ICMP && ty_is_scalar_gpr(fi.ty) {
                let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                let b_c = fi.b < MAX_VALS as u16 && (const_mask & (1u64 << fi.b)) != 0;
                if b_c && !a_c {
                    fi.opcode = OP_ICMP_IMM;
                    fi.imm = const_val[fi.b as usize] & ty_mask(fi.ty);
                    fi.b = INVALID_VAL;
                    stats.insts_simplified += 1;
                    stats.changed = 1;
                } else if a_c && !b_c {
                    fi.opcode = OP_ICMP_IMM;
                    fi.subop = cpu_swap_icmp(fi.subop);
                    fi.imm = const_val[fi.a as usize] & ty_mask(fi.ty);
                    fi.a = fi.b;
                    fi.b = INVALID_VAL;
                    stats.insts_simplified += 1;
                    stats.changed = 1;
                }
            }

            // Algebraic simplifications.
            match fi.opcode {
                OP_CONST => {
                    if ty_is_scalar_gpr(fi.ty) {
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = fi.imm & ty_mask(fi.ty);
                    }
                }
                OP_COPY => {
                    if fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0 && ty_is_scalar_gpr(fi.ty) {
                        let c = const_val[fi.a as usize] & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.a = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = c;
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    } else if fi.a < MAX_VALS as u16 {
                        alias[fi.dst as usize] = fi.a as u8;
                    }
                }
                OP_INT_BIN if fi.a == fi.b && ty_is_scalar_gpr(fi.ty) => {
                    match fi.subop {
                        // x - x == 0, x ^ x == 0
                        1 | 9 => {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.b = INVALID_VAL;
                            fi.imm = 0;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = 0;
                            stats.insts_simplified += 1;
                            stats.changed = 1;
                        }
                        // x & x == x, x | x == x
                        7 | 8 => {
                            let src = fi.a;
                            fi.opcode = OP_COPY;
                            fi.subop = 0;
                            fi.b = INVALID_VAL;
                            if src < MAX_VALS as u16 {
                                alias[fi.dst as usize] = src as u8;
                            }
                            stats.insts_simplified += 1;
                            stats.changed = 1;
                        }
                        _ => {}
                    }
                }
                OP_INT_BIN_IMM if ty_is_scalar_gpr(fi.ty) => {
                    let mask = ty_mask(fi.ty);
                    let bits = ty_bits(fi.ty);
                    let imm = fi.imm & mask;
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c {
                        if let Some(c) = cpu_eval_int_bin(fi.ty, fi.subop, const_val[fi.a as usize], imm) {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            fi.flags &= !INST_FLAG_SIDE_EFFECT;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                            continue;
                        }
                    }
                    let sh = (imm as u32) & (bits - 1);
                    let to_copy = match fi.subop {
                        // x + 0, x - 0, x | 0, x ^ 0
                        0 | 1 | 8 | 9 => imm == 0,
                        // x * 1, x /u 1, x /s 1
                        2 | 3 | 4 => imm == 1,
                        // x & all_ones
                        7 => imm == mask,
                        // x << 0, x >>u 0, x >>s 0, ror(x, 0)
                        10 | 11 | 12 | 15 => sh == 0,
                        _ => false,
                    };
                    if to_copy {
                        let src = fi.a;
                        fi.opcode = OP_COPY;
                        fi.subop = 0;
                        fi.imm = 0;
                        fi.flags &= !INST_FLAG_SIDE_EFFECT;
                        if src < MAX_VALS as u16 {
                            alias[fi.dst as usize] = src as u8;
                        }
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    } else if (fi.subop == 2 && imm == 0)
                        || (fi.subop == 7 && imm == 0)
                        || ((fi.subop == 5 || fi.subop == 6) && imm == 1)
                    {
                        // x * 0 == 0, x & 0 == 0, x %u 1 == 0, x %s 1 == 0
                        fi.opcode = OP_CONST;
                        fi.subop = 0;
                        fi.a = INVALID_VAL;
                        fi.imm = 0;
                        fi.flags &= !INST_FLAG_SIDE_EFFECT;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = 0;
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    } else if fi.subop == 8 && imm == mask {
                        // x | all_ones == all_ones
                        fi.opcode = OP_CONST;
                        fi.subop = 0;
                        fi.a = INVALID_VAL;
                        fi.imm = mask;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = mask;
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    } else if imm >= 2 && imm.is_power_of_two() {
                        let log2 = imm.trailing_zeros();
                        if log2 < bits {
                            match fi.subop {
                                // x * 2^k -> x << k
                                2 => {
                                    fi.subop = 10;
                                    fi.imm = log2 as u64;
                                    stats.insts_simplified += 1;
                                    stats.changed = 1;
                                }
                                // x /u 2^k -> x >>u k
                                3 => {
                                    fi.subop = 11;
                                    fi.imm = log2 as u64;
                                    fi.flags &= !INST_FLAG_SIDE_EFFECT;
                                    stats.insts_simplified += 1;
                                    stats.changed = 1;
                                }
                                // x %u 2^k -> x & (2^k - 1)
                                5 => {
                                    fi.subop = 7;
                                    fi.imm = imm - 1;
                                    fi.flags &= !INST_FLAG_SIDE_EFFECT;
                                    stats.insts_simplified += 1;
                                    stats.changed = 1;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                OP_INT_UN if ty_is_scalar_gpr(fi.ty) => {
                    let src = fi.a;
                    let is_involution = matches!(fi.subop, 0 | 1 | 3 | 4);
                    if src < MAX_VALS as u16 && (const_mask & (1u64 << src)) != 0 {
                        if let Some(c) = cpu_eval_int_un(fi.ty, fi.subop, const_val[src as usize]) {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                            continue;
                        }
                    }
                    if is_involution
                        && src < MAX_VALS as u16
                        && un_op[src as usize] == fi.subop
                        && un_src[src as usize] != INVALID_BB
                    {
                        let orig = un_src[src as usize] as u16;
                        fi.opcode = OP_COPY;
                        fi.subop = 0;
                        fi.a = orig;
                        alias[fi.dst as usize] = orig as u8;
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    } else if src < MAX_VALS as u16 {
                        un_op[fi.dst as usize] = fi.subop;
                        un_src[fi.dst as usize] = src as u8;
                    }
                }
                OP_ICMP if fi.a == fi.b && ty_is_scalar_gpr(fi.ty) => {
                    // Eq/ULe/UGe/SLe/SGe -> 1, Ne/ULt/UGt/SLt/SGt -> 0
                    let c = u64::from(matches!(fi.subop, 0 | 3 | 5 | 7 | 9));
                    let dst_ty = val_tys[val_base + fi.dst as usize];
                    fi.opcode = OP_CONST;
                    fi.subop = 0;
                    fi.ty = dst_ty;
                    fi.a = INVALID_VAL;
                    fi.b = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= 1u64 << fi.dst;
                    const_val[fi.dst as usize] = c;
                    stats.insts_simplified += 1;
                    stats.changed = 1;
                }
                OP_ICMP_IMM if ty_is_scalar_gpr(fi.ty) => {
                    if fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0 {
                        if let Some(c) = cpu_eval_icmp(fi.ty, fi.subop, const_val[fi.a as usize], fi.imm) {
                            let dst_ty = val_tys[val_base + fi.dst as usize];
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.ty = dst_ty;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_SELECT => {
                    if fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0 {
                        let chosen = if const_val[fi.a as usize] != 0 { fi.b } else { fi.c };
                        if chosen < MAX_VALS as u16
                            && (const_mask & (1u64 << chosen)) != 0
                            && ty_is_scalar_gpr(fi.ty)
                        {
                            let c = const_val[chosen as usize] & ty_mask(fi.ty);
                            fi.opcode = OP_CONST;
                            fi.a = INVALID_VAL;
                            fi.b = INVALID_VAL;
                            fi.c = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                        } else {
                            fi.opcode = OP_COPY;
                            fi.a = chosen;
                            fi.b = INVALID_VAL;
                            fi.c = INVALID_VAL;
                            if chosen < MAX_VALS as u16 {
                                alias[fi.dst as usize] = chosen as u8;
                            }
                        }
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    } else if fi.b == fi.c {
                        let chosen = fi.b;
                        fi.opcode = OP_COPY;
                        fi.a = chosen;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        if chosen < MAX_VALS as u16 {
                            alias[fi.dst as usize] = chosen as u8;
                        }
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    }
                }
                _ => {}
            }
        }

        cpu_rewrite_term_uses(&mut blocks[bb_base + b], &alias);
    }
}

fn mark_inst_uses_live(fi: &FlatInst, live: &mut u64) {
    let mut mark = |v: u16| {
        if v < MAX_VALS as u16 {
            *live |= 1u64 << v;
        }
    };
    match fi.opcode {
        OP_COPY | OP_INT_BIN_IMM | OP_INT_UN | OP_ICMP_IMM | OP_ZEXT | OP_SEXT | OP_TRUNC
        | OP_BITCAST | OP_LOAD | OP_SLOT_STORE => mark(fi.a),
        OP_INT_BIN | OP_ICMP | OP_PTR_IDX | OP_LOAD_IDX | OP_STORE => {
            mark(fi.a);
            mark(fi.b);
        }
        OP_SELECT | OP_STORE_IDX => {
            mark(fi.a);
            mark(fi.b);
            mark(fi.c);
        }
        _ => {}
    }
}

fn dce_liveness_fn_cpu(
    desc: FlatFnDesc,
    blocks: &[FlatBlock],
    insts: &mut [FlatInst],
    phis: &mut [FlatPhi],
    stats: &mut FlatOptStats,
) {
    let bb_base = desc.bb_off as usize;
    let bb_len = desc.bb_len as usize;
    let mut live: u64 = 0u64;

    // Reverse topological pass: since CFG is strictly forward-DAG, one backward sweep is exact!
    for b in (0..bb_len).rev() {
        let fb = &blocks[bb_base + b];
        if fb.reachable == 0 {
            continue;
        }
        match fb.term_kind {
            TERM_BR_IF | TERM_BR_ICMP_IMM => {
                if fb.term_a < MAX_VALS as u16 {
                    live |= 1u64 << fb.term_a;
                }
            }
            TERM_BR_ICMP => {
                if fb.term_a < MAX_VALS as u16 {
                    live |= 1u64 << fb.term_a;
                }
                if fb.term_b < MAX_VALS as u16 {
                    live |= 1u64 << fb.term_b;
                }
            }
            TERM_RET => {
                for k in 0..(fb.ret_len as usize) {
                    let v = fb.ret_vals[k];
                    if v < MAX_VALS as u16 {
                        live |= 1u64 << v;
                    }
                }
            }
            _ => {}
        }

        let i0 = fb.inst_off as usize;
        let i1 = i0 + fb.inst_len as usize;
        for idx in (i0..i1).rev() {
            let fi = &mut insts[idx];
            if (fi.flags & INST_FLAG_DEAD) != 0 {
                continue;
            }
            let has_se = (fi.flags & INST_FLAG_SIDE_EFFECT) != 0;
            let dst_live = fi.dst < MAX_VALS as u16 && (live & (1u64 << fi.dst)) != 0;
            if has_se || dst_live {
                mark_inst_uses_live(fi, &mut live);
            } else {
                fi.flags |= INST_FLAG_DEAD;
                stats.insts_killed += 1;
                stats.changed = 1;
            }
        }

        let p0 = fb.phi_off as usize;
        let p1 = p0 + fb.phi_len as usize;
        for fp in &mut phis[p0..p1] {
            if (fp.flags & PHI_FLAG_DEAD) != 0 {
                continue;
            }
            let dst_live = fp.dst < MAX_VALS as u16 && (live & (1u64 << fp.dst)) != 0;
            if !dst_live {
                fp.flags |= PHI_FLAG_DEAD;
                stats.insts_killed += 1;
                stats.changed = 1;
            } else if (fp.flags & PHI_FLAG_FOLDED_CONST) == 0 {
                for k in 0..(fp.n_args as usize) {
                    let pred = fp.pred_bb[k] as usize;
                    if pred < bb_len {
                        let pfb = &blocks[bb_base + pred];
                        let edge_live = pfb.reachable != 0
                            && match pfb.term_kind {
                                TERM_JUMP => pfb.succ0 as usize == b,
                                TERM_BR_IF | TERM_BR_ICMP | TERM_BR_ICMP_IMM => {
                                    pfb.succ0 as usize == b || pfb.succ1 as usize == b
                                }
                                _ => false,
                            };
                        if edge_live {
                            let v = fp.arg_val[k];
                            if v < MAX_VALS as u16 {
                                live |= 1u64 << v;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Runs the exact 3-pass optimizer (`sccp_const_fold` -> `instcombine` -> `dce_liveness`) on CPU
/// directly over `batch`, bit-identical to [`dispatch_gpu`].
pub fn optimize_batch_cpu(batch: &mut FlatSsaBatch) -> f64 {
    let t0 = Instant::now();
    let n_fns = batch.num_fns();
    let fns = batch.fns.as_slice();
    let blocks = batch.blocks.as_mut_slice();
    let insts = batch.insts.as_mut_slice();
    let phis = batch.phis.as_mut_slice();
    let val_tys = batch.val_tys.as_slice();
    let stats = batch.stats.as_mut_slice();

    for i in 0..n_fns {
        let desc = fns[i];
        sccp_const_fold_fn_cpu(desc, blocks, insts, phis, val_tys, &mut stats[i]);
        instcombine_fn_cpu(desc, blocks, insts, phis, val_tys, &mut stats[i]);
        dce_liveness_fn_cpu(desc, blocks, insts, phis, &mut stats[i]);
    }
    t0.elapsed().as_secs_f64() * 1000.0
}

// ============================================================================
// High-Level Driver Entrypoints
// ============================================================================

/// Packs eligible small functions from `fns` into unified memory, runs the 3 Metal GPU compute
/// kernels, and unpacks the optimized functions back in-place.
pub fn optimize_small_fns_gpu(
    ctx: &mut MetalContext,
    fns: &mut [SsaFn],
) -> Result<GpuBatchReport, String> {
    let t_total = Instant::now();
    let t_pack = Instant::now();
    let mut batch = pack_small_fns(ctx, fns)?;
    let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
    let eligible_fns = batch.num_fns();
    if eligible_fns == 0 {
        return Ok(GpuBatchReport {
            total_fns: fns.len(),
            eligible_fns: 0,
            used_gpu: true,
            pack_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            ..Default::default()
        });
    }

    let exec_ms = dispatch_gpu(ctx, &mut batch)?;
    let (consts_folded, insts_simplified, insts_killed, branches_folded, phis_folded, fns_changed) =
        batch.aggregate_stats();

    let t_unpack = Instant::now();
    unpack_into_fns(&batch, fns);
    let unpack_ms = t_unpack.elapsed().as_secs_f64() * 1000.0;

    Ok(GpuBatchReport {
        total_fns: fns.len(),
        eligible_fns,
        used_gpu: true,
        pack_ms,
        exec_ms,
        unpack_ms,
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        consts_folded,
        insts_simplified,
        insts_killed,
        branches_folded,
        phis_folded,
        fns_changed,
    })
}

/// Packs eligible small functions into host-memory Flat-SoA buffers, runs the bit-identical CPU
/// reference optimizer, and unpacks back in-place.
pub fn optimize_small_fns_cpu(fns: &mut [SsaFn]) -> GpuBatchReport {
    let t_total = Instant::now();
    let host = MetalContext::host_only();
    let t_pack = Instant::now();
    let Ok(mut batch) = pack_small_fns(&host, fns) else {
        return GpuBatchReport { total_fns: fns.len(), ..Default::default() };
    };
    let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
    let eligible_fns = batch.num_fns();
    if eligible_fns == 0 {
        return GpuBatchReport {
            total_fns: fns.len(),
            eligible_fns: 0,
            used_gpu: false,
            pack_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            ..Default::default()
        };
    }

    let exec_ms = optimize_batch_cpu(&mut batch);
    let (consts_folded, insts_simplified, insts_killed, branches_folded, phis_folded, fns_changed) =
        batch.aggregate_stats();

    let t_unpack = Instant::now();
    unpack_into_fns(&batch, fns);
    let unpack_ms = t_unpack.elapsed().as_secs_f64() * 1000.0;

    GpuBatchReport {
        total_fns: fns.len(),
        eligible_fns,
        used_gpu: false,
        pack_ms,
        exec_ms,
        unpack_ms,
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        consts_folded,
        insts_simplified,
        insts_killed,
        branches_folded,
        phis_folded,
        fns_changed,
    }
}

/// Optimizes eligible small acyclic functions on Metal GPU when `ctx` has a device and
/// `CONCORDE_UNITS` does not include `no-gpu`; otherwise falls back seamlessly to the bit-identical
/// CPU Flat-SoA implementation.
pub fn optimize_small_fns_auto(
    ctx: Option<&mut MetalContext>,
    fns: &mut [SsaFn],
) -> GpuBatchReport {
    if gpu_enabled() {
        if let Some(ctx) = ctx {
            if ctx.has_device() {
                if let Ok(report) = optimize_small_fns_gpu(ctx, fns) {
                    return report;
                }
            }
        }
    }
    optimize_small_fns_cpu(fns)
}

// ============================================================================
// Metal Shading Language (MSL) Compute Kernels
// ============================================================================

const GPU_BATCH_METAL: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint MAX_BLOCKS = 4u;
constant uint MAX_VALS = 64u;
constant uint MAX_PHI_ARGS = 4u;
constant uint16_t INVALID_VAL = 0xFFFFu;
constant uint8_t INVALID_BB = 0xFFu;

constant uint8_t OP_CONST = 0u;
constant uint8_t OP_COPY = 1u;
constant uint8_t OP_INT_BIN = 6u;
constant uint8_t OP_INT_BIN_IMM = 7u;
constant uint8_t OP_INT_UN = 8u;
constant uint8_t OP_ICMP = 9u;
constant uint8_t OP_ICMP_IMM = 10u;
constant uint8_t OP_SELECT = 11u;
constant uint8_t OP_ZEXT = 12u;
constant uint8_t OP_SEXT = 13u;
constant uint8_t OP_TRUNC = 14u;
constant uint8_t OP_BITCAST = 15u;
constant uint8_t OP_PTR_IDX = 16u;
constant uint8_t OP_LOAD = 17u;
constant uint8_t OP_LOAD_IDX = 18u;
constant uint8_t OP_STORE = 19u;
constant uint8_t OP_STORE_IDX = 20u;
constant uint8_t OP_SLOT_STORE = 22u;

constant uint32_t INST_FLAG_DEAD = 1u << 0u;
constant uint32_t INST_FLAG_SIDE_EFFECT = 1u << 1u;

constant uint8_t PHI_FLAG_DEAD = 1u << 0u;
constant uint8_t PHI_FLAG_FOLDED_CONST = 1u << 1u;

constant uint8_t TERM_JUMP = 0u;
constant uint8_t TERM_BR_IF = 1u;
constant uint8_t TERM_BR_ICMP = 2u;
constant uint8_t TERM_BR_ICMP_IMM = 3u;
constant uint8_t TERM_RET = 4u;

struct FlatFnDesc {
    uint32_t inst_off;
    uint32_t inst_len;
    uint32_t bb_off;
    uint32_t bb_len;
    uint32_t phi_off;
    uint32_t phi_len;
    uint32_t val_off;
    uint32_t val_len;
};

struct FlatBlock {
    uint64_t term_imm;
    uint32_t inst_off;
    uint32_t inst_len;
    uint32_t phi_off;
    uint32_t phi_len;
    uint8_t term_kind;
    uint8_t term_ty;
    uint8_t term_op;
    uint8_t ret_len;
    uint8_t succ0;
    uint8_t succ1;
    uint8_t reachable;
    uint8_t flags;
    uint16_t term_a;
    uint16_t term_b;
    uint16_t ret_vals[2];
    uint16_t ret_regs[2];
    uint8_t ret_tys[2];
    uint16_t loop_depth;
};

struct FlatInst {
    uint64_t imm;
    uint64_t aux;
    uint32_t flags;
    uint16_t dst;
    uint16_t a;
    uint16_t b;
    uint16_t c;
    uint8_t opcode;
    uint8_t subop;
    uint8_t ty;
    uint8_t src_ty;
};

struct FlatPhi {
    uint64_t folded_const;
    uint16_t arg_val[4];
    uint8_t pred_bb[4];
    uint16_t dst;
    uint8_t ty;
    uint8_t n_args;
    uint8_t flags;
    uint8_t _pad[7];
};

struct FlatOptStats {
    uint32_t consts_folded;
    uint32_t insts_simplified;
    uint32_t insts_killed;
    uint32_t branches_folded;
    uint32_t phis_folded;
    uint32_t changed;
};

inline bool ty_is_scalar_gpr(uint8_t ty) {
    return ty == 0u || ty == 1u || ty == 2u || ty == 3u || ty == 7u;
}

inline uint32_t ty_bits(uint8_t ty) {
    if (ty == 0u) return 8u;
    if (ty == 1u) return 16u;
    if (ty == 2u || ty == 5u) return 32u;
    return 64u;
}

inline uint64_t ty_mask(uint8_t ty) {
    if (ty == 0u) return 0xFFull;
    if (ty == 1u) return 0xFFFFull;
    if (ty == 2u || ty == 5u) return 0xFFFFFFFFull;
    return 0xFFFFFFFFFFFFFFFFull;
}

inline int64_t sext_i64(uint8_t ty, uint64_t v) {
    if (ty == 0u) return int64_t(int8_t(v & 0xFFull));
    if (ty == 1u) return int64_t(int16_t(v & 0xFFFFull));
    if (ty == 2u) return int64_t(int32_t(v & 0xFFFFFFFFull));
    return int64_t(v);
}

inline int64_t min_signed(uint8_t ty) {
    if (ty == 0u) return -128ll;
    if (ty == 1u) return -32768ll;
    if (ty == 2u) return -2147483648ll;
    return (-9223372036854775807ll - 1ll);
}

inline uint64_t u64_mulhi(uint64_t a, uint64_t b) {
    uint64_t a_lo = a & 0xFFFFFFFFull;
    uint64_t a_hi = a >> 32u;
    uint64_t b_lo = b & 0xFFFFFFFFull;
    uint64_t b_hi = b >> 32u;
    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;
    uint64_t cy = ((p0 >> 32u) + (p1 & 0xFFFFFFFFull) + (p2 & 0xFFFFFFFFull)) >> 32u;
    return p3 + (p1 >> 32u) + (p2 >> 32u) + cy;
}

inline uint64_t i64_mulhi(int64_t sa, int64_t sb) {
    uint64_t a = uint64_t(sa);
    uint64_t b = uint64_t(sb);
    uint64_t hi = u64_mulhi(a, b);
    if (sa < 0ll) hi -= b;
    if (sb < 0ll) hi -= a;
    return hi;
}

inline bool eval_int_bin(uint8_t ty, uint8_t op, uint64_t lhs, uint64_t rhs, thread uint64_t& out) {
    if (!ty_is_scalar_gpr(ty)) return false;
    uint64_t mask = ty_mask(ty);
    uint32_t bits = ty_bits(ty);
    uint64_t a = lhs & mask;
    uint64_t b = rhs & mask;
    uint32_t sh = uint32_t(b) & (bits - 1u);
    uint64_t res = 0ull;
    switch (op) {
        case 0u: res = a + b; break;
        case 1u: res = a - b; break;
        case 2u: res = a * b; break;
        case 3u:
            if (b == 0ull) return false;
            res = a / b;
            break;
        case 4u: {
            int64_t sa = sext_i64(ty, a);
            int64_t sb = sext_i64(ty, b);
            if (sb == 0ll || (sa == min_signed(ty) && sb == -1ll)) return false;
            res = uint64_t(sa / sb);
            break;
        }
        case 5u:
            if (b == 0ull) return false;
            res = a % b;
            break;
        case 6u: {
            int64_t sa = sext_i64(ty, a);
            int64_t sb = sext_i64(ty, b);
            if (sb == 0ll || (sa == min_signed(ty) && sb == -1ll)) return false;
            res = uint64_t(sa % sb);
            break;
        }
        case 7u: res = a & b; break;
        case 8u: res = a | b; break;
        case 9u: res = a ^ b; break;
        case 10u: res = a << sh; break;
        case 11u: res = a >> sh; break;
        case 12u: {
            int64_t sa = sext_i64(ty, a);
            res = uint64_t(sa >> sh);
            break;
        }
        case 13u:
            if (ty == 2u) {
                res = (uint64_t(uint32_t(a)) * uint64_t(uint32_t(b))) >> 32u;
            } else if (ty == 3u || ty == 7u) {
                res = u64_mulhi(a, b);
            } else {
                return false;
            }
            break;
        case 14u:
            if (ty == 2u) {
                int64_t p = int64_t(int32_t(a)) * int64_t(int32_t(b));
                res = uint64_t(uint32_t(uint64_t(p) >> 32u));
            } else if (ty == 3u || ty == 7u) {
                res = i64_mulhi(int64_t(a), int64_t(b));
            } else {
                return false;
            }
            break;
        case 15u:
            res = (sh == 0u) ? a : ((a >> sh) | (a << (bits - sh)));
            break;
        default:
            return false;
    }
    out = res & mask;
    return true;
}

inline uint64_t bswap64(uint64_t x) {
    x = ((x & 0x00FF00FF00FF00FFull) << 8u) | ((x >> 8u) & 0x00FF00FF00FF00FFull);
    x = ((x & 0x0000FFFF0000FFFFull) << 16u) | ((x >> 16u) & 0x0000FFFF0000FFFFull);
    return (x << 32u) | (x >> 32u);
}

inline uint64_t rbit64(uint64_t x) {
    uint32_t lo = reverse_bits(uint32_t(x));
    uint32_t hi = reverse_bits(uint32_t(x >> 32u));
    return (uint64_t(lo) << 32u) | uint64_t(hi);
}

inline bool eval_int_un(uint8_t ty, uint8_t op, uint64_t src, thread uint64_t& out) {
    if (!ty_is_scalar_gpr(ty)) return false;
    uint64_t mask = ty_mask(ty);
    uint64_t a = src & mask;
    uint64_t res = 0ull;
    switch (op) {
        case 0u: res = 0ull - a; break;
        case 1u: res = ~a; break;
        case 2u:
            if (ty == 0u) res = uint64_t(clz(uint8_t(a)));
            else if (ty == 1u) res = uint64_t(clz(uint16_t(a)));
            else if (ty == 2u) res = uint64_t(clz(uint32_t(a)));
            else {
                uint32_t hi = uint32_t(a >> 32u);
                res = (hi != 0u) ? uint64_t(clz(hi)) : uint64_t(32u + clz(uint32_t(a)));
            }
            break;
        case 3u:
            if (ty == 0u) res = uint64_t(reverse_bits(uint8_t(a)));
            else if (ty == 1u) res = uint64_t(reverse_bits(uint16_t(a)));
            else if (ty == 2u) res = uint64_t(reverse_bits(uint32_t(a)));
            else res = rbit64(a);
            break;
        case 4u:
            if (ty == 0u) res = a;
            else if (ty == 1u) res = ((a & 0xFFull) << 8u) | ((a >> 8u) & 0xFFull);
            else if (ty == 2u) {
                uint32_t v = uint32_t(a);
                res = uint64_t(((v & 0xFFu) << 24u) | ((v & 0xFF00u) << 8u) |
                               ((v >> 8u) & 0xFF00u) | ((v >> 24u) & 0xFFu));
            } else {
                res = bswap64(a);
            }
            break;
        case 5u:
            res = uint64_t(popcount(uint32_t(a)) + popcount(uint32_t(a >> 32u)));
            break;
        default:
            return false;
    }
    out = res & mask;
    return true;
}

inline bool eval_icmp(uint8_t ty, uint8_t op, uint64_t lhs, uint64_t rhs, thread uint64_t& out) {
    if (!ty_is_scalar_gpr(ty)) return false;
    uint64_t mask = ty_mask(ty);
    uint64_t a = lhs & mask;
    uint64_t b = rhs & mask;
    int64_t sa = sext_i64(ty, a);
    int64_t sb = sext_i64(ty, b);
    bool r = false;
    switch (op) {
        case 0u: r = (a == b); break;
        case 1u: r = (a != b); break;
        case 2u: r = (a < b); break;
        case 3u: r = (a <= b); break;
        case 4u: r = (a > b); break;
        case 5u: r = (a >= b); break;
        case 6u: r = (sa < sb); break;
        case 7u: r = (sa <= sb); break;
        case 8u: r = (sa > sb); break;
        case 9u: r = (sa >= sb); break;
        default: return false;
    }
    out = r ? 1ull : 0ull;
    return true;
}

inline uint8_t swap_icmp(uint8_t op) {
    switch (op) {
        case 0u: return 0u;
        case 1u: return 1u;
        case 2u: return 4u;
        case 3u: return 5u;
        case 4u: return 2u;
        case 5u: return 3u;
        case 6u: return 8u;
        case 7u: return 9u;
        case 8u: return 6u;
        default: return 7u;
    }
}

inline uint16_t resolve_alias(thread const uint8_t* alias, uint16_t v) {
    if (v == INVALID_VAL || v >= MAX_VALS) return v;
    uint8_t a = alias[v];
    return (a == INVALID_BB) ? v : uint16_t(a);
}

inline void rewrite_inst_uses(device FlatInst& fi, thread const uint8_t* alias) {
    switch (fi.opcode) {
        case OP_COPY:
        case OP_INT_BIN_IMM:
        case OP_INT_UN:
        case OP_ICMP_IMM:
        case OP_ZEXT:
        case OP_SEXT:
        case OP_TRUNC:
        case OP_BITCAST:
        case OP_LOAD:
        case OP_SLOT_STORE:
            fi.a = resolve_alias(alias, fi.a);
            break;
        case OP_INT_BIN:
        case OP_ICMP:
        case OP_PTR_IDX:
        case OP_LOAD_IDX:
        case OP_STORE:
            fi.a = resolve_alias(alias, fi.a);
            fi.b = resolve_alias(alias, fi.b);
            break;
        case OP_SELECT:
        case OP_STORE_IDX:
            fi.a = resolve_alias(alias, fi.a);
            fi.b = resolve_alias(alias, fi.b);
            fi.c = resolve_alias(alias, fi.c);
            break;
        default:
            break;
    }
}

inline void rewrite_term_uses(device FlatBlock& fb, thread const uint8_t* alias) {
    if (fb.term_kind == TERM_BR_IF || fb.term_kind == TERM_BR_ICMP_IMM) {
        fb.term_a = resolve_alias(alias, fb.term_a);
    } else if (fb.term_kind == TERM_BR_ICMP) {
        fb.term_a = resolve_alias(alias, fb.term_a);
        fb.term_b = resolve_alias(alias, fb.term_b);
    } else if (fb.term_kind == TERM_RET) {
        for (uint k = 0u; k < fb.ret_len; ++k) {
            fb.ret_vals[k] = resolve_alias(alias, fb.ret_vals[k]);
        }
    }
}

kernel void sccp_const_fold(
    device const FlatFnDesc* fns [[buffer(0)]],
    device FlatBlock* blocks [[buffer(1)]],
    device FlatInst* insts [[buffer(2)]],
    device FlatPhi* phis [[buffer(3)]],
    device const uint8_t* val_tys [[buffer(4)]],
    device FlatOptStats* stats [[buffer(5)]],
    constant uint32_t& num_fns [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_fns) return;
    FlatFnDesc desc = fns[tid];
    uint32_t bb_base = desc.bb_off;
    uint32_t bb_len = desc.bb_len;
    uint32_t val_base = desc.val_off;

    uint8_t reach_mask = 1u;
    uint8_t edge_reach[MAX_BLOCKS] = {0u, 0u, 0u, 0u};
    uint64_t const_mask = 0ull;
    uint64_t const_val[MAX_VALS];
    uint8_t alias[MAX_VALS];
    for (uint i = 0u; i < desc.val_len; ++i) {
        const_val[i] = 0ull;
        alias[i] = INVALID_BB;
    }

    FlatOptStats st = stats[tid];

    for (uint b = 0u; b < bb_len; ++b) {
        bool is_reach = (reach_mask & (1u << b)) != 0u;
        blocks[bb_base + b].reachable = is_reach ? 1u : 0u;
        if (!is_reach) continue;

        uint32_t p0 = blocks[bb_base + b].phi_off;
        uint32_t p1 = p0 + blocks[bb_base + b].phi_len;
        for (uint32_t pi = p0; pi < p1; ++pi) {
            device FlatPhi& fp = phis[pi];
            uint32_t n_reach = 0u;
            bool all_const = true;
            bool same_const = true;
            uint64_t first_const = 0ull;
            bool same_val = true;
            uint16_t first_val = INVALID_VAL;

            for (uint k = 0u; k < fp.n_args; ++k) {
                uint8_t pred = fp.pred_bb[k];
                if (pred >= MAX_BLOCKS || (edge_reach[b] & (1u << pred)) == 0u) continue;
                uint16_t v = resolve_alias(alias, fp.arg_val[k]);
                fp.arg_val[k] = v;
                bool v_is_const = (v < MAX_VALS) && ((const_mask & (1ull << v)) != 0ull);
                if (n_reach == 0u) {
                    first_val = v;
                    if (v_is_const) {
                        first_const = const_val[v];
                    } else {
                        all_const = false;
                    }
                } else {
                    if (v != first_val) same_val = false;
                    if (!v_is_const) {
                        all_const = false;
                    } else if (all_const && const_val[v] != first_const) {
                        same_const = false;
                    }
                }
                n_reach += 1u;
            }

            if (n_reach > 0u && all_const && same_const) {
                fp.flags |= PHI_FLAG_FOLDED_CONST;
                fp.folded_const = first_const;
                const_mask |= (1ull << fp.dst);
                const_val[fp.dst] = first_const;
                st.phis_folded += 1u;
                st.changed = 1u;
            } else if (n_reach > 0u && same_val && first_val != INVALID_VAL) {
                alias[fp.dst] = uint8_t(first_val);
                st.phis_folded += 1u;
                st.changed = 1u;
            }
        }

        uint32_t i0 = blocks[bb_base + b].inst_off;
        uint32_t i1 = i0 + blocks[bb_base + b].inst_len;
        for (uint32_t ii = i0; ii < i1; ++ii) {
            device FlatInst& fi = insts[ii];
            if ((fi.flags & INST_FLAG_DEAD) != 0u) continue;
            rewrite_inst_uses(fi, alias);

            uint8_t opc = fi.opcode;
            if (opc == OP_CONST) {
                if (ty_is_scalar_gpr(fi.ty)) {
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = fi.imm & ty_mask(fi.ty);
                }
            } else if (opc == OP_COPY) {
                uint16_t src = fi.a;
                if (src < MAX_VALS && ((const_mask & (1ull << src)) != 0ull) && ty_is_scalar_gpr(fi.ty)) {
                    uint64_t c = const_val[src] & ty_mask(fi.ty);
                    fi.opcode = OP_CONST;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                } else if (src < MAX_VALS) {
                    alias[fi.dst] = uint8_t(src);
                }
            } else if (opc == OP_INT_BIN) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                bool b_c = (fi.b < MAX_VALS) && ((const_mask & (1ull << fi.b)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && b_c && eval_int_bin(fi.ty, fi.subop, const_val[fi.a], const_val[fi.b], c)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.b = INVALID_VAL;
                    fi.imm = c;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_INT_BIN_IMM) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && eval_int_bin(fi.ty, fi.subop, const_val[fi.a], fi.imm, c)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_INT_UN) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && eval_int_un(fi.ty, fi.subop, const_val[fi.a], c)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_ICMP) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                bool b_c = (fi.b < MAX_VALS) && ((const_mask & (1ull << fi.b)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && b_c && eval_icmp(fi.ty, fi.subop, const_val[fi.a], const_val[fi.b], c)) {
                    uint8_t dst_ty = val_tys[val_base + uint32_t(fi.dst)];
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.ty = dst_ty;
                    fi.a = INVALID_VAL;
                    fi.b = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_ICMP_IMM) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && eval_icmp(fi.ty, fi.subop, const_val[fi.a], fi.imm, c)) {
                    uint8_t dst_ty = val_tys[val_base + uint32_t(fi.dst)];
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.ty = dst_ty;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_SELECT) {
                bool cond_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                if (cond_c) {
                    uint16_t chosen = (const_val[fi.a] != 0ull) ? fi.b : fi.c;
                    if (chosen < MAX_VALS && ((const_mask & (1ull << chosen)) != 0ull) && ty_is_scalar_gpr(fi.ty)) {
                        uint64_t c = const_val[chosen] & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.a = INVALID_VAL;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= (1ull << fi.dst);
                        const_val[fi.dst] = c;
                    } else {
                        fi.opcode = OP_COPY;
                        fi.a = chosen;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        if (chosen < MAX_VALS) alias[fi.dst] = uint8_t(chosen);
                    }
                    st.consts_folded += 1u;
                    st.changed = 1u;
                } else if (fi.b == fi.c) {
                    uint16_t chosen = fi.b;
                    fi.opcode = OP_COPY;
                    fi.a = chosen;
                    fi.b = INVALID_VAL;
                    fi.c = INVALID_VAL;
                    if (chosen < MAX_VALS) alias[fi.dst] = uint8_t(chosen);
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_ZEXT || opc == OP_TRUNC) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                if (a_c && ty_is_scalar_gpr(fi.ty) && ty_is_scalar_gpr(fi.src_ty)) {
                    uint64_t c = (const_val[fi.a] & ty_mask(fi.src_ty)) & ty_mask(fi.ty);
                    fi.opcode = OP_CONST;
                    fi.src_ty = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_SEXT) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                if (a_c && ty_is_scalar_gpr(fi.ty) && ty_is_scalar_gpr(fi.src_ty)) {
                    uint64_t c = uint64_t(sext_i64(fi.src_ty, const_val[fi.a])) & ty_mask(fi.ty);
                    fi.opcode = OP_CONST;
                    fi.src_ty = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_BITCAST) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                if (a_c && ty_is_scalar_gpr(fi.ty)) {
                    uint64_t c = const_val[fi.a] & ty_mask(fi.ty);
                    fi.opcode = OP_CONST;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            }
        }

        device FlatBlock& fb = blocks[bb_base + b];
        rewrite_term_uses(fb, alias);
        uint8_t b_bit = uint8_t(1u << b);
        if (fb.term_kind == TERM_JUMP) {
            if (fb.succ0 < bb_len) {
                reach_mask |= (1u << fb.succ0);
                edge_reach[fb.succ0] |= b_bit;
            }
        } else if (fb.term_kind == TERM_BR_IF) {
            if (fb.term_a < MAX_VALS && ((const_mask & (1ull << fb.term_a)) != 0ull)) {
                uint8_t taken = (const_val[fb.term_a] != 0ull) ? fb.succ0 : fb.succ1;
                fb.term_kind = TERM_JUMP;
                fb.term_a = INVALID_VAL;
                fb.succ0 = taken;
                fb.succ1 = INVALID_BB;
                if (taken < bb_len) {
                    reach_mask |= (1u << taken);
                    edge_reach[taken] |= b_bit;
                }
                st.branches_folded += 1u;
                st.changed = 1u;
            } else {
                if (fb.succ0 < bb_len) {
                    reach_mask |= (1u << fb.succ0);
                    edge_reach[fb.succ0] |= b_bit;
                }
                if (fb.succ1 < bb_len) {
                    reach_mask |= (1u << fb.succ1);
                    edge_reach[fb.succ1] |= b_bit;
                }
            }
        } else if (fb.term_kind == TERM_BR_ICMP) {
            bool a_c = (fb.term_a < MAX_VALS) && ((const_mask & (1ull << fb.term_a)) != 0ull);
            bool b_c = (fb.term_b < MAX_VALS) && ((const_mask & (1ull << fb.term_b)) != 0ull);
            uint64_t res = 0ull;
            if (a_c && b_c && eval_icmp(fb.term_ty, fb.term_op, const_val[fb.term_a], const_val[fb.term_b], res)) {
                uint8_t taken = (res != 0ull) ? fb.succ0 : fb.succ1;
                fb.term_kind = TERM_JUMP;
                fb.term_a = INVALID_VAL;
                fb.term_b = INVALID_VAL;
                fb.succ0 = taken;
                fb.succ1 = INVALID_BB;
                if (taken < bb_len) {
                    reach_mask |= (1u << taken);
                    edge_reach[taken] |= b_bit;
                }
                st.branches_folded += 1u;
                st.changed = 1u;
            } else {
                if (fb.succ0 < bb_len) {
                    reach_mask |= (1u << fb.succ0);
                    edge_reach[fb.succ0] |= b_bit;
                }
                if (fb.succ1 < bb_len) {
                    reach_mask |= (1u << fb.succ1);
                    edge_reach[fb.succ1] |= b_bit;
                }
            }
        } else if (fb.term_kind == TERM_BR_ICMP_IMM) {
            bool a_c = (fb.term_a < MAX_VALS) && ((const_mask & (1ull << fb.term_a)) != 0ull);
            uint64_t res = 0ull;
            if (a_c && eval_icmp(fb.term_ty, fb.term_op, const_val[fb.term_a], fb.term_imm, res)) {
                uint8_t taken = (res != 0ull) ? fb.succ0 : fb.succ1;
                fb.term_kind = TERM_JUMP;
                fb.term_a = INVALID_VAL;
                fb.succ0 = taken;
                fb.succ1 = INVALID_BB;
                if (taken < bb_len) {
                    reach_mask |= (1u << taken);
                    edge_reach[taken] |= b_bit;
                }
                st.branches_folded += 1u;
                st.changed = 1u;
            } else {
                if (fb.succ0 < bb_len) {
                    reach_mask |= (1u << fb.succ0);
                    edge_reach[fb.succ0] |= b_bit;
                }
                if (fb.succ1 < bb_len) {
                    reach_mask |= (1u << fb.succ1);
                    edge_reach[fb.succ1] |= b_bit;
                }
            }
        }
    }

    stats[tid] = st;
}

kernel void instcombine(
    device const FlatFnDesc* fns [[buffer(0)]],
    device FlatBlock* blocks [[buffer(1)]],
    device FlatInst* insts [[buffer(2)]],
    device FlatPhi* phis [[buffer(3)]],
    device const uint8_t* val_tys [[buffer(4)]],
    device FlatOptStats* stats [[buffer(5)]],
    constant uint32_t& num_fns [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_fns) return;
    FlatFnDesc desc = fns[tid];
    uint32_t bb_base = desc.bb_off;
    uint32_t bb_len = desc.bb_len;
    uint32_t val_base = desc.val_off;

    uint64_t const_mask = 0ull;
    uint64_t const_val[MAX_VALS];
    uint8_t alias[MAX_VALS];
    uint8_t un_op[MAX_VALS];
    uint8_t un_src[MAX_VALS];
    for (uint i = 0u; i < desc.val_len; ++i) {
        const_val[i] = 0ull;
        alias[i] = INVALID_BB;
        un_op[i] = INVALID_BB;
        un_src[i] = INVALID_BB;
    }

    FlatOptStats st = stats[tid];

    for (uint b = 0u; b < bb_len; ++b) {
        if (blocks[bb_base + b].reachable == 0u) continue;

        uint32_t p0 = blocks[bb_base + b].phi_off;
        uint32_t p1 = p0 + blocks[bb_base + b].phi_len;
        for (uint32_t pi = p0; pi < p1; ++pi) {
            device FlatPhi& fp = phis[pi];
            if ((fp.flags & PHI_FLAG_DEAD) != 0u) continue;
            if ((fp.flags & PHI_FLAG_FOLDED_CONST) != 0u) {
                const_mask |= (1ull << fp.dst);
                const_val[fp.dst] = fp.folded_const;
                continue;
            }
            for (uint k = 0u; k < fp.n_args; ++k) {
                fp.arg_val[k] = resolve_alias(alias, fp.arg_val[k]);
            }
        }

        uint32_t i0 = blocks[bb_base + b].inst_off;
        uint32_t i1 = i0 + blocks[bb_base + b].inst_len;
        for (uint32_t ii = i0; ii < i1; ++ii) {
            device FlatInst& fi = insts[ii];
            if ((fi.flags & INST_FLAG_DEAD) != 0u) continue;
            rewrite_inst_uses(fi, alias);

            if (fi.opcode == OP_INT_BIN && ty_is_scalar_gpr(fi.ty)) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                bool b_c = (fi.b < MAX_VALS) && ((const_mask & (1ull << fi.b)) != 0ull);
                bool is_comm = (fi.subop == 0u || fi.subop == 2u || fi.subop == 7u ||
                                fi.subop == 8u || fi.subop == 9u);
                if (b_c && !a_c) {
                    uint64_t imm = const_val[fi.b] & ty_mask(fi.ty);
                    bool traps = ((fi.subop == 3u || fi.subop == 5u) && imm == 0ull) ||
                                 ((fi.subop == 4u || fi.subop == 6u) &&
                                  (imm == 0ull || imm == ty_mask(fi.ty)));
                    fi.opcode = OP_INT_BIN_IMM;
                    fi.b = INVALID_VAL;
                    fi.imm = imm;
                    if (!traps) fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (a_c && !b_c && is_comm) {
                    uint64_t imm = const_val[fi.a] & ty_mask(fi.ty);
                    fi.opcode = OP_INT_BIN_IMM;
                    fi.a = fi.b;
                    fi.b = INVALID_VAL;
                    fi.imm = imm;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                }
            }

            if (fi.opcode == OP_ICMP && ty_is_scalar_gpr(fi.ty)) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                bool b_c = (fi.b < MAX_VALS) && ((const_mask & (1ull << fi.b)) != 0ull);
                if (b_c && !a_c) {
                    fi.opcode = OP_ICMP_IMM;
                    fi.imm = const_val[fi.b] & ty_mask(fi.ty);
                    fi.b = INVALID_VAL;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (a_c && !b_c) {
                    fi.opcode = OP_ICMP_IMM;
                    fi.subop = swap_icmp(fi.subop);
                    fi.imm = const_val[fi.a] & ty_mask(fi.ty);
                    fi.a = fi.b;
                    fi.b = INVALID_VAL;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                }
            }

            uint8_t opc = fi.opcode;
            if (opc == OP_CONST) {
                if (ty_is_scalar_gpr(fi.ty)) {
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = fi.imm & ty_mask(fi.ty);
                }
            } else if (opc == OP_COPY) {
                if (fi.a < MAX_VALS && ((const_mask & (1ull << fi.a)) != 0ull) && ty_is_scalar_gpr(fi.ty)) {
                    uint64_t c = const_val[fi.a] & ty_mask(fi.ty);
                    fi.opcode = OP_CONST;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                } else if (fi.a < MAX_VALS) {
                    alias[fi.dst] = uint8_t(fi.a);
                }
            } else if (opc == OP_INT_BIN && fi.a == fi.b && ty_is_scalar_gpr(fi.ty)) {
                if (fi.subop == 1u || fi.subop == 9u) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.b = INVALID_VAL;
                    fi.imm = 0ull;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = 0ull;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (fi.subop == 7u || fi.subop == 8u) {
                    uint16_t src = fi.a;
                    fi.opcode = OP_COPY;
                    fi.subop = 0u;
                    fi.b = INVALID_VAL;
                    if (src < MAX_VALS) alias[fi.dst] = uint8_t(src);
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_INT_BIN_IMM && ty_is_scalar_gpr(fi.ty)) {
                uint64_t mask = ty_mask(fi.ty);
                uint32_t bits = ty_bits(fi.ty);
                uint64_t imm = fi.imm & mask;
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && eval_int_bin(fi.ty, fi.subop, const_val[fi.a], imm, c)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                    continue;
                }
                uint32_t sh = uint32_t(imm) & (bits - 1u);
                bool to_copy = false;
                if (fi.subop == 0u || fi.subop == 1u || fi.subop == 8u || fi.subop == 9u) {
                    to_copy = (imm == 0ull);
                } else if (fi.subop == 2u || fi.subop == 3u || fi.subop == 4u) {
                    to_copy = (imm == 1ull);
                } else if (fi.subop == 7u) {
                    to_copy = (imm == mask);
                } else if (fi.subop == 10u || fi.subop == 11u || fi.subop == 12u || fi.subop == 15u) {
                    to_copy = (sh == 0u);
                }

                if (to_copy) {
                    uint16_t src = fi.a;
                    fi.opcode = OP_COPY;
                    fi.subop = 0u;
                    fi.imm = 0ull;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    if (src < MAX_VALS) alias[fi.dst] = uint8_t(src);
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if ((fi.subop == 2u && imm == 0ull) ||
                           (fi.subop == 7u && imm == 0ull) ||
                           ((fi.subop == 5u || fi.subop == 6u) && imm == 1ull)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = 0ull;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = 0ull;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (fi.subop == 8u && imm == mask) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = mask;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = mask;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (imm >= 2ull && ((imm & (imm - 1ull)) == 0ull)) {
                    uint32_t lo = uint32_t(imm);
                    uint32_t log2 = (lo != 0u) ? uint32_t(ctz(lo)) : (32u + uint32_t(ctz(uint32_t(imm >> 32u))));
                    if (log2 < bits) {
                        if (fi.subop == 2u) {
                            fi.subop = 10u;
                            fi.imm = uint64_t(log2);
                            st.insts_simplified += 1u;
                            st.changed = 1u;
                        } else if (fi.subop == 3u) {
                            fi.subop = 11u;
                            fi.imm = uint64_t(log2);
                            fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                            st.insts_simplified += 1u;
                            st.changed = 1u;
                        } else if (fi.subop == 5u) {
                            fi.subop = 7u;
                            fi.imm = imm - 1ull;
                            fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                            st.insts_simplified += 1u;
                            st.changed = 1u;
                        }
                    }
                }
            } else if (opc == OP_INT_UN && ty_is_scalar_gpr(fi.ty)) {
                uint16_t src = fi.a;
                bool is_inv = (fi.subop == 0u || fi.subop == 1u || fi.subop == 3u || fi.subop == 4u);
                uint64_t c = 0ull;
                if (src < MAX_VALS && ((const_mask & (1ull << src)) != 0ull) &&
                    eval_int_un(fi.ty, fi.subop, const_val[src], c)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                    continue;
                }
                if (is_inv && src < MAX_VALS && un_op[src] == fi.subop && un_src[src] != INVALID_BB) {
                    uint16_t orig = uint16_t(un_src[src]);
                    fi.opcode = OP_COPY;
                    fi.subop = 0u;
                    fi.a = orig;
                    alias[fi.dst] = uint8_t(orig);
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (src < MAX_VALS) {
                    un_op[fi.dst] = fi.subop;
                    un_src[fi.dst] = uint8_t(src);
                }
            } else if (opc == OP_ICMP && fi.a == fi.b && ty_is_scalar_gpr(fi.ty)) {
                uint64_t c = (fi.subop == 0u || fi.subop == 3u || fi.subop == 5u ||
                              fi.subop == 7u || fi.subop == 9u) ? 1ull : 0ull;
                uint8_t dst_ty = val_tys[val_base + uint32_t(fi.dst)];
                fi.opcode = OP_CONST;
                fi.subop = 0u;
                fi.ty = dst_ty;
                fi.a = INVALID_VAL;
                fi.b = INVALID_VAL;
                fi.imm = c;
                const_mask |= (1ull << fi.dst);
                const_val[fi.dst] = c;
                st.insts_simplified += 1u;
                st.changed = 1u;
            } else if (opc == OP_ICMP_IMM && ty_is_scalar_gpr(fi.ty)) {
                uint64_t c = 0ull;
                if (fi.a < MAX_VALS && ((const_mask & (1ull << fi.a)) != 0ull) &&
                    eval_icmp(fi.ty, fi.subop, const_val[fi.a], fi.imm, c)) {
                    uint8_t dst_ty = val_tys[val_base + uint32_t(fi.dst)];
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.ty = dst_ty;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_SELECT) {
                if (fi.a < MAX_VALS && ((const_mask & (1ull << fi.a)) != 0ull)) {
                    uint16_t chosen = (const_val[fi.a] != 0ull) ? fi.b : fi.c;
                    if (chosen < MAX_VALS && ((const_mask & (1ull << chosen)) != 0ull) && ty_is_scalar_gpr(fi.ty)) {
                        uint64_t c = const_val[chosen] & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.a = INVALID_VAL;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= (1ull << fi.dst);
                        const_val[fi.dst] = c;
                    } else {
                        fi.opcode = OP_COPY;
                        fi.a = chosen;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        if (chosen < MAX_VALS) alias[fi.dst] = uint8_t(chosen);
                    }
                    st.consts_folded += 1u;
                    st.changed = 1u;
                } else if (fi.b == fi.c) {
                    uint16_t chosen = fi.b;
                    fi.opcode = OP_COPY;
                    fi.a = chosen;
                    fi.b = INVALID_VAL;
                    fi.c = INVALID_VAL;
                    if (chosen < MAX_VALS) alias[fi.dst] = uint8_t(chosen);
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                }
            }
        }

        rewrite_term_uses(blocks[bb_base + b], alias);
    }

    stats[tid] = st;
}

inline void mark_uses_live(device const FlatInst& fi, thread uint64_t& live) {
    switch (fi.opcode) {
        case OP_COPY:
        case OP_INT_BIN_IMM:
        case OP_INT_UN:
        case OP_ICMP_IMM:
        case OP_ZEXT:
        case OP_SEXT:
        case OP_TRUNC:
        case OP_BITCAST:
        case OP_LOAD:
        case OP_SLOT_STORE:
            if (fi.a < MAX_VALS) live |= (1ull << fi.a);
            break;
        case OP_INT_BIN:
        case OP_ICMP:
        case OP_PTR_IDX:
        case OP_LOAD_IDX:
        case OP_STORE:
            if (fi.a < MAX_VALS) live |= (1ull << fi.a);
            if (fi.b < MAX_VALS) live |= (1ull << fi.b);
            break;
        case OP_SELECT:
        case OP_STORE_IDX:
            if (fi.a < MAX_VALS) live |= (1ull << fi.a);
            if (fi.b < MAX_VALS) live |= (1ull << fi.b);
            if (fi.c < MAX_VALS) live |= (1ull << fi.c);
            break;
        default:
            break;
    }
}

kernel void dce_liveness(
    device const FlatFnDesc* fns [[buffer(0)]],
    device const FlatBlock* blocks [[buffer(1)]],
    device FlatInst* insts [[buffer(2)]],
    device FlatPhi* phis [[buffer(3)]],
    device const uint8_t* val_tys [[buffer(4)]],
    device FlatOptStats* stats [[buffer(5)]],
    constant uint32_t& num_fns [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_fns) return;
    (void)val_tys;
    FlatFnDesc desc = fns[tid];
    uint32_t bb_base = desc.bb_off;
    uint32_t bb_len = desc.bb_len;

    uint64_t live = 0ull;
    FlatOptStats st = stats[tid];

    for (int bi = int(bb_len) - 1; bi >= 0; --bi) {
        uint b = uint(bi);
        device const FlatBlock& fb = blocks[bb_base + b];
        if (fb.reachable == 0u) continue;

        if (fb.term_kind == TERM_BR_IF || fb.term_kind == TERM_BR_ICMP_IMM) {
            if (fb.term_a < MAX_VALS) live |= (1ull << fb.term_a);
        } else if (fb.term_kind == TERM_BR_ICMP) {
            if (fb.term_a < MAX_VALS) live |= (1ull << fb.term_a);
            if (fb.term_b < MAX_VALS) live |= (1ull << fb.term_b);
        } else if (fb.term_kind == TERM_RET) {
            for (uint k = 0u; k < fb.ret_len; ++k) {
                uint16_t v = fb.ret_vals[k];
                if (v < MAX_VALS) live |= (1ull << v);
            }
        }

        uint32_t i0 = fb.inst_off;
        uint32_t i1 = i0 + fb.inst_len;
        for (int ii = int(i1) - 1; ii >= int(i0); --ii) {
            device FlatInst& fi = insts[uint(ii)];
            if ((fi.flags & INST_FLAG_DEAD) != 0u) continue;
            bool has_se = (fi.flags & INST_FLAG_SIDE_EFFECT) != 0u;
            bool dst_live = (fi.dst < MAX_VALS) && ((live & (1ull << fi.dst)) != 0ull);
            if (has_se || dst_live) {
                mark_uses_live(fi, live);
            } else {
                fi.flags |= INST_FLAG_DEAD;
                st.insts_killed += 1u;
                st.changed = 1u;
            }
        }

        uint32_t p0 = fb.phi_off;
        uint32_t p1 = p0 + fb.phi_len;
        for (uint32_t pi = p0; pi < p1; ++pi) {
            device FlatPhi& fp = phis[pi];
            if ((fp.flags & PHI_FLAG_DEAD) != 0u) continue;
            bool dst_live = (fp.dst < MAX_VALS) && ((live & (1ull << fp.dst)) != 0ull);
            if (!dst_live) {
                fp.flags |= PHI_FLAG_DEAD;
                st.insts_killed += 1u;
                st.changed = 1u;
            } else if ((fp.flags & PHI_FLAG_FOLDED_CONST) == 0u) {
                for (uint k = 0u; k < fp.n_args; ++k) {
                    uint8_t pred = fp.pred_bb[k];
                    if (pred < bb_len) {
                        device const FlatBlock& pfb = blocks[bb_base + pred];
                        bool edge_live = (pfb.reachable != 0u) &&
                            ((pfb.term_kind == TERM_JUMP && pfb.succ0 == b) ||
                             ((pfb.term_kind == TERM_BR_IF || pfb.term_kind == TERM_BR_ICMP ||
                               pfb.term_kind == TERM_BR_ICMP_IMM) &&
                              (pfb.succ0 == b || pfb.succ1 == b)));
                        if (edge_live) {
                            uint16_t v = fp.arg_val[k];
                            if (v < MAX_VALS) live |= (1ull << v);
                        }
                    }
                }
            }
        }
    }

    stats[tid] = st;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp;
    use crate::ir::{CallInfo, CallTarget, StackSlot};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn range(&mut self, n: usize) -> usize {
            (self.next() as usize) % n
        }
    }

    fn make_empty_fn() -> SsaFn {
        SsaFn::new(0, String::new())
    }

    fn new_val(f: &mut SsaFn, ty: Ty) -> Val {
        f.new_val(ty)
    }

    fn build_random_small_fn(rng: &mut Rng, id: u32) -> SsaFn {
        let mut f = SsaFn::new(id, format!("fn_{id}"));
        let tys = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];
        let main_ty = tys[rng.range(tys.len())];
        let p0 = new_val(&mut f, main_ty);
        let p1 = new_val(&mut f, main_ty);
        let mut entry = Block::empty();
        entry.insts.push(Inst::Param { dst: p0, ty: main_ty, reg: AbiReg::Gpr(0) });
        entry.insts.push(Inst::Param { dst: p1, ty: main_ty, reg: AbiReg::Gpr(1) });

        // Pool of available values of `main_ty`.
        let mut pool = vec![p0, p1];

        // Emit 2..4 constants (including edge values: 0, 1, pow2, all_ones, MIN).
        let edge_consts: [u64; 8] = [
            0,
            1,
            2,
            8,
            16,
            main_ty.mask_u64(),
            1u64 << (main_ty.bits() - 1),
            rng.next() & main_ty.mask_u64(),
        ];
        for _ in 0..(2 + rng.range(3)) {
            let c = new_val(&mut f, main_ty);
            let val = edge_consts[rng.range(edge_consts.len())];
            entry.insts.push(Inst::Const { dst: c, ty: main_ty, val });
            pool.push(c);
        }

        let bin_ops = [
            IntBinOp::Add,
            IntBinOp::Sub,
            IntBinOp::Mul,
            IntBinOp::UDiv,
            IntBinOp::SDiv,
            IntBinOp::URem,
            IntBinOp::SRem,
            IntBinOp::And,
            IntBinOp::Or,
            IntBinOp::Xor,
            IntBinOp::Shl,
            IntBinOp::LShr,
            IntBinOp::AShr,
            IntBinOp::Ror,
        ];
        let un_ops = [
            IntUnOp::Neg,
            IntUnOp::Not,
            IntUnOp::Clz,
            IntUnOp::Rbit,
            IntUnOp::Bswap,
            IntUnOp::Popcnt,
        ];
        let cmp_ops = [
            ICmpOp::Eq,
            ICmpOp::Ne,
            ICmpOp::ULt,
            ICmpOp::ULe,
            ICmpOp::UGt,
            ICmpOp::UGe,
            ICmpOp::SLt,
            ICmpOp::SLe,
            ICmpOp::SGt,
            ICmpOp::SGe,
        ];

        // Emit 8..18 random arithmetic/unary/cmp/select/cast/dead ops in entry.
        let n_ops = 8 + rng.range(11);
        for _ in 0..n_ops {
            if f.val_ty.len() + 6 >= MAX_VALS {
                break;
            }
            match rng.range(8) {
                0 | 1 => {
                    let op = bin_ops[rng.range(bin_ops.len())];
                    let lhs = pool[rng.range(pool.len())];
                    let rhs = pool[rng.range(pool.len())];
                    // Avoid dynamic traps in interpreter by keeping div/rem non-zero / non--1.
                    if op.divides() {
                        let safe = new_val(&mut f, main_ty);
                        let imm = (2 + rng.range(13)) as u64;
                        entry.insts.push(Inst::Const { dst: safe, ty: main_ty, val: imm });
                        let dst = new_val(&mut f, main_ty);
                        entry.insts.push(Inst::IntBin { dst, ty: main_ty, op, lhs, rhs: safe });
                        pool.push(dst);
                    } else {
                        let dst = new_val(&mut f, main_ty);
                        entry.insts.push(Inst::IntBin { dst, ty: main_ty, op, lhs, rhs });
                        pool.push(dst);
                    }
                }
                2 => {
                    let mut op = bin_ops[rng.range(bin_ops.len())];
                    if matches!(main_ty, Ty::I32 | Ty::I64) && rng.range(5) == 0 {
                        op = if rng.range(2) == 0 { IntBinOp::MulHU } else { IntBinOp::MulHS };
                    }
                    let lhs = pool[rng.range(pool.len())];
                    let mut imm = edge_consts[rng.range(edge_consts.len())];
                    if op.divides() && (imm == 0 || imm == main_ty.mask_u64()) {
                        imm = 4;
                    }
                    let dst = new_val(&mut f, main_ty);
                    entry.insts.push(Inst::IntBinImm { dst, ty: main_ty, op, lhs, imm });
                    pool.push(dst);
                }
                3 => {
                    let op = un_ops[rng.range(un_ops.len())];
                    let src = pool[rng.range(pool.len())];
                    let dst = new_val(&mut f, main_ty);
                    entry.insts.push(Inst::IntUn { dst, ty: main_ty, op, src });
                    pool.push(dst);
                }
                4 => {
                    // Double involution (Not(Not(x)) or Neg(Neg(x))) to exercise instcombine.
                    let op = if rng.range(2) == 0 { IntUnOp::Not } else { IntUnOp::Neg };
                    let src = pool[rng.range(pool.len())];
                    let mid = new_val(&mut f, main_ty);
                    let dst = new_val(&mut f, main_ty);
                    entry.insts.push(Inst::IntUn { dst: mid, ty: main_ty, op, src });
                    entry.insts.push(Inst::IntUn { dst, ty: main_ty, op, src: mid });
                    pool.push(dst);
                }
                5 => {
                    let op = cmp_ops[rng.range(cmp_ops.len())];
                    let lhs = pool[rng.range(pool.len())];
                    let rhs = pool[rng.range(pool.len())];
                    let cond = new_val(&mut f, Ty::I8);
                    let tval = pool[rng.range(pool.len())];
                    let fval = pool[rng.range(pool.len())];
                    let dst = new_val(&mut f, main_ty);
                    entry.insts.push(Inst::ICmp { dst: cond, ty: main_ty, op, lhs, rhs });
                    entry.insts.push(Inst::Select { dst, ty: main_ty, cond, tval, fval });
                    pool.push(dst);
                }
                6 => {
                    // Cast round-trip (ZExt/SExt/Trunc).
                    let src = pool[rng.range(pool.len())];
                    if main_ty != Ty::I64 {
                        let wide = new_val(&mut f, Ty::I64);
                        let back = new_val(&mut f, main_ty);
                        if rng.range(2) == 0 {
                            entry.insts.push(Inst::ZExt { dst: wide, dst_ty: Ty::I64, src_ty: main_ty, src });
                        } else {
                            entry.insts.push(Inst::SExt { dst: wide, dst_ty: Ty::I64, src_ty: main_ty, src });
                        }
                        entry.insts.push(Inst::Trunc { dst: back, dst_ty: main_ty, src_ty: Ty::I64, src: wide });
                        pool.push(back);
                    } else {
                        let narrow = new_val(&mut f, Ty::I32);
                        let back = new_val(&mut f, Ty::I64);
                        entry.insts.push(Inst::Trunc { dst: narrow, dst_ty: Ty::I32, src_ty: Ty::I64, src });
                        entry.insts.push(Inst::ZExt { dst: back, dst_ty: Ty::I64, src_ty: Ty::I32, src: narrow });
                        pool.push(back);
                    }
                }
                _ => {
                    // Pure dead chain to exercise DCE.
                    let lhs = pool[rng.range(pool.len())];
                    let dead = new_val(&mut f, main_ty);
                    entry.insts.push(Inst::IntBinImm {
                        dst: dead,
                        ty: main_ty,
                        op: IntBinOp::Xor,
                        lhs,
                        imm: 0x55 & main_ty.mask_u64(),
                    });
                }
            }
        }

        // Half single-block, half 4-block diamond with Phi (some constant branches, some dynamic).
        let make_diamond = rng.range(2) == 0 && f.val_ty.len() + 6 <= MAX_VALS;
        if !make_diamond {
            let ret_v = *pool.last().unwrap();
            entry.term = Terminator::Ret(vec![(AbiReg::Gpr(0), main_ty, ret_v)]);
            f.blocks.push(entry);
            return f;
        }

        let br_a = pool[rng.range(pool.len())];
        let br_b = pool[rng.range(pool.len())];
        let cmp = cmp_ops[rng.range(cmp_ops.len())];
        entry.term = match rng.range(3) {
            0 => Terminator::BrICmp {
                ty: main_ty,
                op: cmp,
                lhs: br_a,
                rhs: br_b,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            1 => Terminator::BrICmpImm {
                ty: main_ty,
                op: cmp,
                lhs: br_a,
                imm: edge_consts[rng.range(edge_consts.len())],
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            _ => {
                let c = new_val(&mut f, Ty::I8);
                entry.insts.push(Inst::Const { dst: c, ty: Ty::I8, val: rng.range(2) as u64 });
                Terminator::BrIf { cond: c, then_bb: BlockId(1), else_bb: BlockId(2) }
            }
        };

        let mut b1 = Block::empty();
        let v1 = new_val(&mut f, main_ty);
        b1.insts.push(Inst::IntBinImm {
            dst: v1,
            ty: main_ty,
            op: IntBinOp::Add,
            lhs: pool[rng.range(pool.len())],
            imm: 7 & main_ty.mask_u64(),
        });
        b1.term = Terminator::Jump(BlockId(3));

        let mut b2 = Block::empty();
        let v2 = new_val(&mut f, main_ty);
        b2.insts.push(Inst::IntBinImm {
            dst: v2,
            ty: main_ty,
            op: IntBinOp::Xor,
            lhs: pool[rng.range(pool.len())],
            imm: 13 & main_ty.mask_u64(),
        });
        b2.term = Terminator::Jump(BlockId(3));

        let mut b3 = Block::empty();
        let merged = new_val(&mut f, main_ty);
        b3.phis.push(Phi {
            dst: merged,
            ty: main_ty,
            args: vec![(BlockId(1), v1), (BlockId(2), v2)],
        });
        let out = new_val(&mut f, main_ty);
        b3.insts.push(Inst::IntBinImm {
            dst: out,
            ty: main_ty,
            op: IntBinOp::Add,
            lhs: merged,
            imm: 0,
        });
        b3.term = Terminator::Ret(vec![(AbiReg::Gpr(0), main_ty, out)]);

        f.blocks.push(entry);
        f.blocks.push(b1);
        f.blocks.push(b2);
        f.blocks.push(b3);
        f
    }

    #[test]
    fn eligibility_and_roundtrip_verify() {
        // 1. Cyclic function must be rejected.
        let mut cyc = make_empty_fn();
        let mut b0 = Block::empty();
        b0.term = Terminator::Jump(BlockId(0));
        cyc.blocks.push(b0);
        cyc.new_val(Ty::I64);
        assert!(!is_eligible(&cyc), "cyclic CFG must be rejected");

        // 2. Function with Call must be rejected.
        let mut with_call = make_empty_fn();
        let r = with_call.new_val(Ty::I64);
        let mut b0 = Block::empty();
        b0.insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
            lpad: None,
            lpad_catch: false,
        })));
        b0.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        with_call.blocks.push(b0);
        assert!(!is_eligible(&with_call), "Call inst must be rejected");

        // 3. Valid small acyclic diamond must be accepted and round-trip cleanly.
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
        let orig = build_random_small_fn(&mut rng, 7);
        assert!(is_eligible(&orig));
        orig.verify().expect("orig must verify");

        let host = MetalContext::host_only();
        let batch = pack_small_fns(&host, std::slice::from_ref(&orig)).unwrap();
        assert_eq!(batch.num_fns(), 1);
        let mut unpacked = vec![orig.clone()];
        unpack_into_fns(&batch, &mut unpacked);
        unpacked[0].verify().expect("unpacked roundtrip must verify");
        assert_eq!(orig.blocks.len(), unpacked[0].blocks.len());
    }

    #[test]
    fn hostile_soundness_div_by_zero_min_div_neg1_and_stores() {
        // Build a function containing:
        //  (a) unused `10 / 0` (must NOT fold AND must NOT be DCE'd!)
        //  (b) unused `i64::MIN / -1` (must NOT fold AND must NOT be DCE'd!)
        //  (c) unused `i32::MIN % -1` (must NOT fold AND must NOT be DCE'd!)
        //  (d) `SlotStore` to a stack slot (must NOT be DCE'd!)
        let mut f = SsaFn::new(0, "hostile".to_string());
        f.slots.push(StackSlot { size: 8, align: 8, orig_off: 0, escaped: false, dead: false });
        let p0 = f.new_val(Ty::I64);
        let c10 = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let div0 = f.new_val(Ty::I64);
        let cmin64 = f.new_val(Ty::I64);
        let cneg1_64 = f.new_val(Ty::I64);
        let sdiv_ovf = f.new_val(Ty::I64);
        let cmin32 = f.new_val(Ty::I32);
        let cneg1_32 = f.new_val(Ty::I32);
        let srem_ovf = f.new_val(Ty::I32);
        let dead_add = f.new_val(Ty::I64);

        let mut b0 = Block::empty();
        b0.insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c10, ty: Ty::I64, val: 10 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::IntBin { dst: div0, ty: Ty::I64, op: IntBinOp::UDiv, lhs: c10, rhs: c0 },
            Inst::Const { dst: cmin64, ty: Ty::I64, val: i64::MIN as u64 },
            Inst::Const { dst: cneg1_64, ty: Ty::I64, val: u64::MAX },
            Inst::IntBin { dst: sdiv_ovf, ty: Ty::I64, op: IntBinOp::SDiv, lhs: cmin64, rhs: cneg1_64 },
            Inst::Const { dst: cmin32, ty: Ty::I32, val: i32::MIN as u32 as u64 },
            Inst::Const { dst: cneg1_32, ty: Ty::I32, val: 0xFFFF_FFFF },
            Inst::IntBin { dst: srem_ovf, ty: Ty::I32, op: IntBinOp::SRem, lhs: cmin32, rhs: cneg1_32 },
            Inst::SlotStore { ty: Ty::I64, slot: SlotId(0), off: 0, val: p0 },
            Inst::IntBinImm { dst: dead_add, ty: Ty::I64, op: IntBinOp::Add, lhs: p0, imm: 123 },
        ];
        b0.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, p0)]);
        f.blocks.push(b0);
        f.verify().unwrap();

        let mut cpu_fns = vec![f.clone()];
        let cpu_rep = optimize_small_fns_cpu(&mut cpu_fns);
        cpu_fns[0].verify().unwrap();
        assert_eq!(cpu_rep.eligible_fns, 1);

        let check_preserved = |opt_fn: &SsaFn| {
            let insts = &opt_fn.blocks[0].insts;
            assert!(insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::UDiv, .. })), "div0 must survive");
            assert!(
                insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::SDiv, .. })),
                "MIN/-1 sdiv must survive"
            );
            assert!(
                insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::SRem, .. })),
                "MIN%-1 srem must survive"
            );
            assert!(insts.iter().any(|i| matches!(i, Inst::SlotStore { .. })), "SlotStore must survive");
            assert!(
                !insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::Add, imm: 123, .. })),
                "pure dead add must be DCE'd"
            );
        };
        check_preserved(&cpu_fns[0]);

        if let Ok(mut ctx) = MetalContext::empty() {
            if ctx.has_device() {
                let mut gpu_fns = vec![f];
                optimize_small_fns_gpu(&mut ctx, &mut gpu_fns).unwrap();
                gpu_fns[0].verify().unwrap();
                check_preserved(&gpu_fns[0]);
                assert_eq!(gpu_fns[0].blocks[0].insts, cpu_fns[0].blocks[0].insts);
            }
        }
    }

    #[test]
    fn no_gpu_fallback_matches_cpu_oracle() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        let orig: Vec<SsaFn> = (0..64).map(|i| build_random_small_fn(&mut rng, i)).collect();
        let mut auto_fns = orig.clone();
        let mut cpu_fns = orig;

        let rep_auto = optimize_small_fns_auto(None, &mut auto_fns);
        let rep_cpu = optimize_small_fns_cpu(&mut cpu_fns);

        assert!(!rep_auto.used_gpu);
        assert_eq!(rep_auto.eligible_fns, rep_cpu.eligible_fns);
        assert_eq!(rep_auto.consts_folded, rep_cpu.consts_folded);
        assert_eq!(rep_auto.insts_killed, rep_cpu.insts_killed);
        for (a, b) in auto_fns.iter().zip(&cpu_fns) {
            assert_eq!(a.blocks.len(), b.blocks.len());
            for (ba, bb) in a.blocks.iter().zip(&b.blocks) {
                assert_eq!(ba.insts, bb.insts);
                assert_eq!(ba.phis, bb.phis);
                assert_eq!(ba.term, bb.term);
            }
        }
    }

    #[test]
    fn differential_oracle_2048_small_fns_gpu_vs_cpu_and_interp() {
        const N: usize = 2048;
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let orig: Vec<SsaFn> = (0..N as u32).map(|i| build_random_small_fn(&mut rng, i)).collect();

        let host = MetalContext::host_only();
        let mut cpu_batch = pack_small_fns(&host, &orig).unwrap();
        assert_eq!(cpu_batch.num_fns(), N);
        optimize_batch_cpu(&mut cpu_batch);

        let mut cpu_fns = orig.clone();
        unpack_into_fns(&cpu_batch, &mut cpu_fns);

        // Triple-check CPU oracle against SSA interpreter & verifier on every function.
        let test_inputs: [(u64, u64); 4] = [
            (0, 0),
            (1, 0xFFFF_FFFF_FFFF_FFFF),
            (0x1234_5678_9ABC_DEF0, 0x0F0F_F0F0_5555_AAAA),
            (42, 7),
        ];
        for (idx, (before, after)) in orig.iter().zip(&cpu_fns).enumerate() {
            after.verify().unwrap_or_else(|e| panic!("fn {idx} failed verify: {e}"));
            for &(a0, a1) in &test_inputs {
                let r_before = interp::run_with(before, &[a0, a1], 32, |_, _| {});
                let r_after = interp::run_with(after, &[a0, a1], 32, |_, _| {});
                assert_eq!(
                    r_before, r_after,
                    "fn {idx} semantic mismatch on inputs ({a0:#x}, {a1:#x})"
                );
            }
        }

        // Run the exact same 2,048 functions on the real Apple M5 Metal GPU and assert 100% bit-exactness!
        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        if !ctx.has_device() {
            return;
        }
        let mut gpu_batch = pack_small_fns(&ctx, &orig).unwrap();
        let gpu_ms = dispatch_gpu(&mut ctx, &mut gpu_batch).expect("dispatch_gpu");
        assert_eq!(gpu_batch.insts.as_slice(), cpu_batch.insts.as_slice(), "FlatInst GPU != CPU");
        assert_eq!(gpu_batch.blocks.as_slice(), cpu_batch.blocks.as_slice(), "FlatBlock GPU != CPU");
        assert_eq!(gpu_batch.phis.as_slice(), cpu_batch.phis.as_slice(), "FlatPhi GPU != CPU");
        assert_eq!(gpu_batch.stats.as_slice(), cpu_batch.stats.as_slice(), "FlatOptStats GPU != CPU");

        let mut gpu_fns = orig;
        unpack_into_fns(&gpu_batch, &mut gpu_fns);
        for (idx, (g, c)) in gpu_fns.iter().zip(&cpu_fns).enumerate() {
            g.verify().unwrap_or_else(|e| panic!("gpu fn {idx} failed verify: {e}"));
            assert_eq!(g.blocks.len(), c.blocks.len());
            for (bg, bc) in g.blocks.iter().zip(&c.blocks) {
                assert_eq!(bg.insts, bc.insts);
                assert_eq!(bg.phis, bc.phis);
                assert_eq!(bg.term, bc.term);
            }
        }
        let (cf, simp, kill, br, phi, chg) = gpu_batch.aggregate_stats();
        eprintln!(
            "[gpu_batch] 2048-fn differential oracle 100% BIT-EXACT in {gpu_ms:.3} ms GPU \
             (folded={cf}, simp={simp}, killed={kill}, br={br}, phi={phi}, changed={chg}/{N})"
        );
    }

    #[test]
    fn diamond_phi_const_branch_prunes_unreachable_block_and_folds_phi() {
        let mut f = SsaFn::new(99, "diamond_const_br".to_string());
        let p0 = f.new_val(Ty::I64);
        let c5 = f.new_val(Ty::I64);
        let c10 = f.new_val(Ty::I64);
        let c20 = f.new_val(Ty::I64);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let phi_v = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);

        let mut b0 = Block::empty();
        b0.insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c5, ty: Ty::I64, val: 5 },
        ];
        b0.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: c5,
            imm: 5,
            then_bb: BlockId(1),
            else_bb: BlockId(2),
        };

        let mut b1 = Block::empty();
        b1.insts = vec![
            Inst::Const { dst: c10, ty: Ty::I64, val: 10 },
            Inst::IntBinImm { dst: v1, ty: Ty::I64, op: IntBinOp::Mul, lhs: c10, imm: 4 },
        ];
        b1.term = Terminator::Jump(BlockId(3));

        let mut b2 = Block::empty();
        b2.insts = vec![
            Inst::Const { dst: c20, ty: Ty::I64, val: 20 },
            Inst::IntBin { dst: v2, ty: Ty::I64, op: IntBinOp::Add, lhs: c20, rhs: p0 },
        ];
        b2.term = Terminator::Jump(BlockId(3));

        let mut b3 = Block::empty();
        b3.phis.push(Phi {
            dst: phi_v,
            ty: Ty::I64,
            args: vec![(BlockId(1), v1), (BlockId(2), v2)],
        });
        b3.insts.push(Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: phi_v, rhs: p0 });
        b3.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);

        f.blocks = vec![b0, b1, b2, b3];
        f.verify().unwrap();

        let mut cpu_fns = vec![f.clone()];
        let rep = optimize_small_fns_cpu(&mut cpu_fns);
        cpu_fns[0].verify().unwrap();
        assert_eq!(rep.branches_folded, 1, "constant BrICmpImm must fold to Jump");
        assert_eq!(rep.phis_folded, 1, "single-reachable-pred Phi must fold to Const(40)");
        assert_eq!(cpu_fns[0].blocks.len(), 3, "unreachable b2 must be pruned");
        assert!(cpu_fns[0].blocks[2].phis.is_empty(), "folded Phi must be replaced/eliminated");

        let r_before = interp::run_with(&f, &[7], 16, |_, _| {});
        let r_after = interp::run_with(&cpu_fns[0], &[7], 16, |_, _| {});
        assert_eq!(r_before, r_after);
        assert_eq!(r_after.end, interp::End::Ret(vec![47]));

        if let Ok(mut ctx) = MetalContext::empty() {
            if ctx.has_device() {
                let mut gpu_fns = vec![f];
                let grep = optimize_small_fns_gpu(&mut ctx, &mut gpu_fns).unwrap();
                gpu_fns[0].verify().unwrap();
                assert_eq!(grep.branches_folded, 1);
                assert_eq!(grep.phis_folded, 1);
                assert_eq!(gpu_fns[0].blocks.len(), 3);
                assert_eq!(
                    interp::run_with(&gpu_fns[0], &[7], 16, |_, _| {}),
                    r_after
                );
            }
        }
    }

    #[test]
    fn benchmark_16384_small_fns_m5_metal_throughput() {
        const N: usize = 16_384;
        let mut rng = Rng(0xC0DE_2026_1229_0131);
        let orig: Vec<SsaFn> = (0..N as u32).map(|i| build_random_small_fn(&mut rng, i)).collect();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        if !ctx.has_device() {
            return;
        }
        // Prewarm the Metal library so the measured dispatch reflects steady-state kernel speed.
        register(&mut ctx).unwrap();
        ctx.prewarm_all().unwrap();

        let t_pack = Instant::now();
        let mut gpu_batch = pack_small_fns(&ctx, &orig).unwrap();
        let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = dispatch_gpu(&mut ctx, &mut gpu_batch).expect("dispatch_gpu 16384");

        let host = MetalContext::host_only();
        let mut cpu_batch = pack_small_fns(&host, &orig).unwrap();
        let cpu_ms = optimize_batch_cpu(&mut cpu_batch);

        assert_eq!(gpu_batch.insts.as_slice(), cpu_batch.insts.as_slice(), "16384-fn GPU != CPU");
        assert_eq!(gpu_batch.blocks.as_slice(), cpu_batch.blocks.as_slice(), "16384-fn blocks GPU != CPU");
        assert_eq!(gpu_batch.stats.as_slice(), cpu_batch.stats.as_slice(), "16384-fn stats GPU != CPU");

        let gpu_fns_per_ms = N as f64 / gpu_ms.max(1e-6);
        let cpu_fns_per_ms = N as f64 / cpu_ms.max(1e-6);
        let (cf, simp, kill, br, phi, chg) = gpu_batch.aggregate_stats();
        eprintln!(
            "[gpu_batch] 16,384 fns M5 Metal GPU: {gpu_ms:.3} ms ({gpu_fns_per_ms:.0} fns/ms) | \
             CPU 1T: {cpu_ms:.3} ms ({cpu_fns_per_ms:.0} fns/ms) | speedup: {:.2}x | \
             pack: {pack_ms:.2} ms | folded={cf} simp={simp} killed={kill} br={br} phi={phi} chg={chg}",
            cpu_ms / gpu_ms.max(1e-6),
        );
    }
}
