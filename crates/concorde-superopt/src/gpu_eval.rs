//! Metal GPU parallel candidate evaluator & 128-bit Observational-Equivalence semantic fingerprinter:
//! - Legacy 8-op scalar path (`superopt_eval_batch`, up to 65,536 cands/dispatch)
//! - Wave 65 SOTA 128-op ARM64 + 128-bit NEON SIMD path (`superopt_eval_super` & `superopt_fingerprint_super`,
//!   up to `262,144` candidates/dispatch with Rule-0 `< 50 ms` automatic chunking and 100% bit-exact CPU fallback).

use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext};

use crate::slice::{Inst, MAX_CAND_INSTS, MAX_INPUTS, Program, Width, eval_inst, op};

/// Maximum legacy candidates evaluated in a single Metal compute dispatch.
pub const MAX_GPU_BATCH: usize = 65_536;
/// Maximum Wave 65 `GpuSuperCand`s evaluated in a single Metal compute dispatch (`262,144`).
pub const MAX_SUPER_GPU_BATCH: usize = 262_144;
/// Rule-0 safe chunk cap for dense (non-early-exit) GPU semantic fingerprinting when `n_vecs > 32`.
const MAX_SUPER_FP_DENSE_BATCH: usize = 65_536;
/// Number of adversarial test vectors packed into `GpuVecs` / `GpuSuperVecs`.
pub const N_FAST_VECS: usize = 64;
/// Minimum batch size where Metal dispatch beats CPU evaluation overhead.
pub const GPU_MIN_BATCH: usize = 1024;
/// Maximum passing candidate indices recorded per dispatch.
const MAX_MATCHES: usize = 8192;
const TG_SIZE: usize = 256;

/// Maximum ops inside `GpuSuperCand` (matches `isa::MAX_SUPER_OPS`).
pub const MAX_SUPER_GPU_OPS: usize = 24;
/// Maximum inputs inside `GpuSuperVecs` (matches `isa::MAX_SUPER_INPUTS`).
pub const MAX_SUPER_GPU_INPUTS: usize = 8;
/// Maximum 128-bit constants inside `GpuSuperVecs::consts` (matches `isa::MAX_CONST_POOL`).
pub const MAX_SUPER_GPU_CONSTS: usize = 8;
/// GPU pool opcode for wide 64-bit scalar `Const` (`vecs.consts[imm & 7].lo`).
pub const SUPER_OP_CONST_POOL: u8 = 128;
/// GPU pool opcode for 128-bit `ConstVec` (`vecs.consts[imm & 7]`).
pub const SUPER_OP_CONST_VEC_POOL: u8 = 129;

const KERNEL_NAME: &str = "superopt_eval_batch";
const SUPER_EVAL_KERNEL: &str = "superopt_eval_super";
const SUPER_FP_KERNEL: &str = "superopt_fingerprint_super";
const SHADER_SOURCES: &[(&str, &str)] =
    &[("superopt_eval.metal", include_str!("../shaders/superopt_eval.metal"))];

pub const SPEC: LibrarySpec<'static> = LibrarySpec {
    label: "concorde-superopt/eval",
    sources: SHADER_SOURCES,
    kernels: &[KERNEL_NAME, SUPER_EVAL_KERNEL, SUPER_FP_KERNEL],
};

// ============================================================================
// Legacy POD Structs (`superopt_eval_batch`)
// ============================================================================

/// Compact 8-byte POD instruction matching `shaders/superopt_eval.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct GpuInst {
    pub word0: u32,
    pub imm: u32,
}

/// Compact 72-byte POD candidate program (`<= 8` instructions) matching `shaders/superopt_eval.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct GpuCand {
    pub header: u32,
    pub pad: u32,
    pub insts: [GpuInst; MAX_CAND_INSTS],
}

/// 64 adversarial 64-bit test vectors + constant pool matching `shaders/superopt_eval.metal`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuVecs {
    pub width: u32,
    pub n_vecs: u32,
    pub n_inputs: u32,
    pub pad: u32,
    pub mask: u64,
    pub sign_bit: u64,
    pub consts: [u64; 4],
    pub inputs: [[u64; MAX_INPUTS]; N_FAST_VECS],
    pub expected: [u64; N_FAST_VECS],
}

impl Default for GpuVecs {
    fn default() -> Self {
        Self {
            width: 64,
            n_vecs: 0,
            n_inputs: 1,
            pad: 0,
            mask: u64::MAX,
            sign_bit: 1u64 << 63,
            consts: [0; 4],
            inputs: [[0; MAX_INPUTS]; N_FAST_VECS],
            expected: [0; N_FAST_VECS],
        }
    }
}

// ============================================================================
// Wave 65 POD Structs (`superopt_eval_super` & `superopt_fingerprint_super`)
// ============================================================================

/// 8-byte aligned 128-bit value matching `struct GpuVal128` in `shaders/superopt_eval.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash)]
pub struct GpuVal128 {
    pub lo: u64,
    pub hi: u64,
}

/// Compact 8-byte POD extended instruction matching `struct GpuSuperInst` in `shaders/superopt_eval.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct GpuSuperInst {
    pub word0: u32,
    pub imm: u32,
}

/// Compact 200-byte POD extended candidate program (`<= 24` ops) matching `struct GpuSuperCand`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct GpuSuperCand {
    pub header: u32,
    pub pad: u32,
    pub insts: [GpuSuperInst; MAX_SUPER_GPU_OPS],
}

/// 64 adversarial/CEGIS 128-bit test vectors + 8-entry 128-bit constant pool (`9,376` bytes `< 64 KiB` Metal constant limit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuSuperVecs {
    pub ty: u32,
    pub bits: u32,
    pub n_vecs: u32,
    pub n_inputs: u32,
    pub mask: u64,
    pub pad: u64,
    pub consts: [GpuVal128; MAX_SUPER_GPU_CONSTS],
    pub inputs: [[GpuVal128; MAX_SUPER_GPU_INPUTS]; N_FAST_VECS],
    pub expected: [GpuVal128; N_FAST_VECS],
}

impl Default for GpuSuperVecs {
    fn default() -> Self {
        Self {
            ty: 3,
            bits: 64,
            n_vecs: 0,
            n_inputs: 1,
            mask: u64::MAX,
            pad: 0,
            consts: [GpuVal128::default(); MAX_SUPER_GPU_CONSTS],
            inputs: [[GpuVal128::default(); MAX_SUPER_GPU_INPUTS]; N_FAST_VECS],
            expected: [GpuVal128::default(); N_FAST_VECS],
        }
    }
}

/// 128-bit Observational-Equivalence semantic fingerprint written by `superopt_fingerprint_super`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash)]
pub struct GpuFingerprint {
    pub h0: u64,
    pub h1: u64,
}

impl GpuFingerprint {
    #[inline]
    pub const fn to_u128(self) -> u128 {
        (self.h0 as u128) | ((self.h1 as u128) << 64)
    }
}

// ============================================================================
// Legacy Packing & CPU Reference Evaluator
// ============================================================================

/// Packs `prog` into a POD `GpuCand` using `consts` pool for wide 64-bit immediates.
pub fn pack_candidate(prog: &Program, consts: &[u64; 4]) -> Option<GpuCand> {
    if prog.insts.len() > MAX_CAND_INSTS {
        return None;
    }
    let mut cand = GpuCand {
        header: (prog.insts.len() as u32) | ((prog.out_reg as u32) << 8),
        pad: 0,
        insts: [GpuInst::default(); MAX_CAND_INSTS],
    };
    let mask = prog.width.mask();
    for (idx, inst) in prog.insts.iter().enumerate() {
        let mut opc = inst.op;
        let imm32: u32 = match opc {
            op::CONST => {
                let v = inst.imm & mask;
                let sext_roundtrip = ((v as i32) as i64 as u64) & mask;
                if sext_roundtrip == v {
                    v as u32
                } else if let Some(pi) = consts.iter().position(|&c| (c & mask) == v) {
                    opc = op::CONST_POOL;
                    pi as u32
                } else {
                    return None;
                }
            }
            op::ADD_IMM | op::SUB_IMM | op::AND_IMM | op::OR_IMM | op::XOR_IMM => {
                let v = inst.imm & mask;
                let sext_roundtrip = ((v as i32) as i64 as u64) & mask;
                if sext_roundtrip != v {
                    return None;
                }
                v as u32
            }
            op::LSL_IMM | op::LSR_IMM | op::ASR_IMM | op::ROR_IMM => (inst.imm as u32) & prog.width.shift_mask(),
            _ => 0,
        };
        let word0 = (opc as u32)
            | ((inst.a as u32) << 8)
            | ((inst.b as u32) << 16)
            | ((inst.c as u32) << 24);
        cand.insts[idx] = GpuInst { word0, imm: imm32 };
    }
    Some(cand)
}

#[inline]
fn unpack_inst(gi: GpuInst, vecs: &GpuVecs) -> Inst {
    let mut opc = (gi.word0 & 0xFF) as u8;
    let a = ((gi.word0 >> 8) & 0xFF) as u8;
    let b = ((gi.word0 >> 16) & 0xFF) as u8;
    let c = ((gi.word0 >> 24) & 0xFF) as u8;
    let imm = if opc == op::CONST_POOL {
        opc = op::CONST;
        vecs.consts[(gi.imm & 3) as usize]
    } else {
        (gi.imm as i32) as i64 as u64
    };
    Inst { op: opc, a, b, c, imm }
}

/// 100% bit-exact CPU reference implementation of `superopt_eval_batch`.
pub fn eval_batch_cpu(cands: &[GpuCand], vecs: &GpuVecs) -> Vec<u32> {
    let w = match vecs.width {
        8 => Width::W8,
        16 => Width::W16,
        32 => Width::W32,
        _ => Width::W64,
    };
    let n_in = (vecs.n_inputs as usize).min(MAX_INPUTS);
    let n_vecs = (vecs.n_vecs as usize).min(N_FAST_VECS);
    let mask = vecs.mask;
    let mut matches = Vec::new();
    let mut regs = [0u64; MAX_INPUTS + MAX_CAND_INSTS];

    for (tid, cand) in cands.iter().enumerate() {
        let n_insts = ((cand.header & 0xFF) as usize).min(MAX_CAND_INSTS);
        let out_reg = ((cand.header >> 8) & 0xFF) as usize;
        let mut unpacked = [Inst::default(); MAX_CAND_INSTS];
        for (k, slot) in unpacked.iter_mut().enumerate().take(n_insts) {
            *slot = unpack_inst(cand.insts[k], vecs);
        }
        let mut ok = true;
        for v in 0..n_vecs {
            for i in 0..n_in {
                regs[i] = vecs.inputs[v][i] & mask;
            }
            for (k, inst) in unpacked.iter().enumerate().take(n_insts) {
                regs[n_in + k] = eval_inst(inst, &regs[..n_in + k], w);
            }
            let got = regs.get(out_reg).copied().unwrap_or(0) & mask;
            if got != (vecs.expected[v] & mask) {
                ok = false;
                break;
            }
        }
        if ok {
            matches.push(tid as u32);
            if matches.len() >= MAX_MATCHES {
                break;
            }
        }
    }
    matches
}

// ============================================================================
// Wave 65 Bit-Exact CPU Reference (`superopt_eval_super` & `superopt_fingerprint_super`)
// ============================================================================

#[inline]
const fn sext_bits(v: u64, bits: u32) -> i64 {
    let sh = 64 - bits;
    ((v << sh) as i64) >> sh
}

#[inline]
const fn mix64_fp(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
const fn mask_gpu_val(v: GpuVal128, is_vec: bool, mask: u64) -> GpuVal128 {
    if is_vec { v } else { GpuVal128 { lo: v.lo & mask, hi: 0 } }
}

#[inline]
fn cpu_vec_bytes(a: u64, b: u64, mode: u32) -> u64 {
    let mut out = 0u64;
    for i in 0..8u32 {
        let sh = i * 8;
        let ba = ((a >> sh) & 0xFF) as u8;
        let bb = ((b >> sh) & 0xFF) as u8;
        let r = match mode {
            0 => ba.wrapping_add(bb),
            1 => ba.wrapping_sub(bb),
            2 => (ba as i8).min(bb as i8) as u8,
            3 => (ba as i8).max(bb as i8) as u8,
            4 => ba.min(bb),
            5 => ba.max(bb),
            6 => if ba == bb { 0xFF } else { 0 },
            _ => ba.count_ones() as u8,
        };
        out |= (r as u64) << sh;
    }
    out
}

#[inline]
fn cpu_vec_halfs(a: u64, b: u64, mode: u32) -> u64 {
    let mut out = 0u64;
    for i in 0..4u32 {
        let sh = i * 16;
        let ha = ((a >> sh) & 0xFFFF) as u16;
        let hb = ((b >> sh) & 0xFFFF) as u16;
        let r = match mode {
            0 => ha.wrapping_add(hb),
            1 => ha.wrapping_sub(hb),
            _ => ha.wrapping_mul(hb),
        };
        out |= (r as u64) << sh;
    }
    out
}

#[inline]
fn cpu_vec_words(a: u64, b: u64, mode: u32, sh_amt: u32) -> u64 {
    let (a0, a1) = (a as u32, (a >> 32) as u32);
    let (b0, b1) = (b as u32, (b >> 32) as u32);
    let lane = |x: u32, y: u32| -> u32 {
        match mode {
            0 => x.wrapping_add(y),
            1 => x.wrapping_sub(y),
            2 => x.wrapping_mul(y),
            3 => (x as i32).wrapping_abs() as u32,
            4 => (x as i32).min(y as i32) as u32,
            5 => (x as i32).max(y as i32) as u32,
            6 => x.min(y),
            7 => x.max(y),
            8 => if x == y { u32::MAX } else { 0 },
            9 => if (x as i32) > (y as i32) { u32::MAX } else { 0 },
            10 => x << (sh_amt & 31),
            11 => x >> (sh_amt & 31),
            12 => ((x as i32) >> (sh_amt & 31)) as u32,
            _ => 0,
        }
    };
    (lane(a0, b0) as u64) | ((lane(a1, b1) as u64) << 32)
}

#[inline]
fn eval_super_one_cpu(inst: GpuSuperInst, regs: &[GpuVal128; 32], vecs: &GpuSuperVecs) -> GpuVal128 {
    let op = (inst.word0 & 0xFF) as u8;
    let a = ((inst.word0 >> 8) & 0xFF) as usize;
    let b = ((inst.word0 >> 16) & 0xFF) as usize;
    let c = ((inst.word0 >> 24) & 0xFF) as usize;
    let is_vec = vecs.ty == 4;
    let mask = vecs.mask;

    let va = if a < 32 { mask_gpu_val(regs[a], is_vec, mask) } else { GpuVal128::default() };
    let vb = if b < 32 { mask_gpu_val(regs[b], is_vec, mask) } else { GpuVal128::default() };
    let vc = if c < 32 { mask_gpu_val(regs[c], is_vec, mask) } else { GpuVal128::default() };

    if op == 3 || op == SUPER_OP_CONST_VEC_POOL || (87..=127).contains(&op) {
        return match op {
            3 => GpuVal128 { lo: (inst.imm as i32) as i64 as u64, hi: 0 },
            129 => vecs.consts[(inst.imm & 7) as usize],
            87 => GpuVal128 { lo: cpu_vec_bytes(va.lo, vb.lo, 0), hi: cpu_vec_bytes(va.hi, vb.hi, 0) },
            88 => GpuVal128 { lo: cpu_vec_halfs(va.lo, vb.lo, 0), hi: cpu_vec_halfs(va.hi, vb.hi, 0) },
            89 => GpuVal128 { lo: cpu_vec_words(va.lo, vb.lo, 0, 0), hi: cpu_vec_words(va.hi, vb.hi, 0, 0) },
            90 => GpuVal128 { lo: va.lo.wrapping_add(vb.lo), hi: va.hi.wrapping_add(vb.hi) },
            91 => GpuVal128 { lo: cpu_vec_bytes(va.lo, vb.lo, 1), hi: cpu_vec_bytes(va.hi, vb.hi, 1) },
            92 => GpuVal128 { lo: cpu_vec_halfs(va.lo, vb.lo, 1), hi: cpu_vec_halfs(va.hi, vb.hi, 1) },
            93 => GpuVal128 { lo: cpu_vec_words(va.lo, vb.lo, 1, 0), hi: cpu_vec_words(va.hi, vb.hi, 1, 0) },
            94 => GpuVal128 { lo: va.lo.wrapping_sub(vb.lo), hi: va.hi.wrapping_sub(vb.hi) },
            95 => GpuVal128 { lo: cpu_vec_words(va.lo, vb.lo, 2, 0), hi: cpu_vec_words(va.hi, vb.hi, 2, 0) },
            96 => GpuVal128 { lo: cpu_vec_halfs(va.lo, vb.lo, 2), hi: cpu_vec_halfs(va.hi, vb.hi, 2) },
            97 => GpuVal128 { lo: cpu_vec_words(va.lo, 0, 3, 0), hi: cpu_vec_words(va.hi, 0, 3, 0) },
            98 => GpuVal128 { lo: (va.lo as i64).wrapping_abs() as u64, hi: (va.hi as i64).wrapping_abs() as u64 },
            99 => GpuVal128 { lo: cpu_vec_words(va.lo, vb.lo, 4, 0), hi: cpu_vec_words(va.hi, vb.hi, 4, 0) },
            100 => GpuVal128 { lo: cpu_vec_words(va.lo, vb.lo, 5, 0), hi: cpu_vec_words(va.hi, vb.hi, 5, 0) },
            101 => GpuVal128 { lo: cpu_vec_words(va.lo, vb.lo, 6, 0), hi: cpu_vec_words(va.hi, vb.hi, 6, 0) },
            102 => GpuVal128 { lo: cpu_vec_words(va.lo, vb.lo, 7, 0), hi: cpu_vec_words(va.hi, vb.hi, 7, 0) },
            103 => GpuVal128 { lo: cpu_vec_bytes(va.lo, vb.lo, 2), hi: cpu_vec_bytes(va.hi, vb.hi, 2) },
            104 => GpuVal128 { lo: cpu_vec_bytes(va.lo, vb.lo, 3), hi: cpu_vec_bytes(va.hi, vb.hi, 3) },
            105 => GpuVal128 { lo: cpu_vec_bytes(va.lo, vb.lo, 4), hi: cpu_vec_bytes(va.hi, vb.hi, 4) },
            106 => GpuVal128 { lo: cpu_vec_bytes(va.lo, vb.lo, 5), hi: cpu_vec_bytes(va.hi, vb.hi, 5) },
            107 => GpuVal128 { lo: cpu_vec_bytes(va.lo, vb.lo, 6), hi: cpu_vec_bytes(va.hi, vb.hi, 6) },
            108 => GpuVal128 { lo: cpu_vec_words(va.lo, vb.lo, 8, 0), hi: cpu_vec_words(va.hi, vb.hi, 8, 0) },
            109 => GpuVal128 { lo: cpu_vec_words(va.lo, vb.lo, 9, 0), hi: cpu_vec_words(va.hi, vb.hi, 9, 0) },
            110 => GpuVal128 {
                lo: if (va.lo as i64) > (vb.lo as i64) { u64::MAX } else { 0 },
                hi: if (va.hi as i64) > (vb.hi as i64) { u64::MAX } else { 0 },
            },
            111 => GpuVal128 { lo: va.lo & vb.lo, hi: va.hi & vb.hi },
            112 => GpuVal128 { lo: va.lo | vb.lo, hi: va.hi | vb.hi },
            113 => GpuVal128 { lo: va.lo ^ vb.lo, hi: va.hi ^ vb.hi },
            114 => GpuVal128 { lo: !va.lo, hi: !va.hi },
            115 => GpuVal128 { lo: va.lo & !vb.lo, hi: va.hi & !vb.hi },
            116 => GpuVal128 { lo: (va.lo & vb.lo) | (!va.lo & vc.lo), hi: (va.hi & vb.hi) | (!va.hi & vc.hi) },
            117 => GpuVal128 { lo: (vc.lo & vb.lo) | (!vc.lo & va.lo), hi: (vc.hi & vb.hi) | (!vc.hi & va.hi) },
            118 => GpuVal128 { lo: (!vc.lo & vb.lo) | (vc.lo & va.lo), hi: (!vc.hi & vb.hi) | (vc.hi & va.hi) },
            119 => GpuVal128 { lo: cpu_vec_words(va.lo, 0, 10, inst.imm), hi: cpu_vec_words(va.hi, 0, 10, inst.imm) },
            120 => GpuVal128 { lo: cpu_vec_words(va.lo, 0, 11, inst.imm), hi: cpu_vec_words(va.hi, 0, 11, inst.imm) },
            121 => GpuVal128 { lo: cpu_vec_words(va.lo, 0, 12, inst.imm), hi: cpu_vec_words(va.hi, 0, 12, inst.imm) },
            122 => GpuVal128 { lo: va.lo << (inst.imm & 63), hi: va.hi << (inst.imm & 63) },
            123 => GpuVal128 { lo: cpu_vec_bytes(va.lo, 0, 7), hi: cpu_vec_bytes(va.hi, 0, 7) },
            124 => {
                let mut sum = 0u8;
                for i in 0..8 {
                    sum = sum.wrapping_add(((va.lo >> (i * 8)) & 0xFF) as u8);
                    sum = sum.wrapping_add(((va.hi >> (i * 8)) & 0xFF) as u8);
                }
                GpuVal128 { lo: sum as u64, hi: 0 }
            }
            125 => {
                let sum = (va.lo as u32)
                    .wrapping_add((va.lo >> 32) as u32)
                    .wrapping_add(va.hi as u32)
                    .wrapping_add((va.hi >> 32) as u32);
                GpuVal128 { lo: sum as u64, hi: 0 }
            }
            126 => GpuVal128 { lo: va.lo ^ vb.lo ^ vc.lo, hi: va.hi ^ vb.hi ^ vc.hi },
            127 => {
                let (mut acc_lo, mut acc_hi) = (0u64, 0u64);
                for bit in 0..64u32 {
                    if ((vb.lo >> bit) & 1) != 0 {
                        acc_lo ^= va.lo << bit;
                        if bit > 0 {
                            acc_hi ^= va.lo >> (64 - bit);
                        }
                    }
                }
                GpuVal128 { lo: acc_lo, hi: acc_hi }
            }
            _ => GpuVal128::default(),
        };
    }

    let bits = vecs.bits.clamp(8, 64);
    let sm = bits - 1;
    let ra = va.lo & mask;
    let rb = vb.lo & mask;
    let rc = vc.lo & mask;
    let imm = if op == SUPER_OP_CONST_POOL {
        vecs.consts[(inst.imm & 7) as usize].lo & mask
    } else {
        ((inst.imm as i32) as i64 as u64) & mask
    };

    let res: u64 = match op {
        0 => 0,
        1 | 128 => imm,
        2 => ra,
        4 => ra.wrapping_add(rb),
        5 => ra.wrapping_sub(rb),
        6 => ra.wrapping_mul(rb),
        7 => rc.wrapping_add(ra.wrapping_mul(rb)),
        8 => rc.wrapping_sub(ra.wrapping_mul(rb)),
        9 => ((sext_bits(ra, bits) as i128).wrapping_mul(sext_bits(rb, bits) as i128) >> bits) as u64,
        10 => (((ra as u128).wrapping_mul(rb as u128)) >> bits) as u64,
        11 => if rb == 0 { 0 } else { ra / rb },
        12 => {
            let (sa, sb) = (sext_bits(ra, bits), sext_bits(rb, bits));
            let min_s = i64::MIN >> (64 - bits);
            if sb == 0 { 0 } else if sa == min_s && sb == -1 { min_s as u64 } else { sa.wrapping_div(sb) as u64 }
        }
        13 => if rb == 0 { ra } else { ra % rb },
        14 => {
            let (sa, sb) = (sext_bits(ra, bits), sext_bits(rb, bits));
            let min_s = i64::MIN >> (64 - bits);
            if sb == 0 { ra } else if sa == min_s && sb == -1 { 0 } else { sa.wrapping_rem(sb) as u64 }
        }
        15 => 0u64.wrapping_sub(ra),
        16 => sext_bits(ra, bits).wrapping_abs() as u64,
        17 => ra & rb,
        18 => ra | rb,
        19 => ra ^ rb,
        20 => !ra,
        21 => ra & !rb,
        22 => ra | !rb,
        23 => ra ^ !rb,
        24 => ra.wrapping_shl((rb as u32) & sm),
        25 => ra.wrapping_shr((rb as u32) & sm),
        26 => (sext_bits(ra, bits) >> ((rb as u32) & sm)) as u64,
        27 => {
            let s = (rb as u32) & sm;
            if s == 0 { ra } else { (ra >> s) | (ra << (bits - s)) }
        }
        28 => {
            let s = inst.imm & sm;
            if s == 0 { rb } else { (rb >> s) | (ra << (bits - s)) }
        }
        29 => ra.wrapping_add(imm),
        30 => ra.wrapping_sub(imm),
        31 => ra & imm,
        32 => ra | imm,
        33 => ra ^ imm,
        34 => ra.wrapping_shl(inst.imm & sm),
        35 => ra.wrapping_shr(inst.imm & sm),
        36 => (sext_bits(ra, bits) >> (inst.imm & sm)) as u64,
        37 => {
            let s = inst.imm & sm;
            if s == 0 { ra } else { (ra >> s) | (ra << (bits - s)) }
        }
        38 => ra.wrapping_add(rb.wrapping_shl(inst.imm & sm)),
        39 => ra.wrapping_add(rb.wrapping_shr(inst.imm & sm)),
        40 => ra.wrapping_add((sext_bits(rb, bits) >> (inst.imm & sm)) as u64),
        41 => ra.wrapping_sub(rb.wrapping_shl(inst.imm & sm)),
        42 => ra.wrapping_sub(rb.wrapping_shr(inst.imm & sm)),
        43 => ra.wrapping_sub((sext_bits(rb, bits) >> (inst.imm & sm)) as u64),
        44 => ra & rb.wrapping_shl(inst.imm & sm),
        45 => ra & rb.wrapping_shr(inst.imm & sm),
        46 => ra & ((sext_bits(rb, bits) >> (inst.imm & sm)) as u64),
        47 => ra | rb.wrapping_shl(inst.imm & sm),
        48 => ra | rb.wrapping_shr(inst.imm & sm),
        49 => ra | ((sext_bits(rb, bits) >> (inst.imm & sm)) as u64),
        50 => ra ^ rb.wrapping_shl(inst.imm & sm),
        51 => ra ^ rb.wrapping_shr(inst.imm & sm),
        52 => ra ^ ((sext_bits(rb, bits) >> (inst.imm & sm)) as u64),
        53 => if ra == 0 { bits as u64 } else { (ra.leading_zeros() - (64 - bits)) as u64 },
        54 => {
            let sign = (ra >> (bits - 1)) & 1;
            let norm = if sign == 1 { (!ra) & mask } else { ra };
            if norm == 0 { (bits - 1) as u64 } else { (norm.leading_zeros() - (64 - bits) - 1) as u64 }
        }
        55 => if ra == 0 { bits as u64 } else { ra.trailing_zeros() as u64 },
        56 => ra.reverse_bits() >> (64 - bits),
        57 => ra.count_ones() as u64,
        58 => {
            if bits == 8 { ra } else {
                let mut o = 0u64;
                for h in 0..(bits / 16) {
                    let v = ((ra >> (h * 16)) & 0xFFFF) as u16;
                    o |= (v.swap_bytes() as u64) << (h * 16);
                }
                o
            }
        }
        59 => match bits {
            8 => ra,
            16 => (ra as u16).swap_bytes() as u64,
            32 => (ra as u32).swap_bytes() as u64,
            _ => ((ra as u32).swap_bytes() as u64) | ((((ra >> 32) as u32).swap_bytes() as u64) << 32),
        },
        60 => match bits {
            8 => ra,
            16 => (ra as u16).swap_bytes() as u64,
            32 => (ra as u32).swap_bytes() as u64,
            _ => ra.swap_bytes(),
        },
        61 => {
            let lsb = (inst.imm & 63).min(bits - 1);
            let fw = ((inst.imm >> 8) & 63).clamp(1, bits - lsb);
            let fm = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
            (ra >> lsb) & fm
        }
        62 => {
            let lsb = (inst.imm & 63).min(bits - 1);
            let fw = ((inst.imm >> 8) & 63).clamp(1, bits - lsb);
            let sh = 64 - fw;
            ((((ra >> lsb) << sh) as i64) >> sh) as u64
        }
        63 => {
            let lsb = (inst.imm & 63).min(bits - 1);
            let fw = ((inst.imm >> 8) & 63).clamp(1, bits - lsb);
            let fm = if fw == 64 { u64::MAX } else { (1u64 << fw) - 1 };
            (ra & !(fm << lsb)) | ((rb & fm) << lsb)
        }
        64 => u64::from(ra == rb),
        65 => u64::from(ra != rb),
        66 => u64::from(ra < rb),
        67 => u64::from(ra <= rb),
        68 => u64::from(sext_bits(ra, bits) < sext_bits(rb, bits)),
        69 => u64::from(sext_bits(ra, bits) <= sext_bits(rb, bits)),
        70 => u64::from(ra == 0),
        71 => u64::from(sext_bits(ra, bits) >= 0),
        72 => if ra != 0 { rb } else { rc },
        73 => if ra != 0 { rb } else { rc.wrapping_add(1) },
        74 => if ra != 0 { rb } else { !rc },
        75 => if ra != 0 { rb } else { 0u64.wrapping_sub(rc) },
        76 => if sext_bits(ra, bits) <= sext_bits(rb, bits) { ra } else { rb },
        77 => if sext_bits(ra, bits) >= sext_bits(rb, bits) { ra } else { rb },
        78 => ra.min(rb),
        79 => ra.max(rb),
        80 => ((ra as u128) + (rb as u128)).min(mask as u128) as u64,
        81 => ra.saturating_sub(rb),
        82 => {
            let min_s = -(1i128 << (bits - 1));
            let max_s = (1i128 << (bits - 1)) - 1;
            ((sext_bits(ra, bits) as i128) + (sext_bits(rb, bits) as i128)).clamp(min_s, max_s) as i64 as u64
        }
        83 => {
            let min_s = -(1i128 << (bits - 1));
            let max_s = (1i128 << (bits - 1)) - 1;
            ((sext_bits(ra, bits) as i128) - (sext_bits(rb, bits) as i128)).clamp(min_s, max_s) as i64 as u64
        }
        84 => {
            let fb = inst.imm.clamp(1, bits);
            let sh = 64 - fb;
            (((ra << sh) as i64) >> sh) as u64
        }
        85 | 86 => {
            let w = inst.imm.clamp(1, bits);
            let m = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
            ra & m
        }
        _ => 0,
    };
    GpuVal128 { lo: res & mask, hi: 0 }
}

/// 100% bit-exact CPU reference implementation of `superopt_eval_super`.
pub fn eval_super_batch_cpu(cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> Vec<u32> {
    let n_in = (vecs.n_inputs as usize).min(MAX_SUPER_GPU_INPUTS);
    let n_vecs = (vecs.n_vecs as usize).min(N_FAST_VECS);
    let is_vec = vecs.ty == 4;
    let mask = vecs.mask;
    let mut matches = Vec::new();
    let mut regs = [GpuVal128::default(); 32];

    for (tid, cand) in cands.iter().enumerate() {
        let n_insts = ((cand.header & 0xFF) as usize).min(MAX_SUPER_GPU_OPS);
        let out_reg = (((cand.header >> 8) & 0xFF) as usize).min(31);
        let mut ok = true;
        for v in 0..n_vecs {
            for i in 0..n_in {
                regs[i] = mask_gpu_val(vecs.inputs[v][i], is_vec, mask);
            }
            for k in 0..n_insts {
                regs[n_in + k] = eval_super_one_cpu(cand.insts[k], &regs, vecs);
            }
            let got = mask_gpu_val(regs[out_reg], is_vec, mask);
            let exp = mask_gpu_val(vecs.expected[v], is_vec, mask);
            if got != exp {
                ok = false;
                break;
            }
        }
        if ok {
            matches.push(tid as u32);
            if matches.len() >= MAX_MATCHES {
                break;
            }
        }
    }
    matches
}

/// 100% bit-exact CPU reference implementation of `superopt_fingerprint_super`.
pub fn fingerprint_super_batch_cpu(cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> Vec<u128> {
    let n_in = (vecs.n_inputs as usize).min(MAX_SUPER_GPU_INPUTS);
    let n_vecs = (vecs.n_vecs as usize).min(N_FAST_VECS);
    let is_vec = vecs.ty == 4;
    let mask = vecs.mask;
    let mut out = Vec::with_capacity(cands.len());
    let mut regs = [GpuVal128::default(); 32];

    for cand in cands {
        let n_insts = ((cand.header & 0xFF) as usize).min(MAX_SUPER_GPU_OPS);
        let out_reg = (((cand.header >> 8) & 0xFF) as usize).min(31);
        let mut h0 = 0x9E37_79B9_7F4A_7C15u64 ^ (n_vecs as u64);
        let mut h1 = 0xC2B2_AE3D_27D4_EB4Fu64 ^ ((n_vecs as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for v in 0..n_vecs {
            for i in 0..n_in {
                regs[i] = mask_gpu_val(vecs.inputs[v][i], is_vec, mask);
            }
            for k in 0..n_insts {
                regs[n_in + k] = eval_super_one_cpu(cand.insts[k], &regs, vecs);
            }
            let got = mask_gpu_val(regs[out_reg], is_vec, mask);
            let step = ((v as u64) + 1).wrapping_mul(0x517C_C1B7_2722_0A95);
            h0 = mix64_fp(h0 ^ got.lo.wrapping_add(step));
            h1 = mix64_fp(h1 ^ got.hi.wrapping_add(got.lo.rotate_left(17)) ^ step.rotate_left(31));
            h0 = h0.wrapping_add(h1);
            h1 = h1.rotate_left(23) ^ h0;
        }
        out.push((h0 as u128) | ((h1 as u128) << 64));
    }
    out
}

// ============================================================================
// Metal GPU Session & Unified `Evaluator`
// ============================================================================

/// True if `CONCORDE_UNITS` explicitly disables GPU execution (`no-gpu`).
pub fn gpu_disabled_by_env() -> bool {
    std::env::var("CONCORDE_UNITS").is_ok_and(|v| v.split(',').any(|p| p.trim() == "no-gpu"))
}

struct GpuSession {
    ctx: MetalContext,
    cands_buf: GpuBuffer<GpuCand>,
    vecs_buf: GpuBuffer<GpuVecs>,
    count_buf: GpuBuffer<u32>,
    indices_buf: GpuBuffer<u32>,
    cap: usize,
    // Lazy Wave 65 buffers (allocated on first `eval_super` / `fingerprint_super` call).
    super_cands_buf: Option<GpuBuffer<GpuSuperCand>>,
    super_vecs_buf: Option<GpuBuffer<GpuSuperVecs>>,
    super_fps_buf: Option<GpuBuffer<GpuFingerprint>>,
    super_cap: usize,
    super_fp_cap: usize,
}

impl GpuSession {
    fn try_new() -> Result<Self, String> {
        let mut ctx = MetalContext::empty()?;
        if !ctx.has_device() {
            return Err("no Metal GPU device".to_string());
        }
        ctx.add_libraries(&[SPEC])?;
        let init_cap = 4096;
        let cands_buf = ctx.alloc_buffer::<GpuCand>(init_cap)?;
        let vecs_buf = ctx.alloc_buffer::<GpuVecs>(1)?;
        let count_buf = ctx.alloc_zeroed::<u32>(1)?;
        let indices_buf = ctx.alloc_buffer::<u32>(MAX_MATCHES)?;
        Ok(Self {
            ctx,
            cands_buf,
            vecs_buf,
            count_buf,
            indices_buf,
            cap: init_cap,
            super_cands_buf: None,
            super_vecs_buf: None,
            super_fps_buf: None,
            super_cap: 0,
            super_fp_cap: 0,
        })
    }

    fn eval_chunk(&mut self, cands: &[GpuCand], vecs: &GpuVecs) -> Result<Vec<u32>, String> {
        let n = cands.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > self.cap {
            let new_cap = n.next_power_of_two().min(MAX_GPU_BATCH).max(n);
            self.cands_buf = self.ctx.alloc_buffer::<GpuCand>(new_cap)?;
            self.cap = new_cap;
        }
        self.cands_buf.as_mut_slice()[..n].copy_from_slice(cands);
        self.vecs_buf.as_mut_slice()[0] = *vecs;
        self.count_buf.as_mut_slice()[0] = 0;

        let n_u32 = n as u32;
        let max_m = MAX_MATCHES as u32;
        let batch = self.ctx.begin_batch()?;
        batch.bind_pipeline(self.ctx.pipeline(KERNEL_NAME));
        batch.set_buffer(0, &self.cands_buf);
        batch.set_buffer(1, &self.vecs_buf);
        batch.set_buffer(2, &self.count_buf);
        batch.set_buffer(3, &self.indices_buf);
        batch.set_bytes(4, &n_u32);
        batch.set_bytes(5, &max_m);
        batch.dispatch_threads(n, TG_SIZE);
        batch.commit_and_wait()?;

        let count = (self.count_buf.as_slice()[0] as usize).min(MAX_MATCHES);
        let mut out = self.indices_buf.as_slice()[..count].to_vec();
        out.sort_unstable();
        Ok(out)
    }

    fn ensure_super_buffers(&mut self, n: usize, need_fps: bool) -> Result<(), String> {
        if self.super_vecs_buf.is_none() {
            self.super_vecs_buf = Some(self.ctx.alloc_buffer::<GpuSuperVecs>(1)?);
        }
        if n > self.super_cap {
            let new_cap = n.next_power_of_two().min(MAX_SUPER_GPU_BATCH).max(n);
            self.super_cands_buf = Some(self.ctx.alloc_buffer::<GpuSuperCand>(new_cap)?);
            self.super_cap = new_cap;
        }
        if need_fps && n > self.super_fp_cap {
            let new_cap = n.next_power_of_two().min(MAX_SUPER_GPU_BATCH).max(n);
            self.super_fps_buf = Some(self.ctx.alloc_buffer::<GpuFingerprint>(new_cap)?);
            self.super_fp_cap = new_cap;
        }
        Ok(())
    }

    fn eval_super_chunk(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> Result<Vec<u32>, String> {
        let n = cands.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        self.ensure_super_buffers(n, false)?;
        let cbuf = self.super_cands_buf.as_mut().unwrap();
        let vbuf = self.super_vecs_buf.as_mut().unwrap();
        cbuf.as_mut_slice()[..n].copy_from_slice(cands);
        vbuf.as_mut_slice()[0] = *vecs;
        self.count_buf.as_mut_slice()[0] = 0;

        let n_u32 = n as u32;
        let max_m = MAX_MATCHES as u32;
        let batch = self.ctx.begin_batch()?;
        batch.bind_pipeline(self.ctx.pipeline(SUPER_EVAL_KERNEL));
        batch.set_buffer(0, cbuf);
        batch.set_buffer(1, vbuf);
        batch.set_buffer(2, &self.count_buf);
        batch.set_buffer(3, &self.indices_buf);
        batch.set_bytes(4, &n_u32);
        batch.set_bytes(5, &max_m);
        batch.dispatch_threads(n, TG_SIZE);
        batch.commit_and_wait()?;

        let count = (self.count_buf.as_slice()[0] as usize).min(MAX_MATCHES);
        let mut out = self.indices_buf.as_slice()[..count].to_vec();
        out.sort_unstable();
        Ok(out)
    }

    fn fingerprint_super_chunk(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> Result<Vec<u128>, String> {
        let n = cands.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        self.ensure_super_buffers(n, true)?;
        let cbuf = self.super_cands_buf.as_mut().unwrap();
        let vbuf = self.super_vecs_buf.as_mut().unwrap();
        let fbuf = self.super_fps_buf.as_mut().unwrap();
        cbuf.as_mut_slice()[..n].copy_from_slice(cands);
        vbuf.as_mut_slice()[0] = *vecs;

        let n_u32 = n as u32;
        let batch = self.ctx.begin_batch()?;
        batch.bind_pipeline(self.ctx.pipeline(SUPER_FP_KERNEL));
        batch.set_buffer(0, cbuf);
        batch.set_buffer(1, vbuf);
        batch.set_buffer(2, fbuf);
        batch.set_bytes(3, &n_u32);
        batch.dispatch_threads(n, TG_SIZE);
        batch.commit_and_wait()?;

        Ok(fbuf.as_slice()[..n].iter().map(|fp| fp.to_u128()).collect())
    }
}

/// Candidate batch evaluator with lazy Metal GPU initialization and automatic bit-exact CPU fallback.
pub struct Evaluator {
    use_gpu: bool,
    gpu_init_tried: bool,
    gpu_init_err: Option<String>,
    gpu: Option<GpuSession>,
}

impl Evaluator {
    pub fn new(use_gpu: bool) -> Self {
        Self { use_gpu: use_gpu && !gpu_disabled_by_env(), gpu_init_tried: false, gpu_init_err: None, gpu: None }
    }

    /// Returns whether a Metal GPU session is active (initializes lazily if requested).
    pub fn has_gpu(&mut self) -> bool {
        self.ensure_gpu();
        self.gpu.is_some()
    }

    /// Returns the Metal initialization error if GPU setup failed and fell back to CPU.
    pub fn gpu_init_error(&mut self) -> Option<&str> {
        self.ensure_gpu();
        self.gpu_init_err.as_deref()
    }

    fn ensure_gpu(&mut self) {
        if !self.use_gpu || self.gpu_init_tried {
            return;
        }
        self.gpu_init_tried = true;
        match GpuSession::try_new() {
            Ok(sess) => self.gpu = Some(sess),
            Err(e) => self.gpu_init_err = Some(e),
        }
    }

    /// Evaluates legacy `cands` against `vecs`, automatically dispatching to Metal GPU when `cands.len() >= GPU_MIN_BATCH`.
    pub fn eval_batch(&mut self, cands: &[GpuCand], vecs: &GpuVecs) -> (Vec<u32>, bool) {
        if cands.is_empty() {
            return (Vec::new(), false);
        }
        if self.use_gpu && cands.len() >= GPU_MIN_BATCH {
            self.ensure_gpu();
            if let Some(sess) = self.gpu.as_mut() {
                let mut all = Vec::new();
                let mut ok = true;
                for (chunk_idx, chunk) in cands.chunks(MAX_GPU_BATCH).enumerate() {
                    let base = (chunk_idx * MAX_GPU_BATCH) as u32;
                    match sess.eval_chunk(chunk, vecs) {
                        Ok(mut hits) => {
                            for h in &mut hits {
                                *h += base;
                            }
                            all.extend(hits);
                        }
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    return (all, true);
                }
            }
        }
        (eval_batch_cpu(cands, vecs), false)
    }

    /// Forces legacy Metal GPU evaluation even on small batches (for GPU == CPU parity tests).
    pub fn eval_batch_force_gpu(&mut self, cands: &[GpuCand], vecs: &GpuVecs) -> Result<Vec<u32>, String> {
        self.ensure_gpu();
        let sess = self.gpu.as_mut().ok_or_else(|| "Metal GPU unavailable or disabled".to_string())?;
        let mut all = Vec::new();
        for (chunk_idx, chunk) in cands.chunks(MAX_GPU_BATCH).enumerate() {
            let base = (chunk_idx * MAX_GPU_BATCH) as u32;
            let mut hits = sess.eval_chunk(chunk, vecs)?;
            for h in &mut hits {
                *h += base;
            }
            all.extend(hits);
        }
        Ok(all)
    }

    /// Evaluates up to `262,144` Wave 65 `GpuSuperCand`s per Metal dispatch against `vecs` with automatic
    /// Rule-0 `< 50 ms` chunking and bit-exact CPU fallback. Returns `(matching_indices, used_gpu)`.
    pub fn eval_super_batch(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> (Vec<u32>, bool) {
        if cands.is_empty() {
            return (Vec::new(), false);
        }
        if self.use_gpu && cands.len() >= GPU_MIN_BATCH {
            self.ensure_gpu();
            if let Some(sess) = self.gpu.as_mut() {
                let mut all = Vec::new();
                let mut ok = true;
                for (chunk_idx, chunk) in cands.chunks(MAX_SUPER_GPU_BATCH).enumerate() {
                    let base = (chunk_idx * MAX_SUPER_GPU_BATCH) as u32;
                    match sess.eval_super_chunk(chunk, vecs) {
                        Ok(mut hits) => {
                            for h in &mut hits {
                                *h += base;
                            }
                            all.extend(hits);
                        }
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    return (all, true);
                }
            }
        }
        (eval_super_batch_cpu(cands, vecs), false)
    }

    /// Forces Wave 65 `superopt_eval_super` Metal GPU execution (for bit-exact GPU == CPU verification).
    pub fn eval_super_batch_force_gpu(
        &mut self,
        cands: &[GpuSuperCand],
        vecs: &GpuSuperVecs,
    ) -> Result<Vec<u32>, String> {
        self.ensure_gpu();
        let sess = self.gpu.as_mut().ok_or_else(|| "Metal GPU unavailable or disabled".to_string())?;
        let mut all = Vec::new();
        for (chunk_idx, chunk) in cands.chunks(MAX_SUPER_GPU_BATCH).enumerate() {
            let base = (chunk_idx * MAX_SUPER_GPU_BATCH) as u32;
            let mut hits = sess.eval_super_chunk(chunk, vecs)?;
            for h in &mut hits {
                *h += base;
            }
            all.extend(hits);
        }
        Ok(all)
    }

    /// Computes exact 128-bit Observational-Equivalence semantic fingerprints for `cands` in parallel on Metal GPU
    /// (up to `262,144` cands/dispatch when `n_vecs <= 32`, `65,536`/dispatch when `n_vecs > 32` to stay strictly
    /// `< 50 ms` Rule-0 safe) with 100% bit-exact CPU fallback. Returns `(fingerprints, used_gpu)`.
    pub fn fingerprint_super_batch(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> (Vec<u128>, bool) {
        if cands.is_empty() {
            return (Vec::new(), false);
        }
        if self.use_gpu && cands.len() >= GPU_MIN_BATCH {
            self.ensure_gpu();
            if let Some(sess) = self.gpu.as_mut() {
                let chunk_sz = if vecs.n_vecs > 32 { MAX_SUPER_FP_DENSE_BATCH } else { MAX_SUPER_GPU_BATCH };
                let mut all = Vec::with_capacity(cands.len());
                let mut ok = true;
                for chunk in cands.chunks(chunk_sz) {
                    match sess.fingerprint_super_chunk(chunk, vecs) {
                        Ok(fps) => all.extend(fps),
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    return (all, true);
                }
            }
        }
        (fingerprint_super_batch_cpu(cands, vecs), false)
    }

    /// Forces Wave 65 `superopt_fingerprint_super` Metal GPU execution (for bit-exact GPU == CPU verification).
    pub fn fingerprint_super_batch_force_gpu(
        &mut self,
        cands: &[GpuSuperCand],
        vecs: &GpuSuperVecs,
    ) -> Result<Vec<u128>, String> {
        self.ensure_gpu();
        let sess = self.gpu.as_mut().ok_or_else(|| "Metal GPU unavailable or disabled".to_string())?;
        let chunk_sz = if vecs.n_vecs > 32 { MAX_SUPER_FP_DENSE_BATCH } else { MAX_SUPER_GPU_BATCH };
        let mut all = Vec::with_capacity(cands.len());
        for chunk in cands.chunks(chunk_sz) {
            all.extend(sess.fingerprint_super_chunk(chunk, vecs)?);
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_inst(op: u8, a: u8, b: u8, c: u8, imm: u32) -> GpuSuperInst {
        GpuSuperInst {
            word0: (op as u32) | ((a as u32) << 8) | ((b as u32) << 16) | ((c as u32) << 24),
            imm,
        }
    }

    fn mk_cand(n_in: u8, insts: &[GpuSuperInst], out_reg: u8) -> GpuSuperCand {
        let mut c = GpuSuperCand {
            header: (insts.len() as u32) | ((out_reg as u32) << 8),
            pad: 0,
            insts: [GpuSuperInst::default(); MAX_SUPER_GPU_OPS],
        };
        let _ = n_in;
        for (i, &ins) in insts.iter().enumerate() {
            c.insts[i] = ins;
        }
        c
    }

    #[test]
    fn gpu_super_pod_layouts_match_metal_abi() {
        assert_eq!(std::mem::size_of::<GpuVal128>(), 16);
        assert_eq!(std::mem::align_of::<GpuVal128>(), 8);
        assert_eq!(std::mem::size_of::<GpuSuperInst>(), 8);
        assert_eq!(std::mem::size_of::<GpuSuperCand>(), 200);
        assert_eq!(std::mem::size_of::<GpuSuperVecs>(), 9376);
        assert!(std::mem::size_of::<GpuSuperVecs>() < 65_536, "must fit Metal 64 KiB constant buffer");
        assert_eq!(std::mem::size_of::<GpuFingerprint>(), 16);
    }

    #[test]
    fn super_eval_and_semantic_fingerprint_scalar_and_neon_exact() {
        // 1. Scalar 64-bit: verify `(a ^ b) ^ (a & !b)` == `a | b` via 128-bit fingerprint + eval_super_batch_cpu!
        let mut vecs = GpuSuperVecs {
            ty: 3,
            bits: 64,
            n_vecs: 16,
            n_inputs: 3,
            mask: u64::MAX,
            ..Default::default()
        };
        for v in 0..16usize {
            let a = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xDEAD_BEEF_0000_0001;
            let b = (v as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0x8000_0000_0000_0003;
            let c = (v as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            vecs.inputs[v][0] = GpuVal128 { lo: a, hi: 0 };
            vecs.inputs[v][1] = GpuVal128 { lo: b, hi: 0 };
            vecs.inputs[v][2] = GpuVal128 { lo: c, hi: 0 };
            vecs.expected[v] = GpuVal128 { lo: a | b, hi: 0 };
        }
        // cand0: `(a & !b) | b` = `a | b`; cand1: `Or(a, b)`; cand2: `Xor(a, b)` (mismatch!)
        let c0 = mk_cand(
            3,
            &[
                mk_inst(21, 0, 1, 0, 0), // r3 = a & !b (Bic)
                mk_inst(18, 3, 1, 0, 0), // r4 = r3 | b
            ],
            4,
        );
        let c1 = mk_cand(3, &[mk_inst(18, 0, 1, 0, 0)], 3);
        let c2 = mk_cand(3, &[mk_inst(19, 0, 1, 0, 0)], 3);
        let cands = [c0, c1, c2];

        let hits = eval_super_batch_cpu(&cands, &vecs);
        assert_eq!(hits, vec![0, 1]);
        let fps = fingerprint_super_batch_cpu(&cands, &vecs);
        assert_eq!(fps[0], fps[1], "semantically equivalent scalar DAGs must share identical 128-bit fingerprint");
        assert_ne!(fps[0], fps[2], "distinct scalar DAG must have distinct fingerprint");

        // 2. 128-bit NEON SIMD: verify `VecEor3(a, b, c)` == `VecXor(VecXor(a, b), c)` and `VecPmull` + `VecBsl`!
        let mut vvecs = GpuSuperVecs {
            ty: 4,
            bits: 128,
            n_vecs: 16,
            n_inputs: 3,
            mask: u64::MAX,
            ..Default::default()
        };
        for v in 0..16usize {
            let a = GpuVal128 {
                lo: (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                hi: (v as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
            };
            let b = GpuVal128 {
                lo: (v as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xFF00_00FF,
                hi: (v as u64).wrapping_mul(0x94D0_49BB_1331_11EB) ^ 0x0F0F_F0F0,
            };
            let c = GpuVal128 { lo: 0xAAAA_5555_1234_5678 ^ (v as u64), hi: !a.hi };
            vvecs.inputs[v][0] = a;
            vvecs.inputs[v][1] = b;
            vvecs.inputs[v][2] = c;
            vvecs.expected[v] = GpuVal128 { lo: a.lo ^ b.lo ^ c.lo, hi: a.hi ^ b.hi ^ c.hi };
        }
        let n0 = mk_cand(
            3,
            &[
                mk_inst(113, 0, 1, 0, 0), // VecXor(a, b)
                mk_inst(113, 3, 2, 0, 0), // VecXor(r3, c)
            ],
            4,
        );
        let n1 = mk_cand(3, &[mk_inst(126, 0, 1, 2, 0)], 3); // VecEor3(a, b, c)
        let n2 = mk_cand(3, &[mk_inst(116, 0, 1, 2, 0)], 3); // VecBsl(a, b, c)
        let n3 = mk_cand(3, &[mk_inst(127, 0, 1, 0, 0)], 3); // VecPmull(a, b)
        let ncands = [n0, n1, n2, n3];

        let nhits = eval_super_batch_cpu(&ncands, &vvecs);
        assert_eq!(nhits, vec![0, 1]);
        let nfps = fingerprint_super_batch_cpu(&ncands, &vvecs);
        assert_eq!(nfps[0], nfps[1], "VecEor3 must match 2x VecXor fingerprint identically");
        assert_ne!(nfps[0], nfps[2]);
        assert_ne!(nfps[0], nfps[3]);

        // 3. When Metal GPU is enabled (not `no-gpu`), verify GPU == CPU bit-for-bit on BOTH new kernels!
        let mut ev = Evaluator::new(true);
        if ev.has_gpu() {
            assert_eq!(ev.eval_super_batch_force_gpu(&cands, &vecs).unwrap(), hits);
            assert_eq!(ev.fingerprint_super_batch_force_gpu(&cands, &vecs).unwrap(), fps);
            assert_eq!(ev.eval_super_batch_force_gpu(&ncands, &vvecs).unwrap(), nhits);
            assert_eq!(ev.fingerprint_super_batch_force_gpu(&ncands, &vvecs).unwrap(), nfps);
        }
    }

    #[test]
    fn all_130_super_ops_cpu_and_metal_gpu_bit_exact_parity() {
        let mut ev = Evaluator::new(true);
        if let Some(err) = ev.gpu_init_error() {
            assert!(!err.contains("superopt_eval.metal") && !err.contains("compile"), "Metal shader error: {err}");
        }
        let edges: [u64; 8] = [
            0,
            1,
            u64::MAX,
            0x8000_0000_0000_0000,
            0x7FFF_FFFF_FFFF_FFFF,
            0x0123_4567_89AB_CDEF,
            0xFEDC_BA98_7654_3210,
            0x00FF_00FF_55AA_33CC,
        ];
        // Test scalar widths (I8, I32, I64) across ops 0..=86 + 128, and V128 across ops 3 + 87..=127 + 129!
        for &(ty, bits, mask) in &[(0u32, 8u32, 0xFFu64), (2, 32, 0xFFFF_FFFF), (3, 64, u64::MAX)] {
            let mut vecs = GpuSuperVecs {
                ty,
                bits,
                n_vecs: 16,
                n_inputs: 3,
                mask,
                ..Default::default()
            };
            vecs.consts[0] = GpuVal128 { lo: 0xDEAD_BEEF_CAFE_BABE & mask, hi: 0 };
            for v in 0..16usize {
                vecs.inputs[v][0] = GpuVal128 { lo: edges[v % 8] & mask, hi: 0 };
                vecs.inputs[v][1] = GpuVal128 { lo: edges[(v * 3 + 1) % 8] & mask, hi: 0 };
                vecs.inputs[v][2] = GpuVal128 { lo: edges[(v * 5 + 2) % 8] & mask, hi: 0 };
            }
            let mut cands = Vec::new();
            for op in 0u8..=86 {
                if op == 3 {
                    continue;
                }
                let imm = match op {
                    61..=63 => (3u32) | (4u32 << 8), // Ubfx/Sbfx/Bfi: lsb=3, width=4
                    84..=86 => bits.min(8),          // SExt/ZExt/Trunc width
                    _ => 5,
                };
                cands.push(mk_cand(3, &[mk_inst(op, 0, 1, 2, imm)], 3));
            }
            cands.push(mk_cand(3, &[mk_inst(SUPER_OP_CONST_POOL, 0, 0, 0, 0)], 3));
            let cpu_fps = fingerprint_super_batch_cpu(&cands, &vecs);
            assert_eq!(cpu_fps.len(), cands.len());
            if ev.has_gpu() {
                let gpu_fps = ev.fingerprint_super_batch_force_gpu(&cands, &vecs).unwrap();
                for (idx, (&c, &g)) in cpu_fps.iter().zip(&gpu_fps).enumerate() {
                    assert_eq!(c, g, "scalar Metal vs CPU mismatch for ty={ty} cand_idx={idx}");
                }
            }
        }

        // V128 NEON ops 3 + 87..=127 + 129!
        let mut vvecs = GpuSuperVecs {
            ty: 4,
            bits: 128,
            n_vecs: 16,
            n_inputs: 3,
            mask: u64::MAX,
            ..Default::default()
        };
        vvecs.consts[0] = GpuVal128 { lo: 0x0123_4567_89AB_CDEF, hi: 0xFEDC_BA98_7654_3210 };
        for v in 0..16usize {
            vvecs.inputs[v][0] = GpuVal128 { lo: edges[v % 8], hi: edges[(v + 2) % 8] };
            vvecs.inputs[v][1] = GpuVal128 { lo: edges[(v * 3 + 1) % 8], hi: edges[(v * 3 + 5) % 8] };
            vvecs.inputs[v][2] = GpuVal128 { lo: edges[(v * 5 + 2) % 8], hi: edges[(v * 5 + 7) % 8] };
        }
        let mut vcands = vec![mk_cand(3, &[mk_inst(3, 0, 0, 0, 7)], 3)];
        for op in 87u8..=127 {
            vcands.push(mk_cand(3, &[mk_inst(op, 0, 1, 2, 5)], 3));
        }
        vcands.push(mk_cand(3, &[mk_inst(SUPER_OP_CONST_VEC_POOL, 0, 0, 0, 0)], 3));
        let cpu_vfps = fingerprint_super_batch_cpu(&vcands, &vvecs);
        assert_eq!(cpu_vfps.len(), vcands.len());
        if ev.has_gpu() {
            let gpu_vfps = ev.fingerprint_super_batch_force_gpu(&vcands, &vvecs).unwrap();
            for (idx, (&c, &g)) in cpu_vfps.iter().zip(&gpu_vfps).enumerate() {
                assert_eq!(c, g, "NEON V128 Metal vs CPU mismatch for cand_idx={idx}");
            }
        }
    }
}
