//! Batches of small programs evaluated on test vectors, on the GPU (`shaders/superopt_eval.metal`) or by the CPU version
//! of the same kernels: which programs are right (`superopt_eval_batch`, `superopt_eval_super`), a fingerprint of their
//! values (`superopt_fingerprint_super`), how far they are from right (`superopt_score_super_batch`), and mutations of
//! seed programs scored where they are made (`superopt_stoke_mutate_score`).
//!
//! What a thread may take and how many fit in a command buffer: [`crate::bound`]. The queue: [`crate::gpu_run`].

use std::sync::{Arc, Mutex};

use crate::bound::{self, Fuel, Part};
use crate::gpu_run::{Job, Kernel, OUT_OF_TIME, Run, Session, Slot, Ticket, bytes, view, view_mut};
use crate::slice::{Inst, MAX_CAND_INSTS, MAX_INPUTS, Program, Width, eval_inst, op};

/// Thread-safe handle to a single shared Metal GPU [`Evaluator`] fed concurrently by CPU workers.
pub type SharedEvaluator = Arc<Mutex<Evaluator>>;

/// Programs of up to 8 instructions the search collects before it has them evaluated.
pub const MAX_GPU_BATCH: usize = 65_536;
/// The most threads of a command buffer that evaluates programs (fewer when they are long: `bound::split`).
const MAX_THREADS: usize = 262_144;
/// Number of adversarial test vectors packed into `GpuVecs` / `GpuSuperVecs`.
pub const N_FAST_VECS: usize = 64;
/// The vectors by which the mutation kernel scores: near misses are final after them.
pub const N_FIRST_VECS: usize = 16;
/// Minimum batch size where Metal dispatch beats CPU evaluation overhead.
pub const GPU_MIN_BATCH: usize = 1024;
/// Maximum passing candidate indices recorded per dispatch.
const MAX_MATCHES: usize = 8192;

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

/// Maximum seed programs uploaded per on-GPU STOKE mutation dispatch (`64 * 200 B = 12.8 KB`).
pub const MAX_GPU_STOKE_SEEDS: usize = 64;
/// Tier 0 (`[0..192)`): strictly-shorter zero-error hits (`n_insts < target_max_words`) — NEVER crowded out!
pub const MAX_GPU_STOKE_SHORT_HITS: usize = 192;
/// Tier 1 (`[192..320)`): equal-length zero-error hits (`n_insts == target_max_words`) for lower-latency / Oracle wins.
pub const MAX_GPU_STOKE_EQ_HITS: usize = 128;
/// Total zero-error hit capacity (`[0..320)`).
pub const MAX_GPU_STOKE_ZERO_HITS: usize = MAX_GPU_STOKE_SHORT_HITS + MAX_GPU_STOKE_EQ_HITS;
/// Tier 2 (`[320..512)`): `8` per-island stratified near-miss bins × `24` slots/island = `192` slots.
pub const GPU_STOKE_NEAR_BINS: usize = 8;
pub const GPU_STOKE_NEAR_PER_BIN: usize = 24;
pub const MAX_GPU_STOKE_NEAR_HITS: usize = GPU_STOKE_NEAR_BINS * GPU_STOKE_NEAR_PER_BIN;
pub const MAX_GPU_STOKE_HITS: usize = MAX_GPU_STOKE_ZERO_HITS + MAX_GPU_STOKE_NEAR_HITS;
/// Threads of a mutation dispatch.
pub const MAX_GPU_STOKE_CANDS: usize = 49_152;
/// Threads of one for programs of more than 12 instructions.
pub const MAX_GPU_STOKE_WIDE_CANDS: usize = 32_768;
/// Multi-trial per-thread iterations for fast (`<= 12` ops) on-GPU STOKE batches (`49,152 × 4 = 196,608` cands/batch).
pub const GPU_STOKE_TRIALS_FAST: u32 = 4;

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

/// 8-byte POD candidate score written by `superopt_score_super_batch`.
/// `bit_err` matches `isa::hamming_arith_distance` bit-for-bit; `vec_mismatches == 0` iff exact match across all vectors.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash)]
pub struct GpuScore {
    pub bit_err: u32,
    pub vec_mismatches: u32,
}

/// Parameters for `superopt_stoke_mutate_score` (448 bytes, as in the shader).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuStokeParams {
    pub n_seeds: u32,
    pub n_cands: u32,
    pub max_ops: u32,
    pub max_keep_dist: u32,
    pub palette_len: u32,
    pub imms_len: u32,
    pub shifts_len: u32,
    pub n_const_pool: u32,
    pub rng_seed: u64,
    pub palette: [u32; 64],
    pub imms: [u32; 16],
    pub shifts: [u32; 16],
    pub n_trials: u32,
    pub target_max_words: u32,
    /// The first thread's number (a batch goes out in parts), and the most steps a thread may take (`bound`).
    pub base: u32,
    pub cap: u32,
    /// Words the kernel may write: 4 for each program number.
    pub room: u32,
    /// Trials of a thread ([`GpuStokeParams::divide`]).
    pub share: u32,
}

impl GpuStokeParams {
    /// The threads that do one program number's trials.
    pub fn shares(&self) -> u32 {
        self.n_trials.clamp(1, bound::TRIALS).div_ceil(self.share.clamp(1, bound::SHARE))
    }

    /// From `n_cands` program numbers of `n_trials` trials each to threads that do `share` of them.
    pub fn divide(mut self, share: u32, vecs: &GpuSuperVecs) -> Self {
        (self.n_trials, self.share) = (self.n_trials.clamp(1, bound::TRIALS), share);
        self.room = self.n_cands * 4;
        self.n_cands *= self.shares();
        self.cap = bound::mutate_cap(&self, vecs);
        self
    }
}

impl Default for GpuStokeParams {
    fn default() -> Self {
        Self {
            n_seeds: 0,
            n_cands: 0,
            max_ops: 12,
            max_keep_dist: 64,
            palette_len: 1,
            imms_len: 1,
            shifts_len: 1,
            n_const_pool: 0,
            rng_seed: 0x570C_E840_0000_0001,
            palette: [4; 64],
            imms: [0; 16],
            shifts: [1; 16],
            n_trials: 1,
            target_max_words: 0,
            base: 0,
            cap: 0,
            room: 0,
            share: bound::SHARE,
        }
    }
}

/// A program the mutations found, with its scores. (The kernel writes a word for it: see [`found_word`].)
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct GpuStokeHit {
    pub seed_idx: u32,
    pub bit_err: u32,
    pub vec_mismatches: u32,
    pub approx_words: u32,
    pub cand: GpuSuperCand,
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

/// One thread of `superopt_eval_batch`: whether the program is right on every vector, or `None` without fuel.
fn batch_thread(cand: &GpuCand, vecs: &GpuVecs, fuel: &mut Fuel) -> Option<bool> {
    let w = match vecs.width {
        8 => Width::W8,
        16 => Width::W16,
        32 => Width::W32,
        _ => Width::W64,
    };
    let n_in = (vecs.n_inputs as usize).min(MAX_INPUTS);
    let n_vecs = (vecs.n_vecs as usize).min(N_FAST_VECS);
    let mask = vecs.mask;
    let n_insts = ((cand.header & 0xFF) as usize).min(MAX_CAND_INSTS);
    let out_reg = ((cand.header >> 8) & 0xFF) as usize;
    let per_vec = bound::batch_steps(cand, vecs).0;
    if !fuel.pay(1 + n_insts as u32) {
        return None;
    }
    let mut unpacked = [Inst::default(); MAX_CAND_INSTS];
    for (k, slot) in unpacked.iter_mut().enumerate().take(n_insts) {
        *slot = unpack_inst(cand.insts[k], vecs);
    }
    let mut regs = [0u64; MAX_INPUTS + MAX_CAND_INSTS];
    for v in 0..n_vecs {
        if !fuel.pay(per_vec) {
            return None;
        }
        for i in 0..n_in {
            regs[i] = vecs.inputs[v][i] & mask;
        }
        for (k, inst) in unpacked.iter().enumerate().take(n_insts) {
            regs[n_in + k] = eval_inst(inst, &regs[..n_in + k], w);
        }
        let got = regs.get(out_reg).copied().unwrap_or(0) & mask;
        if got != (vecs.expected[v] & mask) {
            return Some(false);
        }
    }
    Some(true)
}

/// `thread` on every candidate with all the fuel it wants.
fn on_cpu<C, R>(cands: &[C], mut thread: impl FnMut(&C, &mut Fuel) -> Option<R>) -> impl Iterator<Item = R> {
    cands.iter().map(move |c| {
        let mut pool = u32::MAX;
        thread(c, &mut Fuel::new(&mut pool, u32::MAX, u32::MAX, u32::MAX)).expect("fuel without end")
    })
}

/// The first `MAX_MATCHES` places of `true`.
fn places(right: impl Iterator<Item = bool>) -> Vec<u32> {
    right.enumerate().filter(|&(_, r)| r).map(|(i, _)| i as u32).take(MAX_MATCHES).collect()
}

/// CPU version of `superopt_eval_batch`.
pub fn eval_batch_cpu(cands: &[GpuCand], vecs: &GpuVecs) -> Vec<u32> {
    places(on_cpu(cands, |c, f| batch_thread(c, vecs, f)))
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

    if op == 2 {
        return va;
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

/// One thread of the kernels over `GpuSuperCand`: the program's value on each vector goes to `each`, which says whether
/// to go on. Whether it always did, or `None` without fuel.
fn super_thread(
    cand: &GpuSuperCand,
    vecs: &GpuSuperVecs,
    fuel: &mut Fuel,
    mut each: impl FnMut(usize, GpuVal128) -> bool,
) -> Option<bool> {
    let n_in = (vecs.n_inputs as usize).min(MAX_SUPER_GPU_INPUTS);
    let n_vecs = (vecs.n_vecs as usize).min(N_FAST_VECS);
    let is_vec = vecs.ty == 4;
    let mask = vecs.mask;
    let n_insts = ((cand.header & 0xFF) as usize).min(MAX_SUPER_GPU_OPS);
    let out_reg = (((cand.header >> 8) & 0xFF) as usize).min(31);
    let per_vec = bound::super_steps(cand, vecs).0;
    if !fuel.pay(1 + n_insts as u32) {
        return None;
    }
    let mut regs = [GpuVal128::default(); 32];
    for v in 0..n_vecs {
        if !fuel.pay(per_vec) {
            return None;
        }
        for i in 0..n_in {
            regs[i] = mask_gpu_val(vecs.inputs[v][i], is_vec, mask);
        }
        for k in 0..n_insts {
            regs[n_in + k] = eval_super_one_cpu(cand.insts[k], &regs, vecs);
        }
        if !each(v, mask_gpu_val(regs[out_reg], is_vec, mask)) {
            return Some(false);
        }
    }
    Some(true)
}

/// One thread of `superopt_eval_super`.
fn match_thread(cand: &GpuSuperCand, vecs: &GpuSuperVecs, fuel: &mut Fuel) -> Option<bool> {
    super_thread(cand, vecs, fuel, |v, got| got == mask_gpu_val(vecs.expected[v], vecs.ty == 4, vecs.mask))
}

/// One thread of `superopt_fingerprint_super`.
fn print_thread(cand: &GpuSuperCand, vecs: &GpuSuperVecs, fuel: &mut Fuel) -> Option<GpuFingerprint> {
    let n_vecs = (vecs.n_vecs as u64).min(N_FAST_VECS as u64);
    let mut h0 = 0x9E37_79B9_7F4A_7C15u64 ^ n_vecs;
    let mut h1 = 0xC2B2_AE3D_27D4_EB4Fu64 ^ n_vecs.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    super_thread(cand, vecs, fuel, |v, got| {
        let step = ((v as u64) + 1).wrapping_mul(0x517C_C1B7_2722_0A95);
        h0 = mix64_fp(h0 ^ got.lo.wrapping_add(step));
        h1 = mix64_fp(h1 ^ got.hi.wrapping_add(got.lo.rotate_left(17)) ^ step.rotate_left(31));
        h0 = h0.wrapping_add(h1);
        h1 = h1.rotate_left(23) ^ h0;
        true
    })?;
    Some(GpuFingerprint { h0, h1 })
}

/// One thread of `superopt_score_super_batch`.
fn score_thread(cand: &GpuSuperCand, vecs: &GpuSuperVecs, fuel: &mut Fuel) -> Option<GpuScore> {
    let is_vec = vecs.ty == 4;
    let mut s = GpuScore::default();
    super_thread(cand, vecs, fuel, |v, got| {
        let exp = mask_gpu_val(vecs.expected[v], is_vec, vecs.mask);
        let xor_lo = got.lo ^ exp.lo;
        let xor_hi = if is_vec { got.hi ^ exp.hi } else { 0 };
        if xor_lo != 0 || xor_hi != 0 {
            s.vec_mismatches += 1;
            let ham = xor_lo.count_ones() + xor_hi.count_ones();
            let arith = if !is_vec {
                let diff = got.lo.wrapping_sub(exp.lo).min(exp.lo.wrapping_sub(got.lo));
                if diff == 0 { 0 } else { 64 - diff.leading_zeros() }
            } else {
                0
            };
            s.bit_err = s.bit_err.wrapping_add(ham * 4 + arith);
        }
        true
    })?;
    Some(s)
}

/// CPU version of `superopt_eval_super`.
pub fn eval_super_batch_cpu(cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> Vec<u32> {
    places(on_cpu(cands, |c, f| match_thread(c, vecs, f)))
}

/// CPU version of `superopt_fingerprint_super`.
pub fn fingerprint_super_batch_cpu(cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> Vec<u128> {
    on_cpu(cands, |c, f| print_thread(c, vecs, f)).map(GpuFingerprint::to_u128).collect()
}

/// CPU version of `superopt_score_super_batch`: the combined Hamming and scalar log-arithmetic distance (`bit_err`, as
/// `isa::hamming_arith_distance`) and the vectors that differ (`vec_mismatches`, 0 iff the program is right on all).
pub fn score_super_batch_cpu(cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> Vec<GpuScore> {
    on_cpu(cands, |c, f| score_thread(c, vecs, f)).collect()
}

/// Runs the CPU version of a slot's dispatch, thread after thread, on the slot's buffers and with its fuel. Returns the
/// most steps one thread took.
pub(crate) fn twin(kernel: Kernel, s: &mut Slot) -> u32 {
    let (n, cap) = (s.threads, s.cap);
    let mut pool = s.fuel.as_slice()[0];
    let (mut dry, mut most) = (0, 0);
    let vecs = view::<GpuSuperVecs>(&s.vecs, if kernel == Kernel::Batch { 0 } else { 1 });
    let found = |right: Option<bool>, i: usize, counts: &mut [u32], out: &mut [u32]| {
        if right == Some(true) {
            if let Some(o) = out.get_mut(counts[0] as usize) {
                *o = i as u32;
            }
            counts[0] += 1;
        }
    };
    for i in 0..n {
        let need = match kernel {
            Kernel::Batch => bound::batch_steps(&view(&s.input, n)[i], &view(&s.vecs, 1)[0]).1,
            Kernel::Mutate => 64,
            _ => bound::super_steps(&view(&s.input, n)[i], &vecs[0]).1,
        };
        let longest = if kernel == Kernel::Mutate { 512 } else { need };
        let mut fuel = Fuel::new(&mut pool, cap, need, longest);
        let ok = match kernel {
            Kernel::Batch => {
                let r = batch_thread(&view(&s.input, n)[i], &view(&s.vecs, 1)[0], &mut fuel);
                found(r, i, s.counts.as_mut_slice(), view_mut(&mut s.out, MAX_MATCHES));
                r.is_some()
            }
            Kernel::Super => {
                let r = match_thread(&view(&s.input, n)[i], &vecs[0], &mut fuel);
                found(r, i, s.counts.as_mut_slice(), view_mut(&mut s.out, MAX_MATCHES));
                r.is_some()
            }
            Kernel::Print => {
                let r = print_thread(&view(&s.input, n)[i], &vecs[0], &mut fuel);
                view_mut(&mut s.out, n)[i] = r.unwrap_or_default();
                r.is_some()
            }
            Kernel::Score => {
                let r = score_thread(&view(&s.input, n)[i], &vecs[0], &mut fuel);
                view_mut(&mut s.out, n)[i] = r.unwrap_or_default();
                r.is_some()
            }
            Kernel::Mutate => {
                let p = &view::<GpuStokeParams>(&s.params, 1)[0];
                let seeds = view::<GpuSuperCand>(&s.input, p.n_seeds as usize);
                let out = view_mut::<u32>(&mut s.out, p.room as usize);
                mutate_thread(seeds, &vecs[0], p, i as u32, &mut fuel, &mut |tier, hit| {
                    if let Some(o) = out.get_mut((hit.cand.pad / 8 * 4 + hit.cand.pad % 8) as usize) {
                        *o = found_word(tier, &hit);
                    }
                })
            }
        };
        most = most.max(fuel.taken);
        dry += !ok as u32;
    }
    s.fuel.as_mut_slice().copy_from_slice(&[pool, dry]);
    most
}

/// The hits kept of each kind: programs shorter than the target, as long, and near misses by island.
fn tier_room(tier: usize) -> usize {
    [MAX_GPU_STOKE_SHORT_HITS, MAX_GPU_STOKE_EQ_HITS, GPU_STOKE_NEAR_PER_BIN][tier.min(2)]
}

/// What the kernel writes for a hit: its kind, words, wrong vectors and distance. (Those two count over the first 16
/// vectors: at most 16, and 16 times 320.)
fn found_word(tier: usize, h: &GpuStokeHit) -> u32 {
    let scores = h.approx_words << 21 | h.vec_mismatches << 16 | h.bit_err.min(0xffff);
    1 << 31 | (tier.min(2) as u32) << 26 | scores
}

// ============================================================================
// `Evaluator`: the kernels, or their CPU versions
// ============================================================================

/// True if `CONCORDE_UNITS` explicitly disables GPU execution (`no-gpu`).
pub fn gpu_disabled_by_env() -> bool {
    std::env::var("CONCORDE_UNITS").is_ok_and(|v| v.split(',').any(|p| p.trim() == "no-gpu"))
}

/// Whether the kernels' CPU versions stand in for the GPU (`gpu_run::Session::twin`), to measure what threads take.
pub fn twin_by_env() -> bool {
    std::env::var_os("CONCORDE_SUPEROPT_TWIN").is_some_and(|v| v == "1")
}

/// Handles of batches handed in (`Evaluator::try_submit_*`).
pub type ScoreTicket = Ticket;
pub type FpTicket = Ticket;
pub type StokeMutTicket = Ticket;

/// Evaluates batches of programs on the GPU, or on the CPU with the same results.
pub struct Evaluator {
    use_gpu: bool,
    gpu_init_tried: bool,
    gpu_init_err: Option<String>,
    gpu: Option<Session>,
    gpu_dispatches: u64,
    gpu_cands_eval: u64,
}

impl Evaluator {
    pub fn new(use_gpu: bool) -> Self {
        Self {
            use_gpu: use_gpu && (!gpu_disabled_by_env() || twin_by_env()),
            gpu_init_tried: false,
            gpu_init_err: None,
            gpu: None,
            gpu_dispatches: 0,
            gpu_cands_eval: 0,
        }
    }

    /// The CPU versions of the kernels behind the GPU's queue.
    pub fn twin() -> Self {
        Self { use_gpu: true, gpu_init_tried: true, gpu: Some(Session::twin()), ..Self::new(false) }
    }

    /// Command buffers handed in so far.
    #[inline]
    pub const fn gpu_dispatches(&self) -> u64 {
        self.gpu_dispatches
    }

    /// Programs evaluated in them.
    #[inline]
    pub const fn gpu_cands_eval(&self) -> u64 {
        self.gpu_cands_eval
    }

    /// `(gpu_dispatches, gpu_cands_eval)`.
    #[inline]
    pub const fn telemetry(&self) -> (u64, u64) {
        (self.gpu_dispatches, self.gpu_cands_eval)
    }

    /// What the command buffers took, by kernel.
    pub fn session(&self) -> Option<&Session> {
        self.gpu.as_ref()
    }

    /// Whether batches go to the GPU (starts it if they may).
    pub fn has_gpu(&mut self) -> bool {
        self.ensure_gpu();
        self.gpu.is_some()
    }

    /// Why they do not.
    pub fn gpu_init_error(&mut self) -> Option<&str> {
        self.ensure_gpu();
        self.gpu_init_err.as_deref()
    }

    fn ensure_gpu(&mut self) {
        if !self.use_gpu || self.gpu_init_tried {
            return;
        }
        self.gpu_init_tried = true;
        match if twin_by_env() { Ok(Session::twin()) } else { Session::new() } {
            Ok(sess) => self.gpu = Some(sess),
            Err(e) => self.gpu_init_err = Some(e),
        }
    }

    /// No batch waits longer than this for a GPU that another process has.
    pub fn wait_until(&mut self, until: Option<std::time::Instant>) {
        self.ensure_gpu();
        if let Some(gpu) = &mut self.gpu {
            gpu.until = until;
        }
    }

    /// A batch that failed is a bug or a GPU in trouble: the rest runs on the CPU.
    fn failed<T>(&mut self, r: Result<T, String>) -> Result<T, String> {
        if let Err(e) = &r
            && e != OUT_OF_TIME
        {
            self.gpu = None;
            self.gpu_init_err = Some(e.clone());
        }
        r
    }

    /// Hands `part` of the programs, all of `cands`, to `kernel`; `None` when the queue is full or there is no GPU.
    fn submit<C: Copy, V: Copy>(&mut self, kernel: Kernel, cands: &[C], vecs: &V, part: Part) -> Option<Ticket> {
        let n = cands.len();
        let run = Run { n: n as u32, max_matches: MAX_MATCHES as u32, cap: part.cap, pad: 0 };
        let job = Job {
            kernel,
            input: bytes(cands),
            vecs: bytes(std::slice::from_ref(vecs)),
            params: bytes(std::slice::from_ref(&run)),
            out: match kernel {
                Kernel::Batch | Kernel::Super => MAX_MATCHES * 4,
                Kernel::Print => n * size_of::<GpuFingerprint>(),
                _ => n * size_of::<GpuScore>(),
            },
            threads: n,
            cap: part.cap,
            pool: part.pool,
            check: None,
        };
        self.hand_in(&job, n)
    }

    fn hand_in(&mut self, job: &Job, n_cands: usize) -> Option<Ticket> {
        let r = self.gpu.as_mut()?.submit(job, n_cands);
        let t = self.failed(r).ok()??;
        self.gpu_dispatches += 1;
        self.gpu_cands_eval += n_cands as u64;
        Some(t)
    }

    /// `cands` through `kernel`, in as many command buffers as they need, `read` in their order. `false` (and nothing to
    /// be used of what was read) if there is no GPU or it failed.
    fn run<C: Copy, V: Copy>(
        &mut self,
        kernel: Kernel,
        cands: &[C],
        vecs: &V,
        need: impl Fn(&C) -> u32,
        mut read: impl FnMut(usize, usize, &Slot) -> bool,
    ) -> bool {
        self.ensure_gpu();
        let mut parts = bound::split(kernel, cands.iter().map(need), MAX_THREADS).into_iter().peekable();
        let mut waiting = std::collections::VecDeque::new();
        let mut at = 0;
        loop {
            if let Some(&p) = parts.peek()
                && let Some(t) = self.submit(kernel, &cands[at..at + p.threads], vecs, p)
            {
                waiting.push_back((at, t));
                at += p.threads;
                parts.next();
                continue;
            }
            let Some((first, t)) = waiting.pop_front() else {
                return parts.peek().is_none();
            };
            let Some(sess) = self.gpu.as_mut() else {
                return false;
            };
            let r = sess.collect(t, |s| read(first, t.n_cands, s));
            if self.failed(r) != Ok(true) {
                // (What is still queued is freed too.)
                while let (Some((_, t)), Some(sess)) = (waiting.pop_front(), self.gpu.as_mut()) {
                    let _ = sess.collect(t, |_| ());
                }
                return false;
            }
        }
    }

    /// The matches of `superopt_eval_batch` or `superopt_eval_super`.
    fn matches<C: Copy, V: Copy>(
        &mut self,
        kernel: Kernel,
        cands: &[C],
        vecs: &V,
        need: impl Fn(&C) -> u32,
    ) -> Option<Vec<u32>> {
        let mut all = vec![];
        let ok = self.run(kernel, cands, vecs, need, |first, _, s| {
            // (More than fit: which ones are there depends on the threads' order.)
            let n = s.counts.as_slice()[0] as usize;
            let mut some = view::<u32>(&s.out, n.min(MAX_MATCHES)).to_vec();
            some.sort_unstable();
            all.extend(some.iter().map(|&m| m + first as u32));
            n <= MAX_MATCHES
        });
        ok.then_some(all)
    }

    /// The programs of `cands` that are right on every vector, and whether the GPU said so.
    pub fn eval_batch(&mut self, cands: &[GpuCand], vecs: &GpuVecs) -> (Vec<u32>, bool) {
        if self.use_gpu
            && cands.len() >= GPU_MIN_BATCH
            && let Some(m) = self.matches(Kernel::Batch, cands, vecs, |c| bound::batch_steps(c, vecs).1)
        {
            return (m, true);
        }
        (eval_batch_cpu(cands, vecs), false)
    }

    /// The same on the GPU, however few they are (tests).
    pub fn eval_batch_force_gpu(&mut self, cands: &[GpuCand], vecs: &GpuVecs) -> Result<Vec<u32>, String> {
        let r = self.matches(Kernel::Batch, cands, vecs, |c| bound::batch_steps(c, vecs).1);
        r.ok_or_else(|| self.why_not())
    }

    /// The programs of `cands` that are right on every vector, and whether the GPU said so.
    pub fn eval_super_batch(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> (Vec<u32>, bool) {
        if self.use_gpu
            && cands.len() >= GPU_MIN_BATCH
            && let Some(m) = self.matches(Kernel::Super, cands, vecs, |c| bound::super_steps(c, vecs).1)
        {
            return (m, true);
        }
        (eval_super_batch_cpu(cands, vecs), false)
    }

    /// The same on the GPU, however few they are (tests).
    pub fn eval_super_batch_force_gpu(
        &mut self,
        cands: &[GpuSuperCand],
        vecs: &GpuSuperVecs,
    ) -> Result<Vec<u32>, String> {
        let r = self.matches(Kernel::Super, cands, vecs, |c| bound::super_steps(c, vecs).1);
        r.ok_or_else(|| self.why_not())
    }

    fn why_not(&self) -> String {
        self.gpu_init_err.clone().unwrap_or_else(|| "no GPU, or more matches than fit".to_string())
    }

    /// The fingerprint of every program's values into `out`; whether the GPU computed them.
    pub fn fingerprint_super_batch_into(
        &mut self,
        cands: &[GpuSuperCand],
        vecs: &GpuSuperVecs,
        out: &mut Vec<u128>,
    ) -> bool {
        let gpu = self.use_gpu && cands.len() >= GPU_MIN_BATCH && self.prints(cands, vecs, out);
        if !gpu {
            out.clear();
            out.extend(fingerprint_super_batch_cpu(cands, vecs));
        }
        gpu
    }

    fn prints(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs, out: &mut Vec<u128>) -> bool {
        out.clear();
        self.run(Kernel::Print, cands, vecs, |c| bound::super_steps(c, vecs).1, |_, n, s| {
            read_prints(s, n, out);
            true
        })
    }

    /// The fingerprints, and whether the GPU computed them.
    pub fn fingerprint_super_batch(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> (Vec<u128>, bool) {
        let mut out = Vec::with_capacity(cands.len());
        let used_gpu = self.fingerprint_super_batch_into(cands, vecs, &mut out);
        (out, used_gpu)
    }

    /// The same on the GPU, however few they are (tests).
    pub fn fingerprint_super_batch_force_gpu(
        &mut self,
        cands: &[GpuSuperCand],
        vecs: &GpuSuperVecs,
    ) -> Result<Vec<u128>, String> {
        let mut out = vec![];
        if self.prints(cands, vecs, &mut out) { Ok(out) } else { Err(self.why_not()) }
    }

    /// How far every program's values are from the wanted ones into `out`; whether the GPU computed it.
    pub fn score_super_batch_into(
        &mut self,
        cands: &[GpuSuperCand],
        vecs: &GpuSuperVecs,
        out: &mut Vec<GpuScore>,
    ) -> bool {
        let gpu = self.use_gpu && cands.len() >= GPU_MIN_BATCH && self.scores(cands, vecs, out);
        if !gpu {
            out.clear();
            out.extend(score_super_batch_cpu(cands, vecs));
        }
        gpu
    }

    fn scores(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs, out: &mut Vec<GpuScore>) -> bool {
        out.clear();
        self.run(Kernel::Score, cands, vecs, |c| bound::super_steps(c, vecs).1, |_, n, s| {
            out.extend_from_slice(view(&s.out, n));
            true
        })
    }

    /// The scores, and whether the GPU computed them.
    pub fn score_super_batch(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> (Vec<GpuScore>, bool) {
        let mut out = Vec::with_capacity(cands.len());
        let used_gpu = self.score_super_batch_into(cands, vecs, &mut out);
        (out, used_gpu)
    }

    /// The same on the GPU, however few they are (tests).
    pub fn score_super_batch_force_gpu(
        &mut self,
        cands: &[GpuSuperCand],
        vecs: &GpuSuperVecs,
    ) -> Result<Vec<GpuScore>, String> {
        let mut out = vec![];
        if self.scores(cands, vecs, &mut out) { Ok(out) } else { Err(self.why_not()) }
    }

    /// Hands in a batch without waiting for it, if it fits one command buffer and the queue has room.
    fn try_submit(&mut self, kernel: Kernel, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> Option<Ticket> {
        if !self.use_gpu || cands.len() < GPU_MIN_BATCH {
            return None;
        }
        self.ensure_gpu();
        self.gpu.as_ref()?;
        match bound::split(kernel, cands.iter().map(|c| bound::super_steps(c, vecs).1), MAX_THREADS)[..] {
            [part] => self.submit(kernel, cands, vecs, part),
            _ => None,
        }
    }

    pub fn try_submit_score_super(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> Option<ScoreTicket> {
        self.try_submit(Kernel::Score, cands, vecs)
    }

    pub fn try_submit_fingerprint_super(&mut self, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> Option<FpTicket> {
        self.try_submit(Kernel::Print, cands, vecs)
    }

    /// Whether a batch is done (or its GPU gone).
    pub fn is_ready(&mut self, ticket: Ticket) -> bool {
        self.gpu.as_mut().is_none_or(|s| s.ready(ticket))
    }

    /// Waits for a batch and takes what `read` makes of its buffers.
    fn collect<R>(&mut self, ticket: Ticket, read: impl FnOnce(&Slot) -> R) -> Result<R, String> {
        let sess = self.gpu.as_mut().ok_or_else(|| "no GPU".to_string())?;
        let r = sess.collect(ticket, read);
        self.failed(r)
    }

    pub fn collect_score_super_into(&mut self, ticket: ScoreTicket, out: &mut Vec<GpuScore>) -> Result<(), String> {
        out.clear();
        self.collect(ticket, |s| out.extend_from_slice(view(&s.out, ticket.n_cands)))
    }

    pub fn collect_fingerprint_super_into(&mut self, ticket: FpTicket, out: &mut Vec<u128>) -> Result<(), String> {
        out.clear();
        self.collect(ticket, |s| read_prints(s, ticket.n_cands, out))
    }

    /// Mutates a seed `params.n_trials` times for each of up to `params.n_cands` numbers and scores what comes out;
    /// `n_cands` of the ticket says how many programs that is. They take as many command buffers as they need, one after
    /// the other (`gpu_run::Slot`).
    ///
    /// The kernel gets the first 16 vectors only. Its scores are over those in any case, and more threads fit into a
    /// command buffer when the longest has 16 vectors before it and not 64. The few programs that are right on all 16 go
    /// through the scoring kernel with the others before the batch is done ([`Found`]).
    pub fn try_submit_stoke_mutate_score(
        &mut self,
        seeds: &[GpuSuperCand],
        vecs: &GpuSuperVecs,
        params: &GpuStokeParams,
    ) -> Option<StokeMutTicket> {
        let numbers = (params.n_cands as usize).min(MAX_GPU_STOKE_CANDS);
        if !self.use_gpu || vecs.ty == 4 || vecs.n_inputs == 0 || seeds.is_empty() || numbers == 0 {
            return None;
        }
        self.ensure_gpu();
        let seeds = &seeds[..seeds.len().min(MAX_GPU_STOKE_SEEDS)];
        let p = GpuStokeParams { n_seeds: seeds.len() as u32, n_cands: numbers as u32, base: 0, ..*params };
        let first = GpuSuperVecs { n_vecs: vecs.n_vecs.min(N_FIRST_VECS as u32), ..*vecs };
        let p = p.divide(bound::SHARE, &first);
        let (threads, cap) = (p.n_cands as usize, p.cap);
        let job = Job {
            kernel: Kernel::Mutate,
            input: bytes(seeds),
            vecs: bytes(std::slice::from_ref(&first)),
            params: bytes(std::slice::from_ref(&p)),
            out: p.room as usize * 4,
            threads,
            cap,
            pool: u32::MAX,
            check: Some(vecs),
        };
        self.hand_in(&job, numbers * p.n_trials as usize)
    }

    /// Waits for the mutations and gives their hits: right and shorter, right and as long, near misses by island. The
    /// kernel says which thread and trial found what; the programs of the first ones of each kind, as many as fit, are
    /// made again here.
    pub fn collect_stoke_mutate_into(
        &mut self,
        ticket: StokeMutTicket,
        out_hits: &mut Vec<GpuStokeHit>,
    ) -> Result<(), String> {
        out_hits.clear();
        self.collect(ticket, |s| *out_hits = s.hits())
    }
}

fn read_prints(s: &Slot, n: usize, out: &mut Vec<u128>) {
    out.extend(view::<GpuFingerprint>(&s.out, n).iter().map(|fp| fp.to_u128()));
}

/// Waits for a batch without keeping the others from the evaluator.
fn wait_unlocked(gpu_ref: &SharedEvaluator, ticket: Ticket) -> Result<(), String> {
    for poll in 0..4096u32 {
        let mut ev = gpu_ref.lock().map_err(|_| "GPU evaluator mutex poisoned".to_string())?;
        if ev.is_ready(ticket) {
            break;
        }
        let kept_out = ev.gpu.as_ref().filter(|gpu| gpu.kept_out()).map(|gpu| gpu.until);
        drop(ev);
        if let Some(until) = kept_out {
            // Another process has the GPU. This one queues up for it, and the next look here sends what waits. (Also if
            // it takes longer than this part of the search should: a part whose batch comes back late uses it still.)
            let start = std::time::Instant::now();
            let got = crate::gpu_run::wait_for_lock(until);
            crate::prover::later(start.elapsed());
            if let Ok(mut ev) = gpu_ref.lock() {
                ev.is_ready(ticket);
                if !got && ev.gpu.as_mut().is_some_and(|gpu| gpu.forget(ticket)) {
                    return Err(OUT_OF_TIME.to_string());
                }
            }
            concorde_gpu::release_lock_when_idle();
        } else if poll < 8 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(30));
        }
    }
    Ok(())
}

/// Waits for `ticket` without holding the evaluator meanwhile, then copies the hits.
pub fn collect_stoke_mutate_unlocked(
    gpu_ref: &SharedEvaluator,
    ticket: StokeMutTicket,
    out_hits: &mut Vec<GpuStokeHit>,
) -> Result<(), String> {
    wait_unlocked(gpu_ref, ticket)?;
    match gpu_ref.lock() {
        Ok(mut ev) => ev.collect_stoke_mutate_into(ticket, out_hits),
        Err(_) => Err("GPU evaluator mutex poisoned".to_string()),
    }
}

/// What the kernel found with the first 16 vectors, on its way to the hits that are kept: the programs it takes for right
/// have to be right on the others too, and the scoring kernel says whether they are.
pub struct Found {
    seeds: Vec<GpuSuperCand>,
    p: GpuStokeParams,
    /// The vectors after the first 16.
    pub others: GpuSuperVecs,
    /// The hits kept so far, by kind.
    tiers: [Vec<GpuStokeHit>; 2 + GPU_STOKE_NEAR_BINS],
    /// The programs right on the first vectors that were not tried yet (place in the kernel's output, and its word), in
    /// their order, and those that are tried now.
    right: [std::collections::VecDeque<(usize, u32)>; 2],
    now: Vec<(usize, GpuStokeHit)>,
    /// Whether some were tried already.
    later: bool,
}

/// More programs than there is room for are tried first, so that a few wrong ones do not cost another command buffer.
const SPARE: usize = 32;

impl Found {
    /// The most programs tried at once. If the first ones, not many more than there is room for, leave room, most are
    /// wrong: the vectors that showed the search its mistakes come after the first 16.
    pub const MOST: usize = 16_384;

    pub fn new(seeds: &[GpuSuperCand], vecs: &GpuSuperVecs, p: &GpuStokeParams) -> Self {
        let n = (vecs.n_vecs as usize).min(N_FAST_VECS);
        let first = n.min(N_FIRST_VECS);
        let mut others = GpuSuperVecs { n_vecs: (n - first) as u32, ..*vecs };
        others.inputs.copy_within(first..n, 0);
        others.expected.copy_within(first..n, 0);
        let (tiers, right) = Default::default();
        Found { seeds: seeds.to_vec(), p: *p, others, tiers, right, now: vec![], later: false }
    }

    /// Takes the kernel's output, a word for each trial.
    pub fn take(&mut self, words: &[u32]) {
        for (at, &w) in words.iter().enumerate().filter(|w| *w.1 != 0) {
            let near = (at / 4 % self.p.n_seeds.max(1) as usize) & 7;
            match (w >> 26 & 3) as usize {
                kind @ (0 | 1) => self.right[kind].push_back((at, w)),
                _ if self.tiers[2 + near].len() < tier_room(2) => {
                    let hit = self.again(at, w);
                    self.tiers[2 + near].extend(hit);
                }
                _ => (),
            }
        }
    }

    /// The program of a word, made again.
    fn again(&self, at: usize, w: u32) -> Option<GpuStokeHit> {
        let mut pool = u32::MAX;
        let mut fuel = Fuel::new(&mut pool, u32::MAX, u32::MAX, u32::MAX);
        let mut made = None;
        let (id, trial) = (at as u32 / 4, at as u32 % 4);
        mutate(&self.seeds, &self.others, &self.p, id, trial, false, &mut fuel, &mut |_, hit| {
            let (bit_err, vec_mismatches, approx_words) = (w & 0xffff, w >> 16 & 31, w >> 21 & 31);
            made = Some(GpuStokeHit { bit_err, vec_mismatches, approx_words, ..hit });
        });
        made
    }

    /// Worst-case per-thread step cap of any candidate in `self` scored on `self.others` by `Kernel::Score`.
    pub fn max_score_cap(&self) -> u32 {
        let n_in = self.others.n_inputs.min(MAX_SUPER_GPU_INPUTS as u32);
        let ops = self.p.max_ops.min(16).min(20u32.saturating_sub(n_in));
        let n_vecs = self.others.n_vecs.min(N_FAST_VECS as u32);
        1 + ops + n_vecs * (n_in + ops + 1)
    }

    /// The programs to try next on the other vectors: none when the hits are complete.
    pub fn next(&mut self) -> Vec<GpuSuperCand> {
        self.next_bounded(Self::MOST)
    }

    /// Like [`Found::next`], capped to at most `limit` candidates so one `Kernel::Score` command buffer always fits
    /// `bound::room(Kernel::Score, cap)` on smaller Apple Silicon GPUs (e.g. 5–10 core Macs).
    pub fn next_bounded(&mut self, limit: usize) -> Vec<GpuSuperCand> {
        let cap = limit.clamp(1, Self::MOST);
        for kind in 0..2 {
            let room = tier_room(kind) - self.tiers[kind].len();
            let left = cap.saturating_sub(self.now.len());
            let most = if self.later { left } else { (room + SPARE).min(left) };
            let n = if room > 0 { most.min(self.right[kind].len()) } else { 0 };
            for (at, w) in self.right[kind].drain(..n).collect::<Vec<_>>() {
                let hit = self.again(at, w);
                self.now.extend(hit.map(|hit| (kind, hit)));
            }
        }
        self.later = true;
        if self.others.n_vecs == 0 {
            // (There were no more than 16.)
            self.tried(&vec![GpuScore::default(); self.now.len()]);
        }
        self.now.iter().map(|t| t.1.cand).collect()
    }

    /// Takes the scores of those programs: the right ones are kept, the first ones as many as there is room for.
    pub fn tried(&mut self, scores: &[GpuScore]) {
        for ((kind, hit), s) in self.now.drain(..).zip(scores) {
            if s.vec_mismatches == 0 && self.tiers[kind].len() < tier_room(kind) {
                self.tiers[kind].push(hit);
            }
        }
    }

    pub fn hits(&self) -> Vec<GpuStokeHit> {
        self.tiers.concat()
    }
}

/// The hits kept of the kernel's output, with the CPU version of the scoring kernel.
pub fn found_hits(
    words: &[u32],
    seeds: &[GpuSuperCand],
    vecs: &GpuSuperVecs,
    p: &GpuStokeParams,
) -> Vec<GpuStokeHit> {
    let mut found = Found::new(seeds, vecs, p);
    found.take(words);
    loop {
        let cands = found.next();
        if cands.is_empty() {
            return found.hits();
        }
        found.tried(&score_super_batch_cpu(&cands, &found.others));
    }
}

/// CPU version of `superopt_stoke_mutate_score`: the same hits in the same order as `collect_stoke_mutate_into` gives.
pub fn stoke_mutate_score_cpu(
    seeds: &[GpuSuperCand],
    vecs: &GpuSuperVecs,
    params: &GpuStokeParams,
) -> Vec<GpuStokeHit> {
    let mut tiers: [Vec<GpuStokeHit>; 2 + GPU_STOKE_NEAR_BINS] = Default::default();
    for id in 0..params.n_cands {
        for trial in 0..params.n_trials.clamp(1, bound::TRIALS) {
            let mut pool = u32::MAX;
            let mut fuel = Fuel::new(&mut pool, u32::MAX, u32::MAX, u32::MAX);
            mutate(seeds, vecs, params, id, trial, true, &mut fuel, &mut |tier, hit| {
                if tiers[tier].len() < tier_room(tier) {
                    tiers[tier].push(hit);
                }
            });
        }
    }
    tiers.concat()
}

/// One thread of `superopt_stoke_mutate_score`, its share of a program number's trials: `hit` gets each program found and
/// its tier. `false` without fuel.
fn mutate_thread(
    seeds: &[GpuSuperCand],
    vecs: &GpuSuperVecs,
    params: &GpuStokeParams,
    thread: u32,
    fuel: &mut Fuel,
    hit: &mut dyn FnMut(usize, GpuStokeHit),
) -> bool {
    let (number, shares, share) = (params.base + thread, params.shares(), params.share.clamp(1, bound::SHARE));
    let first = number % shares * share;
    let last = (first + share).min(params.n_trials.clamp(1, bound::TRIALS));
    (first..last).all(|trial| mutate(seeds, vecs, params, number / shares, trial, true, fuel, hit))
}

/// Trial `trial` of program number `id`: `hit` gets the program and its tier if it is worth it, and without `score` the
/// program in any case. `false` without fuel.
#[allow(clippy::too_many_arguments)]
fn mutate(
    seeds: &[GpuSuperCand],
    vecs: &GpuSuperVecs,
    params: &GpuStokeParams,
    id: u32,
    trial: u32,
    score: bool,
    fuel: &mut Fuel,
    hit: &mut dyn FnMut(usize, GpuStokeHit),
) -> bool {
    #[inline]
    fn rng_next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn pick_imm(op: u32, p: &GpuStokeParams, bits: u32, sm: u32, rng: &mut u64) -> (u32, u32) {
        let ilen = p.imms_len.max(1) as u64;
        let slen = p.shifts_len.max(1) as u64;
        if op == 1 || op == 128 {
            let r = rng_next(rng);
            if p.n_const_pool > 0 && (r & 3) == 0 {
                return (128, ((r >> 8) % (p.n_const_pool as u64)) as u32);
            }
            return (1, p.imms[((r >> 8) % ilen) as usize]);
        }
        if (29..=33).contains(&op) {
            return (op, p.imms[(rng_next(rng) % ilen) as usize]);
        }
        if op == 28 || (34..=52).contains(&op) {
            return (op, p.shifts[(rng_next(rng) % slen) as usize] & sm);
        }
        if (61..=63).contains(&op) {
            let r = rng_next(rng);
            let (lsb, fw) = if (r & 1) == 0 {
                let s_pick = ((r >> 1) % (slen + 1)) as usize;
                let l = if s_pick == 0 { 0 } else { p.shifts[s_pick - 1] & sm };
                let max_fw = (bits - l).min(63).max(1);
                let cand_fw = match (r >> 16) % 7 {
                    0 => 1,
                    1 => 4,
                    2 => 8,
                    3 => 16,
                    4 => 24,
                    5 => 32,
                    _ => max_fw,
                };
                (l, cand_fw.min(max_fw))
            } else {
                let l = ((r >> 1) % (bits as u64)) as u32;
                let max_fw = (bits - l).min(63).max(1) as u64;
                (l, 1 + ((r >> 16) % max_fw) as u32)
            };
            return (op, (lsb & 63) | ((fw & 63) << 8));
        }
        if (84..=86).contains(&op) {
            let pick = rng_next(rng) % 3;
            let w = if pick == 1 && bits > 16 {
                16
            } else if pick == 2 && bits > 32 {
                32
            } else {
                8
            };
            return (op, w.min(bits));
        }
        (op, 0)
    }
    #[inline]
    fn make_rand(n_avail: u32, p: &GpuStokeParams, bits: u32, sm: u32, rng: &mut u64) -> GpuSuperInst {
        let plen = p.palette_len.clamp(1, 64) as u64;
        let r0 = rng_next(rng);
        let r1 = rng_next(rng);
        let op = p.palette[(r0 % plen) as usize] & 0xFF;
        let avail = n_avail.max(1) as u64;
        let mut a = ((r0 >> 16) % avail) as u32;
        let b = (r1 % avail) as u32;
        let c = ((r1 >> 16) % avail) as u32;
        if avail > 1 && ((r0 >> 40) & 7) < 3 {
            a = (avail - 1) as u32;
        }
        let (out_op, imm) = pick_imm(op, p, bits, sm, rng);
        GpuSuperInst { word0: (out_op & 0xFF) | ((a & 0xFF) << 8) | ((b & 0xFF) << 16) | ((c & 0xFF) << 24), imm }
    }
    #[inline]
    fn remap_del(r: u32, dead: u32, repl: u32) -> u32 {
        if r == dead { repl } else if r > dead { r - 1 } else { r }
    }
    #[inline]
    fn remap_swap(r: u32, r0: u32, r1: u32) -> u32 {
        if r == r0 { r1 } else if r == r1 { r0 } else { r }
    }
    #[inline]
    fn op_arity(op: u32) -> u32 {
        if op == 0 || op == 1 || op == 128 {
            0
        } else if op == 2
            || op == 15
            || op == 16
            || op == 20
            || (29..=37).contains(&op)
            || (53..=62).contains(&op)
            || op == 70
            || op == 71
            || (84..=86).contains(&op)
        {
            1
        } else if op == 7 || op == 8 || (72..=75).contains(&op) {
            3
        } else {
            2
        }
    }

    let n_seeds = seeds.len().min(params.n_seeds as usize).min(MAX_GPU_STOKE_SEEDS);
    let n_in = (vecs.n_inputs as usize).min(MAX_SUPER_GPU_INPUTS) as u32;
    if n_seeds == 0 || n_in == 0 || vecs.ty == 4 {
        return true;
    }
    let eff_max_ops = params.max_ops.min(16).min(20 - n_in);
    if eff_max_ops == 0 {
        return true;
    }
    let bits = vecs.bits.min(64);
    let sm = bits - 1;
    let mask = vecs.mask;
    let n_vecs = (vecs.n_vecs as usize).min(N_FAST_VECS);

    let mut regs = [GpuVal128::default(); 32];

    let seed_idx = (id as usize) % n_seeds;
    let island_bin = seed_idx & 7;
    let seed = &seeds[seed_idx];
    let orig_n_insts = (seed.header & 0xFF).min(eff_max_ops);
    let mut orig_out_reg = ((seed.header >> 8) & 0xFF).min(n_in + orig_n_insts);
    if orig_n_insts > 0 && orig_out_reg >= n_in + orig_n_insts {
        orig_out_reg = n_in + orig_n_insts - 1;
    } else if orig_n_insts == 0 && orig_out_reg >= n_in {
        orig_out_reg = 0;
    }
    let target_words = if params.target_max_words > 0 {
        params.target_max_words.min(eff_max_ops)
    } else {
        orig_n_insts
    };
    let number = (id * 4 + trial) as u64;
    let mut rng = params.rng_seed ^ number.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    rng = rng_next(&mut rng);

    let mut n_insts = orig_n_insts;
    let mut out_reg = orig_out_reg;
    if !fuel.pay(1 + n_insts) {
        return false;
    }
    let mut linsts = [GpuSuperInst::default(); 16];
    for k in 0..(n_insts as usize) {
        linsts[k] = seed.insts[k];
    }
    let r_steps = rng_next(&mut rng);
    let n_steps = if (r_steps & 3) < 2 { 1 } else if (r_steps & 3) == 2 { 2 } else { 3 };
    let mut changed = false;

    for _ in 0..n_steps {
        if !fuel.pay(1 + n_insts) {
            return false;
        }
        let r_mv = rng_next(&mut rng);
        let mut mv = (r_mv % 7) as u32;
        if n_insts == 0 {
            mv = 4;
        } else if mv == 4 && n_insts >= target_words && trial != 0 {
            mv = if (r_mv & 8) == 0 { 6 } else if (r_mv & 16) == 0 { 3 } else { 0 };
        }
        if mv == 0 && n_insts > 0 {
            let pos = (rng_next(&mut rng) % (n_insts as u64)) as usize;
            let plen = params.palette_len.clamp(1, 64) as u64;
            let new_op = params.palette[(rng_next(&mut rng) % plen) as usize] & 0xFF;
            let (out_op, new_imm) = pick_imm(new_op, params, bits, sm, &mut rng);
            let w0 = (linsts[pos].word0 & 0xFFFF_FF00) | (out_op & 0xFF);
            if w0 != linsts[pos].word0 || new_imm != linsts[pos].imm {
                changed = true;
            }
            linsts[pos] = GpuSuperInst { word0: w0, imm: new_imm };
        } else if mv == 1 && n_insts > 0 {
            let pos = (rng_next(&mut rng) % (n_insts as u64)) as usize;
            let ar = op_arity(linsts[pos].word0 & 0xFF);
            if ar > 0 {
                let avail = (n_in + pos as u32).max(1) as u64;
                let r = rng_next(&mut rng);
                let which = (r % (ar as u64)) as u32;
                let reg = ((r >> 8) % avail) as u32;
                let old_w0 = linsts[pos].word0;
                let mut w0 = old_w0;
                if which == 0 { w0 = (w0 & 0xFFFF_00FF) | ((reg & 0xFF) << 8); }
                else if which == 1 { w0 = (w0 & 0xFF00_FFFF) | ((reg & 0xFF) << 16); }
                else { w0 = (w0 & 0x00FF_FFFF) | ((reg & 0xFF) << 24); }
                if w0 != old_w0 {
                    changed = true;
                }
                linsts[pos].word0 = w0;
            }
        } else if mv == 2 && n_insts > 0 {
            let pos = (rng_next(&mut rng) % (n_insts as u64)) as usize;
            let op = linsts[pos].word0 & 0xFF;
            if op == 1 || op == 128 || (28..=52).contains(&op) || (61..=63).contains(&op) || (84..=86).contains(&op) {
                let (out_op, new_imm) = pick_imm(op, params, bits, sm, &mut rng);
                let nw0 = (linsts[pos].word0 & 0xFFFF_FF00) | (out_op & 0xFF);
                if nw0 != linsts[pos].word0 || new_imm != linsts[pos].imm {
                    changed = true;
                }
                linsts[pos].word0 = nw0;
                linsts[pos].imm = new_imm;
            } else {
                let avail = (n_in + pos as u32).max(1) as u64;
                let reg = (rng_next(&mut rng) % avail) as u32;
                let nw0 = (linsts[pos].word0 & 0xFFFF_00FF) | ((reg & 0xFF) << 8);
                if nw0 != linsts[pos].word0 {
                    changed = true;
                }
                linsts[pos].word0 = nw0;
            }
        } else if mv == 3 && n_insts > 1 {
            let r_del = rng_next(&mut rng);
            let pos = (r_del % (n_insts as u64)) as usize;
            let dead = n_in + pos as u32;
            let ra = (linsts[pos].word0 >> 8) & 0xFF;
            let rb = (linsts[pos].word0 >> 16) & 0xFF;
            let cand_repl = if ((r_del >> 32) & 1) == 0 { ra } else { rb };
            let repl = if cand_repl < dead { cand_repl } else if ra < dead { ra } else { 0 };
            for k in pos..(n_insts as usize - 1) {
                let ni = linsts[k + 1];
                let op_k = ni.word0 & 0xFF;
                let ak = remap_del((ni.word0 >> 8) & 0xFF, dead, repl);
                let bk = remap_del((ni.word0 >> 16) & 0xFF, dead, repl);
                let ck = remap_del((ni.word0 >> 24) & 0xFF, dead, repl);
                linsts[k] = GpuSuperInst { word0: op_k | (ak << 8) | (bk << 16) | (ck << 24), imm: ni.imm };
            }
            out_reg = remap_del(out_reg, dead, repl);
            n_insts -= 1;
            changed = true;
        } else if mv == 6 && n_insts >= 2 {
            let r_f = rng_next(&mut rng);
            let pos = (r_f % ((n_insts - 1) as u64)) as usize;
            let r_p = n_in + pos as u32;
            let r_p1 = r_p + 1;
            let w0 = linsts[pos].word0;
            let w1 = linsts[pos + 1].word0;
            let mut a0 = (w0 >> 8) & 0xFF;
            let mut b0 = (w0 >> 16) & 0xFF;
            let a1 = (w1 >> 8) & 0xFF;
            let b1 = (w1 >> 16) & 0xFF;
            if a0 >= r_p { a0 = 0; }
            if b0 >= r_p { b0 = a0; }
            let u1 = if a1 < r_p { a1 } else { a0 };
            let u2 = if b1 < r_p { b1 } else { b0 };
            let na = if ((r_f >> 16) & 1) == 0 { if a1 == r_p { a0 } else { u1 } } else { a0 };
            let nb = if ((r_f >> 17) & 1) == 0 { if b1 == r_p { a0 } else { u2 } } else { b0 };
            let nc = if ((r_f >> 18) & 1) == 0 { u1 } else { u2 };
            let plen = params.palette_len.clamp(1, 64) as u64;
            let new_op = params.palette[(rng_next(&mut rng) % plen) as usize] & 0xFF;
            let (out_op, new_imm) = pick_imm(new_op, params, bits, sm, &mut rng);
            linsts[pos] = GpuSuperInst {
                word0: (out_op & 0xFF) | ((na & 0xFF) << 8) | ((nb & 0xFF) << 16) | ((nc & 0xFF) << 24),
                imm: new_imm,
            };
            for k in (pos + 1)..(n_insts as usize - 1) {
                let ni = linsts[k + 1];
                let op_k = ni.word0 & 0xFF;
                let ak = remap_del((ni.word0 >> 8) & 0xFF, r_p1, r_p);
                let bk = remap_del((ni.word0 >> 16) & 0xFF, r_p1, r_p);
                let ck = remap_del((ni.word0 >> 24) & 0xFF, r_p1, r_p);
                linsts[k] = GpuSuperInst { word0: op_k | (ak << 8) | (bk << 16) | (ck << 24), imm: ni.imm };
            }
            out_reg = remap_del(out_reg, r_p1, r_p);
            n_insts -= 1;
            changed = true;
        } else if mv == 4 && n_insts < eff_max_ops {
            let pos = (rng_next(&mut rng) % ((n_insts + 1) as u64)) as usize;
            let ins = n_in + pos as u32;
            for k in ((pos + 1)..=(n_insts as usize)).rev() {
                let pi = linsts[k - 1];
                let op_k = pi.word0 & 0xFF;
                let mut ak = (pi.word0 >> 8) & 0xFF;
                let mut bk = (pi.word0 >> 16) & 0xFF;
                let mut ck = (pi.word0 >> 24) & 0xFF;
                if ak >= ins { ak += 1; }
                if bk >= ins { bk += 1; }
                if ck >= ins { ck += 1; }
                linsts[k] = GpuSuperInst { word0: op_k | (ak << 8) | (bk << 16) | (ck << 24), imm: pi.imm };
            }
            linsts[pos] = make_rand(ins, params, bits, sm, &mut rng);
            if out_reg >= ins { out_reg += 1; }
            n_insts += 1;
            changed = true;
        } else if n_insts > 0 {
            let sub = (rng_next(&mut rng) & 3) as u32;
            if sub < 2 {
                let pos = (rng_next(&mut rng) % (n_insts as u64)) as usize;
                let nr = make_rand(n_in + pos as u32, params, bits, sm, &mut rng);
                if nr.word0 != linsts[pos].word0 || nr.imm != linsts[pos].imm {
                    changed = true;
                }
                linsts[pos] = nr;
            } else if sub == 2 && n_insts >= 2 {
                let pos = (rng_next(&mut rng) % ((n_insts - 1) as u64)) as usize;
                let r0 = n_in + pos as u32;
                let r1 = r0 + 1;
                let w1 = linsts[pos + 1].word0;
                let a1 = (w1 >> 8) & 0xFF;
                let b1 = (w1 >> 16) & 0xFF;
                let c1 = (w1 >> 24) & 0xFF;
                if a1 != r0 && b1 != r0 && c1 != r0 {
                    linsts.swap(pos, pos + 1);
                    for k in (pos + 2)..(n_insts as usize) {
                        let wk = linsts[k].word0;
                        let op_k = wk & 0xFF;
                        let ak = remap_swap((wk >> 8) & 0xFF, r0, r1);
                        let bk = remap_swap((wk >> 16) & 0xFF, r0, r1);
                        let ck = remap_swap((wk >> 24) & 0xFF, r0, r1);
                        linsts[k].word0 = op_k | (ak << 8) | (bk << 16) | (ck << 24);
                    }
                    out_reg = remap_swap(out_reg, r0, r1);
                    changed = true;
                }
            } else {
                let total_r = n_in + n_insts;
                let r = rng_next(&mut rng);
                let new_out = if (r & 3) < 2 { total_r - 1 } else { ((r >> 8) % (total_r as u64)) as u32 };
                if new_out != out_reg {
                    changed = true;
                }
                out_reg = new_out;
            }
        }
    }
    if !changed {
        return true;
    }
    let mut cand = GpuSuperCand {
        header: (n_insts & 0xFF) | ((out_reg & 0xFF) << 8),
        pad: id * 8 + trial,
        insts: [GpuSuperInst::default(); MAX_SUPER_GPU_OPS],
    };
    cand.insts[..(n_insts as usize)].copy_from_slice(&linsts[..(n_insts as usize)]);
    let mut found = GpuStokeHit { seed_idx: seed_idx as u32, cand, ..Default::default() };
    if !score {
        hit(0, found);
        return true;
    }

    let fast_vecs = n_vecs.min(16);
    let mut bit_err = 0u32;
    let mut vec_mismatches = 0u32;
    let mut pruned = false;
    for v in 0..fast_vecs {
        if !fuel.pay(n_in + n_insts + 1) {
            return false;
        }
        for i in 0..(n_in as usize) {
            regs[i] = GpuVal128 { lo: vecs.inputs[v][i].lo & mask, hi: 0 };
        }
        for k in 0..(n_insts as usize) {
            regs[n_in as usize + k] = eval_super_one_cpu(linsts[k], &regs, vecs);
        }
        let got_lo = regs[out_reg as usize].lo & mask;
        let exp_lo = vecs.expected[v].lo & mask;
        let xor_lo = got_lo ^ exp_lo;
        if xor_lo != 0 {
            vec_mismatches += 1;
            let ham = xor_lo.count_ones();
            let d1 = got_lo.wrapping_sub(exp_lo);
            let d2 = exp_lo.wrapping_sub(got_lo);
            let diff = d1.min(d2);
            let arith = 64 - diff.leading_zeros();
            bit_err = bit_err.wrapping_add(ham * 4 + arith);
            if bit_err > params.max_keep_dist {
                pruned = true;
                break;
            }
        }
    }
    if pruned {
        return true;
    }
    let eff_words = if out_reg < n_in { 0 } else { n_insts };
    if vec_mismatches == 0 {
        if n_insts > target_words {
            return true;
        }
        if n_vecs > fast_vecs {
            for v in fast_vecs..n_vecs {
                if !fuel.pay(n_in + n_insts + 1) {
                    return false;
                }
                for i in 0..(n_in as usize) {
                    regs[i] = GpuVal128 { lo: vecs.inputs[v][i].lo & mask, hi: 0 };
                }
                for k in 0..(n_insts as usize) {
                    regs[n_in as usize + k] = eval_super_one_cpu(linsts[k], &regs, vecs);
                }
                if (regs[out_reg as usize].lo & mask) != (vecs.expected[v].lo & mask) {
                    pruned = true;
                    break;
                }
            }
            if pruned {
                return true;
            }
        }
    }
    let near = n_insts <= target_words || (trial == 0 && (id & 3) == 0);
    let tier = if vec_mismatches != 0 {
        near.then_some(2 + island_bin)
    } else if eff_words < target_words {
        Some(0)
    } else if eff_words == target_words {
        if !fuel.pay(1 + n_insts) {
            return false;
        }
        let n = n_insts as usize;
        if n_insts == orig_n_insts && out_reg == orig_out_reg && linsts[..n] == seed.insts[..n] {
            return true;
        }
        Some(1)
    } else {
        None
    };
    if let Some(tier) = tier {
        (found.bit_err, found.vec_mismatches, found.approx_words) = (bit_err, vec_mismatches, eff_words);
        hit(tier, found);
    }
    true
}

/// Waits for `ticket` without holding the evaluator meanwhile, then copies the scores into `out`.
pub fn collect_score_super_unlocked(
    gpu_ref: &SharedEvaluator,
    ticket: ScoreTicket,
    out: &mut Vec<GpuScore>,
) -> Result<(), String> {
    wait_unlocked(gpu_ref, ticket)?;
    match gpu_ref.lock() {
        Ok(mut ev) => ev.collect_score_super_into(ticket, out),
        Err(_) => Err("GPU evaluator mutex poisoned".to_string()),
    }
}

/// `cands` in parts that fit a command buffer each, handed in and collected without holding the evaluator meanwhile.
/// `false` if there is no GPU for them, or no room in its queue for a while.
fn run_unlocked(
    gpu_ref: &SharedEvaluator,
    kernel: Kernel,
    cands: &[GpuSuperCand],
    vecs: &GpuSuperVecs,
    mut read: impl FnMut(&mut Evaluator, Ticket) -> bool,
) -> bool {
    if cands.len() < GPU_MIN_BATCH {
        return false;
    }
    let mut at = 0;
    for part in bound::split(kernel, cands.iter().map(|c| bound::super_steps(c, vecs).1), MAX_THREADS) {
        let mut ticket = None;
        for _ in 0..512 {
            let Ok(mut ev) = gpu_ref.lock() else { return false };
            if !ev.has_gpu() {
                return false;
            }
            ticket = ev.submit(kernel, &cands[at..at + part.threads], vecs, part);
            drop(ev);
            if ticket.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        let Some(t) = ticket else { return false };
        if wait_unlocked(gpu_ref, t).is_err() || !gpu_ref.lock().is_ok_and(|mut ev| read(&mut ev, t)) {
            return false;
        }
        at += part.threads;
    }
    true
}

/// The scores of `cands` into `out`, from the GPU (`true`) or the CPU.
pub fn score_super_batch_unlocked(
    gpu_ref: &SharedEvaluator,
    cands: &[GpuSuperCand],
    vecs: &GpuSuperVecs,
    out: &mut Vec<GpuScore>,
) -> bool {
    out.clear();
    let gpu = run_unlocked(gpu_ref, Kernel::Score, cands, vecs, |ev, t| {
        ev.collect(t, |s| out.extend_from_slice(view(&s.out, t.n_cands))).is_ok()
    });
    if !gpu {
        out.clear();
        out.extend(score_super_batch_cpu(cands, vecs));
    }
    gpu
}

/// The fingerprints of `cands` into `out`, from the GPU (`true`) or the CPU.
pub fn fingerprint_super_batch_unlocked(
    gpu_ref: &SharedEvaluator,
    cands: &[GpuSuperCand],
    vecs: &GpuSuperVecs,
    out: &mut Vec<u128>,
) -> bool {
    out.clear();
    let gpu = run_unlocked(gpu_ref, Kernel::Print, cands, vecs, |ev, t| {
        ev.collect(t, |s| read_prints(s, t.n_cands, out)).is_ok()
    });
    if !gpu {
        out.clear();
        out.extend(fingerprint_super_batch_cpu(cands, vecs));
    }
    gpu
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
        assert_eq!(std::mem::size_of::<GpuScore>(), 8);
        assert_eq!(std::mem::align_of::<GpuScore>(), 4);
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SharedEvaluator>();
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

        // 3. Verify `score_super_batch_cpu` exact match + non-zero Hamming/arith scoring on scalar & V128!
        let scores = score_super_batch_cpu(&cands, &vecs);
        assert_eq!(scores[0], GpuScore { bit_err: 0, vec_mismatches: 0 });
        assert_eq!(scores[1], GpuScore { bit_err: 0, vec_mismatches: 0 });
        assert!(scores[2].bit_err > 0 && scores[2].vec_mismatches > 0);
        let nscores = score_super_batch_cpu(&ncands, &vvecs);
        assert_eq!(nscores[0], GpuScore { bit_err: 0, vec_mismatches: 0 });
        assert_eq!(nscores[1], GpuScore { bit_err: 0, vec_mismatches: 0 });
        assert!(nscores[2].bit_err > 0 && nscores[2].vec_mismatches > 0);
        assert!(nscores[3].bit_err > 0 && nscores[3].vec_mismatches > 0);

        // 4. Verify `score_super_batch_cpu` matches `isa::hamming_arith_distance` bit-for-bit!
        let spec_prog = crate::isa::SuperProg::new(
            crate::isa::SuperType::I64,
            3,
            vec![crate::isa::SuperInst::binary(crate::isa::SuperOp::Or, 0, 1)],
            3,
        );
        let bank = crate::isa::VecBank::generate_for(&spec_prog, 32, 0x5C0E_1234);
        let consts = [crate::isa::Val128::ZERO; crate::isa::MAX_CONST_POOL];
        let gvecs = crate::isa::pack_super_vecs(&bank, &consts, 32);
        let test_progs = [
            spec_prog.clone(),
            crate::isa::SuperProg::new(
                crate::isa::SuperType::I64,
                3,
                vec![crate::isa::SuperInst::binary(crate::isa::SuperOp::Xor, 0, 1)],
                3,
            ),
            crate::isa::SuperProg::new(
                crate::isa::SuperType::I64,
                3,
                vec![crate::isa::SuperInst::binary(crate::isa::SuperOp::Add, 0, 1)],
                3,
            ),
            crate::isa::SuperProg::new(
                crate::isa::SuperType::I64,
                3,
                vec![crate::isa::SuperInst::ternary(crate::isa::SuperOp::MAdd, 0, 1, 2)],
                3,
            ),
        ];
        let packed_test: Vec<GpuSuperCand> = test_progs
            .iter()
            .map(|p| crate::isa::pack_super_cand(p, &consts).unwrap())
            .collect();
        let cpu_scores = score_super_batch_cpu(&packed_test, &gvecs);
        for (p, sc) in test_progs.iter().zip(&cpu_scores) {
            let want = crate::isa::hamming_arith_distance(p, &bank, 32);
            assert_eq!(sc.bit_err as u64, want, "score_super_batch_cpu must match hamming_arith_distance bit-for-bit");
        }
        assert_eq!(cpu_scores[0], GpuScore { bit_err: 0, vec_mismatches: 0 });

        // 5. When Metal GPU is enabled (not `no-gpu`), verify GPU == CPU bit-for-bit on ALL THREE kernels + telemetry!
        let mut ev = Evaluator::new(true);
        if ev.has_gpu() {
            assert_eq!(ev.eval_super_batch_force_gpu(&cands, &vecs).unwrap(), hits);
            assert_eq!(ev.fingerprint_super_batch_force_gpu(&cands, &vecs).unwrap(), fps);
            assert_eq!(ev.score_super_batch_force_gpu(&cands, &vecs).unwrap(), scores);
            assert_eq!(ev.eval_super_batch_force_gpu(&ncands, &vvecs).unwrap(), nhits);
            assert_eq!(ev.fingerprint_super_batch_force_gpu(&ncands, &vvecs).unwrap(), nfps);
            assert_eq!(ev.score_super_batch_force_gpu(&ncands, &vvecs).unwrap(), nscores);
            assert_eq!(ev.score_super_batch_force_gpu(&packed_test, &gvecs).unwrap(), cpu_scores);
            let (disps, cands_eval) = ev.telemetry();
            assert_eq!(disps, 7);
            assert_eq!(cands_eval, (cands.len() * 3 + ncands.len() * 3 + packed_test.len()) as u64);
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

    #[test]
    fn wave81_double_buffered_ring_score_and_fp_parity() {
        let mut vecs = GpuSuperVecs {
            ty: 3,
            bits: 64,
            n_vecs: 16,
            n_inputs: 2,
            mask: u64::MAX,
            ..Default::default()
        };
        for v in 0..16usize {
            let a = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1357_9BDF;
            let b = (v as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0x2468_ACE0;
            vecs.inputs[v][0] = GpuVal128 { lo: a, hi: 0 };
            vecs.inputs[v][1] = GpuVal128 { lo: b, hi: 0 };
            vecs.expected[v] = GpuVal128 { lo: a.wrapping_add(b), hi: 0 };
        }
        let mut cands = Vec::with_capacity(GPU_MIN_BATCH);
        for k in 0..GPU_MIN_BATCH {
            let op = match k % 4 {
                0 => 4,  // Add (exact match!)
                1 => 5,  // Sub
                2 => 18, // Or
                _ => 19, // Xor
            };
            cands.push(mk_cand(2, &[mk_inst(op, 0, 1, 0, 0)], 2));
        }

        let cpu_scores = score_super_batch_cpu(&cands, &vecs);
        let cpu_fps = fingerprint_super_batch_cpu(&cands, &vecs);
        let shared = std::sync::Arc::new(std::sync::Mutex::new(Evaluator::new(true)));

        // Submit 2 simultaneous overlapping batches into the 4-slot ring (if GPU active) and verify bit-exact parity!
        let t0 = shared.lock().unwrap().try_submit_score_super(&cands, &vecs);
        let t1 = shared.lock().unwrap().try_submit_score_super(&cands, &vecs);
        let mut out0 = Vec::new();
        let mut out1 = Vec::new();
        if let Some(tk0) = t0 {
            collect_score_super_unlocked(&shared, tk0, &mut out0).unwrap();
            assert_eq!(out0, cpu_scores);
        }
        if let Some(tk1) = t1 {
            collect_score_super_unlocked(&shared, tk1, &mut out1).unwrap();
            assert_eq!(out1, cpu_scores);
        }

        // Verify unlocked fingerprint ring matches CPU bit-exact in both GPU and no-gpu modes!
        let mut fp_out = Vec::new();
        let _ = fingerprint_super_batch_unlocked(&shared, &cands, &vecs, &mut fp_out);
        assert_eq!(fp_out, cpu_fps);
    }

    #[test]
    fn wave84_on_gpu_stoke_mutate_score_abi_and_live_gpu_zero_hit_discovery() {
        assert_eq!(std::mem::size_of::<GpuStokeParams>(), 448);
        assert_eq!(std::mem::size_of::<GpuStokeHit>(), 216);

        // Spec: `x & !y` (`Bic(x, y)`), seeded with 2-op `[Not(y), And(x, 2)]` — on-GPU STOKE must discover 1-op `Bic(0, 1)`!
        let mut vecs = GpuSuperVecs {
            ty: 3,
            bits: 64,
            n_vecs: 16,
            n_inputs: 2,
            mask: u64::MAX,
            ..Default::default()
        };
        for v in 0..16usize {
            let a = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1357_9BDF_2468_ACE0;
            let b = (v as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xFEDC_BA98_7654_3210;
            vecs.inputs[v][0] = GpuVal128 { lo: a, hi: 0 };
            vecs.inputs[v][1] = GpuVal128 { lo: b, hi: 0 };
            vecs.expected[v] = GpuVal128 { lo: a & !b, hi: 0 };
        }
        let seed = mk_cand(2, &[mk_inst(20, 1, 0, 0, 0), mk_inst(17, 0, 2, 0, 0)], 3);
        let mut params = GpuStokeParams {
            n_seeds: 1,
            n_cands: 4096,
            max_ops: 4,
            max_keep_dist: 64,
            palette_len: 6,
            imms_len: 2,
            shifts_len: 2,
            n_const_pool: 0,
            rng_seed: 0x8400_1234,
            n_trials: GPU_STOKE_TRIALS_FAST,
            target_max_words: 2,
            ..Default::default()
        };
        params.palette[..6].copy_from_slice(&[17, 18, 19, 20, 21, 22]); // And, Or, Xor, Not, Bic, Orn
        params.imms[..2].copy_from_slice(&[0, 1]);
        params.shifts[..2].copy_from_slice(&[1, 2]);

        let cpu_hits = stoke_mutate_score_cpu(&[seed], &vecs, &params);
        assert!(
            cpu_hits.iter().any(|h| h.vec_mismatches == 0 && (h.cand.header & 0xFF) == 1),
            "CPU twin of on-GPU STOKE must discover 1-op Bic hit in Tier 0"
        );
        assert!(
            cpu_hits.iter().all(|h| h.vec_mismatches > 0 || (h.cand.header & 0xFF) <= 2),
            "Bloated (> target_max_words) zero-error clones must NEVER pollute Tier 0/1!"
        );

        let shared = std::sync::Arc::new(std::sync::Mutex::new(Evaluator::new(true)));
        let maybe_ticket = shared.lock().unwrap().try_submit_stoke_mutate_score(&[seed], &vecs, &params);
        if let Some(ticket) = maybe_ticket {
            assert_eq!(ticket.n_cands, 4096 * GPU_STOKE_TRIALS_FAST as usize);
            let mut gpu_hits = Vec::new();
            collect_stoke_mutate_unlocked(&shared, ticket, &mut gpu_hits).unwrap();
            assert!(
                gpu_hits.iter().any(|h| h.vec_mismatches == 0 && (h.cand.header & 0xFF) == 1),
                "Live Metal GPU on-device STOKE must discover 1-op Bic hit in Tier 0!"
            );
            assert!(
                gpu_hits.iter().all(|h| h.vec_mismatches > 0 || (h.cand.header & 0xFF) <= 2),
                "Live GPU must never waste Tier 0/1 slots on bloated (> target_max_words) zero-error clones!"
            );
            // Cross-check EVERY returned GPU hit against `score_super_batch_cpu` for 100% bit-exact scoring!
            let cands: Vec<GpuSuperCand> = gpu_hits.iter().map(|h| h.cand).collect();
            let ref_scores = score_super_batch_cpu(&cands, &vecs);
            for (h, s) in gpu_hits.iter().zip(ref_scores.iter()) {
                assert_eq!(h.bit_err, s.bit_err);
                assert_eq!(h.vec_mismatches, s.vec_mismatches);
            }
        }
    }

    #[test]
    fn wave87_on_gpu_stoke_64op_palette_discovers_csinc() {
        // Spec: `c != 0 ? a : (b + 1)` (`CSInc(0, 1, 2)`), seeded with 2-op `[AddImm(2, 1), CSel(0, 1, 3)]`.
        // Places `CSInc` (73) at index 40 (beyond legacy 32-op truncation!) to prove 64-op palette works on CPU & GPU.
        let mut vecs = GpuSuperVecs {
            ty: 3,
            bits: 64,
            n_vecs: 16,
            n_inputs: 3,
            mask: u64::MAX,
            ..Default::default()
        };
        for v in 0..16usize {
            let c = if (v & 1) == 0 { 0u64 } else { (v as u64) * 3 + 1 };
            let a = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1111_2222_3333_4444;
            let b = (v as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xAAAA_BBBB_CCCC_DDDD;
            vecs.inputs[v][0] = GpuVal128 { lo: c, hi: 0 };
            vecs.inputs[v][1] = GpuVal128 { lo: a, hi: 0 };
            vecs.inputs[v][2] = GpuVal128 { lo: b, hi: 0 };
            vecs.expected[v] = GpuVal128 { lo: if c != 0 { a } else { b.wrapping_add(1) }, hi: 0 };
        }
        // `AddImm` = 29, `CSel` = 72, `CSInc` = 73.
        let seed = mk_cand(3, &[mk_inst(29, 2, 0, 0, 1), mk_inst(72, 0, 1, 3, 0)], 4);
        let mut params = GpuStokeParams {
            n_seeds: 1,
            n_cands: 8192,
            max_ops: 4,
            max_keep_dist: 64,
            palette_len: 44,
            imms_len: 2,
            shifts_len: 2,
            n_const_pool: 0,
            rng_seed: 0x8700_5678,
            n_trials: GPU_STOKE_TRIALS_FAST,
            target_max_words: 2,
            ..Default::default()
        };
        for i in 0..40 {
            params.palette[i] = 4 + (i as u32 % 16);
        }
        params.palette[40] = 72; // CSel
        params.palette[41] = 73; // CSInc
        params.palette[42] = 74; // CSInv
        params.palette[43] = 75; // CSNeg
        params.imms[..2].copy_from_slice(&[0, 1]);
        params.shifts[..2].copy_from_slice(&[1, 2]);

        let cpu_hits = stoke_mutate_score_cpu(&[seed], &vecs, &params);
        assert!(
            cpu_hits.iter().any(|h| h.vec_mismatches == 0 && (h.cand.header & 0xFF) == 1 && (h.cand.insts[0].word0 & 0xFF) == 73),
            "CPU twin must discover 1-op CSInc from index >= 40 in 64-op palette"
        );

        let shared = std::sync::Arc::new(std::sync::Mutex::new(Evaluator::new(true)));
        let maybe_ticket = shared.lock().unwrap().try_submit_stoke_mutate_score(&[seed], &vecs, &params);
        if let Some(ticket) = maybe_ticket {
            let mut gpu_hits = Vec::new();
            collect_stoke_mutate_unlocked(&shared, ticket, &mut gpu_hits).unwrap();
            assert!(
                gpu_hits.iter().any(|h| h.vec_mismatches == 0 && (h.cand.header & 0xFF) == 1 && (h.cand.insts[0].word0 & 0xFF) == 73),
                "Live Metal GPU must discover 1-op CSInc from 64-op palette!"
            );
        }
    }

    #[test]
    fn wave88_on_gpu_stoke_discovers_madd_addlsl_and_ubfx() {
        // Verify smart shift-guided Ubfx (61) + MAdd (7) discovery on both CPU twin and live Metal GPU!
        // Spec: `(x >> 16) & 0xFF` (`Ubfx(x, 16, 8)`) seeded with 2-op `[LShrImm(0, 16), AndImm(1, 0xFF)]`.
        let mut vecs = GpuSuperVecs {
            ty: 3,
            bits: 64,
            n_vecs: 16,
            n_inputs: 3,
            mask: u64::MAX,
            ..Default::default()
        };
        for v in 0..16usize {
            let x = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678_9ABC_DEF0;
            let y = (v as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0x0F0F_F0F0_5555_AAAA;
            let z = (v as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 0xDEAD_BEEF_CAFE_BABE;
            vecs.inputs[v][0] = GpuVal128 { lo: x, hi: 0 };
            vecs.inputs[v][1] = GpuVal128 { lo: y, hi: 0 };
            vecs.inputs[v][2] = GpuVal128 { lo: z, hi: 0 };
            vecs.expected[v] = GpuVal128 { lo: (x >> 16) & 0xFF, hi: 0 };
        }
        let seed_ubfx = mk_cand(3, &[mk_inst(35, 0, 0, 0, 16), mk_inst(31, 3, 0, 0, 0xFF)], 4);
        let mut params = GpuStokeParams {
            n_seeds: 1,
            n_cands: 8192,
            max_ops: 4,
            max_keep_dist: 64,
            palette_len: 10,
            imms_len: 2,
            shifts_len: 2,
            n_const_pool: 0,
            rng_seed: 0x8800_1234,
            n_trials: GPU_STOKE_TRIALS_FAST,
            target_max_words: 2,
            ..Default::default()
        };
        params.palette[..10].copy_from_slice(&[4, 6, 7, 8, 31, 34, 35, 38, 61, 62]);
        params.imms[..2].copy_from_slice(&[0xFF, 1]);
        params.shifts[..2].copy_from_slice(&[16, 8]);

        let cpu_hits = stoke_mutate_score_cpu(&[seed_ubfx], &vecs, &params);
        assert!(
            cpu_hits.iter().any(|h| h.vec_mismatches == 0 && (h.cand.header & 0xFF) == 1 && (h.cand.insts[0].word0 & 0xFF) == 61),
            "CPU twin must discover 1-op Ubfx(x, 16, 8) via shift-guided bitfield imm selection!"
        );

        // Spec 2: `x * y + z` -> 1-op `MAdd(0, 1, 2)` (op 7).
        for v in 0..16usize {
            let x = vecs.inputs[v][0].lo;
            let y = vecs.inputs[v][1].lo;
            let z = vecs.inputs[v][2].lo;
            vecs.expected[v] = GpuVal128 { lo: x.wrapping_mul(y).wrapping_add(z), hi: 0 };
        }
        let seed_madd = mk_cand(3, &[mk_inst(6, 0, 1, 0, 0), mk_inst(4, 3, 2, 0, 0)], 4);
        let cpu_madd = stoke_mutate_score_cpu(&[seed_madd], &vecs, &params);
        assert!(
            cpu_madd.iter().any(|h| h.vec_mismatches == 0 && (h.cand.header & 0xFF) == 1 && (h.cand.insts[0].word0 & 0xFF) == 7),
            "CPU twin must discover 1-op MAdd(0, 1, 2) from 2-op Mul+Add!"
        );

        let shared = std::sync::Arc::new(std::sync::Mutex::new(Evaluator::new(true)));
        let maybe_ticket = shared.lock().unwrap().try_submit_stoke_mutate_score(&[seed_madd], &vecs, &params);
        if let Some(ticket) = maybe_ticket {
            assert_eq!(ticket.n_cands, 8192 * GPU_STOKE_TRIALS_FAST as usize);
            let mut gpu_hits = Vec::new();
            collect_stoke_mutate_unlocked(&shared, ticket, &mut gpu_hits).unwrap();
            assert!(
                gpu_hits.iter().any(|h| h.vec_mismatches == 0 && (h.cand.header & 0xFF) == 1 && (h.cand.insts[0].word0 & 0xFF) == 7),
                "Live Metal GPU must discover 1-op MAdd(0, 1, 2) with 4-trial dispatch!"
            );
        }
    }

    #[test]
    fn wave90_on_gpu_stoke_2stage_64vec_filter_rejects_16vec_false_positives() {
        // Construct 64 vectors where `x & !y == 0` on the first 16 vectors (so `Const(0)` is a 16-vec
        // false positive!) while vectors 16..64 have non-zero `x & !y`! The Wave 90 2-stage in-kernel
        // register filter MUST reject `Const(0)` on Stage 2 (`16..64`) and accept ONLY true 1-op `Bic(0, 1)`!
        let mut vecs = GpuSuperVecs {
            ty: 3,
            bits: 64,
            n_vecs: 64,
            n_inputs: 2,
            mask: u64::MAX,
            ..Default::default()
        };
        for v in 0..64usize {
            let (a, b) = if v < 16 {
                let x = (v as u64).wrapping_mul(0x1111_2222_3333_4444);
                (x, u64::MAX) // `a & !b == 0` on ALL first 16 vectors!
            } else {
                let x = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xDEAD_BEEF_CAFE_BABE;
                let y = (v as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0x1234_5678_9ABC_DEF0;
                (x, y)
            };
            vecs.inputs[v][0] = GpuVal128 { lo: a, hi: 0 };
            vecs.inputs[v][1] = GpuVal128 { lo: b, hi: 0 };
            vecs.expected[v] = GpuVal128 { lo: a & !b, hi: 0 };
        }
        let seed = mk_cand(2, &[mk_inst(20, 1, 0, 0, 0), mk_inst(17, 0, 2, 0, 0)], 3);
        let mut params = GpuStokeParams {
            n_seeds: 1,
            n_cands: 8192,
            max_ops: 4,
            max_keep_dist: 64,
            palette_len: 7,
            imms_len: 2,
            shifts_len: 2,
            n_const_pool: 0,
            rng_seed: 0x9000_BEEF,
            n_trials: GPU_STOKE_TRIALS_FAST,
            target_max_words: 2,
            ..Default::default()
        };
        params.palette[..7].copy_from_slice(&[1, 17, 18, 19, 20, 21, 22]); // Const, And, Or, Xor, Not, Bic, Orn
        params.imms[..2].copy_from_slice(&[0, 1]);
        params.shifts[..2].copy_from_slice(&[1, 2]);

        let check_hits = |hits: &[GpuStokeHit], tag: &str| {
            let zero_hits: Vec<_> = hits.iter().filter(|h| h.vec_mismatches == 0).collect();
            assert!(
                zero_hits.iter().any(|h| (h.cand.header & 0xFF) == 1 && (h.cand.insts[0].word0 & 0xFF) == 21),
                "{tag}: must discover true 1-op Bic(0, 1) across 64 vectors"
            );
            let zero_cands: Vec<GpuSuperCand> = zero_hits.iter().map(|h| h.cand).collect();
            let full_scores = score_super_batch_cpu(&zero_cands, &vecs);
            assert!(
                full_scores.iter().all(|s| s.vec_mismatches == 0),
                "{tag}: Stage-2 64-vec register filter must reject ALL 16-vec false positives!"
            );
        };

        let cpu_hits = stoke_mutate_score_cpu(&[seed], &vecs, &params);
        check_hits(&cpu_hits, "CPU twin");

        let shared = std::sync::Arc::new(std::sync::Mutex::new(Evaluator::new(true)));
        let maybe_ticket = shared.lock().unwrap().try_submit_stoke_mutate_score(&[seed], &vecs, &params);
        if let Some(ticket) = maybe_ticket {
            let mut gpu_hits = Vec::new();
            collect_stoke_mutate_unlocked(&shared, ticket, &mut gpu_hits).unwrap();
            check_hits(&gpu_hits, "Live Metal GPU");
        }
    }

    #[test]
    fn wave95_on_gpu_stoke_live_ops_promotes_rewire_dce_wins_to_tier0_and_skips_clones() {
        // 4-op seed computing `((x + y) - y) ^ 0 + 0` == `x` (`0` live ops via output retarget or rewire!).
        // Verifies: (1) `live_ops < target_words` promotes straight to Tier 0 (`approx_words < 4`) even when
        // raw `n_insts == 4`, and (2) ZERO identical seed clones pollute Tier 1!
        let mut vecs = GpuSuperVecs {
            ty: 3,
            bits: 64,
            n_vecs: 64,
            n_inputs: 2,
            mask: u64::MAX,
            ..Default::default()
        };
        for v in 0..64usize {
            let a = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_F0F0_0F0F;
            let b = (v as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0x1357_9BDF_2468_ACE0;
            vecs.inputs[v][0] = GpuVal128 { lo: a, hi: 0 };
            vecs.inputs[v][1] = GpuVal128 { lo: b, hi: 0 };
            vecs.expected[v] = GpuVal128 { lo: a, hi: 0 };
        }
        // r2 = Add(0, 1), r3 = Sub(2, 1), r4 = XorImm(3, 0), r5 = AddImm(4, 0), out = 5
        let seed = mk_cand(
            4,
            &[
                mk_inst(4, 0, 1, 0, 0),
                mk_inst(5, 2, 1, 0, 0),
                mk_inst(33, 3, 0, 0, 0),
                mk_inst(29, 4, 0, 0, 0),
            ],
            5,
        );
        let mut params = GpuStokeParams {
            n_seeds: 1,
            n_cands: 8192,
            max_ops: 6,
            max_keep_dist: 64,
            palette_len: 5,
            imms_len: 2,
            shifts_len: 2,
            n_const_pool: 0,
            rng_seed: 0x9500_CAFE,
            n_trials: GPU_STOKE_TRIALS_FAST,
            target_max_words: 4,
            ..Default::default()
        };
        params.palette[..5].copy_from_slice(&[2, 4, 5, 29, 33]);
        params.imms[..2].copy_from_slice(&[0, 1]);
        params.shifts[..2].copy_from_slice(&[1, 2]);

        let check_hits = |hits: &[GpuStokeHit], tag: &str| {
            let zero_hits: Vec<_> = hits.iter().filter(|h| h.vec_mismatches == 0).collect();
            assert!(
                zero_hits.iter().any(|h| h.approx_words == 0),
                "{tag}: must promote 0-op retarget win into Tier 0 (approx_words == 0)"
            );
            assert!(
                zero_hits.iter().any(|h| h.approx_words < 4 && (h.cand.header & 0xFF) < 4),
                "{tag}: mv==6 correlated 2-op fusion / delete must discover strictly shorter < 4-op wins in Tier 0"
            );
            for h in &zero_hits {
                let same_hdr = h.cand.header == seed.header;
                let same_ops = same_hdr && h.cand.insts[..4] == seed.insts[..4];
                assert!(!same_ops, "{tag}: identical seed clones must NEVER enter Tier 1!");
            }
        };

        let cpu_hits = stoke_mutate_score_cpu(&[seed], &vecs, &params);
        check_hits(&cpu_hits, "CPU twin");

        let shared = std::sync::Arc::new(std::sync::Mutex::new(Evaluator::new(true)));
        let maybe_ticket = shared.lock().unwrap().try_submit_stoke_mutate_score(&[seed], &vecs, &params);
        if let Some(ticket) = maybe_ticket {
            let mut gpu_hits = Vec::new();
            collect_stoke_mutate_unlocked(&shared, ticket, &mut gpu_hits).unwrap();
            check_hits(&gpu_hits, "Live Metal GPU");
        }
    }
}
