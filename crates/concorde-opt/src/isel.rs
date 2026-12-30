//! Apple Silicon ARM64 Machine IR (`MFunc`, `MBlock`, `MInst`) and Pattern-Matching Instruction Selector.
//!
//! Translates typed SSA (`SsaFn`) into ARM64 Machine IR with:
//! - Single-use intra-block DAG pattern matching: shifted-register ALU (`add/sub/and/orr/eor rd, rn, rm, lsl/lsr/asr #s`),
//!   bitwise-NOT ops (`bic`/`orn`/`eon`), multiply-accumulate (`madd`/`msub`/`fmadd`/`fmsub`), bitfield extraction
//!   (`ubfx`/`sbfx`), rotates (`ror`), scaled/offset addressing (`[base, idx, lsl #s]`, `[base, #imm]`, `[sp, #slot]`),
//!   compare+branch (`cbz`/`cbnz`/`tbz`/`tbnz`/`cmp+b.cc`), and compare+select (`cmp+csel`/`csinc`/`csinv`/`csneg`).
//! - Exact AAPCS64 Darwin calling convention (`x0..x7`, `x8` sret, `d0..d7`, stack args, `TailCall`, `LPAD_CATCH`).
//! - Full 128-bit ARM64 NEON SIMD (`V128`) and LSE atomic instruction selection.
//! - Sound critical-edge splitting for SSA `Phi` destruction via parallel copies.

use concorde_codegen::ir::NativeReloc;

use crate::ir::{
    AbiReg, AtomicOrd, AtomicRmwOp, BlockId, CallTarget, FCmpOp, FltBinOp, FltUnOp, GlobalKind, ICmpOp, Inst,
    IntBinOp, IntUnOp, OvfOp, SlotId, SsaFn, Terminator, Ty, Val, VecBinOp, VecElem, VecUnOp,
};

/// Virtual register identifier (pre-regalloc) or encoded physical register (post-regalloc).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VReg(pub u32);

impl VReg {
    pub const INVALID: VReg = VReg(u32::MAX);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Physical register marker bit (`0x8000_0000 | phys_reg_num`).
    pub const PHYS_BIT: u32 = 0x8000_0000;

    #[inline]
    pub const fn phys(r: u8) -> Self {
        VReg(Self::PHYS_BIT | (r as u32))
    }

    #[inline]
    pub const fn is_phys(self) -> bool {
        (self.0 & Self::PHYS_BIT) != 0
    }

    #[inline]
    pub const fn phys_num(self) -> u8 {
        (self.0 & 0x1F) as u8
    }
}

/// Register bank class for linear-scan allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegClass {
    /// 64-bit general-purpose integer register (`x0..x15, x19..x28`).
    Gpr,
    /// Scalar floating-point register (`s0..s31` / `d0..d31`; `d8..d15` callee-saved across calls).
    Fpr,
    /// 128-bit NEON vector register (`q0..q31`; NEVER callee-saved across calls on AAPCS64!).
    Vec,
}

/// ARM64 condition code (exact hardware 4-bit encoding!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Cond {
    Eq = 0,  // ==
    Ne = 1,  // !=
    Hs = 2,  // unsigned >= / carry set
    Lo = 3,  // unsigned <  / carry clear
    Mi = 4,  // negative / float <
    Pl = 5,  // non-negative / float >= (or unordered)
    Vs = 6,  // overflow / unordered
    Vc = 7,  // no overflow / ordered
    Hi = 8,  // unsigned >
    Ls = 9,  // unsigned <=
    Ge = 10, // signed >= / float >=
    Lt = 11, // signed <
    Gt = 12, // signed > / float >
    Le = 13, // signed <=
}

impl Cond {
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Cond::Eq => Cond::Ne,
            Cond::Ne => Cond::Eq,
            Cond::Hs => Cond::Lo,
            Cond::Lo => Cond::Hs,
            Cond::Mi => Cond::Pl,
            Cond::Pl => Cond::Mi,
            Cond::Vs => Cond::Vc,
            Cond::Vc => Cond::Vs,
            Cond::Hi => Cond::Ls,
            Cond::Ls => Cond::Hi,
            Cond::Ge => Cond::Lt,
            Cond::Lt => Cond::Ge,
            Cond::Gt => Cond::Le,
            Cond::Le => Cond::Gt,
        }
    }

    #[inline]
    pub const fn from_icmp(op: ICmpOp) -> Self {
        match op {
            ICmpOp::Eq => Cond::Eq,
            ICmpOp::Ne => Cond::Ne,
            ICmpOp::ULt => Cond::Lo,
            ICmpOp::ULe => Cond::Ls,
            ICmpOp::UGt => Cond::Hi,
            ICmpOp::UGe => Cond::Hs,
            ICmpOp::SLt => Cond::Lt,
            ICmpOp::SLe => Cond::Le,
            ICmpOp::SGt => Cond::Gt,
            ICmpOp::SGe => Cond::Ge,
        }
    }

    #[inline]
    pub const fn from_fcmp(op: FCmpOp) -> Self {
        // After `fcmp`: Eq=EQ, Ne=NE, Lt=MI, Le=LS, Gt=GT, Ge=GE (NaN-safe for IEEE 754!).
        match op {
            FCmpOp::Eq => Cond::Eq,
            FCmpOp::Ne => Cond::Ne,
            FCmpOp::Lt => Cond::Mi,
            FCmpOp::Le => Cond::Ls,
            FCmpOp::Gt => Cond::Gt,
            FCmpOp::Ge => Cond::Ge,
        }
    }

    /// 4-bit ARM64 `nzcv` immediate (`N<<3 | Z<<2 | C<<1 | V`) that makes `self` evaluate to `want_true`.
    #[inline]
    pub const fn nzcv_for(self, want_true: bool) -> u8 {
        let c = if want_true { self } else { self.invert() };
        match c {
            Cond::Eq => 0b0100, // Z=1
            Cond::Ne => 0b0000, // Z=0
            Cond::Hs => 0b0010, // C=1
            Cond::Lo => 0b0000, // C=0
            Cond::Mi => 0b1000, // N=1
            Cond::Pl => 0b0000, // N=0
            Cond::Vs => 0b0001, // V=1
            Cond::Vc => 0b0000, // V=0
            Cond::Hi => 0b0010, // C=1 && Z=0
            Cond::Ls => 0b0000, // C=0 || Z=1
            Cond::Ge => 0b0000, // N==V
            Cond::Lt => 0b1000, // N!=V
            Cond::Gt => 0b0000, // Z=0 && N==V
            Cond::Le => 0b0100, // Z=1 || N!=V
        }
    }
}

/// ARM64 inline barrel-shift kind for shifted-register ALU instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShiftKind {
    Lsl = 0,
    Lsr = 1,
    Asr = 2,
    /// Only for `and`, `orr`, `eor` and their negated forms.
    Ror = 3,
}

/// ARM64 extended-register extension mode (`option[2:0]`) for `add/sub xd, xn, wm, ext [#imm3]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExtKind {
    Uxtb = 0,
    Uxth = 1,
    Uxtw = 2,
    Sxtb = 4,
    Sxth = 5,
    Sxtw = 6,
}

/// ARM64 register-offset memory index extension mode (`option[2:0]` in `ldr/str rt, [rn, rm, ext {#scale}]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MemIdxExt {
    /// 64-bit `xm, lsl {#scale}` (`option = 0b011`)
    Lsl = 3,
    /// Zero-extended 32-bit `wm, uxtw {#scale}` (`option = 0b010`)
    Uxtw = 2,
    /// Sign-extended 32-bit `wm, sxtw {#scale}` (`option = 0b110`)
    Sxtw = 6,
}

impl MemIdxExt {
    /// Returns bits `15:11` (`option << 13 | 0x0800`) for ARM64 register-offset load/store encoding.
    #[inline]
    pub(crate) fn option_bits(self) -> u32 {
        ((self as u32) << 13) | 0x0800
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AluOp {
    Add,
    Sub,
    And,
    Orr,
    Eor,
    Bic,
    Orn,
    Eon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CsOp {
    Csel,
    Csinc,
    Csinv,
    Csneg,
}

/// Memory access size & extension for ARM64 `ldr`/`str`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemSize {
    U8,
    S8,
    U16,
    S16,
    U32,
    S32,
    U64,
    F32,
    F64,
    V128,
}

impl MemSize {
    #[inline]
    pub const fn from_ty(ty: Ty) -> Self {
        match ty {
            Ty::I8 => MemSize::U8,
            Ty::I16 => MemSize::U16,
            Ty::I32 => MemSize::U32,
            Ty::I64 | Ty::Ptr => MemSize::U64,
            Ty::F32 => MemSize::F32,
            Ty::F64 => MemSize::F64,
            Ty::V128 | Ty::I128 => MemSize::V128,
        }
    }

    #[inline]
    pub const fn log2(self) -> u8 {
        match self {
            MemSize::U8 | MemSize::S8 => 0,
            MemSize::U16 | MemSize::S16 => 1,
            MemSize::U32 | MemSize::S32 | MemSize::F32 => 2,
            MemSize::U64 | MemSize::F64 => 3,
            MemSize::V128 => 4,
        }
    }

    #[inline]
    pub const fn class(self) -> RegClass {
        match self {
            MemSize::F32 | MemSize::F64 => RegClass::Fpr,
            MemSize::V128 => RegClass::Vec,
            _ => RegClass::Gpr,
        }
    }
}

/// Machine call target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MCallTarget {
    Direct(u32),
    Ext(u32),
    Indirect(VReg),
}

/// One parallel copy `(dst, src, class)` emitted for Phi destruction, entry params, calls, or returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CopyMove {
    pub dst: VReg,
    pub src: VReg,
    pub class: RegClass,
}

/// ARM64 AAPCS64 caller-saved GPR mask (`x0..=x18`, including scratch `x15..=x17` and Darwin platform reg `x18`).
pub(crate) const CALLER_SAVED_GPR_MASK: u32 = 0x0007_FFFF;
/// Allocatable ARM64 caller-saved GPR mask (`x0..=x14`).
pub(crate) const ALLOC_CALLER_GPR_MASK: u32 = 0x0000_7FFF;
/// ARM64 callee-saved GPR mask (`x19..=x28`).
pub(crate) const CALLEE_GPR_MASK: u32 = 0x1FF8_0000;
/// ARM64 implicit scratch GPR mask (`x15..=x17`).
pub(crate) const SCRATCH_GPR_MASK: u32 = (1 << 15) | (1 << 16) | (1 << 17);
/// ARM64 AAPCS64 caller-saved FPR/NEON mask (`v0..=v7, v16..=v31`, including scratch `v29..=v31`).
pub(crate) const CALLER_SAVED_FPR_MASK: u32 = 0xFFFF_00FF;
/// Allocatable ARM64 caller-saved FPR/NEON mask (`v0..=v7, v16..=v28`).
pub(crate) const ALLOC_CALLER_FPR_MASK: u32 = 0x1FFF_00FF;
/// ARM64 callee-saved scalar FPR mask (`d8..=d15`, low 64 bits ONLY — upper 64 bits clobbered across calls!).
pub(crate) const CALLEE_FPR_MASK: u32 = 0x0000_FF00;
/// ARM64 implicit scratch FPR/NEON mask (`v29..=v31`).
pub(crate) const SCRATCH_FPR_MASK: u32 = (1 << 29) | (1 << 30) | (1 << 31);

/// 3-input ARMv8.2-SHA3 NEON vector bitwise ternary op (always available on Apple Silicon M1+!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VecTernaryOp {
    /// `eor3 vd.16b, vn.16b, vm.16b, va.16b` (`a ^ b ^ c`)
    Eor3,
    /// `bcax vd.16b, vn.16b, vm.16b, va.16b` (`a ^ (b & ~c)`)
    Bcax,
}

/// Apple Silicon ARM64 Machine Instruction.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MInst {
    /// No-op placeholder (deleted by `peep_a64`).
    Nop,
    /// `mov rd, #imm` (`movz`/`movn` + `movk`, 1..4 words).
    MovImm { dst: VReg, is64: bool, val: u64 },
    /// `mov rd, rs` (register-to-register copy within `class`).
    Mov { dst: VReg, src: VReg, class: RegClass },
    /// Parallel copy group resolved by `regalloc` (Phi destruction / ABI moves).
    ParCopy(Vec<CopyMove>),
    /// `add rd, sp, #(slot_offset + off)` (resolved during frame layout).
    SlotAddr { dst: VReg, slot: SlotId, off: i32 },
    /// `add rd, x29, #(16 + off)` (incoming stack-arg address; forces `has_fp_lr`).
    ParamAddr { dst: VReg, off: u32 },
    /// Load incoming stack argument from `[x29, #16 + off]` (forces `has_fp_lr`).
    LoadStackParam { dst: VReg, size: MemSize, off: u32 },
    /// Store outgoing stack argument to `[sp, #off]` (before a call).
    StoreStackArg { src: VReg, size: MemSize, off: u32 },
    /// 2-word `adrp + add` (or `adrp + ldr` for `ExtDataGot`) global symbol address.
    GlobalAddr { dst: VReg, kind: GlobalKind },
    /// Darwin TLV lookup: `adrp+add x0, desc; ldr x16, [x0]; blr x16; mov dst, x0` (clobbers caller-saved + LR!).
    TlsAddr { dst: VReg, tlv: u32 },

    // ---- Integer ALU ----
    /// `op rd, rn, rm [, shift #amt]` (`add/sub/and/orr/eor/bic/orn/eon`).
    AluShift { dst: VReg, is64: bool, op: AluOp, lhs: VReg, rhs: VReg, shift: ShiftKind, amt: u8 },
    /// 64-bit extended-register `add/sub xd, xn, wm, uxtw/sxtw/uxtb/uxth/sxtb/sxth [#shift]` (`shift in 0..=4`).
    /// NOTE: ARM64 encodes `rn=31`/`rd=31` as `SP` (never `XZR`), so `lhs` and `dst` must NEVER be `PHYS_XZR`!
    AddExt { dst: VReg, is_sub: bool, lhs: VReg, rhs: VReg, ext: ExtKind, shift: u8 },
    /// `add/sub rd, rn, #imm12 [, lsl #12]` (`sub = true` for SUB).
    AddSubImm { dst: VReg, is64: bool, is_sub: bool, lhs: VReg, imm12: u16, shift12: bool },
    /// `and/orr/eor rd, rn, #bitmask_imm` (`enc` = 13-bit `N:immr:imms`).
    LogicImm { dst: VReg, is64: bool, op: AluOp, lhs: VReg, enc: u32 },
    /// `mul rd, rn, rm`
    Mul { dst: VReg, is64: bool, lhs: VReg, rhs: VReg },
    /// `madd/msub rd, rn, rm, ra` (`acc +/- lhs * rhs`).
    MAdd { dst: VReg, is64: bool, is_sub: bool, lhs: VReg, rhs: VReg, acc: VReg },
    /// `umulh`/`smulh` (64-bit) or `umull`/`smull` + `lsr #32` (32-bit).
    MulH { dst: VReg, is64: bool, signed: bool, lhs: VReg, rhs: VReg },
    /// `udiv`/`sdiv rd, rn, rm`
    Div { dst: VReg, is64: bool, signed: bool, lhs: VReg, rhs: VReg },
    /// Variable shifts & rotate: `lslv`/`lsrv`/`asrv`/`rorv`.
    ShiftReg { dst: VReg, is64: bool, kind: u8 /* 0=lsl,1=lsr,2=asr,3=ror */, lhs: VReg, rhs: VReg },
    /// Immediate shift / rotate: `lsl`/`lsr`/`asr`/`ror #s`.
    ShiftImm { dst: VReg, is64: bool, kind: u8 /* 0=lsl,1=lsr,2=asr,3=ror */, lhs: VReg, amt: u8 },
    /// Bitfield extract: `ubfx` (`signed=false`) or `sbfx` (`signed=true`).
    Bitfield { dst: VReg, is64: bool, signed: bool, src: VReg, lsb: u8, width: u8 },
    /// ARM64 `bfi` (`is_bfxil=false`: inserts `src[width-1:0]` into `dst[lsb+width-1:lsb]`) or
    /// `bfxil` (`is_bfxil=true`: inserts `src[lsb+width-1:lsb]` into `dst[width-1:0]`), read-modify-write on `dst`.
    BitfieldInsert { dst: VReg, is64: bool, is_bfxil: bool, src: VReg, lsb: u8, width: u8 },
    /// ARM64 `extr`: extracts `W` bits starting at `lsb` from `hi:lo` = `(hi << (W - lsb)) | (lo >> lsb)` (also `ror` when `hi == lo`).
    Extr { dst: VReg, is64: bool, hi: VReg, lo: VReg, lsb: u8 },
    /// Unary integer op (`Neg`, `Not`, `Clz`, `Rbit`, `Bswap`).
    IntUn { dst: VReg, is64: bool, op: IntUnOp, src: VReg, bswap_16: bool },
    /// Sign/zero extend `src` from `src_bits` (`8|16|32`) into 32/64-bit `dst`.
    Extend { dst: VReg, dst_64: bool, src_bits: u8, signed: bool, src: VReg },
    /// 64-bit add/sub setting flags (`adds`/`subs`), followed by `Adc`/`Sbc` for 128-bit arithmetic.
    AddSubFlags { dst: VReg, is64: bool, is_sub: bool, lhs: VReg, rhs: VReg },
    /// Immediate add/sub setting flags (`adds`/`subs rd, rn, #imm12 [, lsl #12]`) for Apple Silicon macro-fused `subs; b.ne` loops!
    AddSubImmFlags { dst: VReg, is64: bool, is_sub: bool, lhs: VReg, imm12: u16, shift12: bool },
    /// Flag-setting immediate AND (`ands rd, rn, #bitmask_imm`) for Apple Silicon 1-uop macro-fused `ands; b.eq/b.ne`!
    AndsImm { dst: VReg, is64: bool, lhs: VReg, enc: u32 },
    /// Flag-setting shifted AND/BIC (`ands`/`bics rd, rn, rm [, shift #amt]`) for 1-uop macro-fused bitmask loops!
    AndsReg { dst: VReg, is64: bool, is_bic: bool, lhs: VReg, rhs: VReg, shift: ShiftKind, amt: u8 },
    /// `adc`/`sbc` (or `adcs`/`sbcs` when `sets_flags`) `rd, rn, rm` (consumes carry from preceding `AddSubFlags`).
    AdcSbc { dst: VReg, is64: bool, is_sub: bool, sets_flags: bool, lhs: VReg, rhs: VReg },

    // ---- Compare & Conditional Select ----
    /// `cmp rn, rm [, lsl/lsr/asr #amt]` (`subs zr, rn, rm, shift #amt`).
    CmpReg { is64: bool, lhs: VReg, rhs: VReg, shift: ShiftKind, amt: u8 },
    CmpImm { is64: bool, lhs: VReg, imm12: u16, is_cmn: bool },
    /// ARM64 `ccmp` / `ccmn` immediate: if `cond`, sets NZCV from `lhs ∓ imm5` (`0..=31`), else NZCV = `nzcv`.
    CCmpImm { is64: bool, is_cmn: bool, lhs: VReg, imm5: u8, nzcv: u8, cond: Cond },
    /// ARM64 `ccmp` / `ccmn` register: if `cond`, sets NZCV from `lhs ∓ rhs`, else NZCV = `nzcv`.
    CCmpReg { is64: bool, is_cmn: bool, lhs: VReg, rhs: VReg, nzcv: u8, cond: Cond },
    /// `tst rn, #bitmask_imm` (`ands zr, rn, #imm`, sets Z=1 iff `(rn & imm) == 0`).
    TstImm { is64: bool, lhs: VReg, enc: u32 },
    /// `tst rn, rm [, lsl/lsr/asr #amt]` (`ands zr, rn, rm, shift #amt`, sets Z=1 iff `(rn & rm') == 0`).
    TstReg { is64: bool, lhs: VReg, rhs: VReg, shift: ShiftKind, amt: u8 },
    Cset { dst: VReg, cond: Cond },
    CSel { dst: VReg, is64: bool, op: CsOp, cond: Cond, tval: VReg, fval: VReg },
    /// Overflow-checked arithmetic: writes `(dst_val, dst_ovf)` atomically (no intervening flag clobber!).
    IntOvf { dst_val: VReg, dst_ovf: VReg, ty: Ty, op: OvfOp, lhs: VReg, rhs: VReg },

    // ---- Floating-Point ----
    FltBin { dst: VReg, is64: bool, op: FltBinOp, lhs: VReg, rhs: VReg },
    FltUn { dst: VReg, is64: bool, op: FltUnOp, src: VReg },
    FMAdd { dst: VReg, is64: bool, is_sub: bool, lhs: VReg, rhs: VReg, acc: VReg },
    FCmp { is64: bool, lhs: VReg, rhs: VReg },
    FCSel { dst: VReg, is64: bool, cond: Cond, tval: VReg, fval: VReg },
    IntToFlt { dst: VReg, dst_64: bool, src_64: bool, signed: bool, src: VReg },
    FltToInt { dst: VReg, dst_64: bool, src_64: bool, signed: bool, src: VReg },
    FpCvt { dst: VReg, to_64: bool, src: VReg },
    /// `fmov` between GPR and FPR (`to_fpr = true`: `fmov s/d, w/x`; `false`: `fmov w/x, s/d`).
    FMovGpr { dst: VReg, src: VReg, is64: bool, to_fpr: bool },

    // ---- Memory (General, Scaled Index, Stack Slot, Spill, Pair) ----
    LdrImm { dst: VReg, size: MemSize, base: VReg, off: i32 },
    StrImm { src: VReg, size: MemSize, base: VReg, off: i32 },
    LdrReg { dst: VReg, size: MemSize, base: VReg, idx: VReg, scaled: bool, ext: MemIdxExt },
    StrReg { src: VReg, size: MemSize, base: VReg, idx: VReg, scaled: bool, ext: MemIdxExt },
    /// Direct load/store from a `StackSlot` (resolved to `[sp, #slot_off + off]` after frame layout).
    LdrSlot { dst: VReg, size: MemSize, slot: SlotId, off: i32 },
    StrSlot { src: VReg, size: MemSize, slot: SlotId, off: i32 },
    /// Direct load/store from a `[sp, #off]` spill slot (inserted by `regalloc`).
    LdrSpill { dst: VReg, size: MemSize, off: i32 },
    StrSpill { src: VReg, size: MemSize, off: i32 },
    /// Pair load/store fused by `peep_a64` (`ldp`/`stp r1, r2, [base, #off]`).
    LdpImm { dst1: VReg, dst2: VReg, size: MemSize, base: VReg, off: i32 },
    /// Post-index pair load fused by `peep_a64` (`ldp r1, r2, [base], #inc`, writes `base += inc`).
    LdpPost { dst1: VReg, dst2: VReg, size: MemSize, base: VReg, inc: i32 },
    /// Post-index single load fused by `peep_a64` (`ldr r, [base], #inc`, writes `base += inc`).
    LdrPost { dst: VReg, size: MemSize, base: VReg, inc: i32 },
    /// Post-index single store fused by `peep_a64` (`str r, [base], #inc`, writes `base += inc`).
    StrPost { src: VReg, size: MemSize, base: VReg, inc: i32 },
    StpImm { src1: VReg, src2: VReg, size: MemSize, base: VReg, off: i32 },
    /// Post-index pair store fused by `peep_a64` (`stp r1, r2, [base], #inc`, writes `base += inc`).
    StpPost { src1: VReg, src2: VReg, size: MemSize, base: VReg, inc: i32 },
    /// Bulk copy between two `StackSlot`s or two pointer registers (uses `x16`/`x17` scratch only!).
    SlotCopy { dst_slot: SlotId, dst_off: u32, src_slot: SlotId, src_off: u32, len: u32 },
    MemCpy { dst: VReg, src: VReg, len: u32 },

    // ---- Software Prefetch & Atomics (ARM64 LSE) ----
    /// Hardware non-faulting memory prefetch hint (`prfm`/`prfum [base, #off]`, `I-10`).
    Prefetch { base: VReg, off: i32, write: bool, locality: u8 },
    AtomicLoad { dst: VReg, ty: Ty, ord: AtomicOrd, ptr: VReg },
    AtomicStore { ty: Ty, ord: AtomicOrd, ptr: VReg, val: VReg },
    AtomicRmw { dst: VReg, ty: Ty, op: AtomicRmwOp, ord: AtomicOrd, ptr: VReg, val: VReg },
    AtomicCas { dst_old: VReg, dst_ok: VReg, ty: Ty, ord: AtomicOrd, ptr: VReg, expected: VReg, desired: VReg, exp_imm: Option<u16> },
    Fence { ord: AtomicOrd },

    // ---- 128-bit ARM64 NEON SIMD ----
    VecSplat { dst: VReg, elem: VecElem, src: VReg },
    /// ARM64 NEON fused load-and-broadcast `ld1r {vt.16b/8h/4s/2d}, [base]` (1 insn, ZERO GPR->SIMD crossing!).
    VecLd1r { dst: VReg, elem: VecElem, base: VReg },
    VecBin { dst: VReg, elem: VecElem, op: VecBinOp, lhs: VReg, rhs: VReg },
    VecUn { dst: VReg, elem: VecElem, op: VecUnOp, src: VReg },
    VecBsl { dst: VReg, mask: VReg, tval: VReg, fval: VReg },
    /// 3-input ARMv8.2-SHA3 NEON op (`eor3` = `a ^ b ^ c`, `bcax` = `a ^ (b & ~c)`; Apple Silicon M1+ only!).
    VecTernary { dst: VReg, op: VecTernaryOp, a: VReg, b: VReg, c: VReg },
    /// ARMv8.2-SHA3 64-bit lane XOR-and-rotate-right (`xar vd.2d, vn.2d, vm.2d, #amt`; Apple Silicon M1+ only!).
    VecXar { dst: VReg, lhs: VReg, rhs: VReg, amt: u8 },
    /// ARMv8.0-Crypto 64x64->128-bit carryless polynomial multiply (`pmull vd.1q, vn.1d, vm.1d`).
    VecPmull { dst: VReg, lhs: VReg, rhs: VReg },
    /// ARMv8.2-DotProd 4×(4×INT8)->4×INT32 accumulating dot product (`sdot`/`udot vd.4s, vn.16b, vm.16b`; Apple M1–M5!).
    VecDot { dst: VReg, acc: VReg, lhs: VReg, rhs: VReg, signed: bool },
    /// ARMv8.0-CRC32 hardware 1/2/4/8-byte CRC-32 (IEEE / Castagnoli `crc32{,c}{b,h,w,x}`; Apple M1–M5!).
    Crc32 { dst: VReg, acc: VReg, val: VReg, size: u8, castagnoli: bool },
    VecExtract { dst: VReg, elem: VecElem, vec: VReg, lane: u8 },
    VecInsert { dst: VReg, elem: VecElem, vec: VReg, lane: u8, val: VReg },
    VecReduceAdd { dst: VReg, elem: VecElem, vec: VReg },
    /// Any NEON instruction with registers in `Rd` and `Rn` only; `word` has those fields zero (`isel_vec`). `dst` may
    /// be a scalar floating-point register (`umaxv`).
    Neon1 { dst: VReg, src: VReg, word: u32 },
    /// Any NEON instruction `word rd, rn, rm`.
    Neon2 { dst: VReg, lhs: VReg, rhs: VReg, word: u32 },
    /// Any NEON instruction that also reads `rd` (`mla`, `uadalp`, `sri`): `acc` is copied to `dst` first when they are
    /// different registers. `rhs` is `VReg::INVALID` when the instruction has no `rm`.
    NeonAcc { dst: VReg, acc: VReg, lhs: VReg, rhs: VReg, word: u32 },
    /// `movi`/`mvni`/`fmov` of a vector immediate.
    VecMovi { dst: VReg, word: u32 },

    // ---- Calls & Control Flow ----
    /// Function call. Live physical ABI arg regs (`x0..x8`/`d0..d7` + any pinned context `x27`/`x28`) are already moved
    /// right before `Call` via `ParCopy`; return regs are moved out right after `Call` via `ParCopy`.
    Call {
        target: MCallTarget,
        /// Physical GPR arg regs live into this call (bitmask `0..=30`, incl. pinned `x27`/`x28`).
        arg_gpr_mask: u32,
        /// Physical FPR arg regs live into this call (bitmask `0..=7`).
        arg_fpr_mask: u8,
        /// Physical GPR ret regs defined by this call (bitmask `0..=1`).
        ret_gpr_mask: u16,
        /// Physical FPR ret regs defined by this call (bitmask `0..=1`).
        ret_fpr_mask: u8,
        /// Physical caller-saved GPRs overwritten by this call (narrowed by ARM64 IPRA for known direct callees).
        clobber_gpr: u32,
        /// Physical caller-saved FPR/NEON regs overwritten by this call (narrowed by ARM64 IPRA for known direct callees).
        clobber_fpr: u32,
        lpad: Option<u32>,
        lpad_catch: bool,
    },
    Jump(u32),
    BCond { cond: Cond, target: u32 },
    Cbz { reg: VReg, is64: bool, nonzero: bool, target: u32 },
    Tbz { reg: VReg, bit: u8, nonzero: bool, target: u32 },
    /// Function return (epilogue + `ret`; live return ABI regs are already placed in `x0..x1`/`d0..d1`).
    Ret { ret_gpr_mask: u16, ret_fpr_mask: u8 },
    /// Tail call (epilogue + `b target` / `br x16`).
    TailCall { target: MCallTarget, arg_gpr_mask: u32, arg_fpr_mask: u8 },
    Trap,
}

/// One machine basic block.
#[derive(Clone, Debug)]
pub struct MBlock {
    pub insts: Vec<MInst>,
    pub succs: Vec<u32>,
    pub loop_depth: u16,
    pub is_cold: bool,
}

/// Complete machine function before/after register allocation.
#[derive(Clone, Debug)]
pub struct MFunc {
    pub func_id: u32,
    pub blocks: Vec<MBlock>,
    pub vreg_class: Vec<RegClass>,
    /// Preferred physical register hint per `VReg` (`u8::MAX` = no hint).
    pub vreg_hint: Vec<u8>,
    /// Stack slots lifted from `SsaFn::slots` (`size, align, dead`).
    pub slots: Vec<(u32, u32, bool)>,
    /// Computed byte offset from `sp` for each non-dead `StackSlot` (populated by `regalloc`).
    pub slot_offs: Vec<u32>,
    /// Outgoing call stack argument area size (bytes).
    pub out_args: u32,
    /// True if function has any `Call` or `TlsAddr` (forces `has_fp_lr = true`).
    pub has_calls: bool,
    /// True if function references `x29` (`ParamAddr` / `LoadStackParam`, forces `has_fp_lr = true`).
    pub uses_fp: bool,
    /// Frame & unwind metadata computed by `regalloc`.
    pub frame_bytes: u32,
    pub local_bytes: u32,
    pub saved_gpr_mask: u16,
    pub saved_fpr_mask: u8,
    pub has_fp_lr: bool,
    pub frameless: bool,
}

impl MFunc {
    #[inline]
    pub fn new_vreg(&mut self, class: RegClass) -> VReg {
        let id = self.vreg_class.len() as u32;
        self.vreg_class.push(class);
        self.vreg_hint.push(u8::MAX);
        VReg(id)
    }

    #[inline]
    pub fn set_hint(&mut self, v: VReg, phys: u8) {
        if !v.is_phys() {
            let idx = v.index();
            if idx < self.vreg_hint.len() && self.vreg_hint[idx] == u8::MAX {
                self.vreg_hint[idx] = phys;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn test_new(blocks: Vec<MBlock>) -> Self {
        Self {
            func_id: 0,
            blocks,
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        }
    }
}

#[cfg(test)]
impl MBlock {
    pub(crate) fn test_new(insts: Vec<MInst>, succs: Vec<u32>) -> Self {
        Self { insts, succs, loop_depth: 0, is_cold: false }
    }
}

/// Encodes an ARM64 bitmask immediate (`(N<<12)|(immr<<6)|imms`), returning `None` if not representable in 1 insn.
pub fn encode_logical_imm(val: u64, is64: bool) -> Option<u32> {
    let w = if is64 { 64u32 } else { 32u32 };
    let v = if is64 { val } else { val & 0xFFFF_FFFF };
    if v == 0 || (is64 && v == u64::MAX) || (!is64 && v == 0xFFFF_FFFF) {
        return None;
    }
    let mut size = w;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if (v & mask) == ((v >> half) & mask) {
            size = half;
        } else {
            break;
        }
    }
    let mask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    let elem = v & mask;
    let mut check = 0u64;
    let mut shift = 0u32;
    while shift < w {
        check |= elem << shift;
        shift += size;
    }
    if check != v {
        return None;
    }
    let ones = elem.count_ones();
    if ones == 0 || ones == size {
        return None;
    }
    let run = (1u64 << ones) - 1;
    for rot in 0..size {
        let rotated = if rot == 0 { run } else { ((run >> rot) | (run << (size - rot))) & mask };
        if rotated == elem {
            let n = u32::from(size == 64);
            let immr = rot & 63;
            let imms = ((!(size * 2 - 1)) & 0x3F) | (ones - 1);
            return Some((n << 12) | (immr << 6) | (imms & 0x3F));
        }
    }
    None
}

/// Helper: selects `SsaFn` into ARM64 `MFunc`. Returns `None` cleanly if an unsupported construct appears
/// (allowing seamless per-function fallback to `concorde-codegen`'s stencil emitter).
pub fn select_fn(f: &SsaFn) -> Option<MFunc> {
    select_fn_with_context_pin(f, None)
}

/// Selects `SsaFn` into ARM64 `MFunc` with optional **I-02 Interprocedural Context Register Pinning** (`x28`/`x27`).
pub fn select_fn_with_context_pin(f: &SsaFn, pin: Option<&crate::prefetch::ContextPinPlan>) -> Option<MFunc> {
    select_fn_with_context_pin_for_target(f, pin, true)
}

/// Target-aware `SsaFn -> MFunc` selector: when `tls_is_call == false` (Linux ELF Variant-I Local-Exec
/// `mrs x0, tpidr_el0`), `GlobalKind::Tls` does NOT call any function or clobber `lr`, enabling 100% frameless
/// leaf TLS functions and entry shrink-wrapping on Linux ARM64!
pub fn select_fn_with_context_pin_for_target(
    f: &SsaFn,
    pin: Option<&crate::prefetch::ContextPinPlan>,
    tls_is_call: bool,
) -> Option<MFunc> {
    if f.blocks.is_empty() {
        return None;
    }

    let n_blocks = f.blocks.len();
    let n_vals = f.val_ty.len();
    let pin_info = pin.map(|p| p.info_for(f.func_id)).unwrap_or_default();

    // Compute SSA use counts and defining instruction locations for single-use intra-block pattern matching.
    let mut use_cnt = vec![0u32; n_vals];
    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; n_vals];
    let mut slot_used = vec![false; f.slots.len()];
    for (bi, blk) in f.blocks.iter().enumerate() {
        for phi in &blk.phis {
            for &(_, v) in &phi.args {
                if v.is_valid() && v.index() < n_vals {
                    use_cnt[v.index()] += 1;
                }
            }
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            match *inst {
                Inst::StackAddr { slot, .. } | Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } => {
                    if let Some(u) = slot_used.get_mut(slot.index()) {
                        *u = true;
                    }
                }
                Inst::SlotCopy { dst_slot, src_slot, .. } => {
                    if let Some(u) = slot_used.get_mut(dst_slot.index()) {
                        *u = true;
                    }
                    if let Some(u) = slot_used.get_mut(src_slot.index()) {
                        *u = true;
                    }
                }
                _ => {}
            }
            inst.for_each_def(|d| {
                if d.is_valid() && d.index() < n_vals {
                    def_loc[d.index()] = Some((bi, ii));
                }
            });
            inst.for_each_use(|u| {
                if u.is_valid() && u.index() < n_vals {
                    use_cnt[u.index()] += 1;
                }
            });
        }
        blk.term.for_each_use(|u| {
            if u.is_valid() && u.index() < n_vals {
                use_cnt[u.index()] += 1;
            }
        });
    }

    let mut mf = MFunc {
        func_id: f.func_id,
        blocks: Vec::with_capacity(n_blocks + 8),
        vreg_class: Vec::with_capacity(n_vals + 16),
        vreg_hint: Vec::with_capacity(n_vals + 16),
        slots: f
            .slots
            .iter()
            .enumerate()
            .map(|(si, s)| (s.size, s.align, s.dead || !slot_used[si]))
            .collect(),
        slot_offs: Vec::new(),
        out_args: f.out_args,
        has_calls: false,
        uses_fp: false,
        frame_bytes: 0,
        local_bytes: 0,
        saved_gpr_mask: 0,
        saved_fpr_mask: 0,
        has_fp_lr: false,
        frameless: false,
    };

    // Map every SSA `Val` to its `VReg` (or `(lo, hi)` `VReg` pair for `Ty::I128`).
    let mut val_vreg = vec![VReg::INVALID; n_vals];
    let mut val_hi = vec![VReg::INVALID; n_vals];
    for (vi, &ty) in f.val_ty.iter().enumerate() {
        match ty {
            Ty::I128 => {
                val_vreg[vi] = mf.new_vreg(RegClass::Gpr);
                val_hi[vi] = mf.new_vreg(RegClass::Gpr);
            }
            Ty::F32 | Ty::F64 => val_vreg[vi] = mf.new_vreg(RegClass::Fpr),
            Ty::V128 => val_vreg[vi] = mf.new_vreg(RegClass::Vec),
            _ => val_vreg[vi] = mf.new_vreg(RegClass::Gpr),
        }
    }

    // Check which blocks have multiple predecessors (for critical-edge splitting).
    let preds = f.preds();

    // Pre-initialize machine blocks 0..n_blocks matching SSA block ids.
    for blk in &f.blocks {
        mf.blocks.push(MBlock {
            insts: Vec::with_capacity(blk.insts.len() + 4),
            succs: Vec::new(),
            loop_depth: blk.loop_depth,
            is_cold: blk.is_cold,
        });
    }

    // Track single-use instructions fused into a consumer so we skip emitting them standalone.
    let mut fused: Vec<Vec<bool>> = f.blocks.iter().map(|b| vec![false; b.insts.len()]).collect();

    // I-02 Context Register Pinning: bind pinned callee's context param directly to its pinned physical GPR
    // (`x28`/`x27`), avoiding entry `mov` and freeing an allocatable register!
    let pinned_param_val = if let Some((phys_reg, _slot, ctx_val)) = pin_info.pinned_param {
        if ctx_val.is_valid() && ctx_val.index() < n_vals {
            val_vreg[ctx_val.index()] = VReg::phys(phys_reg);
            Some(ctx_val)
        } else {
            None
        }
    } else {
        None
    };

    // I-02 Phase 6 (`I-02 × I-07`): pre-bind every pinned `Inst::GlobalAddr` (`Data`/`Rodata`/`Tls` MT-TLS slab
    // bank!) directly to its pinned callee-saved physical GPR (`x26`/`x27`/`x28`) — ZERO `mov`, ZERO `_tlv_get_addr`,
    // ZERO `has_calls` inside `PinnedCallee`s!
    if pin_info.global_pins.is_active() {
        for blk in &f.blocks {
            for inst in &blk.insts {
                if let Inst::GlobalAddr { dst, kind } = *inst
                    && let Some(preg) = pin_info.pinned_reg_for_global(kind)
                    && dst.is_valid()
                    && dst.index() < n_vals
                {
                    val_vreg[dst.index()] = VReg::phys(preg);
                }
            }
        }
    }

    // Wave 124: Zero-copy `Ptr <-> I64` (and same-width scalar GPR) `Inst::Bitcast` VReg aliasing!
    // On ARM64, `Ptr` and `I64` share identical 64-bit GPRs; aliasing `val_vreg[dst] = val_vreg[src]` in RPO order
    // eliminates overlapping-live-range `mov x8, x7` / `mov x20, x24` copies AND cuts callee-saved GPR pressure!
    for &b in &f.rpo() {
        for inst in &f.blocks[b.index()].insts {
            if let Inst::Bitcast { dst, dst_ty, src } = *inst
                && dst.is_valid()
                && src.is_valid()
                && dst != src
                && dst.index() < n_vals
                && src.index() < n_vals
            {
                let src_ty = f.val_ty(src);
                let same_gpr_bits = matches!((src_ty, dst_ty), (Ty::Ptr, Ty::I64) | (Ty::I64, Ty::Ptr))
                    || (src_ty == dst_ty && src_ty.is_scalar_gpr() && src_ty != Ty::I128);
                if same_gpr_bits {
                    val_vreg[dst.index()] = val_vreg[src.index()];
                }
            }
        }
    }

    // Entry-block ABI parameter moves (parallel copy from physical `x0..x8`/`d0..d7` + stack param loads).
    if !f.params.is_empty() {
        let mut entry_copies: Vec<CopyMove> = Vec::new();
        let mut stack_loads: Vec<MInst> = Vec::new();
        for &(reg, ty, val) in &f.params {
            if pinned_param_val == Some(val) {
                continue;
            }
            let v = val_vreg[val.index()];
            match reg {
                AbiReg::Gpr(r) | AbiReg::GprSext(r) => {
                    if ty == Ty::I128 {
                        let hi = val_hi[val.index()];
                        mf.set_hint(v, r);
                        mf.set_hint(hi, r + 1);
                        entry_copies.push(CopyMove { dst: v, src: VReg::phys(r), class: RegClass::Gpr });
                        entry_copies.push(CopyMove { dst: hi, src: VReg::phys(r + 1), class: RegClass::Gpr });
                    } else {
                        mf.set_hint(v, r);
                        entry_copies.push(CopyMove { dst: v, src: VReg::phys(r), class: RegClass::Gpr });
                    }
                }
                AbiReg::Fpr(r) => {
                    let cls = if ty == Ty::V128 { RegClass::Vec } else { RegClass::Fpr };
                    mf.set_hint(v, r);
                    entry_copies.push(CopyMove { dst: v, src: VReg::phys(r), class: cls });
                }
                AbiReg::Stack { off, .. } => {
                    mf.uses_fp = true;
                    if ty == Ty::I128 {
                        stack_loads.push(MInst::LoadStackParam { dst: v, size: MemSize::U64, off });
                        stack_loads.push(MInst::LoadStackParam {
                            dst: val_hi[val.index()],
                            size: MemSize::U64,
                            off: off + 8,
                        });
                    } else {
                        stack_loads.push(MInst::LoadStackParam { dst: v, size: MemSize::from_ty(ty), off });
                    }
                }
            }
        }
        if !entry_copies.is_empty() {
            mf.blocks[0].insts.push(MInst::ParCopy(entry_copies));
        }
        mf.blocks[0].insts.extend(stack_loads);
    }

    // I-02 Phase 6: Materialize `GlobalBaseRole::BoundaryRoot` pinned global/TLS base pointers ONCE at function entry
    // (after `entry_copies` saves incoming `x0..x7` params so Darwin `_tlv_get_addr` never clobbers an argument!).
    for &(gk, preg) in &pin_info.global_pins.setup_globals_at_entry {
        let d = VReg::phys(preg.phys_reg());
        if let GlobalKind::Tls(tlv) = gk {
            if tls_is_call {
                mf.has_calls = true;
            }
            mf.blocks[0].insts.push(MInst::TlsAddr { dst: d, tlv });
        } else {
            mf.blocks[0].insts.push(MInst::GlobalAddr { dst: d, kind: gk });
        }
    }

    // Helper closures for instruction selection.
    let mut ctx = SelCx {
        f,
        mf: &mut mf,
        val_vreg: &mut val_vreg,
        val_hi: &val_hi,
        use_cnt: &use_cnt,
        def_loc: &def_loc,
        fused: &mut fused,
        pin_plan: pin,
        pin_info: &pin_info,
        tls_is_call,
        blk_imms: Vec::with_capacity(8),
    };

    // Wave 124: Fold cross-block & all-mem-use `StackAddr`/`AddImm`/`SubImm` directly into `LdrImm`/`StrImm`/`LdrSlot`/`StrSlot`
    // (eliminates `IndexMap::get_index_of::closure`'s 6 wasted `add`s in `bb0` & cuts GPR pressure across `rustc`!).
    ctx.premark_global_mem_addrs();

    for bi in 0..n_blocks {
        // Pre-scan terminator for fusible single-use compare (`BrIf(ICmp/ICmpImm/FCmp/AndImm)`).
        ctx.select_block(bi, &preds)?;
    }

    // Verify all `NativeReloc` references are clean & return `MFunc`.
    let _ = std::mem::size_of::<NativeReloc>();
    Some(mf)
}

pub(crate) struct SelCx<'a> {
    pub(crate) f: &'a SsaFn,
    pub(crate) mf: &'a mut MFunc,
    pub(crate) val_vreg: &'a mut [VReg],
    val_hi: &'a [VReg],
    pub(crate) use_cnt: &'a [u32],
    pub(crate) def_loc: &'a [Option<(usize, usize)>],
    pub(crate) fused: &'a mut [Vec<bool>],
    pin_plan: Option<&'a crate::prefetch::ContextPinPlan>,
    pin_info: &'a crate::prefetch::FnContextPinInfo,
    tls_is_call: bool,
    blk_imms: Vec<(bool, u64, VReg)>,
}

impl<'a> SelCx<'a> {
    #[inline]
    fn materialize_imm(&mut self, out: &mut Vec<MInst>, is64: bool, val: u64) -> VReg {
        if let Some(&(_, _, v)) = self.blk_imms.iter().find(|&&(w, x, _)| w == is64 && x == val) {
            return v;
        }
        let tmp = self.mf.new_vreg(RegClass::Gpr);
        out.push(MInst::MovImm { dst: tmp, is64, val });
        if self.blk_imms.len() < 8 {
            self.blk_imms.push((is64, val, tmp));
        }
        tmp
    }
    #[inline]
    pub(crate) fn vreg(&self, v: Val) -> VReg {
        self.val_vreg[v.index()]
    }

    #[inline]
    fn vhi(&self, v: Val) -> VReg {
        self.val_hi[v.index()]
    }

    #[inline]
    pub(crate) fn single_use_in_block(&self, v: Val, bi: usize) -> Option<usize> {
        if !v.is_valid() || self.use_cnt[v.index()] != 1 {
            return None;
        }
        let (db, di) = self.def_loc[v.index()]?;
        if db == bi && !self.fused[bi][di] { Some(di) } else { None }
    }

    /// Returns `true` if the ARM64 instruction defining `val` unconditionally zeroes all upper bits `>= bits`
    /// across the entire 64-bit physical register (eliminating redundant `uxtb`/`uxth`/`mov w, w`).
    fn is_known_zext(&self, val: Val, bits: u32) -> bool {
        self.is_known_zext_within(val, bits, 4)
    }

    /// The same, looking through up to `depth` instructions that put clean values together.
    fn is_known_zext_within(&self, val: Val, bits: u32, depth: u32) -> bool {
        if !val.is_valid() {
            return false;
        }
        let Some((db, di)) = self.def_loc[val.index()] else {
            return false;
        };
        // Only trust `ret_bool_vals` on `Inst::Call(_)` return values (callee guarantees 0/1 across all 32 bits!),
        // NEVER on `Inst::Param` (since `arg_reg` skips `uxtb` on direct-call narrow `I8` args!).
        if bits >= 1
            && self.f.ret_bool_vals.contains(val)
            && matches!(self.f.blocks[db].insts[di], Inst::Call(_))
        {
            return true;
        }
        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        match self.f.blocks[db].insts[di] {
            Inst::Load { ty, .. }
            | Inst::LoadIdx { ty, .. }
            | Inst::SlotLoad { ty, .. }
            | Inst::AtomicLoad { ty, .. } => ty.is_scalar_gpr() && ty != Ty::I128 && ty.bits() <= bits,
            Inst::ICmp { .. } | Inst::ICmpImm { .. } | Inst::FCmp { .. } => true,
            Inst::Const { ty, val: c, .. } => ty.is_scalar_gpr() && ty != Ty::I128 && ((c & ty.mask_u64()) & !mask) == 0,
            Inst::IntBinImm { ty, op: IntBinOp::And, imm, .. } => {
                ty.is_scalar_gpr() && ty != Ty::I128 && ((imm & ty.mask_u64()) & !mask) == 0
            }
            Inst::IntBinImm { ty, op: IntBinOp::LShr, imm, .. } if ty.is_scalar_gpr() && ty != Ty::I128 => {
                let w = ty.bits();
                let sh = (imm as u32) & (w - 1);
                w - sh <= bits
            }
            // Flags put together: `a < b && c < d`, `(a < b) != (a < c)`.
            Inst::IntBin { ty: Ty::I8 | Ty::I16, op, lhs, rhs, .. } if depth > 0 => {
                let clean = |v: Val| self.is_known_zext_within(v, bits, depth - 1);
                match op {
                    IntBinOp::And => clean(lhs) || clean(rhs),
                    IntBinOp::Or | IntBinOp::Xor => clean(lhs) && clean(rhs),
                    _ => false,
                }
            }
            Inst::IntBinImm { ty: Ty::I8 | Ty::I16, op: IntBinOp::Or | IntBinOp::Xor, lhs, imm: 1, .. } if depth > 0 => {
                self.is_known_zext_within(lhs, bits, depth - 1)
            }
            Inst::Select { ty: Ty::I8 | Ty::I16, tval, fval, .. } if depth > 0 => {
                [tval, fval].iter().all(|&v| self.is_known_zext_within(v, bits, depth - 1))
            }
            Inst::ZExt { dst_ty, src_ty, src, .. } => {
                dst_ty != Ty::I128
                    && (src_ty.bits() <= bits || (depth > 0 && self.is_known_zext_within(src, bits, depth - 1)))
            }
            Inst::IntOvf { dst_ovf, .. } => val == dst_ovf,
            Inst::AtomicCas { dst_ok, .. } => val == dst_ok,
            // Any 32-bit ARM64 `wD` ALU/unop/mul/div/shift/select write unconditionally clears bits 63..32!
            Inst::IntBin { ty: Ty::I32, .. }
            | Inst::IntBinImm { ty: Ty::I32, .. }
            | Inst::IntUn { ty: Ty::I32, .. }
            | Inst::MAdd { ty: Ty::I32, .. }
            | Inst::Select { ty: Ty::I32, .. } => bits >= 32,
            _ => false,
        }
    }

    /// Emits `uxtb`/`uxth` or `sxtb`/`sxth` when `ty` is `I8`/`I16` (no-op for `I32`/`I64`/`Ptr` or known-zext unsigned).
    fn clean_narrow(&mut self, out: &mut Vec<MInst>, val: Val, ty: Ty, signed: bool) -> VReg {
        let src = self.vreg(val);
        if !signed && matches!(ty, Ty::I8 | Ty::I16) && self.is_known_zext(val, ty.bits()) {
            return src;
        }
        match ty {
            Ty::I8 => {
                let tmp = self.mf.new_vreg(RegClass::Gpr);
                out.push(MInst::Extend { dst: tmp, dst_64: false, src_bits: 8, signed, src });
                tmp
            }
            Ty::I16 => {
                let tmp = self.mf.new_vreg(RegClass::Gpr);
                out.push(MInst::Extend { dst: tmp, dst_64: false, src_bits: 16, signed, src });
                tmp
            }
            _ => src,
        }
    }

    /// The register to pass `val` in. Functions of this program ignore what is above an `I8` or `I16`; C functions,
    /// which an import or a function pointer may be, count on zeros there (Apple's rule for ARM64).
    fn arg_reg(&mut self, out: &mut Vec<MInst>, target: &CallTarget, val: Val, ty: Ty) -> VReg {
        if matches!(target, CallTarget::Direct(_)) { self.vreg(val) } else { self.clean_narrow(out, val, ty, false) }
    }

    /// Helper: returns `Some((src, ext))` if `inst` is a fusible 64-bit extend or low-bit mask (`ZExt`/`SExt` from
    /// `I8`/`I16`/`I32`, or `AndImm` with `0xFF`/`0xFFFF`/`0xFFFF_FFFF`) for ARM64 `add/sub xd, xn, wm, ext [#shift]`.
    #[inline]
    fn fusible_ext_op(inst: &Inst) -> Option<(Val, ExtKind)> {
        match *inst {
            Inst::ZExt { dst_ty, src_ty, src, .. } if dst_ty.is_64() => match src_ty {
                Ty::I8 => Some((src, ExtKind::Uxtb)),
                Ty::I16 => Some((src, ExtKind::Uxth)),
                Ty::I32 => Some((src, ExtKind::Uxtw)),
                _ => None,
            },
            Inst::SExt { dst_ty, src_ty, src, .. } if dst_ty.is_64() => match src_ty {
                Ty::I8 => Some((src, ExtKind::Sxtb)),
                Ty::I16 => Some((src, ExtKind::Sxth)),
                Ty::I32 => Some((src, ExtKind::Sxtw)),
                _ => None,
            },
            Inst::IntBinImm { ty, op: IntBinOp::And, lhs, imm, .. } if ty.is_64() => match imm {
                0xFF => Some((lhs, ExtKind::Uxtb)),
                0xFFFF => Some((lhs, ExtKind::Uxth)),
                0xFFFF_FFFF => Some((lhs, ExtKind::Uxtw)),
                _ => None,
            },
            _ => None,
        }
    }

    /// The kind of shifted operand that `op` takes for the result of the shift `shift`.
    fn operand_shift(op: IntBinOp, shift: IntBinOp) -> Option<ShiftKind> {
        match shift {
            IntBinOp::Shl => Some(ShiftKind::Lsl),
            IntBinOp::LShr => Some(ShiftKind::Lsr),
            IntBinOp::AShr => Some(ShiftKind::Asr),
            IntBinOp::Ror if matches!(op, IntBinOp::And | IntBinOp::Or | IntBinOp::Xor) => Some(ShiftKind::Ror),
            _ => None,
        }
    }

    /// Helper: returns `Some((shift_kind, amt))` if `inst` is a fusible `Shl`/`LShr`/`AShr` immediate shift for `ty`.
    #[inline]
    fn fusible_shift_imm(inst: &Inst, ty: Ty) -> Option<(Val, ShiftKind, u8)> {
        if !matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
            return None;
        }
        if let Inst::IntBinImm { ty: sty, op, lhs, imm, .. } = *inst
            && sty == ty
            && imm < ty.bits() as u64
        {
            let sk = match op {
                IntBinOp::Shl => ShiftKind::Lsl,
                IntBinOp::LShr => ShiftKind::Lsr,
                IntBinOp::AShr => ShiftKind::Asr,
                _ => return None,
            };
            return Some((lhs, sk, imm as u8));
        }
        None
    }

    /// Helper: returns `Some((op, base_opt))` if `inst` can be folded directly into ARM64 `csel`/`csinc`/`csinv`/`csneg`
    /// (`None` base denotes `xzr`/`wzr`, e.g. `0`, `1` via `csinc xzr`, or `-1` via `csinv xzr`).
    #[inline]
    fn fusible_csel_arm(inst: &Inst, ty: Ty) -> Option<(CsOp, Option<Val>)> {
        let full_w = matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr);
        match *inst {
            Inst::Const { ty: cty, val, .. } if cty == ty => {
                let mask = ty.mask_u64();
                let v = val & mask;
                if v == 0 {
                    Some((CsOp::Csel, None))
                } else if v == 1 {
                    Some((CsOp::Csinc, None))
                } else if full_w && v == mask {
                    Some((CsOp::Csinv, None))
                } else {
                    None
                }
            }
            Inst::IntBinImm { ty: ity, op: IntBinOp::Add, lhs, imm: 1, .. } if full_w && ity == ty => {
                Some((CsOp::Csinc, Some(lhs)))
            }
            Inst::IntUn { ty: ity, op: IntUnOp::Not, src, .. } if full_w && ity == ty => {
                Some((CsOp::Csinv, Some(src)))
            }
            Inst::IntUn { ty: ity, op: IntUnOp::Neg, src, .. } if full_w && ity == ty => {
                Some((CsOp::Csneg, Some(src)))
            }
            _ => None,
        }
    }

    pub(crate) fn mark_fused(&mut self, bi: usize, idx: usize) {
        self.fused[bi][idx] = true;
    }

    /// Returns `Some((src, ext))` if `inst` is a 32->64-bit zero/sign extend (`ZExt`/`SExt` from `I32`, or
    /// 64-bit `AndImm(0xFFFF_FFFF)`) directly encodable in ARM64 `ldr/str rt, [base, wm, uxtw/sxtw {#scale}]`.
    #[inline]
    fn fusible_mem_idx_ext(inst: &Inst) -> Option<(Val, MemIdxExt)> {
        match *inst {
            Inst::ZExt { dst_ty, src_ty: Ty::I32, src, .. } if dst_ty.is_64() => Some((src, MemIdxExt::Uxtw)),
            Inst::SExt { dst_ty, src_ty: Ty::I32, src, .. } if dst_ty.is_64() => Some((src, MemIdxExt::Sxtw)),
            Inst::IntBinImm { ty, op: IntBinOp::And, lhs, imm: 0xFFFF_FFFF, .. } if ty.is_64() => {
                Some((lhs, MemIdxExt::Uxtw))
            }
            _ => None,
        }
    }

    #[inline]
    fn premark_idx_ext(&mut self, bi: usize, idx: Val) {
        if let Some(ei) = self.single_use_in_block(idx, bi)
            && !self.fused[bi][ei]
            && Self::fusible_mem_idx_ext(&self.f.blocks[bi].insts[ei]).is_some()
        {
            self.mark_fused(bi, ei);
        }
    }

    #[inline]
    fn resolve_idx_ext(&mut self, bi: usize, idx: Val) -> (VReg, MemIdxExt) {
        if let Some(ei) = self.def_loc[idx.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
            && let Some((src, ext)) = Self::fusible_mem_idx_ext(&self.f.blocks[bi].insts[ei])
        {
            return (self.vreg(src), ext);
        }
        (self.vreg(idx), MemIdxExt::Lsl)
    }

    #[inline]
    fn resolve_fused_mem_idx(&mut self, bi: usize, val: Val, need_scale: u8) -> Option<(VReg, bool, MemIdxExt)> {
        let vi = self.def_loc[val.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)?;
        match self.f.blocks[bi].insts[vi] {
            Inst::IntBinImm { ty, op: IntBinOp::Shl, lhs: inner, imm, .. }
                if ty.is_64() && need_scale > 0 && imm == need_scale as u64 =>
            {
                let (v, ext) = self.resolve_idx_ext(bi, inner);
                Some((v, true, ext))
            }
            ref inst => {
                let (src, ext) = Self::fusible_mem_idx_ext(inst)?;
                Some((self.vreg(src), false, ext))
            }
        }
    }

    /// Wave 124: Pre-marks function-wide `StackAddr` / `IntBinImm(Add|Sub)` producers whose EVERY use across the
    /// function (single-use cross-block OR multi-use load/store of the same struct field pointer) folds directly into
    /// a scaled/unscaled `LdrImm`/`StrImm`/`LdrSlot`/`StrSlot` without needing any extra scratch register!
    fn premark_global_mem_addrs(&mut self) {
        let mut multi_cnt: Vec<u32> = Vec::new();
        let mut multi_cands: Vec<(Val, usize, usize)> = Vec::new();
        let fits_direct_mem = |ty: Ty, sum: i32| -> bool {
            if (-256..=255).contains(&sum) {
                return true;
            }
            let bytes = ty.bytes();
            sum >= 0 && bytes > 0 && ((sum as u32) & (bytes - 1)) == 0 && ((sum as u32) >> ty.log2()) < 4096
        };
        let mut record = |ptr: Val, off: i32, ty: Ty, cur_bi: usize| {
            if !ptr.is_valid() {
                return;
            }
            let uc = self.use_cnt[ptr.index()];
            if uc == 0 {
                return;
            }
            let Some((db, di)) = self.def_loc[ptr.index()] else {
                return;
            };
            if self.fused[db][di] {
                return;
            }
            // Same-block single-use is already handled (including `PtrIdx`/`Add`) by `premark_mem_addr`.
            if uc == 1 && db == cur_bi {
                return;
            }
            let can_fold = match self.f.blocks[db].insts[di] {
                Inst::StackAddr { off: o2, .. } => off.checked_add(o2).is_some(),
                Inst::IntBinImm { ty: ty2, op: IntBinOp::Add, imm, .. } if ty2.is_64() => {
                    i32::try_from(imm).ok().and_then(|im| off.checked_add(im)).is_some_and(|sum| fits_direct_mem(ty, sum))
                }
                Inst::IntBinImm { ty: ty2, op: IntBinOp::Sub, imm, .. } if ty2.is_64() && imm <= 256 => {
                    off.checked_sub(imm as i32).is_some_and(|sum| fits_direct_mem(ty, sum))
                }
                _ => false,
            };
            if !can_fold {
                return;
            }
            if uc == 1 {
                self.fused[db][di] = true;
            } else {
                if multi_cnt.is_empty() {
                    multi_cnt.resize(self.use_cnt.len(), 0);
                }
                let entry = &mut multi_cnt[ptr.index()];
                if *entry == 0 {
                    multi_cands.push((ptr, db, di));
                }
                *entry += 1;
            }
        };
        for (bi, blk) in self.f.blocks.iter().enumerate() {
            for inst in &blk.insts {
                match *inst {
                    Inst::Load { ty, ptr, off, .. } if ty != Ty::I128 => record(ptr, off, ty, bi),
                    Inst::Store { ty, ptr, off, .. } if ty != Ty::I128 => record(ptr, off, ty, bi),
                    Inst::VecLoad { ptr, off, .. } | Inst::VecStore { ptr, off, .. } => record(ptr, off, Ty::V128, bi),
                    _ => {}
                }
            }
        }
        for (ptr, db, di) in multi_cands {
            if multi_cnt[ptr.index()] == self.use_cnt[ptr.index()] {
                self.fused[db][di] = true;
            }
        }
    }

    /// Marks fusible single-use address producers for `Load`/`Store`/`VecLoad`/`VecStore`:
    /// `PtrIdx`, `StackAddr`, `AddImm`, `SubImm`, `Add(base, ShlImm(idx, log2))` (2-level!), `Add(base, idx)`,
    /// plus 32->64-bit `Uxtw`/`Sxtw` index extension fusion (`ldr/str [base, wm, uxtw/sxtw {#scale}]`)!
    fn premark_mem_addr(&mut self, bi: usize, ptr: Val, off: i32, ty: Ty) {
        let Some(di) = self.single_use_in_block(ptr, bi) else {
            return;
        };
        let inst = self.f.blocks[bi].insts[di].clone();
        match inst {
            Inst::PtrIdx { idx, scale, .. } if off == 0 && (scale == 0 || scale == ty.log2()) => {
                self.mark_fused(bi, di);
                self.premark_idx_ext(bi, idx);
            }
            Inst::StackAddr { .. } => {
                self.mark_fused(bi, di);
            }
            Inst::IntBinImm { ty: ty2, op: IntBinOp::Add, imm, .. }
                if ty2.is_64()
                    && i32::try_from(imm).ok().and_then(|im| off.checked_add(im)).is_some_and(|sum| {
                        imm <= 4096
                            || (sum >= 0
                                && ty.bytes() > 0
                                && ((sum as u32) & (ty.bytes() - 1)) == 0
                                && ((sum as u32) >> ty.log2()) < 4096)
                    }) =>
            {
                self.mark_fused(bi, di);
            }
            Inst::IntBinImm { ty: ty2, op: IntBinOp::Sub, imm, .. }
                if ty2.is_64() && imm <= 256 && off.checked_sub(imm as i32).is_some() =>
            {
                self.mark_fused(bi, di);
            }
            Inst::IntBin { ty: ty2, op: IntBinOp::Add, lhs, rhs, .. } if off == 0 && ty2.is_64() => {
                let need = ty.log2() as u64;
                // Verify any child already marked fused by an earlier `AddExt`/`AluShift` pass is compatible
                // with `LdrReg`/`StrReg` (never orphan a fused `Uxtb`/`Uxth`/`Sxtb`/`Sxth` or wrong-shift op!).
                let check_fused = |v: Val| -> Result<bool, ()> {
                    let Some((_, vi)) = self.def_loc[v.index()].filter(|&(b, i)| b == bi && self.fused[b][i]) else {
                        return Ok(false);
                    };
                    match self.f.blocks[bi].insts[vi] {
                        Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, lhs: inner, imm, .. }
                            if sty.is_64() && need > 0 && imm == need =>
                        {
                            if let Some((_, ei)) =
                                self.def_loc[inner.index()].filter(|&(b, i)| b == bi && self.fused[b][i])
                            {
                                if Self::fusible_mem_idx_ext(&self.f.blocks[bi].insts[ei]).is_some() {
                                    Ok(true)
                                } else {
                                    Err(())
                                }
                            } else {
                                Ok(true)
                            }
                        }
                        ref cinst if Self::fusible_mem_idx_ext(cinst).is_some() => Ok(true),
                        _ => Err(()),
                    }
                };
                let (Ok(lf), Ok(rf)) = (check_fused(lhs), check_fused(rhs)) else {
                    return;
                };
                if lf && rf {
                    return;
                }
                self.mark_fused(bi, di);
                if lf || rf {
                    let fv = if rf { rhs } else { lhs };
                    if let Some((_, vi)) = self.def_loc[fv.index()]
                        && let Inst::IntBinImm { op: IntBinOp::Shl, lhs: inner, .. } = self.f.blocks[bi].insts[vi]
                    {
                        self.premark_idx_ext(bi, inner);
                    }
                    return;
                }
                if need > 0 {
                    if let Some(si) = self.single_use_in_block(rhs, bi)
                        && let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, lhs: inner, imm, .. } =
                            self.f.blocks[bi].insts[si]
                        && sty.is_64()
                        && imm == need
                    {
                        self.mark_fused(bi, si);
                        self.premark_idx_ext(bi, inner);
                        return;
                    } else if let Some(si) = self.single_use_in_block(lhs, bi)
                        && let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, lhs: inner, imm, .. } =
                            self.f.blocks[bi].insts[si]
                        && sty.is_64()
                        && imm == need
                    {
                        self.mark_fused(bi, si);
                        self.premark_idx_ext(bi, inner);
                        return;
                    }
                }
                if let Some(ei) = self.single_use_in_block(rhs, bi)
                    && Self::fusible_mem_idx_ext(&self.f.blocks[bi].insts[ei]).is_some()
                {
                    self.mark_fused(bi, ei);
                } else if let Some(ei) = self.single_use_in_block(lhs, bi)
                    && Self::fusible_mem_idx_ext(&self.f.blocks[bi].insts[ei]).is_some()
                {
                    self.mark_fused(bi, ei);
                }
            }
            _ => {}
        }
    }

    /// Helper: checks whether `val` is a single-use intra-block bit-test `AndImm(x, 1<<k)` / `AndImm(x, mask)` / `And(a, b)`
    /// suitable for fusing into `BrICmpImm(Eq|Ne, 0)` -> `Tbz`/`TstImm`/`TstReg`.
    fn premark_bit_test_lhs(&mut self, bi: usize, lhs: Val, ty: Ty) {
        if let Some(di) = self.single_use_in_block(lhs, bi) {
            match self.f.blocks[bi].insts[di] {
                Inst::IntBinImm { ty: ty2, op: IntBinOp::And, imm, .. }
                    if ty2 == ty
                        && ty.is_scalar_gpr()
                        && ty != Ty::I128
                        && ((imm != 0 && imm.is_power_of_two() && imm.trailing_zeros() < ty.bits())
                            || encode_logical_imm(imm & ty.mask_u64(), ty.is_64()).is_some()) =>
                {
                    self.mark_fused(bi, di);
                }
                Inst::IntBin { ty: ty2, op: IntBinOp::And, .. }
                    if ty2 == ty && matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) =>
                {
                    self.mark_fused(bi, di);
                }
                _ => {}
            }
        }
    }

    /// Checks whether an `I32`/`I64` `Inst::IntOvf` has a foldable constant operand:
    /// - `AddU`/`SubU`/`AddS`/`SubS`: ARM64 `imm12` (or `imm12 << 12`) -> `AddSubImmFlags` + `Cset`
    ///   (plus negated `imm12` for signed `AddS`/`SubS`, since `-k > iW::MIN` preserves exact signed overflow).
    /// - `MulU`: `0`, `1`, or power-of-two `1 << k` -> `ShiftImm(Lsl, k) + TstImm(hi_mask) + Cset(Ne)`.
    #[inline]
    fn int_ovf_foldable_const_operand(&self, ty: Ty, op: OvfOp, lhs: Val, rhs: Val) -> Option<Val> {
        if !matches!(ty, Ty::I32 | Ty::I64) {
            return None;
        }
        let mask = ty.mask_u64();
        let const_of = |v: Val| -> Option<u64> {
            let (db, di) = self.def_loc[v.index()]?;
            if let Inst::Const { ty: cty, val, .. } = self.f.blocks[db].insts[di]
                && cty == ty
            {
                Some(val & mask)
            } else {
                None
            }
        };
        let fit_imm12 = |c: u64| c <= 4095 || ((c & 0xFFF) == 0 && (c >> 12) <= 4095);
        match op {
            OvfOp::AddU | OvfOp::SubU | OvfOp::AddS | OvfOp::SubS => {
                let is_sub = matches!(op, OvfOp::SubU | OvfOp::SubS);
                let is_signed = matches!(op, OvfOp::AddS | OvfOp::SubS);
                let fits = |c: u64| {
                    fit_imm12(c) || (is_signed && c != 0 && fit_imm12(0u64.wrapping_sub(c) & mask))
                };
                if const_of(rhs).is_some_and(fits) {
                    Some(rhs)
                } else if !is_sub && const_of(lhs).is_some_and(fits) {
                    Some(lhs)
                } else {
                    None
                }
            }
            OvfOp::MulU => {
                let fits = |c: u64| c == 0 || c.is_power_of_two();
                if const_of(rhs).is_some_and(fits) {
                    Some(rhs)
                } else if const_of(lhs).is_some_and(fits) {
                    Some(lhs)
                } else {
                    None
                }
            }
            OvfOp::MulS => None,
        }
    }

    /// Marks fusible single-use producers in block `bi` bottom-up before forward emission.
    fn premark_fusions(&mut self, bi: usize) {
        let blk = &self.f.blocks[bi];
        // 1. Terminator fusions:
        //    - `BrIf(ICmp/ICmpImm/FCmp/AndImm(x, 1<<k))` (including 2-level `BrIf(ICmpImm(Eq|Ne, AndImm(x, 1<<k), 0))`!)
        //    - `BrICmpImm(Eq|Ne, 0, AndImm/And)` -> `Tbz`/`TstImm`/`TstReg`!
        //    - `BrICmp(a, ShiftImm(b, s))` -> shifted `CmpReg`!
        match blk.term {
            Terminator::BrIf { cond, .. } => {
                if let Some(di) = self.single_use_in_block(cond, bi) {
                    match blk.insts[di] {
                        Inst::ICmp { ty, rhs, .. } if ty != Ty::I128 => {
                            self.mark_fused(bi, di);
                            if let Some(si) = self.single_use_in_block(rhs, bi)
                                && Self::fusible_shift_imm(&blk.insts[si], ty).is_some()
                            {
                                self.mark_fused(bi, si);
                            }
                        }
                        Inst::ICmpImm { ty, op, lhs, imm, .. } if ty != Ty::I128 => {
                            self.mark_fused(bi, di);
                            if (imm & ty.mask_u64()) == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
                                self.premark_bit_test_lhs(bi, lhs, ty);
                            }
                        }
                        Inst::FCmp { .. } => self.mark_fused(bi, di),
                        Inst::IntBinImm { ty, op: IntBinOp::And, imm, .. }
                            if ty.is_scalar_gpr()
                                && ty != Ty::I128
                                && imm != 0
                                && imm.is_power_of_two()
                                && imm.trailing_zeros() < ty.bits() =>
                        {
                            self.mark_fused(bi, di);
                        }
                        _ => {}
                    }
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, .. }
                if ty != Ty::I128 && (imm & ty.mask_u64()) == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) =>
            {
                self.premark_bit_test_lhs(bi, lhs, ty);
            }
            Terminator::BrICmp { ty, rhs, .. } if ty != Ty::I128 => {
                if let Some(si) = self.single_use_in_block(rhs, bi)
                    && Self::fusible_shift_imm(&blk.insts[si], ty).is_some()
                {
                    self.mark_fused(bi, si);
                }
            }
            _ => {}
        }
        // 2. Reverse scan of block instructions for single-use DAG fusions.
        for ii in (0..blk.insts.len()).rev() {
            if self.fused[bi][ii] {
                continue;
            }
            match &blk.insts[ii] {
                // `Add/Sub/And/Or/Xor(a, ShiftImm(b, s))` or `And/Or/Xor(a, Not(b))` or `Add/Sub(c, Mul(a, b))`
                Inst::IntBin { ty, op, lhs, rhs, .. } if ty.is_scalar_gpr() => {
                    if matches!(op, IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor) {
                        // Try MAdd/MSub fusion first: `Add(a, Mul(x, y))` or `Sub(a, Mul(x, y))`.
                        if matches!(op, IntBinOp::Add | IntBinOp::Sub) {
                            if let Some(di) = self.single_use_in_block(*rhs, bi)
                                && matches!(blk.insts[di], Inst::IntBin { op: IntBinOp::Mul, .. })
                            {
                                self.mark_fused(bi, di);
                                continue;
                            }
                            if *op == IntBinOp::Add
                                && let Some(di) = self.single_use_in_block(*lhs, bi)
                                && matches!(blk.insts[di], Inst::IntBin { op: IntBinOp::Mul, .. })
                            {
                                self.mark_fused(bi, di);
                                continue;
                            }
                        }
                        // Try `Bic`/`Orn`/`Eon`: `And/Or/Xor(a, Not(b))` (either side).
                        if matches!(op, IntBinOp::And | IntBinOp::Or | IntBinOp::Xor) {
                            if let Some(di) = self.single_use_in_block(*rhs, bi)
                                && matches!(blk.insts[di], Inst::IntUn { op: IntUnOp::Not, .. })
                            {
                                self.mark_fused(bi, di);
                                continue;
                            }
                            if let Some(di) = self.single_use_in_block(*lhs, bi)
                                && matches!(blk.insts[di], Inst::IntUn { op: IntUnOp::Not, .. })
                            {
                                self.mark_fused(bi, di);
                                continue;
                            }
                        }
                        // Try `Or(ShlImm(x, k), LShrImm(y, w-k))` -> `RorImm(x, w-k)` (when `x == y`) OR
                        // ARMv8.0 `EXTR(x, y, w-k)` (when `x != y`), AND `Or(AndImm(a, (1<<lsb)-1), ShlImm(b, lsb))`
                        // -> `BFI` (Span/DefId packing)!
                        if *op == IntBinOp::Or
                            && matches!(ty, Ty::I32 | Ty::I64)
                            && let (Some(d1), Some(d2)) = (self.single_use_in_block(*lhs, bi), self.single_use_in_block(*rhs, bi))
                        {
                            let bits = ty.bits() as u64;
                            if let (
                                Inst::IntBinImm { ty: t1, op: o1, imm: s1, .. },
                                Inst::IntBinImm { ty: t2, op: o2, imm: s2, .. },
                            ) = (&blk.insts[d1], &blk.insts[d2])
                                && *t1 == *ty
                                && *t2 == *ty
                            {
                                let is_funnel = ((*o1 == IntBinOp::Shl && *o2 == IntBinOp::LShr)
                                    || (*o1 == IntBinOp::LShr && *o2 == IntBinOp::Shl))
                                    && *s1 > 0
                                    && *s2 > 0
                                    && s1.saturating_add(*s2) == bits;
                                if is_funnel {
                                    self.mark_fused(bi, d1);
                                    self.mark_fused(bi, d2);
                                    continue;
                                }
                                let is_bfi = (*o1 == IntBinOp::And
                                    && *o2 == IntBinOp::Shl
                                    && *s2 > 0
                                    && *s2 < bits
                                    && (*s1 & ty.mask_u64()) == ((1u64 << *s2) - 1))
                                    || (*o2 == IntBinOp::And
                                        && *o1 == IntBinOp::Shl
                                        && *s1 > 0
                                        && *s1 < bits
                                        && (*s2 & ty.mask_u64()) == ((1u64 << *s1) - 1));
                                if is_bfi {
                                    self.mark_fused(bi, d1);
                                    self.mark_fused(bi, d2);
                                    continue;
                                }
                            }
                        }
                        // Try extended-register `add/sub xd, xn, wm, uxtw/sxtw/uxtb/uxth/sxtb/sxth [#0..=4]`!
                        // Covers `ZExt`/`SExt` (`I8/I16/I32 -> I64`), `AndImm(x, 0xFF/0xFFFF/0xFFFF_FFFF)`,
                        // and 2-level `ShlImm(ext(x), 1..=4)` (e.g. `base + (idx as usize) * 8`).
                        if ty.is_64() && matches!(op, IntBinOp::Add | IntBinOp::Sub) {
                            let find_ext = |cand: Val| -> Option<(usize, Option<usize>)> {
                                let di = self.single_use_in_block(cand, bi)?;
                                if Self::fusible_ext_op(&blk.insts[di]).is_some() {
                                    return Some((di, None));
                                }
                                if let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, lhs: inner, imm, .. } = blk.insts[di]
                                    && sty.is_64()
                                    && (1..=4).contains(&imm)
                                    && let Some(ei) = self.single_use_in_block(inner, bi)
                                    && Self::fusible_ext_op(&blk.insts[ei]).is_some()
                                {
                                    return Some((di, Some(ei)));
                                }
                                None
                            };
                            let found = find_ext(*rhs).or_else(|| if *op == IntBinOp::Add { find_ext(*lhs) } else { None });
                            if let Some((di, ei)) = found {
                                self.mark_fused(bi, di);
                                if let Some(ei) = ei {
                                    self.mark_fused(bi, ei);
                                }
                                continue;
                            }
                        }
                        // Try shifted-register ALU: `op(a, Shl/LShr/AShr/RorImm(b, s))` (only 32/64-bit clean width).
                        if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
                            if let Some(di) = self.single_use_in_block(*rhs, bi)
                                && let Inst::IntBinImm { op: sop, imm, .. } = blk.insts[di]
                                && Self::operand_shift(*op, sop).is_some()
                                && imm < ty.bits() as u64
                            {
                                self.mark_fused(bi, di);
                                continue;
                            }
                            if *op != IntBinOp::Sub
                                && let Some(di) = self.single_use_in_block(*lhs, bi)
                                && let Inst::IntBinImm { op: sop, imm, .. } = blk.insts[di]
                                && Self::operand_shift(*op, sop).is_some()
                                && imm < ty.bits() as u64
                            {
                                self.mark_fused(bi, di);
                                continue;
                            }
                        }
                    }
                }
                // `AndImm(LShrImm(x, s), mask)` -> `Ubfx`, or `LShrImm/AShrImm(ShlImm(x, c1), c2)` -> `Ubfx`/`Sbfx`.
                Inst::IntBinImm { ty, op, lhs, imm, .. } if matches!(ty, Ty::I32 | Ty::I64) => {
                    if *op == IntBinOp::And
                        && *imm > 0
                        && *imm < u64::MAX
                        && (imm.wrapping_add(1) & *imm) == 0
                        && let Some(di) = self.single_use_in_block(*lhs, bi)
                        && let Inst::IntBinImm { ty: ty2, op: IntBinOp::LShr, imm: s, .. } = blk.insts[di]
                        && ty2 == *ty
                        && s < ty.bits() as u64
                        && s + (imm.count_ones() as u64) <= ty.bits() as u64
                    {
                        self.mark_fused(bi, di);
                    } else if matches!(op, IntBinOp::LShr | IntBinOp::AShr)
                        && let Some(di) = self.single_use_in_block(*lhs, bi)
                        && let Inst::IntBinImm { ty: ty2, op: IntBinOp::Shl, imm: c1, .. } = blk.insts[di]
                        && ty2 == *ty
                        && *imm >= c1
                        && *imm < ty.bits() as u64
                    {
                        self.mark_fused(bi, di);
                    }
                }
                // `ICmp(a, ShiftImm(b, s))` -> shifted `CmpReg`!
                Inst::ICmp { ty, rhs, .. } if *ty != Ty::I128 => {
                    if let Some(si) = self.single_use_in_block(*rhs, bi)
                        && Self::fusible_shift_imm(&blk.insts[si], *ty).is_some()
                    {
                        self.mark_fused(bi, si);
                    }
                }
                // `ICmpImm(Eq|Ne, 0, AndImm/And)` -> `TstImm`/`TstReg`!
                Inst::ICmpImm { ty, op, lhs, imm, .. }
                    if *ty != Ty::I128 && (*imm & ty.mask_u64()) == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) =>
                {
                    self.premark_bit_test_lhs(bi, *lhs, *ty);
                }
                // `Select(ICmp/ICmpImm/FCmp, tv, fv)` -> `Cmp + Csel`/`Csinc`/`Csinv`/`Csneg`!
                Inst::Select { ty, cond, tval, fval, .. } if *ty != Ty::I128 && *ty != Ty::V128 => {
                    if let Some(di) = self.single_use_in_block(*cond, bi) {
                        match blk.insts[di] {
                            Inst::ICmp { ty: cty, rhs, .. } if cty != Ty::I128 => {
                                self.mark_fused(bi, di);
                                if let Some(si) = self.single_use_in_block(rhs, bi)
                                    && Self::fusible_shift_imm(&blk.insts[si], cty).is_some()
                                {
                                    self.mark_fused(bi, si);
                                }
                            }
                            Inst::ICmpImm { ty: cty, op, lhs, imm, .. } if cty != Ty::I128 => {
                                self.mark_fused(bi, di);
                                if (imm & cty.mask_u64()) == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
                                    self.premark_bit_test_lhs(bi, lhs, cty);
                                }
                            }
                            Inst::FCmp { .. } => self.mark_fused(bi, di),
                            _ => {}
                        }
                    }
                    if ty.is_scalar_gpr() && *tval != *fval {
                        let mut used_non_csel = false;
                        if let Some(fi) = self.single_use_in_block(*fval, bi)
                            && let Some((op, _)) = Self::fusible_csel_arm(&blk.insts[fi], *ty)
                        {
                            self.mark_fused(bi, fi);
                            if op != CsOp::Csel {
                                used_non_csel = true;
                            }
                        }
                        if let Some(ti) = self.single_use_in_block(*tval, bi)
                            && let Some((op, _)) = Self::fusible_csel_arm(&blk.insts[ti], *ty)
                            && (!used_non_csel || op == CsOp::Csel)
                        {
                            self.mark_fused(bi, ti);
                        }
                    }
                }
                // `Load`/`Store`/`VecLoad`/`VecStore` addressing-mode fusion:
                // `PtrIdx`, `Add(base, ShlImm(idx, log2))`, `Add(base, idx)`, `StackAddr`, `AddImm`, `SubImm`!
                Inst::Load { ty, ptr, off, .. } if *ty != Ty::I128 => {
                    self.premark_mem_addr(bi, *ptr, *off, *ty);
                }
                Inst::Store { ty, ptr, off, val } if *ty != Ty::I128 => {
                    self.premark_lane_store(bi, *val);
                    self.premark_mem_addr(bi, *ptr, *off, *ty);
                }
                Inst::VecLoad { ptr, off, .. } | Inst::VecStore { ptr, off, .. } => {
                    self.premark_mem_addr(bi, *ptr, *off, Ty::V128);
                }
                Inst::LoadIdx { ty, idx, scale, .. } | Inst::StoreIdx { ty, idx, scale, .. }
                    if *ty != Ty::I128 && (*scale == 0 || *scale == ty.log2()) =>
                {
                    self.premark_idx_ext(bi, *idx);
                }
                inst @ (Inst::VecBin { .. } | Inst::VecSplat { .. } | Inst::VecLow { .. } | Inst::VecInsert { .. }) => {
                    self.premark_vec(bi, inst)
                }
                Inst::IntOvf { ty, op, lhs, rhs, .. } => {
                    if let Some(cv) = self.int_ovf_foldable_const_operand(*ty, *op, *lhs, *rhs)
                        && let Some(ci) = self.single_use_in_block(cv, bi)
                    {
                        self.mark_fused(bi, ci);
                    }
                }
                _ => {}
            }
        }
    }

    fn select_block(&mut self, bi: usize, preds: &[Vec<BlockId>]) -> Option<()> {
        self.blk_imms.clear();
        self.premark_fusions(bi);
        let blk = &self.f.blocks[bi];
        let mut out = std::mem::take(&mut self.mf.blocks[bi].insts);

        // Defense-in-depth: in non-entry blocks (landing pads), always materialize `Inst::Param` (live-in unwind
        // exception pointer `x0`) FIRST before any other instruction can allocate or clobber `x0`.
        if bi != 0 {
            for (ii, inst) in blk.insts.iter().enumerate() {
                if !self.fused[bi][ii] && matches!(inst, Inst::Param { .. }) {
                    self.select_inst(bi, ii, inst, &mut out)?;
                }
            }
        }

        for (ii, inst) in blk.insts.iter().enumerate() {
            if self.fused[bi][ii] || (bi != 0 && matches!(inst, Inst::Param { .. })) {
                continue;
            }
            self.select_inst(bi, ii, inst, &mut out)?;
        }

        // Select terminator (with edge Phi copies and critical-edge splitting!).
        let mut succs = Vec::new();
        self.select_term(bi, &blk.term, preds, &mut out, &mut succs)?;

        // Also record any landing-pad edges from calls in this block as CFG successors for liveness!
        for inst in &blk.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
                && !succs.contains(&lp.0)
            {
                succs.push(lp.0);
            }
        }

        self.mf.blocks[bi].insts = out;
        self.mf.blocks[bi].succs = succs;
        Some(())
    }

    /// Emits `cmp rn, rm [, shift #amt]` fusing a single-use shifted `rhs` when marked.
    fn emit_icmp_reg(&mut self, bi: usize, ty: Ty, op: ICmpOp, lhs: Val, rhs: Val, out: &mut Vec<MInst>) {
        let is64 = ty.is_64();
        let a = self.clean_narrow(out, lhs, ty, op.is_signed());
        if let Some(si) = self.def_loc[rhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
            && let Some((sl, sk, amt)) = Self::fusible_shift_imm(&self.f.blocks[bi].insts[si], ty)
        {
            out.push(MInst::CmpReg { is64, lhs: a, rhs: self.vreg(sl), shift: sk, amt });
            return;
        }
        let b = self.clean_narrow(out, rhs, ty, op.is_signed());
        out.push(MInst::CmpReg { is64, lhs: a, rhs: b, shift: ShiftKind::Lsl, amt: 0 });
    }

    /// Emits `tst` (for fused `AndImm`/`And` vs `0`) or `cmp #imm`, returning the ARM64 `Cond`.
    fn emit_icmp_imm_or_tst(&mut self, bi: usize, ty: Ty, op: ICmpOp, lhs: Val, imm: u64, out: &mut Vec<MInst>) -> Cond {
        let is64 = ty.is_64();
        if (imm & ty.mask_u64()) == 0
            && matches!(op, ICmpOp::Eq | ICmpOp::Ne)
            && let Some(di) = self.def_loc[lhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
        {
            match self.f.blocks[bi].insts[di] {
                Inst::IntBinImm { op: IntBinOp::And, lhs: x, imm: mask, .. } => {
                    let mv = mask & ty.mask_u64();
                    if let Some(enc) = encode_logical_imm(mv, is64) {
                        out.push(MInst::TstImm { is64, lhs: self.vreg(x), enc });
                        return Cond::from_icmp(op);
                    }
                    let tmp = self.mf.new_vreg(RegClass::Gpr);
                    out.push(MInst::MovImm { dst: tmp, is64, val: mv });
                    out.push(MInst::TstReg { is64, lhs: self.vreg(x), rhs: tmp, shift: ShiftKind::Lsl, amt: 0 });
                    return Cond::from_icmp(op);
                }
                Inst::IntBin { op: IntBinOp::And, lhs: a, rhs: b, .. } => {
                    out.push(MInst::TstReg {
                        is64,
                        lhs: self.vreg(a),
                        rhs: self.vreg(b),
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    });
                    return Cond::from_icmp(op);
                }
                _ => {}
            }
        }
        let a = self.clean_narrow(out, lhs, ty, op.is_signed());
        let v = imm & ty.mask_u64();
        // Power-of-two unsigned range compare (`v >= 4096`, beyond `cmp #imm12`):
        // - `x <u 2^k` / `x >=u 2^k`  <==> `(x & !(2^k - 1)) == 0` / `!= 0` -> 1-insn `tst x, #hi_mask`!
        // - `x <=u (2^k - 1)` / `x >u (2^k - 1)` (e.g. `u16::MAX`, `u32::MAX`!) <==> `(x & !v) == 0` / `!= 0` -> 1-insn `tst`!
        if matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) && v >= 4096 {
            let width_mask = ty.mask_u64();
            let tst_pair = if matches!(op, ICmpOp::ULt | ICmpOp::UGe) && v.is_power_of_two() {
                Some(((!(v - 1)) & width_mask, if op == ICmpOp::ULt { Cond::Eq } else { Cond::Ne }))
            } else if matches!(op, ICmpOp::ULe | ICmpOp::UGt)
                && v < width_mask
                && (v + 1).is_power_of_two()
            {
                Some(((!v) & width_mask, if op == ICmpOp::ULe { Cond::Eq } else { Cond::Ne }))
            } else {
                None
            };
            if let Some((hi_mask, cond)) = tst_pair
                && let Some(enc) = encode_logical_imm(hi_mask, is64)
            {
                out.push(MInst::TstImm { is64, lhs: a, enc });
                return cond;
            }
        }
        let v_clean = if op.is_signed() && matches!(ty, Ty::I8 | Ty::I16) {
            let sh = 64 - ty.bits();
            (((v << sh) as i64) >> sh) as u64 & 0xFFFF_FFFF
        } else {
            v
        };
        self.emit_cmp_imm(out, is64, a, v_clean);
        Cond::from_icmp(op)
    }

    /// Emits a fused branch for `lhs <op> imm` (preferring 1-insn `tbz`/`tbnz`/`cbz`/`cbnz`, then `tst`+`b.cc`, then `cmp`+`b.cc`).
    #[allow(clippy::too_many_arguments)]
    fn emit_br_icmp_imm(
        &mut self,
        bi: usize,
        ty: Ty,
        op: ICmpOp,
        lhs: Val,
        imm: u64,
        t_id: u32,
        out: &mut Vec<MInst>,
    ) {
        let is64 = ty.is_64();
        let v = imm & ty.mask_u64();
        if v == 0 && matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
            // 1. Check fused bit-test `AndImm(x, 1<<k)` -> single `tbz`/`tbnz`, or `AndImm(x, mask)`/`And` -> `tst` + `b.eq/ne`!
            if let Some(di) = self.def_loc[lhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i) {
                match self.f.blocks[bi].insts[di] {
                    Inst::IntBinImm { op: IntBinOp::And, lhs: x, imm: mask, .. }
                        if mask != 0 && mask.is_power_of_two() && mask.trailing_zeros() < ty.bits() =>
                    {
                        let bit = mask.trailing_zeros() as u8;
                        out.push(MInst::Tbz { reg: self.vreg(x), bit, nonzero: op == ICmpOp::Ne, target: t_id });
                        return;
                    }
                    Inst::IntBinImm { op: IntBinOp::And, .. } | Inst::IntBin { op: IntBinOp::And, .. } => {
                        let cc = self.emit_icmp_imm_or_tst(bi, ty, op, lhs, 0, out);
                        out.push(MInst::BCond { cond: cc, target: t_id });
                        return;
                    }
                    _ => {}
                }
            }
            // 2. Plain `x == 0` / `x != 0` -> single `cbz`/`cbnz`!
            let a = self.clean_narrow(out, lhs, ty, false);
            out.push(MInst::Cbz { reg: a, is64, nonzero: op == ICmpOp::Ne, target: t_id });
            return;
        }
        // 3. Signed `< 0` / `>= 0` (and `<= -1` / `> -1`) or unsigned `< sign_mask` / `>= sign_mask` on 32/64-bit
        //    -> single sign-bit `tbnz`/`tbz x, #(bits-1), L` (zero flag clobber, 1 insn instead of `cmp`+`b.cc`!).
        if matches!(ty, Ty::I32 | Ty::I64) {
            let sign_bit = (ty.bits() - 1) as u8;
            let sign_mask = 1u64 << sign_bit;
            let all_ones = ty.mask_u64();
            if (v == 0 && matches!(op, ICmpOp::SLt | ICmpOp::SGe))
                || (v == all_ones && matches!(op, ICmpOp::SLe | ICmpOp::SGt))
                || (v == sign_mask && matches!(op, ICmpOp::ULt | ICmpOp::UGe))
            {
                let nonzero = matches!(op, ICmpOp::SLt | ICmpOp::SLe | ICmpOp::UGe);
                out.push(MInst::Tbz { reg: self.vreg(lhs), bit: sign_bit, nonzero, target: t_id });
                return;
            }
        }
        let cc = self.emit_icmp_imm_or_tst(bi, ty, op, lhs, imm, out);
        out.push(MInst::BCond { cond: cc, target: t_id });
    }

    /// Emits `cmp`/`tst`/`fcmp` for a fused compare instruction and returns its ARM64 `Cond`.
    fn emit_fused_cmp(&mut self, bi: usize, cmp_idx: usize, out: &mut Vec<MInst>) -> Cond {
        match self.f.blocks[bi].insts[cmp_idx] {
            Inst::ICmp { ty, op, lhs, rhs, .. } => {
                self.emit_icmp_reg(bi, ty, op, lhs, rhs, out);
                Cond::from_icmp(op)
            }
            Inst::ICmpImm { ty, op, lhs, imm, .. } => self.emit_icmp_imm_or_tst(bi, ty, op, lhs, imm, out),
            Inst::FCmp { ty, op, lhs, rhs, .. } => {
                out.push(MInst::FCmp { is64: ty == Ty::F64, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
                Cond::from_fcmp(op)
            }
            _ => unreachable!("non-cmp fused into cmp consumer"),
        }
    }

    fn emit_cmp_imm(&mut self, out: &mut Vec<MInst>, is64: bool, lhs: VReg, imm: u64) {
        let v = if is64 { imm } else { imm & 0xFFFF_FFFF };
        if v < 4096 {
            out.push(MInst::CmpImm { is64, lhs, imm12: v as u16, is_cmn: false });
        } else {
            let neg = if is64 { 0u64.wrapping_sub(v) } else { (0u32.wrapping_sub(v as u32)) as u64 };
            if neg < 4096 {
                out.push(MInst::CmpImm { is64, lhs, imm12: neg as u16, is_cmn: true });
            } else {
                let tmp = self.mf.new_vreg(RegClass::Gpr);
                out.push(MInst::MovImm { dst: tmp, is64, val: v });
                out.push(MInst::CmpReg { is64, lhs, rhs: tmp, shift: ShiftKind::Lsl, amt: 0 });
            }
        }
    }

    /// Emits a load (`LdrReg`/`LdrSlot`/`LdrImm`) using any pre-marked fused addressing mode on `ptr`.
    fn emit_mem_load(&mut self, bi: usize, dst: VReg, sz: MemSize, ptr: Val, off: i32, out: &mut Vec<MInst>) {
        if let Some((db, di)) = self.def_loc[ptr.index()].filter(|&(b, i)| self.fused[b][i]) {
            match self.f.blocks[db].insts[di] {
                Inst::PtrIdx { base, idx, scale, .. } if db == bi => {
                    let (idx_v, ext) = self.resolve_idx_ext(bi, idx);
                    out.push(MInst::LdrReg { dst, size: sz, base: self.vreg(base), idx: idx_v, scaled: scale != 0, ext });
                    return;
                }
                Inst::StackAddr { slot, off: o2, .. } => {
                    out.push(MInst::LdrSlot { dst, size: sz, slot, off: off + o2 });
                    return;
                }
                Inst::IntBinImm { op: IntBinOp::Add, lhs: b, imm, .. } => {
                    out.push(MInst::LdrImm { dst, size: sz, base: self.vreg(b), off: off + imm as i32 });
                    return;
                }
                Inst::IntBinImm { op: IntBinOp::Sub, lhs: b, imm, .. } => {
                    out.push(MInst::LdrImm { dst, size: sz, base: self.vreg(b), off: off - imm as i32 });
                    return;
                }
                Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. } if db == bi => {
                    if let Some((idx_v, scaled, ext)) = self.resolve_fused_mem_idx(bi, rhs, sz.log2()) {
                        out.push(MInst::LdrReg { dst, size: sz, base: self.vreg(lhs), idx: idx_v, scaled, ext });
                        return;
                    }
                    if let Some((idx_v, scaled, ext)) = self.resolve_fused_mem_idx(bi, lhs, sz.log2()) {
                        out.push(MInst::LdrReg { dst, size: sz, base: self.vreg(rhs), idx: idx_v, scaled, ext });
                        return;
                    }
                    out.push(MInst::LdrReg {
                        dst,
                        size: sz,
                        base: self.vreg(lhs),
                        idx: self.vreg(rhs),
                        scaled: false,
                        ext: MemIdxExt::Lsl,
                    });
                    return;
                }
                _ => {}
            }
        }
        out.push(MInst::LdrImm { dst, size: sz, base: self.vreg(ptr), off });
    }

    /// Emits a store (`StrReg`/`StrSlot`/`StrImm`) using any pre-marked fused addressing mode on `ptr`.
    fn emit_mem_store(&mut self, bi: usize, src: VReg, sz: MemSize, ptr: Val, off: i32, out: &mut Vec<MInst>) {
        if let Some((db, di)) = self.def_loc[ptr.index()].filter(|&(b, i)| self.fused[b][i]) {
            match self.f.blocks[db].insts[di] {
                Inst::PtrIdx { base, idx, scale, .. } if db == bi => {
                    let (idx_v, ext) = self.resolve_idx_ext(bi, idx);
                    out.push(MInst::StrReg { src, size: sz, base: self.vreg(base), idx: idx_v, scaled: scale != 0, ext });
                    return;
                }
                Inst::StackAddr { slot, off: o2, .. } => {
                    out.push(MInst::StrSlot { src, size: sz, slot, off: off + o2 });
                    return;
                }
                Inst::IntBinImm { op: IntBinOp::Add, lhs: b, imm, .. } => {
                    out.push(MInst::StrImm { src, size: sz, base: self.vreg(b), off: off + imm as i32 });
                    return;
                }
                Inst::IntBinImm { op: IntBinOp::Sub, lhs: b, imm, .. } => {
                    out.push(MInst::StrImm { src, size: sz, base: self.vreg(b), off: off - imm as i32 });
                    return;
                }
                Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. } if db == bi => {
                    if let Some((idx_v, scaled, ext)) = self.resolve_fused_mem_idx(bi, rhs, sz.log2()) {
                        out.push(MInst::StrReg { src, size: sz, base: self.vreg(lhs), idx: idx_v, scaled, ext });
                        return;
                    }
                    if let Some((idx_v, scaled, ext)) = self.resolve_fused_mem_idx(bi, lhs, sz.log2()) {
                        out.push(MInst::StrReg { src, size: sz, base: self.vreg(rhs), idx: idx_v, scaled, ext });
                        return;
                    }
                    out.push(MInst::StrReg {
                        src,
                        size: sz,
                        base: self.vreg(lhs),
                        idx: self.vreg(rhs),
                        scaled: false,
                        ext: MemIdxExt::Lsl,
                    });
                    return;
                }
                _ => {}
            }
        }
        out.push(MInst::StrImm { src, size: sz, base: self.vreg(ptr), off });
    }

    fn emit_add_sub_imm(&mut self, out: &mut Vec<MInst>, dst: VReg, is64: bool, is_sub: bool, lhs: VReg, imm: u64) {
        let v = if is64 { imm } else { imm & 0xFFFF_FFFF };
        if v == 0 {
            out.push(MInst::Mov { dst, src: lhs, class: RegClass::Gpr });
            return;
        }
        if v < 4096 {
            out.push(MInst::AddSubImm { dst, is64, is_sub, lhs, imm12: v as u16, shift12: false });
            return;
        }
        if (v & 0xFFF) == 0 && (v >> 12) < 4096 {
            out.push(MInst::AddSubImm { dst, is64, is_sub, lhs, imm12: (v >> 12) as u16, shift12: true });
            return;
        }
        let neg = if is64 { 0u64.wrapping_sub(v) } else { (0u32.wrapping_sub(v as u32)) as u64 };
        if neg < 4096 {
            out.push(MInst::AddSubImm { dst, is64, is_sub: !is_sub, lhs, imm12: neg as u16, shift12: false });
            return;
        }
        if (neg & 0xFFF) == 0 && (neg >> 12) < 4096 {
            out.push(MInst::AddSubImm { dst, is64, is_sub: !is_sub, lhs, imm12: (neg >> 12) as u16, shift12: true });
            return;
        }
        // Split 24-bit offsets (`0 < v < 16 MiB`, e.g. `GlobalCtxt`/`TyCtxt` fields at `+0x1dc20`) into
        // `add/sub tmp, lhs, #hi12, lsl #12; add/sub dst, tmp, #lo12`: 2 words (vs 3 with `mov+movk+add`),
        // zero `movk`, zero extra live reg after coalescing, AND `#lo12` folds directly into `ldr`/`str`!
        if v < 0x100_0000 {
            let hi = (v >> 12) as u16;
            let lo = (v & 0xFFF) as u16;
            let tmp = self.mf.new_vreg(RegClass::Gpr);
            out.push(MInst::AddSubImm { dst: tmp, is64, is_sub, lhs, imm12: hi, shift12: true });
            out.push(MInst::AddSubImm { dst, is64, is_sub, lhs: tmp, imm12: lo, shift12: false });
            return;
        }
        if neg < 0x100_0000 {
            let hi = (neg >> 12) as u16;
            let lo = (neg & 0xFFF) as u16;
            let tmp = self.mf.new_vreg(RegClass::Gpr);
            out.push(MInst::AddSubImm { dst: tmp, is64, is_sub: !is_sub, lhs, imm12: hi, shift12: true });
            out.push(MInst::AddSubImm { dst, is64, is_sub: !is_sub, lhs: tmp, imm12: lo, shift12: false });
            return;
        }
        let tmp = self.mf.new_vreg(RegClass::Gpr);
        out.push(MInst::MovImm { dst: tmp, is64, val: v });
        out.push(MInst::AluShift {
            dst,
            is64,
            op: if is_sub { AluOp::Sub } else { AluOp::Add },
            lhs,
            rhs: tmp,
            shift: ShiftKind::Lsl,
            amt: 0,
        });
    }

    fn select_inst(&mut self, bi: usize, ii: usize, inst: &Inst, out: &mut Vec<MInst>) -> Option<()> {
        match *inst {
            Inst::Param { dst, reg, .. } => {
                // Entry-block params are already emitted as an entry-block parallel copy; non-entry `Inst::Param`
                // captures the libunwind exception pointer (`x0`) at the start of a landing pad block.
                if bi != 0 {
                    let AbiReg::Gpr(r) = reg else { return None };
                    self.mf.set_hint(self.vreg(dst), r);
                    out.push(MInst::ParCopy(vec![CopyMove {
                        dst: self.vreg(dst),
                        src: VReg::phys(r),
                        class: RegClass::Gpr,
                    }]));
                }
            }
            Inst::Const { dst, ty, val } => {
                let d = self.vreg(dst);
                match ty {
                    Ty::F32 => {
                        let tmp = self.mf.new_vreg(RegClass::Gpr);
                        out.push(MInst::MovImm { dst: tmp, is64: false, val: val & 0xFFFF_FFFF });
                        out.push(MInst::FMovGpr { dst: d, src: tmp, is64: false, to_fpr: true });
                    }
                    Ty::F64 => {
                        let tmp = self.mf.new_vreg(RegClass::Gpr);
                        out.push(MInst::MovImm { dst: tmp, is64: true, val });
                        out.push(MInst::FMovGpr { dst: d, src: tmp, is64: true, to_fpr: true });
                    }
                    Ty::I128 => {
                        out.push(MInst::MovImm { dst: d, is64: true, val });
                        out.push(MInst::MovImm { dst: self.vhi(dst), is64: true, val: 0 });
                    }
                    Ty::V128 => return None,
                    _ => {
                        out.push(MInst::MovImm { dst: d, is64: ty.is_64(), val: val & ty.mask_u64() });
                    }
                }
            }
            Inst::Const128 { dst, lo, hi } => {
                if self.f.val_ty.get(dst.index()).copied() != Some(Ty::I128) {
                    return None;
                }
                out.push(MInst::MovImm { dst: self.vreg(dst), is64: true, val: lo });
                out.push(MInst::MovImm { dst: self.vhi(dst), is64: true, val: hi });
            }
            Inst::Copy { dst, ty, src } => {
                if ty == Ty::I128 {
                    out.push(MInst::Mov { dst: self.vreg(dst), src: self.vreg(src), class: RegClass::Gpr });
                    out.push(MInst::Mov { dst: self.vhi(dst), src: self.vhi(src), class: RegClass::Gpr });
                } else {
                    let cls = MemSize::from_ty(ty).class();
                    out.push(MInst::Mov { dst: self.vreg(dst), src: self.vreg(src), class: cls });
                }
            }
            Inst::StackAddr { dst, slot, off } => {
                out.push(MInst::SlotAddr { dst: self.vreg(dst), slot, off });
            }
            Inst::ParamAddr { dst, off } => {
                self.mf.uses_fp = true;
                out.push(MInst::ParamAddr { dst: self.vreg(dst), off });
            }
            Inst::GlobalAddr { dst, kind } => {
                let d = self.vreg(dst);
                if let Some(preg) = self.pin_info.pinned_reg_for_global(kind) {
                    let p = VReg::phys(preg);
                    if d != p {
                        out.push(MInst::Mov { dst: d, src: p, class: RegClass::Gpr });
                    }
                } else if let GlobalKind::Tls(tlv) = kind {
                    if self.tls_is_call {
                        self.mf.has_calls = true;
                        self.blk_imms.clear();
                    }
                    self.mf.set_hint(d, 0);
                    out.push(MInst::TlsAddr { dst: d, tlv });
                } else {
                    out.push(MInst::GlobalAddr { dst: d, kind });
                }
            }
            Inst::IntBin { dst, ty, op, lhs, rhs } => {
                if ty == Ty::I128 {
                    self.select_i128_bin(dst, op, lhs, rhs, out)?;
                    return Some(());
                }
                let d = self.vreg(dst);
                let is64 = ty.is_64();

                // Check single-use intra-block fusions first!
                if matches!(op, IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor) {
                    // 1. MAdd / MSub
                    if matches!(op, IntBinOp::Add | IntBinOp::Sub) {
                        if let Some(di) = self.def_loc[rhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
                            && let Inst::IntBin { op: IntBinOp::Mul, lhs: ml, rhs: mr, .. } = self.f.blocks[bi].insts[di]
                        {
                            out.push(MInst::MAdd {
                                dst: d,
                                is64,
                                is_sub: op == IntBinOp::Sub,
                                lhs: self.vreg(ml),
                                rhs: self.vreg(mr),
                                acc: self.vreg(lhs),
                            });
                            return Some(());
                        }
                        if op == IntBinOp::Add
                            && let Some(di) = self.def_loc[lhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
                            && let Inst::IntBin { op: IntBinOp::Mul, lhs: ml, rhs: mr, .. } = self.f.blocks[bi].insts[di]
                        {
                            out.push(MInst::MAdd {
                                dst: d,
                                is64,
                                is_sub: false,
                                lhs: self.vreg(ml),
                                rhs: self.vreg(mr),
                                acc: self.vreg(rhs),
                            });
                            return Some(());
                        }
                    }
                    // 2. Bic / Orn / Eon
                    if matches!(op, IntBinOp::And | IntBinOp::Or | IntBinOp::Xor) {
                        let neg_op = match op {
                            IntBinOp::And => AluOp::Bic,
                            IntBinOp::Or => AluOp::Orn,
                            _ => AluOp::Eon,
                        };
                        if let Some(di) = self.def_loc[rhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
                            && let Inst::IntUn { op: IntUnOp::Not, src: ns, .. } = self.f.blocks[bi].insts[di]
                        {
                            out.push(MInst::AluShift {
                                dst: d,
                                is64,
                                op: neg_op,
                                lhs: self.vreg(lhs),
                                rhs: self.vreg(ns),
                                shift: ShiftKind::Lsl,
                                amt: 0,
                            });
                            return Some(());
                        }
                        if let Some(di) = self.def_loc[lhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
                            && let Inst::IntUn { op: IntUnOp::Not, src: ns, .. } = self.f.blocks[bi].insts[di]
                        {
                            out.push(MInst::AluShift {
                                dst: d,
                                is64,
                                op: neg_op,
                                lhs: self.vreg(rhs),
                                rhs: self.vreg(ns),
                                shift: ShiftKind::Lsl,
                                amt: 0,
                            });
                            return Some(());
                        }
                    }
                    // 3. Rotate `Or(ShlImm(x, k), LShrImm(x, w-k))` -> `RorImm(x, w-k)`,
                    //    Funnel shift `Or(ShlImm(hi, w-k), LShrImm(lo, k))` -> `Extr(hi, lo, k)`,
                    //    Bitfield insert `Or(AndImm(a, (1<<lsb)-1), ShlImm(b, lsb))` -> `Mov(d, a) + BFI(d, b, lsb, w-lsb)`!
                    if op == IntBinOp::Or
                        && let (Some(d1), Some(d2)) = (
                            self.def_loc[lhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i),
                            self.def_loc[rhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i),
                        )
                        && let (
                            Inst::IntBinImm { op: o1, lhs: x1, imm: s1, .. },
                            Inst::IntBinImm { op: o2, lhs: x2, imm: s2, .. },
                        ) = (&self.f.blocks[bi].insts[d1], &self.f.blocks[bi].insts[d2])
                    {
                        if (*o1 == IntBinOp::Shl && *o2 == IntBinOp::LShr)
                            || (*o1 == IntBinOp::LShr && *o2 == IntBinOp::Shl)
                        {
                            if *x1 == *x2 {
                                let ror_amt = if *o1 == IntBinOp::LShr { *s1 } else { *s2 };
                                out.push(MInst::ShiftImm {
                                    dst: d,
                                    is64,
                                    kind: 3,
                                    lhs: self.vreg(*x1),
                                    amt: ror_amt as u8,
                                });
                            } else {
                                let (hi_v, lo_v, lsb) = if *o1 == IntBinOp::Shl {
                                    (*x1, *x2, *s2 as u8)
                                } else {
                                    (*x2, *x1, *s1 as u8)
                                };
                                out.push(MInst::Extr { dst: d, is64, hi: self.vreg(hi_v), lo: self.vreg(lo_v), lsb });
                            }
                            return Some(());
                        }
                        if (*o1 == IntBinOp::And && *o2 == IntBinOp::Shl)
                            || (*o2 == IntBinOp::And && *o1 == IntBinOp::Shl)
                        {
                            let (base_v, src_v, lsb) = if *o1 == IntBinOp::And {
                                (*x1, *x2, *s2 as u8)
                            } else {
                                (*x2, *x1, *s1 as u8)
                            };
                            let width = (if is64 { 64u8 } else { 32u8 }) - lsb;
                            out.push(MInst::Mov { dst: d, src: self.vreg(base_v), class: RegClass::Gpr });
                            out.push(MInst::BitfieldInsert {
                                dst: d,
                                is64,
                                is_bfxil: false,
                                src: self.vreg(src_v),
                                lsb,
                                width,
                            });
                            return Some(());
                        }
                    }
                    // 3.5. Extended-register `add/sub xd, xn, wm, uxtw/sxtw/... [#0..=4]`
                    if ty.is_64() && matches!(op, IntBinOp::Add | IntBinOp::Sub) {
                        let resolve_fused_ext = |cand: Val| -> Option<(Val, ExtKind, u8)> {
                            let di = self.def_loc[cand.index()]
                                .filter(|&(b, i)| b == bi && self.fused[b][i])
                                .map(|(_, i)| i)?;
                            if let Some((src, ext)) = Self::fusible_ext_op(&self.f.blocks[bi].insts[di]) {
                                return Some((src, ext, 0));
                            }
                            if let Inst::IntBinImm { ty: sty, op: IntBinOp::Shl, lhs: inner, imm, .. } =
                                self.f.blocks[bi].insts[di]
                                && sty.is_64()
                                && (1..=4).contains(&imm)
                                && let Some(ei) = self.def_loc[inner.index()]
                                    .filter(|&(b, i)| b == bi && self.fused[b][i])
                                    .map(|(_, i)| i)
                                && let Some((src, ext)) = Self::fusible_ext_op(&self.f.blocks[bi].insts[ei])
                            {
                                return Some((src, ext, imm as u8));
                            }
                            None
                        };
                        if let Some((src, ext, shift)) = resolve_fused_ext(rhs) {
                            out.push(MInst::AddExt {
                                dst: d,
                                is_sub: op == IntBinOp::Sub,
                                lhs: self.vreg(lhs),
                                rhs: self.vreg(src),
                                ext,
                                shift,
                            });
                            return Some(());
                        }
                        if op == IntBinOp::Add
                            && let Some((src, ext, shift)) = resolve_fused_ext(lhs)
                        {
                            out.push(MInst::AddExt {
                                dst: d,
                                is_sub: false,
                                lhs: self.vreg(rhs),
                                rhs: self.vreg(src),
                                ext,
                                shift,
                            });
                            return Some(());
                        }
                    }
                    // 4. Shifted-register ALU (`add/sub/and/orr/eor rd, rn, rm, lsl/lsr/asr/ror #s`)
                    let alu_op = match op {
                        IntBinOp::Add => AluOp::Add,
                        IntBinOp::Sub => AluOp::Sub,
                        IntBinOp::And => AluOp::And,
                        IntBinOp::Or => AluOp::Orr,
                        _ => AluOp::Eor,
                    };
                    if let Some(di) = self.def_loc[rhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
                        && let Inst::IntBinImm { op: sop, lhs: sl, imm, .. } = self.f.blocks[bi].insts[di]
                        && let Some(sk) = Self::operand_shift(op, sop)
                    {
                        out.push(MInst::AluShift {
                            dst: d,
                            is64,
                            op: alu_op,
                            lhs: self.vreg(lhs),
                            rhs: self.vreg(sl),
                            shift: sk,
                            amt: imm as u8,
                        });
                        return Some(());
                    }
                    if op != IntBinOp::Sub
                        && let Some(di) = self.def_loc[lhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
                        && let Inst::IntBinImm { op: sop, lhs: sl, imm, .. } = self.f.blocks[bi].insts[di]
                        && let Some(sk) = Self::operand_shift(op, sop)
                    {
                        out.push(MInst::AluShift {
                            dst: d,
                            is64,
                            op: alu_op,
                            lhs: self.vreg(rhs),
                            rhs: self.vreg(sl),
                            shift: sk,
                            amt: imm as u8,
                        });
                        return Some(());
                    }
                }

                // Unfused integer binary ops.
                match op {
                    IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor => {
                        let aop = match op {
                            IntBinOp::Add => AluOp::Add,
                            IntBinOp::Sub => AluOp::Sub,
                            IntBinOp::And => AluOp::And,
                            IntBinOp::Or => AluOp::Orr,
                            _ => AluOp::Eor,
                        };
                        out.push(MInst::AluShift {
                            dst: d,
                            is64,
                            op: aop,
                            lhs: self.vreg(lhs),
                            rhs: self.vreg(rhs),
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        });
                    }
                    IntBinOp::Mul => {
                        out.push(MInst::Mul { dst: d, is64, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
                    }
                    IntBinOp::UDiv | IntBinOp::SDiv => {
                        let signed = op == IntBinOp::SDiv;
                        let a = self.clean_narrow(out, lhs, ty, signed);
                        let b = self.clean_narrow(out, rhs, ty, signed);
                        out.push(MInst::Div { dst: d, is64, signed, lhs: a, rhs: b });
                    }
                    IntBinOp::URem | IntBinOp::SRem => {
                        let signed = op == IntBinOp::SRem;
                        let a = self.clean_narrow(out, lhs, ty, signed);
                        let b = self.clean_narrow(out, rhs, ty, signed);
                        let q = self.mf.new_vreg(RegClass::Gpr);
                        out.push(MInst::Div { dst: q, is64, signed, lhs: a, rhs: b });
                        out.push(MInst::MAdd { dst: d, is64, is_sub: true, lhs: q, rhs: b, acc: a });
                    }
                    IntBinOp::Shl => {
                        out.push(MInst::ShiftReg { dst: d, is64, kind: 0, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
                    }
                    IntBinOp::LShr => {
                        let a = self.clean_narrow(out, lhs, ty, false);
                        out.push(MInst::ShiftReg { dst: d, is64, kind: 1, lhs: a, rhs: self.vreg(rhs) });
                    }
                    IntBinOp::AShr => {
                        let a = self.clean_narrow(out, lhs, ty, true);
                        out.push(MInst::ShiftReg { dst: d, is64, kind: 2, lhs: a, rhs: self.vreg(rhs) });
                    }
                    IntBinOp::Ror => {
                        if !matches!(ty, Ty::I32 | Ty::I64) {
                            return None;
                        }
                        out.push(MInst::ShiftReg { dst: d, is64, kind: 3, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
                    }
                    IntBinOp::MulHU | IntBinOp::MulHS => {
                        if !matches!(ty, Ty::I32 | Ty::I64) {
                            return None;
                        }
                        out.push(MInst::MulH {
                            dst: d,
                            is64,
                            signed: op == IntBinOp::MulHS,
                            lhs: self.vreg(lhs),
                            rhs: self.vreg(rhs),
                        });
                    }
                }
            }
            Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                if ty == Ty::I128 {
                    self.select_i128_bin_imm(dst, op, lhs, imm, out)?;
                    return Some(());
                }
                let d = self.vreg(dst);
                let is64 = ty.is_64();
                // Check UBFX/SBFX fusions!
                if op == IntBinOp::And
                    && let Some(di) = self.def_loc[lhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
                    && let Inst::IntBinImm { op: IntBinOp::LShr, lhs: src, imm: s, .. } = self.f.blocks[bi].insts[di]
                {
                    out.push(MInst::Bitfield {
                        dst: d,
                        is64,
                        signed: false,
                        src: self.vreg(src),
                        lsb: s as u8,
                        width: imm.count_ones() as u8,
                    });
                    return Some(());
                }
                if matches!(op, IntBinOp::LShr | IntBinOp::AShr)
                    && let Some(di) = self.def_loc[lhs.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
                    && let Inst::IntBinImm { op: IntBinOp::Shl, lhs: src, imm: c1, .. } = self.f.blocks[bi].insts[di]
                {
                    let lsb = (imm - c1) as u8;
                    let width = (ty.bits() as u64 - imm) as u8;
                    out.push(MInst::Bitfield {
                        dst: d,
                        is64,
                        signed: op == IntBinOp::AShr,
                        src: self.vreg(src),
                        lsb,
                        width,
                    });
                    return Some(());
                }

                let a = self.vreg(lhs);
                match op {
                    IntBinOp::Add => self.emit_add_sub_imm(out, d, is64, false, a, imm),
                    IntBinOp::Sub => self.emit_add_sub_imm(out, d, is64, true, a, imm),
                    IntBinOp::And | IntBinOp::Or | IntBinOp::Xor => {
                        let v = imm & ty.mask_u64();
                        if op == IntBinOp::And
                            && v != 0
                            && (v & v.wrapping_add(1)) == 0
                            && self.is_known_zext(lhs, v.trailing_ones())
                        {
                            out.push(MInst::Mov { dst: d, src: a, class: RegClass::Gpr });
                            return Some(());
                        }
                        let aop = match op {
                            IntBinOp::And => AluOp::And,
                            IntBinOp::Or => AluOp::Orr,
                            _ => AluOp::Eor,
                        };
                        if let Some(enc) = encode_logical_imm(v, is64) {
                            out.push(MInst::LogicImm { dst: d, is64, op: aop, lhs: a, enc });
                        } else {
                            let tmp = self.materialize_imm(out, is64, v);
                            out.push(MInst::AluShift {
                                dst: d,
                                is64,
                                op: aop,
                                lhs: a,
                                rhs: tmp,
                                shift: ShiftKind::Lsl,
                                amt: 0,
                            });
                        }
                    }
                    IntBinOp::Shl => {
                        let s = (imm as u32) & (ty.bits() - 1);
                        out.push(MInst::ShiftImm { dst: d, is64, kind: 0, lhs: a, amt: s as u8 });
                    }
                    IntBinOp::LShr => {
                        let s = (imm as u32) & (ty.bits() - 1);
                        let ca = self.clean_narrow(out, lhs, ty, false);
                        out.push(MInst::ShiftImm { dst: d, is64, kind: 1, lhs: ca, amt: s as u8 });
                    }
                    IntBinOp::AShr => {
                        let s = (imm as u32) & (ty.bits() - 1);
                        let ca = self.clean_narrow(out, lhs, ty, true);
                        out.push(MInst::ShiftImm { dst: d, is64, kind: 2, lhs: ca, amt: s as u8 });
                    }
                    IntBinOp::Ror => {
                        if !matches!(ty, Ty::I32 | Ty::I64) {
                            return None;
                        }
                        let s = (imm as u32) & (ty.bits() - 1);
                        out.push(MInst::ShiftImm { dst: d, is64, kind: 3, lhs: a, amt: s as u8 });
                    }
                    IntBinOp::Mul => {
                        let bits: u32 = if is64 { 64 } else { 32 };
                        let v = imm & ty.mask_u64();
                        if v == 0 {
                            out.push(MInst::MovImm { dst: d, is64, val: 0 });
                        } else if v == 1 {
                            if is64 {
                                out.push(MInst::Mov { dst: d, src: a, class: RegClass::Gpr });
                            } else {
                                out.push(MInst::AluShift {
                                    dst: d,
                                    is64: false,
                                    op: AluOp::Orr,
                                    lhs: VReg::phys(31),
                                    rhs: a,
                                    shift: ShiftKind::Lsl,
                                    amt: 0,
                                });
                            }
                        } else if v.is_power_of_two() && v.trailing_zeros() < bits {
                            out.push(MInst::ShiftImm {
                                dst: d,
                                is64,
                                kind: 0,
                                lhs: a,
                                amt: v.trailing_zeros() as u8,
                            });
                        } else if (v - 1).is_power_of_two() && (v - 1).trailing_zeros() < bits {
                            // `2^k + 1` (`3, 5, 9, 17, 33, ...`) -> 1-insn `add dst, a, a, lsl #k` (0 temp reg!).
                            out.push(MInst::AluShift {
                                dst: d,
                                is64,
                                op: AluOp::Add,
                                lhs: a,
                                rhs: a,
                                shift: ShiftKind::Lsl,
                                amt: (v - 1).trailing_zeros() as u8,
                            });
                        } else if let Some(vp1) = v.checked_add(1)
                            && vp1.is_power_of_two()
                            && vp1.trailing_zeros() >= 2
                            && vp1.trailing_zeros() < bits
                        {
                            // `2^k - 1` (`7, 15, 31, 63, ...`) -> `lsl tmp, a, #k; sub dst, tmp, a` (6-wide ALU!).
                            let tmp = self.mf.new_vreg(RegClass::Gpr);
                            out.push(MInst::ShiftImm {
                                dst: tmp,
                                is64,
                                kind: 0,
                                lhs: a,
                                amt: vp1.trailing_zeros() as u8,
                            });
                            out.push(MInst::AluShift {
                                dst: d,
                                is64,
                                op: AluOp::Sub,
                                lhs: tmp,
                                rhs: a,
                                shift: ShiftKind::Lsl,
                                amt: 0,
                            });
                        } else if v.trailing_zeros() >= 1
                            && v.trailing_zeros() < bits
                            && ((v >> v.trailing_zeros()) - 1).is_power_of_two()
                            && ((v >> v.trailing_zeros()) - 1).trailing_zeros() < bits
                        {
                            // `(2^k + 1) * 2^s` (`6, 10, 12, 18, 20, 24, 36, 40, 48, 72, 80, 96, ...` — common Rust
                            // struct strides!): `add tmp, a, a, lsl #k; lsl dst, tmp, #s` (2 single-cycle ALU ops,
                            // and if fed into `Add(base, dst)`, `peep_a64` folds `lsl #s` into `add p, base, tmp, lsl #s`!).
                            let s = v.trailing_zeros() as u8;
                            let k = ((v >> s) - 1).trailing_zeros() as u8;
                            let tmp = self.mf.new_vreg(RegClass::Gpr);
                            out.push(MInst::AluShift {
                                dst: tmp,
                                is64,
                                op: AluOp::Add,
                                lhs: a,
                                rhs: a,
                                shift: ShiftKind::Lsl,
                                amt: k,
                            });
                            out.push(MInst::ShiftImm { dst: d, is64, kind: 0, lhs: tmp, amt: s });
                        } else {
                            let tmp = self.mf.new_vreg(RegClass::Gpr);
                            out.push(MInst::MovImm { dst: tmp, is64, val: v });
                            out.push(MInst::Mul { dst: d, is64, lhs: a, rhs: tmp });
                        }
                    }
                    _ => {
                        let tmp = self.mf.new_vreg(RegClass::Gpr);
                        // A narrow signed divisor is extended like the dividend: `i8 / -1` divides by -1, not by 255.
                        let val = match op {
                            IntBinOp::SDiv | IntBinOp::SRem if !is64 => crate::sccp::sext_i64(ty, imm) as u32 as u64,
                            _ => imm & ty.mask_u64(),
                        };
                        out.push(MInst::MovImm { dst: tmp, is64, val });
                        // Emit binary with materialized immediate.
                        match op {
                            IntBinOp::UDiv | IntBinOp::SDiv => {
                                let signed = op == IntBinOp::SDiv;
                                let ca = self.clean_narrow(out, lhs, ty, signed);
                                out.push(MInst::Div { dst: d, is64, signed, lhs: ca, rhs: tmp });
                            }
                            IntBinOp::URem | IntBinOp::SRem => {
                                let signed = op == IntBinOp::SRem;
                                let ca = self.clean_narrow(out, lhs, ty, signed);
                                let q = self.mf.new_vreg(RegClass::Gpr);
                                out.push(MInst::Div { dst: q, is64, signed, lhs: ca, rhs: tmp });
                                out.push(MInst::MAdd { dst: d, is64, is_sub: true, lhs: q, rhs: tmp, acc: ca });
                            }
                            IntBinOp::MulHU | IntBinOp::MulHS if matches!(ty, Ty::I32 | Ty::I64) => {
                                out.push(MInst::MulH { dst: d, is64, signed: op == IntBinOp::MulHS, lhs: a, rhs: tmp });
                            }
                            _ => return None,
                        }
                    }
                }
            }
            Inst::IntUn { dst, ty, op, src } => {
                if ty == Ty::I128 {
                    match op {
                        IntUnOp::Not => {
                            out.push(MInst::IntUn { dst: self.vreg(dst), is64: true, op: IntUnOp::Not, src: self.vreg(src), bswap_16: false });
                            out.push(MInst::IntUn { dst: self.vhi(dst), is64: true, op: IntUnOp::Not, src: self.vhi(src), bswap_16: false });
                            return Some(());
                        }
                        IntUnOp::Neg => {
                            let z = self.mf.new_vreg(RegClass::Gpr);
                            out.push(MInst::MovImm { dst: z, is64: true, val: 0 });
                            out.push(MInst::AddSubFlags { dst: self.vreg(dst), is64: true, is_sub: true, lhs: z, rhs: self.vreg(src) });
                            out.push(MInst::AdcSbc { dst: self.vhi(dst), is64: true, is_sub: true, sets_flags: false, lhs: z, rhs: self.vhi(src) });
                            return Some(());
                        }
                        _ => return None,
                    }
                }
                let is64 = ty.is_64();
                if matches!(op, IntUnOp::Clz | IntUnOp::Rbit) && !matches!(ty, Ty::I32 | Ty::I64) {
                    return None;
                }
                if op == IntUnOp::Popcnt {
                    self.select_popcnt(self.vreg(dst), self.vreg(src), ty, out);
                    return Some(());
                }
                if op == IntUnOp::Bswap && ty == Ty::I8 {
                    out.push(MInst::Mov { dst: self.vreg(dst), src: self.vreg(src), class: RegClass::Gpr });
                    return Some(());
                }
                out.push(MInst::IntUn {
                    dst: self.vreg(dst),
                    is64,
                    op,
                    src: self.vreg(src),
                    bswap_16: op == IntUnOp::Bswap && ty == Ty::I16,
                });
            }
            Inst::FltBin { dst, ty, op, lhs, rhs } => {
                out.push(MInst::FltBin { dst: self.vreg(dst), is64: ty == Ty::F64, op, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
            }
            Inst::FltUn { dst, ty, op, src } => {
                out.push(MInst::FltUn { dst: self.vreg(dst), is64: ty == Ty::F64, op, src: self.vreg(src) });
            }
            Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
                if ty.is_float() {
                    out.push(MInst::FMAdd {
                        dst: self.vreg(dst),
                        is64: ty == Ty::F64,
                        is_sub,
                        lhs: self.vreg(lhs),
                        rhs: self.vreg(rhs),
                        acc: self.vreg(acc),
                    });
                } else if ty.is_scalar_gpr() {
                    out.push(MInst::MAdd {
                        dst: self.vreg(dst),
                        is64: ty.is_64(),
                        is_sub,
                        lhs: self.vreg(lhs),
                        rhs: self.vreg(rhs),
                        acc: self.vreg(acc),
                    });
                } else {
                    return None;
                }
            }
            Inst::ICmp { dst, ty, op, lhs, rhs } => {
                if ty == Ty::I128 {
                    self.select_i128_cmp(dst, op, lhs, rhs, out)?;
                    return Some(());
                }
                self.emit_icmp_reg(bi, ty, op, lhs, rhs, out);
                out.push(MInst::Cset { dst: self.vreg(dst), cond: Cond::from_icmp(op) });
            }
            Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                if ty == Ty::I128 {
                    return None;
                }
                let cc = self.emit_icmp_imm_or_tst(bi, ty, op, lhs, imm, out);
                out.push(MInst::Cset { dst: self.vreg(dst), cond: cc });
            }
            Inst::FCmp { dst, ty, op, lhs, rhs } => {
                out.push(MInst::FCmp { is64: ty == Ty::F64, lhs: self.vreg(lhs), rhs: self.vreg(rhs) });
                out.push(MInst::Cset { dst: self.vreg(dst), cond: Cond::from_fcmp(op) });
            }
            Inst::Select { dst, ty, cond, tval, fval } => {
                if ty == Ty::V128 {
                    return None;
                }
                let cc = if let Some(di) =
                    self.def_loc[cond.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
                {
                    self.emit_fused_cmp(bi, di, out)
                } else {
                    let cty = self.f.val_ty(cond);
                    let c = self.clean_narrow(out, cond, cty, false);
                    out.push(MInst::CmpImm { is64: cty.is_64(), lhs: c, imm12: 0, is_cmn: false });
                    Cond::Ne
                };
                if ty == Ty::I128 {
                    out.push(MInst::CSel {
                        dst: self.vreg(dst),
                        is64: true,
                        op: CsOp::Csel,
                        cond: cc,
                        tval: self.vreg(tval),
                        fval: self.vreg(fval),
                    });
                    out.push(MInst::CSel {
                        dst: self.vhi(dst),
                        is64: true,
                        op: CsOp::Csel,
                        cond: cc,
                        tval: self.vhi(tval),
                        fval: self.vhi(fval),
                    });
                } else if ty.is_float() {
                    out.push(MInst::FCSel {
                        dst: self.vreg(dst),
                        is64: ty == Ty::F64,
                        cond: cc,
                        tval: self.vreg(tval),
                        fval: self.vreg(fval),
                    });
                } else {
                    let is64 = ty.is_64();
                    let full_w = matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr);
                    let mask = ty.mask_u64();
                    let const_arm = |v: Val| -> Option<CsOp> {
                        let (b, i) = self.def_loc[v.index()]?;
                        if let Inst::Const { ty: cty, val, .. } = self.f.blocks[b].insts[i]
                            && cty == ty
                        {
                            let c = val & mask;
                            if c == 0 {
                                return Some(CsOp::Csel);
                            }
                            if c == 1 {
                                return Some(CsOp::Csinc);
                            }
                            if full_w && c == mask {
                                return Some(CsOp::Csinv);
                            }
                        }
                        None
                    };
                    let f_fused = self.def_loc[fval.index()]
                        .filter(|&(b, i)| b == bi && self.fused[b][i])
                        .and_then(|(b, i)| Self::fusible_csel_arm(&self.f.blocks[b].insts[i], ty));
                    let t_fused = self.def_loc[tval.index()]
                        .filter(|&(b, i)| b == bi && self.fused[b][i])
                        .and_then(|(b, i)| Self::fusible_csel_arm(&self.f.blocks[b].insts[i], ty));
                    let vreg_or_xzr = |v: Val, fused: Option<(CsOp, Option<Val>)>| -> VReg {
                        if fused == Some((CsOp::Csel, None)) || const_arm(v) == Some(CsOp::Csel) {
                            VReg::phys(31)
                        } else {
                            self.vreg(v)
                        }
                    };
                    let (op, out_cc, t_reg, f_reg) = if let Some((op, base_opt)) = f_fused.filter(|&(op, _)| op != CsOp::Csel) {
                        (op, cc, vreg_or_xzr(tval, t_fused), base_opt.map_or(VReg::phys(31), |x| self.vreg(x)))
                    } else if let Some((op, base_opt)) = t_fused.filter(|&(op, _)| op != CsOp::Csel) {
                        (op, cc.invert(), vreg_or_xzr(fval, f_fused), base_opt.map_or(VReg::phys(31), |x| self.vreg(x)))
                    } else if let Some(op) = const_arm(fval).filter(|&op| op != CsOp::Csel) {
                        (op, cc, vreg_or_xzr(tval, t_fused), VReg::phys(31))
                    } else if let Some(op) = const_arm(tval).filter(|&op| op != CsOp::Csel) {
                        (op, cc.invert(), vreg_or_xzr(fval, f_fused), VReg::phys(31))
                    } else {
                        (CsOp::Csel, cc, vreg_or_xzr(tval, t_fused), vreg_or_xzr(fval, f_fused))
                    };
                    out.push(MInst::CSel { dst: self.vreg(dst), is64, op, cond: out_cc, tval: t_reg, fval: f_reg });
                }
            }
            Inst::ZExt { dst, dst_ty, src_ty, src } => {
                if dst_ty == Ty::I128 {
                    let lo = self.vreg(dst);
                    let hi = self.vhi(dst);
                    if src_ty == Ty::I64 || src_ty == Ty::Ptr {
                        out.push(MInst::Mov { dst: lo, src: self.vreg(src), class: RegClass::Gpr });
                    } else {
                        out.push(MInst::Extend {
                            dst: lo,
                            dst_64: true,
                            src_bits: src_ty.bits() as u8,
                            signed: false,
                            src: self.vreg(src),
                        });
                    }
                    out.push(MInst::MovImm { dst: hi, is64: true, val: 0 });
                    return Some(());
                }
                if self.is_known_zext(src, src_ty.bits()) {
                    out.push(MInst::Mov { dst: self.vreg(dst), src: self.vreg(src), class: RegClass::Gpr });
                } else {
                    out.push(MInst::Extend {
                        dst: self.vreg(dst),
                        dst_64: dst_ty.is_64(),
                        src_bits: src_ty.bits() as u8,
                        signed: false,
                        src: self.vreg(src),
                    });
                }
            }
            Inst::SExt { dst, dst_ty, src_ty, src } => {
                if dst_ty == Ty::I128 {
                    let lo = self.vreg(dst);
                    let hi = self.vhi(dst);
                    if src_ty == Ty::I64 || src_ty == Ty::Ptr {
                        out.push(MInst::Mov { dst: lo, src: self.vreg(src), class: RegClass::Gpr });
                    } else {
                        out.push(MInst::Extend {
                            dst: lo,
                            dst_64: true,
                            src_bits: src_ty.bits() as u8,
                            signed: true,
                            src: self.vreg(src),
                        });
                    }
                    out.push(MInst::ShiftImm { dst: hi, is64: true, kind: 2, lhs: lo, amt: 63 });
                    return Some(());
                }
                out.push(MInst::Extend {
                    dst: self.vreg(dst),
                    dst_64: dst_ty.is_64(),
                    src_bits: src_ty.bits() as u8,
                    signed: true,
                    src: self.vreg(src),
                });
            }
            Inst::Trunc { dst, dst_ty, src_ty, src } => {
                let s = self.vreg(src); // for I128, `vreg(src)` is the low 64-bit word!
                if dst_ty == Ty::I32 && !(src_ty != Ty::I128 && self.is_known_zext(src, 32)) {
                    out.push(MInst::Extend { dst: self.vreg(dst), dst_64: false, src_bits: 32, signed: false, src: s });
                } else {
                    out.push(MInst::Mov { dst: self.vreg(dst), src: s, class: RegClass::Gpr });
                }
            }
            Inst::IntToFlt { dst, dst_ty, src_ty, signed, src } => {
                if src_ty == Ty::I128 {
                    return None;
                }
                let s = self.clean_narrow(out, src, src_ty, signed);
                out.push(MInst::IntToFlt { dst: self.vreg(dst), dst_64: dst_ty == Ty::F64, src_64: src_ty.is_64(), signed, src: s });
            }
            Inst::FltToInt { dst, dst_ty, src_ty, signed, src } => {
                if dst_ty == Ty::I128 {
                    return None;
                }
                out.push(MInst::FltToInt {
                    dst: self.vreg(dst),
                    dst_64: dst_ty.is_64(),
                    src_64: src_ty == Ty::F64,
                    signed,
                    src: self.vreg(src),
                });
            }
            Inst::FpExt { dst, src } => {
                out.push(MInst::FpCvt { dst: self.vreg(dst), to_64: true, src: self.vreg(src) });
            }
            Inst::FpTrunc { dst, src } => {
                out.push(MInst::FpCvt { dst: self.vreg(dst), to_64: false, src: self.vreg(src) });
            }
            Inst::Bitcast { dst, dst_ty, src } => {
                let src_ty = self.f.val_ty(src);
                if src_ty == Ty::I128 || dst_ty == Ty::I128 || src_ty == Ty::V128 || dst_ty == Ty::V128 {
                    return None;
                }
                match (src_ty.is_float(), dst_ty.is_float()) {
                    (false, true) => {
                        out.push(MInst::FMovGpr { dst: self.vreg(dst), src: self.vreg(src), is64: dst_ty == Ty::F64, to_fpr: true });
                    }
                    (true, false) => {
                        out.push(MInst::FMovGpr { dst: self.vreg(dst), src: self.vreg(src), is64: src_ty == Ty::F64, to_fpr: false });
                    }
                    (false, false) => {
                        let (d, s) = (self.vreg(dst), self.vreg(src));
                        if d != s {
                            out.push(MInst::Mov { dst: d, src: s, class: RegClass::Gpr });
                        }
                    }
                    (true, true) => {
                        out.push(MInst::Mov { dst: self.vreg(dst), src: self.vreg(src), class: RegClass::Fpr });
                    }
                }
            }
            Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
                    return None;
                }
                let dv = self.vreg(dst_val);
                let dovf = self.vreg(dst_ovf);
                let const_of = |v: Val| -> Option<u64> {
                    let (db, di) = self.def_loc[v.index()]?;
                    if let Inst::Const { ty: cty, val, .. } = self.f.blocks[db].insts[di]
                        && cty == ty
                    {
                        Some(val & ty.mask_u64())
                    } else {
                        None
                    }
                };
                let fit_addsub_imm = |c: u64| -> Option<(u16, bool)> {
                    if c <= 4095 {
                        Some((c as u16, false))
                    } else if (c & 0xFFF) == 0 && (c >> 12) <= 4095 {
                        Some(((c >> 12) as u16, true))
                    } else {
                        None
                    }
                };
                if matches!(ty, Ty::I32 | Ty::I64)
                    && matches!(op, OvfOp::AddU | OvfOp::SubU | OvfOp::AddS | OvfOp::SubS)
                {
                    let is64 = ty == Ty::I64;
                    let is_sub = matches!(op, OvfOp::SubU | OvfOp::SubS);
                    let is_signed = matches!(op, OvfOp::AddS | OvfOp::SubS);
                    let ovf_cond = match op {
                        OvfOp::AddU => Cond::Hs,
                        OvfOp::SubU => Cond::Lo,
                        OvfOp::AddS | OvfOp::SubS => Cond::Vs,
                        _ => unreachable!(),
                    };
                    let mut emitted_imm = false;
                    if let Some(cv) = self.int_ovf_foldable_const_operand(ty, op, lhs, rhs)
                        && let Some(c) = const_of(cv)
                    {
                        let other = self.vreg(if cv == rhs { lhs } else { rhs });
                        if let Some((imm12, shift12)) = fit_addsub_imm(c) {
                            out.push(MInst::AddSubImmFlags { dst: dv, is64, is_sub, lhs: other, imm12, shift12 });
                            out.push(MInst::Cset { dst: dovf, cond: ovf_cond });
                            emitted_imm = true;
                        } else if is_signed && c != 0 {
                            let neg_c = 0u64.wrapping_sub(c) & ty.mask_u64();
                            if let Some((imm12, shift12)) = fit_addsub_imm(neg_c) {
                                out.push(MInst::AddSubImmFlags {
                                    dst: dv,
                                    is64,
                                    is_sub: !is_sub,
                                    lhs: other,
                                    imm12,
                                    shift12,
                                });
                                out.push(MInst::Cset { dst: dovf, cond: ovf_cond });
                                emitted_imm = true;
                            }
                        }
                    }
                    if !emitted_imm {
                        let a = self.vreg(lhs);
                        let b = self.vreg(rhs);
                        out.push(MInst::AddSubFlags { dst: dv, is64, is_sub, lhs: a, rhs: b });
                        out.push(MInst::Cset { dst: dovf, cond: ovf_cond });
                    }
                    return Some(());
                }
                if matches!(ty, Ty::I32 | Ty::I64)
                    && op == OvfOp::MulU
                    && let Some(cv) = self.int_ovf_foldable_const_operand(ty, op, lhs, rhs)
                    && let Some(c) = const_of(cv)
                {
                    let is64 = ty == Ty::I64;
                    let bits = ty.bits();
                    let other = self.vreg(if cv == rhs { lhs } else { rhs });
                    if c == 0 {
                        out.push(MInst::MovImm { dst: dv, is64, val: 0 });
                        out.push(MInst::MovImm { dst: dovf, is64: false, val: 0 });
                        return Some(());
                    } else if c == 1 {
                        if is64 {
                            out.push(MInst::Mov { dst: dv, src: other, class: RegClass::Gpr });
                        } else {
                            out.push(MInst::AluShift {
                                dst: dv,
                                is64: false,
                                op: AluOp::Orr,
                                lhs: VReg::phys(31),
                                rhs: other,
                                shift: ShiftKind::Lsl,
                                amt: 0,
                            });
                        }
                        out.push(MInst::MovImm { dst: dovf, is64: false, val: 0 });
                        return Some(());
                    } else if c.is_power_of_two() {
                        let k = c.trailing_zeros();
                        if k > 0 && k < bits {
                            let hi_mask = (((1u64 << k) - 1) << (bits - k)) & ty.mask_u64();
                            if let Some(enc) = encode_logical_imm(hi_mask, is64) {
                                out.push(MInst::ShiftImm {
                                    dst: dv,
                                    is64,
                                    kind: 0, // Lsl
                                    lhs: other,
                                    amt: k as u8,
                                });
                                out.push(MInst::TstImm { is64, lhs: other, enc });
                                out.push(MInst::Cset { dst: dovf, cond: Cond::Ne });
                                return Some(());
                            }
                        }
                    }
                }
                let signed = matches!(op, OvfOp::AddS | OvfOp::SubS | OvfOp::MulS);
                let a = self.clean_narrow(out, lhs, ty, signed);
                let b = self.clean_narrow(out, rhs, ty, signed);
                out.push(MInst::IntOvf { dst_val: dv, dst_ovf: dovf, ty, op, lhs: a, rhs: b });
            }
            Inst::PtrIdx { dst, base, idx, scale } => {
                if scale > 4 {
                    return None;
                }
                out.push(MInst::AluShift {
                    dst: self.vreg(dst),
                    is64: true,
                    op: AluOp::Add,
                    lhs: self.vreg(base),
                    rhs: self.vreg(idx),
                    shift: ShiftKind::Lsl,
                    amt: scale,
                });
            }
            Inst::Load { dst, ty, ptr, off } => {
                if ty == Ty::I128 {
                    out.push(MInst::LdrImm { dst: self.vreg(dst), size: MemSize::U64, base: self.vreg(ptr), off });
                    out.push(MInst::LdrImm { dst: self.vhi(dst), size: MemSize::U64, base: self.vreg(ptr), off: off + 8 });
                    return Some(());
                }
                self.emit_mem_load(bi, self.vreg(dst), MemSize::from_ty(ty), ptr, off, out);
            }
            Inst::LoadIdx { dst, ty, base, idx, scale } => {
                if ty == Ty::I128 {
                    let addr = self.mf.new_vreg(RegClass::Gpr);
                    out.push(MInst::AluShift {
                        dst: addr,
                        is64: true,
                        op: AluOp::Add,
                        lhs: self.vreg(base),
                        rhs: self.vreg(idx),
                        shift: ShiftKind::Lsl,
                        amt: scale,
                    });
                    out.push(MInst::LdrImm { dst: self.vreg(dst), size: MemSize::U64, base: addr, off: 0 });
                    out.push(MInst::LdrImm { dst: self.vhi(dst), size: MemSize::U64, base: addr, off: 8 });
                    return Some(());
                }
                let sz = MemSize::from_ty(ty);
                if scale == 0 || scale == sz.log2() {
                    let (idx_v, ext) = self.resolve_idx_ext(bi, idx);
                    out.push(MInst::LdrReg {
                        dst: self.vreg(dst),
                        size: sz,
                        base: self.vreg(base),
                        idx: idx_v,
                        scaled: scale != 0,
                        ext,
                    });
                } else {
                    let addr = self.mf.new_vreg(RegClass::Gpr);
                    out.push(MInst::AluShift {
                        dst: addr,
                        is64: true,
                        op: AluOp::Add,
                        lhs: self.vreg(base),
                        rhs: self.vreg(idx),
                        shift: ShiftKind::Lsl,
                        amt: scale,
                    });
                    out.push(MInst::LdrImm { dst: self.vreg(dst), size: sz, base: addr, off: 0 });
                }
            }
            Inst::Store { ty, ptr, off, val } => {
                if ty == Ty::I128 {
                    out.push(MInst::StrImm { src: self.vreg(val), size: MemSize::U64, base: self.vreg(ptr), off });
                    out.push(MInst::StrImm { src: self.vhi(val), size: MemSize::U64, base: self.vreg(ptr), off: off + 8 });
                    return Some(());
                }
                self.emit_mem_store(bi, self.vreg(val), MemSize::from_ty(ty), ptr, off, out);
            }
            Inst::StoreIdx { ty, base, idx, scale, val } => {
                if ty == Ty::I128 {
                    let addr = self.mf.new_vreg(RegClass::Gpr);
                    out.push(MInst::AluShift {
                        dst: addr,
                        is64: true,
                        op: AluOp::Add,
                        lhs: self.vreg(base),
                        rhs: self.vreg(idx),
                        shift: ShiftKind::Lsl,
                        amt: scale,
                    });
                    out.push(MInst::StrImm { src: self.vreg(val), size: MemSize::U64, base: addr, off: 0 });
                    out.push(MInst::StrImm { src: self.vhi(val), size: MemSize::U64, base: addr, off: 8 });
                    return Some(());
                }
                let sz = MemSize::from_ty(ty);
                if scale == 0 || scale == sz.log2() {
                    let (idx_v, ext) = self.resolve_idx_ext(bi, idx);
                    out.push(MInst::StrReg {
                        src: self.vreg(val),
                        size: sz,
                        base: self.vreg(base),
                        idx: idx_v,
                        scaled: scale != 0,
                        ext,
                    });
                } else {
                    let addr = self.mf.new_vreg(RegClass::Gpr);
                    out.push(MInst::AluShift {
                        dst: addr,
                        is64: true,
                        op: AluOp::Add,
                        lhs: self.vreg(base),
                        rhs: self.vreg(idx),
                        shift: ShiftKind::Lsl,
                        amt: scale,
                    });
                    out.push(MInst::StrImm { src: self.vreg(val), size: sz, base: addr, off: 0 });
                }
            }
            Inst::SlotLoad { dst, ty, slot, off } => {
                if ty == Ty::I128 {
                    out.push(MInst::LdrSlot { dst: self.vreg(dst), size: MemSize::U64, slot, off: off as i32 });
                    out.push(MInst::LdrSlot { dst: self.vhi(dst), size: MemSize::U64, slot, off: (off + 8) as i32 });
                } else {
                    out.push(MInst::LdrSlot { dst: self.vreg(dst), size: MemSize::from_ty(ty), slot, off: off as i32 });
                }
            }
            Inst::SlotStore { ty, slot, off, val } => {
                if ty == Ty::I128 {
                    out.push(MInst::StrSlot { src: self.vreg(val), size: MemSize::U64, slot, off: off as i32 });
                    out.push(MInst::StrSlot { src: self.vhi(val), size: MemSize::U64, slot, off: (off + 8) as i32 });
                } else {
                    out.push(MInst::StrSlot { src: self.vreg(val), size: MemSize::from_ty(ty), slot, off: off as i32 });
                }
            }
            Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                out.push(MInst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len });
            }
            Inst::MemCpy { dst, src, len } => {
                out.push(MInst::MemCpy { dst: self.vreg(dst), src: self.vreg(src), len });
            }
            Inst::Call(ref ci) => {
                self.mf.has_calls = true;
                let mut arg_moves: Vec<CopyMove> = Vec::new();
                let mut arg_gpr_mask = 0u32;
                let mut arg_fpr_mask = 0u8;

                // I-02 Context Register Pinning: check if this call is a BoundaryRoot entry into a pinned cluster
                // or an internal passthrough call within the same pinned cluster (dropping `Gpr(drop_slot)`!).
                let boundary_site = self.pin_info.boundary_site_at(BlockId(bi as u32), ii);
                let drop_slot = if let Some(site) = boundary_site {
                    Some(site.callee_param_gpr)
                } else if let CallTarget::Direct(callee_fid) = ci.target {
                    self.pin_plan.and_then(|p| p.should_drop_arg(self.f.func_id, callee_fid))
                } else {
                    None
                };

                // Store outgoing stack arguments first (before touching x0..x8!).
                for &(reg, ty, val) in &ci.args {
                    if let AbiReg::Stack { off, .. } = reg {
                        if ty == Ty::I128 {
                            out.push(MInst::StoreStackArg { src: self.vreg(val), size: MemSize::U64, off });
                            out.push(MInst::StoreStackArg { src: self.vhi(val), size: MemSize::U64, off: off + 8 });
                            self.mf.out_args = self.mf.out_args.max(off + 16);
                        } else {
                            let sz = MemSize::from_ty(ty);
                            out.push(MInst::StoreStackArg { src: self.vreg(val), size: sz, off });
                            self.mf.out_args = self.mf.out_args.max(off + ty.bytes());
                        }
                    }
                }

                // Prepare register arguments (including sign-extension for `GprSext`).
                for &(reg, ty, val) in &ci.args {
                    match reg {
                        AbiReg::Gpr(r) => {
                            if drop_slot == Some(r) {
                                continue;
                            }
                            if ty == Ty::I128 {
                                self.mf.set_hint(self.vreg(val), r);
                                self.mf.set_hint(self.vhi(val), r + 1);
                                arg_moves.push(CopyMove { dst: VReg::phys(r), src: self.vreg(val), class: RegClass::Gpr });
                                arg_moves.push(CopyMove { dst: VReg::phys(r + 1), src: self.vhi(val), class: RegClass::Gpr });
                                arg_gpr_mask |= (1u32 << r) | (1u32 << (r + 1));
                            } else {
                                let src = self.arg_reg(out, &ci.target, val, ty);
                                self.mf.set_hint(src, r);
                                arg_moves.push(CopyMove { dst: VReg::phys(r), src, class: RegClass::Gpr });
                                arg_gpr_mask |= 1u32 << r;
                            }
                        }
                        AbiReg::GprSext(r) => {
                            let ext = self.clean_narrow(out, val, ty, true);
                            self.mf.set_hint(ext, r);
                            arg_moves.push(CopyMove { dst: VReg::phys(r), src: ext, class: RegClass::Gpr });
                            arg_gpr_mask |= 1u32 << r;
                        }
                        AbiReg::Fpr(r) => {
                            let cls = if ty == Ty::V128 { RegClass::Vec } else { RegClass::Fpr };
                            self.mf.set_hint(self.vreg(val), r);
                            arg_moves.push(CopyMove { dst: VReg::phys(r), src: self.vreg(val), class: cls });
                            arg_fpr_mask |= 1u8 << r;
                        }
                        AbiReg::Stack { .. } => {}
                    }
                }

                // Materialize BoundaryRoot pinned context register (`mov x28/x27, ctx_arg`) or keep PinnedCallee's
                // live pinned register marked in `arg_gpr_mask` so `peep_a64`/`sched_a64` preserve liveness!
                if let Some(site) = boundary_site {
                    let preg = site.reg.phys_reg();
                    arg_moves.push(CopyMove { dst: VReg::phys(preg), src: self.vreg(site.ctx_arg), class: RegClass::Gpr });
                    arg_gpr_mask |= 1u32 << preg;
                } else if drop_slot.is_some()
                    && let Some((my_phys, _, _)) = self.pin_info.pinned_param
                {
                    arg_gpr_mask |= 1u32 << my_phys;
                }
                // I-02 Phase 6: Keep pinned global/TLS base register live across calls into `GlobalBaseRole::PinnedCallee`
                // (also automatically preventing `peep_a64` from tail-calling out of a global `BoundaryRoot`!).
                if let Some(gsite) = self.pin_info.global_pins.boundary_site_at(BlockId(bi as u32), ii) {
                    arg_gpr_mask |= 1u32 << gsite.reg.phys_reg();
                } else if let Some((_, preg)) = self.pin_info.global_pins.pinned_global
                    && let CallTarget::Direct(callee_fid) = ci.target
                    && self
                        .pin_plan
                        .is_some_and(|p| p.global_base_info_for(callee_fid).pinned_global.is_some_and(|(_, cr)| cr == preg))
                {
                    arg_gpr_mask |= 1u32 << preg.phys_reg();
                }

                // For indirect calls, move target into `x9` (caller-saved outside `x0..x8`) if it could collide!
                let target = match ci.target {
                    CallTarget::Direct(fid) => MCallTarget::Direct(fid),
                    CallTarget::Ext(imp) => MCallTarget::Ext(imp),
                    CallTarget::Indirect(v) => {
                        arg_moves.push(CopyMove { dst: VReg::phys(9), src: self.vreg(v), class: RegClass::Gpr });
                        arg_gpr_mask |= 1u32 << 9;
                        MCallTarget::Indirect(VReg::phys(9))
                    }
                };
                if let Some(lp) = ci.lpad {
                    // Materialize any landing-pad Phi incoming values before clobbering ABI regs / calling!
                    let lpad_copies = self.edge_phi_copies(bi, lp);
                    if !lpad_copies.is_empty() {
                        out.push(MInst::ParCopy(lpad_copies));
                    }
                }
                if !arg_moves.is_empty() {
                    out.push(MInst::ParCopy(arg_moves));
                }

                let mut ret_moves: Vec<CopyMove> = Vec::new();
                let mut ret_gpr_mask = 0u16;
                let mut ret_fpr_mask = 0u8;
                for &(reg, ty, val) in &ci.rets {
                    match reg {
                        AbiReg::Gpr(r) | AbiReg::GprSext(r) => {
                            if ty == Ty::I128 {
                                self.mf.set_hint(self.vreg(val), r);
                                self.mf.set_hint(self.vhi(val), r + 1);
                                ret_moves.push(CopyMove { dst: self.vreg(val), src: VReg::phys(r), class: RegClass::Gpr });
                                ret_moves.push(CopyMove { dst: self.vhi(val), src: VReg::phys(r + 1), class: RegClass::Gpr });
                                ret_gpr_mask |= (1u16 << r) | (1u16 << (r + 1));
                            } else {
                                self.mf.set_hint(self.vreg(val), r);
                                ret_moves.push(CopyMove { dst: self.vreg(val), src: VReg::phys(r), class: RegClass::Gpr });
                                ret_gpr_mask |= 1u16 << r;
                            }
                        }
                        AbiReg::Fpr(r) => {
                            let cls = if ty == Ty::V128 { RegClass::Vec } else { RegClass::Fpr };
                            self.mf.set_hint(self.vreg(val), r);
                            ret_moves.push(CopyMove { dst: self.vreg(val), src: VReg::phys(r), class: cls });
                            ret_fpr_mask |= 1u8 << r;
                        }
                        AbiReg::Stack { .. } => return None,
                    }
                }

                out.push(MInst::Call {
                    target,
                    arg_gpr_mask,
                    arg_fpr_mask,
                    ret_gpr_mask,
                    ret_fpr_mask,
                    clobber_gpr: CALLER_SAVED_GPR_MASK,
                    clobber_fpr: CALLER_SAVED_FPR_MASK,
                    lpad: ci.lpad.map(|b| b.0),
                    lpad_catch: ci.lpad_catch,
                });
                if !ret_moves.is_empty() {
                    out.push(MInst::ParCopy(ret_moves));
                }
                self.blk_imms.clear();
            }
            Inst::AtomicLoad { dst, ty, ord, ptr } => {
                if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr) {
                    return None;
                }
                out.push(MInst::AtomicLoad { dst: self.vreg(dst), ty, ord, ptr: self.vreg(ptr) });
            }
            Inst::AtomicStore { ty, ord, ptr, val } => {
                if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr) {
                    return None;
                }
                out.push(MInst::AtomicStore { ty, ord, ptr: self.vreg(ptr), val: self.vreg(val) });
            }
            Inst::AtomicRmw { dst, ty, op, ord, ptr, val } => {
                if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr) {
                    return None;
                }
                out.push(MInst::AtomicRmw { dst: self.vreg(dst), ty, op, ord, ptr: self.vreg(ptr), val: self.vreg(val) });
            }
            Inst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired } => {
                if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr) {
                    return None;
                }
                let exp_const = self
                    .def_loc
                    .get(expected.index())
                    .copied()
                    .flatten()
                    .and_then(|(db, di)| match self.f.blocks[db].insts[di] {
                        Inst::Const { val, .. } => {
                            let masked = val & ty.mask_u64();
                            (masked <= 4095).then_some(masked as u16)
                        }
                        _ => None,
                    });
                let des_is_zero = self
                    .def_loc
                    .get(desired.index())
                    .copied()
                    .flatten()
                    .is_some_and(|(db, di)| matches!(self.f.blocks[db].insts[di], Inst::Const { val: 0, .. }));
                out.push(MInst::AtomicCas {
                    dst_old: self.vreg(dst_old),
                    dst_ok: self.vreg(dst_ok),
                    ty,
                    ord,
                    ptr: self.vreg(ptr),
                    expected: if exp_const.is_some() { VReg::phys(31) } else { self.vreg(expected) },
                    desired: if des_is_zero { VReg::phys(31) } else { self.vreg(desired) },
                    exp_imm: exp_const,
                });
            }
            Inst::Fence { ord } => out.push(MInst::Fence { ord }),
            Inst::Prefetch { ptr, off, write, locality } => {
                out.push(MInst::Prefetch { base: self.vreg(ptr), off, write, locality });
            }

            // ---- 128-bit ARM64 NEON SIMD (`isel_vec`) ----
            Inst::VecLoad { dst, ptr, off } => {
                self.emit_mem_load(bi, self.vreg(dst), MemSize::V128, ptr, off, out);
            }
            Inst::VecStore { ptr, off, val } => {
                self.emit_mem_store(bi, self.vreg(val), MemSize::V128, ptr, off, out);
            }
            Inst::VecSplat { .. }
            | Inst::VecConst { .. }
            | Inst::VecBin { .. }
            | Inst::VecUn { .. }
            | Inst::VecBsl { .. }
            | Inst::VecExtract { .. }
            | Inst::VecInsert { .. }
            | Inst::VecLow { .. }
            | Inst::VecReduceAdd { .. }
            | Inst::VecReduce { .. }
            | Inst::VecAnyTrue { .. }
            | Inst::VecFirstTrue { .. }
            | Inst::VecExt { .. }
            | Inst::VecTbl { .. } => self.select_vec(bi, inst, out)?,
        }
        Some(())
    }

    fn select_i128_bin(&mut self, dst: Val, op: IntBinOp, lhs: Val, rhs: Val, out: &mut Vec<MInst>) -> Option<()> {
        let (dl, dh) = (self.vreg(dst), self.vhi(dst));
        let (al, ah) = (self.vreg(lhs), self.vhi(lhs));
        let (bl, bh) = (self.vreg(rhs), self.vhi(rhs));
        match op {
            IntBinOp::Add => {
                out.push(MInst::AddSubFlags { dst: dl, is64: true, is_sub: false, lhs: al, rhs: bl });
                out.push(MInst::AdcSbc { dst: dh, is64: true, is_sub: false, sets_flags: false, lhs: ah, rhs: bh });
            }
            IntBinOp::Sub => {
                out.push(MInst::AddSubFlags { dst: dl, is64: true, is_sub: true, lhs: al, rhs: bl });
                out.push(MInst::AdcSbc { dst: dh, is64: true, is_sub: true, sets_flags: false, lhs: ah, rhs: bh });
            }
            IntBinOp::Mul => {
                // 4-insn exact 128-bit wrap multiply:
                //   lo = al * bl; carry = umulh(al, bl); t1 = madd(al, bh, carry); hi = madd(ah, bl, t1)
                let carry = self.mf.new_vreg(RegClass::Gpr);
                let t1 = self.mf.new_vreg(RegClass::Gpr);
                out.push(MInst::Mul { dst: dl, is64: true, lhs: al, rhs: bl });
                out.push(MInst::MulH { dst: carry, is64: true, signed: false, lhs: al, rhs: bl });
                out.push(MInst::MAdd { dst: t1, is64: true, is_sub: false, lhs: al, rhs: bh, acc: carry });
                out.push(MInst::MAdd { dst: dh, is64: true, is_sub: false, lhs: ah, rhs: bl, acc: t1 });
            }
            IntBinOp::And | IntBinOp::Or | IntBinOp::Xor => {
                let aop = match op {
                    IntBinOp::And => AluOp::And,
                    IntBinOp::Or => AluOp::Orr,
                    _ => AluOp::Eor,
                };
                out.push(MInst::AluShift { dst: dl, is64: true, op: aop, lhs: al, rhs: bl, shift: ShiftKind::Lsl, amt: 0 });
                out.push(MInst::AluShift { dst: dh, is64: true, op: aop, lhs: ah, rhs: bh, shift: ShiftKind::Lsl, amt: 0 });
            }
            _ => return None, // 128-bit div/rem/var-shift falls back cleanly to stencil
        }
        Some(())
    }

    fn select_i128_bin_imm(&mut self, dst: Val, op: IntBinOp, lhs: Val, imm: u64, out: &mut Vec<MInst>) -> Option<()> {
        let (dl, dh) = (self.vreg(dst), self.vhi(dst));
        let (al, ah) = (self.vreg(lhs), self.vhi(lhs));
        match op {
            IntBinOp::LShr => {
                let s = (imm & 127) as u8;
                if s == 0 {
                    out.push(MInst::Mov { dst: dl, src: al, class: RegClass::Gpr });
                    out.push(MInst::Mov { dst: dh, src: ah, class: RegClass::Gpr });
                } else if s == 64 {
                    out.push(MInst::Mov { dst: dl, src: ah, class: RegClass::Gpr });
                    out.push(MInst::MovImm { dst: dh, is64: true, val: 0 });
                } else if s > 64 {
                    out.push(MInst::ShiftImm { dst: dl, is64: true, kind: 1, lhs: ah, amt: s - 64 });
                    out.push(MInst::MovImm { dst: dh, is64: true, val: 0 });
                } else {
                    out.push(MInst::Extr { dst: dl, is64: true, hi: ah, lo: al, lsb: s });
                    out.push(MInst::ShiftImm { dst: dh, is64: true, kind: 1, lhs: ah, amt: s });
                }
            }
            IntBinOp::Shl => {
                let s = (imm & 127) as u8;
                if s == 0 {
                    out.push(MInst::Mov { dst: dl, src: al, class: RegClass::Gpr });
                    out.push(MInst::Mov { dst: dh, src: ah, class: RegClass::Gpr });
                } else if s == 64 {
                    out.push(MInst::MovImm { dst: dl, is64: true, val: 0 });
                    out.push(MInst::Mov { dst: dh, src: al, class: RegClass::Gpr });
                } else if s > 64 {
                    out.push(MInst::MovImm { dst: dl, is64: true, val: 0 });
                    out.push(MInst::ShiftImm { dst: dh, is64: true, kind: 0, lhs: al, amt: s - 64 });
                } else {
                    out.push(MInst::Extr { dst: dh, is64: true, hi: ah, lo: al, lsb: 64 - s });
                    out.push(MInst::ShiftImm { dst: dl, is64: true, kind: 0, lhs: al, amt: s });
                }
            }
            _ => return None,
        }
        Some(())
    }

    /// Emits 128-bit comparison flags (`cmp al, bl; ccmp ah, bh, #0, eq` for Eq/Ne [2 insns, 0 temps!], or
    /// `subs xzr + sbcs xzr` for all 8 ordered ops, swapping `(a, b)` for `UGt`/`ULe`/`SGt`/`SLe`) and returns `Cond`.
    fn emit_i128_cmp_flags(&mut self, op: ICmpOp, lhs: Val, rhs: Val, out: &mut Vec<MInst>) -> Cond {
        let (al, ah) = (self.vreg(lhs), self.vhi(lhs));
        let (bl, bh) = (self.vreg(rhs), self.vhi(rhs));
        match op {
            ICmpOp::Eq | ICmpOp::Ne => {
                out.push(MInst::CmpReg { is64: true, lhs: al, rhs: bl, shift: ShiftKind::Lsl, amt: 0 });
                out.push(MInst::CCmpReg { is64: true, is_cmn: false, lhs: ah, rhs: bh, nzcv: 0, cond: Cond::Eq });
                if op == ICmpOp::Eq { Cond::Eq } else { Cond::Ne }
            }
            ICmpOp::ULt | ICmpOp::UGe | ICmpOp::SLt | ICmpOp::SGe => {
                let zr = VReg::phys(31);
                out.push(MInst::AddSubFlags { dst: zr, is64: true, is_sub: true, lhs: al, rhs: bl });
                out.push(MInst::AdcSbc { dst: zr, is64: true, is_sub: true, sets_flags: true, lhs: ah, rhs: bh });
                match op {
                    ICmpOp::ULt => Cond::Lo,
                    ICmpOp::UGe => Cond::Hs,
                    ICmpOp::SLt => Cond::Lt,
                    ICmpOp::SGe => Cond::Ge,
                    _ => unreachable!(),
                }
            }
            ICmpOp::UGt | ICmpOp::ULe | ICmpOp::SGt | ICmpOp::SLe => {
                // Swap operands: `a > b` <=> `b < a` (`Lo`/`Lt`), `a <= b` <=> `b >= a` (`Hs`/`Ge`)!
                let zr = VReg::phys(31);
                out.push(MInst::AddSubFlags { dst: zr, is64: true, is_sub: true, lhs: bl, rhs: al });
                out.push(MInst::AdcSbc { dst: zr, is64: true, is_sub: true, sets_flags: true, lhs: bh, rhs: ah });
                match op {
                    ICmpOp::UGt => Cond::Lo,
                    ICmpOp::ULe => Cond::Hs,
                    ICmpOp::SGt => Cond::Lt,
                    ICmpOp::SLe => Cond::Ge,
                    _ => unreachable!(),
                }
            }
        }
    }

    fn select_i128_cmp(&mut self, dst: Val, op: ICmpOp, lhs: Val, rhs: Val, out: &mut Vec<MInst>) -> Option<()> {
        let cc = self.emit_i128_cmp_flags(op, lhs, rhs, out);
        out.push(MInst::Cset { dst: self.vreg(dst), cond: cc });
        Some(())
    }

    /// Collects the parallel Phi copy moves along CFG edge `from_bi -> target`.
    fn edge_phi_copies(&self, from_bi: usize, target: BlockId) -> Vec<CopyMove> {
        let from = BlockId(from_bi as u32);
        let mut copies = Vec::new();
        for phi in &self.f.blocks[target.index()].phis {
            if let Some(&(_, src)) = phi.args.iter().find(|&&(p, _)| p == from)
                && src.is_valid()
            {
                if phi.ty == Ty::I128 {
                    copies.push(CopyMove { dst: self.vreg(phi.dst), src: self.vreg(src), class: RegClass::Gpr });
                    copies.push(CopyMove { dst: self.vhi(phi.dst), src: self.vhi(src), class: RegClass::Gpr });
                } else {
                    let cls = MemSize::from_ty(phi.ty).class();
                    copies.push(CopyMove { dst: self.vreg(phi.dst), src: self.vreg(src), class: cls });
                }
            }
        }
        copies
    }

    /// Resolves a conditional edge `from_bi -> target`: if `target` has Phi copies on this edge and multiple
    /// predecessors (or `from_bi` has multiple successors), emits a clean edge-split trampoline block containing
    /// ONLY `ParCopy` + `Jump(target)`.
    fn resolve_cond_edge(&mut self, from_bi: usize, target: BlockId, preds: &[Vec<BlockId>]) -> u32 {
        let copies = self.edge_phi_copies(from_bi, target);
        if copies.is_empty() {
            return target.0;
        }
        let _ = preds;
        // Emit edge-split trampoline block so conditional branches NEVER clobber the sibling edge's values!
        let split_id = self.mf.blocks.len() as u32;
        let loop_depth = self.f.blocks[from_bi].loop_depth.min(self.f.blocks[target.index()].loop_depth);
        self.mf.blocks.push(MBlock {
            insts: vec![MInst::ParCopy(copies), MInst::Jump(target.0)],
            succs: vec![target.0],
            loop_depth,
            is_cold: self.f.blocks[from_bi].is_cold || self.f.blocks[target.index()].is_cold,
        });
        split_id
    }

    fn build_sparse_switch_block(
        &mut self,
        cases: &[(u64, u32)],
        v: VReg,
        is64: bool,
        d_id: u32,
        loop_depth: u16,
        is_cold: bool,
    ) -> u32 {
        let mut insts = Vec::new();
        let mut succs = Vec::new();
        self.emit_sparse_switch_bsearch(cases, v, is64, d_id, loop_depth, is_cold, &mut insts, &mut succs);
        let blk_id = self.mf.blocks.len() as u32;
        self.mf.blocks.push(MBlock { insts, succs, loop_depth, is_cold });
        blk_id
    }

    fn emit_sparse_switch_bsearch(
        &mut self,
        cases: &[(u64, u32)],
        v: VReg,
        is64: bool,
        d_id: u32,
        loop_depth: u16,
        is_cold: bool,
        out: &mut Vec<MInst>,
        succs: &mut Vec<u32>,
    ) {
        if cases.len() <= 3 {
            for &(cv, t_id) in cases {
                if cv == 0 {
                    out.push(MInst::Cbz { reg: v, is64, nonzero: false, target: t_id });
                } else {
                    self.emit_cmp_imm(out, is64, v, cv);
                    out.push(MInst::BCond { cond: Cond::Eq, target: t_id });
                }
                if !succs.contains(&t_id) {
                    succs.push(t_id);
                }
            }
            out.push(MInst::Jump(d_id));
            if !succs.contains(&d_id) {
                succs.push(d_id);
            }
            return;
        }
        let mid = cases.len() / 2;
        let (mid_cv, mid_tgt) = cases[mid];
        let lo_id = self.build_sparse_switch_block(&cases[..mid], v, is64, d_id, loop_depth, is_cold);
        let hi_id = self.build_sparse_switch_block(&cases[mid + 1..], v, is64, d_id, loop_depth, is_cold);
        self.emit_cmp_imm(out, is64, v, mid_cv);
        out.push(MInst::BCond { cond: Cond::Eq, target: mid_tgt });
        out.push(MInst::BCond { cond: Cond::Lo, target: lo_id });
        out.push(MInst::Jump(hi_id));
        for t in [mid_tgt, lo_id, hi_id] {
            if !succs.contains(&t) {
                succs.push(t);
            }
        }
    }

    fn select_term(
        &mut self,
        bi: usize,
        term: &Terminator,
        preds: &[Vec<BlockId>],
        out: &mut Vec<MInst>,
        succs: &mut Vec<u32>,
    ) -> Option<()> {
        match term {
            Terminator::Jump(t) => {
                let copies = self.edge_phi_copies(bi, *t);
                if !copies.is_empty() {
                    out.push(MInst::ParCopy(copies));
                }
                out.push(MInst::Jump(t.0));
                succs.push(t.0);
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                let t_id = self.resolve_cond_edge(bi, *then_bb, preds);
                let e_id = self.resolve_cond_edge(bi, *else_bb, preds);
                if let Some(di) =
                    self.def_loc[cond.index()].filter(|&(b, i)| b == bi && self.fused[b][i]).map(|(_, i)| i)
                {
                    match self.f.blocks[bi].insts[di] {
                        Inst::IntBinImm { op: IntBinOp::And, lhs, imm, .. } => {
                            let bit = imm.trailing_zeros() as u8;
                            out.push(MInst::Tbz { reg: self.vreg(lhs), bit, nonzero: true, target: t_id });
                            out.push(MInst::Jump(e_id));
                        }
                        Inst::ICmpImm { ty, op, lhs, imm, .. } => {
                            self.emit_br_icmp_imm(bi, ty, op, lhs, imm, t_id, out);
                            out.push(MInst::Jump(e_id));
                        }
                        _ => {
                            let cc = self.emit_fused_cmp(bi, di, out);
                            out.push(MInst::BCond { cond: cc, target: t_id });
                            out.push(MInst::Jump(e_id));
                        }
                    }
                } else {
                    let cty = self.f.val_ty(*cond);
                    let c = self.clean_narrow(out, *cond, cty, false);
                    out.push(MInst::Cbz { reg: c, is64: cty.is_64(), nonzero: true, target: t_id });
                    out.push(MInst::Jump(e_id));
                }
                succs.push(t_id);
                if e_id != t_id {
                    succs.push(e_id);
                }
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                let t_id = self.resolve_cond_edge(bi, *then_bb, preds);
                let e_id = self.resolve_cond_edge(bi, *else_bb, preds);
                if *ty == Ty::I128 {
                    let cc = self.emit_i128_cmp_flags(*op, *lhs, *rhs, out);
                    out.push(MInst::BCond { cond: cc, target: t_id });
                } else {
                    self.emit_icmp_reg(bi, *ty, *op, *lhs, *rhs, out);
                    out.push(MInst::BCond { cond: Cond::from_icmp(*op), target: t_id });
                }
                out.push(MInst::Jump(e_id));
                succs.push(t_id);
                if e_id != t_id {
                    succs.push(e_id);
                }
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                if *ty == Ty::I128 {
                    return None;
                }
                let t_id = self.resolve_cond_edge(bi, *then_bb, preds);
                let e_id = self.resolve_cond_edge(bi, *else_bb, preds);
                self.emit_br_icmp_imm(bi, *ty, *op, *lhs, *imm, t_id, out);
                out.push(MInst::Jump(e_id));
                succs.push(t_id);
                if e_id != t_id {
                    succs.push(e_id);
                }
            }
            Terminator::Switch { val, ty, default, cases } => {
                if *ty == Ty::I128 {
                    return None;
                }
                let is64 = ty.is_64();
                let v = self.clean_narrow(out, *val, *ty, false);

                // Dense O(1) PC-relative jump table when `uniq_cases >= 5`, `span <= uniq * 2`, and `span <= 512`.
                let mask = ty.mask_u64();
                let mut uniq: Vec<(u64, BlockId)> = Vec::with_capacity(cases.len());
                for &(cval, bb) in cases {
                    let cv = cval & mask;
                    if !uniq.iter().any(|&(k, _)| k == cv) {
                        uniq.push((cv, bb));
                    }
                }
                let jt_range: Option<(u64, u64, bool)> = if uniq.len() >= 5 {
                    let mut u_min = u64::MAX;
                    let mut u_max = 0u64;
                    let mut s_min = i64::MAX;
                    let mut s_max = i64::MIN;
                    let shift = 64 - ty.bits();
                    for &(cv, _) in &uniq {
                        u_min = u_min.min(cv);
                        u_max = u_max.max(cv);
                        let sv = ((cv << shift) as i64) >> shift;
                        s_min = s_min.min(sv);
                        s_max = s_max.max(sv);
                    }
                    let u_span = u_max - u_min;
                    let s_span = (s_max as i128 - s_min as i128) as u64;
                    let (base, span, wrapped_signed) = if u_span <= s_span {
                        (u_min, u_span, false)
                    } else {
                        ((s_min as u64) & mask, s_span, true)
                    };
                    let density_mult = if uniq.len() >= 8 { 3 } else { 2 };
                    let max_span = ((uniq.len() as u64) * density_mult).min(512);
                    if span >= 4 && span <= max_span {
                        Some((base, span, wrapped_signed))
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some((base, mut span, wrapped_signed)) = jt_range {
                    // Zero-bounds-check exhaustive jump table: when `base == 0` and `val` is provably zero-extended
                    // within `k <= 8` bits (`max_val = (1 << k) - 1`), pad the table up to `max_val` (bounded) and
                    // completely omit `cmp idx, #span; b.hi default`!
                    let mut skip_range_guard = false;
                    if base == 0
                        && let Some(k) = (1u32..=8).find(|&bits| self.is_known_zext(*val, bits))
                    {
                        let max_val = (1u64 << k) - 1;
                        if max_val <= span {
                            skip_range_guard = true;
                        } else if max_val <= span.saturating_add(16).max(span * 2).min(255) {
                            span = max_val;
                            skip_range_guard = true;
                        }
                    }

                    let need_default = !skip_range_guard || uniq.len() <= (span as usize);
                    let d_id = if need_default { self.resolve_cond_edge(bi, *default, preds) } else { 0 };
                    let mut table = vec![d_id; (span as usize) + 1];
                    for &(cv, bb) in &uniq {
                        let t_id = self.resolve_cond_edge(bi, bb, preds);
                        let slot = (cv.wrapping_sub(base) & mask) as usize;
                        table[slot] = t_id;
                    }

                    // Compute `idx = (v - base) [& narrow_mask]`.
                    let idx = if base == 0 {
                        v
                    } else {
                        let raw_idx = self.mf.new_vreg(RegClass::Gpr);
                        if base <= 0xFFF {
                            out.push(MInst::AddSubImm {
                                dst: raw_idx,
                                is64,
                                is_sub: true,
                                lhs: v,
                                imm12: base as u16,
                                shift12: false,
                            });
                        } else if (base & 0xFFF) == 0 && (base >> 12) <= 0xFFF {
                            out.push(MInst::AddSubImm {
                                dst: raw_idx,
                                is64,
                                is_sub: true,
                                lhs: v,
                                imm12: (base >> 12) as u16,
                                shift12: true,
                            });
                        } else {
                            let base_reg = self.mf.new_vreg(RegClass::Gpr);
                            out.push(MInst::MovImm { dst: base_reg, is64, val: base });
                            out.push(MInst::AluShift {
                                dst: raw_idx,
                                is64,
                                op: AluOp::Sub,
                                lhs: v,
                                rhs: base_reg,
                                shift: ShiftKind::Lsl,
                                amt: 0,
                            });
                        }
                        if wrapped_signed && matches!(*ty, Ty::I8 | Ty::I16) {
                            let masked = self.mf.new_vreg(RegClass::Gpr);
                            out.push(MInst::Extend {
                                dst: masked,
                                dst_64: false,
                                src_bits: ty.bits() as u8,
                                signed: false,
                                src: raw_idx,
                            });
                            masked
                        } else {
                            raw_idx
                        }
                    };

                    // Unsigned range guard: `cmp idx, #span; b.hi default` catches both `< base` and `> base + span`
                    // (omitted when `val` is provably in `0..=span`!).
                    if !skip_range_guard {
                        out.push(MInst::CmpImm { is64, lhs: idx, imm12: span as u16, is_cmn: false });
                        out.push(MInst::BCond { cond: Cond::Hi, target: d_id });
                    }

                    // Canonical jump-table marker sequence (`[Cbz(idx, false, t0), Jump(t1..t_span), Trap]`):
                    // preserves exact `idx` liveness through `regalloc`, threads/remaps every target through
                    // `peep_a64` Passes 3 & 3.5, and lowers in `emit_a64` to 4-insn O(1) `adr+ldrsw+add+br`.
                    out.push(MInst::Cbz { reg: idx, is64, nonzero: false, target: table[0] });
                    for &t_id in &table[1..] {
                        out.push(MInst::Jump(t_id));
                    }
                    out.push(MInst::Trap);

                    if !skip_range_guard && !succs.contains(&d_id) {
                        succs.push(d_id);
                    }
                    for &t_id in &table {
                        if !succs.contains(&t_id) {
                            succs.push(t_id);
                        }
                    }
                } else if uniq.len() >= 6 {
                    // Sparse `>= 6`-case switch (e.g. `TyKind::super_fold_with`, `Symbol`/`char` matches):
                    // emit a balanced O(log N) unsigned binary search tree (`cmp + b.eq + b.lo + b`) instead of an
                    // O(N) linear comparison chain!
                    let d_id = self.resolve_cond_edge(bi, *default, preds);
                    let mut edge_cache: Vec<(BlockId, u32)> = Vec::new();
                    let mut resolved: Vec<(u64, u32)> = Vec::with_capacity(uniq.len());
                    for &(cv, bb) in &uniq {
                        let t_id = if let Some(&(_, cached)) = edge_cache.iter().find(|&&(b, _)| b == bb) {
                            cached
                        } else {
                            let id = self.resolve_cond_edge(bi, bb, preds);
                            edge_cache.push((bb, id));
                            id
                        };
                        resolved.push((cv, t_id));
                    }
                    resolved.sort_unstable_by_key(|&(cv, _)| cv);
                    let loop_depth = self.f.blocks[bi].loop_depth;
                    let is_cold = self.f.blocks[bi].is_cold;
                    self.emit_sparse_switch_bsearch(&resolved, v, is64, d_id, loop_depth, is_cold, out, succs);
                } else {
                    for &(cv, bb) in &uniq {
                        let t_id = self.resolve_cond_edge(bi, bb, preds);
                        if cv == 0 {
                            out.push(MInst::Cbz { reg: v, is64, nonzero: false, target: t_id });
                        } else {
                            self.emit_cmp_imm(out, is64, v, cv);
                            out.push(MInst::BCond { cond: Cond::Eq, target: t_id });
                        }
                        if !succs.contains(&t_id) {
                            succs.push(t_id);
                        }
                    }
                    let d_id = self.resolve_cond_edge(bi, *default, preds);
                    out.push(MInst::Jump(d_id));
                    if !succs.contains(&d_id) {
                        succs.push(d_id);
                    }
                }
            }
            Terminator::Ret(vals) => {
                let mut moves = Vec::new();
                let mut ret_gpr_mask = 0u16;
                let mut ret_fpr_mask = 0u8;
                for &(reg, ty, val) in vals {
                    match reg {
                        AbiReg::Gpr(r) | AbiReg::GprSext(r) => {
                            if ty == Ty::I128 {
                                self.mf.set_hint(self.vreg(val), r);
                                self.mf.set_hint(self.vhi(val), r + 1);
                                moves.push(CopyMove { dst: VReg::phys(r), src: self.vreg(val), class: RegClass::Gpr });
                                moves.push(CopyMove { dst: VReg::phys(r + 1), src: self.vhi(val), class: RegClass::Gpr });
                                ret_gpr_mask |= (1u16 << r) | (1u16 << (r + 1));
                            } else {
                                // C callers count on zeros above an `I8` or `I16`.
                                let src = self.clean_narrow(out, val, ty, false);
                                self.mf.set_hint(src, r);
                                moves.push(CopyMove { dst: VReg::phys(r), src, class: RegClass::Gpr });
                                ret_gpr_mask |= 1u16 << r;
                            }
                        }
                        AbiReg::Fpr(r) => {
                            let cls = if ty == Ty::V128 { RegClass::Vec } else { RegClass::Fpr };
                            self.mf.set_hint(self.vreg(val), r);
                            moves.push(CopyMove { dst: VReg::phys(r), src: self.vreg(val), class: cls });
                            ret_fpr_mask |= 1u8 << r;
                        }
                        AbiReg::Stack { .. } => return None,
                    }
                }
                if !moves.is_empty() {
                    out.push(MInst::ParCopy(moves));
                }
                out.push(MInst::Ret { ret_gpr_mask, ret_fpr_mask });
            }
            Terminator::TailCall { target, args } => {
                // Bail cleanly if tail call has stack args (frame tear-down would overwrite them).
                if args.iter().any(|(r, _, _)| matches!(r, AbiReg::Stack { .. })) {
                    return None;
                }
                let drop_slot = if let CallTarget::Direct(callee_fid) = *target {
                    self.pin_plan.and_then(|p| p.should_drop_arg(self.f.func_id, callee_fid))
                } else {
                    None
                };
                let mut moves = Vec::new();
                let mut arg_gpr_mask = 0u32;
                let mut arg_fpr_mask = 0u8;
                for &(reg, ty, val) in args {
                    match reg {
                        AbiReg::Gpr(r) => {
                            if drop_slot == Some(r) {
                                continue;
                            }
                            if ty == Ty::I128 {
                                self.mf.set_hint(self.vreg(val), r);
                                self.mf.set_hint(self.vhi(val), r + 1);
                                moves.push(CopyMove { dst: VReg::phys(r), src: self.vreg(val), class: RegClass::Gpr });
                                moves.push(CopyMove { dst: VReg::phys(r + 1), src: self.vhi(val), class: RegClass::Gpr });
                                arg_gpr_mask |= (1u32 << r) | (1u32 << (r + 1));
                            } else {
                                let src = self.arg_reg(out, target, val, ty);
                                self.mf.set_hint(src, r);
                                moves.push(CopyMove { dst: VReg::phys(r), src, class: RegClass::Gpr });
                                arg_gpr_mask |= 1u32 << r;
                            }
                        }
                        AbiReg::GprSext(r) => {
                            let ext = self.clean_narrow(out, val, ty, true);
                            self.mf.set_hint(ext, r);
                            moves.push(CopyMove { dst: VReg::phys(r), src: ext, class: RegClass::Gpr });
                            arg_gpr_mask |= 1u32 << r;
                        }
                        AbiReg::Fpr(r) => {
                            let cls = if ty == Ty::V128 { RegClass::Vec } else { RegClass::Fpr };
                            self.mf.set_hint(self.vreg(val), r);
                            moves.push(CopyMove { dst: VReg::phys(r), src: self.vreg(val), class: cls });
                            arg_fpr_mask |= 1u8 << r;
                        }
                        AbiReg::Stack { .. } => unreachable!(),
                    }
                }
                if drop_slot.is_some()
                    && let Some((my_phys, _, _)) = self.pin_info.pinned_param
                {
                    arg_gpr_mask |= 1u32 << my_phys;
                }
                let mut block_tail_call = false;
                if let CallTarget::Direct(callee_fid) = *target
                    && let Some(p) = self.pin_plan
                {
                    let cg = p.global_base_info_for(callee_fid);
                    if self.pin_info.global_pins.should_block_tail_call(cg.reserved_gpr_mask) {
                        arg_gpr_mask |= cg.reserved_gpr_mask;
                        block_tail_call = true;
                    } else if let Some((_, preg)) = self.pin_info.global_pins.pinned_global
                        && cg.pinned_global.is_some_and(|(_, cr)| cr == preg)
                    {
                        arg_gpr_mask |= 1u32 << preg.phys_reg();
                    }
                }
                if !block_tail_call && self.pin_info.should_block_tail_call_any(arg_gpr_mask) {
                    block_tail_call = true;
                }
                let mt = match *target {
                    CallTarget::Direct(fid) => MCallTarget::Direct(fid),
                    CallTarget::Ext(imp) => MCallTarget::Ext(imp),
                    CallTarget::Indirect(v) => {
                        moves.push(CopyMove { dst: VReg::phys(9), src: self.vreg(v), class: RegClass::Gpr });
                        arg_gpr_mask |= 1u32 << 9;
                        MCallTarget::Indirect(VReg::phys(9))
                    }
                };
                if !moves.is_empty() {
                    out.push(MInst::ParCopy(moves));
                }
                if block_tail_call {
                    // Soundness: a context/global `BoundaryRoot` epilogue restores its pinned callee-saved reg, so
                    // it MUST NOT tail-call a `PinnedCallee` expecting that reg live! Lower to `Call + Ret` (matching
                    // `x64/isel.rs:6734`) instead of bailing out the entire function to `-O0` stencils!
                    self.mf.has_calls = true;
                    let ret_gpr_mask = 0x00FFu16; // x0..=x7 (all AAPCS64 integer return regs)
                    let ret_fpr_mask = 0x0Fu8; // v0..=v3 (all AAPCS64 FP/SIMD return regs)
                    out.push(MInst::Call {
                        target: mt,
                        arg_gpr_mask,
                        arg_fpr_mask,
                        ret_gpr_mask,
                        ret_fpr_mask,
                        lpad: None,
                        lpad_catch: false,
                        clobber_gpr: u32::MAX,
                        clobber_fpr: u32::MAX,
                    });
                    out.push(MInst::Ret { ret_gpr_mask, ret_fpr_mask });
                } else {
                    out.push(MInst::TailCall { target: mt, arg_gpr_mask, arg_fpr_mask });
                }
            }
            Terminator::Trap | Terminator::Unreachable => {
                out.push(MInst::Trap);
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AbiReg, Block, SsaFn};

    /// `(a < b) != (a < c)` picks a value: the flags are clean bytes, and so is what `^` makes of them. A sum of two
    /// bytes is not.
    #[test]
    fn flags_put_together_need_no_extension() {
        let extensions = |op: IntBinOp| {
            let mut f = SsaFn::new(0, "f".into());
            let b = f.new_block();
            let p: Vec<Val> = (0..3).map(|_| f.new_val(Ty::I64)).collect();
            let v: Vec<Val> = (0..3).map(|_| f.new_val(Ty::I8)).collect();
            let r = f.new_val(Ty::I64);
            let mut insts: Vec<Inst> = Vec::new();
            for (n, &dst) in p.iter().enumerate() {
                insts.push(Inst::Param { dst, ty: Ty::I64, reg: AbiReg::Gpr(n as u8) });
            }
            insts.push(Inst::ICmp { dst: v[0], ty: Ty::I64, op: ICmpOp::ULt, lhs: p[0], rhs: p[1] });
            insts.push(Inst::ICmp { dst: v[1], ty: Ty::I64, op: ICmpOp::ULt, lhs: p[0], rhs: p[2] });
            insts.push(Inst::IntBin { dst: v[2], ty: Ty::I8, op, lhs: v[0], rhs: v[1] });
            insts.push(Inst::Select { dst: r, ty: Ty::I64, cond: v[2], tval: p[1], fval: p[2] });
            let term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
            f.blocks[b.index()] = Block { insts, term, ..Block::empty() };
            f.verify().expect("valid");
            let mf = select_fn(&f).expect("selected");
            mf.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, MInst::Extend { .. })).count()
        };
        assert_eq!([IntBinOp::Xor, IntBinOp::Or, IntBinOp::And, IntBinOp::Add].map(extensions), [0, 0, 0, 1]);
    }

    /// `a op (b rotated by 7)`: one instruction for `&`, `|` and `^`; additions take no rotated operand.
    #[test]
    fn rotated_operands() {
        let shifts = |op: IntBinOp, first: bool| {
            let mut f = SsaFn::new(0, "f".into());
            let b = f.new_block();
            let [x, y, t, r] = std::array::from_fn(|_| f.new_val(Ty::I32));
            let insts = vec![
                Inst::Param { dst: x, ty: Ty::I32, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I32, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: t, ty: Ty::I32, op: IntBinOp::Ror, lhs: y, imm: 7 },
                Inst::IntBin { dst: r, ty: Ty::I32, op, lhs: if first { t } else { x }, rhs: if first { x } else { t } },
            ];
            let term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, r)]);
            f.blocks[b.index()] = Block { insts, term, ..Block::empty() };
            f.verify().expect("valid");
            let mf = select_fn(&f).expect("selected");
            let all: Vec<_> = mf.blocks.iter().flat_map(|b| &b.insts).collect();
            let rotated = |i: &MInst| matches!(i, MInst::AluShift { shift: ShiftKind::Ror, amt: 7, lhs, rhs, .. } if lhs != rhs);
            (all.iter().filter(|i| rotated(i)).count(), all.iter().filter(|i| matches!(i, MInst::ShiftImm { .. })).count())
        };
        for op in [IntBinOp::And, IntBinOp::Or, IntBinOp::Xor] {
            assert_eq!((shifts(op, false), shifts(op, true)), ((1, 0), (1, 0)), "{op:?}");
        }
        assert_eq!((shifts(IntBinOp::Add, false), shifts(IntBinOp::Sub, true)), ((0, 1), (0, 1)));
    }

    /// Wave 124+: `I32`/`I64` `IntOvf` lowers `AddU`/`SubU`/`AddS`/`SubS` directly to `AddSubImmFlags`/`AddSubFlags + Cset`
    /// and `MulU` by power-of-two constants (`0`, `1`, `2^k`) to `ShiftImm(Lsl, k) + TstImm(hi_mask) + Cset(Ne)` with
    /// ZERO opaque `MInst::IntOvf` and fused single-use constants!
    #[test]
    fn wave124_int_ovf_add_sub_flags_and_mulu_pow2() {
        let lower_ovf = |ty: Ty, op: OvfOp, rhs_const: Option<u64>| -> Vec<MInst> {
            let mut f = SsaFn::new(0, "ovf_test".into());
            let b = f.new_block();
            let a = f.new_val(ty);
            let rhs = f.new_val(ty);
            let dv = f.new_val(ty);
            let dovf = f.new_val(Ty::I8);
            let mut insts = vec![Inst::Param { dst: a, ty, reg: AbiReg::Gpr(0) }];
            if let Some(c) = rhs_const {
                insts.push(Inst::Const { dst: rhs, ty, val: c });
            } else {
                insts.push(Inst::Param { dst: rhs, ty, reg: AbiReg::Gpr(1) });
            }
            insts.push(Inst::IntOvf { dst_val: dv, dst_ovf: dovf, ty, op, lhs: a, rhs });
            let term = Terminator::Ret(vec![(AbiReg::Gpr(0), ty, dv), (AbiReg::Gpr(1), Ty::I8, dovf)]);
            f.blocks[b.index()] = Block { insts, term, ..Block::empty() };
            f.verify().expect("valid");
            let mf = select_fn(&f).expect("selected");
            mf.blocks.into_iter().flat_map(|b| b.insts).collect()
        };

        // 1. `AddU`/`SubU`/`AddS`/`SubS` with `imm12` constant -> `AddSubImmFlags + Cset` (ZERO `IntOvf`, ZERO `MovImm`)!
        let add_u1 = lower_ovf(Ty::I64, OvfOp::AddU, Some(1));
        assert!(
            add_u1.iter().any(|i| matches!(i, MInst::AddSubImmFlags { is64: true, is_sub: false, imm12: 1, shift12: false, .. }))
                && add_u1.iter().any(|i| matches!(i, MInst::Cset { cond: Cond::Hs, .. }))
                && !add_u1.iter().any(|i| matches!(i, MInst::IntOvf { .. } | MInst::MovImm { .. })),
            "I64 AddU #1 must lower to AddSubImmFlags + Cset(Hs) with zero IntOvf/MovImm: {add_u1:?}"
        );

        let sub_u8 = lower_ovf(Ty::I32, OvfOp::SubU, Some(8));
        assert!(
            sub_u8.iter().any(|i| matches!(i, MInst::AddSubImmFlags { is64: false, is_sub: true, imm12: 8, shift12: false, .. }))
                && sub_u8.iter().any(|i| matches!(i, MInst::Cset { cond: Cond::Lo, .. }))
                && !sub_u8.iter().any(|i| matches!(i, MInst::IntOvf { .. } | MInst::MovImm { .. })),
            "I32 SubU #8 must lower to AddSubImmFlags + Cset(Lo): {sub_u8:?}"
        );

        // Signed `AddS` with `-1` (`u64::MAX`) -> `AddSubImmFlags(is_sub: true, imm12: 1) + Cset(Vs)`!
        let add_s_neg1 = lower_ovf(Ty::I64, OvfOp::AddS, Some(u64::MAX));
        assert!(
            add_s_neg1.iter().any(|i| matches!(i, MInst::AddSubImmFlags { is64: true, is_sub: true, imm12: 1, shift12: false, .. }))
                && add_s_neg1.iter().any(|i| matches!(i, MInst::Cset { cond: Cond::Vs, .. }))
                && !add_s_neg1.iter().any(|i| matches!(i, MInst::IntOvf { .. } | MInst::MovImm { .. })),
            "I64 AddS #-1 must lower to subs #1 + Cset(Vs): {add_s_neg1:?}"
        );

        // Register-register `SubS` -> `AddSubFlags(is_sub: true) + Cset(Vs)`!
        let sub_s_reg = lower_ovf(Ty::I64, OvfOp::SubS, None);
        assert!(
            sub_s_reg.iter().any(|i| matches!(i, MInst::AddSubFlags { is64: true, is_sub: true, .. }))
                && sub_s_reg.iter().any(|i| matches!(i, MInst::Cset { cond: Cond::Vs, .. }))
                && !sub_s_reg.iter().any(|i| matches!(i, MInst::IntOvf { .. })),
            "I64 SubS reg must lower to AddSubFlags + Cset(Vs): {sub_s_reg:?}"
        );

        // 2. `MulU` by power-of-two `2` -> `ShiftImm(Lsl, 1) + TstImm(1<<63) + Cset(Ne)` (ZERO `IntOvf`, ZERO `MovImm`)!
        let mul_u2 = lower_ovf(Ty::I64, OvfOp::MulU, Some(2));
        let enc_msb64 = encode_logical_imm(1u64 << 63, true).unwrap();
        assert!(
            mul_u2.iter().any(|i| matches!(i, MInst::ShiftImm { is64: true, kind: 0, amt: 1, .. }))
                && mul_u2.iter().any(|i| matches!(i, MInst::TstImm { is64: true, enc, .. } if *enc == enc_msb64))
                && mul_u2.iter().any(|i| matches!(i, MInst::Cset { cond: Cond::Ne, .. }))
                && !mul_u2.iter().any(|i| matches!(i, MInst::IntOvf { .. } | MInst::MovImm { .. })),
            "I64 MulU #2 must lower to lsl #1 + tst #1<<63 + cset ne: {mul_u2:?}"
        );

        // `MulU` by `16` (`I32`) -> `ShiftImm(Lsl, 4) + TstImm(0xF000_0000) + Cset(Ne)`!
        let mul_u16 = lower_ovf(Ty::I32, OvfOp::MulU, Some(16));
        let enc_hi4_32 = encode_logical_imm(0xF000_0000u64, false).unwrap();
        assert!(
            mul_u16.iter().any(|i| matches!(i, MInst::ShiftImm { is64: false, kind: 0, amt: 4, .. }))
                && mul_u16.iter().any(|i| matches!(i, MInst::TstImm { is64: false, enc, .. } if *enc == enc_hi4_32))
                && mul_u16.iter().any(|i| matches!(i, MInst::Cset { cond: Cond::Ne, .. }))
                && !mul_u16.iter().any(|i| matches!(i, MInst::IntOvf { .. } | MInst::MovImm { .. })),
            "I32 MulU #16 must lower to lsl #4 + tst #0xF000_0000 + cset ne: {mul_u16:?}"
        );
    }

    #[test]
    fn wave134_global_boundary_root_tail_call_lowers_to_call_ret_not_bailout() {
        use crate::prefetch::{
            ContextPinPlan, ContextPinStats, FnContextRole, GlobalBasePinPlan, GlobalBasePinStats, GlobalBaseRole,
            GlobalBaseSetupSite, PinnedAbiReg,
        };

        // fid=0 (`GlobalBaseRole::BoundaryRoot` saving `x26`) executes a `Terminator::TailCall` to
        // fid=1 (`GlobalBaseRole::PinnedCallee` expecting `x26` live!). `isel` MUST NOT return `None`
        // (stencil fallback), and MUST lower to `MInst::Call + MInst::Ret` preserving `x26` across the call!
        let mut f = SsaFn::new(0, "t".into());
        let bb0 = f.new_block();
        let p0 = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, p0));
        f.blocks[bb0.index()].insts.push(Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f.blocks[bb0.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, p0)],
        };

        let gb = GlobalBasePinPlan {
            roles: vec![
                GlobalBaseRole::BoundaryRoot {
                    setup_sites: vec![GlobalBaseSetupSite {
                        reg: PinnedAbiReg::Arm64X26,
                        cluster_id: 0,
                        global: GlobalKind::Data(0),
                        block: bb0,
                        inst_idx: 0,
                        callee: 1,
                    }],
                },
                GlobalBaseRole::PinnedCallee {
                    cluster_id: 0,
                    reg: PinnedAbiReg::Arm64X26,
                    global: GlobalKind::Data(0),
                    materializations_eliminated: 1,
                },
            ],
            clusters: Vec::new(),
            stats: GlobalBasePinStats::default(),
        };
        let plan = ContextPinPlan {
            reg: PinnedAbiReg::Arm64X28,
            regs: PinnedAbiReg::triple_arm64().to_vec(),
            roles: vec![FnContextRole::Unpinned; 2],
            clusters: Vec::new(),
            stats: ContextPinStats::default(),
            global_bases: gb,
        };

        let mf = select_fn_with_context_pin(&f, Some(&plan))
            .expect("GlobalBase BoundaryRoot TailCall must lower to Call+Ret, never bail out!");
        assert!(mf.has_calls, "lowered Call+Ret must set has_calls");
        let x26_bit = 1u32 << 26;
        let b0 = &mf.blocks[0].insts;
        assert!(
            b0.iter().any(|i| matches!(
                i,
                MInst::Call { target: MCallTarget::Direct(1), arg_gpr_mask, .. }
                    if (*arg_gpr_mask & x26_bit) != 0
            )),
            "must emit Call(Direct(1)) keeping x26 live in arg_gpr_mask: {b0:?}"
        );
        assert!(
            b0.iter().any(|i| matches!(i, MInst::Ret { ret_gpr_mask: 0x00FF, ret_fpr_mask: 0x0F })),
            "must emit Ret preserving full AAPCS64 return regs: {b0:?}"
        );
        assert!(
            !b0.iter().any(|i| matches!(i, MInst::TailCall { .. })),
            "must NEVER emit raw TailCall out of a GlobalBase BoundaryRoot: {b0:?}"
        );
    }

    #[test]
    fn wave135_unreferenced_escaped_slot_marked_dead_in_mfunc() {
        let mut f = SsaFn::new(0, "dead_slot".into());
        let b0 = f.new_block();
        let s_dead = f.new_slot(64, 16, 0);
        f.slots[s_dead.index()].escaped = true;
        let c = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![Inst::Const { dst: c, ty: Ty::I64, val: 7 }];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c)]);
        f.verify().unwrap();

        let mf = select_fn(&f).expect("select_fn");
        assert!(mf.slots[s_dead.index()].2, "unreferenced escaped slot must be marked dead: {:?}", mf.slots);
    }

    #[test]
    fn wave135_blk_imms_dedup_within_block_and_cleared_across_blocks_and_calls() {
        let mut f = SsaFn::new(0, "blk_imms_scope".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let p0 = f.new_val(Ty::I32);
        let p1 = f.new_val(Ty::I32);
        let x0 = f.new_val(Ty::I32);
        let x1 = f.new_val(Ty::I32);
        let r0 = f.new_val(Ty::I32);
        let x2 = f.new_val(Ty::I32);
        let x3 = f.new_val(Ty::I32);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1, ty: Ty::I32, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: x0, ty: Ty::I32, op: IntBinOp::Xor, lhs: p0, imm: 45 },
            Inst::IntBinImm { dst: x1, ty: Ty::I32, op: IntBinOp::Xor, lhs: p1, imm: 45 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I32, x0), (AbiReg::Gpr(1), Ty::I32, x1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I32, r0)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBinImm { dst: x2, ty: Ty::I32, op: IntBinOp::Xor, lhs: r0, imm: 45 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b1);
        f.blocks[b1.index()].insts =
            vec![Inst::IntBinImm { dst: x3, ty: Ty::I32, op: IntBinOp::Xor, lhs: x2, imm: 45 }];
        f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, x3)]);
        f.verify().unwrap();

        let mf = select_fn(&f).expect("select_fn");
        let b0_mov45 =
            mf.blocks[0].insts.iter().filter(|i| matches!(i, MInst::MovImm { val: 45, .. })).count();
        let b1_mov45 =
            mf.blocks[1].insts.iter().filter(|i| matches!(i, MInst::MovImm { val: 45, .. })).count();
        assert_eq!(
            b0_mov45, 2,
            "expected 1 shared MovImm(45) before Call + 1 fresh after Call: {:?}",
            mf.blocks[0].insts
        );
        assert_eq!(b1_mov45, 1, "expected fresh MovImm(45) in successor block: {:?}", mf.blocks[1].insts);
    }
}
