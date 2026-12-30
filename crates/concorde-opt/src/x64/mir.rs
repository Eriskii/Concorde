//! x86_64 Machine IR (`X64Func`, `X64Block`, `X64Inst`, `X64Reg`, `X64Mem`) for `concorde-opt`.
//!
//! Shared contract across:
//! - `x64/isel.rs` (SSA -> `X64Func` pattern-matching instruction selector)
//! - `x64/regalloc.rs` (14-GPR + 15-XMM CFG-exact linear-scan register allocator & 2-address lowering)
//! - `x64/peep.rs` (post-regalloc x86_64 peepholes)
//! - `x64/emit.rs` (baseline x86_64 + SSE2/SSE4.1 byte encoder + DWARF `.eh_frame` metadata)

use crate::ir::{
    AtomicOrd, AtomicRmwOp, FCmpOp, FltBinOp, FltUnOp, GlobalKind, ICmpOp, OvfOp, SlotId, Ty, VecBinOp, VecElem,
    VecUnOp,
};

// ---- Hardware x86_64 GPR encodings (`0..=15`) ----
pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R14: u8 = 14;
pub const R15: u8 = 15;

/// Dedicated scratch GPR reserved for `regalloc` / `emit` (parallel-copy cycle breaking, large stack offsets,
/// `SlotCopy`/`MemCpy`, jump-table dispatch, spill reloads).
pub const SCRATCH_GPR: u8 = R11;

/// Dedicated scratch XMM reserved for `regalloc` / `emit` (`MemCpy`/`SlotCopy` 16B chunks, `VecBsl`, `VecReduceAdd`,
/// parallel-copy cycle breaking, spill reloads).
pub const SCRATCH_XMM: u8 = 15;

/// System V AMD64 integer argument registers `0..=5` (`rdi, rsi, rdx, rcx, r8, r9`).
pub const SYSV_ARG_GPRS: [u8; 6] = [RDI, RSI, RDX, RCX, R8, R9];
/// System V AMD64 integer return registers `0..=1` (`rax, rdx`), extended for closed-world internal
/// multi-word struct returns `2..=5` (`rcx, rsi, rdi, r8` — all caller-saved, covering `RetAbi::W24/W32/W40/W48`).
pub const SYSV_RET_GPRS: [u8; 6] = [RAX, RDX, RCX, RSI, RDI, R8];
/// System V AMD64 floating-point / SIMD argument registers `0..=7` (`xmm0..=xmm7`).
pub const SYSV_ARG_XMMS: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
/// System V AMD64 floating-point / SIMD return registers `0..=1` (`xmm0..=xmm1`), extended `2..=7` for internal multi-reg returns.
pub const SYSV_RET_XMMS: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// System V AMD64 callee-saved GPRs pushed below `rbp`, matching `NativeUnwind::saved_gpr_mask` bits `0..=4`!
pub const CALLEE_SAVED_GPRS: [u8; 5] = [RBX, R12, R13, R14, R15];

/// Allocatable GPR order when `has_fp == true` (13 GPRs: 8 caller-saved + 5 callee-saved; `RSP`/`RBP`/`R11` reserved).
pub const ALLOC_GPRS_FP: [u8; 13] = [RAX, RCX, RDX, RSI, RDI, R8, R9, R10, RBX, R12, R13, R14, R15];
/// Allocatable GPR order when `!has_fp` (14 GPRs: includes `RBP` as an extra callee-saved register; `RSP`/`R11` reserved).
pub const ALLOC_GPRS_NOFP: [u8; 14] = [RAX, RCX, RDX, RSI, RDI, R8, R9, R10, RBX, R12, R13, R14, R15, RBP];
/// Allocatable XMM registers (`xmm0..=xmm14`; all caller-saved on SysV AMD64; `xmm15` reserved as `SCRATCH_XMM`).
pub const ALLOC_XMMS: [u8; 15] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

/// Bitmask of SysV AMD64 caller-saved GPRs (`rax, rcx, rdx, rsi, rdi, r8, r9, r10, r11`).
pub const CALLER_SAVED_GPR_MASK: u16 = (1 << RAX)
    | (1 << RCX)
    | (1 << RDX)
    | (1 << RSI)
    | (1 << RDI)
    | (1 << R8)
    | (1 << R9)
    | (1 << R10)
    | (1 << R11);

/// Bitmask of SysV AMD64 callee-saved GPRs (`rbx, r12, r13, r14, r15`).
pub const CALLEE_SAVED_GPR_MASK: u16 = (1 << RBX) | (1 << R12) | (1 << R13) | (1 << R14) | (1 << R15);

/// Bitmask of SysV AMD64 caller-saved XMMs (all 16 XMMs are caller-saved!).
pub const CALLER_SAVED_XMM_MASK: u16 = 0xFFFF;

/// Maps physical callee-saved GPR (`rbx, r12, r13, r14, r15`) to its `saved_gpr_mask` bit (`0..=4`).
#[inline]
pub const fn callee_saved_bit(phys: u8) -> Option<u8> {
    match phys {
        RBX => Some(0),
        R12 => Some(1),
        R13 => Some(2),
        R14 => Some(3),
        R15 => Some(4),
        _ => None,
    }
}

/// Virtual register (pre-regalloc) or encoded physical x86_64 register (post-regalloc).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct X64Reg(pub u32);

impl X64Reg {
    pub const INVALID: X64Reg = X64Reg(u32::MAX);
    pub const PHYS_BIT: u32 = 0x8000_0000;

    #[inline]
    pub const fn phys(r: u8) -> Self {
        X64Reg(Self::PHYS_BIT | (r as u32 & 0x0F))
    }

    #[inline]
    pub const fn is_phys(self) -> bool {
        self.0 != u32::MAX && (self.0 & Self::PHYS_BIT) != 0
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != u32::MAX
    }

    #[inline]
    pub const fn phys_num(self) -> u8 {
        (self.0 & 0x0F) as u8
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Register bank class for x86_64 linear-scan allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum X64RegClass {
    /// 64-bit general-purpose integer register (`rax..r15`).
    Gpr,
    /// 128-bit XMM register (`xmm0..xmm15`, holds scalar `F32`/`F64` and `V128`; all caller-saved on SysV AMD64).
    Xmm,
}

/// x86_64 condition code (exact 4-bit hardware encoding for `Jcc`/`SETcc`/`CMOVcc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum X64Cc {
    O = 0x0,
    No = 0x1,
    B = 0x2,  // unsigned <  / CF=1
    Ae = 0x3, // unsigned >= / CF=0
    E = 0x4,  // ==          / ZF=1
    Ne = 0x5, // !=          / ZF=0
    Be = 0x6, // unsigned <= / CF=1 || ZF=1
    A = 0x7,  // unsigned >  / CF=0 && ZF=0
    S = 0x8,  // negative    / SF=1
    Ns = 0x9, // non-neg     / SF=0
    P = 0xA,  // parity/NaN  / PF=1
    Np = 0xB, // !parity     / PF=0
    L = 0xC,  // signed <
    Ge = 0xD, // signed >=
    Le = 0xE, // signed <=
    G = 0xF,  // signed >
}

impl X64Cc {
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            X64Cc::O => X64Cc::No,
            X64Cc::No => X64Cc::O,
            X64Cc::B => X64Cc::Ae,
            X64Cc::Ae => X64Cc::B,
            X64Cc::E => X64Cc::Ne,
            X64Cc::Ne => X64Cc::E,
            X64Cc::Be => X64Cc::A,
            X64Cc::A => X64Cc::Be,
            X64Cc::S => X64Cc::Ns,
            X64Cc::Ns => X64Cc::S,
            X64Cc::P => X64Cc::Np,
            X64Cc::Np => X64Cc::P,
            X64Cc::L => X64Cc::Ge,
            X64Cc::Ge => X64Cc::L,
            X64Cc::Le => X64Cc::G,
            X64Cc::G => X64Cc::Le,
        }
    }

    #[inline]
    pub const fn from_icmp(op: ICmpOp) -> Self {
        match op {
            ICmpOp::Eq => X64Cc::E,
            ICmpOp::Ne => X64Cc::Ne,
            ICmpOp::ULt => X64Cc::B,
            ICmpOp::ULe => X64Cc::Be,
            ICmpOp::UGt => X64Cc::A,
            ICmpOp::UGe => X64Cc::Ae,
            ICmpOp::SLt => X64Cc::L,
            ICmpOp::SLe => X64Cc::Le,
            ICmpOp::SGt => X64Cc::G,
            ICmpOp::SGe => X64Cc::Ge,
        }
    }
}

/// Memory operand width and sign/zero extension for `Load` / `Store`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum X64MemSize {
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

impl X64MemSize {
    #[inline]
    pub const fn from_ty(ty: Ty) -> Self {
        match ty {
            Ty::I8 => X64MemSize::U8,
            Ty::I16 => X64MemSize::U16,
            Ty::I32 => X64MemSize::U32,
            Ty::I64 | Ty::Ptr => X64MemSize::U64,
            Ty::F32 => X64MemSize::F32,
            Ty::F64 => X64MemSize::F64,
            Ty::V128 | Ty::I128 => X64MemSize::V128,
        }
    }

    #[inline]
    pub const fn bytes(self) -> u32 {
        match self {
            X64MemSize::U8 | X64MemSize::S8 => 1,
            X64MemSize::U16 | X64MemSize::S16 => 2,
            X64MemSize::U32 | X64MemSize::S32 | X64MemSize::F32 => 4,
            X64MemSize::U64 | X64MemSize::F64 => 8,
            X64MemSize::V128 => 16,
        }
    }

    #[inline]
    pub const fn class(self) -> X64RegClass {
        match self {
            X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128 => X64RegClass::Xmm,
            _ => X64RegClass::Gpr,
        }
    }
}

/// Unified x86_64 memory addressing mode (`[base + disp]`, SIB `[base + idx*scale + disp]`, stack slot, spill, ABI stack).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X64Mem {
    /// `[base + disp]`
    BaseDisp { base: X64Reg, disp: i32 },
    /// `[base + idx * scale + disp]` (`scale` in `{1, 2, 4, 8}`).
    Sib { base: X64Reg, idx: X64Reg, scale: u8, disp: i32 },
    /// Direct local `StackSlot` (`[rsp + slot_off + disp]`, resolved during frame layout).
    Slot { slot: SlotId, disp: i32 },
    /// Direct spill slot (`[rsp + off]`, inserted by `regalloc`).
    Spill { off: i32 },
    /// Incoming caller stack parameter (`[rbp + 16 + off]`, forces `has_fp = true`).
    StackParam { off: u32 },
    /// Outgoing call stack argument (`[rsp + off]`).
    StackArg { off: u32 },
    /// Linux x86_64 Local-Exec direct `%fs:[-tpoff]` memory access (1-insn frameless TLS, zero GPRs, `off == 0`).
    TlsLocalExec { tlv: u32 },
}

impl X64Mem {
    #[inline]
    pub fn for_each_use(&self, mut f: impl FnMut(X64Reg)) {
        match *self {
            X64Mem::BaseDisp { base, .. } => f(base),
            X64Mem::Sib { base, idx, .. } => {
                f(base);
                f(idx);
            }
            X64Mem::Slot { .. }
            | X64Mem::Spill { .. }
            | X64Mem::StackParam { .. }
            | X64Mem::StackArg { .. }
            | X64Mem::TlsLocalExec { .. } => {}
        }
    }

    #[inline]
    pub fn for_each_use_mut(&mut self, mut f: impl FnMut(&mut X64Reg)) {
        match self {
            X64Mem::BaseDisp { base, .. } => f(base),
            X64Mem::Sib { base, idx, .. } => {
                f(base);
                f(idx);
            }
            X64Mem::Slot { .. }
            | X64Mem::Spill { .. }
            | X64Mem::StackParam { .. }
            | X64Mem::StackArg { .. }
            | X64Mem::TlsLocalExec { .. } => {}
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum X64AluOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum X64ShiftOp {
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum X64UnaryOp {
    Neg,
    Not,
    Bswap,
    Bswap16,
    Lzcnt,
    Tzcnt,
    /// Trailing zero count with provably non-zero input (`bsf` on baseline x86_64: 1 insn, 0 `SCRATCH_GPR`!).
    TzcntNz,
    Popcnt,
    BitRev,
    /// BMI1 `blsr dst, src` (`src & (src - 1)`, untied 3-op VEX, strictly `+bmi1` gated!).
    Blsr,
    /// BMI1 `blsi dst, src` (`src & -src`, untied 3-op VEX, strictly `+bmi1` gated!).
    Blsi,
    /// BMI1 `blsmsk dst, src` (`src ^ (src - 1)`, untied 3-op VEX, strictly `+bmi1` gated!).
    Blsmsk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X64CallTarget {
    Direct(u32),
    Ext(u32),
    Indirect(X64Reg),
    /// Darwin thread-local variable: `lea rdi, [rip + descriptor]; call [rdi]`, the variable's address in `rax`.
    Tlv(u32),
    /// Thread-local variable of a Linux library: `lea rax, [rip + descriptor]; call [rax]; add rax, fs:[0]`, the
    /// variable's address in `rax`.
    TlsDesc(u32),
}

/// One parallel copy `(dst, src, class)` emitted for Phi destruction, entry params, calls, or returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X64CopyMove {
    pub dst: X64Reg,
    pub src: X64Reg,
    pub class: X64RegClass,
}

/// Byte-offset relocation inside an [`X64CompiledFn`] (maps 1:1 to `NativeReloc::X64*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X64Reloc {
    /// `call`/`jmp`/`lea [rip + disp32]` at `bytes[off..off+4]` targeting `FuncId(func)`.
    Rel32Func { off: u32, func: u32, is_tail: bool },
    /// `call/jmp/mov [rip + disp32]` via `.got` at `bytes[off..off+4]` targeting `import`.
    GotRel32Ext { off: u32, import: u32, is_tail: bool },
    /// RIP-relative `lea reg, [rip + disp32]` targeting `rodata + ro_off`.
    Rel32Rodata { off: u32, ro_off: u32 },
    /// RIP-relative `lea reg, [rip + disp32]` targeting `data + data_off`.
    Rel32Data { off: u32, data_off: u32 },
    /// RIP-relative `lea reg, [rip + disp32]` targeting `rodata + jmptab`.
    Rel32JumpTable { off: u32, jmptab: u32 },
    /// Linux x86_64 ELF Local-Exec TLS 32-bit TPREL offset at `bytes[off..off+4]`.
    TlsLocalExec { off: u32, tlv: u32 },
    /// Linux x86_64 ELF `.so` GNU2 TLSDESC GOT disp32 at `bytes[off..off+4]`.
    TlsDescGot { off: u32, tlv: u32 },
    /// Darwin TLV descriptor `lea rdi, [rip + disp32]` at `bytes[off..off+4]`.
    TlvDesc { off: u32, tlv: u32 },
}

/// Unwinding call-site entry inside an [`X64CompiledFn`] for DWARF `.gcc_except_table` LSDA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X64CallSite {
    /// Byte offset of the last byte of the `call` instruction (`call_end - 1`, matching `return_ip - 1`).
    pub call_end_m1: u32,
    /// Byte offset of the landing pad entry block.
    pub lpad_off: u32,
    /// `true` for `catch_unwind` (`LPAD_CATCH`), `false` for cleanup.
    pub is_catch: bool,
}

/// Frame & DWARF `.eh_frame` unwind metadata for an [`X64CompiledFn`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct X64Unwind {
    pub frame_bytes: u32,
    /// Bits `0..=4` correspond to `CALLEE_SAVED_GPRS = [RBX, R12, R13, R14, R15]` pushed below `rbp`.
    pub saved_gpr_mask: u16,
    pub has_fp: bool,
    pub frameless: bool,
}

/// Compiled native x86_64 function bytes + relocations + unwind info emitted by `x64/emit.rs`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct X64CompiledFn {
    pub bytes: Vec<u8>,
    pub relocs: Vec<X64Reloc>,
    pub unwind: X64Unwind,
    pub call_sites: Vec<X64CallSite>,
}

/// x86_64 Machine Instruction (clean SSA-friendly 3-address pre-regalloc; `tied_operand()` identifies 2-address
/// `dst == lhs` requirements enforced by `x64/regalloc.rs` before `peep.rs` and `emit.rs`).
#[derive(Clone, Debug)]
pub enum X64Inst {
    /// No-op placeholder (deleted by `peep`).
    Nop,
    /// `mov r32/r64, imm` (`xor r32, r32` for `val == 0`, `mov r32, imm32` for `u32`, `movabs r64, imm64`).
    MovImm { dst: X64Reg, is64: bool, val: u64 },
    /// Register-to-register copy (`mov r64, r64` or `movaps xmm, xmm`).
    Mov { dst: X64Reg, src: X64Reg, class: X64RegClass },
    /// Parallel copy group resolved by `regalloc` into moves/swaps using `SCRATCH_GPR`/`SCRATCH_XMM`.
    ParCopy(Vec<X64CopyMove>),
    /// `lea dst, [mem]` (handles `SlotAddr`, `ParamAddr`, 3-op `a + b*scale + disp`, `a + disp`, `mul 3/5/9`!).
    Lea { dst: X64Reg, mem: X64Mem },
    /// RIP-relative global symbol address (`lea dst, [rip+disp32]`, or `mov dst, [rip+disp32]` for `ExtDataGot`).
    GlobalAddr { dst: X64Reg, kind: GlobalKind },
    /// Thread-local variable address (`mov dst, fs:[0]; mov r11d, tprel; sub dst, r11` on Linux ELF Local-Exec).
    TlsAddr { dst: X64Reg, tlv: u32 },

    // ---- Integer ALU ----
    /// 2-address `op dst, rhs` (tied `dst == lhs`: `add/sub/and/or/xor`).
    Alu { dst: X64Reg, is64: bool, op: X64AluOp, lhs: X64Reg, rhs: X64Reg },
    /// 2-address `op dst, imm32` (tied `dst == lhs`).
    AluImm { dst: X64Reg, is64: bool, op: X64AluOp, lhs: X64Reg, imm: i32 },
    /// 2-address `op dst, [mem]` (fused memory operand, tied `dst == lhs`).
    AluMem { dst: X64Reg, is64: bool, op: X64AluOp, lhs: X64Reg, mem: X64Mem },
    /// Direct memory read-modify-write `op [mem], src` (`add/sub/and/or/xor [mem], reg`; 1/2/4/8B).
    AluToMem { size: X64MemSize, op: X64AluOp, mem: X64Mem, src: X64Reg },
    /// Direct memory immediate read-modify-write `op [mem], imm` (`add/sub/and/or/xor [mem], imm`; 1/2/4/8B).
    AluToMemImm { size: X64MemSize, op: X64AluOp, mem: X64Mem, imm: i32 },
    /// 2-address `imul dst, rhs` (tied `dst == lhs`).
    Imul { dst: X64Reg, is64: bool, lhs: X64Reg, rhs: X64Reg },
    /// 2-address memory-folded `imul dst, [mem]` (tied `dst == lhs`; folds spilled rhs or single-use load!).
    ImulMem { dst: X64Reg, is64: bool, lhs: X64Reg, mem: X64Mem },
    /// 3-address `imul dst, src, imm32` (NOT tied!).
    ImulImm { dst: X64Reg, is64: bool, src: X64Reg, imm: i32 },
    /// 3-address memory-folded `imul dst, [mem], imm32` (NOT tied; folds spilled src or single-use load!).
    ImulMemImm { dst: X64Reg, is64: bool, mem: X64Mem, imm: i32 },
    /// Single-operand `mul`/`imul rhs`: implicitly reads `RAX` + `rhs`, writes `RAX` (lo) and `RDX` (hi).
    MulHi { is64: bool, signed: bool, rhs: X64Reg },
    /// BMI2 flagless unsigned multiply (`+bmi2`): `(dst_hi, dst_lo) = RDX * rhs` (zero `RAX` clobber, zero RFLAGS clobber!).
    /// When `dst_lo` is `None`, encodes `mulx dst_hi, dst_hi, rhs` (writing ONLY the high half into `dst_hi`).
    Mulx { dst_hi: X64Reg, dst_lo: Option<X64Reg>, is64: bool, rhs: X64Reg },
    /// BMI2 zero high bits (`+bmi2`): `dst = src & ((1 << (idx & 0xFF)) - 1)` (1 VEX instruction, zero `RCX` clobber!).
    Bzhi { dst: X64Reg, is64: bool, src: X64Reg, idx: X64Reg },
    /// Single-operand `div`/`idiv rhs`: implicitly reads `RAX` + `rhs` (zero/sign-extends `RAX -> RDX:RAX`),
    /// writes quotient to `RAX` and remainder to `RDX`.
    DivMod { is64: bool, signed: bool, rhs: X64Reg },
    /// 2-address immediate shift/rotate `shl/shr/sar/rol/ror dst, imm8` (tied `dst == lhs`).
    ShiftImm { dst: X64Reg, is64: bool, op: X64ShiftOp, lhs: X64Reg, amt: u8 },
    /// 2-address variable shift/rotate `shl/shr/sar/rol/ror dst, cl` (tied `dst == lhs`, implicitly reads `RCX`!).
    ShiftCl { dst: X64Reg, is64: bool, op: X64ShiftOp, lhs: X64Reg },
    /// BMI1 3-operand non-destructive `andn dst, not_lhs, rhs` (`!not_lhs & rhs`, strictly `+bmi1` gated!).
    Andn { dst: X64Reg, is64: bool, not_lhs: X64Reg, rhs: X64Reg },
    /// BMI2 3-operand non-destructive `shlx/shrx/sarx dst, lhs, rhs` (zero `RCX` clobber, preserves flags; strictly `+bmi2` gated!).
    BmiShift { dst: X64Reg, is64: bool, op: X64ShiftOp, lhs: X64Reg, rhs: X64Reg },
    /// BMI2 3-operand non-destructive `rorx dst, src, imm8` (preserves flags; strictly `+bmi2` gated!).
    Rorx { dst: X64Reg, is64: bool, src: X64Reg, amt: u8 },
    /// 2-address double-precision funnel shift `shld/shrd dst, src, imm8` (tied `dst == lhs`; baseline x86_64!).
    ShldShrdImm { dst: X64Reg, is64: bool, is_right: bool, lhs: X64Reg, src: X64Reg, amt: u8 },
    /// Unary integer op (`Neg`/`Not`/`Bswap`/`Bswap16` are tied `dst == src`; `Lzcnt`/`Tzcnt`/`BitRev` are untied).
    Unary { dst: X64Reg, is64: bool, op: X64UnaryOp, src: X64Reg },
    /// Sign/zero extend `src` from `src_bits` (`8|16|32`) into 32/64-bit `dst` (`movzx`/`movsx`/`movsxd`/`mov r32`).
    Extend { dst: X64Reg, dst_64: bool, src_bits: u8, signed: bool, src: X64Reg },
    /// 2-address `adc`/`sbb dst, rhs` (tied `dst == lhs`, consumes CF from immediately preceding `Alu(Add/Sub)`).
    AdcSbb { dst: X64Reg, is64: bool, is_sub: bool, lhs: X64Reg, rhs: X64Reg },
    /// 2-address `adc`/`sbb dst, imm32` (tied `dst == lhs`, e.g. `adc d, 0` / `sbb d, 0` for branchless carry add/sub!).
    AdcSbbImm { dst: X64Reg, is64: bool, is_sub: bool, lhs: X64Reg, imm: i32 },
    /// Atomic overflow-checked arithmetic writing `(dst_val, dst_ovf)` (tied `dst_val == lhs`; `dst_val != dst_ovf`).
    IntOvf { dst_val: X64Reg, dst_ovf: X64Reg, ty: Ty, op: OvfOp, lhs: X64Reg, rhs: X64Reg },

    // ---- Compare & Conditional ----
    Cmp { is64: bool, lhs: X64Reg, rhs: X64Reg },
    CmpImm { is64: bool, lhs: X64Reg, imm: i32 },
    /// Compact 8-bit `cmp r8, imm8` (`3C imm8` / `80 /7 imm8`), emitted by peephole when `zext_bits[lhs] <= 8`
    /// and `imm in 128..=255` with unsigned/equality flag consumers (`E|Ne|B|Be|A|Ae`).
    CmpImm8 { lhs: X64Reg, imm: u8 },
    /// Memory-folded `cmp lhs, [mem]`.
    CmpMem { is64: bool, lhs: X64Reg, mem: X64Mem },
    /// `cmp [mem], imm`, on 1, 2, 4 or 8 bytes (`size` is an unsigned one).
    CmpMemImm { size: X64MemSize, mem: X64Mem, imm: i32 },
    Test { is64: bool, lhs: X64Reg, rhs: X64Reg },
    TestImm { is64: bool, lhs: X64Reg, imm: i32 },
    /// `test [mem], imm` on 1, 2, 4, or 8 bytes (`size` is unsigned).
    TestMemImm { size: X64MemSize, mem: X64Mem, imm: i32 },
    /// `bt lhs, bit` (sets `CF = bit`, baseline x86_64; zero `rcx` clobber!).
    Bt { is64: bool, lhs: X64Reg, bit: X64Reg },
    /// `bt lhs, imm8` (sets `CF = bit`, 5 bytes vs 13B `movabs + test` for bits `31..=63`!).
    BtImm { is64: bool, lhs: X64Reg, bit: u8 },
    /// SSE4.1 `ptest vec, vec` (sets `ZF = 1` iff all 128 bits are 0; strictly `+sse4.1` gated, Rosetta-safe!).
    PTest { vec: X64Reg },
    /// `setcc dst8; movzx dst32, dst8` (writes 0 or 1 to GPR `dst`).
    SetCc { dst: X64Reg, cc: X64Cc },
    /// 2-address `cmovcc dst, tval` (tied `dst == fval`: if `cc` then `dst = tval` else keep `fval`).
    CMov { dst: X64Reg, is64: bool, cc: X64Cc, fval: X64Reg, tval: X64Reg },
    /// 2-address memory-folded `cmovcc dst, [mem]` (tied `dst == fval`; emitted ONLY for trap-safe `[rsp + off]` spills!).
    CMovMem { dst: X64Reg, is64: bool, cc: X64Cc, fval: X64Reg, mem: X64Mem },

    // ---- Floating-Point (SSE2 / SSE4.1) ----
    /// 2-address `addsd/subsd/mulsd/divsd` or `ss` (tied `dst == lhs`; 3-op VEX under `+avx`).
    FltBin { dst: X64Reg, is64: bool, op: FltBinOp, lhs: X64Reg, rhs: X64Reg },
    /// 2-address memory-folded `addsd/subsd/mulsd/divsd dst, [mem]` or `ss` (tied `dst == lhs`; 3-op VEX under `+avx`).
    FltBinMem { dst: X64Reg, is64: bool, op: FltBinOp, lhs: X64Reg, mem: X64Mem },
    /// FMA3 fused multiply-add (`+fma`, single IEEE-754 rounding): `dst = a * b + acc` (`vfmadd231ss/sd/ps/pd`).
    Fma { dst: X64Reg, is64: bool, packed: bool, acc: X64Reg, a: X64Reg, b: X64Reg },
    /// 2-address IEEE-754 exact `minss/minsd`/`maxss/maxsd` (`dst = (lhs <|> rhs) ? lhs : rhs`; tied `dst == lhs`, NON-commutative!).
    FltMinMax { dst: X64Reg, is64: bool, is_max: bool, lhs: X64Reg, rhs: X64Reg },
    /// 2-address memory-folded `minss/minsd`/`maxss/maxsd dst, [mem]` (tied `dst == lhs`, NON-commutative!).
    FltMinMaxMem { dst: X64Reg, is64: bool, is_max: bool, lhs: X64Reg, mem: X64Mem },
    /// Unary FP (`Sqrt`, `Neg`, `Abs`, `Floor`, `Ceil`, `Trunc`, `Nearest`).
    FltUn { dst: X64Reg, is64: bool, op: FltUnOp, src: X64Reg },
    /// `ucomiss`/`ucomisd lhs, rhs` (sets ZF, PF, CF for `SetFcc`/`JmpFcc`).
    UComi { is64: bool, lhs: X64Reg, rhs: X64Reg },
    /// Memory-folded `ucomiss`/`ucomisd lhs, [mem]` (baseline SSE2!).
    UComiMem { is64: bool, lhs: X64Reg, mem: X64Mem },
    /// NaN-exact IEEE 754 float comparison result (`0`/`1` into GPR `dst`) consuming flags from `UComi`.
    SetFcc { dst: X64Reg, op: FCmpOp },
    IntToFlt { dst: X64Reg, dst_64: bool, src_64: bool, signed: bool, src: X64Reg },
    FltToInt { dst: X64Reg, dst_64: bool, src_64: bool, signed: bool, src: X64Reg },
    FpCvt { dst: X64Reg, to_64: bool, src: X64Reg },
    /// `movd`/`movq` bitcast between GPR and XMM (`to_xmm = true`: GPR -> XMM; `false`: XMM -> GPR).
    MovGprXmm { dst: X64Reg, src: X64Reg, is64: bool, to_xmm: bool },

    // ---- Memory ----
    Load { dst: X64Reg, size: X64MemSize, mem: X64Mem },
    Store { src: X64Reg, size: X64MemSize, mem: X64Mem },
    /// Direct immediate store `mov [mem], imm` (`1/2/4/8` bytes; zero GPR pressure!).
    StoreImm { size: X64MemSize, mem: X64Mem, imm: i32 },
    /// Bulk copy between two local `StackSlot`s (uses `SCRATCH_GPR`/`SCRATCH_XMM` only).
    SlotCopy { dst_slot: SlotId, dst_off: u32, src_slot: SlotId, src_off: u32, len: u32 },
    /// Bulk copy between two pointer registers (uses `SCRATCH_GPR`/`SCRATCH_XMM` only).
    MemCpy { dst: X64Reg, src: X64Reg, len: u32 },
    /// Non-faulting software cache prefetch (`prefetcht0/t1/t2/nta` `0F 18 /r` or `prefetchw` `0F 0D /1`; SSE1 baseline!).
    Prefetch {
        mem: X64Mem,
        access: crate::prefetch::PrefetchAccess,
        locality: crate::prefetch::PrefetchLocality,
    },

    // ---- Atomics ----
    AtomicLoad { dst: X64Reg, ty: Ty, ord: AtomicOrd, ptr: X64Reg },
    AtomicStore { ty: Ty, ord: AtomicOrd, ptr: X64Reg, val: X64Reg },
    /// Atomic RMW (`lock xadd` / `xchg` / `lock cmpxchg` loop; non-`Add`/`Sub`/`Xchg` ops clobber `RAX`!).
    AtomicRmw { dst: X64Reg, ty: Ty, op: AtomicRmwOp, ord: AtomicOrd, ptr: X64Reg, val: X64Reg },
    /// `lock cmpxchg [ptr], desired`: implicitly reads expected in `RAX`, writes old to `RAX`, sets `dst_ok` (`0`/`1`).
    AtomicCas { dst_ok: X64Reg, ty: Ty, ord: AtomicOrd, ptr: X64Reg, desired: X64Reg },
    Fence { ord: AtomicOrd },

    // ---- 128-bit SSE2 / SSE4.1 SIMD (`V128`) ----
    /// 1-instruction zero (`pxor dst, dst`) or all-ones (`pcmpeqd dst, dst`) vector constant (0 GPR->XMM transfer!).
    VecConst { dst: X64Reg, all_ones: bool },
    /// 128-bit constant loaded via 1-insn PC-relative `[v]movdqu xmm, [rip + disp32]` from trailing 16B literal pool.
    VecConst128 { dst: X64Reg, lo: u64, hi: u64 },
    VecSplat { dst: X64Reg, elem: VecElem, src: X64Reg },
    /// 2-address vector binary op (tied `dst == lhs`).
    VecBin { dst: X64Reg, elem: VecElem, op: VecBinOp, lhs: X64Reg, rhs: X64Reg },
    /// 2-address 16B-aligned memory-folded vector binary op `op dst, [mem]` (tied `dst == lhs`; folds `[rsp+off]` spills!).
    VecBinMem { dst: X64Reg, elem: VecElem, op: VecBinOp, lhs: X64Reg, mem: X64Mem },
    /// 2-address vector unary op (tied `dst == src`).
    VecUn { dst: X64Reg, elem: VecElem, op: VecUnOp, src: X64Reg },
    /// 2-address per-bit select `(mask & tval) | (!mask & fval)` (tied `dst == fval`; uses `SCRATCH_XMM`).
    VecBsl { dst: X64Reg, mask: X64Reg, tval: X64Reg, fval: X64Reg },
    /// 1-instruction SSE4.1 byte-mask select `pblendvb dst, tval, <xmm0>` (tied `dst == fval`, implicitly reads `XMM0`).
    /// Used when the mask is provably a byte-uniform comparison result (`CmEq`/`CmGtS`/`CmLtS`/`CmGtU`).
    VecBlendv { dst: X64Reg, fval: X64Reg, tval: X64Reg },
    VecExtract { dst: X64Reg, elem: VecElem, vec: X64Reg, lane: u8 },
    /// 2-address lane insert (tied `dst == vec`).
    VecInsert { dst: X64Reg, elem: VecElem, vec: X64Reg, lane: u8, val: X64Reg },
    /// Horizontal sum reduction across all lanes of `vec` into scalar `dst` (GPR for int, XMM for float).
    VecReduceAdd { dst: X64Reg, elem: VecElem, vec: X64Reg },
    /// `dst` (GPR) = `0` iff every bit of `vec` (XMM) is 0, else non-zero (`is_mask`: `vec` is byte-uniform `0x00`/`0xFF`).
    VecAnyTrue { dst: X64Reg, vec: X64Reg, is_mask: bool },
    /// `dst` (GPR) = index of lowest true lane of `elem` in byte-uniform `mask` (XMM), or lane count if none.
    VecFirstTrue { dst: X64Reg, elem: VecElem, mask: X64Reg },
    /// SSSE3 16-byte hardware table lookup (`pshufb`, tied `dst == table`; exact ARM64 `tbl` 0-on-OOB when `!idx_lt16`).
    VecTbl { dst: X64Reg, table: X64Reg, idx: X64Reg, idx_lt16: bool },
    /// Baseline SSE2 `punpcklqdq dst, hi` (tied `dst == lo`, or 3-op `vpunpcklqdq` under `+avx`): packs low 64 bits
    /// of `lo` and low 64 bits of `hi` into `dst[0..64]` and `dst[64..128]`.
    VecUnpackLo64 { dst: X64Reg, lo: X64Reg, hi: X64Reg },
    /// Baseline SSE2 `pandn dst, rhs` (tied `dst == not_lhs`, or 3-op `vpandn` under `+avx`): `dst = (!not_lhs) & rhs`.
    VecAndNot { dst: X64Reg, not_lhs: X64Reg, rhs: X64Reg },
    /// Baseline SSE2/SSSE3/AVX 32-bit lane rotate-right by `ror_amt` (`1..=31`):
    /// `ror_amt == 16`: `pshuflw+pshufhw 0xB1`; `pshufb`: 1-insn SSSE3/AVX `[v]pshufb [rip+mask]` (`ror_amt = 8|24`);
    /// else `psrld + pslld + por` via `SCRATCH_XMM` (0 spills!).
    VecRot32Imm { dst: X64Reg, src: X64Reg, ror_amt: u8, pshufb: bool },

    // ---- Calls & Control Flow ----
    /// Function call. Live ABI arg regs are placed right before via `ParCopy`; returns copied out right after.
    Call {
        target: X64CallTarget,
        /// Physical GPR arg regs live into this call (hardware bitmask `0..=15`).
        arg_gpr_mask: u16,
        /// Physical XMM arg regs live into this call (bitmask `0..=7`).
        arg_xmm_mask: u16,
        /// Physical GPR ret regs defined by this call (`1<<RAX`, `1<<RDX`).
        ret_gpr_mask: u16,
        /// Physical XMM ret regs defined by this call (`1<<0`, `1<<1`).
        ret_xmm_mask: u16,
        /// Physical GPRs / XMMs this call may overwrite, its results included (`1 << r`). Everything the ABI lets it,
        /// unless the callee's code is known (`x64::ipra`).
        clobber_gpr: u16,
        clobber_xmm: u16,
        lpad: Option<u32>,
        lpad_catch: bool,
    },
    Jmp(u32),
    Jcc { cc: X64Cc, target: u32 },
    /// NaN-exact float conditional branch consuming flags from immediately preceding `UComi`.
    JmpFcc { op: FCmpOp, target: u32 },
    /// Dense O(1) inline PIE PC-relative 32-bit jump table (`idx` is provably zero-extended `0..targets.len()`).
    /// `tmp` is `X64Reg::INVALID` pre-peep; `peep` assigns a dead caller-saved GPR to eliminate `push`/`pop`!
    JmpTable { idx: X64Reg, tmp: X64Reg, targets: Vec<u32> },
    /// Function return (epilogue + `ret`; return values already placed in `RAX`/`RDX`/`XMM0`/`XMM1`).
    Ret { ret_gpr_mask: u16, ret_xmm_mask: u16 },
    /// Tail call (epilogue + `jmp target` / `jmp reg`).
    TailCall { target: X64CallTarget, arg_gpr_mask: u16, arg_xmm_mask: u16 },
    /// `ud2` trap.
    Trap,
}

impl X64Inst {
    /// Returns `Some((dst, tied_src))` when x86_64 2-address encoding requires `dst` and `tied_src` to share the
    /// same physical register after `regalloc` (or have `Mov(dst, tied_src)` inserted before the instruction).
    #[inline]
    pub fn tied_operand(&self) -> Option<(X64Reg, X64Reg)> {
        match *self {
            X64Inst::VecBin { dst, elem, op: VecBinOp::CmLtS, rhs, .. }
                if matches!(elem, VecElem::I8 | VecElem::I16 | VecElem::I32 | VecElem::I64) =>
            {
                Some((dst, rhs))
            }
            X64Inst::VecBin { dst, elem, op: VecBinOp::CmGtS, rhs, .. }
                if matches!(elem, VecElem::F32 | VecElem::F64) =>
            {
                Some((dst, rhs))
            }
            X64Inst::VecBin {
                op: VecBinOp::MulWideLoU
                    | VecBinOp::MulWideHiU
                    | VecBinOp::MulWideLoS
                    | VecBinOp::MulWideHiS,
                ..
            } => None,
            X64Inst::Alu { dst, lhs, .. }
            | X64Inst::AluImm { dst, lhs, .. }
            | X64Inst::AluMem { dst, lhs, .. }
            | X64Inst::Imul { dst, lhs, .. }
            | X64Inst::ImulMem { dst, lhs, .. }
            | X64Inst::ShiftImm { dst, lhs, .. }
            | X64Inst::ShiftCl { dst, lhs, .. }
            | X64Inst::ShldShrdImm { dst, lhs, .. }
            | X64Inst::AdcSbb { dst, lhs, .. }
            | X64Inst::AdcSbbImm { dst, lhs, .. }
            | X64Inst::FltBin { dst, lhs, .. }
            | X64Inst::FltBinMem { dst, lhs, .. }
            | X64Inst::FltMinMax { dst, lhs, .. }
            | X64Inst::FltMinMaxMem { dst, lhs, .. }
            | X64Inst::VecBin { dst, lhs, .. }
            | X64Inst::VecBinMem { dst, lhs, .. } => Some((dst, lhs)),
            X64Inst::IntOvf { dst_val, lhs, .. } => Some((dst_val, lhs)),
            X64Inst::CMov { dst, fval, .. }
            | X64Inst::CMovMem { dst, fval, .. }
            | X64Inst::Fma { dst, acc: fval, .. }
            | X64Inst::VecBsl { dst, fval, .. }
            | X64Inst::VecBlendv { dst, fval, .. } => Some((dst, fval)),
            X64Inst::Unary { dst, op, src, .. }
                if matches!(op, X64UnaryOp::Neg | X64UnaryOp::Not | X64UnaryOp::Bswap | X64UnaryOp::Bswap16) =>
            {
                Some((dst, src))
            }
            X64Inst::VecUn { dst, src, .. } => Some((dst, src)),
            X64Inst::VecInsert { dst, vec, .. } => Some((dst, vec)),
            X64Inst::VecTbl { dst, table, .. } => Some((dst, table)),
            X64Inst::VecUnpackLo64 { dst, lo, .. } => Some((dst, lo)),
            X64Inst::VecAndNot { dst, not_lhs, .. } => Some((dst, not_lhs)),
            _ => None,
        }
    }

    /// Returns a secondary coalescing pair `(dst, other_src)` for commutative 2-address ops and `CMov` (which can
    /// invert its condition code when `dst == tval`), eliminating extra `mov`/`movaps` copies when the primary
    /// tied source stays live!
    #[inline]
    pub fn secondary_buddy(&self) -> Option<(X64Reg, X64Reg)> {
        match *self {
            X64Inst::Alu { dst, op, rhs, .. } if !matches!(op, X64AluOp::Sub) => Some((dst, rhs)),
            X64Inst::Imul { dst, rhs, .. } => Some((dst, rhs)),
            X64Inst::AdcSbb { dst, is_sub: false, rhs, .. } => Some((dst, rhs)),
            X64Inst::CMov { dst, tval, .. } => Some((dst, tval)),
            X64Inst::FltBin { dst, op, rhs, .. } if matches!(op, FltBinOp::FAdd | FltBinOp::FMul) => Some((dst, rhs)),
            X64Inst::VecBin { dst, op, rhs, .. } if Self::vec_bin_is_comm(op) => Some((dst, rhs)),
            X64Inst::VecRot32Imm { dst, src, .. } => Some((dst, src)),
            _ => None,
        }
    }

    /// Physical GPR bitmask (`0..=15`) clobbered (written implicitly) by this instruction.
    #[inline]
    pub fn clobber_gpr_mask(&self) -> u16 {
        match *self {
            X64Inst::Call { clobber_gpr, .. } => clobber_gpr,
            X64Inst::MulHi { .. } | X64Inst::DivMod { .. } => (1 << RAX) | (1 << RDX),
            X64Inst::AtomicCas { .. } => 1 << RAX,
            X64Inst::AtomicRmw { op, .. }
                if !matches!(op, AtomicRmwOp::Xchg | AtomicRmwOp::Add | AtomicRmwOp::Sub) =>
            {
                1 << RAX
            }
            _ => 0,
        }
    }

    /// Physical XMM bitmask (`0..=15`) clobbered by this instruction.
    #[inline]
    pub fn clobber_xmm_mask(&self) -> u16 {
        match *self {
            X64Inst::Call { clobber_xmm, .. } => clobber_xmm,
            _ => 0,
        }
    }

    /// Whether emitting `VecBin { elem, op, .. }` (once 2-address tied) unconditionally clobbers `SCRATCH_XMM`.
    #[inline]
    pub fn vec_bin_always_uses_scratch_xmm(elem: VecElem, op: VecBinOp) -> bool {
        match (op, elem) {
            (
                VecBinOp::MulWideLoU
                | VecBinOp::MulWideHiU
                | VecBinOp::MulWideLoS
                | VecBinOp::MulWideHiS
                | VecBinOp::CmGtU,
                _,
            ) => true,
            (VecBinOp::CmEq | VecBinOp::CmGtS | VecBinOp::CmLtS, VecElem::I64) => true,
            (
                VecBinOp::Add
                | VecBinOp::Sub
                | VecBinOp::Mul
                | VecBinOp::AddSatS
                | VecBinOp::AddSatU
                | VecBinOp::SubSatS
                | VecBinOp::SubSatU
                | VecBinOp::AvgU
                | VecBinOp::MulHiU
                | VecBinOp::MaddUbs
                | VecBinOp::MaddWd
                | VecBinOp::And
                | VecBinOp::Or
                | VecBinOp::Xor
                | VecBinOp::MinS
                | VecBinOp::MaxS
                | VecBinOp::MinU
                | VecBinOp::MaxU
                | VecBinOp::CmEq
                | VecBinOp::CmGtS
                | VecBinOp::CmLtS
                | VecBinOp::FAdd
                | VecBinOp::FSub
                | VecBinOp::FMul
                | VecBinOp::FDiv
                | VecBinOp::FMin
                | VecBinOp::FMax
                | VecBinOp::ZipLo
                | VecBinOp::ZipHi,
                _,
            ) => false,
            _ => true,
        }
    }

    /// True if `op` is commutative on 128-bit vector lanes (`a op b == b op a`).
    #[inline]
    pub fn vec_bin_is_comm(op: VecBinOp) -> bool {
        matches!(
            op,
            VecBinOp::Add
                | VecBinOp::Mul
                | VecBinOp::AddSatS
                | VecBinOp::AddSatU
                | VecBinOp::AvgU
                | VecBinOp::MulHiU
                | VecBinOp::MaddWd
                | VecBinOp::And
                | VecBinOp::Or
                | VecBinOp::Xor
                | VecBinOp::MinS
                | VecBinOp::MinU
                | VecBinOp::MaxS
                | VecBinOp::MaxU
                | VecBinOp::CmEq
                | VecBinOp::FAdd
                | VecBinOp::FMul
        )
    }

    /// Whether the emitted form of this instruction overwrites `SCRATCH_GPR` / `SCRATCH_XMM`. None of its operands may
    /// then be in that register, and what the register held is gone afterwards.
    pub fn scratch_use(&self) -> (bool, bool) {
        match *self {
            X64Inst::MemCpy { .. }
            | X64Inst::SlotCopy { .. }
            | X64Inst::FltToInt { .. } => (true, true),
            X64Inst::VecReduceAdd { elem, .. } => {
                (!matches!(elem, VecElem::I64 | VecElem::F32 | VecElem::F64), true)
            }
            X64Inst::VecUn { elem, op, .. } => {
                use crate::ir::VecUnOp;
                let uses_sx = match (elem, op) {
                    (_, VecUnOp::Not | VecUnOp::ExtLoU | VecUnOp::ExtHiU) => true,
                    (VecElem::I8 | VecElem::I16 | VecElem::I32 | VecElem::I64, VecUnOp::Neg) => true,
                    (VecElem::I64, VecUnOp::Abs | VecUnOp::SShrImm(_)) => true,
                    _ => false,
                };
                (false, uses_sx)
            }
            X64Inst::JmpTable { .. }
            | X64Inst::TailCall { .. }
            | X64Inst::AtomicStore { ord: AtomicOrd::AcqRel, .. }
            | X64Inst::AtomicRmw { .. }
            | X64Inst::IntOvf { .. }
            | X64Inst::Unary { op: X64UnaryOp::BitRev | X64UnaryOp::Tzcnt, .. }
            | X64Inst::SetFcc { op: FCmpOp::Eq | FCmpOp::Ne | FCmpOp::Lt | FCmpOp::Le, .. }
            | X64Inst::IntToFlt { signed: false, .. } => (true, false),
            X64Inst::DivMod { rhs, .. } => (rhs == X64Reg::phys(RDX), false),
            X64Inst::VecSplat { elem: VecElem::I8, .. } => (false, true),
            X64Inst::VecBin { dst, elem, op, lhs, rhs } => {
                let needs_sx = if Self::vec_bin_always_uses_scratch_xmm(elem, op) {
                    true
                } else if (op == VecBinOp::CmLtS && matches!(elem, VecElem::I8 | VecElem::I16 | VecElem::I32))
                    || (op == VecBinOp::CmGtS && matches!(elem, VecElem::F32 | VecElem::F64))
                {
                    dst.is_phys() && dst != rhs && dst == lhs
                } else if !Self::vec_bin_is_comm(op) {
                    dst.is_phys() && dst != lhs && dst == rhs
                } else {
                    false
                };
                (false, needs_sx)
            }
            X64Inst::VecRot32Imm { ror_amt, pshufb, .. } => {
                (false, !pshufb && (ror_amt & 31) != 0 && (ror_amt & 31) != 16)
            }
            X64Inst::VecBsl { .. } => (false, true),
            X64Inst::VecExtract { elem: VecElem::I64, lane, .. } => (false, lane & 1 != 0),
            X64Inst::VecAnyTrue { is_mask, .. } => (false, !is_mask),
            X64Inst::VecFirstTrue { .. } => (true, false),
            X64Inst::VecBlendv { dst, fval, tval } => (false, dst != fval && dst == tval),
            X64Inst::Fma { dst, acc, a, b, .. } => (false, dst != acc && (dst == a || dst == b)),
            X64Inst::VecInsert { dst, elem, vec, val, .. } => {
                (false, elem == VecElem::I64 || (dst != vec && dst == val))
            }
            X64Inst::VecTbl { dst, table, idx, idx_lt16 } => {
                if idx_lt16 {
                    (false, dst != table && dst == idx)
                } else {
                    (true, true)
                }
            }
            X64Inst::VecUnpackLo64 { dst, lo, hi } => (false, dst != lo && dst == hi),
            X64Inst::VecAndNot { dst, not_lhs, rhs } => (false, dst != not_lhs && dst == rhs),
            _ => (false, false),
        }
    }

    #[inline]
    pub fn is_terminator(&self) -> bool {
        matches!(
            self,
            X64Inst::Jmp(_)
                | X64Inst::Jcc { .. }
                | X64Inst::JmpFcc { .. }
                | X64Inst::JmpTable { .. }
                | X64Inst::Ret { .. }
                | X64Inst::TailCall { .. }
                | X64Inst::Trap
        )
    }

    #[inline]
    pub fn is_call_like(&self) -> bool {
        matches!(self, X64Inst::Call { .. })
    }

    /// Visits every register read by this instruction (including implicit fixed physical regs like `RAX`, `RCX`,
    /// and call/return ABI masks!).
    pub fn for_each_use(&self, mut f: impl FnMut(X64Reg)) {
        match self {
            X64Inst::Nop
            | X64Inst::MovImm { .. }
            | X64Inst::GlobalAddr { .. }
            | X64Inst::TlsAddr { .. }
            | X64Inst::SetCc { .. }
            | X64Inst::SetFcc { .. }
            | X64Inst::SlotCopy { .. }
            | X64Inst::Fence { .. }
            | X64Inst::VecConst { .. }
            | X64Inst::VecConst128 { .. }
            | X64Inst::Jmp(_)
            | X64Inst::Jcc { .. }
            | X64Inst::JmpFcc { .. }
            | X64Inst::Trap => {}
            X64Inst::Mov { src, .. }
            | X64Inst::AluImm { lhs: src, .. }
            | X64Inst::ImulImm { src, .. }
            | X64Inst::ShiftImm { lhs: src, .. }
            | X64Inst::Rorx { src, .. }
            | X64Inst::Unary { src, .. }
            | X64Inst::Extend { src, .. }
            | X64Inst::AdcSbbImm { lhs: src, .. }
            | X64Inst::CmpImm { lhs: src, .. }
            | X64Inst::CmpImm8 { lhs: src, .. }
            | X64Inst::TestImm { lhs: src, .. }
            | X64Inst::BtImm { lhs: src, .. }
            | X64Inst::FltUn { src, .. }
            | X64Inst::IntToFlt { src, .. }
            | X64Inst::FltToInt { src, .. }
            | X64Inst::FpCvt { src, .. }
            | X64Inst::MovGprXmm { src, .. }
            | X64Inst::AtomicLoad { ptr: src, .. }
            | X64Inst::VecSplat { src, .. }
            | X64Inst::VecUn { src, .. }
            | X64Inst::VecRot32Imm { src, .. }
            | X64Inst::VecExtract { vec: src, .. }
            | X64Inst::VecReduceAdd { vec: src, .. }
            | X64Inst::VecAnyTrue { vec: src, .. }
            | X64Inst::VecFirstTrue { mask: src, .. }
            | X64Inst::PTest { vec: src }
            | X64Inst::JmpTable { idx: src, .. } => f(*src),
            X64Inst::ParCopy(moves) => {
                for m in moves {
                    f(m.src);
                }
            }
            X64Inst::Lea { mem, .. }
            | X64Inst::Load { mem, .. }
            | X64Inst::ImulMemImm { mem, .. }
            | X64Inst::AluToMemImm { mem, .. }
            | X64Inst::CmpMemImm { mem, .. }
            | X64Inst::TestMemImm { mem, .. }
            | X64Inst::StoreImm { mem, .. }
            | X64Inst::Prefetch { mem, .. } => mem.for_each_use(f),
            X64Inst::Store { src, mem, .. } | X64Inst::AluToMem { src, mem, .. } => {
                f(*src);
                mem.for_each_use(f);
            }
            X64Inst::AluMem { lhs, mem, .. }
            | X64Inst::ImulMem { lhs, mem, .. }
            | X64Inst::CmpMem { lhs, mem, .. }
            | X64Inst::CMovMem { fval: lhs, mem, .. }
            | X64Inst::FltBinMem { lhs, mem, .. }
            | X64Inst::FltMinMaxMem { lhs, mem, .. }
            | X64Inst::UComiMem { lhs, mem, .. }
            | X64Inst::VecBinMem { lhs, mem, .. } => {
                f(*lhs);
                mem.for_each_use(f);
            }
            X64Inst::Alu { lhs, rhs, .. }
            | X64Inst::Andn { not_lhs: lhs, rhs, .. }
            | X64Inst::BmiShift { lhs, rhs, .. }
            | X64Inst::Bzhi { src: lhs, idx: rhs, .. }
            | X64Inst::ShldShrdImm { lhs, src: rhs, .. }
            | X64Inst::Imul { lhs, rhs, .. }
            | X64Inst::AdcSbb { lhs, rhs, .. }
            | X64Inst::IntOvf { lhs, rhs, .. }
            | X64Inst::Cmp { lhs, rhs, .. }
            | X64Inst::Test { lhs, rhs, .. }
            | X64Inst::Bt { lhs, bit: rhs, .. }
            | X64Inst::FltBin { lhs, rhs, .. }
            | X64Inst::FltMinMax { lhs, rhs, .. }
            | X64Inst::UComi { lhs, rhs, .. }
            | X64Inst::VecBin { lhs, rhs, .. }
            | X64Inst::VecTbl { table: lhs, idx: rhs, .. }
            | X64Inst::VecUnpackLo64 { lo: lhs, hi: rhs, .. }
            | X64Inst::VecAndNot { not_lhs: lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            X64Inst::CMov { fval, tval, .. } => {
                f(*fval);
                f(*tval);
            }
            X64Inst::MulHi { rhs, .. } | X64Inst::DivMod { rhs, .. } => {
                f(X64Reg::phys(RAX));
                f(*rhs);
            }
            X64Inst::Mulx { rhs, .. } => {
                f(X64Reg::phys(RDX));
                f(*rhs);
            }
            X64Inst::Fma { acc, a, b, .. } => {
                f(*acc);
                f(*a);
                f(*b);
            }
            X64Inst::ShiftCl { lhs, .. } => {
                f(*lhs);
                f(X64Reg::phys(RCX));
            }
            X64Inst::MemCpy { dst, src, .. } => {
                f(*dst);
                f(*src);
            }
            X64Inst::AtomicStore { ptr, val, .. } | X64Inst::AtomicRmw { ptr, val, .. } => {
                f(*ptr);
                f(*val);
            }
            X64Inst::AtomicCas { ptr, desired, .. } => {
                f(X64Reg::phys(RAX));
                f(*ptr);
                f(*desired);
            }
            X64Inst::VecBsl { mask, tval, fval, .. } => {
                f(*mask);
                f(*tval);
                f(*fval);
            }
            X64Inst::VecBlendv { fval, tval, .. } => {
                f(X64Reg::phys(0)); // implicit XMM0 byte-mask
                f(*fval);
                f(*tval);
            }
            X64Inst::VecInsert { vec, val, .. } => {
                f(*vec);
                f(*val);
            }
            X64Inst::Call { target, arg_gpr_mask, arg_xmm_mask, .. }
            | X64Inst::TailCall { target, arg_gpr_mask, arg_xmm_mask } => {
                if let X64CallTarget::Indirect(r) = *target {
                    f(r);
                }
                for r in 0..16u8 {
                    if (arg_gpr_mask & (1 << r)) != 0 {
                        f(X64Reg::phys(r));
                    }
                }
                for r in 0..16u8 {
                    if (arg_xmm_mask & (1 << r)) != 0 {
                        f(X64Reg::phys(r));
                    }
                }
            }
            X64Inst::Ret { ret_gpr_mask, ret_xmm_mask } => {
                for r in 0..16u8 {
                    if (ret_gpr_mask & (1 << r)) != 0 {
                        f(X64Reg::phys(r));
                    }
                }
                for r in 0..16u8 {
                    if (ret_xmm_mask & (1 << r)) != 0 {
                        f(X64Reg::phys(r));
                    }
                }
            }
        }
    }

    /// Visits every register operand read by this instruction mutably (virtual/explicit operands only; does NOT
    /// expose synthetic implicit `RAX`/`RCX` registers).
    pub fn for_each_use_mut(&mut self, mut f: impl FnMut(&mut X64Reg)) {
        match self {
            X64Inst::Nop
            | X64Inst::MovImm { .. }
            | X64Inst::GlobalAddr { .. }
            | X64Inst::TlsAddr { .. }
            | X64Inst::SetCc { .. }
            | X64Inst::SetFcc { .. }
            | X64Inst::SlotCopy { .. }
            | X64Inst::Fence { .. }
            | X64Inst::VecConst { .. }
            | X64Inst::VecConst128 { .. }
            | X64Inst::Jmp(_)
            | X64Inst::Jcc { .. }
            | X64Inst::JmpFcc { .. }
            | X64Inst::Ret { .. }
            | X64Inst::Trap => {}
            X64Inst::Mov { src, .. }
            | X64Inst::AluImm { lhs: src, .. }
            | X64Inst::ImulImm { src, .. }
            | X64Inst::MulHi { rhs: src, .. }
            | X64Inst::Mulx { rhs: src, .. }
            | X64Inst::DivMod { rhs: src, .. }
            | X64Inst::ShiftImm { lhs: src, .. }
            | X64Inst::ShiftCl { lhs: src, .. }
            | X64Inst::Rorx { src, .. }
            | X64Inst::Unary { src, .. }
            | X64Inst::Extend { src, .. }
            | X64Inst::AdcSbbImm { lhs: src, .. }
            | X64Inst::CmpImm { lhs: src, .. }
            | X64Inst::CmpImm8 { lhs: src, .. }
            | X64Inst::TestImm { lhs: src, .. }
            | X64Inst::BtImm { lhs: src, .. }
            | X64Inst::FltUn { src, .. }
            | X64Inst::IntToFlt { src, .. }
            | X64Inst::FltToInt { src, .. }
            | X64Inst::FpCvt { src, .. }
            | X64Inst::MovGprXmm { src, .. }
            | X64Inst::AtomicLoad { ptr: src, .. }
            | X64Inst::VecSplat { src, .. }
            | X64Inst::VecUn { src, .. }
            | X64Inst::VecRot32Imm { src, .. }
            | X64Inst::VecExtract { vec: src, .. }
            | X64Inst::VecReduceAdd { vec: src, .. }
            | X64Inst::VecAnyTrue { vec: src, .. }
            | X64Inst::VecFirstTrue { mask: src, .. }
            | X64Inst::PTest { vec: src }
            | X64Inst::JmpTable { idx: src, .. } => f(src),
            X64Inst::ParCopy(moves) => {
                for m in moves {
                    f(&mut m.src);
                }
            }
            X64Inst::Lea { mem, .. }
            | X64Inst::Load { mem, .. }
            | X64Inst::ImulMemImm { mem, .. }
            | X64Inst::AluToMemImm { mem, .. }
            | X64Inst::CmpMemImm { mem, .. }
            | X64Inst::TestMemImm { mem, .. }
            | X64Inst::StoreImm { mem, .. }
            | X64Inst::Prefetch { mem, .. } => mem.for_each_use_mut(f),
            X64Inst::Store { src, mem, .. } | X64Inst::AluToMem { src, mem, .. } => {
                f(src);
                mem.for_each_use_mut(f);
            }
            X64Inst::AluMem { lhs, mem, .. }
            | X64Inst::ImulMem { lhs, mem, .. }
            | X64Inst::CmpMem { lhs, mem, .. }
            | X64Inst::CMovMem { fval: lhs, mem, .. }
            | X64Inst::FltBinMem { lhs, mem, .. }
            | X64Inst::FltMinMaxMem { lhs, mem, .. }
            | X64Inst::UComiMem { lhs, mem, .. }
            | X64Inst::VecBinMem { lhs, mem, .. } => {
                f(lhs);
                mem.for_each_use_mut(f);
            }
            X64Inst::Alu { lhs, rhs, .. }
            | X64Inst::Andn { not_lhs: lhs, rhs, .. }
            | X64Inst::BmiShift { lhs, rhs, .. }
            | X64Inst::Bzhi { src: lhs, idx: rhs, .. }
            | X64Inst::ShldShrdImm { lhs, src: rhs, .. }
            | X64Inst::Imul { lhs, rhs, .. }
            | X64Inst::AdcSbb { lhs, rhs, .. }
            | X64Inst::IntOvf { lhs, rhs, .. }
            | X64Inst::Cmp { lhs, rhs, .. }
            | X64Inst::Test { lhs, rhs, .. }
            | X64Inst::Bt { lhs, bit: rhs, .. }
            | X64Inst::FltBin { lhs, rhs, .. }
            | X64Inst::FltMinMax { lhs, rhs, .. }
            | X64Inst::UComi { lhs, rhs, .. }
            | X64Inst::VecBin { lhs, rhs, .. }
            | X64Inst::VecTbl { table: lhs, idx: rhs, .. }
            | X64Inst::VecUnpackLo64 { lo: lhs, hi: rhs, .. }
            | X64Inst::VecAndNot { not_lhs: lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            X64Inst::CMov { fval, tval, .. } => {
                f(fval);
                f(tval);
            }
            X64Inst::MemCpy { dst, src, .. } => {
                f(dst);
                f(src);
            }
            X64Inst::AtomicStore { ptr, val, .. } | X64Inst::AtomicRmw { ptr, val, .. } => {
                f(ptr);
                f(val);
            }
            X64Inst::AtomicCas { ptr, desired, .. } => {
                f(ptr);
                f(desired);
            }
            X64Inst::Fma { acc, a, b, .. } => {
                f(acc);
                f(a);
                f(b);
            }
            X64Inst::VecBsl { mask, tval, fval, .. } => {
                f(mask);
                f(tval);
                f(fval);
            }
            X64Inst::VecBlendv { fval, tval, .. } => {
                f(fval);
                f(tval);
            }
            X64Inst::VecInsert { vec, val, .. } => {
                f(vec);
                f(val);
            }
            X64Inst::Call { target, .. } | X64Inst::TailCall { target, .. } => {
                if let X64CallTarget::Indirect(r) = target {
                    f(r);
                }
            }
        }
    }

    /// Visits every register written by this instruction (including implicit `RAX`/`RDX` on `MulHi`/`DivMod`/`AtomicCas`).
    pub fn for_each_def(&self, mut f: impl FnMut(X64Reg)) {
        match self {
            X64Inst::Nop
            | X64Inst::AluToMem { .. }
            | X64Inst::AluToMemImm { .. }
            | X64Inst::Cmp { .. }
            | X64Inst::CmpImm { .. }
            | X64Inst::CmpImm8 { .. }
            | X64Inst::CmpMem { .. }
            | X64Inst::CmpMemImm { .. }
            | X64Inst::Test { .. }
            | X64Inst::TestImm { .. }
            | X64Inst::TestMemImm { .. }
            | X64Inst::Bt { .. }
            | X64Inst::BtImm { .. }
            | X64Inst::PTest { .. }
            | X64Inst::UComi { .. }
            | X64Inst::UComiMem { .. }
            | X64Inst::Store { .. }
            | X64Inst::StoreImm { .. }
            | X64Inst::SlotCopy { .. }
            | X64Inst::MemCpy { .. }
            | X64Inst::Prefetch { .. }
            | X64Inst::AtomicStore { .. }
            | X64Inst::Fence { .. }
            | X64Inst::Jmp(_)
            | X64Inst::Jcc { .. }
            | X64Inst::JmpFcc { .. }
            | X64Inst::JmpTable { .. }
            | X64Inst::Ret { .. }
            | X64Inst::TailCall { .. }
            | X64Inst::Trap => {}
            X64Inst::MovImm { dst, .. }
            | X64Inst::Mov { dst, .. }
            | X64Inst::Lea { dst, .. }
            | X64Inst::GlobalAddr { dst, .. }
            | X64Inst::TlsAddr { dst, .. }
            | X64Inst::Alu { dst, .. }
            | X64Inst::AluImm { dst, .. }
            | X64Inst::AluMem { dst, .. }
            | X64Inst::Imul { dst, .. }
            | X64Inst::ImulMem { dst, .. }
            | X64Inst::ImulImm { dst, .. }
            | X64Inst::ImulMemImm { dst, .. }
            | X64Inst::ShiftImm { dst, .. }
            | X64Inst::ShiftCl { dst, .. }
            | X64Inst::Andn { dst, .. }
            | X64Inst::BmiShift { dst, .. }
            | X64Inst::Bzhi { dst, .. }
            | X64Inst::Rorx { dst, .. }
            | X64Inst::ShldShrdImm { dst, .. }
            | X64Inst::Unary { dst, .. }
            | X64Inst::Extend { dst, .. }
            | X64Inst::AdcSbb { dst, .. }
            | X64Inst::AdcSbbImm { dst, .. }
            | X64Inst::SetCc { dst, .. }
            | X64Inst::CMov { dst, .. }
            | X64Inst::CMovMem { dst, .. }
            | X64Inst::FltBin { dst, .. }
            | X64Inst::FltBinMem { dst, .. }
            | X64Inst::Fma { dst, .. }
            | X64Inst::FltMinMax { dst, .. }
            | X64Inst::FltMinMaxMem { dst, .. }
            | X64Inst::FltUn { dst, .. }
            | X64Inst::SetFcc { dst, .. }
            | X64Inst::IntToFlt { dst, .. }
            | X64Inst::FltToInt { dst, .. }
            | X64Inst::FpCvt { dst, .. }
            | X64Inst::MovGprXmm { dst, .. }
            | X64Inst::Load { dst, .. }
            | X64Inst::AtomicLoad { dst, .. }
            | X64Inst::AtomicRmw { dst, .. }
            | X64Inst::VecConst { dst, .. }
            | X64Inst::VecConst128 { dst, .. }
            | X64Inst::VecSplat { dst, .. }
            | X64Inst::VecBin { dst, .. }
            | X64Inst::VecBinMem { dst, .. }
            | X64Inst::VecUn { dst, .. }
            | X64Inst::VecBsl { dst, .. }
            | X64Inst::VecBlendv { dst, .. }
            | X64Inst::VecExtract { dst, .. }
            | X64Inst::VecInsert { dst, .. }
            | X64Inst::VecReduceAdd { dst, .. }
            | X64Inst::VecAnyTrue { dst, .. }
            | X64Inst::VecFirstTrue { dst, .. }
            | X64Inst::VecTbl { dst, .. }
            | X64Inst::VecUnpackLo64 { dst, .. }
            | X64Inst::VecAndNot { dst, .. }
            | X64Inst::VecRot32Imm { dst, .. } => f(*dst),
            X64Inst::ParCopy(moves) => {
                for m in moves {
                    f(m.dst);
                }
            }
            X64Inst::MulHi { .. } | X64Inst::DivMod { .. } => {
                f(X64Reg::phys(RAX));
                f(X64Reg::phys(RDX));
            }
            X64Inst::Mulx { dst_hi, dst_lo, .. } => {
                f(*dst_hi);
                if let Some(lo) = *dst_lo {
                    f(lo);
                }
            }
            X64Inst::IntOvf { dst_val, dst_ovf, .. } => {
                f(*dst_val);
                f(*dst_ovf);
            }
            X64Inst::AtomicCas { dst_ok, .. } => {
                f(X64Reg::phys(RAX));
                f(*dst_ok);
            }
            X64Inst::Call { ret_gpr_mask, ret_xmm_mask, .. } => {
                for r in 0..16u8 {
                    if (ret_gpr_mask & (1 << r)) != 0 {
                        f(X64Reg::phys(r));
                    }
                }
                for r in 0..16u8 {
                    if (ret_xmm_mask & (1 << r)) != 0 {
                        f(X64Reg::phys(r));
                    }
                }
            }
        }
    }

    /// Visits every explicit destination register mutably (for `regalloc` virtual -> physical rewriting).
    pub fn for_each_def_mut(&mut self, mut f: impl FnMut(&mut X64Reg)) {
        match self {
            X64Inst::Nop
            | X64Inst::MulHi { .. }
            | X64Inst::DivMod { .. }
            | X64Inst::AluToMem { .. }
            | X64Inst::AluToMemImm { .. }
            | X64Inst::Cmp { .. }
            | X64Inst::CmpImm { .. }
            | X64Inst::CmpImm8 { .. }
            | X64Inst::CmpMem { .. }
            | X64Inst::CmpMemImm { .. }
            | X64Inst::Test { .. }
            | X64Inst::TestImm { .. }
            | X64Inst::TestMemImm { .. }
            | X64Inst::Bt { .. }
            | X64Inst::BtImm { .. }
            | X64Inst::PTest { .. }
            | X64Inst::UComi { .. }
            | X64Inst::UComiMem { .. }
            | X64Inst::Store { .. }
            | X64Inst::StoreImm { .. }
            | X64Inst::SlotCopy { .. }
            | X64Inst::MemCpy { .. }
            | X64Inst::Prefetch { .. }
            | X64Inst::AtomicStore { .. }
            | X64Inst::Fence { .. }
            | X64Inst::Call { .. }
            | X64Inst::Jmp(_)
            | X64Inst::Jcc { .. }
            | X64Inst::JmpFcc { .. }
            | X64Inst::JmpTable { .. }
            | X64Inst::Ret { .. }
            | X64Inst::TailCall { .. }
            | X64Inst::Trap => {}
            X64Inst::MovImm { dst, .. }
            | X64Inst::Mov { dst, .. }
            | X64Inst::Lea { dst, .. }
            | X64Inst::GlobalAddr { dst, .. }
            | X64Inst::TlsAddr { dst, .. }
            | X64Inst::Alu { dst, .. }
            | X64Inst::AluImm { dst, .. }
            | X64Inst::AluMem { dst, .. }
            | X64Inst::Imul { dst, .. }
            | X64Inst::ImulMem { dst, .. }
            | X64Inst::ImulImm { dst, .. }
            | X64Inst::ImulMemImm { dst, .. }
            | X64Inst::ShiftImm { dst, .. }
            | X64Inst::ShiftCl { dst, .. }
            | X64Inst::Andn { dst, .. }
            | X64Inst::BmiShift { dst, .. }
            | X64Inst::Bzhi { dst, .. }
            | X64Inst::Rorx { dst, .. }
            | X64Inst::ShldShrdImm { dst, .. }
            | X64Inst::Unary { dst, .. }
            | X64Inst::Extend { dst, .. }
            | X64Inst::AdcSbb { dst, .. }
            | X64Inst::AdcSbbImm { dst, .. }
            | X64Inst::SetCc { dst, .. }
            | X64Inst::CMov { dst, .. }
            | X64Inst::CMovMem { dst, .. }
            | X64Inst::FltBin { dst, .. }
            | X64Inst::FltBinMem { dst, .. }
            | X64Inst::Fma { dst, .. }
            | X64Inst::FltMinMax { dst, .. }
            | X64Inst::FltMinMaxMem { dst, .. }
            | X64Inst::FltUn { dst, .. }
            | X64Inst::SetFcc { dst, .. }
            | X64Inst::IntToFlt { dst, .. }
            | X64Inst::FltToInt { dst, .. }
            | X64Inst::FpCvt { dst, .. }
            | X64Inst::MovGprXmm { dst, .. }
            | X64Inst::Load { dst, .. }
            | X64Inst::AtomicLoad { dst, .. }
            | X64Inst::AtomicRmw { dst, .. }
            | X64Inst::AtomicCas { dst_ok: dst, .. }
            | X64Inst::VecConst { dst, .. }
            | X64Inst::VecConst128 { dst, .. }
            | X64Inst::VecSplat { dst, .. }
            | X64Inst::VecBin { dst, .. }
            | X64Inst::VecBinMem { dst, .. }
            | X64Inst::VecUn { dst, .. }
            | X64Inst::VecBsl { dst, .. }
            | X64Inst::VecBlendv { dst, .. }
            | X64Inst::VecExtract { dst, .. }
            | X64Inst::VecInsert { dst, .. }
            | X64Inst::VecReduceAdd { dst, .. }
            | X64Inst::VecAnyTrue { dst, .. }
            | X64Inst::VecFirstTrue { dst, .. }
            | X64Inst::VecTbl { dst, .. }
            | X64Inst::VecUnpackLo64 { dst, .. }
            | X64Inst::VecAndNot { dst, .. }
            | X64Inst::VecRot32Imm { dst, .. } => f(dst),
            X64Inst::ParCopy(moves) => {
                for m in moves {
                    f(&mut m.dst);
                }
            }
            X64Inst::IntOvf { dst_val, dst_ovf, .. } => {
                f(dst_val);
                f(dst_ovf);
            }
            X64Inst::Mulx { dst_hi, dst_lo, .. } => {
                f(dst_hi);
                if let Some(lo) = dst_lo {
                    f(lo);
                }
            }
        }
    }
}

/// One x86_64 machine basic block.
#[derive(Clone, Debug)]
pub struct X64Block {
    pub insts: Vec<X64Inst>,
    pub succs: Vec<u32>,
    pub loop_depth: u16,
    pub is_cold: bool,
}

/// Complete x86_64 machine function before/after register allocation.
#[derive(Clone, Debug)]
pub struct X64Func {
    pub func_id: u32,
    pub blocks: Vec<X64Block>,
    pub vreg_class: Vec<X64RegClass>,
    /// Preferred physical register hint per virtual register (`u8::MAX` = no hint).
    pub vreg_hint: Vec<u8>,
    /// Stack slots lifted from `SsaFn::slots` (`size, align, dead`).
    pub slots: Vec<(u32, u32, bool)>,
    /// Computed byte offset from `rsp` for each non-dead `StackSlot` (populated by `regalloc`).
    pub slot_offs: Vec<u32>,
    /// Outgoing call stack argument area size (bytes).
    pub out_args: u32,
    /// True if function has any `Call` (forces 16-byte stack alignment at every `call`).
    pub has_calls: bool,
    /// True if function references incoming stack args `[rbp + 16 + off]` (forces `has_fp = true`).
    pub uses_fp: bool,
    /// Frame & DWARF `.eh_frame` metadata computed by `regalloc`:
    /// - `frame_bytes`: `sub rsp, frame_bytes` allocation size (excludes `push rbp` and callee-saved pushes!).
    /// - `local_bytes`: size of `out_args + locals + spills` before alignment padding.
    /// - `saved_gpr_mask`: bits `0..=4` -> `CALLEE_SAVED_GPRS = [RBX, R12, R13, R14, R15]`.
    pub frame_bytes: u32,
    pub local_bytes: u32,
    pub saved_gpr_mask: u16,
    pub has_fp: bool,
    pub frameless: bool,
    /// Hardware GPR bitmask (`1 << r`) live-in at function entry via I-02 Context Register Pinning (`r15`/`r14`).
    pub pinned_entry_gpr_mask: u16,
    pub features: super::X64Features,
}

impl X64Func {
    #[inline]
    pub fn new_vreg(&mut self, class: X64RegClass) -> X64Reg {
        let id = self.vreg_class.len() as u32;
        self.vreg_class.push(class);
        self.vreg_hint.push(u8::MAX);
        X64Reg(id)
    }

    #[inline]
    pub fn set_hint(&mut self, v: X64Reg, phys: u8) {
        if !v.is_phys() {
            let idx = v.index();
            if idx < self.vreg_hint.len() && self.vreg_hint[idx] == u8::MAX {
                self.vreg_hint[idx] = phys;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn test_new(func_id: u32, blocks: Vec<X64Block>, features: super::X64Features) -> Self {
        Self {
            func_id,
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
            has_fp: false,
            frameless: true,
            pinned_entry_gpr_mask: 0,
            features,
        }
    }
}

#[cfg(test)]
impl X64Block {
    pub(crate) fn test_new(insts: Vec<X64Inst>) -> Self {
        Self { insts, succs: Vec::new(), loop_depth: 0, is_cold: false }
    }
}
