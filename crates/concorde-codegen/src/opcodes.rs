//! IR opcode, type and hole numbering. Shared by the runtime crate, `build.rs` (stencil generator) and the Metal
//! sources (`build.rs` also writes these as `#define`s), so there is exactly one definition.

macro_rules! numbered {
    ($($name:ident = $v:expr),* $(,)?) => { $(pub const $name: u8 = $v;)* };
}

// Types (the `ty` byte of an op). `PTR` is an alias class of `I64` for stencils.
numbered! { TY_I8 = 0, TY_I16 = 1, TY_I32 = 2, TY_I64 = 3, TY_I128 = 4, TY_F32 = 5, TY_F64 = 6, TY_PTR = 7 }
pub const N_TY: usize = 8;
/// log2 of the size in bytes of each type.
pub const TY_LOG2: [u8; N_TY] = [0, 1, 2, 3, 4, 2, 3, 3];

// Opcodes.
numbered! {
    OP_NOP = 0, OP_PROLOGUE = 1, OP_CONST = 2, OP_COPY = 3, OP_COPYN = 4, OP_FRAMEADDR = 5, OP_GLOBALADDR = 6,
    OP_FUNCADDR = 7, OP_LOAD = 8, OP_STORE = 9, OP_MEMCPY = 10, OP_PTRIDX = 11,
    OP_ADD = 12, OP_SUB = 13, OP_MUL = 14, OP_AND = 15, OP_OR = 16, OP_XOR = 17, OP_SHL = 18, OP_LSHR = 19,
    OP_ASHR = 20, OP_UDIV = 21, OP_SDIV = 22, OP_UREM = 23, OP_SREM = 24,
    OP_ADDI = 25, OP_SUBI = 26, OP_ANDI = 27, OP_ORI = 28, OP_SHLI = 29, OP_LSHRI = 30, OP_ASHRI = 31,
    OP_NEG = 32, OP_NOT = 33, OP_ZEXT = 34, OP_SEXT = 35, OP_TRUNC = 36,
    OP_ADDOVF_U = 37, OP_ADDOVF_S = 38, OP_SUBOVF_U = 39, OP_SUBOVF_S = 40, OP_MULOVF_U = 41, OP_MULOVF_S = 42,
    OP_ICMP_EQ = 43, OP_ICMP_NE = 44, OP_ICMP_ULT = 45, OP_ICMP_ULE = 46, OP_ICMP_SLT = 47, OP_ICMP_SLE = 48,
    OP_FADD = 49, OP_FSUB = 50, OP_FMUL = 51, OP_FDIV = 52, OP_FNEG = 53, OP_FSQRT = 54,
    OP_FCMP_EQ = 55, OP_FCMP_NE = 56, OP_FCMP_LT = 57, OP_FCMP_LE = 58, OP_FCMP_GT = 59, OP_FCMP_GE = 60,
    OP_SITOFP = 61, OP_UITOFP = 62, OP_FPTOSI = 63, OP_FPTOUI = 64, OP_FPEXT = 65, OP_FPTRUNC = 66,
    OP_BR = 67, OP_JMPNZ = 68, OP_JMPZ = 69,
    OP_JMP_EQ = 70, OP_JMP_NE = 71, OP_JMP_ULT = 72, OP_JMP_ULE = 73, OP_JMP_SLT = 74, OP_JMP_SLE = 75,
    OP_RET = 76, OP_RETI = 77, OP_TRAP = 78,
    OP_PARAM = 79, OP_PARAMF = 80, OP_ARG = 81, OP_ARGS = 82, OP_ARGF = 83,
    OP_CALL = 84, OP_CALLIND = 85, OP_CALLEXT = 86, OP_RETVAL = 87, OP_RETVALF = 88,
    // Atomics (aarch64 LSE). `sub` = memory ordering, see `ORD_*`.
    OP_ATOMIC_LOAD = 89, OP_ATOMIC_STORE = 90, OP_ATOMIC_XCHG = 91, OP_ATOMIC_CAS = 92,
    OP_FETCH_ADD = 93, OP_FETCH_SUB = 94, OP_FETCH_AND = 95, OP_FETCH_OR = 96, OP_FETCH_XOR = 97,
    OP_FETCH_SMAX = 98, OP_FETCH_SMIN = 99, OP_FETCH_UMAX = 100, OP_FETCH_UMIN = 101, OP_FETCH_NAND = 102,
    OP_FENCE = 103,
    // Thread-locals: `d = &tlv[a]` through the descriptor thunk.
    OP_TLSADDR = 104,
    // Stack-passed arguments: `ArgStk` stores slot `a` as 8-byte word(s) at `[sp, #b]` (outgoing area), `ParamStk` loads
    // slot `d` from `[x29, #a]` (incoming, a >= 16). Both use x16/x17 only.
    OP_ARGSTK = 105, OP_PARAMSTK = 106,
    // Machine instructions (`IR.md`, "Machine instructions"): SIMD&FP register `sub` loaded from / stored to memory
    // through a pointer slot (`VLd`: `a` = pointer, `b` = byte offset; `VSt`: `d` = pointer; `ty` I8..I128 picks
    // b/h/s/d/q, F32/F64 s/d), the same for SVE (`ZLd`/`ZSt`: `ty` I128 = z register, I8 = p register), and one raw
    // instruction word (`Insn`: the word in `a`).
    OP_VLD = 107, OP_VST = 108, OP_INSN = 109, OP_ZLD = 110, OP_ZST = 111,
    // Tail calls (`become`): the arguments in x0.. (`Arg`), then the epilogue and a jump to function `a` / the pointer
    // in slot `a`, whose return goes to this function's caller. A terminator. Stack arguments and pointers into this
    // frame do not survive it.
    OP_TAILCALL = 112, OP_TAILCALLIND = 113,
    // `ParamAddr d, a`: `d = x29 + a`, the address of the caller's outgoing stack area (from `a = 16`): where a
    // C-variadic definition's variadic arguments are (its `VaList`).
    OP_PARAMADDR = 114,
    // Scaled register-indexed load: `d = *(ty*)(ptr_slot(a) + (idx_slot(b) << sub))` for `sub in 0..=4` and
    // `ty in [I8, I16, I32, I64, F32, F64, PTR]`.
    OP_LOAD_IDX = 115,
    // Scaled register-indexed store: `*(ty*)(ptr_slot(d) + (idx_slot(b) << sub)) = val_slot(a)` for `sub in 0..=4` and
    // `ty in [I8, I16, I32, I64, F32, F64, PTR]`.
    OP_STORE_IDX = 116,
    // Hardware-`NZCV` overflow branch (`TY_I8`, `b = target block`) paired immediately after scalar-dest flag-setting
    // `OP_ADDOVF_*`/`OP_SUBOVF_*` (`sub = 2` reg-reg or `sub = 3` `#imm12`): `sub = 0` unsigned add (`HS` -> skip `LO`),
    // `sub = 1` unsigned sub (`LO` -> skip `HS`), `sub = 2` signed add/sub (`VS` -> skip `VC`).
    OP_BR_OVF = 117,
    // Bitwise XOR with 16-bit immediate (`b < 65536`; `1w` direct-reg `eor w/x{rd}, w/x{ra}, #imm` for bitmask `b`,
    // `0w`/`1w` `mov` for `b == 0`).
    OP_XORI = 118,
    // Branchless conditional select (`csel`/`fcsel` ARM64, `cmovnz` x86_64):
    // - `sub = 0`: `d = (cond_byte(a) != 0) ? *(ty*)(b) : *(ty*)(b + sizeof(ty))` (adjacent pair at `b`,
    //   `ty in [I8, I16, I32, I64, PTR, F32, F64]`, write-only `d`).
    // - `sub = 1`: `d = (cond_byte(a) != 0) ? slot(b) : 0` (`ty in [I8, I16, I32, I64, PTR]`, write-only `d`).
    OP_SELECT = 119,
    // High-half integer multiply (`umulh`/`smulh` ARM64, `mul`/`imul` -> `rdx`/`edx` x86_64):
    // `d = ((a * b) >> width) as ty`, `ty in [I32, I64]`, `sub = 0`.
    OP_MULHU = 120,
    OP_MULHS = 121,
    // Fused multiply-add / multiply-sub (`madd`/`msub` int, `fmadd`/`fmsub` float on ARM64; SSE2/imul on x86_64):
    // `d = acc(b) +/- lhs(a) * rhs(a + sizeof(ty))` (adjacent `{lhs, rhs}` pair at `a`, acc at `b`, write-only `d`,
    // `ty in [I32, I64, F32, F64]`, `sub = 0`).
    OP_MADD = 122,
    OP_MSUB = 123,
    // Table-backed raw ARM64 instruction sequence from `ModuleBuf::raw_a64[a .. a + b]` (`ty = TY_I8`, `flags = 0`,
    // `d = 0`, `b in 1..=64`). Emitted verbatim on ARM64 CPU & Metal GPU (bit-exact); ARM64-only.
    OP_RAW_A64 = 124,
    // 1-instruction hardware bit ops (`clz`/`rbit`/`rev`/`rorv`/`ror` ARM64 + x86_64 equivalents):
    // - `sub = 0`: `clz` (`leading_zeros`, `ty in [I32, I64]`, unary `a`)
    // - `sub = 1`: `rbit` (`reverse_bits`, `ty in [I32, I64]`, unary `a`)
    // - `sub = 2`: `rev` (`swap_bytes`, `ty in [I16, I32, I64]`, unary `a`)
    // - `sub = 3`: `ror` (`rotate_right` by slot `b`, `ty in [I32, I64]`, binary `a, b`)
    OP_BITOP = 125,
    // 64-bit packed 8x8-bit SIMD lane ops (`ty = TY_I64`, ARM64 NEON `.8b` + x86_64 SSE2):
    // - `sub = 0`: `d: I64 = splat_u8x8(a: I8)` (`vdup_n_u8`)
    // - `sub = 1`: `d: I64 = cmpeq_u8x8(a: I64, b: I64)` (`vceq_u8`, per-byte `0xFF` or `0x00`)
    // - `sub = 2`: `d: I64 = cmplt_s8x8(a: I64, b: I64)` (`vclt_s8` / `vcltz_s8`)
    // - `sub = 3`: `d: I64 = cmpge_s8x8(a: I64, b: I64)` (`vcge_s8` / `vcgez_s8`)
    OP_SIMD64 = 126,
}

// Memory orderings, the `sub` of every atomic op. AcqRel and SeqCst both use `ORD_ACQREL`.
numbered! { ORD_RELAXED = 0, ORD_ACQUIRE = 1, ORD_RELEASE = 2, ORD_ACQREL = 3 }
pub const N_OPCODES: usize = 128;

// Variant selection rules (per opcode).
numbered! { RULE_FLAGS = 0, RULE_B12 = 1 }

/// Register-cache fields in `Op::flags` (4-bit tags `k in 1..=7, 9..=13`; `0` = none; `8, 14, 15` invalid):
/// - `1..=3 -> x12..x14`, `13 -> x15` (4 intra-block caller-saved scratch registers).
/// - `4..=7 -> x19..x22`, `9..=12 -> x23..x26` (8 whole-function callee-saved registers).
/// - `FLAG_CA_SHIFT` (bits 3..6) + `FLAG_CA_HI` (bit 13): cached `S_A` operand.
/// - `FLAG_CB_SHIFT` (bits 6..9) + `FLAG_CB_HI` (bit 14): cached `S_B` operand or `S_D` pointer (`cons_x9 == 2`).
/// - `FLAG_FD_SHIFT` (bits 9..12) + `FLAG_FD_HI` (bit 15 when `fd_lo != 0`): mirror produced value into `cache_reg(k)`.
/// - `FLAG_REG_ONLY_D` (bit 12): when `fill_d` is active, omit the trailing `str` to `[sp, #d]` (dead in memory).
pub const FLAG_CA_SHIFT: u16 = 3;
pub const FLAG_CB_SHIFT: u16 = 6;
pub const FLAG_FD_SHIFT: u16 = 9;
pub const FLAG_REG_ONLY_D: u16 = 0x1000;
pub const FLAG_CA_HI: u16 = 0x2000;
pub const FLAG_CB_HI: u16 = 0x4000;
pub const FLAG_FD_HI: u16 = 0x8000;

/// Hint bit in `Op::flags` (bit 15 when `((flags >> FLAG_FD_SHIFT) & 7) == 0`) indicating `op.d` is a single-use
/// non-aliased scalar temp whose sole read is at the immediately following op (`ops[i + 1]`). Codegen elides `op`'s
/// trailing store whenever `ops[i + 1]` consumes `op.d` directly from `r0` via `S_A`, `S_B`, or `x9` forwarding.
/// Use `has_dead_d(flags)` so `FLAG_FD_HI` (`fd_lo != 0 && bit 15 == 1`) is never misread as `FLAG_DEAD_D`.
pub const FLAG_DEAD_D: u16 = 0x8000;

/// On `OP_LOAD`, `OP_PARAM` and `OP_RETVAL` of 8 bytes, only between lowering and `concorde-opt` at `-O1` and up: the
/// Rust type of the value says it is not 0 (a reference, a `Box`, a `NonNull`), so if the op runs, `op.d` is not 0.
/// These ops have no `S_B`, so the bit is free: `unpack_cb` is 0 while bits 6..9 are. `ModuleBuf::clear_nonnull`
/// removes the marks before a stencil is chosen.
pub const FLAG_NONNULL: u16 = FLAG_CB_HI;

#[inline]
pub const fn pack_ca(k: u16) -> u16 {
    ((k & 7) << FLAG_CA_SHIFT) | ((k & 8) << 10)
}

#[inline]
pub const fn pack_cb(k: u16) -> u16 {
    ((k & 7) << FLAG_CB_SHIFT) | ((k & 8) << 11)
}

#[inline]
pub const fn pack_fd(k: u16) -> u16 {
    ((k & 7) << FLAG_FD_SHIFT) | ((k & 8) << 12)
}

#[inline]
pub const fn unpack_ca(flags: u16) -> u32 {
    let lo = ((flags >> FLAG_CA_SHIFT) & 7) as u32;
    if lo == 0 { 0 } else { lo | (((flags >> 10) & 8) as u32) }
}

#[inline]
pub const fn unpack_cb(flags: u16) -> u32 {
    let lo = ((flags >> FLAG_CB_SHIFT) & 7) as u32;
    if lo == 0 { 0 } else { lo | (((flags >> 11) & 8) as u32) }
}

#[inline]
pub const fn unpack_fd(flags: u16) -> u32 {
    let lo = ((flags >> FLAG_FD_SHIFT) & 7) as u32;
    if lo == 0 { 0 } else { lo | (((flags >> 12) & 8) as u32) }
}

#[inline]
pub const fn has_dead_d(flags: u16) -> bool {
    (flags & FLAG_DEAD_D) != 0 && ((flags >> FLAG_FD_SHIFT) & 7) == 0
}

// Hole kinds: how a 32-bit instruction word is patched with a 64-bit value `v`.
numbered! {
    K_NONE = 0,
    K_LDST0 = 1, K_LDST1 = 2, K_LDST2 = 3, K_LDST3 = 4, K_LDST4 = 5, // imm12 [21:10] = v >> s (checked)
    K_ADD12 = 6,      // imm12 = v, must be < 4096 (checked)
    K_ADD12_LO = 7,   // imm12 = v & 0xfff
    K_ADD12_HI = 8,   // imm12 = (v >> 12) & 0xfff (v < 2^24 checked)
    K_MOVW0 = 9, K_MOVW1 = 10, K_MOVW2 = 11, K_MOVW3 = 12, // imm16 [20:5] = (v >> 16k) & 0xffff
    K_B26 = 13,       // v is an absolute address: imm26 = (v - pc) / 4 (checked)
    K_ADRP = 14,      // v absolute: imm21 = (v >> 12) - (pc >> 12)
    K_PAGEOFF0 = 15, K_PAGEOFF3 = 16, // imm12 = (v & 0xfff) >> s
    K_MOVW0_CHK = 17, // imm16 = v, must be < 65536 (checked)
    K_WORD = 18,      // the whole word: w | v (the stencil word is 0)
    K_B19 = 19,       // v is an absolute address: imm19 [23:5] = (v - pc) / 4 (checked, +-1 MiB)
}

// Hole value sources (low 4 bits).
numbered! {
    S_NONE = 0, S_D = 1, S_A = 2, S_B = 3, S_IMM64 = 4, S_BLOCK_A = 5, S_BLOCK_B = 6, S_BLOCK_D = 7, S_FUNC_A = 8,
    S_DATA_A = 9, S_RODATA_A = 10, S_GOT_A = 11,
    // Address of TLV descriptor `a`: data base + `L[LF_TVARS_REL]` + 24 * a.
    S_TVAR_A = 12,
}
// Source addend, in bits 4..7: value += [0, 1, 2, 4, 8][code].
numbered! { S_PLUS1 = 0x10, S_PLUS2 = 0x20, S_PLUS4 = 0x30, S_PLUS8 = 0x40 }

// Layout fields (indices into the `u64` layout array computed on the GPU by `cg_layout`).
numbered! {
    LF_ZERO = 0, LF_TEXT_OFF = 1, LF_TEXT_WORDS = 2, LF_TEXT_VM = 3, LF_RO_OFF = 4, LF_RODATA_VM = 5, LF_TS = 6,
    LF_GOT_OFF = 7, LF_GOT_VM = 8, LF_DATA_OFF = 9, LF_DATA_VM = 10, LF_DS = 11, LF_LE_OFF = 12, LF_LE_VM = 13,
    LF_STR_OFF = 14, LF_SIG_OFF = 15, LF_NSLOTS = 16, LF_CD_LEN = 17, LF_SB_LEN = 18, LF_SIG_SIZE = 19,
    LF_FILE_SIZE = 20, LF_LE_SIZE = 21, LF_LE_VMSIZE = 22, LF_ENTRY_OFF = 23, LF_TEXT_SECT_SIZE = 24, LF_HASH_OFF = 25,
    // Written by the host before the dispatches (the GPU layout kernel leaves it alone).
    LF_TVARS_REL = 26,
}
pub const N_LAYOUT: usize = 32;
