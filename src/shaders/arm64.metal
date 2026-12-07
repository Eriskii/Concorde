// 100% GPU-parallel Apple Silicon ARM64 (AArch64) native machine-code backend.
//
// Assumes `common.metal` is prepended (providing `<metal_stdlib>`, `OP_*`, `SCAN_*`).
//
// 3-pass parallel emission pipeline:
//   Pass A (`arm64_measure_insns`): 1 GPU thread per MIR instruction computes exact AArch64 word count
//                                   (including function prologue words when gid == fn.pc).
//   Pass B (`scan_u32_*`):          Hardware-SIMD GPU exclusive prefix sum -> exact final AArch64 word
//                                   offset of every MIR instruction and every function entry point.
//   Pass C (`arm64_emit_code`):     1 GPU thread per MIR instruction emits final AArch64 machine words
//                                   and resolves every B / BL relocation directly from `arm64_offsets`.
//
// Calling convention & frame layout (Apple Silicon Darwin AAPCS64):
//   - Entry: `extern "C" fn(i64, ...) -> i64` (x0..x7 for args 0..7, stack [x29+32..] for args 8+, x0 return)
//   - x29: FP pointing to saved (x29, x30) pair; x19 saved at [x29, #16] (32-byte save frame)
//   - x19: callee-saved base pointer to virtual register array (`r[i]` lives at `[x19, #(i * 8)]`)
//   - x9, x10, x11: caller-saved temporaries (x18 platform register is never touched)
//   - sp: always 16-byte aligned; `MOV sp, x29` in epilogue reclaims virtual frame + all OP_ALLOCAs in 1 insn.

struct Arm64FnMeta {
    uint pc;
    uint code_len;
    uint param_count;
    uint max_regs;
};

// --- ARM64 Condition Codes ---
constant uint A64_COND_EQ = 0x0u;
constant uint A64_COND_NE = 0x1u;
constant uint A64_COND_LO = 0x3u; // unsigned < (CC)
constant uint A64_COND_GE = 0xAu; // signed >=
constant uint A64_COND_LT = 0xBu; // signed <
constant uint A64_COND_GT = 0xCu; // signed >
constant uint A64_COND_LE = 0xDu; // signed <=

// --- Unified Runtime Stub Table & Rodata Layout (shared by MAP_JIT & Mach-O) ---
// Layout immediately after user ARM64 words [0 .. total_arm64_words]:
//   [total_arm64_words .. rt_table_word]        : 0..3 NOP words (16-byte alignment)
//   [rt_table_word     .. rt_table_word + 32]   : 8 builtin stubs * 4 words (16B each)
//   [rodata_word       .. ]                     : read-only static data (`rodata`)
constant uint A64_RT_NUM_BUILTINS = 8u;
constant uint A64_RT_STUB_WORDS   = 4u;
constant uint A64_RT_TABLE_WORDS  = A64_RT_NUM_BUILTINS * A64_RT_STUB_WORDS;

inline uint a64_rt_table_word(uint total_arm64_words) {
    return (total_arm64_words + 3u) & ~3u;
}

inline uint a64_rodata_word(uint total_arm64_words) {
    return a64_rt_table_word(total_arm64_words) + A64_RT_TABLE_WORDS;
}

// --- AArch64 Machine Word Encoders ---

// STP Xt1, Xt2, [Xn|SP, #(slot_off * 8)]!  (pre-indexed 64-bit pair store)
inline uint a64_stp_pre(uint rt1, uint rt2, uint rn, int slot_off) {
    uint imm7 = uint(slot_off) & 0x7Fu;
    return 0xA9800000u | (imm7 << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt1 & 31u);
}

// STP Xt1, Xt2, [Xn|SP], #(slot_off * 8)   (post-indexed 64-bit pair store)
inline uint a64_stp_post(uint rt1, uint rt2, uint rn, int slot_off) {
    uint imm7 = uint(slot_off) & 0x7Fu;
    return 0xA8800000u | (imm7 << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt1 & 31u);
}

// LDP Xt1, Xt2, [Xn|SP], #(slot_off * 8)   (post-indexed 64-bit pair load)
inline uint a64_ldp_post(uint rt1, uint rt2, uint rn, int slot_off) {
    uint imm7 = uint(slot_off) & 0x7Fu;
    return 0xA8C00000u | (imm7 << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt1 & 31u);
}

// STR Xt, [Xn|SP, #(slot * 8)]             (unsigned scaled 12-bit offset, 0..32760 bytes)
inline uint a64_str_uoff(uint rt, uint rn, uint slot) {
    return 0xF9000000u | ((slot & 0xFFFu) << 10) | ((rn & 31u) << 5) | (rt & 31u);
}

// LDR Xt, [Xn|SP, #(slot * 8)]             (unsigned scaled 12-bit offset, 0..32760 bytes)
inline uint a64_ldr_uoff(uint rt, uint rn, uint slot) {
    return 0xF9400000u | ((slot & 0xFFFu) << 10) | ((rn & 31u) << 5) | (rt & 31u);
}

// STRB Wt, [Xn|SP, #imm12]                 (unsigned byte offset, 0..4095 bytes)
inline uint a64_strb_uoff(uint rt, uint rn, uint imm12) {
    return 0x39000000u | ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5) | (rt & 31u);
}

// LDRB Wt, [Xn|SP, #imm12]                 (zero-extending unsigned byte load, 0..4095 bytes)
inline uint a64_ldrb_uoff(uint rt, uint rn, uint imm12) {
    return 0x39400000u | ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5) | (rt & 31u);
}

// STR Xt, [Xn|SP, Xm, LSL #3]
inline uint a64_str_reg_lsl3(uint rt, uint rn, uint rm) {
    return 0xF8207800u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rt & 31u);
}

// LDR Xt, [Xn|SP, Xm, LSL #3]
inline uint a64_ldr_reg_lsl3(uint rt, uint rn, uint rm) {
    return 0xF8607800u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rt & 31u);
}

// ADD Xd|SP, Xn|SP, #imm12{, LSL #12}
inline uint a64_add_imm(uint rd, uint rn, uint imm12, uint shift12) {
    return 0x91000000u | ((shift12 & 1u) << 22) | ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// SUB Xd|SP, Xn|SP, #imm12{, LSL #12}
inline uint a64_sub_imm(uint rd, uint rn, uint imm12, uint shift12) {
    return 0xD1000000u | ((shift12 & 1u) << 22) | ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// MOV Xd|SP, Xn|SP  (alias of ADD Xd|SP, Xn|SP, #0)
inline uint a64_mov_sp(uint rd, uint rn) {
    return a64_add_imm(rd, rn, 0u, 0u);
}

// ADD Xd, Xn, Xm
inline uint a64_add_reg(uint rd, uint rn, uint rm) {
    return 0x8B000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// SUB Xd, Xn, Xm
inline uint a64_sub_reg(uint rd, uint rn, uint rm) {
    return 0xCB000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// ADD Xd|SP, Xn|SP, Xm, UXTX #0  (extended register form required when Rd/Rn is SP)
inline uint a64_add_ext_sp(uint rd, uint rn, uint rm) {
    return 0x8B206000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// ADD Xd, Xn, Wm, SXTW #0  (adds sign-extended 32-bit Wm to 64-bit Xn)
inline uint a64_add_sxtw(uint rd, uint rn, uint rm) {
    return 0x8B20C000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// SUB Xd|SP, Xn|SP, Xm, UXTX #0  (extended register form required when Rd/Rn is SP)
inline uint a64_sub_ext_sp(uint rd, uint rn, uint rm) {
    return 0xCB206000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// NEG Xd, Xm  (alias of SUB Xd, xzr, Xm)
inline uint a64_neg_reg(uint rd, uint rm) {
    return a64_sub_reg(rd, 31u, rm);
}

// MUL Xd, Xn, Xm  (alias of MADD Xd, Xn, Xm, xzr)
inline uint a64_mul(uint rd, uint rn, uint rm) {
    return 0x9B007C00u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// SDIV Xd, Xn, Xm
inline uint a64_sdiv(uint rd, uint rn, uint rm) {
    return 0x9AC00C00u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// MSUB Xd, Xn, Xm, Xa  (Xd = Xa - Xn * Xm)
inline uint a64_msub(uint rd, uint rn, uint rm, uint ra) {
    return 0x9B008000u | ((rm & 31u) << 16) | ((ra & 31u) << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// AND Xd, Xn, Xm
inline uint a64_and_reg(uint rd, uint rn, uint rm) {
    return 0x8A000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// ORR Xd, Xn, Xm
inline uint a64_orr_reg(uint rd, uint rn, uint rm) {
    return 0xAA000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// EOR Xd, Xn, Xm
inline uint a64_eor_reg(uint rd, uint rn, uint rm) {
    return 0xCA000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// MVN Xd, Xm  (alias of ORN Xd, xzr, Xm)
inline uint a64_mvn_reg(uint rd, uint rm) {
    return 0xAA200000u | ((rm & 31u) << 16) | (31u << 5) | (rd & 31u);
}

// LSLV Xd, Xn, Xm
inline uint a64_lslv(uint rd, uint rn, uint rm) {
    return 0x9AC02000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// ASRV Xd, Xn, Xm
inline uint a64_asrv(uint rd, uint rn, uint rm) {
    return 0x9AC02800u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// CMP Xn, Xm  (alias of SUBS xzr, Xn, Xm)
inline uint a64_cmp_reg(uint rn, uint rm) {
    return 0xEB00001Fu | ((rm & 31u) << 16) | ((rn & 31u) << 5);
}

// CMP Xn, #imm12  (alias of SUBS xzr, Xn, #imm12)
inline uint a64_cmp_imm(uint rn, uint imm12) {
    return 0xF100001Fu | ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5);
}

// CSET Xd, cond  (alias of CSINC Xd, xzr, xzr, invert(cond))
inline uint a64_cset(uint rd, uint cond) {
    return 0x9A9F07E0u | (((cond ^ 1u) & 0xFu) << 12) | (rd & 31u);
}

// MOVZ Xd, #imm16, LSL #(hw * 16)
inline uint a64_movz(uint rd, uint imm16, uint hw) {
    return 0xD2800000u | ((hw & 3u) << 21) | ((imm16 & 0xFFFFu) << 5) | (rd & 31u);
}

// MOVN Xd, #imm16, LSL #(hw * 16)
inline uint a64_movn(uint rd, uint imm16, uint hw) {
    return 0x92800000u | ((hw & 3u) << 21) | ((imm16 & 0xFFFFu) << 5) | (rd & 31u);
}

// MOVK Xd, #imm16, LSL #(hw * 16)
inline uint a64_movk(uint rd, uint imm16, uint hw) {
    return 0xF2800000u | ((hw & 3u) << 21) | ((imm16 & 0xFFFFu) << 5) | (rd & 31u);
}

// ADR Xd, #imm21 (PC-relative byte address, ±1 MB; imm21 = 0 reads exact current PC)
inline uint a64_adr(uint rd, int imm21) {
    uint u = as_type<uint>(imm21) & 0x1FFFFFu;
    return 0x10000000u | ((u & 3u) << 29) | (((u >> 2) & 0x7FFFFu) << 5) | (rd & 31u);
}

// B rel26 (PC-relative word offset)
inline uint a64_b(int rel_words) {
    return 0x14000000u | (uint(rel_words) & 0x03FFFFFFu);
}

// BL rel26 (PC-relative word offset)
inline uint a64_bl(int rel_words) {
    return 0x94000000u | (uint(rel_words) & 0x03FFFFFFu);
}

// B.cond rel19 (PC-relative word offset)
inline uint a64_b_cond(uint cond, int rel_words) {
    return 0x54000000u | ((uint(rel_words) & 0x7FFFFu) << 5) | (cond & 0xFu);
}

// CBZ Xt, rel19 (PC-relative word offset)
inline uint a64_cbz(uint rt, int rel_words) {
    return 0xB4000000u | ((uint(rel_words) & 0x7FFFFu) << 5) | (rt & 31u);
}

// CBNZ Xt, rel19 (PC-relative word offset)
inline uint a64_cbnz(uint rt, int rel_words) {
    return 0xB5000000u | ((uint(rel_words) & 0x7FFFFu) << 5) | (rt & 31u);
}

inline uint a64_ret() {
    return 0xD65F03C0u;
}

inline uint a64_nop() {
    return 0xD503201Fu;
}

inline uint a64_brk(uint imm16) {
    return 0xD4200000u | ((imm16 & 0xFFFFu) << 5);
}

// --- Shared Measure / Emit Compound Helpers (guaranteed 100% count parity) ---

inline uint a64_count_load_u32(uint u) {
    return ((u >> 16) == 0u) ? 1u : 2u;
}

inline uint a64_emit_load_u32(device uint* out, uint pos, uint rd, uint u) {
    uint lo16 = u & 0xFFFFu;
    uint hi16 = u >> 16;
    out[pos++] = a64_movz(rd, lo16, 0u);
    if (hi16 != 0u) {
        out[pos++] = a64_movk(rd, hi16, 1u);
    }
    return pos;
}

inline uint a64_count_load_imm32(int imm) {
    uint u = as_type<uint>(imm);
    if (imm >= 0) {
        return ((u >> 16) == 0u) ? 1u : 2u;
    }
    uint inv = ~u;
    uint inv_lo16 = inv & 0xFFFFu;
    uint inv_hi16 = inv >> 16;
    if (inv_hi16 == 0u || inv_lo16 == 0u) {
        return 1u;
    }
    return 2u;
}

inline uint a64_emit_load_imm32(device uint* out, uint pos, uint rd, int imm) {
    uint u = as_type<uint>(imm);
    if (imm >= 0) {
        uint lo16 = u & 0xFFFFu;
        uint hi16 = u >> 16;
        out[pos++] = a64_movz(rd, lo16, 0u);
        if (hi16 != 0u) {
            out[pos++] = a64_movk(rd, hi16, 1u);
        }
        return pos;
    }
    uint inv = ~u;
    uint inv_lo16 = inv & 0xFFFFu;
    uint inv_hi16 = inv >> 16;
    if (inv_hi16 == 0u) {
        out[pos++] = a64_movn(rd, inv_lo16, 0u);
    } else if (inv_lo16 == 0u) {
        out[pos++] = a64_movn(rd, inv_hi16, 1u);
    } else {
        out[pos++] = a64_movn(rd, inv_hi16, 1u);
        out[pos++] = a64_movk(rd, u & 0xFFFFu, 0u);
    }
    return pos;
}

inline uint a64_count_adjust_sp(uint bytes) {
    if (bytes == 0u) return 0u;
    if (bytes < 4096u) return 1u;
    if ((bytes & 0xFFFu) == 0u && (bytes >> 12) < 4096u) return 1u;
    return a64_count_load_u32(bytes) + 1u;
}

inline uint a64_emit_sub_sp(device uint* out, uint pos, uint bytes, uint tmp) {
    if (bytes == 0u) return pos;
    if (bytes < 4096u) {
        out[pos++] = a64_sub_imm(31u, 31u, bytes, 0u);
        return pos;
    }
    if ((bytes & 0xFFFu) == 0u && (bytes >> 12) < 4096u) {
        out[pos++] = a64_sub_imm(31u, 31u, bytes >> 12, 1u);
        return pos;
    }
    pos = a64_emit_load_u32(out, pos, tmp, bytes);
    out[pos++] = a64_sub_ext_sp(31u, 31u, tmp);
    return pos;
}

inline uint a64_emit_add_sp(device uint* out, uint pos, uint bytes, uint tmp) {
    if (bytes == 0u) return pos;
    if (bytes < 4096u) {
        out[pos++] = a64_add_imm(31u, 31u, bytes, 0u);
        return pos;
    }
    if ((bytes & 0xFFFu) == 0u && (bytes >> 12) < 4096u) {
        out[pos++] = a64_add_imm(31u, 31u, bytes >> 12, 1u);
        return pos;
    }
    pos = a64_emit_load_u32(out, pos, tmp, bytes);
    out[pos++] = a64_add_ext_sp(31u, 31u, tmp);
    return pos;
}

inline uint a64_count_add_imm32_inplace(int imm) {
    if (imm == 0) return 0u;
    if (imm > 0 && imm < 4096) return 1u;
    if (imm < 0 && imm > -4096) return 1u;
    return a64_count_load_imm32(imm) + 1u;
}

inline uint a64_emit_add_imm32_inplace(device uint* out, uint pos, uint reg, uint tmp, int imm) {
    if (imm == 0) return pos;
    if (imm > 0 && imm < 4096) {
        out[pos++] = a64_add_imm(reg, reg, uint(imm), 0u);
        return pos;
    }
    if (imm < 0 && imm > -4096) {
        out[pos++] = a64_sub_imm(reg, reg, uint(-imm), 0u);
        return pos;
    }
    pos = a64_emit_load_imm32(out, pos, tmp, imm);
    out[pos++] = a64_add_reg(reg, reg, tmp);
    return pos;
}

inline bool a64_is_scaled_uoff64(int imm) {
    if (imm < 0) return false;
    uint u = uint(imm);
    return ((u & 7u) == 0u) && ((u >> 3) < 4096u);
}

inline bool a64_is_uoff8(int imm) {
    return (imm >= 0) && (uint(imm) < 4096u);
}

inline uint a64_alloca_aligned(int imm) {
    uint raw = (imm > 8) ? uint(imm) : 8u;
    return (raw + 15u) & ~15u;
}

inline uint a64_fn_frame_bytes(Arm64FnMeta fn) {
    uint regs = (fn.max_regs > fn.param_count) ? fn.max_regs : fn.param_count;
    if (regs < 1u) regs = 1u;
    if (regs > 256u) regs = 256u;
    return (regs * 8u + 15u) & ~15u;
}

inline uint a64_count_prologue(Arm64FnMeta fn) {
    uint frame_bytes = a64_fn_frame_bytes(fn);
    uint reg_args = (fn.param_count < 8u) ? fn.param_count : 8u;
    uint stack_args = (fn.param_count > 8u) ? (fn.param_count - 8u) : 0u;
    return 4u + a64_count_adjust_sp(frame_bytes) + reg_args + stack_args * 2u;
}

inline uint a64_emit_prologue(device uint* out, uint pos, Arm64FnMeta fn) {
    uint frame_bytes = a64_fn_frame_bytes(fn);
    out[pos++] = a64_stp_pre(29u, 30u, 31u, -4);         // STP x29, x30, [sp, #-32]!
    out[pos++] = a64_str_uoff(19u, 31u, 2u);             // STR x19, [sp, #16]
    out[pos++] = a64_mov_sp(29u, 31u);                   // MOV x29, sp
    pos = a64_emit_sub_sp(out, pos, frame_bytes, 9u);    // SUB sp, sp, #frame_bytes
    out[pos++] = a64_mov_sp(19u, 31u);                   // MOV x19, sp
    uint reg_args = (fn.param_count < 8u) ? fn.param_count : 8u;
    for (uint i = 0u; i < reg_args; i++) {
        out[pos++] = a64_str_uoff(i, 19u, i);            // STR x_i, [x19, #i*8]
    }
    if (fn.param_count > 8u) {
        uint stack_args = fn.param_count - 8u;
        for (uint j = 0u; j < stack_args; j++) {
            out[pos++] = a64_ldr_uoff(9u, 29u, 4u + j);  // LDR x9, [x29, #(32 + j*8)]
            out[pos++] = a64_str_uoff(9u, 19u, 8u + j);  // STR x9, [x19, #((8+j)*8)]
        }
    }
    return pos;
}

// Upper-bound binary search: find last function `f` with `fn_metas[f].pc <= gid`.
inline uint a64_find_fn(device const Arm64FnMeta* fn_metas, uint num_fns, uint gid) {
    uint lo = 0u;
    uint hi = num_fns;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (fn_metas[mid].pc <= gid) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo > 0u) ? (lo - 1u) : 0xFFFFFFFFu;
}

// --- Pass A: Measure exact AArch64 word count per MIR instruction ---
kernel void arm64_measure_insns(
    device const ulong*       mir_code     [[buffer(0)]],
    device const Arm64FnMeta* fn_metas     [[buffer(1)]],
    device uint*              arm64_counts [[buffer(2)]],
    constant uint&            num_fns      [[buffer(3)]],
    constant uint&            total_insns  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_insns) return;

    uint count = 0u;
    uint fid = a64_find_fn(fn_metas, num_fns, gid);
    if (fid != 0xFFFFFFFFu && fn_metas[fid].pc == gid) {
        count += a64_count_prologue(fn_metas[fid]);
    }

    ulong word = mir_code[gid];
    uint op = uint(word & 0xFFUL);
    uint c  = uint((word >> 24) & 0xFFUL);
    int imm = as_type<int>(uint(word >> 32));

    switch (op) {
        case OP_NOP:
            count += 1u;
            break;
        case OP_LOAD_IMM:
            count += a64_count_load_imm32(imm) + 1u;
            break;
        case OP_LOAD_HI32:
            count += 4u;
            break;
        case OP_MOV:
            count += 2u;
            break;
        case OP_ADD:
        case OP_SUB:
        case OP_MUL:
        case OP_DIV:
        case OP_BIT_AND:
        case OP_BIT_OR:
        case OP_BIT_XOR:
        case OP_SHL:
        case OP_SHR:
            count += 4u;
            break;
        case OP_MOD:
            count += 5u;
            break;
        case OP_NEG:
        case OP_BIT_NOT:
            count += 3u;
            break;
        case OP_NOT:
        case OP_BOOL_NORM:
            count += 4u;
            break;
        case OP_EQ:
        case OP_NE:
        case OP_LT:
        case OP_LE:
        case OP_GT:
        case OP_GE:
            count += 5u;
            break;
        case OP_JMP:
            count += 1u;
            break;
        case OP_JZ:
        case OP_JNZ:
            count += 3u;
            break;
        case OP_CALL: {
            uint reg_args = (c < 8u) ? c : 8u;
            uint stack_args = (c > 8u) ? (c - 8u) : 0u;
            uint stack_bytes = (stack_args > 0u) ? ((stack_args * 8u + 15u) & ~15u) : 0u;
            uint sp_adj = (stack_args > 0u) ? a64_count_adjust_sp(stack_bytes) : 0u;
            count += sp_adj * 2u + stack_args * 2u + reg_args + 2u;
            break;
        }
        case OP_RET:
        case OP_RET_VOID:
            count += 5u;
            break;
        case OP_ALLOCA: {
            uint aligned = a64_alloca_aligned(imm);
            count += 6u + a64_count_adjust_sp(aligned);
            break;
        }
        case OP_LOAD64:
        case OP_STORE64:
            if (a64_is_scaled_uoff64(imm)) {
                count += 3u;
            } else {
                count += 3u + a64_count_add_imm32_inplace(imm);
            }
            break;
        case OP_LOAD_IDX64:
        case OP_STORE_IDX64:
            count += 4u;
            break;
        case OP_ADD_IMM:
            count += 2u + a64_count_add_imm32_inplace(imm);
            break;
        case OP_EXTERN_CALL:
            if (imm < 0 || uint(imm) >= A64_RT_NUM_BUILTINS) {
                count += 1u;
            } else {
                uint reg_args = (c < 8u) ? c : 8u;
                count += reg_args + 2u;
            }
            break;
        case OP_LOAD8:
        case OP_STORE8:
            if (a64_is_uoff8(imm)) {
                count += 3u;
            } else {
                count += 3u + a64_count_add_imm32_inplace(imm);
            }
            break;
        case OP_RODATA_ADDR:
            count += 5u;
            break;
        case OP_TRAP:
        default:
            count += 1u;
            break;
    }

    arm64_counts[gid] = count;
}

// --- Pass C: Emit exact AArch64 machine words & resolve all branches/calls in parallel ---
kernel void arm64_emit_code(
    device const ulong*       mir_code          [[buffer(0)]],
    device const Arm64FnMeta* fn_metas          [[buffer(1)]],
    device const uint*        arm64_offsets     [[buffer(2)]],
    device uint*              arm64_words       [[buffer(3)]],
    constant uint&            num_fns           [[buffer(4)]],
    constant uint&            total_insns       [[buffer(5)]],
    constant uint&            total_arm64_words [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_insns) return;

    uint pos = arm64_offsets[gid];
    uint fid = a64_find_fn(fn_metas, num_fns, gid);
    uint fn_pc = 0xFFFFFFFFu;
    uint fn_prolog_len = 0u;

    if (fid != 0xFFFFFFFFu) {
        Arm64FnMeta fn = fn_metas[fid];
        fn_pc = fn.pc;
        fn_prolog_len = a64_count_prologue(fn);
        if (fn.pc == gid) {
            pos = a64_emit_prologue(arm64_words, pos, fn);
        }
    }

    ulong word = mir_code[gid];
    uint op = uint(word & 0xFFUL);
    uint a  = uint((word >> 8) & 0xFFUL);
    uint b  = uint((word >> 16) & 0xFFUL);
    uint c  = uint((word >> 24) & 0xFFUL);
    int imm = as_type<int>(uint(word >> 32));

    switch (op) {
        case OP_NOP:
            arm64_words[pos++] = a64_nop();
            break;

        case OP_LOAD_IMM:
            pos = a64_emit_load_imm32(arm64_words, pos, 9u, imm);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_LOAD_HI32: {
            uint hi = as_type<uint>(imm);
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, a);
            arm64_words[pos++] = a64_movk(9u, hi & 0xFFFFu, 2u);
            arm64_words[pos++] = a64_movk(9u, hi >> 16, 3u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;
        }

        case OP_MOV:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_ADD:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_add_reg(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_SUB:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_sub_reg(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_MUL:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_mul(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_DIV:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_sdiv(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_MOD:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_sdiv(11u, 9u, 10u);
            arm64_words[pos++] = a64_msub(9u, 11u, 10u, 9u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_BIT_AND:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_and_reg(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_BIT_OR:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_orr_reg(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_BIT_XOR:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_eor_reg(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_SHL:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_lslv(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_SHR:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_asrv(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_NEG:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_neg_reg(9u, 9u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_BIT_NOT:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_mvn_reg(9u, 9u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_NOT:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_cmp_imm(9u, 0u);
            arm64_words[pos++] = a64_cset(9u, A64_COND_EQ);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_BOOL_NORM:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_cmp_imm(9u, 0u);
            arm64_words[pos++] = a64_cset(9u, A64_COND_NE);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_EQ:
        case OP_NE:
        case OP_LT:
        case OP_LE:
        case OP_GT:
        case OP_GE: {
            uint cond = A64_COND_EQ;
            if (op == OP_NE) cond = A64_COND_NE;
            else if (op == OP_LT) cond = A64_COND_LT;
            else if (op == OP_LE) cond = A64_COND_LE;
            else if (op == OP_GT) cond = A64_COND_GT;
            else if (op == OP_GE) cond = A64_COND_GE;
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_cmp_reg(9u, 10u);
            arm64_words[pos++] = a64_cset(9u, cond);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;
        }

        case OP_JMP: {
            int target_mir_s = int(gid) + imm;
            uint target_word = pos;
            if (target_mir_s >= 0 && uint(target_mir_s) < total_insns) {
                uint target_mir = uint(target_mir_s);
                target_word = arm64_offsets[target_mir];
                // Skip function prologue if branching back to the function's first MIR instruction.
                if (target_mir == fn_pc) {
                    target_word += fn_prolog_len;
                }
            }
            int rel = int(target_word) - int(pos);
            arm64_words[pos++] = a64_b(rel);
            break;
        }

        case OP_JZ:
        case OP_JNZ: {
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, a);
            // Skip the following B rel26 when the branch condition is NOT met.
            if (op == OP_JZ) {
                arm64_words[pos++] = a64_cbnz(9u, 2);
            } else {
                arm64_words[pos++] = a64_cbz(9u, 2);
            }
            int target_mir_s = int(gid) + imm;
            uint target_word = pos;
            if (target_mir_s >= 0 && uint(target_mir_s) < total_insns) {
                uint target_mir = uint(target_mir_s);
                target_word = arm64_offsets[target_mir];
                if (target_mir == fn_pc) {
                    target_word += fn_prolog_len;
                }
            }
            int rel = int(target_word) - int(pos);
            arm64_words[pos++] = a64_b(rel);
            break;
        }

        case OP_CALL: {
            uint reg_args = (c < 8u) ? c : 8u;
            uint stack_args = (c > 8u) ? (c - 8u) : 0u;
            uint stack_bytes = (stack_args > 0u) ? ((stack_args * 8u + 15u) & ~15u) : 0u;
            if (stack_args > 0u) {
                pos = a64_emit_sub_sp(arm64_words, pos, stack_bytes, 9u);
                for (uint j = 0u; j < stack_args; j++) {
                    arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b + 8u + j);
                    arm64_words[pos++] = a64_str_uoff(9u, 31u, j);
                }
            }
            for (uint i = 0u; i < reg_args; i++) {
                arm64_words[pos++] = a64_ldr_uoff(i, 19u, b + i);
            }
            uint target_mir = as_type<uint>(imm);
            uint target_word = (target_mir < total_insns) ? arm64_offsets[target_mir] : pos;
            int rel = int(target_word) - int(pos);
            arm64_words[pos++] = a64_bl(rel);
            if (stack_args > 0u) {
                pos = a64_emit_add_sp(arm64_words, pos, stack_bytes, 9u);
            }
            arm64_words[pos++] = a64_str_uoff(0u, 19u, a);
            break;
        }

        case OP_RET:
            arm64_words[pos++] = a64_ldr_uoff(0u, 19u, a);
            arm64_words[pos++] = a64_mov_sp(31u, 29u);           // MOV sp, x29 (reclaims frame + allocas)
            arm64_words[pos++] = a64_ldr_uoff(19u, 31u, 2u);     // LDR x19, [sp, #16]
            arm64_words[pos++] = a64_ldp_post(29u, 30u, 31u, 4); // LDP x29, x30, [sp], #32
            arm64_words[pos++] = a64_ret();
            break;

        case OP_RET_VOID:
            arm64_words[pos++] = a64_movz(0u, 0u, 0u);           // MOVZ x0, #0
            arm64_words[pos++] = a64_mov_sp(31u, 29u);           // MOV sp, x29
            arm64_words[pos++] = a64_ldr_uoff(19u, 31u, 2u);     // LDR x19, [sp, #16]
            arm64_words[pos++] = a64_ldp_post(29u, 30u, 31u, 4); // LDP x29, x30, [sp], #32
            arm64_words[pos++] = a64_ret();
            break;

        case OP_ALLOCA: {
            uint aligned = a64_alloca_aligned(imm);
            arm64_words[pos++] = a64_mov_sp(11u, 31u);           // x11 = old sp (end of zero loop)
            pos = a64_emit_sub_sp(arm64_words, pos, aligned, 10u);
            arm64_words[pos++] = a64_mov_sp(9u, 31u);            // x9 = new sp (base ptr)
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);       // r[a] = base ptr
            arm64_words[pos++] = a64_stp_post(31u, 31u, 9u, 2);  // STP xzr, xzr, [x9], #16
            arm64_words[pos++] = a64_cmp_reg(9u, 11u);           // CMP x9, x11
            arm64_words[pos++] = a64_b_cond(A64_COND_LO, -2);    // B.LO -2 (zero remaining 16B chunks)
            break;
        }

        case OP_LOAD64:
            if (a64_is_scaled_uoff64(imm)) {
                arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
                arm64_words[pos++] = a64_ldr_uoff(9u, 9u, uint(imm) >> 3);
                arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            } else {
                arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
                pos = a64_emit_add_imm32_inplace(arm64_words, pos, 9u, 10u, imm);
                arm64_words[pos++] = a64_ldr_uoff(9u, 9u, 0u);
                arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            }
            break;

        case OP_STORE64:
            if (a64_is_scaled_uoff64(imm)) {
                arm64_words[pos++] = a64_ldr_uoff(9u, 19u, a);
                arm64_words[pos++] = a64_ldr_uoff(10u, 19u, b);
                arm64_words[pos++] = a64_str_uoff(10u, 9u, uint(imm) >> 3);
            } else {
                arm64_words[pos++] = a64_ldr_uoff(9u, 19u, a);
                pos = a64_emit_add_imm32_inplace(arm64_words, pos, 9u, 10u, imm);
                arm64_words[pos++] = a64_ldr_uoff(10u, 19u, b);
                arm64_words[pos++] = a64_str_uoff(10u, 9u, 0u);
            }
            break;

        case OP_LOAD_IDX64:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, c);
            arm64_words[pos++] = a64_ldr_reg_lsl3(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_STORE_IDX64:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, a);
            arm64_words[pos++] = a64_ldr_uoff(10u, 19u, b);
            arm64_words[pos++] = a64_ldr_uoff(11u, 19u, c);
            arm64_words[pos++] = a64_str_reg_lsl3(11u, 9u, 10u);
            break;

        case OP_ADD_IMM:
            arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
            pos = a64_emit_add_imm32_inplace(arm64_words, pos, 9u, 10u, imm);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;

        case OP_EXTERN_CALL:
            if (imm < 0 || uint(imm) >= A64_RT_NUM_BUILTINS) {
                arm64_words[pos++] = a64_brk(0xFFFEu);
            } else {
                uint reg_args = (c < 8u) ? c : 8u;
                for (uint i = 0u; i < reg_args; i++) {
                    arm64_words[pos++] = a64_ldr_uoff(i, 19u, b + i);
                }
                uint stub_word = a64_rt_table_word(total_arm64_words) + uint(imm) * A64_RT_STUB_WORDS;
                int rel = int(stub_word) - int(pos);
                arm64_words[pos++] = a64_bl(rel);
                arm64_words[pos++] = a64_str_uoff(0u, 19u, a);
            }
            break;

        case OP_LOAD8:
            if (a64_is_uoff8(imm)) {
                arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
                arm64_words[pos++] = a64_ldrb_uoff(9u, 9u, uint(imm));
                arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            } else {
                arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b);
                pos = a64_emit_add_imm32_inplace(arm64_words, pos, 9u, 10u, imm);
                arm64_words[pos++] = a64_ldrb_uoff(9u, 9u, 0u);
                arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            }
            break;

        case OP_STORE8:
            if (a64_is_uoff8(imm)) {
                arm64_words[pos++] = a64_ldr_uoff(9u, 19u, a);
                arm64_words[pos++] = a64_ldr_uoff(10u, 19u, b);
                arm64_words[pos++] = a64_strb_uoff(10u, 9u, uint(imm));
            } else {
                arm64_words[pos++] = a64_ldr_uoff(9u, 19u, a);
                pos = a64_emit_add_imm32_inplace(arm64_words, pos, 9u, 10u, imm);
                arm64_words[pos++] = a64_ldr_uoff(10u, 19u, b);
                arm64_words[pos++] = a64_strb_uoff(10u, 9u, 0u);
            }
            break;

        case OP_RODATA_ADDR: {
            uint rodata_w = a64_rodata_word(total_arm64_words);
            uint delta_u = ((rodata_w - pos) * 4u) + as_type<uint>(imm);
            arm64_words[pos++] = a64_adr(9u, 0);
            arm64_words[pos++] = a64_movz(10u, delta_u & 0xFFFFu, 0u);
            arm64_words[pos++] = a64_movk(10u, delta_u >> 16, 1u);
            arm64_words[pos++] = a64_add_sxtw(9u, 9u, 10u);
            arm64_words[pos++] = a64_str_uoff(9u, 19u, a);
            break;
        }

        case OP_TRAP:
            arm64_words[pos++] = a64_brk(as_type<uint>(imm) & 0xFFFFu);
            break;

        default:
            arm64_words[pos++] = a64_brk(0xFFFFu);
            break;
    }
}
