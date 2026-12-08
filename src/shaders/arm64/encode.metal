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
// Calling convention & frame layout (Apple Silicon Darwin AAPCS64 — Milestone 5 Hardware Reg Promotion):
//   - Entry: `extern "C" fn(i64, ...) -> i64` (x0..x7 for args 0..7, stack [x29+save_bytes..] for args 8+, x0 return)
//   - Leaf fast path (bit 31 of `max_regs`, when `!has_call && !has_alloca && max_regs <= 12 && param_count <= 8`):
//       r0..r7 live in x0..x7 and r8..r11 live in caller-saved x12..x15! Prologue = 0 insns! Epilogue = (MOV x0, x_a) + RET!
//   - Standard path:
//       r0..r7 live directly in callee-saved hardware registers x20..x27 (saving only the pairs actually used!)
//       r8..r255 spill to `[x19, #(r - 8) * 8]` (x19 & spill frame omitted completely when `max_regs <= 8`!)
//       x28: runtime `builtin_ctx` pointer (preserved across calls)
//       x9, x10, x11: caller-saved temporaries (x18 platform register is never touched)
//       sp: always 16-byte aligned; `MOV sp, x29` in epilogue reclaims spill frame + all OP_ALLOCAs in 1 insn.

struct Arm64FnMeta {
    uint pc;
    uint code_len;
    uint param_count;
    uint max_regs; // bits 0..15 = effective reg count (1..256); bit 31 = A64_FN_LEAF_FAST
};

constant uint A64_FN_LEAF_FAST       = 0x80000000u;
constant uint A64_FN_NO_ALLOCA       = 0x40000000u;
constant uint A64_FN_SHRINK_WRAP     = 0x20000000u;
constant uint A64_FN_LEAF_20         = 0x10000000u; // !has_call && param_count <= 8: r0..8->x0..8, r9..14->x12..17, r15..22->x20..27
constant uint A64_FN_SCRATCH4        = 0x08000000u; // has_call && param_count <= 8: r0..C-1->x20.., rC..C+6->x12..17,x8 (or x0,x12..17)
constant uint A64_FN_CALLEE_HW_SHIFT = 23u;         // 4-bit C (0..8) for A64_FN_SCRATCH4
constant uint A64_FN_SCRATCH_X0      = 0x00400000u; // SCRATCH4 with max_call_argc <= 1: rC->x0, r(C+1..C+6)->x12..17
constant uint A64_FN_SHORT_TBZ       = 0x00200000u; // code_len <= 640 && max_call_argc <= 8 && param_count <= 8: +/-32KB TBZ guaranteed in range
constant uint A64_SHORT_FN_MAX       = 16384u;      // max MIR insns where +/-1MB B.cond/CBZ is guaranteed in range

// --- ARM64 Condition Codes ---
constant uint A64_COND_EQ = 0x0u; // ==
constant uint A64_COND_NE = 0x1u; // !=
constant uint A64_COND_HS = 0x2u; // unsigned >=
constant uint A64_COND_LO = 0x3u; // unsigned <
constant uint A64_COND_MI = 0x4u; // negative / IEEE-754 f64 <
constant uint A64_COND_PL = 0x5u; // positive or zero / IEEE-754 !(f64 <)
constant uint A64_COND_HI = 0x8u; // unsigned > / IEEE-754 !(f64 <=)
constant uint A64_COND_LS = 0x9u; // unsigned <= / IEEE-754 f64 <=
constant uint A64_COND_GE = 0xAu; // signed >= / IEEE-754 f64 >=
constant uint A64_COND_LT = 0xBu; // signed <
constant uint A64_COND_GT = 0xCu; // signed > / IEEE-754 f64 >
constant uint A64_COND_LE = 0xDu; // signed <=

// --- Unified Runtime Stub Table & Rodata Layout (shared by MAP_JIT & Mach-O) ---
// Layout immediately after user ARM64 words [0 .. total_arm64_words]:
//   [total_arm64_words .. rt_table_word]        : 0..3 NOP words (16-byte alignment)
//   [rt_table_word     .. rt_table_word + 36]   : 9 builtin stubs * 4 words (16B each)
//   [rodata_word       .. ]                     : read-only static data (`rodata`)
constant uint A64_RT_NUM_BUILTINS = 9u;
constant uint A64_RT_STUB_WORDS   = 4u;
constant uint A64_RT_TABLE_WORDS  = A64_RT_NUM_BUILTINS * A64_RT_STUB_WORDS;

inline uint a64_rt_table_word(uint total_arm64_words) {
    return (total_arm64_words + 3u) & ~3u;
}

inline uint a64_rodata_word(uint total_arm64_words) {
    return a64_rt_table_word(total_arm64_words) + A64_RT_TABLE_WORDS;
}

// --- AArch64 Machine Word Encoders ---

// STP Xt1, Xt2, [Xn|SP, #(slot_off * 8)]   (signed offset 64-bit pair store)
inline uint a64_stp_off(uint rt1, uint rt2, uint rn, int slot_off) {
    uint imm7 = uint(slot_off) & 0x7Fu;
    return 0xA9000000u | (imm7 << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt1 & 31u);
}

// LDP Xt1, Xt2, [Xn|SP, #(slot_off * 8)]   (signed offset 64-bit pair load)
inline uint a64_ldp_off(uint rt1, uint rt2, uint rn, int slot_off) {
    uint imm7 = uint(slot_off) & 0x7Fu;
    return 0xA9400000u | (imm7 << 15) | ((rt2 & 31u) << 10) | ((rn & 31u) << 5) | (rt1 & 31u);
}

// STP Dt1, Dt2, [Xn|SP, #(slot_off * 8)]   (signed offset 64-bit FP pair store)
inline uint a64_stp_d_off(uint dt1, uint dt2, uint rn, int slot_off) {
    uint imm7 = uint(slot_off) & 0x7Fu;
    return 0x6D000000u | (imm7 << 15) | ((dt2 & 31u) << 10) | ((rn & 31u) << 5) | (dt1 & 31u);
}

// LDP Dt1, Dt2, [Xn|SP, #(slot_off * 8)]   (signed offset 64-bit FP pair load)
inline uint a64_ldp_d_off(uint dt1, uint dt2, uint rn, int slot_off) {
    uint imm7 = uint(slot_off) & 0x7Fu;
    return 0x6D400000u | (imm7 << 15) | ((dt2 & 31u) << 10) | ((rn & 31u) << 5) | (dt1 & 31u);
}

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

// STUR/LDUR Xt/Dt/Wt, [Xn|SP, #simm9]      (signed unscaled 9-bit byte offset, -256..255)
inline uint a64_stur(uint rt, uint rn, int simm9) {
    return 0xF8000000u | ((uint(simm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (rt & 31u);
}
inline uint a64_ldur(uint rt, uint rn, int simm9) {
    return 0xF8400000u | ((uint(simm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (rt & 31u);
}
inline uint a64_stur_d(uint dt, uint rn, int simm9) {
    return 0xFC000000u | ((uint(simm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (dt & 31u);
}
inline uint a64_ldur_d(uint dt, uint rn, int simm9) {
    return 0xFC400000u | ((uint(simm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (dt & 31u);
}
inline uint a64_sturb(uint rt, uint rn, int simm9) {
    return 0x38000000u | ((uint(simm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (rt & 31u);
}
inline uint a64_ldurb(uint rt, uint rn, int simm9) {
    return 0x38400000u | ((uint(simm9) & 0x1FFu) << 12) | ((rn & 31u) << 5) | (rt & 31u);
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

// ADD Xd, Xn, Xm, LSL #sh
inline uint a64_add_reg_lsl(uint rd, uint rn, uint rm, uint sh) {
    return 0x8B000000u | ((rm & 31u) << 16) | ((sh & 63u) << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// SUB Xd, Xn, Xm, LSL #sh
inline uint a64_sub_reg_lsl(uint rd, uint rn, uint rm, uint sh) {
    return 0xCB000000u | ((rm & 31u) << 16) | ((sh & 63u) << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// BIC Xd, Xn, Xm  (Xn & ~Xm)
inline uint a64_bic_reg(uint rd, uint rn, uint rm) {
    return 0x8A200000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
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

// UMULH Xd, Xn, Xm  (high 64 bits of unsigned 64x64 -> 128-bit product)
inline uint a64_umulh(uint rd, uint rn, uint rm) {
    return 0x9BC07C00u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// MADD Xd, Xn, Xm, Xa  (Xd = Xa + Xn * Xm)
inline uint a64_madd(uint rd, uint rn, uint rm, uint ra) {
    return 0x9B000000u | ((rm & 31u) << 16) | ((ra & 31u) << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// SDIV Xd, Xn, Xm
inline uint a64_sdiv(uint rd, uint rn, uint rm) {
    return 0x9AC00C00u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// UDIV Xd, Xn, Xm
inline uint a64_udiv(uint rd, uint rn, uint rm) {
    return 0x9AC00800u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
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

// MOV Xd, Xm  (alias of ORR Xd, xzr, Xm)
inline uint a64_mov_reg(uint rd, uint rm) {
    return a64_orr_reg(rd, 31u, rm);
}

// MOV Wd, Wm  (alias of ORR Wd, wzr, Wm — zero-extends low 32 bits into Xd)
inline uint a64_mov_w(uint rd, uint rm) {
    return 0x2A0003E0u | ((rm & 31u) << 16) | (rd & 31u);
}

// EOR Xd, Xn, Xm
inline uint a64_eor_reg(uint rd, uint rn, uint rm) {
    return 0xCA000000u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// EOR Xd/Wd, Xn/Wn, Xm/Wm, LSL|LSR|ASR|ROR #sh
inline uint a64_eor_shift_reg(uint rd, uint rn, uint rm, uint shift_type, uint sh, bool is32) {
    uint base = is32 ? 0x4A000000u : 0xCA000000u;
    uint amt = is32 ? (sh & 31u) : (sh & 63u);
    return base | ((shift_type & 3u) << 22) | ((rm & 31u) << 16) | (amt << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// EOR Xd, Xn, #0x8000_0000_0000_0000 (1-cycle IEEE-754 f64 sign-bit negate in GPR)
inline uint a64_eor_imm_signbit(uint rd, uint rn) {
    return 0xD2410000u | ((rn & 31u) << 5) | (rd & 31u);
}

// AND Xd, Xn, #0x7FFF_FFFF_FFFF_FFFF (1-cycle IEEE-754 f64 abs in GPR)
inline uint a64_and_imm_clear_signbit(uint rd, uint rn) {
    return 0x9240F800u | ((rn & 31u) << 5) | (rd & 31u);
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

// LSRV Xd, Xn, Xm (logical unsigned right shift)
inline uint a64_lsrv(uint rd, uint rn, uint rm) {
    return 0x9AC02400u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rd & 31u);
}

// LSL Xd, Xn, #k  (alias of UBFM Xd, Xn, #(64-k)&63, #(63-k))
inline uint a64_lsl_imm(uint rd, uint rn, uint k) {
    uint s = k & 63u;
    uint immr = (64u - s) & 63u;
    uint imms = 63u - s;
    return 0xD3400000u | (immr << 16) | (imms << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// ASR Xd, Xn, #k  (alias of SBFM Xd, Xn, #k, #63)
inline uint a64_asr_imm(uint rd, uint rn, uint k) {
    uint s = k & 63u;
    return 0x93400000u | (s << 16) | (63u << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// LSR Xd, Xn, #k  (alias of UBFM Xd, Xn, #k, #63)
inline uint a64_lsr_imm(uint rd, uint rn, uint k) {
    uint s = k & 63u;
    return 0xD3400000u | (s << 16) | (63u << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// AND Xd, Xn, #((1<<k)-1)  (N=1, immr=0, imms=k-1 for k in 1..=63)
inline uint a64_and_mask_imm(uint rd, uint rn, uint k) {
    uint imms = ((k > 0u) ? (k - 1u) : 0u) & 63u;
    return 0x92400000u | (imms << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// ROR Xd, Xn, #k  (alias of EXTR Xd, Xn, Xn, #k)
inline uint a64_ror64_imm(uint rd, uint rn, uint k) {
    uint s = k & 63u;
    return 0x93C00000u | ((rn & 31u) << 16) | (s << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// ROR Wd, Wn, #k  (alias of EXTR Wd, Wn, Wn, #k — zero-extends to Xd)
inline uint a64_ror32_imm(uint rd, uint rn, uint k) {
    uint s = k & 31u;
    return 0x13800000u | ((rn & 31u) << 16) | (s << 10) | ((rn & 31u) << 5) | (rd & 31u);
}

// LDRB Wt, [Xn, Xm]
inline uint a64_ldrb_reg(uint rt, uint rn, uint rm) {
    return 0x38606800u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rt & 31u);
}

// STRB Wt, [Xn, Xm]
inline uint a64_strb_reg(uint rt, uint rn, uint rm) {
    return 0x38206800u | ((rm & 31u) << 16) | ((rn & 31u) << 5) | (rt & 31u);
}

// --- IEEE-754 f64 Scalar Floating-Point Encoders (64-bit D0/D1 scratch) ---

// FMOV Dd, Xn
inline uint a64_fmov_d_x(uint dd, uint xn) {
    return 0x9E670000u | ((xn & 31u) << 5) | (dd & 31u);
}

// FMOV Xd, Dn
inline uint a64_fmov_x_d(uint xd, uint dn) {
    return 0x9E660000u | ((dn & 31u) << 5) | (xd & 31u);
}

// FADD Dd, Dn, Dm
inline uint a64_fadd(uint dd, uint dn, uint dm) {
    return 0x1E602800u | ((dm & 31u) << 16) | ((dn & 31u) << 5) | (dd & 31u);
}

// FSUB Dd, Dn, Dm
inline uint a64_fsub(uint dd, uint dn, uint dm) {
    return 0x1E603800u | ((dm & 31u) << 16) | ((dn & 31u) << 5) | (dd & 31u);
}

// FMUL Dd, Dn, Dm
inline uint a64_fmul(uint dd, uint dn, uint dm) {
    return 0x1E600800u | ((dm & 31u) << 16) | ((dn & 31u) << 5) | (dd & 31u);
}

// FMADD Dd, Dn, Dm, Da  (Dd = Dn * Dm + Da, single IEEE-754 rounding)
inline uint a64_fmadd(uint dd, uint dn, uint dm, uint da) {
    return 0x1F400000u | ((dm & 31u) << 16) | ((da & 31u) << 10) | ((dn & 31u) << 5) | (dd & 31u);
}

// FDIV Dd, Dn, Dm
inline uint a64_fdiv(uint dd, uint dn, uint dm) {
    return 0x1E601800u | ((dm & 31u) << 16) | ((dn & 31u) << 5) | (dd & 31u);
}

// FNEG Dd, Dn
inline uint a64_fneg(uint dd, uint dn) {
    return 0x1E614000u | ((dn & 31u) << 5) | (dd & 31u);
}

// FABS Dd, Dn
inline uint a64_fabs(uint dd, uint dn) {
    return 0x1E60C000u | ((dn & 31u) << 5) | (dd & 31u);
}

// FMOV Dd, Dn
inline uint a64_fmov_d_d(uint dd, uint dn) {
    return 0x1E604000u | ((dn & 31u) << 5) | (dd & 31u);
}

// LDR Dt, [Xn, #(uimm12 * 8)]
inline uint a64_ldr_d_uoff(uint dt, uint rn, uint uimm12) {
    return 0xFD400000u | ((uimm12 & 0xFFFu) << 10) | ((rn & 31u) << 5) | (dt & 31u);
}

// STR Dt, [Xn, #(uimm12 * 8)]
inline uint a64_str_d_uoff(uint dt, uint rn, uint uimm12) {
    return 0xFD000000u | ((uimm12 & 0xFFFu) << 10) | ((rn & 31u) << 5) | (dt & 31u);
}

// FSQRT Dd, Dn
inline uint a64_fsqrt(uint dd, uint dn) {
    return 0x1E61C000u | ((dn & 31u) << 5) | (dd & 31u);
}

// FRINTM Dd, Dn (floor)
inline uint a64_frintm(uint dd, uint dn) {
    return 0x1E654000u | ((dn & 31u) << 5) | (dd & 31u);
}

// FRINTP Dd, Dn (ceil)
inline uint a64_frintp(uint dd, uint dn) {
    return 0x1E64C000u | ((dn & 31u) << 5) | (dd & 31u);
}

// FRINTA Dd, Dn (round, ties away from zero)
inline uint a64_frinta(uint dd, uint dn) {
    return 0x1E664000u | ((dn & 31u) << 5) | (dd & 31u);
}

// FRINTZ Dd, Dn (trunc)
inline uint a64_frintz(uint dd, uint dn) {
    return 0x1E65C000u | ((dn & 31u) << 5) | (dd & 31u);
}

// CSEL Xd, Xn, Xm, cond
inline uint a64_csel(uint rd, uint rn, uint rm, uint cond) {
    return 0x9A800000u | ((rm & 31u) << 16) | ((cond & 15u) << 12) | ((rn & 31u) << 5) | (rd & 31u);
}

// CSINC Xd, Xn, Xm, cond (Xd = cond ? Xn : Xm + 1)
inline uint a64_csinc(uint rd, uint rn, uint rm, uint cond) {
    return 0x9A800400u | ((rm & 31u) << 16) | ((cond & 15u) << 12) | ((rn & 31u) << 5) | (rd & 31u);
}

// FCSEL Dd, Dn, Dm, cond
inline uint a64_fcsel(uint dd, uint dn, uint dm, uint cond) {
    return 0x1E600C00u | ((dm & 31u) << 16) | ((cond & 15u) << 12) | ((dn & 31u) << 5) | (dd & 31u);
}

// CLZ Xd, Xn / Wd, Wn
inline uint a64_clz_x(uint rd, uint rn) { return 0xDAC01000u | ((rn & 31u) << 5) | (rd & 31u); }
inline uint a64_clz_w(uint rd, uint rn) { return 0x5AC01000u | ((rn & 31u) << 5) | (rd & 31u); }

// RBIT Xd, Xn / Wd, Wn
inline uint a64_rbit_x(uint rd, uint rn) { return 0xDAC00000u | ((rn & 31u) << 5) | (rd & 31u); }
inline uint a64_rbit_w(uint rd, uint rn) { return 0x5AC00000u | ((rn & 31u) << 5) | (rd & 31u); }

// REV Xd, Xn / Wd, Wn
inline uint a64_rev_x(uint rd, uint rn) { return 0xDAC00C00u | ((rn & 31u) << 5) | (rd & 31u); }
inline uint a64_rev_w(uint rd, uint rn) { return 0x5AC00800u | ((rn & 31u) << 5) | (rd & 31u); }

// SIMD popcnt: CNT Vd.8B, Vn.8B; ADDV Bd, Vn.8B; UMOV Wd, Vn.B[0]
inline uint a64_cnt_8b(uint vd, uint vn)  { return 0x0E205800u | ((vn & 31u) << 5) | (vd & 31u); }
inline uint a64_addv_8b(uint vd, uint vn) { return 0x0E31B800u | ((vn & 31u) << 5) | (vd & 31u); }
inline uint a64_umov_b0(uint rd, uint vn) { return 0x0E013C00u | ((vn & 31u) << 5) | (rd & 31u); }

// FCMP Dn, Dm
inline uint a64_fcmp(uint dn, uint dm) {
    return 0x1E602000u | ((dm & 31u) << 16) | ((dn & 31u) << 5);
}

// FCMP Dn, #0.0
inline uint a64_fcmp_zero(uint dn) {
    return 0x1E602008u | ((dn & 31u) << 5);
}

// SCVTF Dd, Xn (signed i64 -> f64)
inline uint a64_scvtf(uint dd, uint xn) {
    return 0x9E620000u | ((xn & 31u) << 5) | (dd & 31u);
}

// UCVTF Dd, Xn (unsigned u64 -> f64)
inline uint a64_ucvtf(uint dd, uint xn) {
    return 0x9E630000u | ((xn & 31u) << 5) | (dd & 31u);
}

// FCVTZS Xd, Dn (f64 -> signed i64, truncating toward zero, saturating)
inline uint a64_fcvtzs(uint xd, uint dn) {
    return 0x9E780000u | ((dn & 31u) << 5) | (xd & 31u);
}

// FCVTZU Xd, Dn (f64 -> unsigned u64, truncating toward zero, saturating)
inline uint a64_fcvtzu(uint xd, uint dn) {
    return 0x9E790000u | ((dn & 31u) << 5) | (xd & 31u);
}

// CMP Xn, Xm  (alias of SUBS xzr, Xn, Xm)
inline uint a64_cmp_reg(uint rn, uint rm) {
    return 0xEB00001Fu | ((rm & 31u) << 16) | ((rn & 31u) << 5);
}

// CMP Xn, #imm12  (alias of SUBS xzr, Xn, #imm12)
inline uint a64_cmp_imm(uint rn, uint imm12) {
    return 0xF100001Fu | ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5);
}

// CMP Xn, #imm12, LSL #12  (alias of SUBS xzr, Xn, #imm12, LSL #12)
inline uint a64_cmp_imm_sh12(uint rn, uint imm12) {
    return 0xF140001Fu | ((imm12 & 0xFFFu) << 10) | ((rn & 31u) << 5);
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

// TBZ Xt, #bit, rel14 (test bit 0..=63 and branch if zero; +/-32KB reach)
inline uint a64_tbz(uint rt, uint bit, int rel_words) {
    uint b5  = (bit >> 5) & 1u;
    uint b40 = bit & 0x1Fu;
    return 0x36000000u | (b5 << 31) | (b40 << 19) | ((uint(rel_words) & 0x3FFFu) << 5) | (rt & 31u);
}

// TBNZ Xt, #bit, rel14 (test bit 0..=63 and branch if non-zero; +/-32KB reach)
inline uint a64_tbnz(uint rt, uint bit, int rel_words) {
    uint b5  = (bit >> 5) & 1u;
    uint b40 = bit & 0x1Fu;
    return 0x37000000u | (b5 << 31) | (b40 << 19) | ((uint(rel_words) & 0x3FFFu) << 5) | (rt & 31u);
}

inline uint a64_ret() {
    return 0xD65F03C0u;
}

// FMOV Dd, #imm8 (8-bit AArch64 modified IEEE-754 double immediate)
inline uint a64_fmov_d_imm(uint dd, uint imm8) {
    return 0x1E601000u | ((imm8 & 0xFFu) << 13) | (dd & 31u);
}

// Returns 0..=255 if `bits` fits AArch64 `FMOV Dd, #imm8`, else 0xFFFFFFFFu.
inline uint a64_encode_f64_imm8(ulong bits) {
    if ((bits & 0x0000FFFFFFFFFFFFUL) != 0UL) return 0xFFFFFFFFu;
    uint exp = uint((bits >> 52) & 0x7FFUL);
    if (exp < 1020u || exp > 1027u) return 0xFFFFFFFFu;
    uint sign = uint((bits >> 63) & 1UL);
    uint bcd = (exp - 1020u) ^ 4u;
    uint mant4 = uint((bits >> 48) & 0xFUL);
    return (sign << 7) | (bcd << 4) | mant4;
}

inline uint a64_nop() {
    return 0xD503201Fu;
}

inline uint a64_brk(uint imm16) {
    return 0xD4200000u | ((imm16 & 0xFFFFu) << 5);
}

