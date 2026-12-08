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

inline uint a64_count_add_imm32_reg(uint dst, uint src, int imm) {
    if (imm == 0) return (dst == src) ? 0u : 1u;
    if (imm > 0 && imm < 4096) return 1u;
    if (imm < 0 && imm > -4096) return 1u;
    return a64_count_load_imm32(imm) + 1u;
}

inline uint a64_emit_add_imm32_reg(device uint* out, uint pos, uint dst, uint src, uint tmp, int imm) {
    if (imm == 0) {
        if (dst != src) out[pos++] = a64_mov_reg(dst, src);
        return pos;
    }
    if (imm > 0 && imm < 4096) {
        out[pos++] = a64_add_imm(dst, src, uint(imm), 0u);
        return pos;
    }
    if (imm < 0 && imm > -4096) {
        out[pos++] = a64_sub_imm(dst, src, uint(-imm), 0u);
        return pos;
    }
    pos = a64_emit_load_imm32(out, pos, tmp, imm);
    out[pos++] = a64_add_reg(dst, src, tmp);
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

// --- Hardware Register Promotion & Frame Helpers ---

inline bool a64_is_leaf_fast(Arm64FnMeta fn) {
    return (fn.max_regs & A64_FN_LEAF_FAST) != 0u;
}

inline bool a64_is_leaf_20(Arm64FnMeta fn) {
    return !a64_is_leaf_fast(fn) && ((fn.max_regs & A64_FN_LEAF_20) != 0u);
}

inline bool a64_is_scratch4(Arm64FnMeta fn) {
    return !a64_is_leaf_fast(fn) && !a64_is_leaf_20(fn) && ((fn.max_regs & A64_FN_SCRATCH4) != 0u);
}

inline uint a64_fn_param_count(Arm64FnMeta fn) {
    return fn.param_count & 0x1FFu;
}

inline bool a64_is_fp_reg(Arm64FnMeta fn, uint r) {
    return r < 20u && (((fn.param_count >> 9) >> r) & 1u) != 0u;
}

inline uint a64_fp_hw_reg(uint r) {
    return (r < 6u) ? (2u + r) : (16u + (r - 6u));
}

inline uint a64_fn_eff_regs(Arm64FnMeta fn) {
    uint mr = fn.max_regs & 0xFFFFu;
    uint pc = a64_fn_param_count(fn);
    uint regs = (mr > pc) ? mr : pc;
    if (regs < 1u) regs = 1u;
    if (regs > 256u) regs = 256u;
    return regs;
}

inline uint a64_fn_callee_hw(Arm64FnMeta fn) {
    if (a64_is_leaf_fast(fn)) return 0u;
    uint regs = a64_fn_eff_regs(fn);
    if (a64_is_leaf_20(fn)) {
        if (regs <= 15u) return 0u;
        uint c = regs - 15u;
        return (c < 8u) ? c : 8u;
    }
    if (a64_is_scratch4(fn)) {
        uint c = (fn.max_regs >> A64_FN_CALLEE_HW_SHIFT) & 0xFu;
        if (c > 8u) c = 8u;
        return (c < regs) ? c : regs;
    }
    return (regs < 8u) ? regs : 8u;
}

inline uint a64_fn_spill_base(Arm64FnMeta fn) {
    if (a64_is_leaf_fast(fn)) return 15u;
    if (a64_is_leaf_20(fn)) return 23u;
    if (a64_is_scratch4(fn)) return a64_fn_callee_hw(fn) + 7u;
    return 8u;
}

inline uint a64_fn_hw_pairs(Arm64FnMeta fn) {
    uint hw = a64_fn_callee_hw(fn);
    return (hw + 1u) >> 1; // 0..4 pairs of callee-saved x20..x27
}

inline bool a64_fn_needs_x19(Arm64FnMeta fn) {
    return a64_fn_eff_regs(fn) > a64_fn_spill_base(fn);
}

inline uint a64_fn_spill_bytes(Arm64FnMeta fn) {
    uint regs = a64_fn_eff_regs(fn);
    uint sb = a64_fn_spill_base(fn);
    if (regs <= sb) return 0u;
    return ((regs - sb) * 8u + 15u) & ~15u;
}

inline uint a64_fn_hw_base_slots(Arm64FnMeta fn) {
    return a64_fn_needs_x19(fn) ? 4u : 2u; // [x29+32] if x19 saved else [x29+16]
}

inline uint a64_fn_save_slots(Arm64FnMeta fn) {
    return a64_fn_hw_base_slots(fn) + a64_fn_hw_pairs(fn) * 2u; // 2..12 slots (16..96B)
}

inline bool a64_is_hw(Arm64FnMeta fn, uint r) {
    return r < a64_fn_spill_base(fn);
}

inline uint a64_hw_reg(Arm64FnMeta fn, uint r) {
    if (a64_is_leaf_fast(fn)) {
        return (r < 9u) ? r : (r + 3u); // r0..r8 -> x0..x8, r9..r14 -> x12..x17
    }
    if (a64_is_leaf_20(fn)) {
        if (r < 9u) return r;           // r0..r8   -> x0..x8
        if (r < 15u) return r + 3u;     // r9..r14  -> x12..x17
        return 20u + (r - 15u);         // r15..r22 -> x20..x27
    }
    if (a64_is_scratch4(fn)) {
        uint c = a64_fn_callee_hw(fn);
        if (r < c) return 20u + r;      // r0..C-1  -> x20..x(20+C-1)
        if ((fn.max_regs & A64_FN_SCRATCH_X0) != 0u) {
            return (r == c) ? 0u : (12u + (r - c - 1u));
        }
        uint k = r - c;
        return (k < 6u) ? (12u + k) : 8u; // rC..C+5 -> x12..x17, r(C+6) -> x8
    }
    return 20u + r;
}

inline uint a64_count_load_vr(Arm64FnMeta fn, uint r) {
    return a64_is_hw(fn, r) ? 0u : 1u;
}

inline uint a64_count_store_vr(Arm64FnMeta fn, uint r) {
    return a64_is_hw(fn, r) ? 0u : 1u;
}

inline uint a64_dst_vr(Arm64FnMeta fn, uint r, uint tmp) {
    return a64_is_hw(fn, r) ? a64_hw_reg(fn, r) : tmp;
}

inline uint a64_emit_load_vr(device uint* out, thread uint& pos, Arm64FnMeta fn, uint r, uint tmp) {
    if (a64_is_hw(fn, r)) return a64_hw_reg(fn, r);
    out[pos++] = a64_ldr_uoff(tmp, 19u, r - a64_fn_spill_base(fn));
    return tmp;
}

inline void a64_emit_store_vr(device uint* out, thread uint& pos, Arm64FnMeta fn, uint r, uint val_reg) {
    if (!a64_is_hw(fn, r)) {
        out[pos++] = a64_str_uoff(val_reg, 19u, r - a64_fn_spill_base(fn));
    }
}

inline uint a64_count_load_fp(Arm64FnMeta fn, uint r) {
    return a64_is_fp_reg(fn, r) ? 0u : (a64_count_load_vr(fn, r) + 1u);
}

inline uint a64_count_store_fp(Arm64FnMeta fn, uint r) {
    return a64_is_fp_reg(fn, r) ? 0u : (1u + a64_count_store_vr(fn, r));
}

inline uint a64_dst_fp(Arm64FnMeta fn, uint r, uint d_tmp) {
    return a64_is_fp_reg(fn, r) ? a64_fp_hw_reg(r) : d_tmp;
}

inline uint a64_emit_load_fp(device uint* out, thread uint& pos, Arm64FnMeta fn, uint r, uint d_tmp, uint gpr_tmp) {
    if (a64_is_fp_reg(fn, r)) return a64_fp_hw_reg(r);
    uint rb = a64_emit_load_vr(out, pos, fn, r, gpr_tmp);
    out[pos++] = a64_fmov_d_x(d_tmp, rb);
    return d_tmp;
}

inline void a64_emit_store_fp(device uint* out, thread uint& pos, Arm64FnMeta fn, uint r, uint d_val) {
    if (!a64_is_fp_reg(fn, r)) {
        uint ra = a64_dst_vr(fn, r, 9u);
        out[pos++] = a64_fmov_x_d(ra, d_val);
        a64_emit_store_vr(out, pos, fn, r, ra);
    }
}

inline uint a64_cmp_cond_to_a64(uint c_flags) {
    uint cc = c_flags & 7u;
    bool uns = (c_flags & CMP_FLAG_UNSIGNED) != 0u;
    if (cc == CMP_COND_EQ) return A64_COND_EQ;
    if (cc == CMP_COND_NE) return A64_COND_NE;
    if (uns) {
        if (cc == CMP_COND_LT) return A64_COND_LO;
        if (cc == CMP_COND_GE) return A64_COND_HS;
        if (cc == CMP_COND_LE) return A64_COND_LS;
        return A64_COND_HI;
    }
    if (cc == CMP_COND_LT) return A64_COND_LT;
    if (cc == CMP_COND_GE) return A64_COND_GE;
    if (cc == CMP_COND_LE) return A64_COND_LE;
    return A64_COND_GT;
}

inline uint a64_cmp_float_jump_cond(uint c_flags) {
    uint cc = c_flags & 7u;
    bool is_jnz = (c_flags & CMP_FLAG_JNZ) != 0u;
    if (is_jnz) {
        if (cc == CMP_COND_EQ) return A64_COND_EQ;
        if (cc == CMP_COND_NE) return A64_COND_NE;
        if (cc == CMP_COND_LT) return A64_COND_MI;
        if (cc == CMP_COND_GE) return A64_COND_GE;
        if (cc == CMP_COND_LE) return A64_COND_LS;
        return A64_COND_GT;
    }
    if (cc == CMP_COND_EQ) return A64_COND_NE;
    if (cc == CMP_COND_NE) return A64_COND_EQ;
    if (cc == CMP_COND_LT) return A64_COND_PL;
    if (cc == CMP_COND_GE) return A64_COND_LT;
    if (cc == CMP_COND_LE) return A64_COND_HI;
    return A64_COND_LE;
}

inline bool a64_is_cmp_jz_cbz(uint c, uint b, bool short_br) {
    return short_br
        && ((c & (CMP_FLAG_FLOAT | CMP_FLAG_IMM_SH12)) == 0u)
        && ((c & CMP_FLAG_IMM8) != 0u)
        && (b == 0u)
        && (((c & 7u) == CMP_COND_EQ) || ((c & 7u) == CMP_COND_NE));
}

inline bool a64_fn_fixed_sp(Arm64FnMeta fn) {
    return !a64_fn_needs_x19(fn) && ((fn.max_regs & A64_FN_NO_ALLOCA) != 0u);
}

inline uint a64_count_prologue(Arm64FnMeta fn) {
    if (a64_is_leaf_fast(fn)) return 0u;
    bool leaf20 = a64_is_leaf_20(fn);
    bool needs_x19 = a64_fn_needs_x19(fn);
    bool fixed_sp = a64_fn_fixed_sp(fn);
    uint hw_pairs = a64_fn_hw_pairs(fn);
    uint spill_bytes = a64_fn_spill_bytes(fn);
    uint pcnt = a64_fn_param_count(fn);
    uint reg_args = leaf20 ? 0u : ((pcnt < 8u) ? pcnt : 8u);
    uint stack_args = leaf20 ? 0u : ((pcnt > 8u) ? (pcnt - 8u) : 0u);
    uint param_movs = 0u;
    for (uint i = 0u; i < reg_args; i++) {
        if (a64_hw_reg(fn, i) != i) param_movs++;
    }
    uint words = (fixed_sp ? 1u : 2u) + hw_pairs + param_movs + stack_args * 2u;
    if (needs_x19) {
        words += 2u + a64_count_adjust_sp(spill_bytes);
    }
    return words;
}

inline uint a64_emit_prologue(device uint* out, uint pos, Arm64FnMeta fn) {
    if (a64_is_leaf_fast(fn)) return pos;
    bool leaf20 = a64_is_leaf_20(fn);
    bool needs_x19 = a64_fn_needs_x19(fn);
    bool fixed_sp = a64_fn_fixed_sp(fn);
    uint hw_pairs = a64_fn_hw_pairs(fn);
    uint hw_base = a64_fn_hw_base_slots(fn);
    uint save_slots = a64_fn_save_slots(fn);
    uint spill_bytes = a64_fn_spill_bytes(fn);
    uint frame_base = fixed_sp ? 31u : 29u;

    out[pos++] = a64_stp_pre(29u, 30u, 31u, -int(save_slots)); // STP x29, x30, [sp, #-save_bytes]!
    if (!fixed_sp) {
        out[pos++] = a64_mov_sp(29u, 31u);                     // MOV x29, sp
    }
    if (needs_x19) {
        out[pos++] = a64_str_uoff(19u, 29u, 2u);               // STR x19, [x29, #16]
    }
    for (uint p = 0u; p < hw_pairs; p++) {
        out[pos++] = a64_stp_off(20u + p * 2u, 21u + p * 2u, frame_base, int(hw_base + p * 2u));
    }
    if (needs_x19) {
        pos = a64_emit_sub_sp(out, pos, spill_bytes, 9u);      // SUB sp, sp, #spill_bytes
        out[pos++] = a64_mov_sp(19u, 31u);                     // MOV x19, sp
    }
    if (!leaf20) {
        uint pcnt = a64_fn_param_count(fn);
        uint reg_args = (pcnt < 8u) ? pcnt : 8u;
        for (uint i = 0u; i < reg_args; i++) {
            uint dst = a64_hw_reg(fn, i);
            if (dst != i) {
                out[pos++] = a64_mov_reg(dst, i);              // MOV hw(i), x_i
            }
        }
        if (pcnt > 8u) {
            uint stack_args = pcnt - 8u;
            for (uint j = 0u; j < stack_args; j++) {
                out[pos++] = a64_ldr_uoff(9u, 29u, save_slots + j); // LDR x9, [x29, #(save_bytes + j*8)]
                out[pos++] = a64_str_uoff(9u, 19u, j);              // STR x9, [x19, #j*8]
            }
        }
    }
    return pos;
}

inline uint a64_count_epilogue(Arm64FnMeta fn, uint op, uint a) {
    if (a64_is_leaf_fast(fn)) {
        if (op == OP_RET && !a64_is_fp_reg(fn, a) && a == 0u) return 1u; // RET (result already in x0!)
        return 2u;                                                       // MOV/FMOV x0 + RET
    }
    uint hw_pairs = a64_fn_hw_pairs(fn);
    uint x19_w = a64_fn_needs_x19(fn) ? 1u : 0u;
    uint sp_w = a64_fn_fixed_sp(fn) ? 0u : 1u;
    uint ret_w = (op == OP_RET && !a64_is_fp_reg(fn, a) && a64_is_hw(fn, a) && a64_hw_reg(fn, a) == 0u) ? 0u : 1u;
    return 2u + ret_w + sp_w + hw_pairs + x19_w;
}

inline uint a64_emit_epilogue(device uint* out, uint pos, Arm64FnMeta fn, uint op, uint a) {
    if (a64_is_leaf_fast(fn)) {
        if (op == OP_RET) {
            if (a64_is_fp_reg(fn, a)) {
                out[pos++] = a64_fmov_x_d(0u, a64_fp_hw_reg(a));
            } else {
                uint ra = a64_hw_reg(fn, a);
                if (ra != 0u) out[pos++] = a64_mov_reg(0u, ra);
            }
        } else {
            out[pos++] = a64_movz(0u, 0u, 0u);
        }
        out[pos++] = a64_ret();
        return pos;
    }
    bool needs_x19 = a64_fn_needs_x19(fn);
    bool fixed_sp = a64_fn_fixed_sp(fn);
    uint hw_pairs = a64_fn_hw_pairs(fn);
    uint hw_base = a64_fn_hw_base_slots(fn);
    uint save_slots = a64_fn_save_slots(fn);
    uint frame_base = fixed_sp ? 31u : 29u;

    if (op == OP_RET) {
        if (a64_is_fp_reg(fn, a)) {
            out[pos++] = a64_fmov_x_d(0u, a64_fp_hw_reg(a));
        } else if (a64_is_hw(fn, a)) {
            uint ra = a64_hw_reg(fn, a);
            if (ra != 0u) out[pos++] = a64_mov_reg(0u, ra);
        } else {
            out[pos++] = a64_ldr_uoff(0u, 19u, a - a64_fn_spill_base(fn));
        }
    } else {
        out[pos++] = a64_movz(0u, 0u, 0u);
    }
    if (!fixed_sp) {
        out[pos++] = a64_mov_sp(31u, 29u);                     // MOV sp, x29 (reclaims spill + allocas)
    }
    for (uint p = 0u; p < hw_pairs; p++) {
        out[pos++] = a64_ldp_off(20u + p * 2u, 21u + p * 2u, frame_base, int(hw_base + p * 2u));
    }
    if (needs_x19) {
        out[pos++] = a64_ldr_uoff(19u, 29u, 2u);               // LDR x19, [x29, #16]
    }
    out[pos++] = a64_ldp_post(29u, 30u, 31u, int(save_slots)); // LDP x29, x30, [sp], #save_bytes
    out[pos++] = a64_ret();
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
    Arm64FnMeta fn = Arm64FnMeta{0u, 0xFFFFFFFFu, 0u, 256u};
    uint fid = a64_find_fn(fn_metas, num_fns, gid);
    if (fid != 0xFFFFFFFFu) {
        fn = fn_metas[fid];
        bool shrink = (fn.max_regs & A64_FN_SHRINK_WRAP) != 0u;
        uint prolog_gid = shrink ? (fn.pc + 2u) : fn.pc;
        if (gid == prolog_gid) {
            count += a64_count_prologue(fn);
        }
        if (shrink && gid < fn.pc + 2u) {
            fn.max_regs |= A64_FN_LEAF_FAST;
        }
    }

    ulong word = mir_code[gid];
    uint op = uint(word & 0xFFUL);
    uint a  = uint((word >> 8) & 0xFFUL);
    uint b  = uint((word >> 16) & 0xFFUL);
    uint c  = uint((word >> 24) & 0xFFUL);
    int imm = as_type<int>(uint(word >> 32));
    bool short_br = (fn.code_len <= A64_SHORT_FN_MAX);

    switch (op) {
        case OP_NOP:
            count += 1u;
            break;
        case OP_LOAD_IMM:
            if (a64_is_fp_reg(fn, a)) {
                count += (imm == 0) ? 1u : (a64_count_load_imm32(imm) + 1u);
            } else {
                count += a64_count_load_imm32(imm) + a64_count_store_vr(fn, a);
            }
            break;
        case OP_LOAD_HI32:
            count += a64_count_load_vr(fn, a) + ((imm == 0) ? 1u : 2u) + a64_count_store_vr(fn, a);
            break;
        case OP_MOV:
            if (a == b) {
                count += 0u;
            } else if (a64_is_fp_reg(fn, a) && a64_is_fp_reg(fn, b)) {
                count += 1u;
            } else if (a64_is_fp_reg(fn, a)) {
                count += a64_count_load_vr(fn, b) + 1u;
            } else if (a64_is_fp_reg(fn, b)) {
                count += 1u + a64_count_store_vr(fn, a);
            } else if (a64_is_hw(fn, a) || a64_is_hw(fn, b)) {
                count += 1u;
            } else {
                count += 2u;
            }
            break;
        case OP_ADD:
        case OP_SUB:
        case OP_MUL:
        case OP_DIV:
        case OP_UDIV:
        case OP_BIT_AND:
        case OP_BIT_OR:
        case OP_BIT_XOR:
        case OP_SHL:
        case OP_SHR:
        case OP_LSHR:
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 1u + a64_count_store_vr(fn, a);
            break;
        case OP_MADD:
        case OP_MSUB: {
            uint d = as_type<uint>(imm) & 0xFFu;
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + a64_count_load_vr(fn, d) + 1u + a64_count_store_vr(fn, a);
            break;
        }
        case OP_SELECT: {
            uint d = as_type<uint>(imm) & 0xFFu;
            if (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b) || a64_is_fp_reg(fn, c)) {
                count += a64_count_load_fp(fn, b) + a64_count_load_fp(fn, c) + a64_count_load_vr(fn, d) + 2u + a64_count_store_fp(fn, a);
            } else {
                count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + a64_count_load_vr(fn, d) + 2u + a64_count_store_vr(fn, a);
            }
            break;
        }
        case OP_CMP_SELECT: {
            uint u = as_type<uint>(imm);
            uint lhs = u & 0xFFu;
            uint rhs = (u >> 8) & 0xFFu;
            uint fl = (u >> 16) & 0xFFu;
            uint cmp_w = ((fl & CMP_FLAG_FLOAT) != 0u)
                ? (a64_count_load_fp(fn, lhs) + a64_count_load_fp(fn, rhs) + 1u)
                : (((fl & CMP_FLAG_IMM8) != 0u)
                    ? (a64_count_load_vr(fn, lhs) + 1u)
                    : (a64_count_load_vr(fn, lhs) + a64_count_load_vr(fn, rhs) + 1u));
            uint sel_w = (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b) || a64_is_fp_reg(fn, c))
                ? (a64_count_load_fp(fn, b) + a64_count_load_fp(fn, c) + 1u + a64_count_store_fp(fn, a))
                : (a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 1u + a64_count_store_vr(fn, a));
            count += cmp_w + sel_w;
            break;
        }
        case OP_MOD:
        case OP_UMOD:
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_NEG:
        case OP_BIT_NOT:
        case OP_SHL_IMM:
        case OP_SHR_IMM:
        case OP_LSHR_IMM:
        case OP_AND_MASK:
        case OP_ROR_IMM:
        case OP_CLZ:
        case OP_BSWAP:
            count += a64_count_load_vr(fn, b) + 1u + a64_count_store_vr(fn, a);
            break;
        case OP_CTZ:
            count += a64_count_load_vr(fn, b) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_POPCNT:
            count += a64_count_load_vr(fn, b) + ((c != 0u) ? 5u : 4u) + a64_count_store_vr(fn, a);
            break;
        case OP_FNEG:
        case OP_FABS:
            if (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b)) {
                count += a64_count_load_fp(fn, b) + 1u + a64_count_store_fp(fn, a);
            } else {
                count += a64_count_load_vr(fn, b) + 1u + a64_count_store_vr(fn, a);
            }
            break;
        case OP_NOT:
        case OP_BOOL_NORM:
            count += a64_count_load_vr(fn, b) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_I64_TO_F64:
        case OP_U64_TO_F64:
            count += a64_count_load_vr(fn, b) + 1u + a64_count_store_fp(fn, a);
            break;
        case OP_F64_TO_I64:
        case OP_F64_TO_U64:
            count += a64_count_load_fp(fn, b) + 1u + a64_count_store_vr(fn, a);
            break;
        case OP_FSQRT:
        case OP_FFLOOR:
        case OP_FCEIL:
        case OP_FROUND:
        case OP_FTRUNC:
            count += a64_count_load_fp(fn, b) + 1u + a64_count_store_fp(fn, a);
            break;
        case OP_FADD:
        case OP_FSUB:
        case OP_FMUL:
        case OP_FDIV:
            count += a64_count_load_fp(fn, b) + a64_count_load_fp(fn, c) + 1u + a64_count_store_fp(fn, a);
            break;
        case OP_FMADD: {
            uint d = as_type<uint>(imm) & 0xFFu;
            count += a64_count_load_fp(fn, b) + a64_count_load_fp(fn, c) + a64_count_load_fp(fn, d) + 1u + a64_count_store_fp(fn, a);
            break;
        }
        case OP_FEQ:
        case OP_FNE:
        case OP_FLT:
        case OP_FLE:
        case OP_FGT:
        case OP_FGE:
            count += a64_count_load_fp(fn, b) + a64_count_load_fp(fn, c) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_EQ:
        case OP_NE:
        case OP_LT:
        case OP_LE:
        case OP_GT:
        case OP_GE:
        case OP_ULT:
        case OP_ULE:
        case OP_UGT:
        case OP_UGE:
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_JMP:
            count += 1u;
            break;
        case OP_JZ:
        case OP_JNZ:
            count += a64_count_load_vr(fn, a) + (short_br ? 1u : 2u);
            break;
        case OP_CMP_JZ: {
            if ((c & CMP_FLAG_FLOAT) != 0u) {
                count += a64_count_load_fp(fn, a) + a64_count_load_fp(fn, b) + 1u + (short_br ? 1u : 2u);
            } else if (a64_is_cmp_jz_cbz(c, b, short_br)) {
                count += a64_count_load_vr(fn, a) + 1u;
            } else {
                uint cmp_w = ((c & CMP_FLAG_IMM8) != 0u) ? 1u : (a64_count_load_vr(fn, b) + 1u);
                count += a64_count_load_vr(fn, a) + cmp_w + (short_br ? 1u : 2u);
            }
            break;
        }
        case OP_BOUNDS_CHK: {
            uint cmp_w;
            if (c != 0u) {
                cmp_w = (imm >= 0 && imm < 4096) ? 1u : (a64_count_load_imm32(imm) + 1u);
            } else {
                cmp_w = a64_count_load_vr(fn, b) + 1u;
            }
            count += a64_count_load_vr(fn, a) + cmp_w + 2u;
            break;
        }
        case OP_CALL: {
            uint reg_args = (c < 8u) ? c : 8u;
            uint stack_args = (c > 8u) ? (c - 8u) : 0u;
            uint stack_bytes = (stack_args > 0u) ? ((stack_args * 8u + 15u) & ~15u) : 0u;
            uint sp_adj = (stack_args > 0u) ? a64_count_adjust_sp(stack_bytes) : 0u;
            uint stack_w = 0u;
            for (uint j = 0u; j < stack_args; j++) {
                stack_w += a64_is_hw(fn, b + 8u + j) ? 1u : 2u;
            }
            uint arg_w = 0u;
            for (uint i = 0u; i < reg_args; i++) {
                uint vr = b + i;
                if (!(a64_is_hw(fn, vr) && a64_hw_reg(fn, vr) == i)) {
                    arg_w++;
                }
            }
            uint ret_w = (a64_is_hw(fn, a) && a64_hw_reg(fn, a) == 0u) ? 0u : 1u;
            count += sp_adj * 2u + stack_w + arg_w + 1u + ret_w;
            break;
        }
        case OP_RET:
        case OP_RET_VOID:
            count += a64_count_epilogue(fn, op, a);
            break;
        case OP_ALLOCA: {
            uint aligned = a64_alloca_aligned(imm);
            if (aligned == 16u) {
                count += 3u + a64_count_store_vr(fn, a);
            } else if (aligned == 32u) {
                count += 4u + a64_count_store_vr(fn, a);
            } else {
                count += 6u + a64_count_adjust_sp(aligned);
            }
            break;
        }
        case OP_LOAD64: {
            uint dst_w = a64_is_fp_reg(fn, a) ? 0u : a64_count_store_vr(fn, a);
            if (a64_is_scaled_uoff64(imm)) {
                count += a64_count_load_vr(fn, b) + 1u + dst_w;
            } else {
                uint rb = a64_is_hw(fn, b) ? a64_hw_reg(fn, b) : 9u;
                count += a64_count_load_vr(fn, b) + a64_count_add_imm32_reg(9u, rb, imm) + 1u + dst_w;
            }
            break;
        }
        case OP_STORE64: {
            uint val_w = a64_is_fp_reg(fn, b) ? 0u : a64_count_load_vr(fn, b);
            if (a64_is_scaled_uoff64(imm)) {
                count += a64_count_load_vr(fn, a) + val_w + 1u;
            } else {
                uint ra = a64_is_hw(fn, a) ? a64_hw_reg(fn, a) : 9u;
                count += a64_count_load_vr(fn, a) + a64_count_add_imm32_reg(9u, ra, imm) + val_w + 1u;
            }
            break;
        }
        case OP_LOAD_IDX64:
        case OP_LOAD_IDX8:
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 1u + a64_count_store_vr(fn, a);
            break;
        case OP_STORE_IDX64:
            count += a64_count_load_vr(fn, a) + a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 1u;
            break;
        case OP_STORE_IDX8:
            count += a64_count_load_vr(fn, a) + a64_count_load_vr(fn, b)
                   + ((imm != 0) ? 0u : a64_count_load_vr(fn, c)) + 1u;
            break;
        case OP_ADD_IMM:
            if (a == b && imm == 0) {
                count += 0u;
            } else {
                uint rb = a64_is_hw(fn, b) ? a64_hw_reg(fn, b) : 9u;
                uint ra = a64_dst_vr(fn, a, 9u);
                count += a64_count_load_vr(fn, b) + a64_count_add_imm32_reg(ra, rb, imm) + a64_count_store_vr(fn, a);
            }
            break;
        case OP_EXTERN_CALL:
            if (imm < 0 || uint(imm) >= A64_RT_NUM_BUILTINS) {
                count += 1u;
            } else {
                uint reg_args = (c < 8u) ? c : 8u;
                uint arg_w = 0u;
                for (uint i = 0u; i < reg_args; i++) {
                    uint vr = b + i;
                    if (!(a64_is_hw(fn, vr) && a64_hw_reg(fn, vr) == i)) {
                        arg_w++;
                    }
                }
                uint ret_w = (a64_is_hw(fn, a) && a64_hw_reg(fn, a) == 0u) ? 0u : 1u;
                count += arg_w + 1u + ret_w;
            }
            break;
        case OP_LOAD8:
            if (a64_is_uoff8(imm)) {
                count += a64_count_load_vr(fn, b) + 1u + a64_count_store_vr(fn, a);
            } else {
                uint rb = a64_is_hw(fn, b) ? a64_hw_reg(fn, b) : 9u;
                count += a64_count_load_vr(fn, b) + a64_count_add_imm32_reg(9u, rb, imm) + 1u + a64_count_store_vr(fn, a);
            }
            break;
        case OP_STORE8:
            if (a64_is_uoff8(imm)) {
                count += a64_count_load_vr(fn, a) + a64_count_load_vr(fn, b) + 1u;
            } else {
                uint ra = a64_is_hw(fn, a) ? a64_hw_reg(fn, a) : 9u;
                count += a64_count_load_vr(fn, a) + a64_count_add_imm32_reg(9u, ra, imm) + a64_count_load_vr(fn, b) + 1u;
            }
            break;
        case OP_RODATA_ADDR:
            count += 4u + a64_count_store_vr(fn, a);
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
    Arm64FnMeta fn = Arm64FnMeta{0u, 0xFFFFFFFFu, 0u, 256u};
    uint fid = a64_find_fn(fn_metas, num_fns, gid);
    uint fn_pc = 0xFFFFFFFFu;
    uint fn_prolog_len = 0u;

    if (fid != 0xFFFFFFFFu) {
        fn = fn_metas[fid];
        bool shrink = (fn.max_regs & A64_FN_SHRINK_WRAP) != 0u;
        fn_pc = shrink ? 0xFFFFFFFFu : fn.pc;
        fn_prolog_len = a64_count_prologue(fn);
        uint prolog_gid = shrink ? (fn.pc + 2u) : fn.pc;
        if (gid == prolog_gid) {
            pos = a64_emit_prologue(arm64_words, pos, fn);
        }
        if (shrink && gid < fn.pc + 2u) {
            fn.max_regs |= A64_FN_LEAF_FAST;
        }
    }

    ulong word = mir_code[gid];
    uint op = uint(word & 0xFFUL);
    uint a  = uint((word >> 8) & 0xFFUL);
    uint b  = uint((word >> 16) & 0xFFUL);
    uint c  = uint((word >> 24) & 0xFFUL);
    int imm = as_type<int>(uint(word >> 32));
    bool short_br = (fn.code_len <= A64_SHORT_FN_MAX);

    switch (op) {
        case OP_NOP:
            arm64_words[pos++] = a64_nop();
            break;

        case OP_LOAD_IMM: {
            if (a64_is_fp_reg(fn, a)) {
                uint da = a64_fp_hw_reg(a);
                if (imm == 0) {
                    arm64_words[pos++] = a64_fmov_d_x(da, 31u);
                } else {
                    pos = a64_emit_load_imm32(arm64_words, pos, 9u, imm);
                    arm64_words[pos++] = a64_fmov_d_x(da, 9u);
                }
            } else {
                uint ra = a64_dst_vr(fn, a, 9u);
                pos = a64_emit_load_imm32(arm64_words, pos, ra, imm);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;
        }

        case OP_LOAD_HI32: {
            uint hi = as_type<uint>(imm);
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
            if (hi == 0u) {
                arm64_words[pos++] = a64_mov_w(ra, ra);
            } else {
                arm64_words[pos++] = a64_movk(ra, hi & 0xFFFFu, 2u);
                arm64_words[pos++] = a64_movk(ra, hi >> 16, 3u);
            }
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_MOV:
            if (a == b) {
                // no-op
            } else if (a64_is_fp_reg(fn, a) && a64_is_fp_reg(fn, b)) {
                arm64_words[pos++] = a64_fmov_d_d(a64_fp_hw_reg(a), a64_fp_hw_reg(b));
            } else if (a64_is_fp_reg(fn, a)) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                arm64_words[pos++] = a64_fmov_d_x(a64_fp_hw_reg(a), rb);
            } else if (a64_is_fp_reg(fn, b)) {
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_fmov_x_d(ra, a64_fp_hw_reg(b));
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            } else if (a64_is_hw(fn, a) && a64_is_hw(fn, b)) {
                arm64_words[pos++] = a64_mov_reg(a64_hw_reg(fn, a), a64_hw_reg(fn, b));
            } else if (a64_is_hw(fn, a)) {
                arm64_words[pos++] = a64_ldr_uoff(a64_hw_reg(fn, a), 19u, b - a64_fn_spill_base(fn));
            } else if (a64_is_hw(fn, b)) {
                arm64_words[pos++] = a64_str_uoff(a64_hw_reg(fn, b), 19u, a - a64_fn_spill_base(fn));
            } else {
                uint sb = a64_fn_spill_base(fn);
                arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b - sb);
                arm64_words[pos++] = a64_str_uoff(9u, 19u, a - sb);
            }
            break;

        case OP_ADD:
        case OP_SUB:
        case OP_MUL:
        case OP_DIV:
        case OP_UDIV:
        case OP_BIT_AND:
        case OP_BIT_OR:
        case OP_BIT_XOR:
        case OP_SHL:
        case OP_SHR:
        case OP_LSHR: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            uint insn = 0u;
            if (op == OP_ADD)          insn = a64_add_reg(ra, rb, rc);
            else if (op == OP_SUB)     insn = a64_sub_reg(ra, rb, rc);
            else if (op == OP_MUL)     insn = a64_mul(ra, rb, rc);
            else if (op == OP_DIV)     insn = a64_sdiv(ra, rb, rc);
            else if (op == OP_UDIV)    insn = a64_udiv(ra, rb, rc);
            else if (op == OP_BIT_AND) insn = a64_and_reg(ra, rb, rc);
            else if (op == OP_BIT_OR)  insn = a64_orr_reg(ra, rb, rc);
            else if (op == OP_BIT_XOR) insn = a64_eor_reg(ra, rb, rc);
            else if (op == OP_SHL)     insn = a64_lslv(ra, rb, rc);
            else if (op == OP_SHR)     insn = a64_asrv(ra, rb, rc);
            else                       insn = a64_lsrv(ra, rb, rc);
            arm64_words[pos++] = insn;
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_MADD:
        case OP_MSUB: {
            uint d = as_type<uint>(imm) & 0xFFu;
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint rd = a64_emit_load_vr(arm64_words, pos, fn, d, 11u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = (op == OP_MADD) ? a64_madd(ra, rb, rc, rd) : a64_msub(ra, rb, rc, rd);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_SELECT: {
            uint d = as_type<uint>(imm) & 0xFFu;
            if (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b) || a64_is_fp_reg(fn, c)) {
                uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
                uint dc = a64_emit_load_fp(arm64_words, pos, fn, c, 1u, 10u);
                uint rd = a64_emit_load_vr(arm64_words, pos, fn, d, 11u);
                uint da = a64_dst_fp(fn, a, 0u);
                arm64_words[pos++] = a64_cmp_imm(rd, 0u);
                arm64_words[pos++] = a64_fcsel(da, db, dc, A64_COND_NE);
                a64_emit_store_fp(arm64_words, pos, fn, a, da);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
                uint rd = a64_emit_load_vr(arm64_words, pos, fn, d, 11u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_cmp_imm(rd, 0u);
                arm64_words[pos++] = a64_csel(ra, rb, rc, A64_COND_NE);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;
        }

        case OP_CMP_SELECT: {
            uint u = as_type<uint>(imm);
            uint lhs = u & 0xFFu;
            uint rhs = (u >> 8) & 0xFFu;
            uint fl = (u >> 16) & 0xFFu;
            uint cond = 0u;
            if ((fl & CMP_FLAG_FLOAT) != 0u) {
                uint dl = a64_emit_load_fp(arm64_words, pos, fn, lhs, 0u, 9u);
                uint dr = a64_emit_load_fp(arm64_words, pos, fn, rhs, 1u, 10u);
                arm64_words[pos++] = a64_fcmp(dl, dr);
                cond = a64_cmp_float_jump_cond(fl | CMP_FLAG_JNZ);
            } else {
                uint rl = a64_emit_load_vr(arm64_words, pos, fn, lhs, 9u);
                if ((fl & CMP_FLAG_IMM8) != 0u) {
                    arm64_words[pos++] = ((fl & CMP_FLAG_IMM_SH12) != 0u)
                        ? a64_cmp_imm_sh12(rl, rhs)
                        : a64_cmp_imm(rl, rhs);
                } else {
                    uint rr = a64_emit_load_vr(arm64_words, pos, fn, rhs, 10u);
                    arm64_words[pos++] = a64_cmp_reg(rl, rr);
                }
                cond = a64_cmp_cond_to_a64(fl);
            }
            if (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b) || a64_is_fp_reg(fn, c)) {
                uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
                uint dc = a64_emit_load_fp(arm64_words, pos, fn, c, 1u, 10u);
                uint da = a64_dst_fp(fn, a, 0u);
                arm64_words[pos++] = a64_fcsel(da, db, dc, cond);
                a64_emit_store_fp(arm64_words, pos, fn, a, da);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_csel(ra, rb, rc, cond);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;
        }

        case OP_MOD:
        case OP_UMOD: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = (op == OP_MOD) ? a64_sdiv(11u, rb, rc) : a64_udiv(11u, rb, rc);
            arm64_words[pos++] = a64_msub(ra, 11u, rc, rb);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_FADD:
        case OP_FSUB:
        case OP_FMUL:
        case OP_FDIV: {
            uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
            uint dc = a64_emit_load_fp(arm64_words, pos, fn, c, 1u, 10u);
            uint da = a64_dst_fp(fn, a, 0u);
            uint finsn = 0u;
            if (op == OP_FADD)      finsn = a64_fadd(da, db, dc);
            else if (op == OP_FSUB) finsn = a64_fsub(da, db, dc);
            else if (op == OP_FMUL) finsn = a64_fmul(da, db, dc);
            else                    finsn = a64_fdiv(da, db, dc);
            arm64_words[pos++] = finsn;
            a64_emit_store_fp(arm64_words, pos, fn, a, da);
            break;
        }

        case OP_FMADD: {
            uint d = as_type<uint>(imm) & 0xFFu;
            uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
            uint dc = a64_emit_load_fp(arm64_words, pos, fn, c, 1u, 10u);
            uint dd = a64_emit_load_fp(arm64_words, pos, fn, d, 30u, 11u);
            uint da = a64_dst_fp(fn, a, 0u);
            arm64_words[pos++] = a64_fmadd(da, db, dc, dd);
            a64_emit_store_fp(arm64_words, pos, fn, a, da);
            break;
        }

        case OP_FNEG:
        case OP_FABS: {
            if (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b)) {
                uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
                uint da = a64_dst_fp(fn, a, 0u);
                arm64_words[pos++] = (op == OP_FNEG) ? a64_fneg(da, db) : a64_fabs(da, db);
                a64_emit_store_fp(arm64_words, pos, fn, a, da);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = (op == OP_FNEG) ? a64_eor_imm_signbit(ra, rb) : a64_and_imm_clear_signbit(ra, rb);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;
        }

        case OP_FSQRT:
        case OP_FFLOOR:
        case OP_FCEIL:
        case OP_FROUND:
        case OP_FTRUNC: {
            uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
            uint da = a64_dst_fp(fn, a, 0u);
            uint finsn = a64_fsqrt(da, db);
            if (op == OP_FFLOOR)      finsn = a64_frintm(da, db);
            else if (op == OP_FCEIL)  finsn = a64_frintp(da, db);
            else if (op == OP_FROUND) finsn = a64_frinta(da, db);
            else if (op == OP_FTRUNC) finsn = a64_frintz(da, db);
            arm64_words[pos++] = finsn;
            a64_emit_store_fp(arm64_words, pos, fn, a, da);
            break;
        }

        case OP_I64_TO_F64:
        case OP_U64_TO_F64: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint da = a64_dst_fp(fn, a, 0u);
            arm64_words[pos++] = (op == OP_I64_TO_F64) ? a64_scvtf(da, rb) : a64_ucvtf(da, rb);
            a64_emit_store_fp(arm64_words, pos, fn, a, da);
            break;
        }

        case OP_F64_TO_I64:
        case OP_F64_TO_U64: {
            uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = (op == OP_F64_TO_I64) ? a64_fcvtzs(ra, db) : a64_fcvtzu(ra, db);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_FEQ:
        case OP_FNE:
        case OP_FLT:
        case OP_FLE:
        case OP_FGT:
        case OP_FGE: {
            uint cond = A64_COND_EQ;
            if (op == OP_FNE)      cond = A64_COND_NE;
            else if (op == OP_FLT) cond = A64_COND_MI; // N==1 (false for NaN!)
            else if (op == OP_FLE) cond = A64_COND_LS; // C==0||Z==1 (false for NaN!)
            else if (op == OP_FGT) cond = A64_COND_GT; // Z==0&&N==V (false for NaN!)
            else if (op == OP_FGE) cond = A64_COND_GE; // N==V (false for NaN!)
            uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
            uint dc = a64_emit_load_fp(arm64_words, pos, fn, c, 1u, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_fcmp(db, dc);
            arm64_words[pos++] = a64_cset(ra, cond);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_NEG: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_neg_reg(ra, rb);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_BIT_NOT: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_mvn_reg(ra, rb);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_NOT:
        case OP_BOOL_NORM: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_cmp_imm(rb, 0u);
            arm64_words[pos++] = a64_cset(ra, (op == OP_NOT) ? A64_COND_EQ : A64_COND_NE);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_EQ:
        case OP_NE:
        case OP_LT:
        case OP_LE:
        case OP_GT:
        case OP_GE:
        case OP_ULT:
        case OP_ULE:
        case OP_UGT:
        case OP_UGE: {
            uint cond = A64_COND_EQ;
            if (op == OP_NE)       cond = A64_COND_NE;
            else if (op == OP_LT)  cond = A64_COND_LT;
            else if (op == OP_LE)  cond = A64_COND_LE;
            else if (op == OP_GT)  cond = A64_COND_GT;
            else if (op == OP_GE)  cond = A64_COND_GE;
            else if (op == OP_ULT) cond = A64_COND_LO;
            else if (op == OP_ULE) cond = A64_COND_LS;
            else if (op == OP_UGT) cond = A64_COND_HI;
            else if (op == OP_UGE) cond = A64_COND_HS;
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_cmp_reg(rb, rc);
            arm64_words[pos++] = a64_cset(ra, cond);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_JMP: {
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

        case OP_JZ:
        case OP_JNZ: {
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
            int target_mir_s = int(gid) + imm;
            uint target_word = pos;
            if (target_mir_s >= 0 && uint(target_mir_s) < total_insns) {
                uint target_mir = uint(target_mir_s);
                target_word = arm64_offsets[target_mir];
                if (target_mir == fn_pc) {
                    target_word += fn_prolog_len;
                }
            }
            if (short_br) {
                int rel = int(target_word) - int(pos);
                arm64_words[pos++] = (op == OP_JZ) ? a64_cbz(ra, rel) : a64_cbnz(ra, rel);
            } else {
                arm64_words[pos++] = (op == OP_JZ) ? a64_cbnz(ra, 2) : a64_cbz(ra, 2);
                int rel = int(target_word) - int(pos);
                arm64_words[pos++] = a64_b(rel);
            }
            break;
        }

        case OP_CMP_JZ: {
            int target_mir_s = int(gid) + imm;
            uint target_word = pos;
            if (target_mir_s >= 0 && uint(target_mir_s) < total_insns) {
                uint target_mir = uint(target_mir_s);
                target_word = arm64_offsets[target_mir];
                if (target_mir == fn_pc) {
                    target_word += fn_prolog_len;
                }
            }
            if ((c & CMP_FLAG_FLOAT) != 0u) {
                uint da = a64_emit_load_fp(arm64_words, pos, fn, a, 0u, 9u);
                uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 1u, 10u);
                arm64_words[pos++] = a64_fcmp(da, db);
                uint jcond = a64_cmp_float_jump_cond(c);
                if (short_br) {
                    int rel = int(target_word) - int(pos);
                    arm64_words[pos++] = a64_b_cond(jcond, rel);
                } else {
                    arm64_words[pos++] = a64_b_cond(jcond ^ 1u, 2);
                    int rel = int(target_word) - int(pos);
                    arm64_words[pos++] = a64_b(rel);
                }
            } else {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                if (a64_is_cmp_jz_cbz(c, b, short_br)) {
                    int rel = int(target_word) - int(pos);
                    bool jump_if_zero = (((c & 7u) == CMP_COND_NE) != ((c & CMP_FLAG_JNZ) != 0u));
                    arm64_words[pos++] = jump_if_zero ? a64_cbz(ra, rel) : a64_cbnz(ra, rel);
                } else {
                    if ((c & CMP_FLAG_IMM8) != 0u) {
                        arm64_words[pos++] = ((c & CMP_FLAG_IMM_SH12) != 0u)
                            ? a64_cmp_imm_sh12(ra, b)
                            : a64_cmp_imm(ra, b);
                    } else {
                        uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                        arm64_words[pos++] = a64_cmp_reg(ra, rb);
                    }
                    uint true_cond = a64_cmp_cond_to_a64(c);
                    uint jcond = ((c & CMP_FLAG_JNZ) != 0u) ? true_cond : (true_cond ^ 1u);
                    if (short_br) {
                        int rel = int(target_word) - int(pos);
                        arm64_words[pos++] = a64_b_cond(jcond, rel);
                    } else {
                        arm64_words[pos++] = a64_b_cond(jcond ^ 1u, 2);
                        int rel = int(target_word) - int(pos);
                        arm64_words[pos++] = a64_b(rel);
                    }
                }
            }
            break;
        }

        case OP_BOUNDS_CHK: {
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
            if (c != 0u) {
                if (imm >= 0 && imm < 4096) {
                    arm64_words[pos++] = a64_cmp_imm(ra, uint(imm));
                } else {
                    pos = a64_emit_load_imm32(arm64_words, pos, 10u, imm);
                    arm64_words[pos++] = a64_cmp_reg(ra, 10u);
                }
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_cmp_reg(ra, rb);
            }
            arm64_words[pos++] = a64_b_cond(A64_COND_LO, 2); // unsigned < -> OK, skip BRK
            arm64_words[pos++] = a64_brk(uint(TRAP_BOUNDS));
            break;
        }

        case OP_CALL: {
            uint reg_args = (c < 8u) ? c : 8u;
            uint stack_args = (c > 8u) ? (c - 8u) : 0u;
            uint stack_bytes = (stack_args > 0u) ? ((stack_args * 8u + 15u) & ~15u) : 0u;
            uint sb = a64_fn_spill_base(fn);
            if (stack_args > 0u) {
                pos = a64_emit_sub_sp(arm64_words, pos, stack_bytes, 9u);
                for (uint j = 0u; j < stack_args; j++) {
                    uint vr = b + 8u + j;
                    if (a64_is_hw(fn, vr)) {
                        arm64_words[pos++] = a64_str_uoff(a64_hw_reg(fn, vr), 31u, j);
                    } else {
                        arm64_words[pos++] = a64_ldr_uoff(9u, 19u, vr - sb);
                        arm64_words[pos++] = a64_str_uoff(9u, 31u, j);
                    }
                }
            }
            for (uint i = 0u; i < reg_args; i++) {
                uint vr = b + i;
                if (a64_is_hw(fn, vr)) {
                    uint src = a64_hw_reg(fn, vr);
                    if (src != i) {
                        arm64_words[pos++] = a64_mov_reg(i, src);
                    }
                } else {
                    arm64_words[pos++] = a64_ldr_uoff(i, 19u, vr - sb);
                }
            }
            uint target_mir = as_type<uint>(imm);
            uint target_word = (target_mir < total_insns) ? arm64_offsets[target_mir] : pos;
            int rel = int(target_word) - int(pos);
            arm64_words[pos++] = a64_bl(rel);
            if (stack_args > 0u) {
                pos = a64_emit_add_sp(arm64_words, pos, stack_bytes, 9u);
            }
            if (a64_is_hw(fn, a)) {
                uint dst = a64_hw_reg(fn, a);
                if (dst != 0u) {
                    arm64_words[pos++] = a64_mov_reg(dst, 0u);
                }
            } else {
                arm64_words[pos++] = a64_str_uoff(0u, 19u, a - sb);
            }
            break;
        }

        case OP_RET:
        case OP_RET_VOID:
            pos = a64_emit_epilogue(arm64_words, pos, fn, op, a);
            break;

        case OP_ALLOCA: {
            uint aligned = a64_alloca_aligned(imm);
            if (aligned == 16u || aligned == 32u) {
                arm64_words[pos++] = a64_sub_imm(31u, 31u, aligned, 0u);
                arm64_words[pos++] = a64_stp_off(31u, 31u, 31u, 0);
                if (aligned == 32u) {
                    arm64_words[pos++] = a64_stp_off(31u, 31u, 31u, 2);
                }
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_mov_sp(ra, 31u);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            } else {
                arm64_words[pos++] = a64_mov_sp(11u, 31u);           // x11 = old sp (end of zero loop)
                pos = a64_emit_sub_sp(arm64_words, pos, aligned, 10u);
                if (a64_is_hw(fn, a)) {
                    uint ra = a64_hw_reg(fn, a);
                    arm64_words[pos++] = a64_mov_sp(ra, 31u);        // hw(a) = new sp (base ptr)
                    arm64_words[pos++] = a64_mov_reg(9u, ra);        // x9 = zeroing cursor
                } else {
                    arm64_words[pos++] = a64_mov_sp(9u, 31u);        // x9 = new sp (base ptr)
                    arm64_words[pos++] = a64_str_uoff(9u, 19u, a - a64_fn_spill_base(fn));
                }
                arm64_words[pos++] = a64_stp_post(31u, 31u, 9u, 2);  // STP xzr, xzr, [x9], #16
                arm64_words[pos++] = a64_cmp_reg(9u, 11u);           // CMP x9, x11
                arm64_words[pos++] = a64_b_cond(A64_COND_LO, -2);    // B.LO -2
            }
            break;
        }

        case OP_LOAD64:
            if (a64_is_fp_reg(fn, a)) {
                uint da = a64_fp_hw_reg(a);
                if (a64_is_scaled_uoff64(imm)) {
                    uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                    arm64_words[pos++] = a64_ldr_d_uoff(da, rb, uint(imm) >> 3);
                } else {
                    uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                    pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, rb, 10u, imm);
                    arm64_words[pos++] = a64_ldr_d_uoff(da, 9u, 0u);
                }
            } else if (a64_is_scaled_uoff64(imm)) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldr_uoff(ra, rb, uint(imm) >> 3);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, rb, 10u, imm);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldr_uoff(ra, 9u, 0u);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;

        case OP_STORE64:
            if (a64_is_fp_reg(fn, b)) {
                uint db = a64_fp_hw_reg(b);
                if (a64_is_scaled_uoff64(imm)) {
                    uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                    arm64_words[pos++] = a64_str_d_uoff(db, ra, uint(imm) >> 3);
                } else {
                    uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                    pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, ra, 10u, imm);
                    arm64_words[pos++] = a64_str_d_uoff(db, 9u, 0u);
                }
            } else if (a64_is_scaled_uoff64(imm)) {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_str_uoff(rb, ra, uint(imm) >> 3);
            } else {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, ra, 10u, imm);
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_str_uoff(rb, 9u, 0u);
            }
            break;

        case OP_LOAD_IDX64: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_ldr_reg_lsl3(ra, rb, rc);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_STORE_IDX64: {
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 11u);
            arm64_words[pos++] = a64_str_reg_lsl3(rc, ra, rb);
            break;
        }

        case OP_SHL_IMM:
        case OP_SHR_IMM:
        case OP_LSHR_IMM:
        case OP_AND_MASK:
        case OP_ROR_IMM:
        case OP_CLZ:
        case OP_BSWAP: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            uint uimm = as_type<uint>(imm);
            uint insn = 0u;
            if (op == OP_SHL_IMM)       insn = a64_lsl_imm(ra, rb, uimm & 63u);
            else if (op == OP_SHR_IMM)  insn = a64_asr_imm(ra, rb, uimm & 63u);
            else if (op == OP_LSHR_IMM) insn = a64_lsr_imm(ra, rb, uimm & 63u);
            else if (op == OP_AND_MASK) {
                uint k = (uimm < 1u) ? 1u : ((uimm > 63u) ? 63u : uimm);
                insn = (k == 32u) ? a64_mov_w(ra, rb) : a64_and_mask_imm(ra, rb, k);
            } else if (op == OP_CLZ) {
                insn = (c != 0u) ? a64_clz_w(ra, rb) : a64_clz_x(ra, rb);
            } else if (op == OP_BSWAP) {
                insn = (c != 0u) ? a64_rev_w(ra, rb) : a64_rev_x(ra, rb);
            } else {
                insn = (c != 0u) ? a64_ror32_imm(ra, rb, uimm & 31u) : a64_ror64_imm(ra, rb, uimm & 63u);
            }
            arm64_words[pos++] = insn;
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_CTZ: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = (c != 0u) ? a64_rbit_w(ra, rb) : a64_rbit_x(ra, rb);
            arm64_words[pos++] = (c != 0u) ? a64_clz_w(ra, ra) : a64_clz_x(ra, ra);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_POPCNT: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            if (c != 0u) {
                arm64_words[pos++] = a64_mov_w(9u, rb);
                arm64_words[pos++] = a64_fmov_d_x(0u, 9u);
            } else {
                arm64_words[pos++] = a64_fmov_d_x(0u, rb);
            }
            arm64_words[pos++] = a64_cnt_8b(0u, 0u);
            arm64_words[pos++] = a64_addv_8b(0u, 0u);
            arm64_words[pos++] = a64_umov_b0(ra, 0u);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_LOAD_IDX8: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_ldrb_reg(ra, rb, rc);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_STORE_IDX8: {
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
            uint rc = (imm != 0) ? 31u : a64_emit_load_vr(arm64_words, pos, fn, c, 11u);
            arm64_words[pos++] = a64_strb_reg(rc, ra, rb);
            break;
        }

        case OP_ADD_IMM:
            if (!(a == b && imm == 0)) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint ra = a64_dst_vr(fn, a, 9u);
                pos = a64_emit_add_imm32_reg(arm64_words, pos, ra, rb, 10u, imm);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;

        case OP_EXTERN_CALL:
            if (imm < 0 || uint(imm) >= A64_RT_NUM_BUILTINS) {
                arm64_words[pos++] = a64_brk(0xFFFEu);
            } else {
                uint reg_args = (c < 8u) ? c : 8u;
                uint sb = a64_fn_spill_base(fn);
                for (uint i = 0u; i < reg_args; i++) {
                    uint vr = b + i;
                    if (a64_is_hw(fn, vr)) {
                        uint src = a64_hw_reg(fn, vr);
                        if (src != i) {
                            arm64_words[pos++] = a64_mov_reg(i, src);
                        }
                    } else {
                        arm64_words[pos++] = a64_ldr_uoff(i, 19u, vr - sb);
                    }
                }
                uint stub_word = a64_rt_table_word(total_arm64_words) + uint(imm) * A64_RT_STUB_WORDS;
                int rel = int(stub_word) - int(pos);
                arm64_words[pos++] = a64_bl(rel);
                if (a64_is_hw(fn, a)) {
                    uint dst = a64_hw_reg(fn, a);
                    if (dst != 0u) {
                        arm64_words[pos++] = a64_mov_reg(dst, 0u);
                    }
                } else {
                    arm64_words[pos++] = a64_str_uoff(0u, 19u, a - sb);
                }
            }
            break;

        case OP_LOAD8:
            if (a64_is_uoff8(imm)) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldrb_uoff(ra, rb, uint(imm));
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, rb, 10u, imm);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldrb_uoff(ra, 9u, 0u);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;

        case OP_STORE8:
            if (a64_is_uoff8(imm)) {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_strb_uoff(rb, ra, uint(imm));
            } else {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, ra, 10u, imm);
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_strb_uoff(rb, 9u, 0u);
            }
            break;

        case OP_RODATA_ADDR: {
            uint rodata_w = a64_rodata_word(total_arm64_words);
            uint delta_u = ((rodata_w - pos) * 4u) + as_type<uint>(imm);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_adr(9u, 0);
            arm64_words[pos++] = a64_movz(10u, delta_u & 0xFFFFu, 0u);
            arm64_words[pos++] = a64_movk(10u, delta_u >> 16, 1u);
            arm64_words[pos++] = a64_add_sxtw(ra, 9u, 10u);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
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
