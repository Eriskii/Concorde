//! Serialization of the stencil table into the flat `u32` blob the GPU reads.

use super::{N_OPCODES, Table};
use crate::opcodes::*;

/// Header word indices of the blob.
pub const H_MAGIC: usize = 0;
pub const H_N: usize = 1;
pub const H_LUT: usize = 2;
pub const H_INFO: usize = 3;
pub const H_WORDS: usize = 4;
pub const H_HOLES: usize = 5;
pub const H_RULES: usize = 6;
pub const H_TOTAL: usize = 7;
pub const HEADER_WORDS: usize = 8;

pub struct Meta {
    pub n_stencils: usize,
    pub total_words: usize,
    pub n_words: usize,
    pub n_holes: usize,
}

/// Whether ARM64 instruction `w` writes `w0` with bits `8..63` provably `0` (`ldrb w0` or `cset w0`).
fn writes_w0_byte_clean(w: u32) -> bool {
    (w & 0xFFC0_001F) == 0x3940_0000 || (w & 0xFFE0_0C1F) == 0x3860_0800 || (w & 0xFFFF_0FFF) == 0x1A9F_07E0
}

/// Whether ARM64 instruction `w` writes `w0` with bits `16..63` provably `0` (`ldrb`/`ldrh`/`rev16 w0` or `cset w0`).
fn writes_w0_half_clean(w: u32) -> bool {
    (w & 0xFFC0_001F) == 0x7940_0000
        || (w & 0xFFE0_0C1F) == 0x7860_0800
        || (w & 0xFFFF_FC1F) == 0x5AC0_0400
        || writes_w0_byte_clean(w)
}

/// Whether ARM64 instruction `w` writes 32-bit `w0` (zero-extending bits 32..63 of `x0`).
fn writes_w0_zero_ext(w: u32) -> bool {
    if (w & 31) != 0 {
        return false;
    }
    // 32-bit unsigned-offset or register-offset loads: ldrb/ldrh/ldr w0, [rn, #imm | rm{, lsl #s}].
    let ldst = w & 0xFFC0_0000;
    if matches!(ldst, 0x3940_0000 | 0x7940_0000 | 0xB940_0000) {
        return true;
    }
    if matches!(w & 0xFFE0_0C1F, 0x3860_0800 | 0x7860_0800 | 0xB860_0800) {
        return true;
    }
    // 32-bit integer data-processing immediate (100x) or register (x101) with sf=0, rd=0.
    let op0 = (w >> 25) & 0xF;
    (w >> 31) == 0 && matches!(op0, 0b1000 | 0b1001 | 0b0101 | 0b1101)
}

/// Whether ARM64 instruction `w` is a pure GPR immediate or register data-processing instruction reading `Rn == 0`
/// (bits `[9:5] == 0`) with `r0` not also read via `Rm`/`Rd`/`Ra`, so `(w | (ra << 5))` directly substitutes `ra`.
fn reads_rn0_only(w: u32) -> bool {
    if ((w >> 5) & 31) != 0 {
        return false;
    }
    // Immediate DP: add/adds/sub/subs/cmp/cmn imm, logical imm, sbfm/ubfm (excluding bfm which reads Rd).
    let imm_op = w & 0x1F80_0000;
    if imm_op == 0x1100_0000
        || imm_op == 0x1200_0000
        || (imm_op == 0x1300_0000 && (w & 0x6000_0000) != 0x2000_0000)
    {
        return true;
    }
    // 1-source DP (`clz`/`rbit`/`rev16`/`rev`): reads `Rn == 0` only, no `Rm`.
    if (w & 0x7FFF_E000) == 0x5AC0_0000 {
        return true;
    }
    // Register DP: logical shifted reg, add/sub shifted reg, 2-src DP (div/shifts/rorv), `mul`, `umulh`/`smulh`.
    let is_reg_dp = (w & 0x1F00_0000) == 0x0A00_0000
        || (w & 0x1F20_0000) == 0x0B00_0000
        || (w & 0x5FE0_0000) == 0x1AC0_0000
        || (w & 0x7FE0_FC00) == 0x1B00_7C00
        || (w & 0xFF60_FC00) == 0x9B40_7C00;
    is_reg_dp && ((w >> 16) & 31) != 0
}

/// Whether ARM64 instruction `w` is a unary `neg`/`mvn` (`sub`/`orn r0, zr, r0`) reading `r0` solely via `Rm == 0`
/// with `Rn == 31 (zr)`, so `(w | (ra << 16))` directly substitutes `ra`.
fn reads_rm0_only(w: u32) -> bool {
    ((w >> 5) & 31) == 31
        && ((w >> 16) & 31) == 0
        && ((w & 0x1F20_0000) == 0x0B00_0000 || (w & 0x1F00_0000) == 0x0A00_0000)
}

/// Whether ARM64 instruction `w` is a pure GPR register data-processing instruction reading `Rm == 1`
/// (bits `[20:16] == 1`) with `r1` not also read via `Rn`/`Ra`, so replacing `[20:16]` with `rb` directly substitutes `rb`.
fn reads_rm1_only(w: u32) -> bool {
    if ((w >> 16) & 31) != 1 || ((w >> 5) & 31) == 1 {
        return false;
    }
    (w & 0x1F00_0000) == 0x0A00_0000
        || (w & 0x1F20_0000) == 0x0B00_0000
        || (w & 0x5FE0_0000) == 0x1AC0_0000
        || (w & 0x7FE0_FC00) == 0x1B00_7C00
        || (w & 0xFF60_FC00) == 0x9B40_7C00
}

/// Whether words after `sw[op_wi]` never read `r1` and (unless `sw[op_wi]` overwrites `r0`) never read `r0`.
fn tail_safe_for_reg_patch(s: &super::Stencil, op_wi: usize) -> bool {
    let nw = s.words.len();
    if nw <= op_wi + 1 {
        return false;
    }
    let w = s.words[op_wi];
    let rd = w & 31;
    // Shape 1: `<op> r0, ...; str{b,h,} r0, [sp, #d]` (any 1..=8 B GPR scalar store, including I8/I16 ALU).
    if nw == op_wi + 2
        && rd == 0
        && matches!(s.words[op_wi + 1], 0x3900_03E0 | 0x7900_03E0 | 0xB900_03E0 | 0xF900_03E0)
    {
        return true;
    }
    // Shape 2: `cmp ...; cset w0, cond; strb w0, [sp, #d]` (`OP_ICMP_*`).
    if nw == op_wi + 3
        && rd == 31
        && (s.words[op_wi + 1] & 0xFFFF_0FFF) == 0x1A9F_07E0
        && s.words[op_wi + 2] == 0x3900_03E0
    {
        return true;
    }
    // Shape 3: `cmp ...; <branches only>` (`OP_JMP_*`).
    if rd == 31 && s.words[op_wi + 1..].iter().all(|&x| is_branch_word(x)) {
        return true;
    }
    // Shape 4: `adds/subs r0, r0, r1; cset w3, cond; str r0, [sp, #d]; strb w3, [sp, #d+sz]` (`OP_ADDOVF_*`/`OP_SUBOVF_*`).
    nw == op_wi + 4
        && rd == 0
        && (s.words[op_wi + 1] & 0xFFFF_0FFF) == 0x1A9F_07E3
        && matches!(s.words[op_wi + 2], 0xB900_03E0 | 0xF900_03E0)
        && s.words[op_wi + 3] == 0x3900_03E3
}

/// Whether ARM64 instruction `w` writes its scalar result purely to `Rd`/`Rt = r0` (bits `[4:0] == 0`) with
/// bits `[4:0]` unused as an input register, so `w | rd` redirects its output directly into cache register `rd`.
fn writes_r0_patchable(w: u32) -> bool {
    if (w & 31) != 0 {
        return false;
    }
    // Unsigned-offset integer loads: ldrb/ldrh/ldr w/x/ldrsb/ldrsh/ldrsw r0, [rn, #imm].
    if (w & 0x3B00_0000) == 0x3900_0000 && ((w >> 22) & 3) != 0 {
        return true;
    }
    // Register-offset integer loads: ldrb/ldrh/ldr w/x r0, [rn, rm{, lsl #s}].
    if matches!(w & 0xFFE0_0C1F, 0x3860_0800 | 0x7860_0800 | 0xB860_0800 | 0xF860_0800) {
        return true;
    }
    // Integer Data Processing — Immediate (`100x`), excluding `movk` and `bfm` (which read Rd).
    let op0 = (w >> 25) & 0xF;
    if matches!(op0, 0b1000 | 0b1001)
        && (w & 0x7F80_0000) != 0x7280_0000
        && (w & 0x7F80_0000) != 0x3300_0000
    {
        return true;
    }
    // Integer Data Processing — Register (`x101`), excluding `ccmp`/`ccmn` (bits [3:0] = nzcv).
    if matches!(op0, 0b0101 | 0b1101) && (w & 0x5FE0_0C00) != 0x1A40_0000 {
        return true;
    }
    // FP-to-Int conversions (`fcvtzs`/`fcvtzu` -> w0/x0) and `fmov w0, s0` / `fmov x0, d0`.
    matches!(w & 0x7FBF_FC1F, 0x1E38_0000 | 0x1E39_0000 | 0x1E26_0000)
}

/// Whether word `w` with hole `kind` is an unsigned-offset `sp`-relative load into register 0 (`w0`/`x0`/`s0`/`d0`).
fn is_sp_load_r0(w: u32, kind: u8) -> bool {
    matches!(
        (w, kind),
        (0x3940_03E0 | 0x3980_03E0 | 0x39C0_03E0, K_LDST0)
            | (0x7940_03E0 | 0x7980_03E0 | 0x79C0_03E0, K_LDST1)
            | (0xB940_03E0 | 0xB980_03E0 | 0xBD40_03E0, K_LDST2)
            | (0xF940_03E0 | 0xFD40_03E0, K_LDST3)
    )
}

/// Whether ARM64 instruction `w` is a PC-relative branch (`b`, `bl`, `b.cond`, `cbz`, `cbnz`, `tbz`, `tbnz`).
fn is_branch_word(w: u32) -> bool {
    let top = (w >> 26) & 0x3F;
    matches!(top, 0b000101 | 0b100101)
        || (w & 0xFF00_0010) == 0x5400_0000
        || (w & 0x7E00_0000) == 0x3400_0000
        || (w & 0x7E00_0000) == 0x3600_0000
}

/// Store-to-load forwarding metadata packed into `info1[16..29]` (kind codes: 0 none, 1 byte-clean `w0`,
/// 2 half-clean `w0`, 3 zero-extended `w0`, 4 `x0`, 5 `s0`, 6 `d0`):
/// - bits 16..19 (`prod_kind`): stencil ends with `str{b,h,w,x,s,d} r0, [sp, #d]` (clean zero-ext for sub-64b GPR).
/// - bits 19..22 (`cons_kind`): stencil begins with `ldr{b,h,w,x,s,d} r0, [sp, #a]` (`S_A`).
/// - bits 22..25 (`cons_b_kind`): word 0 is `ldr* r0, [sp, #a]` (`S_A`) and word 1 is `ldr{b,h,w,x,s,d} r1, [sp, #b]`
///   (`S_B`), enabling zero-word-delta `mov r1, r0; ldr* r0, [sp, #a]` forwarding when `prev.d == curr.b`.
/// - bits 25..27 (`cons_x9`): word 0 is `ldr x9, [sp, #slot]` (`1` for `S_A` with no `S_B` sp-load like `OP_LOAD`,
///   `2` for `S_D` like `OP_STORE`, `3` for `S_A` with an `S_B` sp-load like atomics), enabling zero-word-delta
///   `mov x9, x0` pointer forwarding when `prev` wrote 64-bit `x0` to `#slot`.
/// - bits 27..29 (`ow_kind`): whether consuming `prev` via `cons_kind` makes `prev`'s trailing store dead (`1`: unary
///   overwrite `next.d == prev.d`, `2`: binary overwrite `next.d == prev.d` & non-overlapping `next.b`, `3`: `OP_RETI`
///   frame teardown).
fn peephole_flags(s: &super::Stencil) -> u32 {
    let nw = s.words.len();
    if nw == 0 {
        return 0;
    }
    let any_branch = s.words.iter().any(|&w| is_branch_word(w));
    let mut prod = 0u32;
    if !any_branch {
        let last = nw - 1;
        let mut h_last = s.holes.iter().filter(|h| h.word as usize == last);
        if let (Some(h), None) = (h_last.next(), h_last.next())
            && h.src == S_D
        {
            let lw = s.words[last];
            prod = match (lw, h.kind) {
                (0x3900_03E0, K_LDST0) if nw >= 2 && writes_w0_byte_clean(s.words[nw - 2]) => 1,
                (0x7900_03E0, K_LDST1) if nw >= 2 && writes_w0_half_clean(s.words[nw - 2]) => 2,
                (0xB900_03E0, K_LDST2) if nw >= 2 && writes_w0_zero_ext(s.words[nw - 2]) => 3,
                (0xF900_03E0, K_LDST3) => 4,
                (0xBD00_03E0, K_LDST2) => 5,
                (0xFD00_03E0, K_LDST3) => 6,
                _ => 0,
            };
        }
    }
    let has_back_branch = s.words.iter().any(|&w| {
        ((w & 0xFF00_0010) == 0x5400_0000 && (w & (1 << 23)) != 0)
            || ((w & 0x7E00_0000) == 0x3400_0000 && (w & (1 << 23)) != 0)
            || ((w & 0xFC00_0000) == 0x1400_0000 && (w & (1 << 25)) != 0)
    });
    let mut cons = 0u32;
    let mut cons_b = 0u32;
    let mut cons_x9 = 0u32;
    if !has_back_branch {
        let mut h0 = s.holes.iter().filter(|h| h.word == 0);
        if let (Some(h), None) = (h0.next(), h0.next()) {
            let fw = s.words[0];
            if fw == 0xF940_03E9 && h.kind == K_LDST3 {
                cons_x9 = match h.src {
                    S_A => {
                        let reads_sp_b = s.holes.iter().any(|hh| {
                            hh.word >= 1
                                && (hh.src & 15) == S_B
                                && ((s.words[hh.word as usize] >> 5) & 31) == 31
                        });
                        if reads_sp_b { 3 } else { 1 }
                    }
                    S_D => 2,
                    _ => 0,
                };
                if cons_x9 == 3 && nw >= 2 {
                    let mut h1 = s.holes.iter().filter(|h| h.word == 1);
                    if let (Some(h1), None) = (h1.next(), h1.next())
                        && h1.src == S_B
                    {
                        cons_b = match (s.words[1], h1.kind) {
                            (0x3940_03E1, K_LDST0) => 1,
                            (0x7940_03E1, K_LDST1) => 2,
                            (0xB940_03E1, K_LDST2) => 3,
                            (0xF940_03E1, K_LDST3) => 4,
                            _ => 0,
                        };
                    }
                }
            } else if h.src == S_A {
                cons = match (fw, h.kind) {
                    (0x3940_03E0, K_LDST0) => 1,
                    (0x7940_03E0, K_LDST1) => 2,
                    (0xB940_03E0, K_LDST2) => 3,
                    (0xF940_03E0, K_LDST3) => 4,
                    (0xBD40_03E0, K_LDST2) => 5,
                    (0xFD40_03E0, K_LDST3) => 6,
                    _ => 0,
                };
                if nw >= 2 && is_sp_load_r0(fw, h.kind) {
                    let mut h1 = s.holes.iter().filter(|h| h.word == 1);
                    if let (Some(h1), None) = (h1.next(), h1.next())
                        && h1.src == S_B
                    {
                        cons_b = match (s.words[1], h1.kind) {
                            (0x3940_03E1, K_LDST0) => 1,
                            (0x7940_03E1, K_LDST1) => 2,
                            (0xB940_03E1, K_LDST2) => 3,
                            (0xF940_03E1, K_LDST3) => 4,
                            (0xBD40_03E1, K_LDST2) => 5,
                            (0xFD40_03E1, K_LDST3) => 6,
                            _ => 0,
                        };
                    }
                }
            }
        }
    }
    let mut ow = 0u32;
    if !any_branch && !has_back_branch && cons != 0 {
        let cons_scale = if cons <= 4 { cons - 1 } else { cons - 3 };
        let last = nw - 1;
        if s.words[last] == 0xD65F_03C0 {
            ow = 3;
        } else {
            let mut h_last = s.holes.iter().filter(|h| h.word as usize == last);
            if let (Some(hl), None) = (h_last.next(), h_last.next())
                && hl.src == S_D
            {
                let store_scale = match (s.words[last], hl.kind) {
                    (0x3900_03E0, K_LDST0) => Some(0u32),
                    (0x7900_03E0, K_LDST1) => Some(1),
                    (0xB900_03E0 | 0xBD00_03E0, K_LDST2) => Some(2),
                    (0xF900_03E0 | 0xFD00_03E0, K_LDST3) => Some(3),
                    _ => None,
                };
                if let Some(ss) = store_scale
                    && ss >= cons_scale
                {
                    let is_ldst = |k: u8| (K_LDST0..=K_LDST4).contains(&k);
                    let no_mid_mem = s.holes.iter().all(|h| h.word == 0 || h.word as usize == last || !is_ldst(h.kind));
                    if no_mid_mem {
                        ow = 1;
                    } else if cons_b != 0
                        && (if cons_b <= 4 { cons_b - 1 } else { cons_b - 3 }) == cons_scale
                        && s.holes.iter().all(|h| h.word <= 1 || h.word as usize == last || !is_ldst(h.kind))
                    {
                        ow = 2;
                    }
                }
            }
        }
    }
    let can_patch_rd = u32::from(
        (1..=4).contains(&prod)
            && nw >= 2
            && writes_r0_patchable(s.words[nw - 2])
            && !s.holes.iter().any(|h| h.word as usize == nw - 2 && matches!(h.kind, K_WORD | K_B26)),
    );
    let op_wi = if cons_b != 0 { 2 } else { 1 };
    let op_word_clean = nw > op_wi
        && tail_safe_for_reg_patch(s, op_wi)
        && !s.holes.iter().any(|h| {
            h.word as usize == op_wi
                && matches!(h.kind, K_WORD | K_B26 | K_B19 | K_ADRP | K_MOVW0..=K_MOVW3 | K_MOVW0_CHK)
        });
    let can_patch_ra = u32::from(
        (1..=4).contains(&cons)
            && cons_x9 == 0
            && op_word_clean
            && (reads_rn0_only(s.words[op_wi]) || reads_rm0_only(s.words[op_wi])),
    );
    let can_patch_rb = u32::from(
        (1..=4).contains(&cons_b)
            && cons_x9 == 0
            && op_word_clean
            && reads_rm1_only(s.words[op_wi])
            && !s.holes.iter().any(|h| h.word as usize == op_wi),
    );
    (prod << 16)
        | (cons << 19)
        | (cons_b << 22)
        | (cons_x9 << 25)
        | (ow << 27)
        | (can_patch_rd << 29)
        | (can_patch_ra << 30)
        | (can_patch_rb << 31)
}

/// Layout (all `u32` words): header | lut (u16 packed) | info (2 words each) | code words | holes | rules (u8 packed).
/// `info[2i] = word_off | n_words << 16 | n_holes << 24`,
/// `info[2i+1] = hole_off | prod << 16 | cons << 19 | cons_b << 22 | cons_x9 << 25 | ow << 27`.
/// A hole is `word_idx | kind << 8 | src << 16`.
pub fn serialize(t: &Table) -> (Vec<u32>, Meta) {
    let mut words = Vec::new();
    let mut holes = Vec::new();
    let mut info = Vec::new();
    for s in &t.stencils {
        let wo = words.len();
        let ho = holes.len();
        assert!(wo < 65536 && ho < 65536 && s.words.len() < 256 && s.holes.len() < 256);
        info.push(wo as u32 | (s.words.len() as u32) << 16 | (s.holes.len() as u32) << 24);
        info.push(ho as u32 | peephole_flags(s));
        words.extend_from_slice(&s.words);
        for h in &s.holes {
            holes.push(h.word as u32 | (h.kind as u32) << 8 | (h.src as u32) << 16);
        }
    }
    let lut_words = t.lut.len() / 2;
    let rules_words = N_OPCODES / 4;
    let off_lut = HEADER_WORDS;
    let off_info = off_lut + lut_words;
    let off_words = off_info + info.len();
    let off_holes = off_words + words.len();
    let off_rules = off_holes + holes.len().max(1);
    let total = off_rules + rules_words;
    let mut out = vec![0u32; total];
    out[H_MAGIC] = 0x434E_5453;
    out[H_N] = t.stencils.len() as u32;
    out[H_LUT] = off_lut as u32;
    out[H_INFO] = off_info as u32;
    out[H_WORDS] = off_words as u32;
    out[H_HOLES] = off_holes as u32;
    out[H_RULES] = off_rules as u32;
    out[H_TOTAL] = total as u32;
    for (i, pair) in t.lut.chunks(2).enumerate() {
        out[off_lut + i] = pair[0] as u32 | (pair[1] as u32) << 16;
    }
    out[off_info..off_info + info.len()].copy_from_slice(&info);
    out[off_words..off_words + words.len()].copy_from_slice(&words);
    out[off_holes..off_holes + holes.len()].copy_from_slice(&holes);
    for (i, c) in t.rules.chunks(4).enumerate() {
        out[off_rules + i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    let meta = Meta { n_stencils: t.stencils.len(), total_words: total, n_words: words.len(), n_holes: holes.len() };
    (out, meta)
}

/// The `#define`s shared with the Metal sources.
pub fn metal_defines() -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let mut d = |n: &str, v: u32| {
        let _ = writeln!(s, "#define {n} {v}u");
    };
    for (n, v) in [
        ("OP_PROLOGUE", OP_PROLOGUE),
        ("OP_CONST", OP_CONST),
        ("OP_COPY", OP_COPY),
        ("OP_COPYN", OP_COPYN),
        ("OP_FRAMEADDR", OP_FRAMEADDR),
        ("OP_LOAD", OP_LOAD),
        ("OP_STORE", OP_STORE),
        ("OP_MEMCPY", OP_MEMCPY),
        ("OP_PTRIDX", OP_PTRIDX),
        ("OP_ADD", OP_ADD),
        ("OP_SUB", OP_SUB),
        ("OP_MUL", OP_MUL),
        ("OP_AND", OP_AND),
        ("OP_OR", OP_OR),
        ("OP_XOR", OP_XOR),
        ("OP_SHL", OP_SHL),
        ("OP_LSHR", OP_LSHR),
        ("OP_ASHR", OP_ASHR),
        ("OP_ADDI", OP_ADDI),
        ("OP_SUBI", OP_SUBI),
        ("OP_ANDI", OP_ANDI),
        ("OP_ORI", OP_ORI),
        ("OP_XORI", OP_XORI),
        ("OP_SHLI", OP_SHLI),
        ("OP_LSHRI", OP_LSHRI),
        ("OP_ASHRI", OP_ASHRI),
        ("OP_NEG", OP_NEG),
        ("OP_NOT", OP_NOT),
        ("OP_ZEXT", OP_ZEXT),
        ("OP_SEXT", OP_SEXT),
        ("OP_TRUNC", OP_TRUNC),
        ("OP_ADDOVF_U", OP_ADDOVF_U),
        ("OP_ADDOVF_S", OP_ADDOVF_S),
        ("OP_SUBOVF_U", OP_SUBOVF_U),
        ("OP_SUBOVF_S", OP_SUBOVF_S),
        ("OP_MULOVF_U", OP_MULOVF_U),
        ("OP_MULOVF_S", OP_MULOVF_S),
        ("OP_ICMP_EQ", OP_ICMP_EQ),
        ("OP_ICMP_NE", OP_ICMP_NE),
        ("OP_ICMP_ULT", OP_ICMP_ULT),
        ("OP_ICMP_ULE", OP_ICMP_ULE),
        ("OP_ICMP_SLT", OP_ICMP_SLT),
        ("OP_ICMP_SLE", OP_ICMP_SLE),
        ("OP_BR", OP_BR),
        ("OP_JMPNZ", OP_JMPNZ),
        ("OP_JMPZ", OP_JMPZ),
        ("OP_JMP_EQ", OP_JMP_EQ),
        ("OP_JMP_NE", OP_JMP_NE),
        ("OP_JMP_ULT", OP_JMP_ULT),
        ("OP_JMP_ULE", OP_JMP_ULE),
        ("OP_JMP_SLT", OP_JMP_SLT),
        ("OP_JMP_SLE", OP_JMP_SLE),
        ("OP_BR_OVF", OP_BR_OVF),
        ("OP_NOP", OP_NOP),
        ("OP_CALL", OP_CALL),
        ("OP_CALLIND", OP_CALLIND),
        ("OP_TAILCALL", OP_TAILCALL),
        ("OP_PARAM", OP_PARAM),
        ("OP_ARG", OP_ARG),
        ("OP_ARGS", OP_ARGS),
        ("OP_PARAMADDR", OP_PARAMADDR),
        ("OP_RETVAL", OP_RETVAL),
        ("OP_ATOMIC_STORE", OP_ATOMIC_STORE),
        ("OP_LOAD_IDX", OP_LOAD_IDX),
        ("OP_STORE_IDX", OP_STORE_IDX),
        ("OP_SELECT", OP_SELECT),
        ("OP_RAW_A64", OP_RAW_A64),
        ("K_LDST0", K_LDST0),
        ("K_LDST4", K_LDST4),
        ("K_ADD12", K_ADD12),
        ("K_ADD12_LO", K_ADD12_LO),
        ("K_ADD12_HI", K_ADD12_HI),
        ("K_MOVW0", K_MOVW0),
        ("K_MOVW3", K_MOVW3),
        ("K_B26", K_B26),
        ("K_ADRP", K_ADRP),
        ("K_PAGEOFF0", K_PAGEOFF0),
        ("K_PAGEOFF3", K_PAGEOFF3),
        ("K_MOVW0_CHK", K_MOVW0_CHK),
        ("K_WORD", K_WORD),
        ("K_B19", K_B19),
        ("S_D", S_D),
        ("S_A", S_A),
        ("S_B", S_B),
        ("S_IMM64", S_IMM64),
        ("S_BLOCK_A", S_BLOCK_A),
        ("S_BLOCK_B", S_BLOCK_B),
        ("S_BLOCK_D", S_BLOCK_D),
        ("S_FUNC_A", S_FUNC_A),
        ("S_DATA_A", S_DATA_A),
        ("S_RODATA_A", S_RODATA_A),
        ("S_GOT_A", S_GOT_A),
        ("S_TVAR_A", S_TVAR_A),
        ("RULE_B12", RULE_B12),
        ("LF_ZERO", LF_ZERO),
        ("LF_TEXT_OFF", LF_TEXT_OFF),
        ("LF_TEXT_WORDS", LF_TEXT_WORDS),
        ("LF_TEXT_VM", LF_TEXT_VM),
        ("LF_RO_OFF", LF_RO_OFF),
        ("LF_RODATA_VM", LF_RODATA_VM),
        ("LF_TS", LF_TS),
        ("LF_GOT_OFF", LF_GOT_OFF),
        ("LF_GOT_VM", LF_GOT_VM),
        ("LF_DATA_OFF", LF_DATA_OFF),
        ("LF_DATA_VM", LF_DATA_VM),
        ("LF_DS", LF_DS),
        ("LF_LE_OFF", LF_LE_OFF),
        ("LF_LE_VM", LF_LE_VM),
        ("LF_STR_OFF", LF_STR_OFF),
        ("LF_SIG_OFF", LF_SIG_OFF),
        ("LF_NSLOTS", LF_NSLOTS),
        ("LF_CD_LEN", LF_CD_LEN),
        ("LF_SB_LEN", LF_SB_LEN),
        ("LF_SIG_SIZE", LF_SIG_SIZE),
        ("LF_FILE_SIZE", LF_FILE_SIZE),
        ("LF_LE_SIZE", LF_LE_SIZE),
        ("LF_LE_VMSIZE", LF_LE_VMSIZE),
        ("LF_ENTRY_OFF", LF_ENTRY_OFF),
        ("LF_TEXT_SECT_SIZE", LF_TEXT_SECT_SIZE),
        ("LF_HASH_OFF", LF_HASH_OFF),
        ("LF_TVARS_REL", LF_TVARS_REL),
    ] {
        d(n, v as u32);
    }
    s
}
