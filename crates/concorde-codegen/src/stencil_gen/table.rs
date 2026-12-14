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

/// Layout (all `u32` words): header | lut (u16 packed) | info (2 words each) | code words | holes | rules (u8 packed).
/// `info[2i] = word_off | n_words << 16 | n_holes << 24`, `info[2i+1] = hole_off`.
/// A hole is `word_idx | kind << 8 | src << 16`.
pub fn serialize(t: &Table) -> (Vec<u32>, Meta) {
    let mut words = Vec::new();
    let mut holes = Vec::new();
    let mut info = Vec::new();
    for s in &t.stencils {
        let wo = words.len();
        let ho = holes.len();
        assert!(wo < 65536 && s.words.len() < 256 && s.holes.len() < 256);
        info.push(wo as u32 | (s.words.len() as u32) << 16 | (s.holes.len() as u32) << 24);
        info.push(ho as u32);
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
        ("OP_COPYN", OP_COPYN),
        ("OP_MEMCPY", OP_MEMCPY),
        ("OP_NOP", OP_NOP),
        ("OP_CALL", OP_CALL),
        ("OP_TAILCALL", OP_TAILCALL),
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
