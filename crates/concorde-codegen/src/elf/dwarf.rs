//! DWARF `.eh_frame` CIE/FDE/CFI and `.gcc_except_tab` LSDA patchers for AArch64 and x86_64 ELF/Mach-O.

use crate::ir::Op;
use crate::libout::align_up;
use crate::opcodes::*;
use crate::unwind::{R_DIFF, uleb_fixed};
use crate::x86::macho_x86::x86_cfi_for_prologue;

/// DWARF CFI instructions for one AArch64 `OP_PROLOGUE` op.
pub(crate) fn aarch64_cfi_for_prologue(op: Op) -> &'static [u8] {
    // Code alignment factor = 4 (1 unit = 1 instruction = 4 B), data alignment factor = -8.
    // DW_CFA_advance_loc(n) = 0x40 | n; DW_CFA_def_cfa(reg, off) = [0x0c, reg, off];
    // DW_CFA_offset(reg, fact) = [0x80 | reg, fact] -> saved at CFA - 8 * fact.
    const FRAMELESS: &[u8] = &[];
    const STD_FRAME: &[u8] = &[
        0x42, // advance_loc 2 (8 B: after stp x29,x30 + mov x29,sp)
        0x0c, 29, 16, // def_cfa x29 + 16
        0x80 | 30, 1, // x30 at CFA - 8
        0x80 | 29, 2, // x29 at CFA - 16
    ];
    const FRAME_1P_SMALL: &[u8] = &[
        0x44, // advance_loc 4 (16 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4,
    ];
    const FRAME_1P_BIG: &[u8] = &[
        0x45, // advance_loc 5 (20 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4,
    ];
    const FRAME_2P_SMALL: &[u8] = &[
        0x45, // advance_loc 5 (20 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
    ];
    const FRAME_2P_BIG: &[u8] = &[
        0x46, // advance_loc 6 (24 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
    ];
    const FRAME_3P_SMALL: &[u8] = &[
        0x46, // advance_loc 6 (24 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
        0x80 | 23, 7, 0x80 | 24, 8,
    ];
    const FRAME_3P_BIG: &[u8] = &[
        0x47, // advance_loc 7 (28 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
        0x80 | 23, 7, 0x80 | 24, 8,
    ];
    const FRAME_4P_SMALL: &[u8] = &[
        0x47, // advance_loc 7 (28 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
        0x80 | 23, 7, 0x80 | 24, 8, 0x80 | 25, 9, 0x80 | 26, 10,
    ];
    const FRAME_4P_BIG: &[u8] = &[
        0x48, // advance_loc 8 (32 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
        0x80 | 23, 7, 0x80 | 24, 8, 0x80 | 25, 9, 0x80 | 26, 10,
    ];
    if op.code != OP_PROLOGUE {
        return FRAMELESS;
    }
    let sub = op.flags & 7;
    match (op.ty, sub) {
        (TY_I64, 4) => FRAMELESS,
        (TY_I64, 5) => FRAME_1P_SMALL,
        (TY_I64, 6) => FRAME_2P_SMALL,
        (TY_I64, 7) => FRAME_2P_BIG,
        (TY_PTR, 3) => FRAME_1P_BIG,
        (TY_PTR, 4) => FRAME_3P_BIG,
        (TY_PTR, 5) => FRAME_3P_SMALL,
        (TY_PTR, 6) => FRAME_4P_SMALL,
        (TY_PTR, 7) => FRAME_4P_BIG,
        _ => STD_FRAME,
    }
}

/// Build DWARF CIE 0 (plain `"zR"`) and optional CIE 1 (`"zPLR"` with personality) in `.eh_frame`.
/// Returns `(bytes, cie1_off, pers_rel_field_off)` where `pers_rel_field_off` is the offset of the `i32`
/// personality pcrel pointer inside `bytes` (`0` if no CIE 1).
pub(crate) fn build_dwarf_cies(is_x86: bool, has_personality: bool) -> (Vec<u8>, u32, u32) {
    let (code_align, ret_reg, init_cfi): (u8, u8, &[u8]) = if is_x86 {
        (1, 16, &[0x0C, 7, 8, 0x80 | 16, 1]) // rsp+8, rip at CFA-8
    } else {
        (4, 30, &[0x0C, 31, 0]) // sp+0, lr=x30
    };
    let mut b = Vec::with_capacity(64);
    let mut push_cie = |with_pers: bool| -> (u32, u32) {
        let start = b.len();
        b.extend_from_slice(&[0; 8]); // length placeholder + CIE_id = 0
        b.push(1); // version = 1
        b.extend_from_slice(if with_pers { b"zPLR\0" } else { b"zR\0" });
        b.push(code_align);
        b.push(0x78); // data_alignment_factor = -8 (SLEB128)
        b.push(ret_reg);
        let mut pers_off = 0u32;
        if with_pers {
            b.extend_from_slice(&[7, 0x1B]); // aug_len = 7, pers_enc = pcrel|sdata4
            pers_off = b.len() as u32;
            b.extend_from_slice(&[0; 4]); // pers_ptr patched once layout is known
            b.extend_from_slice(&[0x1B, 0x1B]); // lsda_enc, fde_enc
        } else {
            b.extend_from_slice(&[1, 0x1B]); // aug_len = 1, fde_enc = pcrel|sdata4
        }
        b.extend_from_slice(init_cfi);
        while (b.len() - start) % 8 != 0 {
            b.push(0); // DW_CFA_nop
        }
        let len = (b.len() - start - 4) as u32;
        b[start..start + 4].copy_from_slice(&len.to_le_bytes());
        (start as u32, pers_off)
    };
    push_cie(false);
    if !has_personality {
        return (b, 0, 0);
    }
    let (cie1_off, pers_field_off) = push_cie(true);
    (b, cie1_off, pers_field_off)
}

/// Exact byte length of one FDE (total record length aligned to 8 bytes, including its 4-byte length field).
pub(crate) fn fde_byte_len(cfi: &[u8], has_lsda: bool) -> usize {
    let raw = 17 + if has_lsda { 4 } else { 0 } + cfi.len();
    align_up(raw as u64, 8) as usize
}

/// Patch LSDA `R_DIFF` ULEB128 offsets in place using `op_byte`.
pub(crate) fn patch_lsda_offsets(lsda: &mut [u8], recs: &[[u32; 4]], op_byte: impl Fn(u32) -> u64) {
    for rec in recs {
        let pos = rec[0] as usize;
        if (rec[1] & 0xFF) == R_DIFF {
            let d = op_byte(rec[2]).saturating_sub(op_byte(rec[3]));
            uleb_fixed(&mut lsda[pos..], d, (rec[1] >> 8) as usize);
        }
    }
}

/// Serialize `.eh_frame` / `__eh_frame` CIEs + FDEs in place using precomputed per-function CFI bytes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_eh_frame_section_cfi<'a>(
    eh: &mut [u8],
    cie_bytes: &[u8],
    cie1_off: u32,
    pers_field_off: u32,
    pers_vaddr: Option<u64>,
    eh_vaddr: u64,
    lsda_vaddr: u64,
    fde_offs: &[u32],
    entries: impl ExactSizeIterator<Item = (u64, u64, &'a [u8], u32)>, // (fn_vaddr, fn_len, cfi, lsda_off)
) {
    eh[..cie_bytes.len()].copy_from_slice(cie_bytes);
    let has_pers = pers_vaddr.is_some();
    if let Some(pv) = pers_vaddr {
        let rel = (pv as i64 - (eh_vaddr + pers_field_off as u64) as i64) as i32;
        let po = pers_field_off as usize;
        eh[po..po + 4].copy_from_slice(&rel.to_le_bytes());
    }
    for (idx, (fn_vaddr, fn_len, cfi, lsda_off)) in entries.enumerate() {
        let fde_off = fde_offs[idx] as usize;
        let has_lsda = has_pers && lsda_off != u32::MAX;
        let total = fde_byte_len(cfi, has_lsda);
        eh[fde_off..fde_off + 4].copy_from_slice(&((total - 4) as u32).to_le_bytes());
        let cie_ptr = (fde_off as u32 + 4) - if has_lsda { cie1_off } else { 0 };
        eh[fde_off + 4..fde_off + 8].copy_from_slice(&cie_ptr.to_le_bytes());
        let pc_rel = (fn_vaddr as i64 - (eh_vaddr + fde_off as u64 + 8) as i64) as i32;
        eh[fde_off + 8..fde_off + 12].copy_from_slice(&pc_rel.to_le_bytes());
        eh[fde_off + 12..fde_off + 16].copy_from_slice(&(fn_len as u32).to_le_bytes());
        let mut p = fde_off + 16;
        if has_lsda {
            eh[p] = 4;
            p += 1;
            let lsda_rel = ((lsda_vaddr + lsda_off as u64) as i64 - (eh_vaddr + p as u64) as i64) as i32;
            eh[p..p + 4].copy_from_slice(&lsda_rel.to_le_bytes());
            p += 4;
        } else {
            eh[p] = 0;
            p += 1;
        }
        eh[p..p + cfi.len()].copy_from_slice(cfi);
    }
}

/// Serialize `.eh_frame` / `__eh_frame` CIEs + FDEs in place (trailing 0u32 terminator assumed pre-zeroed).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_eh_frame_section(
    eh: &mut [u8],
    cie_bytes: &[u8],
    cie1_off: u32,
    pers_field_off: u32,
    pers_vaddr: Option<u64>,
    eh_vaddr: u64,
    lsda_vaddr: u64,
    fde_offs: &[u32],
    prologues: impl ExactSizeIterator<Item = (u64, u64, Op, u32)>, // (fn_vaddr, fn_len, prologue, lsda_off)
    is_x86: bool,
) {
    write_eh_frame_section_cfi(
        eh,
        cie_bytes,
        cie1_off,
        pers_field_off,
        pers_vaddr,
        eh_vaddr,
        lsda_vaddr,
        fde_offs,
        prologues.map(|(fn_vaddr, fn_len, prologue, lsda_off)| {
            let cfi = if is_x86 { x86_cfi_for_prologue(prologue) } else { aarch64_cfi_for_prologue(prologue) };
            (fn_vaddr, fn_len, cfi, lsda_off)
        }),
    );
}

