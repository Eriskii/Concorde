//! Rust twin of `cg_link.metal`'s layout, image patch and image copy kernels.

use crate::macho::{Image, Shape};
use crate::opcodes::*;

const VM_BASE: u64 = 0x1_0000_0000;
const PAGE16K: u64 = 0x4000;

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

/// `cg_layout`: file layout from the code size. `entry_off` is the op offset (words) of the entry function.
pub fn layout(total_words: u64, entry_op_off: u32, img: &Image) -> [u64; N_LAYOUT] {
    layout_of(total_words, entry_op_off, &img.shape(), img.le_len, img.hash_off, img.fixups_len)
}

/// The fields of `layout` the code's emit reads (`emit::EmitCtx`), and the code's place and size: those `layout` gives
/// from the image's `Shape` alone (`early_layout`).
pub const EMIT_FIELDS: [u8; 7] =
    [LF_TEXT_OFF, LF_TEXT_WORDS, LF_TEXT_VM, LF_RODATA_VM, LF_GOT_VM, LF_DATA_VM, LF_TVARS_REL];

/// `layout` from the image's `Shape`, before its `__LINKEDIT` is made: right in `EMIT_FIELDS` (and every field before
/// `LF_LE_OFF`), not in those that follow the symbol table.
pub fn early_layout(total_words: u64, entry_op_off: u32, shape: &Shape) -> [u64; N_LAYOUT] {
    layout_of(total_words, entry_op_off, shape, 0, 0, 0)
}

/// A bound of the file's size, from `early_layout` and a bound of `Image::le_len` (`build_image_with`).
pub fn file_bound(l0: &[u64; N_LAYOUT], le_bound: u64) -> usize {
    let sig_off = l0[LF_LE_OFF as usize] + le_bound;
    let cd_len = (88 + crate::macho::IDENT_MAX as u64 + 4) + 32 * sig_off.div_ceil(4096);
    (sig_off + align_up(20 + cd_len, 16)) as usize
}

pub(crate) fn layout_of(
    total_words: u64,
    entry_op_off: u32,
    img: &Shape,
    le_len: u32,
    hash_off: u32,
    fixups_len: u32,
) -> [u64; N_LAYOUT] {
    let mut l = [0u64; N_LAYOUT];
    let nwords = total_words;
    let text_off = img.text_off as u64;
    let ro_off = align_up(text_off + 4 * nwords, 16);
    let ts = align_up(ro_off + img.ro_pad as u64, PAGE16K);
    let data_off = ts + (img.got_size as u64).max(PAGE16K);
    let ds = align_up((img.data_pad as u64).max(1), PAGE16K);
    let le_off = data_off + ds;
    let sig_off = le_off + le_len as u64;
    let nslots = sig_off.div_ceil(4096);
    let cd_len = hash_off as u64 + 32 * nslots;
    let sb_len = 20 + cd_len;
    let sig_size = align_up(sb_len, 16);
    let file_size = sig_off + sig_size;
    let le_size = file_size - le_off;
    let set = |l: &mut [u64; N_LAYOUT], f: u8, v: u64| l[f as usize] = v;
    set(&mut l, LF_ZERO, 0);
    set(&mut l, LF_TEXT_OFF, text_off);
    set(&mut l, LF_TEXT_WORDS, nwords);
    set(&mut l, LF_TEXT_VM, VM_BASE + text_off);
    set(&mut l, LF_RO_OFF, ro_off);
    set(&mut l, LF_RODATA_VM, VM_BASE + ro_off);
    set(&mut l, LF_TS, ts);
    set(&mut l, LF_GOT_OFF, ts);
    set(&mut l, LF_GOT_VM, VM_BASE + ts);
    set(&mut l, LF_DATA_OFF, data_off);
    set(&mut l, LF_DATA_VM, VM_BASE + data_off);
    set(&mut l, LF_DS, ds);
    set(&mut l, LF_LE_OFF, le_off);
    set(&mut l, LF_LE_VM, VM_BASE + le_off);
    set(&mut l, LF_STR_OFF, le_off + fixups_len as u64);
    set(&mut l, LF_SIG_OFF, sig_off);
    set(&mut l, LF_NSLOTS, nslots);
    set(&mut l, LF_CD_LEN, cd_len);
    set(&mut l, LF_SB_LEN, sb_len);
    set(&mut l, LF_SIG_SIZE, sig_size);
    set(&mut l, LF_FILE_SIZE, file_size);
    set(&mut l, LF_LE_SIZE, le_size);
    set(&mut l, LF_LE_VMSIZE, align_up(le_size, PAGE16K));
    set(&mut l, LF_ENTRY_OFF, text_off + 4 * entry_op_off as u64);
    set(&mut l, LF_TEXT_SECT_SIZE, 4 * nwords);
    set(&mut l, LF_HASH_OFF, hash_off as u64);
    set(&mut l, LF_TVARS_REL, img.tvars_rel as u64);
    l
}

/// `cg_image_patch`: value = addend + layout[field], written little- or big-endian into the blob.
pub fn image_patch(blob: &mut [u8], patches: &[[u32; 4]], l: &[u64]) {
    for p in patches {
        let v = p[3] as u64 + l[p[2] as usize];
        let width = p[1] & 0xFF;
        let be = p[1] & 0x100 != 0;
        for i in 0..width {
            let shift = 8 * if be { width - 1 - i } else { i };
            blob[(p[0] + i) as usize] = ((v >> shift) & 0xFF) as u8;
        }
    }
}

/// `cg_image_copy` for one region: `{src_off, len, field, addend}`.
pub fn region_dest(r: &[u32; 4], l: &[u64]) -> usize {
    (l[r[2] as usize] + r[3] as u64) as usize
}
