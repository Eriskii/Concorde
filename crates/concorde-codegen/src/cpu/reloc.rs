//! Twin of `cg_reloc`: rebase entries for statics holding pointers, written after layout.

use crate::opcodes::*;

/// `relocs`: `{at, kind | next << 8, arg, addend}` records from `macho_fixups::plan_data`. A function's first word is
/// `func_off[f]` where given (`EmitCtx::func_off`), else `op_off[func_first[f]]`.
pub fn apply(
    relocs: &[[u32; 4]],
    op_off: &[u32],
    func_first: &[u32],
    func_off: Option<&[u32]>,
    l: &[u64],
    out: *mut u8,
) {
    for r in relocs {
        let kind = r[1] & 0xFF;
        let next = (r[1] >> 8) as u64;
        let f = r[2] as usize;
        // (`macho::check_ids` checked the functions; a bad one reads nothing past the tables, as in `cg_reloc`.)
        let first = |f: usize| func_first.get(f).and_then(|&o| op_off.get(o as usize)).copied().unwrap_or(0);
        let base = match kind {
            0 => {
                l[LF_TEXT_VM as usize]
                    + 4 * func_off.map_or_else(|| first(f), |fo| fo.get(f).copied().unwrap_or(0)) as u64
            }
            1 => l[LF_RODATA_VM as usize] + r[2] as u64,
            _ => l[LF_DATA_VM as usize] + r[2] as u64,
        };
        let v = ((base + r[3] as u64) & 0xF_FFFF_FFFF) | next << 51;
        let dest = (l[LF_DATA_OFF as usize] + r[0] as u64) as usize;
        unsafe { std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), out.add(dest), 8) };
    }
}
