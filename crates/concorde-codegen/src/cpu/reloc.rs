//! Twin of `cg_reloc`: rebase entries for statics holding pointers, written after layout.

use crate::opcodes::*;

/// `relocs`: `{at, kind | next << 8, arg, addend}` records from `macho_fixups::plan_data`.
pub fn apply(relocs: &[[u32; 4]], op_off: &[u32], func_first: &[u32], l: &[u64], out: *mut u8) {
    for r in relocs {
        let kind = r[1] & 0xFF;
        let next = (r[1] >> 8) as u64;
        let base = match kind {
            0 => l[LF_TEXT_VM as usize] + 4 * op_off[func_first[r[2] as usize] as usize] as u64,
            1 => l[LF_RODATA_VM as usize] + r[2] as u64,
            _ => l[LF_DATA_VM as usize] + r[2] as u64,
        };
        let v = ((base + r[3] as u64) & 0xF_FFFF_FFFF) | next << 51;
        let dest = (l[LF_DATA_OFF as usize] + r[0] as u64) as usize;
        unsafe { std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), out.add(dest), 8) };
    }
}
