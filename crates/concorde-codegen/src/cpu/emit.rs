//! Rust twin of `cg_emit.metal`: copy the stencil of one op to its words and patch the holes.

use super::tables::{
    NO_DIRECT, NO_STENCIL, Tables, cache_reg, const_direct_reg, const_plan, const_value, const_zero_store,
    direct_reg_icmp_cset, direct_reg_jmp_bcond, direct_reg_jmp_bcond_short, direct_reg_ovf_cset,
    direct_reg_select_csel, direct_reg_store, direct_reg_word0, direct_reg_words, load_idx_cache_reg, patch_ra_reg,
    patch_rb_reg, skip_x9_base_reg, store_idx_cache_reg, store_val_cache_reg,
};
use crate::ir::{Op, copyn_fast_kind};
use crate::opcodes::*;

/// What `emit_op` needs from the layout, op offsets and block/function tables.
#[derive(Clone, Copy)]
pub struct EmitCtx<'a> {
    pub t: &'a Tables,
    pub op_off: &'a [u32],
    pub block_first: &'a [u32],
    pub func_first: &'a [u32],
    pub layout: &'a [u64],
    /// The first word of each function by id, where it is kept apart (a stripped image's `op_off` holds the kept
    /// functions' ops only, `strip.rs`); else `op_off[func_first[f]]`.
    pub func_off: Option<&'a [u32]>,
    /// One function's ops emitted on their own: its first op and their offsets. Its blocks are found there; a block
    /// outside it (which lowering never names) at the op itself.
    pub local: Option<(usize, &'a [u32])>,
    /// Raw ARM64 instruction words for `OP_RAW_A64`.
    pub raw_a64: &'a [u32],
    /// Optional incremental-patch `.rodata` redirect: `(base_rodata_len, extra_rodata_vaddr)`.
    /// Any `S_RODATA_A` with `op.a >= base_rodata_len` resolves to `extra_rodata_vaddr + (op.a - base_rodata_len)`.
    pub extra_rodata: Option<(u32, u64)>,
}

/// Outcome of one op; the driver turns these into the two status words (highest failing op + 1).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct OpStatus {
    pub no_stencil: bool,
    pub bad: bool,
    /// It names a block or function that does not exist.
    pub bad_id: bool,
}

fn plus_addend(p: u32) -> u64 {
    match p {
        1 => 1,
        2 => 2,
        3 => 4,
        4 => 8,
        _ => 0,
    }
}

impl EmitCtx<'_> {
    /// The address of block `b`'s first op, for an op at `pc` (`None` for a block that does not exist).
    fn block(&self, b: u32, text_vm: u64, pc: u64) -> Option<u64> {
        let o = *self.block_first.get(b as usize)? as usize;
        match self.local {
            Some((s, offs)) => Some(offs.get(o.wrapping_sub(s)).map_or(pc, |&w| text_vm + 4 * w as u64)),
            None => Some(text_vm + 4 * *self.op_off.get(o)? as u64),
        }
    }

    /// The address of function `f`'s first word (`None` for a function that does not exist).
    fn func(&self, f: u32, text_vm: u64) -> Option<u64> {
        let w = match self.func_off {
            Some(fo) => *fo.get(f as usize)?,
            None => *self.op_off.get(*self.func_first.get(f as usize)? as usize)?,
        };
        Some(text_vm + 4 * w as u64)
    }

    /// The value of hole source `src` for `op` (`None` when it names a block or function that does not exist).
    fn src_value(&self, src: u32, op: &Op, pc: u64) -> Option<u64> {
        let l = self.layout;
        let text_vm = l[LF_TEXT_VM as usize];
        let v = match (src & 15) as u8 {
            S_D => op.d as u64,
            S_A => op.a as u64,
            S_B => op.b as u64,
            S_IMM64 => op.a as u64 | (op.b as u64) << 32,
            S_BLOCK_A => self.block(op.a, text_vm, pc)?,
            S_BLOCK_B => self.block(op.b, text_vm, pc)?,
            S_BLOCK_D => self.block(op.d, text_vm, pc)?,
            S_FUNC_A => self.func(op.a, text_vm)?,
            S_DATA_A => l[LF_DATA_VM as usize] + op.a as u64,
            S_RODATA_A => match self.extra_rodata {
                Some((base_len, extra_vm)) if op.a >= base_len => extra_vm + (op.a - base_len) as u64,
                _ => l[LF_RODATA_VM as usize] + op.a as u64,
            },
            S_GOT_A => l[LF_GOT_VM as usize] + 8 * op.a as u64,
            S_TVAR_A => l[LF_DATA_VM as usize] + l[LF_TVARS_REL as usize] + 24 * op.a as u64,
            _ => 0,
        };
        Some(v.wrapping_add(plus_addend((src >> 4) & 15)))
    }
}

fn patch_word(w: u32, kind: u32, v: u64, pc: u64, bad: &mut bool) -> u32 {
    if kind >= K_LDST0 as u32 && kind <= K_LDST4 as u32 {
        let s = kind - K_LDST0 as u32;
        if v & ((1u64 << s) - 1) != 0 || (v >> s) >= 4096 {
            *bad = true;
        }
        return w | (((v >> s) & 0xFFF) as u32) << 10;
    }
    match kind as u8 {
        K_ADD12 => {
            if v >= 4096 {
                *bad = true;
            }
            w | ((v & 0xFFF) as u32) << 10
        }
        K_ADD12_LO => w | ((v & 0xFFF) as u32) << 10,
        K_ADD12_HI => {
            if (v >> 24) != 0 {
                *bad = true;
            }
            w | (((v >> 12) & 0xFFF) as u32) << 10
        }
        K_MOVW0 | K_MOVW1 | K_MOVW2 | K_MOVW3 => w | (((v >> (16 * (kind - K_MOVW0 as u32))) & 0xFFFF) as u32) << 5,
        K_MOVW0_CHK => {
            if v >= 65536 {
                *bad = true;
            }
            w | ((v & 0xFFFF) as u32) << 5
        }
        K_B26 => {
            let rel = (v as i64).wrapping_sub(pc as i64) >> 2;
            if !(-(1 << 25)..(1 << 25)).contains(&rel) {
                *bad = true;
            }
            w | (rel & 0x3FF_FFFF) as u32
        }
        K_B19 => {
            let rel = (v as i64).wrapping_sub(pc as i64) >> 2;
            if !(-(1 << 18)..(1 << 18)).contains(&rel) {
                *bad = true;
            }
            w | (((rel & 0x7_FFFF) as u32) << 5)
        }
        K_ADRP => {
            let pg = ((v >> 12) as i64).wrapping_sub((pc >> 12) as i64);
            if !(-(1 << 20)..(1 << 20)).contains(&pg) {
                *bad = true;
            }
            w | (((pg & 3) as u32) << 29) | ((((pg >> 2) & 0x7FFFF) as u32) << 5)
        }
        K_PAGEOFF0 => w | ((v & 0xFFF) as u32) << 10,
        K_PAGEOFF3 => w | (((v & 0xFFF) >> 3) as u32) << 10,
        K_WORD => w | v as u32,
        _ => w,
    }
}

fn movw(base_x: u32, base_w: u32, wide: bool, imm: u32, hw: u32) -> u32 {
    (if wide { base_x } else { base_w }) | (hw << 21) | (imm << 5)
}

/// Emit op into `out` (its words, starting at op offset `w0`) with its stencil id (`Tables::stencil_id`) already
/// looked up (`NO_STENCIL` for the ops without one), optionally skipping word 0 (`skip_first`), skipping the trailing
/// store (`skip_store`), forwarding `S_B` via `mov_b` (`mov r1, r0; ldr r0, [sp, #a]`), forwarding a pointer into
/// `x9` (`fwd_x9`: `mov x9, x0`), or appending a register-cache mirror (`mov_d`: `mov r{12..15}, r0`). `pc0` is its
/// virtual address.
#[allow(clippy::too_many_arguments)]
pub fn emit_op_id(
    x: &EmitCtx,
    op: &Op,
    id: u32,
    skip_first: u32,
    skip_store: bool,
    mov_b: u32,
    fwd_x9: bool,
    mov_d: u32,
    out: &mut [u32],
    pc0: u64,
) -> OpStatus {
    let (mut bad, mut bad_id) = (false, false);
    if op.code == OP_CONST {
        if const_zero_store(op) {
            let s = match op.ty {
                0 => 0,
                1 => 1,
                2 | 5 => 2,
                _ => 3,
            };
            if (op.d & ((1 << s) - 1)) != 0 || (op.d >> s) >= 4096 {
                bad = true;
            }
            out[0] = 0x3900_03FF | (s << 30) | ((op.d >> s) << 10);
            return OpStatus { no_stencil: false, bad, bad_id };
        }
        let (_, neg, wide) = const_plan(op);
        let direct_rd = const_direct_reg(op);
        let v = const_value(op);
        let nch = if wide { 4 } else { 2 };
        let skip = if neg { 0xFFFF } else { 0 };
        let mut n = 0usize;
        for k in 0..nch {
            let c = ((v >> (16 * k)) & 0xFFFF) as u32;
            if c == skip {
                continue;
            }
            out[n] = (if n == 0 {
                if neg {
                    movw(0x9280_0000, 0x1280_0000, wide, (!c) & 0xFFFF, k)
                } else {
                    movw(0xD280_0000, 0x5280_0000, wide, c, k)
                }
            } else {
                movw(0xF280_0000, 0x7280_0000, wide, c, k)
            }) | direct_rd;
            n += 1;
        }
        if n == 0 {
            out[0] = (if neg {
                movw(0x9280_0000, 0x1280_0000, wide, 0, 0)
            } else {
                movw(0xD280_0000, 0x5280_0000, wide, 0, 0)
            }) | direct_rd;
            n = 1;
        }
        if direct_rd != 0 {
            if (op.flags & FLAG_REG_ONLY_D) == 0 {
                let s = match op.ty {
                    0 => 0,
                    1 => 1,
                    2 | 5 => 2,
                    _ => 3,
                };
                if (op.d & ((1 << s) - 1)) != 0 || (op.d >> s) >= 4096 {
                    bad = true;
                }
                out[n] = 0x3900_03E0 | (s << 30) | ((op.d >> s) << 10) | direct_rd;
            }
        } else {
            if !skip_store {
                let s = match op.ty {
                    0 => 0,
                    1 => 1,
                    2 | 5 => 2,
                    _ => 3,
                };
                if (op.d & ((1 << s) - 1)) != 0 || (op.d >> s) >= 4096 {
                    bad = true;
                }
                out[n] = 0x3900_0000 | (s << 30) | ((op.d >> s) << 10) | (31 << 5);
                n += 1;
            }
            if mov_d != 0 {
                out[n] = mov_d;
            }
        }
    } else if op.code == OP_COPYN || op.code == OP_MEMCPY {
        match copyn_fast_kind(op) {
            1 => {
                out[0] = 0xB940_03E0 | ((op.a >> 2) << 10);
                out[1] = 0xB900_03E0 | ((op.d >> 2) << 10);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            2 => {
                out[0] = 0xF940_03E0 | ((op.a >> 3) << 10);
                out[1] = 0xF900_03E0 | ((op.d >> 3) << 10);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            3 => {
                out[0] = 0x3DC0_03E0 | ((op.a >> 4) << 10);
                out[1] = 0x3D80_03E0 | ((op.d >> 4) << 10);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            4 => {
                out[0] = 0xA940_07E0 | ((op.a >> 3) << 15);
                out[1] = 0xA900_07E0 | ((op.d >> 3) << 15);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            5 => {
                out[0] = 0xA940_07E0 | ((op.a >> 3) << 15);
                out[1] = 0xF940_03E2 | (((op.a + 16) >> 3) << 10);
                out[2] = 0xA900_07E0 | ((op.d >> 3) << 15);
                out[3] = 0xF900_03E2 | (((op.d + 16) >> 3) << 10);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            6 => {
                out[0] = 0xAD40_07E0 | ((op.a >> 4) << 15);
                out[1] = 0xAD00_07E0 | ((op.d >> 4) << 15);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            7 => {
                out[0] = 0x3940_03E0 | (op.a << 10);
                out[1] = 0x3900_03E0 | (op.d << 10);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            8 => {
                out[0] = 0x7940_03E0 | ((op.a >> 1) << 10);
                out[1] = 0x7900_03E0 | ((op.d >> 1) << 10);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            9 => {
                out[0] = 0x7940_03E0 | ((op.a >> 1) << 10);
                out[1] = 0x3940_03E1 | ((op.a + 2) << 10);
                out[2] = 0x7900_03E0 | ((op.d >> 1) << 10);
                out[3] = 0x3900_03E1 | ((op.d + 2) << 10);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            10 => {
                out[0] = 0xF940_03E0 | ((op.a >> 3) << 10);
                out[1] = 0xB940_03E1 | (((op.a + 8) >> 2) << 10);
                out[2] = 0xF900_03E0 | ((op.d >> 3) << 10);
                out[3] = 0xB900_03E1 | (((op.d + 8) >> 2) << 10);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            11 => {
                out[0] = 0xA940_07E0 | ((op.a >> 3) << 15);
                out[1] = 0xA940_0FE2 | (((op.a + 16) >> 3) << 15);
                out[2] = 0xA900_07E0 | ((op.d >> 3) << 15);
                out[3] = 0xA900_0FE2 | (((op.d + 16) >> 3) << 15);
                return OpStatus { no_stencil: false, bad, bad_id };
            }
            _ => {}
        }
        let n = op.b;
        let (dst_r, src_r, mut k) = if op.code == OP_COPYN {
            if op.a >= 4096 || op.d >= 4096 {
                bad = true;
            }
            out[0] = 0x9100_03E0 | (op.d << 10) | 9;
            out[1] = 0x9100_03E0 | (op.a << 10) | 10;
            (9u32, 10u32, 2usize)
        } else {
            if (op.d & 7) != 0 || (op.a & 7) != 0 || op.d >= 32768 || op.a >= 32768 {
                bad = true;
            }
            let mut k = 0usize;
            let dst_r = if skip_first == 1 {
                0u32
            } else {
                out[k] = if skip_first == 3 {
                    0xAA00_03E9
                } else {
                    0xF940_0000 | ((op.d >> 3) << 10) | (31 << 5) | 9
                };
                k += 1;
                9u32
            };
            let src_r = if skip_first == 2 {
                0u32
            } else {
                out[k] = if skip_first == 3 {
                    0xAA00_03EA
                } else {
                    0xF940_0000 | ((op.a >> 3) << 10) | (31 << 5) | 10
                };
                k += 1;
                10u32
            };
            (dst_r, src_r, k)
        };
        let q32 = n >> 5;
        if q32 >= 4 {
            out[k] = 0xD280_000B | ((q32 & 0xFFFF) << 5);
            k += 1;
            if q32 >= 65536 {
                out[k] = 0xF2A0_000B | (((q32 >> 16) & 0xFFFF) << 5);
                k += 1;
            }
            out[k] = 0xACC1_0400 | (src_r << 5);     // ldp q0, q1, [src_r], #32
            out[k + 1] = 0xAC81_0400 | (dst_r << 5); // stp q0, q1, [dst_r], #32
            out[k + 2] = 0xF100_056B;                // subs x11, x11, #1
            out[k + 3] = 0x54FF_FFA1;                // b.ne -12
            k += 4;
        } else {
            for _ in 0..q32 {
                out[k] = 0xACC1_0400 | (src_r << 5);
                out[k + 1] = 0xAC81_0400 | (dst_r << 5);
                k += 2;
            }
        }
        let mut o = 0u32;
        if ((n >> 4) & 1) != 0 {
            out[k] = 0x3DC0_0000 | (src_r << 5); // ldr q0, [src_r]
            out[k + 1] = 0x3D80_0000 | (dst_r << 5); // str q0, [dst_r]
            k += 2;
            o = 16;
        }
        for s in (0..=3u32).rev() {
            if ((n >> s) & 1) != 0 {
                let imm = (o >> s) & 0xFFF;
                if (o >> s) >= 4096 {
                    bad = true;
                }
                out[k] = (0x3940_0001 | (s << 30)) | (imm << 10) | (src_r << 5);
                out[k + 1] = (0x3900_0001 | (s << 30)) | (imm << 10) | (dst_r << 5);
                k += 2;
                o += 1 << s;
            }
        }
    } else if op.code == OP_RAW_A64 {
        let start = op.a as usize;
        let len = op.b as usize;
        if start.saturating_add(len) > x.raw_a64.len() || len > out.len() {
            bad_id = true;
        } else {
            out[..len].copy_from_slice(&x.raw_a64[start..start + len]);
        }
    } else {
        if id == NO_STENCIL {
            return OpStatus { no_stencil: true, bad: false, bad_id: false };
        }
        let drw = direct_reg_words(op, id);
        if drw != NO_DIRECT {
            let need_store = cache_reg(unpack_fd(op.flags)) != 0
                && (op.flags & FLAG_REG_ONLY_D) == 0
                && op.code != OP_STORE_IDX
                && op.code != OP_CALLIND;
            if drw == 1 {
                if op.code == OP_JMPNZ || op.code == OP_JMPZ {
                    let v = x.src_value(S_BLOCK_B as u32, op, pc0).unwrap_or_else(|| {
                        bad_id = true;
                        0
                    });
                    out[0] = patch_word(direct_reg_word0(op), K_B19 as u32, v, pc0, &mut bad);
                } else if need_store {
                    out[0] = direct_reg_store(op);
                } else {
                    out[0] = direct_reg_word0(op);
                }
            } else if drw == 2 {
                if op.code == OP_JMPNZ || op.code == OP_JMPZ {
                    let v = x.src_value(S_BLOCK_B as u32, op, pc0).unwrap_or_else(|| {
                        bad_id = true;
                        0
                    });
                    out[0] = direct_reg_word0(op);
                    out[1] = patch_word(0x1400_0000, K_B26 as u32, v, pc0 + 4, &mut bad);
                } else if (OP_JMP_EQ..=OP_JMP_SLE).contains(&op.code) {
                    let v = x.src_value(S_BLOCK_D as u32, op, pc0).unwrap_or_else(|| {
                        bad_id = true;
                        0
                    });
                    out[0] = direct_reg_word0(op);
                    out[1] = patch_word(direct_reg_jmp_bcond_short(op.code), K_B19 as u32, v, pc0 + 4, &mut bad);
                } else if (OP_ICMP_EQ..=OP_ICMP_SLE).contains(&op.code) {
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_icmp_cset(op);
                } else if op.code == OP_SELECT {
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_select_csel(op);
                } else {
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_store(op);
                }
            } else if drw == 3 {
                if (OP_JMP_EQ..=OP_JMP_SLE).contains(&op.code) {
                    let v = x.src_value(S_BLOCK_D as u32, op, pc0).unwrap_or_else(|| {
                        bad_id = true;
                        0
                    });
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_jmp_bcond(op.code);
                    out[2] = patch_word(0x1400_0000, K_B26 as u32, v, pc0 + 8, &mut bad);
                } else if op.code == OP_SELECT {
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_select_csel(op);
                    out[2] = direct_reg_store(op);
                } else {
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_icmp_cset(op);
                    out[2] = direct_reg_store(op);
                }
            } else if drw == 4 {
                let s = op.ty as u32;
                out[0] = direct_reg_word0(op);
                out[1] = direct_reg_ovf_cset(op.code);
                out[2] = 0x3900_03E0 | (s << 30) | ((op.d >> s) << 10);
                out[3] = 0x3900_03E3 | ((op.d + (1u32 << s)) << 10);
            }
            return OpStatus { no_stencil: false, bad, bad_id };
        }
        let skip_w0 = (skip_first & 1) as usize;
        let skip_w1 = ((skip_first >> 1) & 1) as usize;
        let skip_w2 = ((skip_first >> 2) & 1) as usize;
        let fwd_w3 = (skip_first & 8) != 0;
        let fwd_x9_d = (skip_first & 16) != 0;
        let n_skip = skip_w0 + skip_w1 + skip_w2;
        let skip_st = usize::from(skip_store);
        let b = &x.t.blob;
        let (info0, info1) = x.t.info(id);
        let (rep_w0, rep_w1, rep_w2) = x.t.cache_replacements(op, info1);
        let nw = ((info0 >> 16) & 0xFF) as usize;
        let end_w = nw - skip_st;
        let nh = (info0 >> 24) as usize;
        let sw = b[4] as usize + (info0 & 0xFFFF) as usize;
        let body_len = if mov_b != 0 {
            out[0] = mov_b;
            if end_w >= 2 {
                out[1] = if rep_w0 != 0 { rep_w0 } else { b[sw] };
            }
            if end_w >= 3 {
                out[2] = if rep_w2 != 0 { rep_w2 } else { b[sw + 2] };
                out[3..end_w].copy_from_slice(&b[sw + 3..sw + end_w]);
            }
            end_w
        } else if fwd_x9 {
            out[0] = 0xAA00_03E9;
            if end_w >= 2 {
                out[1] = if rep_w1 != 0 { rep_w1 } else { b[sw + 1] };
            }
            if end_w >= 3 {
                out[2] = if rep_w2 != 0 { rep_w2 } else { b[sw + 2] };
                out[3..end_w].copy_from_slice(&b[sw + 3..sw + end_w]);
            }
            end_w
        } else {
            let mut out_i = 0usize;
            for wi in 0..end_w {
                if (wi == 0 && skip_w0 != 0) || (wi == 1 && skip_w1 != 0) || (wi == 2 && skip_w2 != 0) {
                    continue;
                }
                out[out_i] = if wi == 0 && rep_w0 != 0 {
                    rep_w0
                } else if wi == 1 && rep_w1 != 0 {
                    rep_w1
                } else if wi == 2 && rep_w2 != 0 {
                    rep_w2
                } else {
                    b[sw + wi]
                };
                out_i += 1;
            }
            out_i
        };
        let hs = b[5] as usize + (info1 & 0xFFFF) as usize;
        for &h in &b[hs..hs + nh] {
            let wi = (h & 0xFF) as usize;
            if wi >= end_w {
                continue;
            }
            let dst_i = if mov_b != 0 {
                if end_w == 1 || wi == 1 || (wi == 0 && rep_w0 != 0) || (wi == 2 && rep_w2 != 0) {
                    continue;
                }
                if wi == 0 { 1 } else { wi }
            } else if fwd_x9 {
                if wi == 0 || (wi == 1 && rep_w1 != 0) || (wi == 2 && rep_w2 != 0) {
                    continue;
                }
                wi
            } else {
                if (wi == 0 && (skip_w0 != 0 || rep_w0 != 0))
                    || (wi == 1 && (skip_w1 != 0 || rep_w1 != 0))
                    || (wi == 2 && (skip_w2 != 0 || rep_w2 != 0))
                {
                    continue;
                }
                wi - if wi > 0 { skip_w0 } else { 0 }
                    - if wi > 1 { skip_w1 } else { 0 }
                    - if wi > 2 { skip_w2 } else { 0 }
            };
            let kind = (h >> 8) & 0xFF;
            let src = (h >> 16) & 0xFF;
            // (As `cg_emit`: a bad id is reported, and its value is 0.)
            let v = x.src_value(src, op, pc0).unwrap_or_else(|| {
                bad_id = true;
                0
            });
            out[dst_i] = patch_word(out[dst_i], kind, v, pc0 + 4 * dst_i as u64, &mut bad);
        }
        let is_mem_x9 = matches!(op.code, OP_LOAD | OP_LOAD_IDX | OP_STORE | OP_STORE_IDX);
        if is_mem_x9 {
            let x9_reg = skip_x9_base_reg(op);
            let rn_mask = !0x3E0u32;
            let base_r = if x9_reg != 0 { x9_reg } else { 0 };
            let rn_bits = base_r << 5;
            match op.code {
                OP_LOAD => {
                    if skip_w0 != 0 {
                        out[0] = (out[0] & rn_mask) | rn_bits;
                        if op.ty == TY_I128 {
                            out[1] = (out[1] & rn_mask) | rn_bits;
                        }
                    }
                }
                OP_LOAD_IDX => {
                    let rb_idx = load_idx_cache_reg(op);
                    let dst2 = 2 - skip_w0 - skip_w1;
                    if skip_w0 != 0 {
                        out[dst2] = (out[dst2] & rn_mask) | rn_bits;
                    }
                    if rb_idx != 0 {
                        out[dst2] = (out[dst2] & !(31u32 << 16)) | (rb_idx << 16);
                    }
                }
                OP_STORE => {
                    if op.ty == TY_I128 {
                        if x9_reg != 0 {
                            out[2] = (out[2] & rn_mask) | rn_bits;
                            out[3] = (out[3] & rn_mask) | rn_bits;
                        }
                    } else {
                        let ra_st = store_val_cache_reg(op);
                        let dst2 = 2 - skip_w0 - skip_w1;
                        if skip_w0 != 0 {
                            out[dst2] = (out[dst2] & rn_mask) | rn_bits;
                        }
                        if ra_st != 0 {
                            out[dst2] |= ra_st;
                        } else if fwd_x9_d {
                            out[0] |= 1;
                            out[1] |= 1;
                        }
                    }
                }
                OP_STORE_IDX => {
                    let ra_st = store_val_cache_reg(op);
                    let ri_st = store_idx_cache_reg(op);
                    let dst3 = 3 - n_skip;
                    if skip_w0 != 0 {
                        out[dst3] = (out[dst3] & rn_mask) | rn_bits;
                    }
                    if ri_st != 0 {
                        out[dst3] = (out[dst3] & !(31u32 << 16)) | (ri_st << 16);
                    }
                    if ra_st != 0 {
                        out[body_len - 1] |= ra_st;
                    } else if fwd_x9_d {
                        out[0] |= 1;
                        out[body_len - 1] |= 1;
                    }
                }
                _ => {}
            }
        } else {
            let ra_p = patch_ra_reg(op, info1);
            let rb_p = patch_rb_reg(op, info1);
            if ra_p != 0 || rb_p != 0 {
                let op_wi = if ((info1 >> 22) & 7) != 0 { 2usize } else { 1usize };
                let op_dst = op_wi - skip_w0 - if op_wi > 1 { skip_w1 } else { 0 };
                if ra_p != 0 {
                    if ((out[op_dst] >> 5) & 31) == 0 {
                        out[op_dst] |= ra_p << 5;
                    } else {
                        out[op_dst] |= ra_p << 16;
                    }
                }
                if rb_p != 0 {
                    out[op_dst] = (out[op_dst] & !(31u32 << 16)) | (rb_p << 16);
                }
            } else if fwd_w3 {
                out[0] |= 3u32;
            }
        }
        let patch_rd = mov_d != 0
            && ((info1 >> 29) & 1) != 0
            && (if skip_st != 0 { body_len >= 1 } else { body_len >= 2 });
        if patch_rd {
            let rd = cache_reg(unpack_fd(op.flags));
            out[body_len - 1] |= rd;
            if skip_st == 0 {
                out[body_len - 2] |= rd;
            }
        } else if mov_d != 0 {
            out[body_len] = mov_d;
        }
    }
    OpStatus { no_stencil: false, bad, bad_id }
}
