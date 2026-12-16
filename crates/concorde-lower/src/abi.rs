//! The internal calling convention (our own, `LOWER.md`): every value of at most 8 bytes travels as one 64-bit word
//! (raw bytes), at most 16 bytes as an `I128` (two registers), anything larger by pointer to a caller-made copy;
//! results larger than 16 bytes use a hidden first pointer argument (sret); zero-sized values are dropped.

use crate::ty::TL;
use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::builder_ext::{Place, arg_places};
use concorde_codegen::ir::{FuncId, Slot};
use concorde_codegen::opcodes::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Abi {
    Zst,
    W8,
    W16,
    Ind,
}

impl Abi {
    pub fn of(t: &TL) -> Abi {
        match t.size {
            0 => Abi::Zst,
            1..=8 => Abi::W8,
            9..=16 => Abi::W16,
            _ => Abi::Ind,
        }
    }
}

/// Internal argument placement parameterized by target architecture:
/// - AArch64 (`!is_x86`): 8 GPR arg regs (`x0..x7`), identical to `concorde_codegen::builder_ext::arg_places`.
/// - x86_64 (`is_x86`): 6 GPR arg regs (`0..=5`: `rdi, rsi, rdx, rcx, r8, r9`); a 16-byte `TY_I128` at `k == 5`
///   spills both words together to the stack without consuming `r9` (`k = 5`).
pub fn arg_places_for(is_x86: bool, tys: &[u8]) -> (Vec<Place>, u32) {
    if !is_x86 {
        return arg_places(tys);
    }
    let (mut k, mut off) = (0u32, 0u32);
    let mut v = Vec::with_capacity(tys.len());
    for &ty in tys {
        let w = if ty == TY_I128 { 2 } else { 1 };
        if k + w <= 6 {
            v.push(Place::Reg(k as u8));
            k += w;
        } else {
            if w == 1 {
                k = 6;
            }
            v.push(Place::Stack(off));
            off += 8 * w;
        }
    }
    (v, off)
}

/// Emits internal-convention argument moves (`OP_ARG` `0..=5` + `OP_ARGSTK`) on `x86_64`.
fn emit_args_x86(b: &mut FuncBuilder<'_>, args: &[(u8, Slot)]) {
    let tys: Vec<u8> = args.iter().map(|a| a.0).collect();
    let (places, stack) = arg_places_for(true, &tys);
    assert!(
        stack <= crate::fx::OUT_ARGS_X86,
        "call needs {stack} B of outgoing stack arguments, {} reserved",
        crate::fx::OUT_ARGS_X86
    );
    for (&(ty, s), pl) in args.iter().zip(places) {
        match pl {
            Place::Reg(k) => {
                if ty == TY_I128 {
                    b.op(OP_ARG, TY_I64, k as u16, 0, s, 0);
                    b.op(OP_ARG, TY_I64, (k + 1) as u16, 0, s + 8, 0);
                } else {
                    b.op(OP_ARG, ty, k as u16, 0, s, 0);
                }
            }
            Place::Stack(off) => {
                if ty == TY_I128 {
                    b.op(OP_ARGSTK, TY_I64, 0, 0, s, off);
                    b.op(OP_ARGSTK, TY_I64, 0, 0, s + 8, off + 8);
                } else {
                    b.op(OP_ARGSTK, ty, 0, 0, s, off);
                }
            }
        }
    }
}

fn result_slot_x86(b: &mut FuncBuilder<'_>, ret: Option<u8>) -> Option<Slot> {
    ret.map(|ty| {
        let d = b.slot(ty);
        if ty == TY_I128 {
            b.op(OP_RETVAL, TY_I64, 0, d, 0, 0);
            b.op(OP_RETVAL, TY_I64, 1, d + 8, 0, 0);
        } else {
            b.op(OP_RETVAL, ty, 0, d, 0, 0);
        }
        d
    })
}

/// Receives internal-convention parameters into new slots (`0..=7` on AArch64, `0..=5` on x86_64).
pub fn emit_params_for(b: &mut FuncBuilder<'_>, is_x86: bool, tys: &[u8]) -> Vec<Slot> {
    if !is_x86 {
        return b.params(tys);
    }
    let (places, _) = arg_places_for(true, tys);
    let slots: Vec<Slot> = tys.iter().map(|&t| b.slot(t)).collect();
    for (i, (&ty, pl)) in tys.iter().zip(&places).enumerate() {
        if let Place::Reg(k) = *pl {
            if ty == TY_I128 {
                b.op(OP_PARAM, TY_I64, k as u16, slots[i], 0, 0);
                b.op(OP_PARAM, TY_I64, (k + 1) as u16, slots[i] + 8, 0, 0);
            } else {
                b.op(OP_PARAM, ty, k as u16, slots[i], 0, 0);
            }
        }
    }
    for (i, (&ty, pl)) in tys.iter().zip(&places).enumerate() {
        if let Place::Stack(off) = *pl {
            if ty == TY_I128 {
                b.op(OP_PARAMSTK, TY_I64, 0, slots[i], 16 + off, 0);
                b.op(OP_PARAMSTK, TY_I64, 0, slots[i] + 8, 24 + off, 0);
            } else {
                b.op(OP_PARAMSTK, ty, 0, slots[i], 16 + off, 0);
            }
        }
    }
    slots
}

/// Emits a direct internal-convention call (`0..=7` regs on AArch64, `0..=5` regs on x86_64).
pub fn emit_call_for(b: &mut FuncBuilder<'_>, is_x86: bool, f: FuncId, args: &[(u8, Slot)], ret: Option<u8>) -> Option<Slot> {
    if !is_x86 {
        return b.call(f, args, ret);
    }
    emit_args_x86(b, args);
    b.op(OP_CALL, TY_I64, 0, 0, f.0, b.unwind);
    result_slot_x86(b, ret)
}

/// Emits an indirect internal-convention call (`0..=7` regs on AArch64, `0..=5` regs on x86_64).
pub fn emit_call_ind_for(b: &mut FuncBuilder<'_>, is_x86: bool, ptr: Slot, args: &[(u8, Slot)], ret: Option<u8>) -> Option<Slot> {
    if !is_x86 {
        return b.call_ind(ptr, args, ret);
    }
    emit_args_x86(b, args);
    b.op(OP_CALLIND, TY_I64, 0, 0, ptr, b.unwind);
    result_slot_x86(b, ret)
}

/// Emits a direct internal-convention tail call (all args in regs `0..=7` on AArch64, `0..=5` on x86_64).
pub fn emit_tail_call_for(b: &mut FuncBuilder<'_>, is_x86: bool, f: FuncId, args: &[(u8, Slot)]) {
    if !is_x86 {
        b.tail_call(f, args);
        return;
    }
    emit_args_x86(b, args);
    b.op(OP_TAILCALL, TY_I64, 0, 0, f.0, 0);
}

/// Emits an indirect internal-convention tail call.
pub fn emit_tail_call_ind_for(b: &mut FuncBuilder<'_>, is_x86: bool, ptr: Slot, args: &[(u8, Slot)]) {
    if !is_x86 {
        b.tail_call_ind(ptr, args);
        return;
    }
    emit_args_x86(b, args);
    b.op(OP_TAILCALLIND, TY_I64, 0, 0, ptr, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x86_64_arg_places_caps_at_6_gprs_and_spills_i128_without_consuming_r9() {
        // 5 i64s occupy regs 0..=4 (`rdi..r8`); an i128 does not fit in (5,6) so it spills to stack[0..16]
        // without consuming reg 5 (`r9`), allowing a subsequent i64 to take reg 5!
        let tys = [TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I128, TY_I64, TY_I64];
        let (pl, stk) = arg_places_for(true, &tys);
        assert_eq!(
            pl,
            vec![
                Place::Reg(0),
                Place::Reg(1),
                Place::Reg(2),
                Place::Reg(3),
                Place::Reg(4),
                Place::Stack(0),
                Place::Reg(5),
                Place::Stack(16),
            ]
        );
        assert_eq!(stk, 24);
    }
}
