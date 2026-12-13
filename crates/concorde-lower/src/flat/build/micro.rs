//! The walk's side of emission: `FuncBuilder` and the `Fx` helpers over it as micro-instructions, and the kind of value
//! each instruction makes (`vk`), as emission will derive it.

use super::{B, Fb, O, bail};
use crate::flat::prog::{NO_SC, op};
use concorde_codegen::cpu::StencilCheck;
use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;

/// Kinds of values (what emission's descriptors will be): nothing, zero-sized, a scalar, a place (with its metadata).
pub(super) mod vk {
    pub const EMPTY: u8 = 0;
    pub const ZST: u8 = 1;
    pub const SC: u8 = 2;
    pub const PL: u8 = 3;
    pub const META: u8 = 4;
}

impl Fb<'_, '_, '_> {
    /// The kind of value instruction `opc` makes (`vk`), as emission derives it from its operands' kinds; where the
    /// lowerer fails on its operands' values (a fat pointer not in memory, a scalar wanted from a zero-sized value),
    /// the walk stops, and the lowerer makes the function the stub it makes.
    pub(super) fn value_kind(&self, opc: u32, w: &[u32]) -> B<u8> {
        let k = |i: usize| self.sc.kinds.get(w[i] as usize).copied().unwrap_or(vk::EMPTY);
        Ok(match opc {
            op::PARAM_PL | op::OBJ | op::V_PLACE | op::FAT => vk::PL,
            op::CONST | op::TMP | op::LD | op::GADDR | op::PAIR | op::FLAG | op::INT_CONV => vk::SC,
            op::SC => {
                if k(0) == vk::ZST {
                    return Err(bail!());
                }
                vk::SC
            }
            op::LOAD_V | op::UNDEF => {
                let (size, sc) = if opc == op::LOAD_V { (w[1], w[2]) } else { (w[0], w[2]) };
                if size == 0 {
                    vk::ZST
                } else if sc != NO_SC {
                    vk::SC
                } else if opc == op::LOAD_V {
                    k(0)
                } else {
                    vk::PL
                }
            }
            op::BORROW => {
                if k(0) & vk::META != 0 {
                    vk::PL
                } else {
                    vk::SC
                }
            }
            op::DEREF => {
                let x = k(0);
                if w[1] != 0 {
                    if x & 3 != vk::PL {
                        return Err(bail!());
                    }
                    vk::PL | vk::META
                } else {
                    if x == vk::ZST {
                        return Err(bail!());
                    }
                    vk::PL
                }
            }
            op::FIELD => vk::PL | if w[2] != 0 { k(0) & vk::META } else { 0 },
            op::META => vk::SC,
            op::CALL | op::CALL_IND => {
                let n = w[5] as usize;
                for j in 0..n {
                    if matches!(crate::flat::twin::abi_of(w[7 + 3 * j]), 1 | 2) && k(6 + 3 * j) == vk::ZST {
                        return Err(bail!());
                    }
                }
                match (w[4] != 0, crate::flat::twin::abi_of(w[1])) {
                    (true, _) | (_, 0) => vk::ZST,
                    (_, 3) => vk::PL,
                    _ if w[3] != NO_SC => vk::SC,
                    _ => vk::PL,
                }
            }
            op::ZST => vk::ZST,
            _ => vk::EMPTY,
        })
    }

    /// `Fx::konst` (not 128-bit).
    pub(super) fn konst(&mut self, ty: u8, v: u64) -> B<u32> {
        if ty == TY_I128 {
            return Err(bail!());
        }
        self.ins(op::CONST, &[ty as u32, v as u32, (v >> 32) as u32], 16)
    }

    pub(super) fn tmp(&mut self, ty: u8) -> B<u32> {
        self.ins(op::TMP, &[ty as u32], 16)
    }

    /// `FuncBuilder::op`; an op without a stencil stops the walk (the lowerer makes that function a stub).
    pub(super) fn op(&mut self, code: u8, ty: u8, flags: u16, d: O, a: O, b: O) -> B<()> {
        let lit = |o: O| if let O::L(x) = o { x } else { 0 };
        let probe = Op { code, ty, flags, d: lit(d), a: lit(a), b: lit(b) };
        if !matches!(code, OP_CONST | OP_COPYN | OP_MEMCPY)
            && self.sc.stencils.get_or_insert_with(StencilCheck::new).first_missing(&[probe]).is_some()
        {
            return Err(bail!());
        }
        let (mut w, mut mask) = ([code as u32, ty as u32, flags as u32, 0, 0, 0, 0], 0);
        for (j, o) in [d, a, b].into_iter().enumerate() {
            w[3 + j] = match o {
                O::I(i) => {
                    mask |= 1 << j;
                    i
                }
                O::L(x) => x,
            };
        }
        w[6] = mask;
        self.ins(op::OP, &w, 0)?;
        Ok(())
    }

    /// `d = a <code> b` into a fresh slot of `ty` (`bin_new`).
    pub(super) fn bin_new(&mut self, code: u8, ty: u8, a: u32, b: u32) -> B<u32> {
        let d = self.tmp(ty)?;
        self.op(code, ty, 0, O::I(d), O::I(a), O::I(b))?;
        Ok(d)
    }

    pub(super) fn copy(&mut self, ty: u8, d: u32, a: u32) -> B<()> {
        self.op(OP_COPY, ty, 0, O::I(d), O::I(a), O::L(0))
    }

    pub(super) fn new_block(&mut self) -> B<u32> {
        self.ins(op::BLK, &[], 0)
    }

    pub(super) fn place(&mut self, b: u32) -> B<()> {
        self.ins(op::PLACE, &[b], 0).map(|_| ())
    }

    pub(super) fn goto(&mut self, b: u32) -> B<()> {
        self.ins(op::GOTO, &[b], 0).map(|_| ())
    }

    pub(super) fn enter(&mut self, b: u32) -> B<()> {
        self.ins(op::ENTER, &[b], 0).map(|_| ())
    }

    pub(super) fn jmp_cmp(&mut self, code: u8, ty: u8, a: u32, b: u32, target: u32) -> B<()> {
        self.op(code, ty, 0, O::I(target), O::I(a), O::I(b))
    }

    pub(super) fn jmp_nz(&mut self, c: u32, target: u32) -> B<()> {
        self.op(OP_JMPNZ, TY_I8, 0, O::L(0), O::I(c), O::I(target))
    }

    pub(super) fn jmp_z(&mut self, c: u32, target: u32) -> B<()> {
        self.op(OP_JMPZ, TY_I8, 0, O::L(0), O::I(c), O::I(target))
    }

    /// `if c goto t else goto f`, then a fresh block (`Fx::branch`).
    pub(super) fn branch(&mut self, c: u32, t: u32, f: u32) -> B<()> {
        self.jmp_nz(c, t)?;
        self.op(OP_BR, TY_I8, 0, O::L(0), O::I(f), O::L(0))?;
        self.ins(op::BLOCK, &[], 0).map(|_| ())
    }

    pub(super) fn ld(&mut self, p: u32, ty: u8) -> B<u32> {
        self.ins(op::LD, &[p, ty as u32], 32)
    }

    pub(super) fn st(&mut self, p: u32, ty: u8, v: u32) -> B<()> {
        self.ins(op::ST, &[p, ty as u32, v], 16).map(|_| ())
    }

    /// `Fx::sc`: the scalar slot of a value of IR type `ty`.
    pub(super) fn sc(&mut self, v: u32, ty: u32) -> B<u32> {
        self.ins(op::SC, &[v, ty], 32)
    }
}
