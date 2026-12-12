//! The twin's micro-instructions: one `FuncBuilder` or `Fx` helper call each (`prog::op::OP` and after).

use super::{Mach, ZST_D, d_base, d_has_meta, d_tag, pl_d, reach, sc_d, tsize};
use crate::flat::prog::{Desc, NONE, desc, op, status};
use concorde_codegen::opcodes::*;

const EMPTY: Desc = [desc::EMPTY, 0, 0, 0];

#[inline]
fn blk_d(b: u32) -> Desc {
    [desc::EMPTY, b, 0, 0]
}

impl Mach<'_> {
    /// `FuncBuilder::pair_slot`: a slot for `(value, flag)`, the flag within byte reach.
    pub(super) fn pair_slot(&mut self, ty: u32) -> u32 {
        let o = self.slot_bytes(tsize(ty) + 1, tsize(ty));
        if o + tsize(ty) + 1 > 4096 {
            self.fail(status::OUT_OF_REACH);
        }
        o
    }

    /// `Fx::int_conv` of slot `s`.
    pub(super) fn int_conv(&mut self, s: u32, from: u32, to: u32, signed: bool) -> u32 {
        if from == to || (from == TY_I64 as u32 && to == TY_I64 as u32) {
            return s;
        }
        if tsize(to) < tsize(from) && s + tsize(to) > reach(to) {
            return self.ld(&pl_d(desc::FR, s, 0, NONE), to);
        }
        let d = self.slot(to);
        if tsize(to) > tsize(from) {
            self.op(if signed { OP_SEXT } else { OP_ZEXT }, to, from, d, s, 0);
        } else {
            self.op(OP_TRUNC, to, 0, d, s, 0);
        }
        d
    }

    /// One micro-instruction; `v(k)` is operand `k` as an earlier instruction's entry.
    pub(super) fn micro(&mut self, opc: u32, w: &[u32], vals: &[Desc], i: usize) -> Desc {
        let v = |k: usize| -> Desc {
            let x = w[k] as usize;
            if x < i { vals[x] } else { EMPTY }
        };
        match opc {
            op::OP => {
                let mut o = [w[3], w[4], w[5]];
                for (k, x) in o.iter_mut().enumerate() {
                    if w[6] & (1 << k) != 0 {
                        *x = v(3 + k)[1];
                    }
                }
                self.op(w[0] as u8, w[1], w[2], o[0], o[1], o[2]);
                EMPTY
            }
            op::TMP => sc_d(self.slot(w[0]), w[0]),
            op::SC => {
                let x = v(0);
                sc_d(self.sc(&x, w[1]), w[1])
            }
            op::LD => {
                let p = v(0);
                sc_d(self.ld(&p, w[1]), w[1])
            }
            op::ST => {
                let (p, x) = (v(0), v(2));
                self.st(&p, w[1], x[1]);
                EMPTY
            }
            op::BLK => blk_d(self.new_block()),
            op::PLACE => {
                self.place(v(0)[1]);
                EMPTY
            }
            op::BLOCK => {
                let b = self.new_block();
                self.place(b);
                blk_d(b)
            }
            op::GOTO => {
                self.br(v(0)[1]);
                self.block();
                EMPTY
            }
            op::ENTER => {
                let b = v(0)[1];
                self.br(b);
                self.place(b);
                EMPTY
            }
            op::PAIR => sc_d(self.pair_slot(w[0]), w[0]),
            op::FLAG => sc_d(v(0)[1] + tsize(w[1]), TY_I8 as u32),
            op::INT_CONV => {
                let x = v(0);
                if d_tag(&x) != desc::SC {
                    self.fail(status::BAD_OPERAND);
                    return ZST_D;
                }
                sc_d(self.int_conv(x[1], w[1], w[2], w[3] != 0), w[2])
            }
            op::GADDR => {
                let d = self.slot(TY_PTR as u32);
                self.op(OP_GLOBALADDR, TY_PTR as u32, w[1], d, w[0], 0);
                sc_d(d, TY_PTR as u32)
            }
            op::FIELD => {
                let p = v(0);
                let meta = if w[2] != 0 && d_has_meta(&p) { p[3] } else { NONE };
                pl_d(d_base(&p), p[1], p[2] + w[1], meta)
            }
            op::FAT => {
                let (a, m) = (v(0), v(1));
                let f = self.obj(16, 8);
                self.st(&f, TY_PTR as u32, a[1]);
                let f8 = [f[0], f[1], f[2] + 8, f[3]];
                self.st(&f8, TY_I64 as u32, m[1]);
                f
            }
            op::META => sc_d(v(0)[3], TY_I64 as u32),
            _ => {
                self.fail(status::BAD_OPCODE);
                ZST_D
            }
        }
    }
}
