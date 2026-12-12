//! The calls and returns of the twin (`call.rs`, `expr_ctl.rs` of the lowerer).

use super::{MAX_ARGS, Mach, OUT_ARGS, ZST_D, abi_of, d_tag, d_ty, pl_d, reach, sc_d, tsize};
use crate::flat::prog::{Desc, NO_SC, NONE, desc, status};
use concorde_codegen::opcodes::*;

impl Mach<'_> {
    pub(super) fn word(&mut self, v: &Desc, size: u32) -> u32 {
        match d_tag(v) {
            desc::SC if size == 8 && d_ty(v) != TY_I128 as u32 => v[1],
            desc::SC => {
                let w = self.slot(TY_I64 as u32);
                let z = self.konst(TY_I64 as u32, 0);
                self.copy_op(TY_I64 as u32, w, z);
                self.st(&pl_d(desc::FR, w, 0, NONE), d_ty(v), v[1]);
                w
            }
            desc::PL => {
                let w = self.slot(TY_I64 as u32);
                let z = self.konst(TY_I64 as u32, 0);
                self.copy_op(TY_I64 as u32, w, z);
                self.copy(&pl_d(desc::FR, w, 0, NONE), v, size);
                w
            }
            _ => {
                self.fail(status::BAD_OPERAND);
                0
            }
        }
    }

    pub(super) fn dword(&mut self, v: &Desc, size: u32) -> u32 {
        if d_tag(v) == desc::SC && d_ty(v) == TY_I128 as u32 {
            return v[1];
        }
        let w = self.slot(TY_I128 as u32);
        let z = self.konst(TY_I64 as u32, 0);
        self.copy_op(TY_I64 as u32, w, z);
        self.copy_op(TY_I64 as u32, w + 8, z);
        let dst = pl_d(desc::FR, w, 0, NONE);
        match d_tag(v) {
            desc::SC => self.st(&dst, d_ty(v), v[1]),
            desc::PL => self.copy(&dst, v, size),
            _ => self.fail(status::BAD_OPERAND),
        }
        w
    }

    /// `FuncBuilder::args` and `call` (or `call_ind` with the pointer in slot `ind`): the arguments by `arg_places`,
    /// the call, the result register's slot.
    pub(super) fn call_op(&mut self, fid: u32, ind: Option<u32>, tys: &[u32], slots: &[u32], rty: u32) -> u32 {
        let (mut k, mut off) = (0u32, 0u32);
        for i in 0..tys.len() {
            self.steps += 1;
            let w = if tys[i] == TY_I128 as u32 { 2 } else { 1 };
            if k + w <= 8 {
                self.op(OP_ARG, tys[i], k, 0, slots[i], 0);
                k += w;
            } else {
                k = 8;
                self.op(OP_ARGSTK, tys[i], 0, 0, slots[i], off);
                off += 8 * w;
            }
        }
        if off > OUT_ARGS {
            self.fail(status::OUT_ARGS);
        }
        match ind {
            Some(p) => self.op(OP_CALLIND, TY_I64 as u32, 0, 0, p, 0),
            None => self.op(OP_CALL, TY_I64 as u32, 0, 0, fid, 0),
        }
        if rty == NONE {
            return NONE;
        }
        let d = self.slot(rty);
        self.op(OP_RETVAL, rty, 0, d, 0, 0);
        d
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_call(&mut self, w: &[u32], vals: &[Desc], ind: Option<u32>) -> Desc {
        let (fid, rsize, ralign, rsc, never, nargs) = (w[0], w[1], w[2], w[3], w[4], w[5]);
        let nargs = nargs.min(MAX_ARGS);
        let rabi = abi_of(rsize);
        let mut tys = [0u32; MAX_ARGS as usize + 1];
        let mut slots = [0u32; MAX_ARGS as usize + 1];
        let mut n = 0usize;
        let mut rpl = ZST_D;
        if rabi == 3 {
            rpl = self.obj(rsize, ralign);
            let a = self.addr(&rpl);
            tys[n] = TY_PTR as u32;
            slots[n] = a;
            n += 1;
        }
        for i in 0..nargs as usize {
            self.steps += 1;
            let (vi, size, align) = (w[6 + 3 * i], w[7 + 3 * i], w[8 + 3 * i]);
            let v = vals[vi as usize];
            match abi_of(size) {
                0 => {}
                1 => {
                    tys[n] = TY_I64 as u32;
                    slots[n] = self.word(&v, size);
                    n += 1;
                }
                2 => {
                    tys[n] = TY_I128 as u32;
                    slots[n] = self.dword(&v, size);
                    n += 1;
                }
                _ => {
                    let p = self.obj(size, align);
                    self.store_v(&p, &v, size);
                    tys[n] = TY_PTR as u32;
                    slots[n] = self.addr(&p);
                    n += 1;
                }
            }
        }
        for i in 0..n {
            if tys[i] != TY_I8 as u32 && !slots[i].is_multiple_of(tsize(tys[i]).min(8)) {
                self.fail(status::MISALIGNED_ARG);
            }
        }
        let rty = match rabi {
            1 => TY_I64 as u32,
            2 => TY_I128 as u32,
            _ => NONE,
        };
        let r = self.call_op(fid, ind, &tys[..n], &slots[..n], rty);
        if never != 0 {
            self.op(OP_TRAP, TY_I8 as u32, 0, 0, 0, 0);
            self.block();
            return ZST_D;
        }
        match rabi {
            0 => ZST_D,
            3 => rpl,
            _ if rsc != NO_SC && tsize(rsc) < 8 && r + tsize(rsc) > reach(rsc) => {
                let s = self.ld(&pl_d(desc::FR, r, 0, NONE), rsc);
                sc_d(s, rsc)
            }
            _ if rsc != NO_SC => sc_d(r, rsc),
            _ => pl_d(desc::FR, r, 0, NONE),
        }
    }

    /// `Fx::emit_return` (no drops): the result staged in a zeroed word (or two) or written through sret, then `Ret`.
    pub(super) fn emit_return(&mut self, v: Option<Desc>, rsize: u32, ralign: u32) {
        let abi = abi_of(rsize);
        let mut staged = NONE;
        let mut sty = 0;
        if let Some(v) = v {
            match abi {
                0 => {}
                1 | 2 => {
                    let p = self.v_place(&v, rsize, ralign);
                    let (ty, w) = if abi == 1 { (TY_I64 as u32, 8) } else { (TY_I128 as u32, 16) };
                    let tmp = self.slot_bytes(w, w);
                    let z = self.konst(TY_I64 as u32, 0);
                    self.copy_op(TY_I64 as u32, tmp, z);
                    if w == 16 {
                        self.copy_op(TY_I64 as u32, tmp + 8, z);
                    }
                    self.copy(&pl_d(desc::FR, tmp, 0, NONE), &p, rsize);
                    staged = tmp;
                    sty = ty;
                }
                _ => {
                    if self.sret == NONE {
                        self.fail(status::NO_SRET);
                        return;
                    }
                    let dst = pl_d(desc::PTR, self.sret, 0, NONE);
                    self.store_v(&dst, &v, rsize);
                }
            }
        }
        if staged != NONE {
            self.op(OP_RETI, sty, 0, 0, staged, 0);
        } else {
            self.op(OP_RET, TY_I8 as u32, 0, 0, 0, 0);
        }
        self.block();
    }
}
