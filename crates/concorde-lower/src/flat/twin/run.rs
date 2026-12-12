//! The twin's interpreter loop and its batch driver: count, scan, emit.

use super::{MAX_ARGS, MAX_INSTR, MAX_PARAMS, Mach, ZST_D, d_has_meta, d_tag, pl_d, sc_d};
use crate::flat::prog::{Desc, FnIn, FnOut, NONE, desc, op, status};
use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;

impl Mach<'_> {
    /// Runs one function's program (`words`), its value table `vals`.
    pub(super) fn run(&mut self, words: &[u32], n_instr: u32, vals: &mut [Desc]) {
        // `FuncBuilder::new`, then `Fx::new`'s two blocks.
        self.op(OP_PROLOGUE, TY_I64 as u32, 0, 0, 0, 0);
        self.init_blk = self.new_block();
        self.body_blk = self.new_block();
        let mut pc = 0usize;
        let n = n_instr.min(MAX_INSTR).min(vals.len() as u32);
        for i in 0..n as usize {
            if pc >= words.len() || self.status != status::OK {
                self.fail(status::BAD_OPERAND);
                break;
            }
            let h = words[pc];
            let len = (h >> 8) as usize;
            if len == 0 || pc + len > words.len() {
                self.fail(status::BAD_OPERAND);
                break;
            }
            let w = &words[pc + 1..pc + len];
            pc += len;
            self.steps += 1;
            vals[i] = [desc::EMPTY, 0, 0, 0];
            let r = self.step(h & 0xFF, w, vals, i);
            vals[i] = r;
        }
    }

    pub(super) fn step(&mut self, opc: u32, w: &[u32], vals: &[Desc], i: usize) -> Desc {
        // Operands name earlier instructions only.
        let v = |k: usize| -> Desc {
            let x = w[k] as usize;
            if x < i { vals[x] } else { [desc::EMPTY, 0, 0, 0] }
        };
        match opc {
            op::PARAMS => {
                let (n, sret) = (w[0] as usize, w[1]);
                let n = n.min(MAX_PARAMS);
                for k in 0..n {
                    self.steps += 1;
                    self.pslots[k] = self.slot(w[2 + k]);
                }
                let mut k8 = 0u32;
                let mut off = 0u32;
                let mut stk = [NONE; MAX_PARAMS];
                for k in 0..n {
                    let ty = w[2 + k];
                    let wd = if ty == TY_I128 as u32 { 2 } else { 1 };
                    if k8 + wd <= 8 {
                        self.op(OP_PARAM, ty, k8, self.pslots[k], 0, 0);
                        k8 += wd;
                    } else {
                        k8 = 8;
                        stk[k] = off;
                        off += 8 * wd;
                    }
                }
                for k in 0..n {
                    if stk[k] != NONE {
                        self.op(OP_PARAMSTK, w[2 + k], 0, self.pslots[k], 16 + stk[k], 0);
                    }
                }
                if sret != 0 && n > 0 {
                    self.sret = self.pslots[0];
                }
                [desc::EMPTY, 0, 0, 0]
            }
            op::PARAM_PL => {
                let (k, abi) = (w[0] as usize, w[1]);
                let s = self.pslots[k.min(MAX_PARAMS - 1)];
                match abi {
                    0 => self.obj(0, 1),
                    3 => pl_d(desc::PTR, s, 0, NONE),
                    _ => pl_d(desc::FR, s, 0, NONE),
                }
            }
            op::BEGIN => {
                self.br(self.init_blk);
                self.place(self.body_blk);
                [desc::EMPTY, 0, 0, 0]
            }
            op::OBJ => self.obj(w[0], w[1]),
            op::CONST => {
                let s = self.konst(w[0], w[1] as u64 | (w[2] as u64) << 32);
                sc_d(s, w[0])
            }
            op::LOAD_V => {
                let p = v(0);
                self.load_v(&p, w[1], w[2])
            }
            op::STORE_V => {
                let (d, x) = (v(0), v(1));
                self.store_v(&d, &x, w[2]);
                [desc::EMPTY, 0, 0, 0]
            }
            op::V_PLACE => {
                let x = v(0);
                self.v_place(&x, w[1], w[2])
            }
            op::BORROW => {
                let p = v(0);
                let a = self.addr(&p);
                if d_has_meta(&p) {
                    let f = self.obj(16, 8);
                    self.st(&f, TY_PTR as u32, a);
                    let f8 = [f[0], f[1], f[2] + 8, f[3]];
                    self.st(&f8, TY_I64 as u32, p[3]);
                    f
                } else {
                    sc_d(a, TY_PTR as u32)
                }
            }
            op::DEREF => {
                let x = v(0);
                if w[1] != 0 {
                    if d_tag(&x) != desc::PL {
                        self.fail(status::BAD_OPERAND);
                        return ZST_D;
                    }
                    let d = self.ld(&x, TY_PTR as u32);
                    let x8 = [x[0] & !desc::META, x[1], x[2] + 8, NONE];
                    let m = self.ld(&x8, TY_I64 as u32);
                    pl_d(desc::PTR, d, 0, m)
                } else {
                    let s = self.sc(&x, TY_PTR as u32);
                    pl_d(desc::PTR, s, 0, NONE)
                }
            }
            op::UNDEF => {
                if w[0] == 0 {
                    return ZST_D;
                }
                let p = self.obj(w[0], w[1]);
                self.load_v(&p, w[0], w[2])
            }
            op::CALL | op::CALL_IND => {
                if w.len() < 6 || w.len() < 6 + 3 * w[5] as usize {
                    self.fail(status::BAD_OPERAND);
                    return ZST_D;
                }
                for k in 0..w[5].min(MAX_ARGS) as usize {
                    if w[6 + 3 * k] as usize >= i {
                        self.fail(status::BAD_OPERAND);
                        return ZST_D;
                    }
                }
                // An indirect call's target: the slot of an earlier instruction's pointer.
                let target = if opc == op::CALL_IND {
                    if w[0] as usize >= i {
                        self.fail(status::BAD_OPERAND);
                        return ZST_D;
                    }
                    Some(vals[w[0] as usize][1])
                } else {
                    None
                };
                self.emit_call(w, vals, target)
            }
            op::RET => {
                let x = if w[0] == NONE { None } else { Some(v(0)) };
                self.emit_return(x, w[1], w[2]);
                [desc::EMPTY, 0, 0, 0]
            }
            op::ZST => ZST_D,
            op::NEW_BLOCK => {
                self.new_block();
                [desc::EMPTY, 0, 0, 0]
            }
            op::FIN_TRAP => {
                self.op(OP_TRAP, TY_I8 as u32, 0, 0, 0, 0);
                self.block();
                [desc::EMPTY, 0, 0, 0]
            }
            op::FIN_END => {
                self.place(self.init_blk);
                self.br(self.body_blk);
                self.block();
                if self.far_size > 0 {
                    let base = self.slot_bytes(self.far_size.max(32), self.far_align);
                    self.far_base = base;
                }
                let size = (self.frame + 15) & !15;
                if self.emit && !self.ops.is_empty() {
                    self.ops[0].a = size;
                }
                [desc::EMPTY, 0, 0, 0]
            }
            _ => self.micro(opc, w, vals, i),
        }
    }
}

/// The count pass of one function: its ops, blocks, code-size bound and far base (`FnOut::op_lo`/`blk_lo` unset).
pub fn count(words: &[u32], f: &FnIn, vals: &mut [Desc]) -> (FnOut, u32) {
    count_steps(words, f, vals).0
}

/// `count`, with the loop steps the function took.
pub fn count_steps(words: &[u32], f: &FnIn, vals: &mut [Desc]) -> ((FnOut, u32), u32) {
    let (mut o, mut b) = ([], []);
    let mut m = Mach::new(&mut o, &mut b, false, 0, 0, 0);
    m.run(&words[f.lo as usize..f.hi as usize], f.n_instr, vals);
    let out = FnOut { op_lo: 0, n_ops: m.n_ops, blk_lo: 0, n_blocks: m.n_blocks, bound: m.bound, status: m.status };
    ((out, m.far_base), m.steps)
}

/// The emit pass of one function into its ranges `ops`, `blocks` (of the lengths the count pass gave), whose first op
/// and block have indices `op_lo`, `blk_lo` in the batch's output. Returns the status.
#[allow(clippy::too_many_arguments)]
pub fn emit(
    words: &[u32],
    f: &FnIn,
    vals: &mut [Desc],
    ops: &mut [Op],
    blocks: &mut [u32],
    op_lo: u32,
    blk_lo: u32,
    far_base: u32,
) -> u32 {
    let (n_ops, n_blocks) = (ops.len() as u32, blocks.len() as u32);
    let mut m = Mach::new(ops, blocks, true, op_lo, blk_lo, far_base);
    m.run(&words[f.lo as usize..f.hi as usize], f.n_instr, vals);
    if m.status == status::OK && (m.n_ops != n_ops || m.n_blocks != n_blocks) {
        return status::COUNT_MISMATCH;
    }
    m.status
}

/// A batch through the twin: count every function, scan, emit. Returns the outputs, the ops and the block starts.
/// The batch's first op has index `base.0` and its first block id `base.1` (ids and op indices in the output are
/// those plus the position).
pub fn run_batch(words: &[u32], fns: &[FnIn], base: (u32, u32)) -> (Vec<FnOut>, Vec<Op>, Vec<u32>) {
    let max_instr = fns.iter().map(|f| f.n_instr).max().unwrap_or(0) as usize;
    let mut vals = vec![[0u32; 4]; max_instr];
    let mut outs = Vec::with_capacity(fns.len());
    let mut fars = Vec::with_capacity(fns.len());
    let (mut no, mut nb) = base;
    for f in fns {
        let (mut o, far) = count(words, f, &mut vals);
        (o.op_lo, o.blk_lo) = (no, nb);
        no += o.n_ops;
        nb += o.n_blocks;
        outs.push(o);
        fars.push(far);
    }
    let mut ops = vec![Op::default(); (no - base.0) as usize];
    let mut blocks = vec![NONE; (nb - base.1) as usize];
    for ((f, o), &far) in fns.iter().zip(outs.iter_mut()).zip(&fars) {
        if o.status != status::OK {
            continue;
        }
        let (ol, bl) = ((o.op_lo - base.0) as usize, (o.blk_lo - base.1) as usize);
        let s = emit(
            words,
            f,
            &mut vals,
            &mut ops[ol..ol + o.n_ops as usize],
            &mut blocks[bl..bl + o.n_blocks as usize],
            o.op_lo,
            o.blk_lo,
            far,
        );
        o.status = s;
    }
    (outs, ops, blocks)
}
