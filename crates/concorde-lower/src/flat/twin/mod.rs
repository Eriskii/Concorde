//! The CPU twin of flat emission, in kernel shape: `shaders/flat.metal` is this file line by line. One "thread" per
//! function interprets its program twice. The count pass allocates every slot and block and counts the ops without
//! writing them (its results: ops, blocks, code-size bound, and the far area's base, which `finish` puts above every
//! slot); a scan over the batch gives each function its output range; the emit pass runs the program again and writes.
//!
//! Each instruction mirrors one helper of the lowerer (`fx.rs`, `place.rs`, `expr.rs`, `call.rs`, `expr_ctl.rs`) and
//! `FuncBuilder`, so the ops, slots and blocks are the lowerer's: the same allocation order, the same alternatives
//! (a frame slot is copied, a pointer loaded, a far object addressed first).
//!
//! Every loop is bounded: instructions by the function's count (at most `MAX_INSTR`), operands by their count (at most
//! `MAX_ARGS`), and the work per instruction is a fixed number of ops.

mod call;
mod micro;
mod run;

pub use run::{count, count_steps, emit, run_batch};

use super::prog::{Desc, NO_SC, NONE, desc, status};
use concorde_codegen::ir::{MAX_WORDS, Op, copy_chunks};
use concorde_codegen::opcodes::*;

/// Most instructions and program words one function may have, call arguments and IR parameters (the walk falls back
/// beyond them). A function takes at most two loop steps per word (`gpu.rs` sizes its fuel by that).
pub const MAX_INSTR: u32 = 1 << 13;
pub const MAX_FN_WORDS: u32 = 1 << 13;
pub const MAX_ARGS: u32 = 16;
pub const MAX_PARAMS: usize = 16;
/// The outgoing stack-argument area every function reserves (`fx::OUT_ARGS`).
pub const OUT_ARGS: u32 = 192;

#[inline]
fn tsize(ty: u32) -> u32 {
    1 << TY_LOG2[ty as usize]
}

#[inline]
fn reach(ty: u32) -> u32 {
    match tsize(ty) {
        1 => 4096,
        2 => 8192,
        4 => 16384,
        _ => 32768,
    }
}

#[inline]
pub(crate) fn abi_of(size: u32) -> u32 {
    match size {
        0 => 0,
        1..=8 => 1,
        9..=16 => 2,
        _ => 3,
    }
}

#[inline]
fn d_tag(d: &Desc) -> u32 {
    d[0] & 3
}

#[inline]
fn d_ty(d: &Desc) -> u32 {
    (d[0] >> 4) & 15
}

#[inline]
fn d_base(d: &Desc) -> u32 {
    (d[0] >> 8) & 3
}

#[inline]
fn d_has_meta(d: &Desc) -> bool {
    d[0] & desc::META != 0
}

const ZST_D: Desc = [desc::ZST, 0, 0, 0];

#[inline]
fn sc_d(slot: u32, ty: u32) -> Desc {
    [desc::SC | ty << 4, slot, 0, 0]
}

#[inline]
fn pl_d(base_kind: u32, base: u32, off: u32, meta: u32) -> Desc {
    let m = if meta != NONE { desc::META } else { 0 };
    [desc::PL | base_kind << 8 | m, base, off, meta]
}

/// One function's interpreter state. `ops`/`blocks` are the function's own output ranges in the emit pass, empty in
/// the count pass.
pub struct Mach<'a> {
    ops: &'a mut [Op],
    blocks: &'a mut [u32],
    emit: bool,
    /// Index of the function's first op and id of its first block in the batch's output.
    op_lo: u32,
    blk_lo: u32,
    /// The far area's base (from the count pass; used by the emit pass).
    pub far_base: u32,
    pub n_ops: u32,
    pub n_blocks: u32,
    pub bound: u32,
    frame: u32,
    far_size: u32,
    far_align: u32,
    init_blk: u32,
    body_blk: u32,
    sret: u32,
    pslots: [u32; MAX_PARAMS],
    pub status: u32,
    /// Loop steps taken, counted where the kernel takes fuel (`gpu.rs`).
    pub steps: u32,
}

impl<'a> Mach<'a> {
    fn new(ops: &'a mut [Op], blocks: &'a mut [u32], emit: bool, op_lo: u32, blk_lo: u32, far_base: u32) -> Self {
        Mach {
            ops,
            blocks,
            emit,
            op_lo,
            blk_lo,
            far_base,
            n_ops: 0,
            n_blocks: 0,
            bound: 0,
            frame: OUT_ARGS,
            far_size: 0,
            far_align: 16,
            init_blk: 0,
            body_blk: 0,
            sret: NONE,
            pslots: [0; MAX_PARAMS],
            status: status::OK,
            steps: 0,
        }
    }

    fn fail(&mut self, s: u32) {
        if self.status == status::OK {
            self.status = s;
        }
    }

    // FuncBuilder.

    fn op(&mut self, code: u8, ty: u32, flags: u32, d: u32, a: u32, b: u32) {
        let w = match code {
            OP_CONST => 5,
            OP_COPYN | OP_MEMCPY => 2 + 2 * copy_chunks(b),
            c => MAX_WORDS[c as usize] as u32,
        };
        self.bound += w;
        if self.emit {
            let i = self.n_ops as usize;
            if i < self.ops.len() {
                self.ops[i] = Op { code, ty: ty as u8, flags: flags as u16, d, a, b };
            } else {
                self.fail(status::COUNT_MISMATCH);
            }
        }
        self.n_ops += 1;
    }

    fn slot_bytes(&mut self, size: u32, align: u32) -> u32 {
        let off = (self.frame + align - 1) & !(align - 1);
        self.frame = off + size;
        let r = match size {
            1 => 4096,
            2 => 8192,
            4 => 16384,
            _ => 32768,
        };
        if size <= 16 && off + size > r {
            self.fail(status::OUT_OF_REACH);
        }
        off
    }

    fn slot(&mut self, ty: u32) -> u32 {
        self.slot_bytes(tsize(ty), tsize(ty))
    }

    fn new_block(&mut self) -> u32 {
        let b = self.blk_lo + self.n_blocks;
        self.n_blocks += 1;
        b
    }

    fn place(&mut self, b: u32) {
        if self.emit {
            let i = (b - self.blk_lo) as usize;
            if i < self.blocks.len() {
                self.blocks[i] = self.op_lo + self.n_ops;
            } else {
                self.fail(status::COUNT_MISMATCH);
            }
        }
    }

    fn block(&mut self) {
        let b = self.new_block();
        self.place(b);
    }

    fn br(&mut self, b: u32) {
        self.op(OP_BR, TY_I8 as u32, 0, 0, b, 0);
    }

    fn konst(&mut self, ty: u32, v: u64) -> u32 {
        let d = self.slot(ty);
        self.op(OP_CONST, ty, 0, d, v as u32, (v >> 32) as u32);
        d
    }

    fn copy_op(&mut self, ty: u32, d: u32, a: u32) {
        self.op(OP_COPY, ty, 0, d, a, 0);
    }

    // Places and memory (`place.rs`).

    fn obj(&mut self, size: u32, align: u32) -> Desc {
        let align = align.max(1);
        if size > 16 {
            let a = align.max(8);
            let o = (self.far_size + a - 1) & !(a - 1);
            self.far_size = o + size;
            self.far_align = self.far_align.max(a);
            return pl_d(desc::FAR, o, 0, NONE);
        }
        let o = self.slot_bytes(size.max(1), if size >= 8 { align.max(8) } else { align });
        pl_d(desc::FR, o, 0, NONE)
    }

    fn addr(&mut self, p: &Desc) -> u32 {
        let (b, off) = (p[1], p[2]);
        match d_base(p) {
            desc::FR => {
                let d = self.slot(TY_PTR as u32);
                self.op(OP_FRAMEADDR, TY_PTR as u32, 0, d, b + off, 0);
                d
            }
            desc::FAR => {
                let d = self.slot(TY_PTR as u32);
                let a = self.far_base.wrapping_add(b + off);
                self.op(OP_FRAMEADDR, TY_PTR as u32, 0, d, a, 0);
                d
            }
            _ if off == 0 => b,
            _ => {
                let d = self.slot(TY_PTR as u32);
                self.op(OP_ADDI, TY_I64 as u32, 0, d, b, off);
                d
            }
        }
    }

    fn ld(&mut self, p: &Desc, ty: u32) -> u32 {
        let sz = tsize(ty);
        let d = self.slot(ty);
        let (b, off) = (p[1], p[2]);
        match d_base(p) {
            desc::FR if (b + off).is_multiple_of(sz) && b + off + sz <= reach(ty) => self.copy_op(ty, d, b + off),
            desc::PTR if off.is_multiple_of(sz) && off / sz < 4096 => self.op(OP_LOAD, ty, 0, d, b, off),
            _ => {
                let a = self.addr(p);
                self.op(OP_LOAD, ty, 0, d, a, 0);
            }
        }
        d
    }

    fn st(&mut self, p: &Desc, ty: u32, v: u32) {
        let sz = tsize(ty);
        let (b, off) = (p[1], p[2]);
        match d_base(p) {
            desc::FR if (b + off).is_multiple_of(sz) && b + off + sz <= reach(ty) => self.copy_op(ty, b + off, v),
            desc::PTR if off.is_multiple_of(sz) && off / sz < 4096 => self.op(OP_STORE, ty, 0, b, v, off),
            _ => {
                let a = self.addr(p);
                self.op(OP_STORE, ty, 0, a, v, 0);
            }
        }
    }

    fn copy(&mut self, dst: &Desc, src: &Desc, n: u32) {
        if n == 0 {
            return;
        }
        if d_base(dst) == desc::FR && d_base(src) == desc::FR {
            let (a, b) = (dst[1] + dst[2], src[1] + src[2]);
            if a < 4096 && b < 4096 && n <= 32768 {
                self.op(OP_COPYN, TY_I8 as u32, 0, a, b, n);
                return;
            }
        }
        let d = self.addr(dst);
        let s = self.addr(src);
        self.op(OP_MEMCPY, TY_I8 as u32, 0, d, s, n);
    }

    // Values (`expr.rs`).

    fn load_v(&mut self, p: &Desc, size: u32, sc: u32) -> Desc {
        if size == 0 {
            ZST_D
        } else if sc != NO_SC {
            let s = self.ld(p, sc);
            sc_d(s, sc)
        } else {
            *p
        }
    }

    fn store_v(&mut self, dst: &Desc, v: &Desc, size: u32) {
        match d_tag(v) {
            desc::SC => self.st(dst, d_ty(v), v[1]),
            desc::PL => {
                let same = d_base(dst) == d_base(v)
                    && d_base(dst) != desc::PTR
                    && dst[1].wrapping_add(dst[2]) == v[1].wrapping_add(v[2]);
                if !same {
                    self.copy(dst, v, size);
                }
            }
            _ => {}
        }
    }

    fn v_place(&mut self, v: &Desc, size: u32, align: u32) -> Desc {
        match d_tag(v) {
            desc::PL => *v,
            desc::SC => {
                let p = self.obj(size, align);
                self.st(&p, d_ty(v), v[1]);
                p
            }
            _ => self.obj(0, 1),
        }
    }

    fn sc(&mut self, v: &Desc, ty: u32) -> u32 {
        match d_tag(v) {
            desc::SC => v[1],
            desc::PL => self.ld(v, ty),
            _ => {
                self.fail(status::BAD_OPERAND);
                0
            }
        }
    }
}
