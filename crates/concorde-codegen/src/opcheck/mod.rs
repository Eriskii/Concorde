//! A self-checking IR program: every test loads constants, runs one op, and compares with an expected value
//! computed here in Rust. Failures print the test id; the program finally prints the failure count (expect 0).
//! Scratch slot roles per type: 0 = operand A, 1 = operand B, 2 = result, 3 = expected, 4 = pair, 5 = temp.
//! This executes every integer/float/memory/control/call stencil family, which the encoder check alone cannot.

use concorde_gpu::MetalContext;

use crate::builder::FuncBuilder;
use crate::demos::emit_print_u64;
use crate::ir::*;
use crate::opcodes::*;

mod atomic;
mod conv;
mod int;
mod mem;
mod vec;

type TestGroup = fn(&mut Ck);

pub(super) fn bits(ty: u8) -> u32 {
    8 << TY_LOG2[ty as usize]
}

pub(super) fn mask(ty: u8) -> u128 {
    if bits(ty) == 128 { u128::MAX } else { (1u128 << bits(ty)) - 1 }
}

pub(super) fn sx(v: u128, ty: u8) -> i128 {
    let w = bits(ty);
    if w == 128 { v as i128 } else { ((v << (128 - w)) as i128) >> (128 - w) }
}

pub(super) fn vals(ty: u8) -> Vec<u128> {
    let m = mask(ty);
    let w = bits(ty);
    let mut v = vec![
        0,
        1,
        2,
        3,
        7,
        100,
        m,
        m - 1,
        1u128 << (w - 1),
        (1u128 << (w - 1)) - 1,
        0x5A5A_5A5A_5A5A_5A5A_C3C3_C3C3_A5A5_A5A5,
    ];
    v.iter_mut().for_each(|x| *x &= m);
    v.sort();
    v.dedup();
    v
}

pub(super) struct Ck<'a, 'm> {
    pub(super) b: &'a mut FuncBuilder<'m>,
    pub(super) print: FuncId,
    pub(super) data_ptr: Slot,
    pub(super) n: u32,
    pub(super) names: &'a mut Vec<String>,
    pub(super) sc: [[Option<Slot>; 6]; 8],
}

impl<'a, 'm> Ck<'a, 'm> {
    pub(super) fn s(&mut self, ty: u8, w: usize) -> Slot {
        if let Some(s) = self.sc[ty as usize][w] {
            return s;
        }
        let s = self.b.slot(ty);
        self.sc[ty as usize][w] = Some(s);
        s
    }

    /// Cached `(value, flag)` slot for overflow-checked ops.
    pub(super) fn pair(&mut self, ty: u8) -> Slot {
        if let Some(s) = self.sc[ty as usize][4] {
            return s;
        }
        let s = self.b.pair_slot(ty);
        self.sc[ty as usize][4] = Some(s);
        s
    }

    pub(super) fn put(&mut self, ty: u8, w: usize, v: u128) -> Slot {
        let s = self.s(ty, w);
        if ty == TY_I128 {
            self.b.konst(TY_I64, s, v as u64);
            self.b.konst(TY_I64, s + 8, (v >> 64) as u64);
        } else {
            self.b.konst(ty, s, v as u64);
        }
        s
    }

    /// Compare `got` (type `ty`, bit-exact) with `expect`; on mismatch print the test id and count a failure.
    pub(super) fn check(&mut self, name: String, ty: u8, got: Slot, expect: u128) {
        let id = self.n;
        self.n += 1;
        self.names.push(name);
        let ety = if ty == TY_F32 {
            TY_I32
        } else if ty == TY_F64 {
            TY_I64
        } else {
            ty
        };
        let e = self.put(ety, 3, expect & mask(ety));
        let c = self.s(TY_I8, 5);
        self.b.op(OP_ICMP_EQ, ety, 0, c, got, e);
        let ok = self.b.new_block();
        self.b.jmp_nz(c, ok);
        let idv = self.s(TY_I64, 5);
        self.b.konst(TY_I64, idv, id as u64);
        self.b.call(self.print, &[(TY_I64, idv)], None);
        let cnt = self.s(TY_I64, 2);
        self.b.load(TY_I64, cnt, self.data_ptr, 0);
        self.b.imm(OP_ADDI, TY_I64, cnt, cnt, 1);
        self.b.store(TY_I64, self.data_ptr, cnt, 0);
        self.b.place(ok);
    }

    pub(super) fn bin(&mut self, label: &str, code: u8, ty: u8, a: u128, b: u128, expect: u128) {
        let sa = self.put(ty, 0, a);
        let sb = self.put(ty, 1, b);
        let d = self.s(ty, 2);
        self.b.op(code, ty, 0, d, sa, sb);
        self.check(format!("{label} ty{ty} {a:#x} {b:#x}"), ty, d, expect & mask(ty));
    }
}

/// Build the program. Returns the module and the test names (index = printed failure id).
pub fn build(ctx: &MetalContext) -> Result<(ModuleBuf, Vec<String>), String> {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 1_400_000, funcs: 40, blocks: 500_000 })?;
    let write = m.import("_write");
    let imps = [m.import("_abs"), m.import("_sqrt"), m.import("_sqrtf"), m.import("_strlen")];
    m.add_rodata(b"Hello, world!\n\0", 1);
    m.add_data(&[0u8; 8], 8);
    let (main, print, mix, mul128) = (m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func());
    m.entry_func = main.0;
    emit_print_u64(&mut m, print, write);
    let mut b = FuncBuilder::new(&mut m, mix, 0);
    let p: Vec<Slot> = vec![b.param(TY_I8, 0), b.param(TY_I16, 1), b.param(TY_I32, 2), b.param(TY_I64, 3)];
    let e = b.slot(TY_I128);
    b.op(OP_PARAM, TY_I128, 4, e, 0, 0);
    let g = b.param(TY_I8, 6);
    let acc = b.slot(TY_I64);
    b.op(OP_ZEXT, TY_I64, TY_I8 as u16, acc, p[0], 0);
    for (s, ty) in [(p[1], TY_I16), (p[2], TY_I32)] {
        let t = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, ty as u16, t, s, 0);
        b.bin(OP_ADD, TY_I64, acc, acc, t);
    }
    b.bin(OP_ADD, TY_I64, acc, acc, p[3]);
    b.bin(OP_ADD, TY_I64, acc, acc, e);
    let hi = b.slot(TY_I64);
    b.copy(TY_I64, hi, e + 8);
    b.imm(OP_SHLI, TY_I64, hi, hi, 1);
    b.bin(OP_ADD, TY_I64, acc, acc, hi);
    let t = b.slot(TY_I64);
    b.op(OP_ZEXT, TY_I64, TY_I8 as u16, t, g, 0);
    b.bin(OP_ADD, TY_I64, acc, acc, t);
    b.ret_val(TY_I64, acc);
    b.finish();
    let mut b = FuncBuilder::new(&mut m, mul128, 0);
    let x = b.slot(TY_I128);
    b.op(OP_PARAM, TY_I128, 0, x, 0, 0);
    let y = b.slot(TY_I128);
    b.op(OP_PARAM, TY_I128, 2, y, 0, 0);
    let r = b.bin_new(OP_MUL, TY_I128, x, y);
    b.ret_val(TY_I128, r);
    b.finish();

    let mut names = Vec::new();
    let mut fns = Vec::new();
    let groups: [TestGroup; 6] =
        [int::int_tests, conv::conv_tests, conv::float_tests, mem::mem_tests, mem::const_tests, vec::vec_tests];
    for g in groups {
        let f = m.declare_func();
        fns.push(f);
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let dp = b.slot(TY_PTR);
        b.global_addr(dp, false, 0);
        let mut ck =
            Ck { b: &mut b, print, data_ptr: dp, n: names.len() as u32, names: &mut names, sc: [[None; 6]; 8] };
        g(&mut ck);
        b.ret();
        b.finish();
    }
    for part in 0..3 {
        let f = m.declare_func();
        fns.push(f);
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let dp = b.slot(TY_PTR);
        b.global_addr(dp, false, 0);
        let mut ck =
            Ck { b: &mut b, print, data_ptr: dp, n: names.len() as u32, names: &mut names, sc: [[None; 6]; 8] };
        atomic::atomic_group(&mut ck, part);
        b.ret();
        b.finish();
    }
    let f = m.declare_func();
    fns.push(f);
    let mut b = FuncBuilder::new(&mut m, f, 0);
    let dp = b.slot(TY_PTR);
    b.global_addr(dp, false, 0);
    let mut ck = Ck { b: &mut b, print, data_ptr: dp, n: names.len() as u32, names: &mut names, sc: [[None; 6]; 8] };
    mem::call_tests(&mut ck, mix, mul128, imps);
    b.ret();
    b.finish();

    let mut b = FuncBuilder::new(&mut m, main, 0);
    for f in fns {
        b.call(f, &[], None);
    }
    let dp = b.slot(TY_PTR);
    b.global_addr(dp, false, 0);
    let cnt = b.slot(TY_I64);
    b.load(TY_I64, cnt, dp, 0);
    b.call(print, &[(TY_I64, cnt)], None);
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    Ok((m, names))
}
