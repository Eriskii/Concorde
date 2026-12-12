//! Hand-built IR programs used by the examples, tests and benchmarks.

use concorde_gpu::MetalContext;

use crate::builder::FuncBuilder;
use crate::ir::*;
use crate::opcodes::*;

/// Emit `print_u64(x)`: writes the decimal digits and a newline to fd 1.
pub fn emit_print_u64(m: &mut ModuleBuf, f: FuncId, write: Import) {
    let mut b = FuncBuilder::new(m, f, 0);
    let x = b.param(TY_I64, 0);
    let buf = b.slot_bytes(32, 8);
    let endp = b.slot(TY_PTR);
    b.frame_addr(endp, buf + 31);
    let nl = b.konst_new(TY_I8, 10);
    b.store(TY_I8, endp, nl, 0);
    let p = b.slot(TY_PTR);
    b.copy(TY_PTR, p, endp);
    let ten = b.konst_new(TY_I64, 10);
    let zero = b.konst_new(TY_I64, 0);
    let lp = b.block();
    let rem = b.bin_new(OP_UREM, TY_I64, x, ten);
    let q = b.bin_new(OP_UDIV, TY_I64, x, ten);
    let c = b.slot(TY_I8);
    b.op(OP_TRUNC, TY_I8, 0, c, rem, 0);
    b.imm(OP_ADDI, TY_I8, c, c, 48);
    b.imm(OP_SUBI, TY_I64, p, p, 1);
    b.store(TY_I8, p, c, 0);
    b.copy(TY_I64, x, q);
    b.jmp_cmp(OP_JMP_NE, TY_I64, x, zero, lp);
    let len = b.bin_new(OP_SUB, TY_I64, endp, p);
    b.imm(OP_ADDI, TY_I64, len, len, 1);
    let fd = b.konst_new(TY_I32, 1);
    b.call_ext(write, &[(TY_I32, fd), (TY_I64, p), (TY_I64, len)], None);
    b.ret();
    b.finish();
}

/// (a) hello world through `write`.
pub fn hello(ctx: &MetalContext) -> Result<ModuleBuf, String> {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 64, funcs: 4, blocks: 4 })?;
    let write = m.import("_write");
    let msg = m.add_rodata(b"Hello, world!\n", 1);
    let main = m.declare_func();
    m.entry_func = main.0;
    let mut b = FuncBuilder::new(&mut m, main, 0);
    let fd = b.konst_new(TY_I32, 1);
    let p = b.slot(TY_PTR);
    b.global_addr(p, true, msg);
    let n = b.konst_new(TY_I64, 14);
    b.call_ext(write, &[(TY_I32, fd), (TY_I64, p), (TY_I64, n)], Some(TY_I64));
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    Ok(m)
}

pub const FIB_N: u64 = 30;
pub const SUM_N: u64 = 1_000_000;

pub fn fib_expected() -> String {
    fn fib(n: u64) -> u64 {
        if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
    }
    format!("{}\n{}\n", fib(FIB_N), (0..SUM_N).sum::<u64>())
}

/// (b) recursive fib + a loop sum, printing both numbers.
pub fn fib_sum(ctx: &MetalContext) -> Result<ModuleBuf, String> {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 256, funcs: 8, blocks: 16 })?;
    let write = m.import("_write");
    let main = m.declare_func();
    let fib = m.declare_func();
    let print = m.declare_func();
    m.entry_func = main.0;
    emit_print_u64(&mut m, print, write);

    let mut b = FuncBuilder::new(&mut m, fib, 0);
    let n = b.param(TY_I64, 0);
    let two = b.konst_new(TY_I64, 2);
    let base = b.new_block();
    b.jmp_cmp(OP_JMP_ULT, TY_I64, n, two, base);
    let n1 = b.slot(TY_I64);
    b.imm(OP_SUBI, TY_I64, n1, n, 1);
    let r1 = b.call(fib, &[(TY_I64, n1)], Some(TY_I64)).unwrap();
    let n2 = b.slot(TY_I64);
    b.imm(OP_SUBI, TY_I64, n2, n, 2);
    let r2 = b.call(fib, &[(TY_I64, n2)], Some(TY_I64)).unwrap();
    let s = b.bin_new(OP_ADD, TY_I64, r1, r2);
    b.ret_val(TY_I64, s);
    b.place(base);
    b.ret_val(TY_I64, n);
    b.finish();

    let mut b = FuncBuilder::new(&mut m, main, 0);
    let a = b.konst_new(TY_I64, FIB_N);
    let r = b.call(fib, &[(TY_I64, a)], Some(TY_I64)).unwrap();
    b.call(print, &[(TY_I64, r)], None);
    let sum = b.konst_new(TY_I64, 0);
    let i = b.konst_new(TY_I64, 0);
    let lim = b.konst_new(TY_I64, SUM_N);
    let lp = b.block();
    b.bin(OP_ADD, TY_I64, sum, sum, i);
    b.imm(OP_ADDI, TY_I64, i, i, 1);
    b.jmp_cmp(OP_JMP_ULT, TY_I64, i, lim, lp);
    b.call(print, &[(TY_I64, sum)], None);
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    Ok(m)
}

/// Heap-ordered call tree of `n` functions: `f_i(x)` mixes `x` and calls `f_2i`, `f_2i+1` (every third function
/// calls through a function pointer from `FuncAddr`). Returns the module; `tree_expected(n)` is the reference.
pub fn tree(ctx: &MetalContext, n: usize) -> Result<ModuleBuf, String> {
    let per_fn = 40;
    let mut m = ModuleBuf::new(ctx, Caps { ops: n * per_fn + 256, funcs: n + 4, blocks: 16 })?;
    let write = m.import("_write");
    let main = m.declare_func();
    let print = m.declare_func();
    m.entry_func = main.0;
    emit_print_u64(&mut m, print, write);
    let fs: Vec<FuncId> = (0..=n).map(|_| m.declare_func()).collect();
    for i in 1..=n {
        let mut b = FuncBuilder::new(&mut m, fs[i], 0);
        let x = b.param(TY_I64, 0);
        let c3 = b.konst_new(TY_I64, 3);
        let ci = b.konst_new(TY_I64, (i as u64).wrapping_mul(7).wrapping_add(1));
        let y = b.bin_new(OP_MUL, TY_I64, x, c3);
        b.bin(OP_ADD, TY_I64, y, y, ci);
        let sh = b.slot(TY_I64);
        b.imm(OP_LSHRI, TY_I64, sh, y, 5);
        let z = b.bin_new(OP_XOR, TY_I64, y, sh);
        let ra = b.slot(TY_I64);
        b.copy(TY_I64, ra, z);
        let rb = b.slot(TY_I64);
        b.imm(OP_ADDI, TY_I64, rb, z, 1);
        for (k, slot) in [(2 * i, ra), (2 * i + 1, rb)] {
            if k <= n {
                let arg = (TY_I64, slot);
                let r = if i % 3 == 0 {
                    let fp = b.slot(TY_PTR);
                    b.func_addr(fp, fs[k]);
                    b.call_ind(fp, &[arg], Some(TY_I64)).unwrap()
                } else {
                    b.call(fs[k], &[arg], Some(TY_I64)).unwrap()
                };
                b.copy(TY_I64, slot, r);
            }
        }
        let s = b.bin_new(OP_ADD, TY_I64, ra, rb);
        b.imm(OP_SUBI, TY_I64, s, s, i as u32 & 0xFFF);
        b.ret_val(TY_I64, s);
        b.finish();
    }
    let mut b = FuncBuilder::new(&mut m, main, 0);
    let a = b.konst_new(TY_I64, 12345);
    let r = b.call(fs[1], &[(TY_I64, a)], Some(TY_I64)).unwrap();
    b.call(print, &[(TY_I64, r)], None);
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    Ok(m)
}

pub fn tree_expected(n: usize) -> String {
    fn f(i: usize, x: u64, n: usize) -> u64 {
        let y = x.wrapping_mul(3).wrapping_add((i as u64).wrapping_mul(7).wrapping_add(1));
        let z = y ^ (y >> 5);
        let (mut ra, mut rb) = (z, z.wrapping_add(1));
        if 2 * i <= n {
            ra = f(2 * i, ra, n);
        }
        if 2 * i < n {
            rb = f(2 * i + 1, rb, n);
        }
        ra.wrapping_add(rb).wrapping_sub(i as u64 & 0xFFF)
    }
    format!("{}\n", f(1, 12345, n))
}

/// Landing pads (`IR.md`, "Unwinding"): `main` makes a call with a cleanup pad, one with a catching pad and one with
/// none; each pad saves the exception and calls `_Unwind_Resume`. Functions without pads come before and after it, and
/// the personality is a function that returns (the tables are what is tested, nothing unwinds).
pub fn landing_pads(ctx: &MetalContext) -> Result<ModuleBuf, String> {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 1024, funcs: 16, blocks: 64 })?;
    let (pers, leaf, main, plain) = (m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func());
    let resume = m.import("__Unwind_Resume");
    let empty = |m: &mut ModuleBuf, f| {
        let mut b = FuncBuilder::new(m, f, 0);
        b.ret();
        b.block();
        b.finish();
    };
    empty(&mut m, pers);
    empty(&mut m, leaf);
    // main: a call with a cleanup pad, one with a catching pad, one with none; the pads save x0 and resume.
    let mut b = FuncBuilder::new(&mut m, main, 0);
    let (cleanup, catch) = (b.new_block(), b.new_block());
    b.unwind = cleanup.0 + 1;
    b.call(leaf, &[], None);
    b.unwind = (catch.0 + 1) | LPAD_CATCH;
    b.call(leaf, &[], None);
    b.unwind = 0;
    b.call(leaf, &[], None);
    b.ret();
    for pad in [cleanup, catch] {
        b.place(pad);
        let exc = b.slot(TY_PTR);
        b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
        b.call_ext(resume, &[(TY_PTR, exc)], None);
        b.trap();
    }
    b.block();
    b.finish();
    empty(&mut m, plain);
    m.entry_func = main.0;
    m.set_personality(pers);
    Ok(m)
}
