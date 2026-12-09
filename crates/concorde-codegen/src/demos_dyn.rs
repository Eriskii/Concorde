//! Programs that need dyld to do real work: statics holding pointers (rebase fixups, ASLR) and thread-locals.

use concorde_gpu::MetalContext;

use crate::builder::FuncBuilder;
use crate::demos::emit_print_u64;
use crate::ir::*;
use crate::opcodes::*;

/// Expected stdout lines of `statics()` except the last one (the runtime address of `main`, which ASLR changes).
pub fn statics_expected() -> String {
    "alpha\nbeta!\nbeta!\nfar\n1\n112\n11259375\n1\n".to_string()
}

fn emit_write_fn(m: &mut ModuleBuf, f: FuncId, write: Import, times: u32) {
    let mut b = FuncBuilder::new(m, f, 0);
    let p = b.param(TY_PTR, 0);
    let n = b.param(TY_I64, 1);
    let fd = b.konst_new(TY_I32, 1);
    for _ in 0..times {
        b.call_ext(write, &[(TY_I32, fd), (TY_PTR, p), (TY_I64, n)], None);
    }
    b.ret();
    b.finish();
}

/// Function pointers and pointers to rodata/data/code stored in `__DATA` across three 16 KiB pages.
pub fn statics(ctx: &MetalContext) -> Result<ModuleBuf, String> {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 256, funcs: 8, blocks: 8 })?;
    let write = m.import("_write");
    let alpha = m.add_rodata(b"alpha\n", 1);
    let beta = m.add_rodata(b"beta!\n", 1);
    let far = m.add_rodata(b"far\n", 1);
    let mut img = vec![0u8; 40_000];
    img[16..24].copy_from_slice(&6u64.to_le_bytes());
    img[40..48].copy_from_slice(&6u64.to_le_bytes());
    img[20_016..20_024].copy_from_slice(&0xABCDEFu64.to_le_bytes());
    let data = m.add_data(&img, 16);
    let (main, print, fa, fb, fc) =
        (m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func());
    m.entry_func = main.0;
    emit_print_u64(&mut m, print, write);
    emit_write_fn(&mut m, fa, write, 1);
    emit_write_fn(&mut m, fb, write, 2);
    // table: {fn, str, len} x2 at 0 and 24; self pointer at 64; rodata-interior pointer at 72
    for (at, t) in [
        (0, RelocTarget::Func(fa)),
        (8, RelocTarget::Rodata(alpha)),
        (24, RelocTarget::Func(fb)),
        (32, RelocTarget::Rodata(beta)),
        (64, RelocTarget::Data(data)),
        (72, RelocTarget::Rodata(alpha)),
        (20_000, RelocTarget::Func(fc)),
        (20_008, RelocTarget::Data(data + 20_016)),
        (36_000, RelocTarget::Func(main)),
    ] {
        m.add_reloc(data + at, t, if at == 72 { 2 } else { 0 });
    }
    // fc: write "far\n"
    let mut b = FuncBuilder::new(&mut m, fc, 0);
    let p = b.slot(TY_PTR);
    b.global_addr(p, true, far);
    let (fd, n) = (b.konst_new(TY_I32, 1), b.konst_new(TY_I64, 4));
    b.call_ext(write, &[(TY_I32, fd), (TY_PTR, p), (TY_I64, n)], None);
    b.ret();
    b.finish();

    let mut b = FuncBuilder::new(&mut m, main, 0);
    let t = b.slot(TY_PTR);
    b.global_addr(t, false, data);
    for i in 0..2u32 {
        let (fp, sp, len) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_I64));
        b.load(TY_PTR, fp, t, 24 * i);
        b.load(TY_PTR, sp, t, 24 * i + 8);
        b.load(TY_I64, len, t, 24 * i + 16);
        b.call_ind(fp, &[(TY_PTR, sp), (TY_I64, len)], None);
    }
    let far_fp = b.slot(TY_PTR);
    b.load(TY_PTR, far_fp, t, 20_000);
    b.call_ind(far_fp, &[], None);
    // self pointer == &table
    let p = b.slot(TY_PTR);
    b.load(TY_PTR, p, t, 64);
    let eq = b.cmp_new(OP_ICMP_EQ, TY_I64, p, t);
    let eq64 = b.slot(TY_I64);
    b.op(OP_ZEXT, TY_I64, TY_I8 as u16, eq64, eq, 0);
    b.call(print, &[(TY_I64, eq64)], None);
    // pointer into rodata + 2 -> 'p' (112)
    let q = b.slot(TY_PTR);
    b.load(TY_PTR, q, t, 72);
    let ch = b.slot(TY_I8);
    b.load(TY_I8, ch, q, 0);
    let ch64 = b.slot(TY_I64);
    b.op(OP_ZEXT, TY_I64, TY_I8 as u16, ch64, ch, 0);
    b.call(print, &[(TY_I64, ch64)], None);
    // far data pointer -> 0xABCDEF
    let dp = b.slot(TY_PTR);
    b.load(TY_PTR, dp, t, 20_008);
    let v = b.slot(TY_I64);
    b.load(TY_I64, v, dp, 0);
    b.call(print, &[(TY_I64, v)], None);
    // code pointer == &main
    let mp = b.slot(TY_PTR);
    let t2 = b.slot(TY_PTR);
    b.imm(OP_ADDI, TY_I64, t2, t, 32_768);
    b.load(TY_PTR, mp, t2, 36_000 - 32_768);
    let me = b.slot(TY_PTR);
    b.func_addr(me, main);
    let eq = b.cmp_new(OP_ICMP_EQ, TY_I64, mp, me);
    b.op(OP_ZEXT, TY_I64, TY_I8 as u16, eq64, eq, 0);
    b.call(print, &[(TY_I64, eq64)], None);
    b.call(print, &[(TY_I64, me)], None);
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    Ok(m)
}

pub fn tls_expected() -> String {
    "100\n0\n110\n7\n100\n0\n120\n14\n100\n7\n".to_string()
}

/// Two threads with separate thread-locals, kept alive together by a spin barrier; the main thread's are untouched.
pub fn tls(ctx: &MetalContext) -> Result<ModuleBuf, String> {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 512, funcs: 8, blocks: 16 })?;
    let write = m.import("_write");
    let create = m.import("_pthread_create");
    let join = m.import("_pthread_join");
    let tv_a = m.add_tlv(Some(&100u64.to_le_bytes()), 8, 8);
    let tv_b = m.add_tlv(None, 8, 8);
    // ready @0; results for thread k at 16 + 32 * k: {init_a, init_b, final_a, final_b}
    let data = m.add_data(&[0u8; 128], 16);
    let (main, print, worker) = (m.declare_func(), m.declare_func(), m.declare_func());
    m.entry_func = main.0;
    emit_print_u64(&mut m, print, write);

    let mut b = FuncBuilder::new(&mut m, worker, 0);
    let arg = b.param(TY_I64, 0);
    let base = b.slot(TY_PTR);
    b.global_addr(base, false, data);
    let res = b.slot(TY_PTR);
    let off = b.slot(TY_I64);
    b.imm(OP_SHLI, TY_I64, off, arg, 5);
    b.op(OP_PTRIDX, TY_I64, 0, res, base, off);
    let pa = b.tls_addr(tv_a);
    let pb = b.tls_addr(tv_b);
    let (ia, ib) = (b.slot(TY_I64), b.slot(TY_I64));
    b.load(TY_I64, ia, pa, 0);
    b.load(TY_I64, ib, pb, 0);
    b.store(TY_I64, res, ia, 16);
    b.store(TY_I64, res, ib, 24);
    let (ten, seven) = (b.konst_new(TY_I64, 10), b.konst_new(TY_I64, 7));
    let (na, nb) = (b.bin_new(OP_MUL, TY_I64, arg, ten), b.bin_new(OP_MUL, TY_I64, arg, seven));
    b.bin(OP_ADD, TY_I64, na, na, ia);
    b.store(TY_I64, pa, na, 0);
    b.store(TY_I64, pb, nb, 0);
    // barrier: both threads have written their values before either reads back
    let one = b.konst_new(TY_I64, 1);
    b.atomic_rmw(OP_FETCH_ADD, TY_I64, ORD_ACQREL, base, one);
    let two = b.konst_new(TY_I64, 2);
    let spin = b.block();
    let r = b.atomic_load(TY_I64, ORD_ACQUIRE, base);
    b.jmp_cmp(OP_JMP_ULT, TY_I64, r, two, spin);
    let pa2 = b.tls_addr(tv_a);
    let pb2 = b.tls_addr(tv_b);
    let (fa, fb) = (b.slot(TY_I64), b.slot(TY_I64));
    b.load(TY_I64, fa, pa2, 0);
    b.load(TY_I64, fb, pb2, 0);
    b.store(TY_I64, res, fa, 32);
    b.store(TY_I64, res, fb, 40);
    let zero = b.konst_new(TY_I64, 0);
    b.ret_val(TY_I64, zero);
    b.finish();

    let mut b = FuncBuilder::new(&mut m, main, 0);
    let (tids, null, fp) = (b.slot_bytes(16, 8), b.konst_new(TY_PTR, 0), b.slot(TY_PTR));
    // the main thread writes tv_b = 7 first
    let pb = b.tls_addr(tv_b);
    let seven = b.konst_new(TY_I64, 7);
    b.store(TY_I64, pb, seven, 0);
    b.func_addr(fp, worker);
    for k in 0..2u32 {
        let t = b.slot(TY_PTR);
        b.frame_addr(t, tids + 8 * k);
        let a = b.konst_new(TY_I64, k as u64 + 1);
        b.call_ext(create, &[(TY_PTR, t), (TY_PTR, null), (TY_PTR, fp), (TY_I64, a)], None);
    }
    for k in 0..2u32 {
        let t = b.slot(TY_I64);
        b.copy(TY_I64, t, tids + 8 * k);
        b.call_ext(join, &[(TY_I64, t), (TY_PTR, null)], None);
    }
    let base = b.slot(TY_PTR);
    b.global_addr(base, false, data);
    for k in 1..=2u32 {
        for w in 2..6u32 {
            let v = b.slot(TY_I64);
            b.load(TY_I64, v, base, 32 * k + 16 + 8 * (w - 2));
            b.call(print, &[(TY_I64, v)], None);
        }
    }
    let pa = b.tls_addr(tv_a);
    let pb = b.tls_addr(tv_b);
    for p in [pa, pb] {
        let v = b.slot(TY_I64);
        b.load(TY_I64, v, p, 0);
        b.call(print, &[(TY_I64, v)], None);
    }
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    Ok(m)
}
