//! Multithreaded demo programs: atomics across real threads, thread-locals (`pthread_create` through `CallExt`).

use concorde_gpu::MetalContext;

use crate::builder::FuncBuilder;
use crate::demos::emit_print_u64;
use crate::ir::*;
use crate::opcodes::*;

pub const THREADS: u64 = 4;
pub const ITERS: u64 = 20_000;

pub fn atomics_expected() -> String {
    let n = THREADS * ITERS;
    format!("{n}\n{n}\n{}\n{}\n{}\n", 0b11110, 3 * n, ITERS - 1)
}

/// Four threads hammer shared counters with `fetch_add` (64 and 128 bit), `fetch_or`, `fetch_umax` and a CAS loop.
pub fn atomics(ctx: &MetalContext) -> Result<ModuleBuf, String> {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 512, funcs: 8, blocks: 16 })?;
    let write = m.import("_write");
    let create = m.import("_pthread_create");
    let join = m.import("_pthread_join");
    // c1 @0, bits @8, c3 @16, max @24, c128 @32
    let data = m.add_data(&[0u8; 64], 16);
    let (main, print, worker) = (m.declare_func(), m.declare_func(), m.declare_func());
    m.entry_func = main.0;
    emit_print_u64(&mut m, print, write);

    let mut b = FuncBuilder::new(&mut m, worker, 0);
    let arg = b.param(TY_I64, 0);
    let ptr = |b: &mut FuncBuilder, off: u32| {
        let p = b.slot(TY_PTR);
        b.global_addr(p, false, data + off);
        p
    };
    let (p1, pb, p3, pm, p128) = (ptr(&mut b, 0), ptr(&mut b, 8), ptr(&mut b, 16), ptr(&mut b, 24), ptr(&mut b, 32));
    let one = b.konst_new(TY_I64, 1);
    let three = b.konst_new(TY_I64, 3);
    let one128 = b.slot(TY_I128);
    b.konst(TY_I64, one128, 1);
    b.konst(TY_I64, one128 + 8, 0);
    let bit = b.bin_new(OP_SHL, TY_I64, one, arg);
    let i = b.konst_new(TY_I64, 0);
    let lim = b.konst_new(TY_I64, ITERS);
    let lp = b.block();
    b.atomic_rmw(OP_FETCH_ADD, TY_I64, ORD_RELAXED, p1, one);
    b.atomic_rmw(OP_FETCH_ADD, TY_I128, ORD_ACQREL, p128, one128);
    b.atomic_rmw(OP_FETCH_OR, TY_I64, ORD_ACQREL, pb, bit);
    b.atomic_rmw(OP_FETCH_UMAX, TY_I64, ORD_ACQREL, pm, i);
    let retry = b.block();
    let old = b.atomic_load(TY_I64, ORD_ACQUIRE, p3);
    let new = b.bin_new(OP_ADD, TY_I64, old, three);
    let (_, ok) = b.atomic_cas(TY_I64, ORD_ACQREL, p3, old, new);
    b.jmp_z(ok, retry);
    b.imm(OP_ADDI, TY_I64, i, i, 1);
    b.jmp_cmp(OP_JMP_ULT, TY_I64, i, lim, lp);
    let zero = b.konst_new(TY_I64, 0);
    b.ret_val(TY_I64, zero);
    b.finish();

    let mut b = FuncBuilder::new(&mut m, main, 0);
    let tids = b.slot_bytes(8 * THREADS as u32, 8);
    let null = b.konst_new(TY_PTR, 0);
    let fp = b.slot(TY_PTR);
    b.func_addr(fp, worker);
    for k in 0..THREADS as u32 {
        let t = b.slot(TY_PTR);
        b.frame_addr(t, tids + 8 * k);
        let a = b.konst_new(TY_I64, k as u64 + 1);
        b.call_ext(create, &[(TY_PTR, t), (TY_PTR, null), (TY_PTR, fp), (TY_I64, a)], None);
    }
    for k in 0..THREADS as u32 {
        let t = b.slot(TY_I64);
        b.copy(TY_I64, t, tids + 8 * k);
        b.call_ext(join, &[(TY_I64, t), (TY_PTR, null)], None);
    }
    for off in [0u32, 32, 8, 16, 24] {
        let p = b.slot(TY_PTR);
        b.global_addr(p, false, data + off);
        let v = b.atomic_load(TY_I64, ORD_ACQUIRE, p);
        b.call(print, &[(TY_I64, v)], None);
    }
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    Ok(m)
}
