//! Calls beyond registers: C variadics (stack words) and internal calls with more than 8 argument words.

use concorde_gpu::MetalContext;

use crate::builder::FuncBuilder;
use crate::ir::*;
use crate::opcodes::*;

const TYS: [u8; 12] = [TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I128, TY_I64, TY_I32, TY_I16, TY_I8];
const VALS: [u128; 12] =
    [1000, 1001, 1002, 1003, 1004, 1005, 1006, 0x0000_0000_99AA_BBCC_1122_3344_5566_7788, 5, 0x8000_0001, 0xFFF0, 0xF0];

fn horner(vals: &[u128]) -> u64 {
    let mut acc = 0u64;
    for (&v, &ty) in vals.iter().zip(&TYS) {
        let m = if ty == TY_I128 { u128::MAX } else { (1u128 << (8 << TY_LOG2[ty as usize])) - 1 };
        let v = v & m;
        acc = acc.wrapping_mul(31).wrapping_add(v as u64);
        if ty == TY_I128 {
            acc = acc.wrapping_mul(31).wrapping_add((v >> 64) as u64);
        }
    }
    acc
}

pub fn expected() -> String {
    format!("-5 1099511627776 str 6.25 x 4000000000\n1 2 3 4 5 6 7 8 9 10\n{0}\n{0}\n", horner(&VALS) as i64)
}

pub fn program(ctx: &MetalContext) -> Result<ModuleBuf, String> {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 256, funcs: 4, blocks: 4 })?;
    let printf = m.import("_printf");
    let f1 = m.add_rodata(b"%d %ld %s %.2f %c %u\n\0", 1);
    let f2 = m.add_rodata(b"%d %d %d %d %d %d %d %d %d %d\n\0", 1);
    let f3 = m.add_rodata(b"%ld\n\0", 1);
    let s = m.add_rodata(b"str\0", 1);
    let (main, horner_fn) = (m.declare_func(), m.declare_func());
    m.entry_func = main.0;

    // Horner hash over all 14 words (I128 counts as two) of a 12-argument call: 8 registers, the rest on the stack.
    let mut b = FuncBuilder::new(&mut m, horner_fn, 0);
    let ps = b.params(&TYS);
    let acc = b.konst_new(TY_I64, 0);
    let c31 = b.konst_new(TY_I64, 31);
    let t = b.slot(TY_I64);
    for (&p, &ty) in ps.iter().zip(&TYS) {
        b.bin(OP_MUL, TY_I64, acc, acc, c31);
        match ty {
            TY_I64 => b.bin(OP_ADD, TY_I64, acc, acc, p),
            TY_I128 => {
                b.bin(OP_ADD, TY_I64, acc, acc, p);
                b.bin(OP_MUL, TY_I64, acc, acc, c31);
                b.copy(TY_I64, t, p + 8);
                b.bin(OP_ADD, TY_I64, acc, acc, t);
            }
            _ => {
                b.op(OP_ZEXT, TY_I64, ty as u16, t, p, 0);
                b.bin(OP_ADD, TY_I64, acc, acc, t);
            }
        }
    }
    b.ret_val(TY_I64, acc);
    b.finish();

    let mut b = FuncBuilder::new(&mut m, main, 128);
    let ptr = |b: &mut FuncBuilder, ro: u32| {
        let p = b.slot(TY_PTR);
        b.global_addr(p, true, ro);
        p
    };
    let (p1, p2, p3, ps) = (ptr(&mut b, f1), ptr(&mut b, f2), ptr(&mut b, f3), ptr(&mut b, s));
    let (i, l, x) =
        (b.konst_new(TY_I32, (-5i32) as u32 as u64), b.konst_new(TY_I64, 1 << 40), b.konst_new(TY_I32, 'x' as u64));
    let (d, u) = (b.konst_new(TY_F64, 6.25f64.to_bits()), b.konst_new(TY_I32, 4_000_000_000));
    b.call_ext_variadic(
        printf,
        &[(TY_PTR, p1)],
        &[(TY_I32, i), (TY_I64, l), (TY_PTR, ps), (TY_F64, d), (TY_I32, x), (TY_I32, u)],
        None,
    );
    let ints: Vec<(u8, Slot)> = (1..=10).map(|k| (TY_I32, b.konst_new(TY_I32, k))).collect();
    b.call_ext_variadic(printf, &[(TY_PTR, p2)], &ints, None);
    // 12-argument internal call, direct and through a pointer
    let args: Vec<(u8, Slot)> = TYS
        .iter()
        .zip(VALS)
        .map(|(&ty, v)| {
            let s = b.slot(ty);
            if ty == TY_I128 {
                b.konst(TY_I64, s, v as u64);
                b.konst(TY_I64, s + 8, (v >> 64) as u64);
            } else {
                b.konst(ty, s, v as u64);
            }
            (ty, s)
        })
        .collect();
    // 5 stack words + I128's two = 40 bytes of outgoing stack args (reserved above: 128)
    let r = b.call(horner_fn, &args, Some(TY_I64)).unwrap();
    b.call_ext_variadic(printf, &[(TY_PTR, p3)], &[(TY_I64, r)], None);
    let fp = b.slot(TY_PTR);
    b.func_addr(fp, horner_fn);
    let r = b.call_ind(fp, &args, Some(TY_I64)).unwrap();
    b.call_ext_variadic(printf, &[(TY_PTR, p3)], &[(TY_I64, r)], None);
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    Ok(m)
}
