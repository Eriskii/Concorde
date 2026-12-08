use super::*;

pub(super) fn mem_tests(c: &mut Ck) {
    let buf = c.b.slot_bytes(128, 16);
    let p = c.s(TY_PTR, 0);
    c.b.frame_addr(p, buf);
    for ty in [TY_I8, TY_I16, TY_I32, TY_I64, TY_I128, TY_F32, TY_F64] {
        let sz = 1u32 << TY_LOG2[ty as usize];
        let ity = match ty {
            TY_F32 => TY_I32,
            TY_F64 => TY_I64,
            t => t,
        };
        for off in [0u32, sz, 3 * sz, 8 * sz, 31 * sz % 128] {
            if off + sz > 128 {
                continue;
            }
            let v = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF01u128 & mask(ity);
            let src = c.put(ity, 1, v);
            c.b.store(ty, p, src, off);
            let d = c.s(ity, 2);
            c.b.load(ty, d, p, off);
            c.check(format!("store/load ty{ty} off{off}"), ity, d, v);
            // little-endian byte view
            let b0 = c.s(TY_I8, 2);
            c.b.load(TY_I8, b0, p, off);
            c.check(format!("byte0 ty{ty} off{off}"), TY_I8, b0, v & 0xFF);
        }
    }
    // PtrIdx with every scale
    for sh in 0..5u16 {
        let i = c.put(TY_I64, 1, 3);
        let d = c.s(TY_PTR, 2);
        c.b.op(OP_PTRIDX, TY_I64, sh, d, p, i);
        let diff = c.s(TY_I64, 2);
        c.b.bin(OP_SUB, TY_I64, diff, d, p);
        c.check(format!("ptridx shift{sh}"), TY_I64, diff, 3u128 << sh);
    }
    // CopyN / Memcpy over several sizes: fill src bytes, copy, compare 8-byte words.
    let src = c.b.slot_bytes(64, 16);
    let dst = c.b.slot_bytes(64, 16);
    for n in [1u32, 2, 3, 4, 7, 8, 9, 15, 16, 31, 33, 63] {
        let (ps, pd) = (c.s(TY_PTR, 1), c.s(TY_PTR, 2));
        c.b.frame_addr(ps, src);
        c.b.frame_addr(pd, dst);
        for k in 0..8u32 {
            let z = c.put(TY_I64, 0, 0);
            c.b.store(TY_I64, pd, z, 8 * k);
            let v = c.put(TY_I64, 0, 0x0101_0101_0101_0101u128 * (k as u128 + 1));
            c.b.store(TY_I64, ps, v, 8 * k);
        }
        c.b.op(
            if n % 2 == 0 { OP_COPYN } else { OP_MEMCPY },
            TY_I8,
            0,
            if n % 2 == 0 { dst } else { pd },
            if n % 2 == 0 { src } else { ps },
            n,
        );
        for k in 0..8u32 {
            let d = c.s(TY_I64, 2);
            c.b.load(TY_I64, d, pd, 8 * k);
            let full = 0x0101_0101_0101_0101u64 * (k as u64 + 1);
            let keep = n.saturating_sub(8 * k).min(8);
            let m = if keep == 8 { u64::MAX } else { (1u64 << (8 * keep)) - 1 };
            c.check(format!("copy n{n} word{k}"), TY_I64, d, (full & m) as u128);
        }
    }
}

pub(super) fn const_tests(c: &mut Ck) {
    for v in [
        0u64,
        1,
        0xFFFF,
        0x1_0000,
        0xFFFF_0000,
        0xFFFF_FFFF,
        0x1_0000_0000,
        0xFFFF_0000_FFFF,
        u64::MAX,
        u64::MAX - 1,
        0xFFFF_FFFF_FFFF_0000,
        0xFFFF_FFFF_0000_FFFF,
        0x8000_0000_0000_0000,
        0x0000_FFFF_0000_0000,
        0xDEAD_BEEF_CAFE_F00D,
    ] {
        let (lo, hi) = (c.put(TY_I32, 0, v as u32 as u128), c.put(TY_I32, 1, (v >> 32) as u128));
        let (zl, zh) = (c.s(TY_I64, 2), c.s(TY_I64, 3));
        c.b.op(OP_ZEXT, TY_I64, TY_I32 as u16, zl, lo, 0);
        c.b.op(OP_ZEXT, TY_I64, TY_I32 as u16, zh, hi, 0);
        c.b.imm(OP_SHLI, TY_I64, zh, zh, 32);
        c.b.bin(OP_OR, TY_I64, zl, zl, zh);
        c.check(format!("const64 {v:#x}"), TY_I64, zl, v as u128);
        for ty in [TY_I8, TY_I16] {
            let s = c.put(ty, 0, v as u128);
            c.check(format!("const ty{ty} {v:#x}"), ty, s, v as u128 & mask(ty));
        }
    }
}

/// Calls: internal convention with mixed widths, 128-bit args/returns, indirect calls, C ABI (abs, sqrt, strlen).
pub(super) fn call_tests(c: &mut Ck, mix: FuncId, mul128: FuncId, imps: [Import; 4]) {
    let (a, b, cc) = (c.put(TY_I8, 0, 0xF0), c.put(TY_I16, 1, 0xFFF0), c.put(TY_I32, 2, 0x8000_0001));
    let d = c.b.konst_new(TY_I64, 5);
    let e = c.b.slot(TY_I128);
    c.b.konst(TY_I64, e, 0x1111);
    c.b.konst(TY_I64, e + 8, 0x20);
    let fp = c.s(TY_PTR, 0);
    c.b.func_addr(fp, mix);
    let g = c.b.konst_new(TY_I8, 7);
    let args = [(TY_I8, a), (TY_I16, b), (TY_I32, cc), (TY_I64, d), (TY_I128, e), (TY_I8, g)];
    let r = c.b.call(mix, &args, Some(TY_I64)).unwrap();
    let expect = 0xF0u64
        .wrapping_add(0xFFF0)
        .wrapping_add(0x8000_0001)
        .wrapping_add(5)
        .wrapping_add(0x1111)
        .wrapping_add(0x20 << 1)
        .wrapping_add(7);
    c.check("call mix".into(), TY_I64, r, expect as u128);
    let r = c.b.call_ind(fp, &args, Some(TY_I64)).unwrap();
    c.check("call_ind mix".into(), TY_I64, r, expect as u128);
    let x = c.b.slot(TY_I128);
    let y = c.b.slot(TY_I128);
    c.b.konst(TY_I64, x, 0xFFFF_FFFF_FFFF_FFFF);
    c.b.konst(TY_I64, x + 8, 3);
    c.b.konst(TY_I64, y, 0x1_0000_0001);
    c.b.konst(TY_I64, y + 8, 9);
    let r = c.b.call(mul128, &[(TY_I128, x), (TY_I128, y)], Some(TY_I128)).unwrap();
    let ex = (3u128 << 64 | 0xFFFF_FFFF_FFFF_FFFF).wrapping_mul(9u128 << 64 | 0x1_0000_0001);
    c.check("call mul128".into(), TY_I128, r, ex);
    // C ABI
    let m5 = c.put(TY_I8, 0, (-5i8) as u8 as u128);
    c.b.op(OP_ARGS, TY_I8, 0, 0, m5, 0);
    c.b.op(OP_CALLEXT, TY_I64, 0, 0, imps[0].0, 0);
    let r = c.s(TY_I32, 2);
    c.b.op(OP_RETVAL, TY_I32, 0, r, 0, 0);
    c.check("abs(-5i8 sign-extended)".into(), TY_I32, r, 5);
    let x64 = c.put(TY_I64, 1, 2.25f64.to_bits() as u128);
    c.b.op(OP_ARGF, TY_F64, 0, 0, x64, 0);
    c.b.op(OP_CALLEXT, TY_I64, 0, 0, imps[1].0, 0);
    let r = c.s(TY_F64, 2);
    c.b.op(OP_RETVALF, TY_F64, 0, r, 0, 0);
    c.check("sqrt(2.25)".into(), TY_F64, r, 1.5f64.to_bits() as u128);
    let x32 = c.put(TY_I32, 1, 9.0f32.to_bits() as u128);
    c.b.op(OP_ARGF, TY_F32, 0, 0, x32, 0);
    c.b.op(OP_CALLEXT, TY_I64, 0, 0, imps[2].0, 0);
    let r = c.s(TY_F32, 2);
    c.b.op(OP_RETVALF, TY_F32, 0, r, 0, 0);
    c.check("sqrtf(9)".into(), TY_F32, r, 3.0f32.to_bits() as u128);
    let sp = c.s(TY_PTR, 1);
    c.b.global_addr(sp, true, 0);
    let r = c.b.call_ext(imps[3], &[(TY_PTR, sp)], Some(TY_I64)).unwrap();
    c.check("strlen(rodata)".into(), TY_I64, r, 14);
    // rodata load
    let rb = c.s(TY_I8, 2);
    c.b.load(TY_I8, rb, sp, 7);
    c.check("rodata byte".into(), TY_I8, rb, b'w' as u128);
}
