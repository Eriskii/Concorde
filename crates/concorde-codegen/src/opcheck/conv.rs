use super::*;

pub(super) fn conv_tests(c: &mut Ck) {
    let tys = [TY_I8, TY_I16, TY_I32, TY_I64, TY_I128];
    for &dst in &tys {
        for &src in &tys {
            for &a in &vals(src) {
                let sa = c.put(src, 0, a);
                let d = c.s(dst, 2);
                if bits(src) < bits(dst) {
                    c.b.op(OP_ZEXT, dst, src as u16, d, sa, 0);
                    c.check(format!("zext {src}->{dst} {a:#x}"), dst, d, a);
                    c.b.op(OP_SEXT, dst, src as u16, d, sa, 0);
                    c.check(format!("sext {src}->{dst} {a:#x}"), dst, d, sx(a, src) as u128 & mask(dst));
                } else if bits(src) > bits(dst) {
                    c.b.op(OP_TRUNC, dst, src as u16, d, sa, 0);
                    c.check(format!("trunc {src}->{dst} {a:#x}"), dst, d, a & mask(dst));
                }
            }
        }
    }
    // int <-> float
    let f64s = [
        0.0f64,
        1.0,
        -1.0,
        1.5,
        -2.75,
        255.9,
        -128.9,
        127.5,
        300.0,
        -300.0,
        65535.5,
        1e10,
        -1e10,
        1e19,
        3e19,
        -1e19,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for &x in &f64s {
        for (src_ty, fb) in [(TY_F64, x.to_bits() as u128), (TY_F32, (x as f32).to_bits() as u128)] {
            let xv = if src_ty == TY_F64 { x } else { x as f32 as f64 };
            let sub = (src_ty - TY_F32) as u16;
            for &dst in &[TY_I8, TY_I16, TY_I32, TY_I64] {
                let sa = c.put(if src_ty == TY_F64 { TY_I64 } else { TY_I32 }, 0, fb);
                let d = c.s(dst, 2);
                macro_rules! sat {
                    ($t:ty, $u:ty) => {
                        (xv as $t as u128 & mask(dst), xv as $u as u128 & mask(dst))
                    };
                }
                let (es, eu) = match dst {
                    TY_I8 => sat!(i8, u8),
                    TY_I16 => sat!(i16, u16),
                    TY_I32 => sat!(i32, u32),
                    _ => sat!(i64, u64),
                };
                c.b.op(OP_FPTOSI, dst, sub, d, sa, 0);
                c.check(format!("fptosi {src_ty}->{dst} {x}"), dst, d, es);
                c.b.op(OP_FPTOUI, dst, sub, d, sa, 0);
                c.check(format!("fptoui {src_ty}->{dst} {x}"), dst, d, eu);
            }
        }
    }
    for &ity in &[TY_I8, TY_I16, TY_I32, TY_I64] {
        for &a in &vals(ity) {
            let sa = c.put(ity, 0, a);
            let (sv, uv) = (sx(a, ity), a);
            let d = c.s(TY_F64, 2);
            c.b.op(OP_SITOFP, TY_F64, ity as u16, d, sa, 0);
            c.check(format!("sitofp f64 {ity} {a:#x}"), TY_F64, d, (sv as f64).to_bits() as u128);
            c.b.op(OP_UITOFP, TY_F64, ity as u16, d, sa, 0);
            c.check(format!("uitofp f64 {ity} {a:#x}"), TY_F64, d, (uv as u64 as f64).to_bits() as u128);
            let d = c.s(TY_F32, 2);
            c.b.op(OP_SITOFP, TY_F32, ity as u16, d, sa, 0);
            c.check(format!("sitofp f32 {ity} {a:#x}"), TY_F32, d, (sv as f32).to_bits() as u128);
            c.b.op(OP_UITOFP, TY_F32, ity as u16, d, sa, 0);
            c.check(format!("uitofp f32 {ity} {a:#x}"), TY_F32, d, (uv as u64 as f32).to_bits() as u128);
        }
    }
}

pub(super) fn float_tests(c: &mut Ck) {
    let xs = [0.0f64, 1.0, -1.0, 1.5, -2.25, 1e10, 3.0, f64::NAN, f64::INFINITY, 0.1];
    for &x in &xs {
        for &y in &xs {
            for ty in [TY_F32, TY_F64] {
                let (ax, ay): (u128, u128) = if ty == TY_F64 {
                    (x.to_bits() as u128, y.to_bits() as u128)
                } else {
                    ((x as f32).to_bits() as u128, (y as f32).to_bits() as u128)
                };
                let ity = if ty == TY_F64 { TY_I64 } else { TY_I32 };
                let (sa, sb) = (c.put(ity, 0, ax), c.put(ity, 1, ay));
                let d = c.s(ty, 2);
                let r = |f: &dyn Fn(f64, f64) -> f64, g: &dyn Fn(f32, f32) -> f32| -> Option<u128> {
                    let v =
                        if ty == TY_F64 { f(x, y).to_bits() as u128 } else { g(x as f32, y as f32).to_bits() as u128 };
                    let nan = if ty == TY_F64 { f(x, y).is_nan() } else { g(x as f32, y as f32).is_nan() };
                    if nan { None } else { Some(v) }
                };
                for (code, name, e) in [
                    (OP_FADD, "fadd", r(&|a, b| a + b, &|a, b| a + b)),
                    (OP_FSUB, "fsub", r(&|a, b| a - b, &|a, b| a - b)),
                    (OP_FMUL, "fmul", r(&|a, b| a * b, &|a, b| a * b)),
                    (OP_FDIV, "fdiv", r(&|a, b| a / b, &|a, b| a / b)),
                ] {
                    if let Some(e) = e {
                        c.b.op(code, ty, 0, d, sa, sb);
                        c.check(format!("{name} ty{ty} {x} {y}"), ty, d, e);
                    }
                }
                let (fx, fy) = if ty == TY_F64 { (x, y) } else { (x as f32 as f64, y as f32 as f64) };
                for (code, name, e) in [
                    (OP_FCMP_EQ, "feq", fx == fy),
                    (OP_FCMP_NE, "fne", fx != fy),
                    (OP_FCMP_LT, "flt", fx < fy),
                    (OP_FCMP_LE, "fle", fx <= fy),
                    (OP_FCMP_GT, "fgt", fx > fy),
                    (OP_FCMP_GE, "fge", fx >= fy),
                ] {
                    let d = c.s(TY_I8, 2);
                    c.b.op(code, ty, 0, d, sa, sb);
                    c.check(format!("{name} ty{ty} {x} {y}"), TY_I8, d, e as u128);
                }
            }
        }
        // neg / sqrt / ext / trunc
        let (sa, sb) = (c.put(TY_I64, 0, x.to_bits() as u128), c.put(TY_I32, 1, (x as f32).to_bits() as u128));
        let d = c.s(TY_F64, 2);
        c.b.op(OP_FNEG, TY_F64, 0, d, sa, 0);
        c.check(format!("fneg f64 {x}"), TY_F64, d, (-x).to_bits() as u128);
        if x >= 0.0 {
            c.b.op(OP_FSQRT, TY_F64, 0, d, sa, 0);
            c.check(format!("fsqrt f64 {x}"), TY_F64, d, x.sqrt().to_bits() as u128);
        }
        c.b.op(OP_FPEXT, TY_F64, 0, d, sb, 0);
        c.check(format!("fpext {x}"), TY_F64, d, (x as f32 as f64).to_bits() as u128);
        let d32 = c.s(TY_F32, 2);
        c.b.op(OP_FPTRUNC, TY_F32, 0, d32, sa, 0);
        c.check(format!("fptrunc {x}"), TY_F32, d32, (x as f32).to_bits() as u128);
    }
}
