use super::*;

pub(super) fn int_tests(c: &mut Ck) {
    for ty in [TY_I8, TY_I16, TY_I32, TY_I64, TY_I128] {
        let m = mask(ty);
        let w = bits(ty) as u128;
        let wide = ty == TY_I128;
        let vs = vals(ty);
        for &a in &vs {
            for &b in &vs {
                let (ia, ib) = (sx(a, ty), sx(b, ty));
                c.bin("add", OP_ADD, ty, a, b, a.wrapping_add(b));
                c.bin("sub", OP_SUB, ty, a, b, a.wrapping_sub(b));
                c.bin("mul", OP_MUL, ty, a, b, a.wrapping_mul(b));
                c.bin("and", OP_AND, ty, a, b, a & b);
                c.bin("or", OP_OR, ty, a, b, a | b);
                c.bin("xor", OP_XOR, ty, a, b, a ^ b);
                for (code, name, r) in [
                    (OP_ICMP_EQ, "eq", a == b),
                    (OP_ICMP_NE, "ne", a != b),
                    (OP_ICMP_ULT, "ult", a < b),
                    (OP_ICMP_ULE, "ule", a <= b),
                    (OP_ICMP_SLT, "slt", ia < ib),
                    (OP_ICMP_SLE, "sle", ia <= ib),
                ] {
                    let (sa, sb) = (c.put(ty, 0, a), c.put(ty, 1, b));
                    let d = c.s(TY_I8, 2);
                    c.b.op(code, ty, 0, d, sa, sb);
                    c.check(format!("icmp_{name} ty{ty} {a:#x} {b:#x}"), TY_I8, d, r as u128);
                }
                for (code, name, r) in [
                    (OP_JMP_EQ, "eq", a == b),
                    (OP_JMP_NE, "ne", a != b),
                    (OP_JMP_ULT, "ult", a < b),
                    (OP_JMP_ULE, "ule", a <= b),
                    (OP_JMP_SLT, "slt", ia < ib),
                    (OP_JMP_SLE, "sle", ia <= ib),
                ] {
                    let (sa, sb) = (c.put(ty, 0, a), c.put(ty, 1, b));
                    let d = c.s(TY_I8, 2);
                    c.b.konst(TY_I8, d, 0);
                    let (t, end) = (c.b.new_block(), c.b.new_block());
                    c.b.jmp_cmp(code, ty, sa, sb, t);
                    c.b.br(end);
                    c.b.place(t);
                    c.b.konst(TY_I8, d, 1);
                    c.b.place(end);
                    c.check(format!("jmp_{name} ty{ty} {a:#x} {b:#x}"), TY_I8, d, r as u128);
                }
                if wide {
                    continue;
                }
                if b < w {
                    c.bin("shl", OP_SHL, ty, a, b, a << b);
                    c.bin("lshr", OP_LSHR, ty, a, b, a >> b);
                    c.bin("ashr", OP_ASHR, ty, a, b, (ia >> b) as u128);
                }
                if b != 0 {
                    c.bin("udiv", OP_UDIV, ty, a, b, a / b);
                    c.bin("urem", OP_UREM, ty, a, b, a % b);
                    c.bin("sdiv", OP_SDIV, ty, a, b, ia.wrapping_div(ib) as u128);
                    c.bin("srem", OP_SREM, ty, a, b, ia.wrapping_rem(ib) as u128);
                }
                // overflow-checked: result at d, flag at d + size
                let sz = 1u32 << TY_LOG2[ty as usize];
                for (code, name, f) in [
                    (OP_ADDOVF_U, "addu", (a + b) > m),
                    (OP_ADDOVF_S, "adds", {
                        let r = ia + ib;
                        r > sx(m >> 1, ty) || r < sx(1u128 << (w - 1), ty)
                    }),
                    (OP_SUBOVF_U, "subu", a < b),
                    (OP_SUBOVF_S, "subs", {
                        let r = ia - ib;
                        r > sx(m >> 1, ty) || r < sx(1u128 << (w - 1), ty)
                    }),
                    (OP_MULOVF_U, "mulu", a.checked_mul(b).is_none_or(|p| p > m)),
                    (OP_MULOVF_S, "muls", {
                        let r = ia.checked_mul(ib);
                        r.is_none_or(|r| r > sx(m >> 1, ty) || r < sx(1u128 << (w - 1), ty))
                    }),
                ] {
                    let (sa, sb) = (c.put(ty, 0, a), c.put(ty, 1, b));
                    let d = c.pair(ty);
                    c.b.op(code, ty, 0, d, sa, sb);
                    let r = match code {
                        OP_ADDOVF_U | OP_ADDOVF_S => a.wrapping_add(b),
                        OP_SUBOVF_U | OP_SUBOVF_S => a.wrapping_sub(b),
                        _ => a.wrapping_mul(b),
                    } & m;
                    c.check(format!("{name} val ty{ty} {a:#x} {b:#x}"), ty, d, r);
                    c.check(format!("{name} flag ty{ty} {a:#x} {b:#x}"), TY_I8, d + sz, f as u128);
                    let _ = sz;
                }
            }
            // unary and immediate forms
            let (ia, _) = (sx(a, ty), 0);
            for (code, name, r) in [(OP_NEG, "neg", a.wrapping_neg()), (OP_NOT, "not", !a)] {
                let sa = c.put(ty, 0, a);
                let d = c.s(ty, 2);
                c.b.op(code, ty, 0, d, sa, 0);
                c.check(format!("{name} ty{ty} {a:#x}"), ty, d, r & m);
            }
            if wide {
                continue;
            }
            for imm in [0u32, 1, 5, 4095, 4096, 70000, 0x1234_5678, 0xFFFF_FFFF] {
                let k = imm as u128;
                for (code, name, r) in [(OP_ADDI, "addi", a.wrapping_add(k)), (OP_SUBI, "subi", a.wrapping_sub(k))] {
                    let sa = c.put(ty, 0, a);
                    let d = c.s(ty, 2);
                    c.b.op(code, ty, 0, d, sa, imm);
                    c.check(format!("{name} ty{ty} {a:#x} {imm}"), ty, d, r & m);
                }
                if imm <= 0xFFFF {
                    for (code, name, r) in
                        [(OP_ANDI, "andi", a & k), (OP_ORI, "ori", a | k), (OP_XORI, "xori", a ^ k)]
                    {
                        let sa = c.put(ty, 0, a);
                        let d = c.s(ty, 2);
                        c.b.op(code, ty, 0, d, sa, imm);
                        c.check(format!("{name} ty{ty} {a:#x} {imm}"), ty, d, r & m);
                    }
                }
                if (imm as u128) < w {
                    for (code, name, r) in
                        [(OP_SHLI, "shli", a << k), (OP_LSHRI, "lshri", a >> k), (OP_ASHRI, "ashri", (ia >> k) as u128)]
                    {
                        let sa = c.put(ty, 0, a);
                        let d = c.s(ty, 2);
                        c.b.op(code, ty, 0, d, sa, imm);
                        c.check(format!("{name} ty{ty} {a:#x} {imm}"), ty, d, r & m);
                    }
                }
            }
        }
    }
}
