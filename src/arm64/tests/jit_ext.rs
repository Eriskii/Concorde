//! Extended ARM64 JIT tests (M8-M21: leaf20, scratch4, FP d-reg promotion, MADD/FMADD, CSEL, bit intrinsics, CMP_SELECT).

use super::make_program;
use crate::arm64::*;
use crate::vm;

#[test]
fn test_jit_m8_imm_shift_mask_ror_and_idx8() {
    let prog = make_program(vec![
        (
            "imm_bitops",
            1,
            8,
            vec![
                encode_insn(OP_SHL_IMM, 1, 0, 0, 7),
                encode_insn(OP_SHR_IMM, 2, 0, 0, 5),
                encode_insn(OP_LSHR_IMM, 3, 0, 0, 5),
                encode_insn(OP_AND_MASK, 4, 0, 0, 8),
                encode_insn(OP_AND_MASK, 5, 0, 0, 31),
                encode_insn(OP_AND_MASK, 6, 0, 0, 32),
                encode_insn(OP_ROR_IMM, 7, 0, 0, 13), // 64-bit ror
                encode_insn(OP_ROR_IMM, 0, 0, 1, 11), // 32-bit ror (zero-extended)
                encode_insn(OP_BIT_XOR, 0, 0, 1, 0),
                encode_insn(OP_BIT_XOR, 0, 0, 2, 0),
                encode_insn(OP_BIT_XOR, 0, 0, 3, 0),
                encode_insn(OP_BIT_XOR, 0, 0, 4, 0),
                encode_insn(OP_BIT_XOR, 0, 0, 5, 0),
                encode_insn(OP_BIT_XOR, 0, 0, 6, 0),
                encode_insn(OP_BIT_XOR, 0, 0, 7, 0),
                encode_insn(OP_RET, 0, 0, 0, 0),
            ],
        ),
        (
            "idx8_mem",
            2,
            8,
            vec![
                encode_insn(OP_ALLOCA, 2, 0, 0, 16),
                encode_insn(OP_LOAD_IMM, 3, 0, 0, 3),
                encode_insn(OP_STORE_IDX8, 2, 3, 0, 0), // buf[3] = arg0 as u8
                encode_insn(OP_LOAD_IMM, 4, 0, 0, 5),
                encode_insn(OP_STORE_IDX8, 2, 4, 1, 0), // buf[5] = arg1 as u8
                encode_insn(OP_LOAD_IDX8, 5, 2, 3, 0),  // r5 = buf[3]
                encode_insn(OP_STORE_IDX8, 2, 3, 0, 1), // buf[3] = 0 (WZR fast path!)
                encode_insn(OP_LOAD_IDX8, 6, 2, 3, 0),  // r6 = 0
                encode_insn(OP_LOAD_IDX8, 7, 2, 4, 0),  // r7 = buf[5]
                encode_insn(OP_SHL_IMM, 5, 5, 0, 16),
                encode_insn(OP_SHL_IMM, 6, 6, 0, 8),
                encode_insn(OP_BIT_OR, 0, 5, 6, 0),
                encode_insn(OP_BIT_OR, 0, 0, 7, 0),
                encode_insn(OP_RET, 0, 0, 0, 0),
            ],
        ),
    ]);
    let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    let jit = bin.into_jit().unwrap();
    for &x in &[0i64, 1, -1, 0x1234_5678_9ABC_DEF0u64 as i64, 0xFEDC_BA98_7654_3210u64 as i64, i64::MIN, i64::MAX] {
        assert_eq!(
            jit.call("imm_bitops", &[x]).unwrap(),
            vm::execute(&prog, "imm_bitops", &[x]).unwrap(),
            "imm_bitops({:#x})",
            x
        );
    }
    assert_eq!(jit.call("idx8_mem", &[0xAB, 0xCD]).unwrap(), vm::execute(&prog, "idx8_mem", &[0xAB, 0xCD]).unwrap());
    assert_eq!(jit.call("idx8_mem", &[0xAB, 0xCD]).unwrap(), 0xAB00CD);
}

#[test]
fn test_jit_m8_leaf20_and_scratch4_liveness_allocation() {
    // 1. leaf20_no_spill: 16 virtual regs, no calls, no alloca -> A64_FN_LEAF_20 (0 spills!)
    let mut leaf20_insns = Vec::new();
    for r in 2u8..16u8 {
        leaf20_insns.push(encode_insn(OP_ADD_IMM, r, r - 1, 0, r as i32));
    }
    for r in 2u8..16u8 {
        leaf20_insns.push(encode_insn(OP_ADD, 0, 0, r, 0));
    }
    leaf20_insns.push(encode_insn(OP_RET, 0, 0, 0, 0));

    // 2. leaf20_spilled_alloca: 24 virtual regs + OP_ALLOCA -> A64_FN_LEAF_20 with r20..r23 spilled
    let mut leaf20_sp = vec![encode_insn(OP_ALLOCA, 2, 0, 0, 32)];
    for r in 3u8..24u8 {
        leaf20_sp.push(encode_insn(OP_ADD_IMM, r, r - 1, 0, 1));
    }
    leaf20_sp.push(encode_insn(OP_STORE64, 2, 23, 0, 0));
    leaf20_sp.push(encode_insn(OP_LOAD64, 22, 2, 0, 0));
    leaf20_sp.push(encode_insn(OP_SUB, 0, 22, 2, 0));
    leaf20_sp.push(encode_insn(OP_RET, 0, 0, 0, 0));

    // 3. scratch4_rec: r0, r1 live across call; r2, r3 NOT live across call -> A64_FN_SCRATCH4 with C=2!
    let rec_pc = (leaf20_insns.len() + leaf20_sp.len()) as i32;
    let scratch4_rec = vec![
        encode_insn(OP_CMP_JZ, 0, 2, CMP_COND_LT | CMP_FLAG_IMM8, 2),
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
        encode_insn(OP_ADD_IMM, 3, 0, 0, -1),
        encode_insn(OP_CALL, 2, 3, 1, rec_pc),
        encode_insn(OP_ADD_IMM, 0, 0, 0, -2),
        encode_insn(OP_ADD, 1, 1, 2, 0),
        encode_insn(OP_CMP_JZ, 0, 2, CMP_COND_LT | CMP_FLAG_IMM8, -4),
        encode_insn(OP_ADD, 1, 0, 1, 0),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];

    let prog = make_program(vec![
        ("leaf20_no_spill", 2, 16, leaf20_insns),
        ("leaf20_spilled_alloca", 1, 24, leaf20_sp),
        ("scratch4_rec", 1, 4, scratch4_rec),
    ]);
    let metas = build_fn_metas(&prog).unwrap();
    assert_ne!(metas[0].max_regs & A64_FN_LEAF_20, 0, "16-reg leaf must use LEAF_20");
    assert_ne!(metas[1].max_regs & A64_FN_LEAF_20, 0, "24-reg alloca leaf must use LEAF_20");
    assert_ne!(metas[2].max_regs & A64_FN_SCRATCH4, 0, "fib-style recursive fn must use SCRATCH4");
    assert_ne!(metas[2].max_regs & A64_FN_SHRINK_WRAP, 0, "fib-style recursive fn must keep SHRINK_WRAP");
    assert_eq!(
        (metas[2].max_regs >> A64_FN_CALLEE_HW_SHIFT) & 0xF,
        2,
        "exact liveness must place only r0,r1 in callee-saved x20..x21 (C=2)"
    );

    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
    assert_eq!(
        jit.call("leaf20_no_spill", &[10, 5]).unwrap(),
        vm::execute(&prog, "leaf20_no_spill", &[10, 5]).unwrap()
    );
    assert_eq!(jit.call("leaf20_spilled_alloca", &[7]).unwrap(), 21);
    for n in [0, 1, 2, 5, 12, 18] {
        assert_eq!(
            jit.call("scratch4_rec", &[n]).unwrap(),
            vm::execute(&prog, "scratch4_rec", &[n]).unwrap(),
            "scratch4_rec({})",
            n
        );
    }
}

#[test]
fn test_jit_m10_fneg_fabs_fcmp_jz_nan_cbz_and_small_alloca() {
    let fneg_fn = vec![encode_insn(OP_FNEG, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
    let fabs_fn = vec![encode_insn(OP_FABS, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];

    let mut fcmp_fns: Vec<(&str, u32, u32, Vec<u64>)> = vec![("fneg_fn", 1, 2, fneg_fn), ("fabs_fn", 1, 2, fabs_fn)];
    let cases: [(&str, u8); 12] = [
        ("feq_jz", CMP_COND_EQ | CMP_FLAG_FLOAT),
        ("fne_jz", CMP_COND_NE | CMP_FLAG_FLOAT),
        ("flt_jz", CMP_COND_LT | CMP_FLAG_FLOAT),
        ("fle_jz", CMP_COND_LE | CMP_FLAG_FLOAT),
        ("fgt_jz", CMP_COND_GT | CMP_FLAG_FLOAT),
        ("fge_jz", CMP_COND_GE | CMP_FLAG_FLOAT),
        ("feq_jnz", CMP_COND_EQ | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
        ("fne_jnz", CMP_COND_NE | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
        ("flt_jnz", CMP_COND_LT | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
        ("fle_jnz", CMP_COND_LE | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
        ("fgt_jnz", CMP_COND_GT | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
        ("fge_jnz", CMP_COND_GE | CMP_FLAG_FLOAT | CMP_FLAG_JNZ),
    ];
    for (name, flags) in cases {
        fcmp_fns.push((
            name,
            2,
            3,
            vec![
                encode_insn(OP_CMP_JZ, 0, 1, flags, 3),
                encode_insn(OP_LOAD_IMM, 2, 0, 0, 1),
                encode_insn(OP_RET, 2, 0, 0, 0),
                encode_insn(OP_LOAD_IMM, 2, 0, 0, 100),
                encode_insn(OP_RET, 2, 0, 0, 0),
            ],
        ));
    }

    fcmp_fns.push((
        "cbz_and_small_alloca",
        1,
        6,
        vec![
            encode_insn(OP_ALLOCA, 1, 0, 0, 16),
            encode_insn(OP_ALLOCA, 2, 0, 0, 32),
            encode_insn(OP_LOAD64, 3, 1, 0, 8),
            encode_insn(OP_LOAD64, 4, 2, 0, 24),
            encode_insn(OP_ADD, 5, 3, 4, 0),
            encode_insn(OP_CMP_JZ, 0, 0, CMP_COND_EQ | CMP_FLAG_IMM8, 3),
            encode_insn(OP_ADD_IMM, 5, 5, 0, 77),
            encode_insn(OP_RET, 5, 0, 0, 0),
            encode_insn(OP_CMP_JZ, 0, 0, CMP_COND_NE | CMP_FLAG_IMM8, 3),
            encode_insn(OP_ADD_IMM, 5, 5, 0, 99),
            encode_insn(OP_RET, 5, 0, 0, 0),
            encode_insn(OP_RET, 5, 0, 0, 0),
        ],
    ));

    let prog = make_program(fcmp_fns);
    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();

    for x in [0.0f64, -0.0, 3.25, -7.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN] {
        let bits = x.to_bits() as i64;
        assert_eq!(jit.call("fneg_fn", &[bits]).unwrap(), (-x).to_bits() as i64);
        assert_eq!(jit.call("fabs_fn", &[bits]).unwrap(), x.abs().to_bits() as i64);
    }

    let pairs =
        [(1.0f64, 2.0f64), (2.0, 2.0), (3.0, 2.0), (-0.0, 0.0), (f64::NAN, 1.0), (1.0, f64::NAN), (f64::NAN, f64::NAN)];
    for (name, _) in cases {
        for (l, r) in pairs {
            let lb = l.to_bits() as i64;
            let rb = r.to_bits() as i64;
            assert_eq!(
                jit.call(name, &[lb, rb]).unwrap(),
                vm::execute(&prog, name, &[lb, rb]).unwrap(),
                "float CMP_JZ mismatch on {}({}, {})",
                name,
                l,
                r
            );
        }
    }

    assert_eq!(jit.call("cbz_and_small_alloca", &[0]).unwrap(), 77);
    assert_eq!(jit.call("cbz_and_small_alloca", &[5]).unwrap(), 99);
    assert_eq!(jit.call("cbz_and_small_alloca", &[-1]).unwrap(), 99);
}

#[test]
fn test_jit_m13_fp_dreg_promotion_and_scratch_x0() {
    // 1. Leaf FP loop with pure-FP virtual regs (r2, r3, r4, r5, r6) promoted directly to hardware `d`-regs!
    // Computes sum_{k=1..=n} sqrt((k as f64) * 2.5 + 0.5) stored/loaded through stack slot.
    let fp_loop = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 16),           // r1 = stack slot (int)
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),          // r2 = 0.0 (pure FP -> d-reg!)
        encode_insn(OP_STORE64, 1, 2, 0, 0),           // [r1 + 0] = 0.0 (STR d, [x])
        encode_insn(OP_LOAD_IMM, 7, 0, 0, 1),          // r7 = k = 1 (int)
        encode_insn(OP_CMP_JZ, 7, 0, CMP_COND_LE, 14), // if !(k <= n) -> 18
        encode_insn(OP_I64_TO_F64, 3, 7, 0, 0),        // r3 = k as f64 (pure FP -> d-reg!)
        encode_insn(OP_LOAD_IMM, 8, 0, 0, 5),          // r8 = 5 (int)
        encode_insn(OP_I64_TO_F64, 4, 8, 0, 0),        // r4 = 5.0 (pure FP -> d-reg!)
        encode_insn(OP_LOAD_IMM, 9, 0, 0, 2),          // r9 = 2 (int)
        encode_insn(OP_I64_TO_F64, 5, 9, 0, 0),        // r5 = 2.0 (pure FP -> d-reg!)
        encode_insn(OP_FDIV, 4, 4, 5, 0),              // r4 = 2.5
        encode_insn(OP_FMUL, 3, 3, 4, 0),              // r3 = k * 2.5
        encode_insn(OP_FNEG, 6, 3, 0, 0),              // r6 = -(k * 2.5)
        encode_insn(OP_FABS, 6, 6, 0, 0),              // r6 = |-(k * 2.5)|
        encode_insn(OP_FSQRT, 3, 6, 0, 0),             // r3 = sqrt(...)
        encode_insn(OP_LOAD64, 2, 1, 0, 0),            // r2 = [r1 + 0] (LDR d, [x])
        encode_insn(OP_FADD, 2, 2, 3, 0),              // r2 += r3
        encode_insn(OP_STORE64, 1, 2, 0, 0),           // [r1 + 0] = r2
        encode_insn(OP_ADD_IMM, 7, 7, 0, 1),           // k += 1
        encode_insn(OP_JMP, 0, 0, 0, -15),             // -> 4
        encode_insn(OP_LOAD64, 2, 1, 0, 0),            // 20: load final sum
        encode_insn(OP_RET, 2, 0, 0, 0),               // 21: return f64 bits
    ];
    // Fix branch target of CMP_JZ at pc=4 -> pc=20 (+16):
    let mut fp_loop = fp_loop;
    fp_loop[4] = encode_insn(OP_CMP_JZ, 7, 0, CMP_COND_LE, 16);

    // 2. Single-arg recursive function exercising A64_FN_SCRATCH_X0 + zero-MOV CALL!
    let sum_down = vec![
        encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LT | CMP_FLAG_IMM8, 2),
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_ADD_IMM, 1, 0, 0, -1),
        encode_insn(OP_CALL, 1, 1, 1, 22), // self-call at pc=22 (`base=r1, dst=r1` -> x0!)
        encode_insn(OP_ADD, 1, 0, 1, 0),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];

    let prog = make_program(vec![("fp_loop", 1, 10, fp_loop), ("sum_down", 1, 2, sum_down)]);
    let metas = build_fn_metas(&prog).unwrap();
    let fp_mask = metas[0].param_count >> 9;
    assert_ne!(fp_mask & (1 << 2), 0, "r2 must be promoted to hardware FP d-reg");
    assert_ne!(fp_mask & (1 << 3), 0, "r3 must be promoted to hardware FP d-reg");
    assert_ne!(fp_mask & (1 << 4), 0, "r4 must be promoted to hardware FP d-reg");
    assert_ne!(fp_mask & (1 << 5), 0, "r5 must be promoted to hardware FP d-reg");
    assert_ne!(fp_mask & (1 << 6), 0, "r6 must be promoted to hardware FP d-reg");
    assert_eq!(fp_mask & (1 << 7), 0, "integer loop counter r7 must NOT be in fp_mask");
    assert_ne!(metas[1].max_regs & A64_FN_SCRATCH_X0, 0, "sum_down must enable A64_FN_SCRATCH_X0");

    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
    for n in [0, 1, 5, 25] {
        assert_eq!(
            jit.call("fp_loop", &[n]).unwrap(),
            vm::execute(&prog, "fp_loop", &[n]).unwrap(),
            "fp_loop({}) mismatch",
            n
        );
    }
    for n in [0, 1, 10, 50] {
        assert_eq!(
            jit.call("sum_down", &[n]).unwrap(),
            vm::execute(&prog, "sum_down", &[n]).unwrap(),
            "sum_down({}) mismatch",
            n
        );
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_jit_m16_madd_msub_fmadd_leaf15_leaf23_and_nonleaf_fp() {
    // 1. 15-register zero-prologue LEAF_FAST using r0..r14 (x0..x8, x12..x17) + OP_MADD / OP_MSUB!
    let leaf15 = vec![
        encode_insn(OP_ADD_IMM, 8, 0, 0, 1),  // r8  -> x8
        encode_insn(OP_ADD_IMM, 9, 1, 0, 2),  // r9  -> x12
        encode_insn(OP_ADD_IMM, 10, 2, 0, 3), // r10 -> x13
        encode_insn(OP_MADD, 11, 8, 9, 10),   // r11 -> x14 = r8 * r9 + r10
        encode_insn(OP_MSUB, 12, 0, 1, 11),   // r12 -> x15 = r11 - r0 * r1
        encode_insn(OP_ADD, 13, 11, 12, 0),   // r13 -> x16
        encode_insn(OP_MADD, 14, 13, 2, 8),   // r14 -> x17 = r13 * r2 + r8
        encode_insn(OP_RET, 14, 0, 0, 0),
    ];

    // 2. 23-register zero-spill LEAF_23 (r0..r22 -> x0..x8, x12..x17, x20..x27)!
    let mut leaf23 = Vec::new();
    for r in 2..22u8 {
        leaf23.push(encode_insn(OP_ADD_IMM, r, r - 1, 0, r as i32));
    }
    leaf23.push(encode_insn(OP_MADD, 22, 15, 20, 21));
    leaf23.push(encode_insn(OP_ADD, 22, 22, 8, 0));
    leaf23.push(encode_insn(OP_ADD, 22, 22, 14, 0));
    leaf23.push(encode_insn(OP_RET, 22, 0, 0, 0));

    // 3. Exact IEEE-754 single-rounding FMADD test (leaf + spilled non-leaf):
    //    For x = 1.0 + 2^-52, y = 1.0 + 2^-52, z = -(1.0 + 2^-51):
    //    separate x*y + z == 0.0, whereas IEEE-754 x.mul_add(y, z) == 2^-104 != 0.0!
    let fmadd_leaf = vec![
        encode_insn(OP_FMADD, 3, 0, 1, 2), // r3 -> d-reg!
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];

    // 4. Non-leaf SCRATCH7 (callee_hw=1, scratch r1..r7 -> x12..x17, x8) + non-leaf FP d-reg promotion!
    let id2 = vec![encode_insn(OP_ADD, 2, 0, 1, 0), encode_insn(OP_RET, 2, 0, 0, 0)];
    let id2_pc = (leaf15.len() + leaf23.len() + fmadd_leaf.len()) as u32;
    let nonleaf_scratch7_fp = vec![
        // r0 is live across call (callee_hw = 1 -> x20); r1..r7 are scratch (x12..x17, x8)!
        // r9, r10, r11, r12 are pure FP above callee_hw -> promoted to hardware d-regs!
        encode_insn(OP_ALLOCA, 1, 0, 0, 16), // r1 = stack slot (used before call? no, after!)
        encode_insn(OP_MOV, 2, 0, 0, 0),     // arg0
        encode_insn(OP_ADD_IMM, 3, 0, 0, 5), // arg1
        encode_insn(OP_CALL, 4, 2, 2, id2_pc as i32), // r4 = id2(r0, r0+5) = 2*r0+5 (max_call_argc=2 -> NO SCRATCH_X0 -> exercises x8!)
        encode_insn(OP_ADD_IMM, 5, 4, 0, 1),          // r5 -> x16
        encode_insn(OP_ADD_IMM, 6, 5, 0, 2),          // r6 -> x17
        encode_insn(OP_ADD_IMM, 7, 6, 0, 3),          // r7 -> x8!
        encode_insn(OP_I64_TO_F64, 9, 0, 0, 0),       // r9  -> promoted d-reg! (r0 as f64)
        encode_insn(OP_I64_TO_F64, 10, 4, 0, 0),      // r10 -> promoted d-reg!
        encode_insn(OP_I64_TO_F64, 11, 7, 0, 0),      // r11 -> promoted d-reg!
        encode_insn(OP_FMADD, 12, 9, 10, 11),         // r12 -> promoted d-reg! (r9 * r10 + r11)
        encode_insn(OP_ALLOCA, 8, 0, 0, 16),          // stack slot (spilled int reg!)
        encode_insn(OP_STORE64, 8, 12, 0, 0),         // STR d-reg -> [spilled x]
        encode_insn(OP_LOAD64, 12, 8, 0, 0),          // LDR d-reg <- [spilled x]
        encode_insn(OP_F64_TO_I64, 6, 12, 0, 0),
        encode_insn(OP_RET, 6, 0, 0, 0),
    ];

    let prog = make_program(vec![
        ("leaf15", 3, 15, leaf15),
        ("leaf23", 2, 23, leaf23),
        ("fmadd_leaf", 3, 4, fmadd_leaf),
        ("id2", 2, 3, id2),
        ("nonleaf_scratch7_fp", 1, 13, nonleaf_scratch7_fp),
    ]);
    let metas = build_fn_metas(&prog).unwrap();
    assert_ne!(metas[0].max_regs & A64_FN_LEAF_FAST, 0, "15-reg leaf must use LEAF_FAST");
    assert_ne!(metas[1].max_regs & A64_FN_LEAF_20, 0, "23-reg leaf must use LEAF_23");
    assert_ne!(metas[4].max_regs & A64_FN_SCRATCH4, 0, "nonleaf must use SCRATCH7");
    assert_eq!(metas[4].max_regs & A64_FN_SCRATCH_X0, 0, "2-arg call must not set SCRATCH_X0");
    let nl_fp_mask = metas[4].param_count >> 9;
    assert_ne!(nl_fp_mask & (1 << 9), 0, "nonleaf r9 must be promoted to hardware d-reg");
    assert_ne!(nl_fp_mask & (1 << 12), 0, "nonleaf r12 (above spill_base!) must be promoted to hardware d-reg");

    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
    for (a, b, c) in [(3, 7, 11), (-5, 19, -2), (1000, -333, 42)] {
        assert_eq!(jit.call("leaf15", &[a, b, c]).unwrap(), vm::execute(&prog, "leaf15", &[a, b, c]).unwrap());
        assert_eq!(jit.call("leaf23", &[a, b]).unwrap(), vm::execute(&prog, "leaf23", &[a, b]).unwrap());
    }
    // Single-rounding FMA proof!
    let eps = f64::EPSILON; // 2^-52
    let x = 1.0 + eps;
    let z = -(1.0 + 2.0 * eps);
    let expected_fma = x.mul_add(x, z);
    assert_ne!(expected_fma, 0.0, "IEEE-754 FMA must preserve 2^-104 residual");
    assert_eq!(x * x + z, 0.0, "non-fused mul+add rounds residual away to 0.0");
    let got_bits = jit.call("fmadd_leaf", &[x.to_bits() as i64, x.to_bits() as i64, z.to_bits() as i64]).unwrap();
    assert_eq!(got_bits, expected_fma.to_bits() as i64, "ARM64 FMADD must produce exact single-rounding IEEE-754 bits");
    assert_eq!(
        got_bits,
        vm::execute(&prog, "fmadd_leaf", &[x.to_bits() as i64, x.to_bits() as i64, z.to_bits() as i64]).unwrap()
    );

    for n in [-7, 0, 4, 21] {
        let exp = vm::execute(&prog, "nonleaf_scratch7_fp", &[n]).unwrap();
        assert_eq!(jit.call("nonleaf_scratch7_fp", &[n]).unwrap(), exp, "nonleaf_scratch7_fp({n})");
    }
}

#[test]
fn test_jit_m18_select_csel_and_fcsel() {
    // 1. Integer CSEL (including operand aliasing dst == cond!)
    let int_sel = vec![
        encode_insn(OP_LT, 3, 0, 1, 0),     // r3 = (a < b)
        encode_insn(OP_SELECT, 3, 0, 1, 3), // r3 = if r3 != 0 { a } else { b } (dst == cond!)
        encode_insn(OP_SELECT, 4, 3, 2, 0), // r4 = if a != 0 { r3 } else { c }
        encode_insn(OP_RET, 4, 0, 0, 0),
    ];
    // 2. Pure-FP FCSEL keeping promoted hardware d-regs!
    let fp_sel = vec![
        encode_insn(OP_I64_TO_F64, 3, 0, 0, 0), // r3 -> d-reg!
        encode_insn(OP_I64_TO_F64, 4, 1, 0, 0), // r4 -> d-reg!
        encode_insn(OP_FLT, 5, 3, 4, 0),        // r5 (int) = (r3 < r4)
        encode_insn(OP_SELECT, 6, 3, 4, 5),     // r6 -> d-reg via FCSEL!
        encode_insn(OP_FADD, 6, 6, 3, 0),
        encode_insn(OP_F64_TO_I64, 7, 6, 0, 0),
        encode_insn(OP_RET, 7, 0, 0, 0),
    ];
    let prog = make_program(vec![("int_sel", 3, 5, int_sel), ("fp_sel", 2, 8, fp_sel)]);
    let metas = build_fn_metas(&prog).unwrap();
    let fp_mask = metas[1].param_count >> 9;
    assert_ne!(fp_mask & (1 << 3), 0, "r3 must stay promoted d-reg across OP_SELECT");
    assert_ne!(fp_mask & (1 << 4), 0, "r4 must stay promoted d-reg across OP_SELECT");
    assert_ne!(fp_mask & (1 << 6), 0, "r6 (OP_SELECT dst) must stay promoted d-reg (FCSEL!)");
    assert_eq!(fp_mask & (1 << 5), 0, "r5 (OP_SELECT cond) must stay integer GPR");

    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
    for (a, b, c) in [(0, 10, 99), (5, 10, 99), (20, 10, 99), (-7, -20, 42)] {
        assert_eq!(jit.call("int_sel", &[a, b, c]).unwrap(), vm::execute(&prog, "int_sel", &[a, b, c]).unwrap());
        assert_eq!(jit.call("fp_sel", &[a, b]).unwrap(), vm::execute(&prog, "fp_sel", &[a, b]).unwrap());
    }
}

#[test]
fn test_jit_m20_hw_bit_intrinsics_clz_ctz_bswap_popcnt() {
    // Test 64-bit & 32-bit CLZ, CTZ, BSWAP, POPCNT + verify SIMD POPCNT preserves promoted FP d-regs!
    let f_clz64 = vec![encode_insn(OP_CLZ, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
    let f_clz32 = vec![encode_insn(OP_CLZ, 1, 0, 1, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
    let f_ctz64 = vec![encode_insn(OP_CTZ, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
    let f_ctz32 = vec![encode_insn(OP_CTZ, 1, 0, 1, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
    let f_rev64 = vec![encode_insn(OP_BSWAP, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
    let f_rev32 = vec![encode_insn(OP_BSWAP, 1, 0, 1, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
    let f_pop64 = vec![encode_insn(OP_POPCNT, 1, 0, 0, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
    let f_pop32 = vec![encode_insn(OP_POPCNT, 1, 0, 1, 0), encode_insn(OP_RET, 1, 0, 0, 0)];
    // Promoted FP d-reg alive across OP_POPCNT (d0 scratch must NEVER clobber d2..d7!)
    let f_pop_fp = vec![
        encode_insn(OP_I64_TO_F64, 2, 1, 0, 0), // r2 -> promoted FP d2!
        encode_insn(OP_POPCNT, 3, 0, 0, 0),
        encode_insn(OP_POPCNT, 4, 0, 1, 0),
        encode_insn(OP_ADD, 3, 3, 4, 0),
        encode_insn(OP_FADD, 2, 2, 2, 0),
        encode_insn(OP_F64_TO_I64, 5, 2, 0, 0),
        encode_insn(OP_ADD, 5, 5, 3, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    let prog = make_program(vec![
        ("clz64", 1, 2, f_clz64),
        ("clz32", 1, 2, f_clz32),
        ("ctz64", 1, 2, f_ctz64),
        ("ctz32", 1, 2, f_ctz32),
        ("rev64", 1, 2, f_rev64),
        ("rev32", 1, 2, f_rev32),
        ("pop64", 1, 2, f_pop64),
        ("pop32", 1, 2, f_pop32),
        ("pop_fp", 2, 6, f_pop_fp),
    ]);
    let metas = build_fn_metas(&prog).unwrap();
    assert_ne!((metas[8].param_count >> 9) & (1 << 2), 0, "r2 must stay promoted FP d-reg across OP_POPCNT");
    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
    for &v in &[
        0i64,
        1,
        -1,
        i64::MIN,
        i64::MAX,
        0x0000_0000_8000_0000u64 as i64,
        0x0000_0000_FFFF_FFFFu64 as i64,
        0x0123_4567_89AB_CDEFu64 as i64,
        0xDEAD_BEEF_0000_0000u64 as i64,
    ] {
        for name in ["clz64", "clz32", "ctz64", "ctz32", "rev64", "rev32", "pop64", "pop32"] {
            let exp = vm::execute(&prog, name, &[v]).unwrap();
            assert_eq!(jit.call(name, &[v]).unwrap(), exp, "{}({:#x})", name, v as u64);
        }
        let exp_fp = vm::execute(&prog, "pop_fp", &[v, 42]).unwrap();
        assert_eq!(jit.call("pop_fp", &[v, 42]).unwrap(), exp_fp, "pop_fp({:#x})", v as u64);
    }
}

#[test]
fn test_jit_m21_cmp_select_int_imm_and_fp_nan() {
    let pack = |lhs: u8, rhs: u8, fl: u8| -> i32 { (lhs as i32) | ((rhs as i32) << 8) | ((fl as i32) << 16) };
    // 1. Integer reg + imm8 + imm_sh12 + unsigned OP_CMP_SELECT
    let int_cs = vec![
        encode_insn(OP_CMP_SELECT, 4, 2, 3, pack(0, 1, CMP_COND_LT)),
        encode_insn(OP_CMP_SELECT, 5, 4, 2, pack(0, 10, CMP_COND_GE | CMP_FLAG_IMM8)),
        encode_insn(
            OP_CMP_SELECT,
            6,
            5,
            3,
            pack(1, 1, CMP_COND_LT | CMP_FLAG_UNSIGNED | CMP_FLAG_IMM8 | CMP_FLAG_IMM_SH12),
        ),
        encode_insn(OP_RET, 6, 0, 0, 0),
    ];
    // 2. Float NaN-exact OP_CMP_SELECT keeping promoted hardware d-regs (FCMP + FCSEL!)
    let mk_fp_cs = |cc: u8| {
        vec![
            encode_insn(OP_FADD, 4, 0, 0, 0), // r4 = a + a (marks r0, r4 as FP d-regs)
            encode_insn(OP_FADD, 5, 1, 1, 0), // r5 = b + b (marks r1, r5 as FP d-regs)
            encode_insn(OP_CMP_SELECT, 6, 4, 5, pack(0, 1, cc | CMP_FLAG_FLOAT)),
            encode_insn(OP_FADD, 6, 6, 0, 0),
            encode_insn(OP_RET, 6, 0, 0, 0),
        ]
    };
    let prog = make_program(vec![
        ("int_cs", 4, 7, int_cs),
        ("fp_eq", 2, 7, mk_fp_cs(CMP_COND_EQ)),
        ("fp_ne", 2, 7, mk_fp_cs(CMP_COND_NE)),
        ("fp_lt", 2, 7, mk_fp_cs(CMP_COND_LT)),
        ("fp_le", 2, 7, mk_fp_cs(CMP_COND_LE)),
        ("fp_gt", 2, 7, mk_fp_cs(CMP_COND_GT)),
        ("fp_ge", 2, 7, mk_fp_cs(CMP_COND_GE)),
    ]);
    let metas = build_fn_metas(&prog).unwrap();
    assert_ne!((metas[1].param_count >> 9) & (1 << 6), 0, "fp OP_CMP_SELECT dst must stay promoted FP d-reg");
    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();
    for &(a, b, c, d) in &[(-5i64, 3, 100, 200), (12, 3, 100, 200), (12, 5000, 100, 200), (0, -1, 77, 88)] {
        let exp = vm::execute(&prog, "int_cs", &[a, b, c, d]).unwrap();
        assert_eq!(jit.call("int_cs", &[a, b, c, d]).unwrap(), exp);
    }
    let vals = [0.0f64, -0.0, 1.5, -2.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    for &x in &vals {
        for &y in &vals {
            let xb = x.to_bits() as i64;
            let yb = y.to_bits() as i64;
            for name in ["fp_eq", "fp_ne", "fp_lt", "fp_le", "fp_gt", "fp_ge"] {
                let exp = vm::execute(&prog, name, &[xb, yb]).unwrap();
                let got = jit.call(name, &[xb, yb]).unwrap();
                assert_eq!(got as u64, exp as u64, "{}({}, {})", name, x, y);
            }
        }
    }
}

#[test]
fn test_jit_m27_magic_div_mod_and_tbz() {
    let divisors: [u32; 10] = [3, 5, 7, 9, 10, 13, 100, 10_000, 65_537, 0x7FFF_FFFF];
    let mut fns: Vec<(String, u32, u32, Vec<u64>)> = Vec::new();
    for &d in &divisors {
        // Test both separate dst/src and in-place aliasing (a == b).
        fns.push((
            format!("div_{d}"),
            1,
            2,
            vec![encode_insn(OP_UDIV_IMM, 1, 0, 0, d as i32), encode_insn(OP_RET, 1, 0, 0, 0)],
        ));
        fns.push((
            format!("mod_{d}"),
            1,
            2,
            vec![encode_insn(OP_UMOD_IMM, 0, 0, 0, d as i32), encode_insn(OP_RET, 0, 0, 0, 0)],
        ));
    }
    // Spilled reg test for OP_UDIV_IMM / OP_UMOD_IMM (force spill via OP_ALLOCA + r24).
    let spilled_divmod = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 16),
        encode_insn(OP_MOV, 24, 0, 0, 0),
        encode_insn(OP_UDIV_IMM, 25, 24, 0, 10_000),
        encode_insn(OP_UMOD_IMM, 24, 24, 0, 10_000),
        encode_insn(OP_ADD, 0, 25, 24, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    fns.push(("spilled_divmod".to_string(), 1, 26, spilled_divmod));

    // Short TBZ/TBNZ across bits 0, 1, 31, 32, 63 (exercises b5=0 and b5=1, c=0 and c=1).
    let tbz_short = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
        encode_insn(OP_TBZ, 0, 0, 0, 2), // if bit 0 == 0 -> skip +1
        encode_insn(OP_ADD_IMM, 1, 1, 0, 1),
        encode_insn(OP_TBZ, 0, 1, 1, 2), // if bit 1 != 0 -> skip +2
        encode_insn(OP_ADD_IMM, 1, 1, 0, 2),
        encode_insn(OP_TBZ, 0, 31, 0, 2), // if bit 31 == 0 -> skip +4
        encode_insn(OP_ADD_IMM, 1, 1, 0, 4),
        encode_insn(OP_TBZ, 0, 32, 1, 2), // if bit 32 != 0 -> skip +8
        encode_insn(OP_ADD_IMM, 1, 1, 0, 8),
        encode_insn(OP_TBZ, 0, 63, 0, 2), // if bit 63 == 0 -> skip +16
        encode_insn(OP_ADD_IMM, 1, 1, 0, 16),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    fns.push(("tbz_short".to_string(), 1, 2, tbz_short));

    // Long TBZ fallback (> 640 insns -> !A64_FN_SHORT_TBZ -> 2-insn TBNZ/TBZ +2; B rel26).
    let mut tbz_long = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 100),
        encode_insn(OP_TBZ, 0, 35, 0, 650), // jump over 649 NOPs + ADD_IMM if bit 35 == 0
        encode_insn(OP_ADD_IMM, 1, 1, 0, 7),
    ];
    for _ in 0..648 {
        tbz_long.push(encode_insn(OP_NOP, 0, 0, 0, 0));
    }
    tbz_long.push(encode_insn(OP_TBZ, 0, 63, 1, 2)); // jump over ADD_IMM if bit 63 != 0
    tbz_long.push(encode_insn(OP_ADD_IMM, 1, 1, 0, 13));
    tbz_long.push(encode_insn(OP_RET, 1, 0, 0, 0));
    fns.push(("tbz_long".to_string(), 1, 2, tbz_long));

    let fn_refs: Vec<(&str, u32, u32, Vec<u64>)> =
        fns.iter().map(|(n, p, r, c)| (n.as_str(), *p, *r, c.clone())).collect();
    let prog = make_program(fn_refs);
    let metas = build_fn_metas(&prog).unwrap();
    let short_meta = metas.iter().find(|m| m.code_len == 12).unwrap();
    let long_meta = metas.iter().find(|m| m.code_len > 640).unwrap();
    assert_ne!(short_meta.max_regs & A64_FN_SHORT_TBZ, 0, "short fn must set A64_FN_SHORT_TBZ");
    assert_eq!(long_meta.max_regs & A64_FN_SHORT_TBZ, 0, ">640 insn fn must clear A64_FN_SHORT_TBZ");

    let cpu_bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    if let Ok(backend) = Arm64Backend::new() {
        let gpu_bin = backend.compile(&prog).unwrap();
        assert_eq!(
            cpu_bin.words, gpu_bin.words,
            "GPU and CPU ARM64 emission must be 100% bit-identical for M27 opcodes!"
        );
    }

    let jit = cpu_bin.into_jit().unwrap();
    let base_inputs: [i64; 9] =
        [0, 1, 2, 12345, 999999999, 1 << 31, (1i64 << 40) + 777, (1i64 << 62) + 12345, i64::MAX];
    for &d in &divisors {
        let d_name = format!("div_{d}");
        let m_name = format!("mod_{d}");
        let d64 = d as i64;
        for &n in base_inputs.iter().chain(&[d64 - 1, d64, d64 + 1, 2 * d64 - 1]) {
            assert_eq!(jit.call(&d_name, &[n]).unwrap(), vm::execute(&prog, &d_name, &[n]).unwrap(), "{d_name}({n})");
            assert_eq!(jit.call(&m_name, &[n]).unwrap(), vm::execute(&prog, &m_name, &[n]).unwrap(), "{m_name}({n})");
        }
    }
    for &n in &base_inputs {
        assert_eq!(jit.call("spilled_divmod", &[n]).unwrap(), vm::execute(&prog, "spilled_divmod", &[n]).unwrap());
    }
    for &mask in &[
        0i64,
        1,
        2,
        3,
        1i64 << 31,
        1i64 << 32,
        1i64 << 35,
        i64::MIN,
        -1i64,
        (1i64 << 35) | (1i64 << 63) | 1,
        (1i64 << 31) | (1i64 << 32) | 2,
    ] {
        assert_eq!(jit.call("tbz_short", &[mask]).unwrap(), vm::execute(&prog, "tbz_short", &[mask]).unwrap());
        assert_eq!(jit.call("tbz_long", &[mask]).unwrap(), vm::execute(&prog, "tbz_long", &[mask]).unwrap());
    }
}

#[test]
fn test_jit_m29_fmov_imm8_and_load64_fusion() {
    // Exhaustively test all 256 AArch64 8-bit FP immediates + +0.0, -0.0, PI, and GPR 64-bit fused loads!
    let mut fns: Vec<(String, u32, u32, Vec<u64>)> = Vec::new();
    let mut expected_bits: Vec<(String, u64)> = Vec::new();
    for imm8 in 0u32..=255 {
        let sign = ((imm8 >> 7) & 1) as u64;
        let exp = ((((imm8 >> 4) & 7) ^ 4) + 1020) as u64;
        let mant = (imm8 & 0xF) as u64;
        let bits = (sign << 63) | (exp << 52) | (mant << 48);
        assert_eq!(enc::encode_f64_imm8(bits), Some(imm8 as u8), "roundtrip imm8={imm8:#x}");
        let lo = bits as u32 as i32;
        let hi = (bits >> 32) as u32 as i32;
        let name = format!("fimm_{imm8}");
        // r1 is promoted to FP d-reg via FADD r1, r1, r0 (caller passes +0.0 -> r1 + 0.0 == r1 except -0.0, so pass -0.0? No: FNEG twice!)
        let code = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, lo),
            encode_insn(OP_LOAD_HI32, 1, 0, 0, hi),
            encode_insn(OP_FNEG, 1, 1, 0, 0),
            encode_insn(OP_FNEG, 1, 1, 0, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];
        fns.push((name.clone(), 0, 2, code));
        expected_bits.push((name, bits));
    }
    // Special FP constants: +0.0 (FMOV Dd, XZR), -0.0 (must preserve sign bit!), PI (non-imm8), and GPR 64-bit loads.
    for (name, bits) in
        [("fp_pos0", 0.0_f64.to_bits()), ("fp_neg0", (-0.0_f64).to_bits()), ("fp_pi", core::f64::consts::PI.to_bits())]
    {
        let code = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, bits as u32 as i32),
            encode_insn(OP_LOAD_HI32, 1, 0, 0, (bits >> 32) as u32 as i32),
            encode_insn(OP_FNEG, 1, 1, 0, 0),
            encode_insn(OP_FNEG, 1, 1, 0, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];
        fns.push((name.to_string(), 0, 2, code));
        expected_bits.push((name.to_string(), bits));
    }
    for (name, bits) in [
        ("gpr_u32_hi0", 0x0000_0000_B5C0_FBCFu64),
        ("gpr_full64", 0xDEAD_BEEF_CAFE_BABEu64),
        ("gpr_hi_neg1", 0xFFFF_FFFF_1234_5678u64),
    ] {
        let code = vec![
            encode_insn(OP_LOAD_IMM, 1, 0, 0, bits as u32 as i32),
            encode_insn(OP_LOAD_HI32, 1, 0, 0, (bits >> 32) as u32 as i32),
            encode_insn(OP_ADD, 1, 1, 0, 0),
            encode_insn(OP_RET, 1, 0, 0, 0),
        ];
        fns.push((name.to_string(), 1, 2, code));
        expected_bits.push((name.to_string(), bits));
    }
    let fn_refs: Vec<(&str, u32, u32, Vec<u64>)> =
        fns.iter().map(|(n, p, r, c)| (n.as_str(), *p, *r, c.clone())).collect();
    let prog = make_program(fn_refs);
    let cpu_bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    if let Ok(backend) = Arm64Backend::new() {
        let gpu_bin = backend.compile(&prog).unwrap();
        assert_eq!(
            cpu_bin.words, gpu_bin.words,
            "GPU and CPU ARM64 emission must be 100% bit-identical for M29 FMOV/LOAD64 fusion!"
        );
    }
    // Verify `fimm_112` (1.0) is tiny (<= 6 words total: FMOV #1.0 + FNEG + FNEG + FMOV x0,d + RET)!
    let f1_off = cpu_bin.functions["fimm_112"].word_offset as usize;
    let f2_off = cpu_bin.functions["fimm_113"].word_offset as usize;
    assert!(f2_off - f1_off <= 6, "expected fused 1-word FMOV Dd, #imm8, got {} words", f2_off - f1_off);

    let jit = cpu_bin.into_jit().unwrap();
    for (name, exp) in &expected_bits {
        if name.starts_with("gpr_") {
            let got = jit.call(name, &[7]).unwrap() as u64;
            assert_eq!(got, exp.wrapping_add(7), "{name}");
        } else {
            let got = jit.call(name, &[]).unwrap() as u64;
            assert_eq!(got, *exp, "{name}: got {got:#018x}, exp {exp:#018x}");
        }
    }
}

#[test]
fn test_jit_m31_bic_and_add_shl() {
    // Hardware registers (LEAF_FAST) + spilled registers (max_regs=28) exercising OP_BIT_BIC and OP_ADD_SHL (ADD & SUB).
    let hw_fn = vec![
        encode_insn(OP_BIT_BIC, 3, 0, 1, 0),        // r3 = r0 & !r1
        encode_insn(OP_ADD_SHL, 4, 3, 2, 4),        // r4 = r3 + (r2 << 4)
        encode_insn(OP_ADD_SHL, 5, 4, 1, 0x80 | 6), // r5 = r4 - (r1 << 6)
        encode_insn(OP_ADD_SHL, 6, 5, 0, 63),       // r6 = r5 + (r0 << 63)
        encode_insn(OP_ADD_SHL, 7, 6, 2, 0x80 | 1), // r7 = r6 - (r2 << 1)
        encode_insn(OP_BIT_BIC, 0, 7, 2, 0),        // r0 = r7 & !r2
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    let spill_fn = vec![
        encode_insn(OP_MOV, 24, 0, 0, 0),
        encode_insn(OP_MOV, 25, 1, 0, 0),
        encode_insn(OP_MOV, 26, 2, 0, 0),
        encode_insn(OP_BIT_BIC, 27, 24, 25, 0),
        encode_insn(OP_ADD_SHL, 24, 27, 26, 3),
        encode_insn(OP_ADD_SHL, 25, 24, 25, 0x80 | 5),
        encode_insn(OP_RET, 25, 0, 0, 0),
    ];
    let prog = make_program(vec![("hw_ops", 3, 8, hw_fn), ("spill_ops", 3, 28, spill_fn)]);
    let cpu_bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    if let Ok(backend) = Arm64Backend::new() {
        let gpu_bin = backend.compile(&prog).unwrap();
        assert_eq!(cpu_bin.words, gpu_bin.words, "GPU and CPU ARM64 emission must match for M31 BIC & ADD_SHL");
    }
    let jit = cpu_bin.into_jit().unwrap();
    for &(a, b, c) in &[(0xF0F0_1234i64, 0x0FF0_00AA, 17), (-1, 0x5555_5555, -9), (0, 0, 0), (1, -1, 12345)] {
        for name in &["hw_ops", "spill_ops"] {
            let exp = vm::execute(&prog, name, &[a, b, c]).unwrap();
            let got = jit.call(name, &[a, b, c]).unwrap();
            assert_eq!(got, exp, "{name}({a}, {b}, {c})");
        }
    }
}

#[test]
fn test_jit_m33_alu32_and_ldp_stp() {
    // 1. All 7 32-bit W-register ALU opcodes (imm == 1): wrap-around + zero-extended high 32 bits!
    let alu32_fn = vec![
        encode_insn(OP_ADD, 3, 0, 1, 1),
        encode_insn(OP_SUB, 4, 3, 2, 1),
        encode_insn(OP_MUL, 5, 4, 1, 1),
        encode_insn(OP_BIT_AND, 6, 5, 0, 1),
        encode_insn(OP_BIT_OR, 7, 6, 2, 1),
        encode_insn(OP_BIT_XOR, 8, 7, 3, 1),
        encode_insn(OP_BIT_BIC, 9, 8, 1, 1),
        encode_insn(OP_RET, 9, 0, 0, 0),
    ];
    // 2. OP_LDP64 / OP_STP64 across GPR HW pairs, promoted FP d-reg pairs, mixed GPR+FP pairs, and spilled regs!
    let ldp_gpr_fp = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 64),
        encode_insn(OP_STP64, 2, 0, 1, 0), // GPR HW STP
        encode_insn(OP_LDP64, 3, 2, 4, 0), // GPR HW LDP
        encode_insn(OP_I64_TO_F64, 5, 3, 0, 0),
        encode_insn(OP_I64_TO_F64, 6, 4, 0, 0),
        encode_insn(OP_STP64, 2, 5, 6, 16),   // FP d-reg STP
        encode_insn(OP_LDP64, 7, 2, 8, 16),   // FP d-reg LDP
        encode_insn(OP_FADD, 9, 7, 8, 0),     // d7 + d8 (keeps r5..r9 pure-FP!)
        encode_insn(OP_STP64, 2, 9, 3, 32),   // Mixed FP + GPR STP
        encode_insn(OP_STP64, 2, 4, 9, 48),   // Mixed GPR + FP STP
        encode_insn(OP_LDP64, 10, 2, 11, 32), // Mixed FP + GPR LDP (r10=FP, r11=GPR)
        encode_insn(OP_LDP64, 12, 2, 13, 48), // Mixed GPR + FP LDP (r12=GPR, r13=FP)
        encode_insn(OP_FADD, 10, 10, 13, 0),
        encode_insn(OP_F64_TO_I64, 14, 10, 0, 0),
        encode_insn(OP_ADD, 14, 14, 11, 0),
        encode_insn(OP_ADD, 14, 14, 12, 0),
        encode_insn(OP_RET, 14, 0, 0, 0),
    ];
    let ldp_spill = vec![
        encode_insn(OP_ALLOCA, 24, 0, 0, 64),
        encode_insn(OP_MOV, 25, 0, 0, 0),
        encode_insn(OP_MOV, 26, 1, 0, 0),
        encode_insn(OP_STP64, 24, 25, 26, 8),
        encode_insn(OP_LDP64, 27, 24, 28, 8),
        encode_insn(OP_ADD, 29, 27, 28, 0),
        encode_insn(OP_RET, 29, 0, 0, 0),
    ];
    let prog = make_program(vec![
        ("alu32", 3, 10, alu32_fn),
        ("ldp_gpr_fp", 2, 15, ldp_gpr_fp),
        ("ldp_spill", 2, 30, ldp_spill),
    ]);
    let cpu_bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    if let Ok(backend) = Arm64Backend::new() {
        let gpu_bin = backend.compile(&prog).unwrap();
        assert_eq!(cpu_bin.words, gpu_bin.words, "GPU and CPU ARM64 emission must match for M33 ALU32 & LDP/STP");
    }
    let jit = cpu_bin.into_jit().unwrap();
    for &(a, b, c) in &[
        (0xDEAD_BEEF_FFFF_FFF0u64 as i64, 0xCAFE_BABE_0000_0025u64 as i64, 0x1234_5678_9ABC_DEF0u64 as i64),
        (-1i64, -2i64, -3i64),
        (0x8000_0000i64, 0x8000_0000i64, 1i64),
    ] {
        let exp = vm::execute(&prog, "alu32", &[a, b, c]).unwrap();
        let got = jit.call("alu32", &[a, b, c]).unwrap();
        assert_eq!(got, exp, "alu32({a:#x}, {b:#x}, {c:#x})");
        assert_eq!((got as u64) >> 32, 0, "alu32 must zero high 32 bits!");
    }
    for &(a, b) in &[(10i64, 25i64), (-7, 42), (0, 100)] {
        for name in &["ldp_gpr_fp", "ldp_spill"] {
            let exp = vm::execute(&prog, name, &[a, b]).unwrap();
            let got = jit.call(name, &[a, b]).unwrap();
            assert_eq!(got, exp, "{name}({a}, {b})");
        }
    }
}

#[test]
fn test_jit_m35_xor_shift_and_cinc() {
    let hw_fn = vec![
        encode_insn(OP_XOR_SHIFT, 3, 0, 1, 5),                        // 64b LSL #5
        encode_insn(OP_XOR_SHIFT, 4, 3, 2, 7 | (1 << 6)),             // 64b LSR #7
        encode_insn(OP_XOR_SHIFT, 5, 4, 1, 9 | (2 << 6)),             // 64b ASR #9
        encode_insn(OP_XOR_SHIFT, 6, 5, 0, 13 | (3 << 6)),            // 64b ROR #13
        encode_insn(OP_XOR_SHIFT, 7, 6, 2, 18 | (3 << 6) | (1 << 8)), // 32b ROR #18 (zero-ext!)
        encode_insn(OP_XOR_SHIFT, 7, 7, 1, 3 | (1 << 6) | (1 << 8)),  // in-place 32b LSR #3
        encode_insn(OP_CINC, 7, 7, 0, 0),                             // r7 += (r0 != 0)
        encode_insn(OP_CINC, 0, 7, 2, 1),                             // r0 = r7 + (r2 == 0)
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    let spill_fn = vec![
        encode_insn(OP_MOV, 24, 0, 0, 0),
        encode_insn(OP_MOV, 25, 1, 0, 0),
        encode_insn(OP_MOV, 26, 2, 0, 0),
        encode_insn(OP_XOR_SHIFT, 27, 24, 25, 11 | (3 << 6) | (1 << 8)),
        encode_insn(OP_CINC, 27, 27, 26, 0),
        encode_insn(OP_CINC, 27, 27, 24, 1),
        encode_insn(OP_RET, 27, 0, 0, 0),
    ];
    let prog = make_program(vec![("hw_m35", 3, 8, hw_fn), ("spill_m35", 3, 28, spill_fn)]);
    let cpu_bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    if let Ok(backend) = Arm64Backend::new() {
        let gpu_bin = backend.compile(&prog).unwrap();
        assert_eq!(cpu_bin.words, gpu_bin.words, "GPU and CPU ARM64 emission must match for M35 XOR_SHIFT & CINC");
    }
    let jit = cpu_bin.into_jit().unwrap();
    for &(a, b, c) in &[
        (0xDEAD_BEEF_1234_5678u64 as i64, -999999i64, 0i64),
        (0i64, 0x8000_0001u64 as i64, 42i64),
        (-1i64, 0xFFFF_FFFFi64, -1i64),
    ] {
        for name in &["hw_m35", "spill_m35"] {
            let exp = vm::execute(&prog, name, &[a, b, c]).unwrap();
            let got = jit.call(name, &[a, b, c]).unwrap();
            assert_eq!(got, exp, "{name}({a:#x}, {b:#x}, {c:#x})");
        }
    }
}
