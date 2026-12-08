//! Extended MAP_JIT & AArch64 v11+ codegen tests (Milestone 37+).

use super::make_program;
use super::*;

#[test]
fn test_jit_m37_ldur_stur_and_leaf25_callee10() {
    // 1. Negative & unaligned 64-bit, FP d-reg, and 8-bit offsets emit 1-word LDUR/STUR/LDURB/STURB.
    let ldur_fn = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 64),
        encode_insn(OP_ADD_IMM, 2, 1, 0, 32), // midpoint pointer
        encode_insn(OP_STORE64, 2, 0, 0, -16),
        encode_insn(OP_LOAD64, 3, 2, 0, -16),
        encode_insn(OP_ADD_IMM, 4, 0, 0, 7),
        encode_insn(OP_STORE64, 2, 4, 0, -8),
        encode_insn(OP_LOAD64, 5, 2, 0, -8),
        encode_insn(OP_STORE8, 2, 4, 0, -1),
        encode_insn(OP_LOAD8, 6, 2, 0, -1),
        // FP d-reg load/store at negative offset -24
        encode_insn(OP_I64_TO_F64, 7, 0, 0, 0),
        encode_insn(OP_STORE64, 2, 7, 0, -24),
        encode_insn(OP_LOAD64, 8, 2, 0, -24),
        encode_insn(OP_F64_TO_I64, 9, 8, 0, 0),
        encode_insn(OP_ADD, 3, 3, 5, 0),
        encode_insn(OP_ADD, 3, 3, 6, 0),
        encode_insn(OP_ADD, 3, 3, 9, 0),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];

    // 2. 25-register zero-spill leaf (`LEAF_25`: r23->x28, r24->x19) and 26-register spilling leaf (`r23->x28, r24..25->[x19]`).
    let build_leaf_n = |n: u8| -> Vec<u64> {
        let mut insns = vec![
            encode_insn(OP_ALLOCA, 1, 0, 0, 16),
            encode_insn(OP_STORE64, 1, 0, 0, 0),
            encode_insn(OP_LOAD64, 2, 1, 0, 0),
        ];
        for r in 3..n {
            insns.push(encode_insn(OP_ADD_IMM, r, r - 1, 0, (r as i32) & 7));
        }
        for r in 3..n {
            insns.push(encode_insn(OP_ADD, 2, 2, r, 0));
        }
        insns.push(encode_insn(OP_RET, 2, 0, 0, 0));
        insns
    };
    let leaf25 = build_leaf_n(25);
    let leaf26 = build_leaf_n(26);

    // 3. Non-leaf `SCRATCH7` with 10 cross-call live callee-saved regs (`r0..r9` -> `x20..x28, x19`, zero spills!).
    let id_fn = vec![encode_insn(OP_ADD_IMM, 0, 0, 0, 1), encode_insn(OP_RET, 0, 0, 0, 0)];
    let mut nonleaf10 = Vec::new();
    for r in 1..10u8 {
        nonleaf10.push(encode_insn(OP_ADD_IMM, r, 0, 0, r as i32));
    }
    nonleaf10.push(encode_insn(OP_MOV, 10, 0, 0, 0));
    nonleaf10.push(encode_insn(OP_CALL, 10, 10, 1, 0)); // calls id_fn @ pc=0; r0..r9 all live across call!
    for r in 0..10u8 {
        nonleaf10.push(encode_insn(OP_ADD, 10, 10, r, 0));
    }
    nonleaf10.push(encode_insn(OP_RET, 10, 0, 0, 0));

    let prog = make_program(vec![
        ("id_fn", 1, 1, id_fn),
        ("ldur_fn", 1, 10, ldur_fn),
        ("leaf25", 1, 25, leaf25),
        ("leaf26", 1, 26, leaf26),
        ("nonleaf10", 1, 11, nonleaf10),
    ]);
    let bin = Arm64Backend::compile_cpu_reference(&prog).expect("ARM64 M37 compile failed");
    let metas = build_fn_metas(&prog).unwrap();
    // Verify exact LDUR/STUR/LDUR_D/STUR_D/LDURB/STURB encodings emitted in `ldur_fn`.
    let ldur_entry = &bin.functions["ldur_fn"];
    let ldur_end = bin.functions["leaf25"].word_offset as usize;
    let ldur_words = &bin.words[ldur_entry.word_offset as usize..ldur_end];
    assert!(ldur_words.iter().any(|&w| (w & 0xFFE0_0C00) == 0xF840_0000), "expected 1-word LDUR X");
    assert!(ldur_words.iter().any(|&w| (w & 0xFFE0_0C00) == 0xF800_0000), "expected 1-word STUR X");
    assert!(ldur_words.iter().any(|&w| (w & 0xFFE0_0C00) == 0xFC40_0000), "expected 1-word LDUR D");
    assert!(ldur_words.iter().any(|&w| (w & 0xFFE0_0C00) == 0xFC00_0000), "expected 1-word STUR D");
    assert!(ldur_words.iter().any(|&w| (w & 0xFFE0_0C00) == 0x3840_0000), "expected 1-word LDURB W");
    assert!(ldur_words.iter().any(|&w| (w & 0xFFE0_0C00) == 0x3800_0000), "expected 1-word STURB W");
    // Verify `leaf25` & `nonleaf10` have ZERO spills (`fn_needs_x19 == false`) while `leaf26` spills 2 regs!
    assert!(!cpu_frame::fn_needs_x19(metas[2]), "leaf25 must have 0 spills");
    assert_eq!(cpu_frame::fn_callee_hw(metas[2]), 10);
    assert!(cpu_frame::fn_needs_x19(metas[3]), "leaf26 must spill r24..r25");
    assert_eq!(cpu_frame::fn_callee_hw(metas[3]), 9);
    assert!(!cpu_frame::fn_needs_x19(metas[4]), "nonleaf10 must have 0 spills");
    assert_eq!(cpu_frame::fn_callee_hw(metas[4]), 10);

    let jit = bin.into_jit().unwrap();
    for &x in &[0i64, 1, 42, -19, 1000] {
        for name in ["ldur_fn", "leaf25", "leaf26", "nonleaf10"] {
            let expected = vm::execute(&prog, name, &[x]).unwrap();
            let actual = jit.call(name, &[x]).unwrap();
            assert_eq!(actual, expected, "M37 JIT != VM on {}({})", name, x);
        }
    }
}

#[test]
fn test_jit_m39_zero_store_and_void_shrink_wrap_loop() {
    // 1. Zero-store `OP_STORE8(c=1)` (uoff/simm9/large) -> `STRB WZR`/`STURB WZR` and
    //    `OP_STORE_IDX64(imm=1)` -> `STR XZR, [base, idx, lsl #3]`.
    let zstore_fn = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 64),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, -1),
        encode_insn(OP_STORE64, 1, 3, 0, 0),
        encode_insn(OP_STORE64, 1, 3, 0, 8),
        encode_insn(OP_STORE64, 1, 3, 0, 16),
        // Zero qword at idx 1 using XZR (`imm=1`, `c` ignored)
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 1),
        encode_insn(OP_STORE_IDX64, 1, 4, 99, 1),
        // Zero individual bytes via uoff and negative simm9 using WZR (`c=1`, `b` ignored)
        encode_insn(OP_STORE8, 1, 99, 1, 0),
        encode_insn(OP_ADD_IMM, 5, 1, 0, 20),
        encode_insn(OP_STORE8, 5, 99, 1, -4), // byte 16 -> 0
        encode_insn(OP_LOAD8, 6, 1, 0, 0),
        encode_insn(OP_LOAD8, 7, 1, 0, 1),  // still 0xFF
        encode_insn(OP_LOAD64, 8, 1, 0, 8), // 0
        encode_insn(OP_LOAD8, 9, 1, 0, 16), // 0
        encode_insn(OP_ADD, 6, 6, 7, 0),
        encode_insn(OP_ADD, 6, 6, 8, 0),
        encode_insn(OP_ADD, 6, 6, 9, 0),
        encode_insn(OP_ADD, 6, 6, 0, 0),
        encode_insn(OP_RET, 6, 0, 0, 0),
    ];

    // 2. Shrink-wrapped void function with an internal backedge targeting `f.pc + 2` (skips prologue!).
    //    `helper_step(ptr, i)` writes `i + 1` to `ptr[i]` and returns `i + 1`.
    let helper_step = vec![
        encode_insn(OP_ADD_IMM, 2, 1, 0, 1),
        encode_insn(OP_STORE_IDX64, 0, 1, 2, 0),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    let helper_pc = zstore_fn.len() as i32;
    // `fill_void(ptr=r0, lo=r1, hi=r2)`: if lo >= hi return immediately (shrink-wrapped!), else loop via pc+2!
    let fill_void = vec![
        encode_insn(OP_CMP_JZ, 1, 2, CMP_COND_GE, 2), // 0: if !(lo >= hi) -> 2 (prologue)
        encode_insn(OP_RET_VOID, 0, 0, 0, 0),         // 1: fast early-exit RET
        encode_insn(OP_CALL, 1, 0, 2, helper_pc),     // 2: lo = helper_step(ptr, lo)
        encode_insn(OP_CMP_JZ, 1, 2, CMP_COND_LT | CMP_FLAG_JNZ, -1), // 3: while lo < hi -> 2 (skips prologue!)
        encode_insn(OP_RET_VOID, 0, 0, 0, 0),         // 4: epilogue
    ];
    let fill_pc = helper_pc + helper_step.len() as i32;
    let driver = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 64),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 0),
        encode_insn(OP_MOV, 4, 0, 0, 0),
        encode_insn(OP_CALL, 5, 2, 3, fill_pc), // fill_void(arr, 0, n)
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 7, 0, 0, 0),
        encode_insn(OP_CMP_JZ, 7, 0, CMP_COND_LT, 5),
        encode_insn(OP_LOAD_IDX64, 8, 2, 7, 0),
        encode_insn(OP_ADD, 6, 6, 8, 0),
        encode_insn(OP_ADD_IMM, 7, 7, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -4),
        encode_insn(OP_RET, 6, 0, 0, 0),
    ];

    let prog = make_program(vec![
        ("zstore_fn", 1, 10, zstore_fn),
        ("helper_step", 2, 3, helper_step),
        ("fill_void", 3, 4, fill_void),
        ("driver", 1, 9, driver),
    ]);
    let metas = build_fn_metas(&prog).unwrap();
    assert_ne!(metas[2].max_regs & A64_FN_SHRINK_WRAP, 0, "fill_void with backedge to pc+2 must shrink-wrap!");

    let cpu_bin = Arm64Backend::compile_cpu_reference(&prog).expect("ARM64 M39 CPU compile failed");
    if let Ok(backend) = Arm64Backend::new() {
        let gpu_bin = backend.compile(&prog).expect("ARM64 M39 GPU compile failed");
        assert_eq!(cpu_bin.words, gpu_bin.words, "M39 ARM64 GPU != CPU words!");
    }

    let jit = cpu_bin.into_jit().unwrap();
    for &n in &[0i64, 1, 4, 8] {
        assert_eq!(jit.call("zstore_fn", &[n]).unwrap(), vm::execute(&prog, "zstore_fn", &[n]).unwrap());
        assert_eq!(jit.call("driver", &[n]).unwrap(), vm::execute(&prog, "driver", &[n]).unwrap());
    }
}

#[test]
fn test_jit_m41_direct_prolog_bl_and_fcmp_zero() {
    // 1. Direct-to-prologue BL: guarded self-recursive `fib` jumps to `offsets[f.pc + 2]`, skipping entry check!
    let fib_guarded = vec![
        encode_insn(OP_CMP_JZ, 0, 2, CMP_COND_LT | CMP_FLAG_IMM8, 2), // 0: if !(n < 2) -> 2 (prolog)
        encode_insn(OP_RET, 0, 0, 0, 0),                              // 1: fast return n
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),                         // 2: acc = 0 (prolog here!)
        encode_insn(OP_ADD_IMM, 2, 0, 0, -1),                         // 3: r2 = n - 1
        encode_insn(OP_CMP_JZ, 2, 2, CMP_COND_LT | CMP_FLAG_IMM8 | CMP_FLAG_JNZ, 2), // 4: if r2 < 2 -> 6
        encode_insn(OP_CALL, 2, 2, 1, 0),                             // 5: BL -> pc 2 (prolog)!
        encode_insn(OP_ADD_IMM, 0, 0, 0, -2),                         // 6: n -= 2
        encode_insn(OP_ADD, 1, 1, 2, 0),                              // 7: acc += r2
        encode_insn(OP_CMP_JZ, 0, 2, CMP_COND_LT | CMP_FLAG_IMM8, -5), // 8: if !(n < 2) -> 3
        encode_insn(OP_ADD, 2, 0, 1, 0),                              // 9: n + acc
        encode_insn(OP_RET, 2, 0, 0, 0),                              // 10
    ];

    // 2. Float `OP_CMP_JZ` and `OP_CMP_SELECT` with `CMP_FLAG_FLOAT | CMP_FLAG_IMM8` (`FCMP Dn, #0.0`) across all 6 conds!
    let pack = |lhs: u8, rhs: u8, fl: u8| -> i32 { (lhs as i32) | ((rhs as i32) << 8) | ((fl as i32) << 16) };
    let mut fcmp0_all = vec![encode_insn(OP_LOAD_IMM, 1, 0, 0, 0), encode_insn(OP_LOAD_IMM, 2, 0, 0, 1)];
    for &(cc, bit) in
        &[(CMP_COND_EQ, 1), (CMP_COND_NE, 2), (CMP_COND_LT, 4), (CMP_COND_LE, 8), (CMP_COND_GT, 16), (CMP_COND_GE, 32)]
    {
        // Test OP_CMP_JZ with JNZ=0 (bit) and OP_CMP_SELECT (bit << 6)
        fcmp0_all.push(encode_insn(OP_CMP_JZ, 0, 0, cc | CMP_FLAG_FLOAT | CMP_FLAG_IMM8, 2));
        fcmp0_all.push(encode_insn(OP_ADD_IMM, 1, 1, 0, bit));
        fcmp0_all.push(encode_insn(OP_LOAD_IMM, 3, 0, 0, bit << 6));
        fcmp0_all.push(encode_insn(OP_LOAD_IMM, 4, 0, 0, 0));
        fcmp0_all.push(encode_insn(OP_CMP_SELECT, 3, 3, 4, pack(0, 0, cc | CMP_FLAG_FLOAT | CMP_FLAG_IMM8)));
        fcmp0_all.push(encode_insn(OP_ADD, 1, 1, 3, 0));
    }
    fcmp0_all.push(encode_insn(OP_RET, 1, 0, 0, 0));

    let prog = make_program(vec![("fib_guarded", 1, 3, fib_guarded), ("fcmp0_all", 1, 5, fcmp0_all)]);
    let cpu_bin = Arm64Backend::compile_cpu_reference(&prog).expect("ARM64 M41 CPU compile failed");
    if let Ok(backend) = Arm64Backend::new() {
        let gpu_bin = backend.compile(&prog).expect("ARM64 M41 GPU compile failed");
        assert_eq!(cpu_bin.words, gpu_bin.words, "M41 ARM64 GPU != CPU words!");
    }

    // Verify `FCMP Dn, #0.0` (0x1E60_2008 mask) emitted at least 12 times in `fcmp0_all`!
    let fcmp0_entry = cpu_bin.functions["fcmp0_all"].word_offset;
    let fcmp0_cnt = cpu_bin.words[fcmp0_entry as usize..].iter().filter(|&&w| (w & 0xFFFF_FC1F) == 0x1E60_2008).count();
    assert_eq!(fcmp0_cnt, 12, "expected 12x 1-insn `FCMP Dn, #0.0` in fcmp0_all, got {fcmp0_cnt}");

    // Verify `BL` in `fib_guarded` jumps strictly past word 0 (`target_word > 0`, i.e., direct to prologue)!
    let bl_pos = cpu_bin.words[..fcmp0_entry as usize]
        .iter()
        .position(|&w| (w & 0xFC00_0000) == 0x9400_0000)
        .expect("expected BL in fib_guarded");
    let bl_word = cpu_bin.words[bl_pos];
    let rel26 = (((bl_word & 0x03FF_FFFF) as i32) << 6) >> 6;
    let bl_target = (bl_pos as i32) + rel26;
    assert!(bl_target > 0, "expected direct-to-prologue BL target > 0, got {bl_target}");

    let jit = cpu_bin.into_jit().unwrap();
    for &n in &[0i64, 1, 2, 3, 7, 15] {
        assert_eq!(jit.call("fib_guarded", &[n]).unwrap(), vm::execute(&prog, "fib_guarded", &[n]).unwrap());
    }
    for &x in &[0.0f64, -0.0, 1.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bits = x.to_bits() as i64;
        assert_eq!(
            jit.call("fcmp0_all", &[bits]).unwrap(),
            vm::execute(&prog, "fcmp0_all", &[bits]).unwrap(),
            "fcmp0_all parity failed for x={x}"
        );
    }
}

/// Milestone 47 (Codegen v16-E): Call-free, alloca-free, spill-free `LEAF_25` functions elide
/// saving/restoring `x29`/`x30` (`STP/LDP x20, x21, [sp, #-N]!`) while preserving every callee-saved
/// register (`x20..x28`, `x19`, `x29`, `x30`) across nested calls + bit-exact Metal GPU parity.
#[test]
fn test_jit_m47_leaf25_no_fp_lr() {
    // Leaf function using 22 integer registers (`r0..r21`, `hw_pairs = 4`, saves `x20..x27`, NO `x29`/`x30`!).
    let mut leaf22 = Vec::new();
    for r in 2..22u8 {
        leaf22.push(encode_insn(OP_ADD_IMM, r, r - 1, 0, (r as i32) * 3));
    }
    for r in 2..22u8 {
        leaf22.push(encode_insn(OP_ADD, 0, 0, r, 0));
    }
    leaf22.push(encode_insn(OP_RET, 0, 0, 0, 0));

    // Caller that keeps values live across `CALL leaf22` in callee-saved registers (`r0..r7` -> `x20..x27`!).
    let caller = vec![
        encode_insn(OP_ADD_IMM, 2, 0, 0, 11),
        encode_insn(OP_ADD_IMM, 3, 1, 0, 23),
        encode_insn(OP_ADD_IMM, 4, 2, 0, 37),
        encode_insn(OP_ADD_IMM, 5, 3, 0, 41),
        encode_insn(OP_MOV, 6, 0, 0, 0),
        encode_insn(OP_MOV, 7, 1, 0, 0),
        encode_insn(OP_CALL, 8, 6, 2, 0),
        encode_insn(OP_ADD, 8, 8, 2, 0),
        encode_insn(OP_ADD, 8, 8, 3, 0),
        encode_insn(OP_ADD, 8, 8, 4, 0),
        encode_insn(OP_ADD, 8, 8, 5, 0),
        encode_insn(OP_RET, 8, 0, 0, 0),
    ];

    let prog = make_program(vec![("leaf22", 2, 22, leaf22), ("caller_chk", 2, 9, caller)]);
    let cpu_bin = Arm64Backend::compile_cpu_reference(&prog).expect("ARM64 M47 CPU compile failed");
    if let Ok(backend) = Arm64Backend::new() {
        let gpu_bin = backend.compile(&prog).expect("ARM64 M47 GPU compile failed");
        assert_eq!(cpu_bin.words, gpu_bin.words, "M47 ARM64 GPU != CPU words!");
    }

    // Verify `leaf22` prologue starts with `STP x20, x21, [sp, #-64]!` (NOT `STP x29, x30`) and ends with
    // `LDP x20, x21, [sp], #64; RET`!
    let leaf_end = cpu_bin.functions["caller_chk"].word_offset as usize;
    let leaf_words = &cpu_bin.words[..leaf_end];
    let stp_x20_x21_pre64 = 0xA980_0000u32 | (((-8i32) as u32 & 0x7F) << 15) | (21 << 10) | (31 << 5) | 20;
    let ldp_x20_x21_post64 = 0xA8C0_0000u32 | ((8u32 & 0x7F) << 15) | (21 << 10) | (31 << 5) | 20;
    assert_eq!(leaf_words[0], stp_x20_x21_pre64, "expected LEAF_25 prologue `STP x20, x21, [sp, #-64]!`");
    assert_eq!(leaf_words[leaf_words.len() - 2], ldp_x20_x21_post64, "expected `LDP x20, x21, [sp], #64`");
    assert_eq!(leaf_words[leaf_words.len() - 1], 0xD65F_03C0u32, "expected `RET`");
    // Ensure NO `STP x29, x30` (`rt=29, rt2=30`) exists anywhere in `leaf22`!
    assert!(
        !leaf_words.iter().any(|&w| (w & 0xFFC0_7FFF) == (0xA980_0000 | (30 << 10) | (31 << 5) | 29)),
        "LEAF_25 no-fp-lr must NOT save x29/x30"
    );

    let jit = cpu_bin.into_jit().unwrap();
    for &(a, b) in &[(0i64, 0i64), (5, 13), (-7, 100), (12345, -6789)] {
        for name in ["leaf22", "caller_chk"] {
            assert_eq!(
                jit.call(name, &[a, b]).unwrap(),
                vm::execute(&prog, name, &[a, b]).unwrap(),
                "{name}({a},{b}) parity"
            );
        }
    }
}
