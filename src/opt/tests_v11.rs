//! Optimizer v11+ unit tests (Milestone 37+: 64-reg graph coloring, IV range-offset BCE,
//! monotonic sub-IV BCE, and indexed-offset base-pointer strength reduction).

use super::*;
use crate::arm64::Arm64Backend;
use crate::compiler::{CompileTimings, CompiledFn, CompiledProgram};
use crate::vm;

pub(super) fn make_prog(fns: Vec<(&str, u32, u32, Vec<u64>)>) -> CompiledProgram {
    let mut code = Vec::new();
    let mut functions = Vec::new();
    let mut fn_by_name = std::collections::HashMap::new();
    for (id, (name, params, max_regs, insns)) in fns.into_iter().enumerate() {
        let pc = code.len() as u32;
        let code_len = insns.len() as u32;
        code.extend(insns);
        fn_by_name.insert(name.to_string(), functions.len());
        functions.push(CompiledFn {
            name: name.to_string(),
            fn_id: id as u32,
            pc,
            code_len,
            param_count: params,
            max_regs,
        });
    }
    CompiledProgram {
        rodata: Vec::new(),
        timings: CompileTimings {
            upload_ms: 0.0,
            lex_gpu_ms: 0.0,
            lex_wall_ms: 0.0,
            index_gpu_ms: 0.0,
            index_wall_ms: 0.0,
            codegen_gpu_ms: 0.0,
            codegen_wall_ms: 0.0,
            pack_gpu_ms: 0.0,
            pack_wall_ms: 0.0,
            total_gpu_ms: 0.0,
            total_wall_ms: 0.0,
            src_bytes: 0,
            num_tokens: 0,
            num_fns: functions.len(),
            total_insns: code.len(),
        },
        code,
        functions,
        fn_by_name,
    }
}

pub(super) fn fn_code<'a>(prog: &'a CompiledProgram, name: &str) -> &'a [u64] {
    let f = &prog.functions[prog.fn_by_name[name]];
    &prog.code[f.pc as usize..(f.pc + f.code_len) as usize]
}

pub(super) fn count_op(slice: &[u64], op: u8) -> usize {
    slice.iter().filter(|&&w| (w & 0xFF) as u8 == op).count()
}

#[test]
fn test_opt_m37_graph_color_iv_bce_sub_iv_bce_and_base_ptr_sr() {
    // 1. Disjoint sequential live ranges collapse via 64-reg graph coloring while keeping pure-FP d-regs separate.
    let mut color_fn = vec![
        encode_insn(OP_I64_TO_F64, 20, 0, 0, 0), // pure-FP live across int temps
        encode_insn(OP_MOV, 1, 0, 0, 0),
    ];
    for step in 0..10u8 {
        let t = 2 + step;
        color_fn.push(encode_insn(OP_ADD_IMM, t, 1, 0, (step as i32) + 1));
        color_fn.push(encode_insn(OP_BIT_XOR, 1, 1, t, 0));
    }
    color_fn.push(encode_insn(OP_FADD, 21, 20, 20, 0));
    color_fn.push(encode_insn(OP_F64_TO_I64, 15, 21, 0, 0));
    color_fn.push(encode_insn(OP_ADD, 1, 1, 15, 0));
    color_fn.push(encode_insn(OP_RET, 1, 0, 0, 0));

    // 2. Sequential loops (0..4 then 4..16) -> IV range-offset BCE eliminates BOUNDS_CHK(i-1, i-4) AND
    //    indexed-offset base-pointer SR folds BOTH loads + store into ADD_SHL + 2x LOAD64(LDUR) + STORE64!
    let iv_sr_ok = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 128), // [i64; 16]
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_CMP_JZ, 2, 4, CMP_COND_LT | CMP_FLAG_IMM8, 6), // -> 8
        encode_insn(OP_ADD, 3, 0, 2, 0),
        encode_insn(OP_BOUNDS_CHK, 2, 0, 1, 16),
        encode_insn(OP_STORE_IDX64, 1, 2, 3, 0),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -5),                               // -> 2
        encode_insn(OP_CMP_JZ, 2, 16, CMP_COND_LT | CMP_FLAG_IMM8, 12), // -> 20
        encode_insn(OP_ADD_IMM, 3, 2, 0, -1),
        encode_insn(OP_BOUNDS_CHK, 3, 0, 1, 16),
        encode_insn(OP_LOAD_IDX64, 3, 1, 3, 0),
        encode_insn(OP_ADD_IMM, 4, 2, 0, -4),
        encode_insn(OP_BOUNDS_CHK, 4, 0, 1, 16),
        encode_insn(OP_LOAD_IDX64, 4, 1, 4, 0),
        encode_insn(OP_ADD, 5, 3, 4, 0),
        encode_insn(OP_BOUNDS_CHK, 2, 0, 1, 16),
        encode_insn(OP_STORE_IDX64, 1, 2, 5, 0),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -11),    // -> 8
        encode_insn(OP_LOAD64, 6, 1, 0, 120), // arr[15]
        encode_insn(OP_RET, 6, 0, 0, 0),
    ];

    // 3. Negative safety check: loop starts at 2, accesses `i - 3` (underflows to -1!) -> MUST keep BOUNDS_CHK!
    let iv_bce_neg = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 64),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 2),
        encode_insn(OP_CMP_JZ, 2, 8, CMP_COND_LT | CMP_FLAG_IMM8, 7),
        encode_insn(OP_ADD_IMM, 3, 2, 0, -3),
        encode_insn(OP_BOUNDS_CHK, 3, 0, 1, 8),
        encode_insn(OP_LOAD_IDX64, 4, 1, 3, 0),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -5),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    // 4. Monotonic sub-IV BCE (`i <= j < hi <u len`) in a Lomuto-style loop!
    let sub_iv_ok = vec![
        encode_insn(OP_ALLOCA, 3, 0, 0, 64),                              // [i64; 8]
        encode_insn(OP_BOUNDS_CHK, 1, 2, 0, 0),                           // hi <u len (r2)
        encode_insn(OP_MOV, 5, 0, 0, 0),                                  // sub = lo
        encode_insn(OP_MOV, 6, 0, 0, 0),                                  // j = lo
        encode_insn(OP_CMP_JZ, 6, 1, CMP_COND_LT | CMP_FLAG_UNSIGNED, 8), // -> 12 (RET)
        encode_insn(OP_LOAD_IDX64, 7, 3, 6, 0),
        encode_insn(OP_CMP_JZ, 7, 0, CMP_COND_EQ | CMP_FLAG_IMM8, 4), // -> 10 (j += 1)
        encode_insn(OP_BOUNDS_CHK, 5, 2, 0, 0),                       // provably sub <= j < hi < len!
        encode_insn(OP_STORE_IDX64, 3, 5, 6, 0),
        encode_insn(OP_ADD_IMM, 5, 5, 0, 1),
        encode_insn(OP_ADD_IMM, 6, 6, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -7), // -> 4
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];

    let prog = make_prog(vec![
        ("color_fn", 1, 22, color_fn),
        ("iv_sr_ok", 1, 7, iv_sr_ok),
        ("iv_bce_neg", 1, 5, iv_bce_neg),
        ("sub_iv_ok", 3, 8, sub_iv_ok),
    ]);
    let opt = optimize_cpu_reference(&prog);

    // Verify graph coloring shrunk `color_fn` from 22 regs to <= 6 regs AND preserved FP promotion!
    let cf = &opt.functions[opt.fn_by_name["color_fn"]];
    assert!(cf.max_regs <= 6, "expected graph coloring to shrink color_fn regs <= 6, got {}", cf.max_regs);
    let metas = crate::arm64::build_fn_metas(&opt).unwrap();
    assert_ne!(metas[opt.fn_by_name["color_fn"]].param_count >> 9, 0, "expected pure-FP d-regs preserved");

    // Verify `iv_sr_ok` eliminated ALL bounds checks AND emitted ADD_SHL + negative-offset LOAD64!
    let sr_code = fn_code(&opt, "iv_sr_ok");
    assert_eq!(count_op(sr_code, OP_BOUNDS_CHK), 0, "expected 0 BOUNDS_CHK in iv_sr_ok:\n{}", vm::disassemble(&opt));
    assert_eq!(count_op(sr_code, OP_ADD_SHL), 1, "expected 1 ADD_SHL in iv_sr_ok:\n{}", vm::disassemble(&opt));
    assert!(
        sr_code.iter().any(|&w| (w & 0xFF) as u8 == OP_LOAD64 && decode_insn(w).4 == -8),
        "expected LOAD64 [ptr - 8]:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        sr_code.iter().any(|&w| (w & 0xFF) as u8 == OP_LOAD64 && decode_insn(w).4 == -32),
        "expected LOAD64 [ptr - 32]:\n{}",
        vm::disassemble(&opt)
    );

    // Verify `iv_bce_neg` KEPT its BOUNDS_CHK (negative safety check)!
    assert_eq!(
        count_op(fn_code(&opt, "iv_bce_neg"), OP_BOUNDS_CHK),
        1,
        "underflowing i-3 must keep BOUNDS_CHK:\n{}",
        vm::disassemble(&opt)
    );

    // Verify `sub_iv_ok` eliminated the inner-loop BOUNDS_CHK (leaving only the preheader `hi <u len`)!
    assert_eq!(
        count_op(fn_code(&opt, "sub_iv_ok"), OP_BOUNDS_CHK),
        1,
        "expected inner sub-IV BOUNDS_CHK eliminated:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &x in &[0i64, 1, 7, -5, 100] {
        for name in ["color_fn", "iv_sr_ok"] {
            let e = vm::execute(&prog, name, &[x]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[x]).unwrap(), e);
            assert_eq!(jit.call(name, &[x]).unwrap(), e);
        }
    }
    for &(lo, hi) in &[(0i64, 7), (2, 6), (5, 5)] {
        let e = vm::execute(&prog, "sub_iv_ok", &[lo, hi, 8]).unwrap();
        assert_eq!(vm::execute(&opt, "sub_iv_ok", &[lo, hi, 8]).unwrap(), e);
        assert_eq!(jit.call("sub_iv_ok", &[lo, hi, 8]).unwrap(), e);
    }
}

#[test]
fn test_opt_m39_zero_store_distributive_sieve_shrinkwrap_and_const_branch() {
    // 1. Bitwise distributive factoring: `(a & b) ^ (a & c)` and `(a & b) | (a & c)` -> 2 ops each!
    let dist_fn = vec![
        encode_insn(OP_BIT_AND, 3, 0, 1, 0),
        encode_insn(OP_BIT_AND, 4, 0, 2, 0),
        encode_insn(OP_BIT_XOR, 5, 3, 4, 0), // -> XOR(b, c); AND(a, tmp)
        encode_insn(OP_BIT_AND, 6, 1, 0, 0),
        encode_insn(OP_BIT_AND, 7, 2, 1, 0),
        encode_insn(OP_BIT_OR, 8, 6, 7, 0), // -> OR(a, c); AND(b, tmp)
        encode_insn(OP_ADD, 0, 5, 8, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    // 2. `[0; 16]` zero-fill loop -> `OP_STORE_IDX64(imm=1)` + sequential counted loop IV exit prop!
    let zfill_seq = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 128),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0), // val = 0 (reused later as sum!)
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 0), // i = 0
        encode_insn(OP_CMP_JZ, 3, 8, CMP_COND_LT | CMP_FLAG_IMM8, 4), // 0 < 8 -> dead entry branch!
        encode_insn(OP_STORE_IDX64, 1, 3, 2, 0),
        encode_insn(OP_ADD_IMM, 3, 3, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -3),
        // Second loop continues from i == 8 to 16 (entry branch 8 < 16 must ALSO fold away!)
        encode_insn(OP_CMP_JZ, 3, 16, CMP_COND_LT | CMP_FLAG_IMM8, 4),
        encode_insn(OP_STORE_IDX64, 1, 3, 3, 0),
        encode_insn(OP_ADD_IMM, 3, 3, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -3),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0), // redefines r2 -> not single_const!
        encode_insn(OP_LOAD64, 4, 1, 0, 8),
        encode_insn(OP_LOAD64, 5, 1, 0, 64),
        encode_insn(OP_ADD, 2, 4, 5, 0),
        encode_insn(OP_ADD, 2, 2, 0, 0),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];

    // 3. `MUL`-guarded sieve loop: square-bound BCE + duplicate MUL CSE + dominating guard elim + 2-insn inversion!
    let mul_sieve = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 128),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_STORE8, 1, 2, 0, 0),   // must fuse to STORE8(c=1 -> WZR)
        encode_insn(OP_STORE8, 1, 2, 0, 1),   // must fuse to STORE8(c=1 -> WZR)
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 2), // i = 2
        encode_insn(OP_MUL, 4, 3, 3, 0),      // hdr: r4 = i * i
        encode_insn(OP_CMP_JZ, 4, 100, CMP_COND_LE | CMP_FLAG_IMM8, 10), // -> pc 16
        encode_insn(OP_BOUNDS_CHK, 3, 0, 1, 101), // i*i <= 100 < 101*101 -> BCE!
        encode_insn(OP_LOAD_IDX8, 4, 1, 3, 0), // clobbers r4!
        encode_insn(OP_MUL, 4, 3, 3, 0),      // duplicate i*i -> CSE via r_keep!
        encode_insn(OP_CMP_JZ, 4, 100, CMP_COND_LE | CMP_FLAG_IMM8, 4), // dominated -> ELIM!
        encode_insn(OP_STORE_IDX8, 1, 4, 2, 0),
        encode_insn(OP_ADD, 4, 4, 3, 0),
        encode_insn(OP_CMP_JZ, 4, 100, CMP_COND_LE | CMP_FLAG_IMM8 | CMP_FLAG_JNZ, -2),
        encode_insn(OP_ADD_IMM, 3, 3, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -10), // -> hdr (2-insn inverted!)
        encode_insn(OP_ADD, 0, 0, 3, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    // 4. Void early-exit shrink-wrap normalization (`0: CMP_JZ !(r0 < r1) -> end(RET_VOID)` with non-inlinable CALL).
    let leaf_pc = (dist_fn.len() + zfill_seq.len() + mul_sieve.len()) as i32;
    let leaf_step = vec![
        encode_insn(OP_CMP_JZ, 0, 0, CMP_COND_GE | CMP_FLAG_IMM8, 3),
        encode_insn(OP_ADD_IMM, 0, 0, 0, 1),
        encode_insn(OP_CALL, 0, 0, 1, leaf_pc),
        encode_insn(OP_ADD_IMM, 0, 0, 0, 1),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    let void_sw = vec![
        encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LT, 4), // -> pc 4 (RET_VOID)
        encode_insn(OP_CALL, 0, 0, 1, leaf_pc),
        encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LT | CMP_FLAG_JNZ, -1),
        encode_insn(OP_JMP, 0, 0, 0, 1),
        encode_insn(OP_RET_VOID, 0, 0, 0, 0),
    ];

    let prog = make_prog(vec![
        ("dist_fn", 3, 9, dist_fn),
        ("zfill_seq", 1, 6, zfill_seq),
        ("mul_sieve", 1, 5, mul_sieve),
        ("leaf_step", 1, 1, leaf_step),
        ("void_sw", 2, 2, void_sw),
    ]);
    let opt = optimize_cpu_reference(&prog);
    if let Ok(mut ctx) = MetalContext::new(&[("scan.metal", scan::SHADER_SCAN)], scan::SCAN_KERNELS) {
        ctx.add_library("opt", &[("opt.metal", OPT_SHADER_SRC)], OPT_KERNELS).expect("Metal opt library");
        let gpu_opt = optimize_on_ctx(&ctx, &prog).expect("GPU opt failed").0;
        assert_eq!(opt.code, gpu_opt.code, "M39 GPU optimizer != CPU reference!");
    }

    // 1. Distributive factoring: 4 BIT_AND -> 2 BIT_AND!
    assert_eq!(
        count_op(fn_code(&opt, "dist_fn"), OP_BIT_AND),
        2,
        "expected 2 BIT_AND after distributive factoring:\n{}",
        vm::disassemble(&opt)
    );
    // 2. Zero-fill `[0; 8]` uses `OP_STORE_IDX64(imm=1)` AND both entry CMP_JZ folded away (only 2 backedge CMP_JZ)!
    let zc = fn_code(&opt, "zfill_seq");
    assert!(
        zc.iter().any(|&w| (w & 0xFF) as u8 == OP_STORE_IDX64 && decode_insn(w).4 == 1),
        "expected OP_STORE_IDX64(imm=1 -> XZR) in zfill_seq:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(
        count_op(zc, OP_CMP_JZ),
        2,
        "expected both counted-loop entry CMP_JZ eliminated (only 2 backedges):\n{}",
        vm::disassemble(&opt)
    );
    // 3. `mul_sieve`: 0 BOUNDS_CHK, 1 MUL (only in inverted backedge!), 0 JMP, and STORE8(c=1 -> WZR)!
    let ms = fn_code(&opt, "mul_sieve");
    assert_eq!(count_op(ms, OP_BOUNDS_CHK), 0, "expected square-bound BCE in mul_sieve:\n{}", vm::disassemble(&opt));
    assert_eq!(count_op(ms, OP_MUL), 1, "expected 1 MUL (entry folded + dup CSE'd):\n{}", vm::disassemble(&opt));
    assert_eq!(count_op(ms, OP_JMP), 0, "expected 2-insn MUL+CMP_JZ backedge inversion:\n{}", vm::disassemble(&opt));
    assert!(
        ms.iter().any(|&w| (w & 0xFF) as u8 == OP_STORE8 && decode_insn(w).3 == 1),
        "expected STORE8(c=1 -> WZR) in mul_sieve:\n{}",
        vm::disassemble(&opt)
    );
    // 4. `void_sw`: normalized to `0: CMP_JZ -> +2; 1: RET_VOID` and receives `A64_FN_SHRINK_WRAP`!
    let vs = fn_code(&opt, "void_sw");
    assert_eq!(decode_insn(vs[0]).0, OP_CMP_JZ);
    assert_eq!(decode_insn(vs[0]).4, 2);
    assert_eq!(decode_insn(vs[1]).0, OP_RET_VOID);
    let metas = crate::arm64::build_fn_metas(&opt).unwrap();
    assert_ne!(metas[opt.fn_by_name["void_sw"]].max_regs & crate::arm64::A64_FN_SHRINK_WRAP, 0);

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &(a, b, c) in &[(0x1234_5678i64, 0x9ABC_DEF0u32 as i64, 0x55AA_33CCi64), (-1, 0, 7), (42, 99, -13)] {
        let e = vm::execute(&prog, "dist_fn", &[a, b, c]).unwrap();
        assert_eq!(vm::execute(&opt, "dist_fn", &[a, b, c]).unwrap(), e);
        assert_eq!(jit.call("dist_fn", &[a, b, c]).unwrap(), e);
    }
    for &x in &[0i64, 5, -11] {
        for name in ["zfill_seq", "mul_sieve"] {
            let e = vm::execute(&prog, name, &[x]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[x]).unwrap(), e);
            assert_eq!(jit.call(name, &[x]).unwrap(), e);
        }
    }
}

#[test]
fn test_opt_m41_two_round_inline_recursive_guard_sroa_licm_and_fcmp_zero() {
    // 1. 41A: 2-round leaf inlining (`leaf_sq` -> `mid_sum` -> `top_two_round` leaves 0 CALLs in `top_two_round`!).
    let leaf_sq = vec![encode_insn(OP_MUL, 0, 0, 0, 0), encode_insn(OP_RET, 0, 0, 0, 0)];
    let leaf_pc = 0i32;
    let mid_sum =
        vec![encode_insn(OP_CALL, 2, 0, 1, leaf_pc), encode_insn(OP_ADD, 0, 2, 1, 0), encode_insn(OP_RET, 0, 0, 0, 0)];
    let mid_pc = leaf_sq.len() as i32;
    let top_two_round = vec![
        encode_insn(OP_CALL, 2, 0, 2, mid_pc),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 7),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];

    // 2. 41B: Self-recursive base-case guard (`fib_m41`) with exact 1 guard before CALL (no duplicate across 2 rounds!).
    let fib_pc = (leaf_sq.len() + mid_sum.len() + top_two_round.len()) as i32;
    let fib_m41 = vec![
        encode_insn(OP_CMP_JZ, 0, 2, CMP_COND_LT | CMP_FLAG_IMM8, 2), // if !(r0 < 2) -> body
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_ADD_IMM, 1, 0, 0, -1),
        encode_insn(OP_CALL, 1, 1, 1, fib_pc),
        encode_insn(OP_ADD_IMM, 2, 0, 0, -2),
        encode_insn(OP_CALL, 2, 2, 1, fib_pc),
        encode_insn(OP_ADD, 0, 1, 2, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    // 3. 41C: Non-escaping small-ALLOCA SROA (`sroa_ok` eliminates ALLOCA) vs escaping ALLOCA (`sroa_esc` keeps it).
    let sroa_ok = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 16),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 123),
        encode_insn(OP_STORE64, 2, 3, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 456), // clobbers r3 before LOAD64!
        encode_insn(OP_STORE64, 2, 3, 0, 8),
        encode_insn(OP_LOAD64, 4, 2, 0, 0),
        encode_insn(OP_LOAD64, 5, 2, 0, 8),
        encode_insn(OP_ADD, 4, 4, 5, 0),
        encode_insn(OP_ADD, 0, 4, 0, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    let sroa_esc = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 16),
        encode_insn(OP_STORE64, 1, 0, 0, 0),
        encode_insn(OP_RET, 1, 0, 0, 0), // escapes via RET -> must NOT eliminate!
    ];

    // 4. 41D: Non-imm8 `LOAD_IMM 513` LICM hoisting out of loop (cannot fold into ADD_IMM since used by BIT_XOR).
    let licm_513 = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 1),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_CMP_JZ, 2, 0, CMP_COND_LT, 5), // hdr -> ret at pc 7
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 513),
        encode_insn(OP_BIT_XOR, 1, 1, 3, 0),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -4),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];

    // 5. 41E: Float compare against `+0.0` (RHS) and `-0.0` (LHS swapped) -> `CMP_FLAG_FLOAT | CMP_FLAG_IMM8` (`FCMP Dn, #0.0`)!
    let fcmp_zero_fn = vec![
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 0), // +0.0
        encode_insn(OP_FGT, 4, 0, 3, 0),      // r0 > +0.0 (RHS zero)
        encode_insn(OP_JZ, 4, 0, 0, 2),
        encode_insn(OP_RET, 1, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),
        encode_insn(OP_LOAD_HI32, 5, 0, 0, i32::MIN), // -0.0 (0x8000_0000_0000_0000)
        encode_insn(OP_FLT, 6, 5, 0, 0),              // -0.0 < r0 (LHS zero -> swap to r0 > 0.0!)
        encode_insn(OP_SELECT, 7, 1, 2, 6),
        encode_insn(OP_RET, 7, 0, 0, 0),
    ];

    let prog = make_prog(vec![
        ("leaf_sq", 1, 2, leaf_sq),
        ("mid_sum", 2, 3, mid_sum),
        ("top_two_round", 2, 3, top_two_round),
        ("fib_m41", 1, 3, fib_m41),
        ("sroa_ok", 1, 6, sroa_ok),
        ("sroa_esc", 1, 2, sroa_esc),
        ("licm_513", 1, 4, licm_513),
        ("fcmp_zero_fn", 3, 8, fcmp_zero_fn),
    ]);
    let opt = optimize_cpu_reference(&prog);
    if let Ok(mut ctx) = MetalContext::new(&[("scan.metal", scan::SHADER_SCAN)], scan::SCAN_KERNELS) {
        ctx.add_library("opt", &[("opt.metal", OPT_SHADER_SRC)], OPT_KERNELS).expect("Metal opt library");
        let gpu_opt = optimize_on_ctx(&ctx, &prog).expect("GPU opt failed").0;
        assert_eq!(opt.code, gpu_opt.code, "M41 GPU optimizer != CPU reference!");
    }

    assert_eq!(
        count_op(fn_code(&opt, "top_two_round"), OP_CALL),
        0,
        "41A expected 0 CALLs:\n{}",
        vm::disassemble(&opt)
    );
    let fc = fn_code(&opt, "fib_m41");
    assert_eq!(count_op(fc, OP_CALL), 1, "expected TRE + 1 recursive call in fib_m41:\n{}", vm::disassemble(&opt));
    let call_idx = fc.iter().position(|&w| (w & 0xFF) as u8 == OP_CALL).unwrap();
    assert_eq!(
        decode_insn(fc[call_idx - 1]).0,
        OP_CMP_JZ,
        "41B expected base-case guard right before self-recursive CALL:\n{}",
        vm::disassemble(&opt)
    );
    assert_ne!(
        decode_insn(fc[call_idx - 2]).0,
        OP_CMP_JZ,
        "41B must NOT duplicate guard across Round 2:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(count_op(fn_code(&opt, "sroa_ok"), OP_ALLOCA), 0, "41C expected SROA:\n{}", vm::disassemble(&opt));
    assert_eq!(
        count_op(fn_code(&opt, "sroa_esc"), OP_ALLOCA),
        1,
        "41C escaping ALLOCA kept:\n{}",
        vm::disassemble(&opt)
    );
    let lf = fn_code(&opt, "licm_513");
    let first_cmp = lf.iter().position(|&w| (w & 0xFF) as u8 == OP_CMP_JZ).unwrap();
    assert!(
        lf[..first_cmp].iter().any(|&w| decode_insn(w).0 == OP_LOAD_IMM && decode_insn(w).4 == 513),
        "41D expected LOAD_IMM 513 hoisted before loop header:\n{}",
        vm::disassemble(&opt)
    );
    let fz = fn_code(&opt, "fcmp_zero_fn");
    assert!(
        fz.iter().any(|&w| {
            let (op, _, b, c, _) = decode_insn(w);
            op == OP_CMP_JZ && (c & CMP_FLAG_FLOAT) != 0 && (c & CMP_FLAG_IMM8) != 0 && b == 0
        }),
        "41E expected float OP_CMP_JZ #0.0:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        fz.iter().any(|&w| {
            let (op, _, _, _, imm) = decode_insn(w);
            let u = imm as u32;
            let rhs = (u >> 8) & 0xFF;
            let fl = ((u >> 16) & 0xFF) as u8;
            op == OP_CMP_SELECT && (fl & CMP_FLAG_FLOAT) != 0 && (fl & CMP_FLAG_IMM8) != 0 && rhs == 0
        }),
        "41E expected float OP_CMP_SELECT #0.0 (swapped from LHS -0.0):\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &(a, b) in &[(3i64, 5i64), (-4, 10), (0, 7)] {
        let e = vm::execute(&prog, "top_two_round", &[a, b]).unwrap();
        assert_eq!(vm::execute(&opt, "top_two_round", &[a, b]).unwrap(), e);
        assert_eq!(jit.call("top_two_round", &[a, b]).unwrap(), e);
    }
    for &n in &[0i64, 1, 2, 5, 10] {
        let e = vm::execute(&prog, "fib_m41", &[n]).unwrap();
        assert_eq!(vm::execute(&opt, "fib_m41", &[n]).unwrap(), e);
        assert_eq!(jit.call("fib_m41", &[n]).unwrap(), e);
    }
    for &x in &[0i64, 7, 100] {
        for name in ["sroa_ok", "licm_513"] {
            let e = vm::execute(&prog, name, &[x]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[x]).unwrap(), e);
            assert_eq!(jit.call(name, &[x]).unwrap(), e);
        }
    }
    for &x in &[0.0f64, -0.0, 1.5, -1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bits = x.to_bits() as i64;
        let e = vm::execute(&prog, "fcmp_zero_fn", &[bits, 111, 222]).unwrap();
        assert_eq!(vm::execute(&opt, "fcmp_zero_fn", &[bits, 111, 222]).unwrap(), e, "vm x={x}");
        assert_eq!(jit.call("fcmp_zero_fn", &[bits, 111, 222]).unwrap(), e, "jit x={x}");
    }
}

/// Milestone 43 (Optimizer v14): Slice-header entry hoist, `OP_FNEG`/`OP_FABS` const fold,
/// outer-loop IV BCE, zero-init `ALLOCA` SROA, branch-over-`JMP` inversion (NaN-exact) + multi-branch
/// LICM, read-only box `ALLOCA` SROA (preserving field-0 loads & across-branch uses), basic-block
/// `MADD` base-pointer CSE, post-LICM const-branch fold, dominating redundant `CMP_JZ` & post-loop
/// monotonic sub-IV BCE, and tail-loop `LDP64`+`BCE` hoisting.
#[test]
fn test_opt_m43_v14_passes_and_safety() {
    let two_bits = 2.0f64.to_bits();
    let neg3_bits = (-3.0f64).to_bits();
    let fn1 = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, two_bits as u32 as i32),
        encode_insn(OP_LOAD_HI32, 1, 0, 0, (two_bits >> 32) as u32 as i32),
        encode_insn(OP_FNEG, 1, 1, 0, 0),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, neg3_bits as u32 as i32),
        encode_insn(OP_LOAD_HI32, 2, 0, 0, (neg3_bits >> 32) as u32 as i32),
        encode_insn(OP_FABS, 2, 2, 0, 0),
        encode_insn(OP_FADD, 3, 1, 2, 0),
        encode_insn(OP_CMP_JZ, 0, 3, CMP_COND_GT | CMP_FLAG_FLOAT, 2),
        encode_insn(OP_JMP, 0, 0, 0, 3),
        encode_insn(OP_LOAD_IMM, 0, 0, 0, 10),
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 0, 0, 0, 20),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    let fn2 = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 16),
        encode_insn(OP_STORE64, 1, 0, 0, 0),
        encode_insn(OP_LOAD64, 2, 1, 0, 0),
        encode_insn(OP_LOAD64, 3, 1, 0, 8),
        encode_insn(OP_ADD, 0, 2, 3, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    let fn3 = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 16),
        encode_insn(OP_STORE64, 1, 0, 0, 0),
        encode_insn(OP_ADD_IMM, 3, 0, 0, 7),
        encode_insn(OP_STORE64, 1, 3, 0, 8),
        encode_insn(OP_ALLOCA, 2, 0, 0, 8),
        encode_insn(OP_STORE64, 2, 1, 0, 0),
        encode_insn(OP_MOV, 1, 2, 0, 0),
        encode_insn(OP_LOAD64, 4, 1, 0, 0),
        encode_insn(OP_LOAD64, 5, 4, 0, 0),
        encode_insn(OP_CMP_JZ, 5, 0, CMP_COND_GT | CMP_FLAG_IMM8, 2),
        encode_insn(OP_LOAD64, 6, 4, 0, 8),
        encode_insn(OP_RET, 6, 0, 0, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    let pc_fn4 = (fn1.len() + fn2.len() + fn3.len()) as i32;
    let fn4 = vec![
        encode_insn(OP_LOAD64, 1, 0, 0, 8),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 0),
        encode_insn(OP_CMP_JZ, 3, 1, CMP_COND_LT, 18),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 0),
        encode_insn(OP_CMP_JZ, 4, 1, CMP_COND_LT, 14),
        encode_insn(OP_BOUNDS_CHK, 3, 1, 0, 0),
        encode_insn(OP_LOAD64, 5, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 16),
        encode_insn(OP_MADD, 6, 3, 6, 5),
        encode_insn(OP_LOAD64, 7, 6, 0, 0),
        encode_insn(OP_LOAD64, 5, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 16),
        encode_insn(OP_MADD, 6, 3, 6, 5),
        encode_insn(OP_LOAD64, 8, 6, 0, 8),
        encode_insn(OP_ADD, 7, 7, 8, 0),
        encode_insn(OP_ADD, 2, 2, 7, 0),
        encode_insn(OP_ADD_IMM, 4, 4, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -13),
        encode_insn(OP_ADD_IMM, 3, 3, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -17),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    let fn5 = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 32),
        encode_insn(OP_STORE64, 2, 0, 0, 0),
        encode_insn(OP_STORE64, 2, 1, 0, 8),
        encode_insn(OP_ADD_IMM, 3, 0, 0, 10),
        encode_insn(OP_STORE64, 2, 3, 0, 16),
        encode_insn(OP_ADD_IMM, 3, 1, 0, 20),
        encode_insn(OP_STORE64, 2, 3, 0, 24),
        encode_insn(OP_ALLOCA, 4, 0, 0, 16),
        encode_insn(OP_STORE64, 4, 2, 0, 0),
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 2),
        encode_insn(OP_STORE64, 4, 5, 0, 8),
        encode_insn(OP_CALL, 0, 4, 1, pc_fn4),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    let prog = make_prog(vec![
        ("fneg_fabs_and_br_inv", 1, 4, fn1),
        ("zero_init_sroa", 1, 4, fn2),
        ("box_sroa_field0", 1, 7, fn3),
        ("sum_pairs_madd", 1, 9, fn4),
        ("driver_m43", 2, 6, fn5),
    ]);
    let opt = optimize_cpu_reference(&prog);
    if let Ok(mut ctx) = MetalContext::new(&[("scan.metal", scan::SHADER_SCAN)], scan::SCAN_KERNELS) {
        ctx.add_library("opt", &[("opt.metal", OPT_SHADER_SRC)], OPT_KERNELS).expect("Metal opt library");
        let gpu_opt = optimize_on_ctx(&ctx, &prog).expect("GPU opt failed").0;
        assert_eq!(opt.code, gpu_opt.code, "M43 GPU optimizer != CPU reference!");
    }

    let c1 = fn_code(&opt, "fneg_fabs_and_br_inv");
    assert_eq!(count_op(c1, OP_FNEG), 0, "14: expected OP_FNEG folded:\n{}", vm::disassemble(&opt));
    assert_eq!(count_op(c1, OP_FABS), 0, "14: expected OP_FABS folded:\n{}", vm::disassemble(&opt));
    assert_eq!(count_op(c1, OP_JMP), 0, "14-C: expected branch-over-JMP inverted:\n{}", vm::disassemble(&opt));
    assert_eq!(
        count_op(fn_code(&opt, "zero_init_sroa"), OP_ALLOCA),
        0,
        "14: expected zero-init ALLOCA SROA:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(
        count_op(fn_code(&opt, "box_sroa_field0"), OP_ALLOCA),
        0,
        "14-D + 16-A: expected both 8B box ALLOCA and exposed 16B multi-block ALLOCA eliminated:\n{}",
        vm::disassemble(&opt)
    );
    let c4 = fn_code(&opt, "sum_pairs_madd");
    assert_eq!(count_op(c4, OP_BOUNDS_CHK), 0, "14-B: expected outer-loop BCE:\n{}", vm::disassemble(&opt));
    assert_eq!(
        count_op(c4, OP_LDP64),
        1,
        "14-A: expected slice-header hoisted & LDP64-fused:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(count_op(c4, OP_MADD), 1, "14-E: expected duplicate MADD CSE'd to 1:\n{}", vm::disassemble(&opt));

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &x in &[-5.0f64, 0.0, 1.0, 1.0001, 5.0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        let bits = x.to_bits() as i64;
        let e = vm::execute(&prog, "fneg_fabs_and_br_inv", &[bits]).unwrap();
        assert_eq!(vm::execute(&opt, "fneg_fabs_and_br_inv", &[bits]).unwrap(), e, "vm x={x}");
        assert_eq!(jit.call("fneg_fabs_and_br_inv", &[bits]).unwrap(), e, "jit x={x}");
    }
    for &n in &[-3i64, 0, 5, 42] {
        for name in ["zero_init_sroa", "box_sroa_field0"] {
            let e = vm::execute(&prog, name, &[n]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[n]).unwrap(), e, "vm {name}({n})");
            assert_eq!(jit.call(name, &[n]).unwrap(), e, "jit {name}({n})");
        }
    }
    for &(a, b) in &[(3i64, 4i64), (-7, 19), (100, 200)] {
        let e = vm::execute(&prog, "driver_m43", &[a, b]).unwrap();
        assert_eq!(vm::execute(&opt, "driver_m43", &[a, b]).unwrap(), e);
        assert_eq!(jit.call("driver_m43", &[a, b]).unwrap(), e);
    }
}

/// Milestone 45 (Opt v15-A..F): multi-round acyclic leaf inlining (<= 44), post-SROA copy-prop,
/// IEEE-754 `FMUL x, 2.0 -> FADD x, x`, zero-growth loop-inv hoisting (64-bit FP consts, reused
/// `LOAD_IMM`, invariant `MADD`, store-free `LOAD64` + store-bearing negative safety), gap `LDP64`
/// fusion (+ negative safety), and `STP64`/`LDP64` scalar-slot SROA (with register-swap safety).
#[test]
fn test_opt_m45_v15_passes_and_safety() {
    // 1. 15-C: IEEE-754 bit-exact `FMUL x, 2.0` -> `FADD x, x` + dead `+2.0` pair elimination.
    let fmul_two = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
        encode_insn(OP_LOAD_HI32, 1, 0, 0, 0x4000_0000), // +2.0
        encode_insn(OP_FMUL, 2, 0, 1, 0),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    // 2. 15-F + 15-B: Non-escaping 24-byte `ALLOCA` with `STP64` + clobbered slot regs + `LDP64` swap!
    //    Stores (r0, r1) at [r3+0/8], r2 at [r3+16], clobbers r0/r1, then `LDP64 r1, r0, [r3+0]` (swap!)
    //    and returns `r0 - r1 + r2` (= original `r1 - r0 + r2`).
    let sroa_ldp_swap = vec![
        encode_insn(OP_ALLOCA, 3, 0, 0, 24),
        encode_insn(OP_STP64, 3, 0, 1, 0),
        encode_insn(OP_STORE64, 3, 2, 0, 16),
        encode_insn(OP_ADD_IMM, 0, 0, 0, 99),
        encode_insn(OP_ADD_IMM, 1, 1, 0, 77),
        encode_insn(OP_LDP64, 1, 3, 0, 0), // r1 = old r0, r0 = old r1
        encode_insn(OP_LOAD64, 4, 3, 0, 16),
        encode_insn(OP_SUB, 5, 0, 1, 0),
        encode_insn(OP_ADD, 5, 5, 4, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    // 3. 15-D + 15-E: Store-free loop hoisting 64-bit FP const (`1.5`), invariant `LOAD64 [r0+0]`,
    //    and gap-aware `LDP64` across pure ALU.
    let licm_and_gap_ldp = vec![
        encode_insn(OP_LOAD64, 2, 0, 0, 0),
        encode_insn(OP_ADD_IMM, 4, 1, 0, 3), // pure ALU gap (does not touch r3 or r0)
        encode_insn(OP_LOAD64, 3, 0, 0, 8),  // gap-fuses with PC 0 -> `LDP64 r2, r3, [r0+0]`
        encode_insn(OP_ADD, 4, 4, 2, 0),
        encode_insn(OP_ADD, 4, 4, 3, 0),
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 0), // acc = 0
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 0), // i = 0
        encode_insn(OP_CMP_JZ, 6, 1, CMP_COND_LT, 8),
        // loop body (pc 8):
        encode_insn(OP_LOAD_IMM, 7, 0, 0, 0),
        encode_insn(OP_LOAD_HI32, 7, 0, 0, 0x3FF8_0000), // 1.5 (64-bit FP const)
        encode_insn(OP_LOAD64, 8, 0, 0, 0),              // invariant load in store-free loop!
        encode_insn(OP_FADD, 5, 5, 7, 0),
        encode_insn(OP_FADD, 5, 5, 8, 0),
        encode_insn(OP_ADD_IMM, 6, 6, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -7),
        encode_insn(OP_F64_TO_I64, 5, 5, 0, 0),
        encode_insn(OP_ADD, 5, 5, 4, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    // 4. 15-D negative safety: store-bearing loop MUST NOT hoist `LOAD64 [r0+0]` (mutated every iter!).
    let licm_store_safety = vec![
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0), // sum = 0
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 0), // i = 0
        encode_insn(OP_CMP_JZ, 3, 1, CMP_COND_LT, 7),
        encode_insn(OP_LOAD64, 4, 0, 0, 0), // reads mutated slot [r0+0]
        encode_insn(OP_ADD, 2, 2, 4, 0),
        encode_insn(OP_ADD_IMM, 4, 4, 0, 1),
        encode_insn(OP_STORE64, 0, 4, 0, 0), // mutates [r0+0]!
        encode_insn(OP_ADD_IMM, 3, 3, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -6),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    // 5. 15-A: 3-level call chain (`leaf_a -> mid_b (34 insns acyclic) -> top_c`) verified to inline completely!
    let leaf_a = vec![encode_insn(OP_ADD_IMM, 1, 0, 0, 7), encode_insn(OP_RET, 1, 0, 0, 0)];
    let pc_leaf_a = (fmul_two.len() + sroa_ldp_swap.len() + licm_and_gap_ldp.len() + licm_store_safety.len()) as i32;
    let mut mid_b = vec![encode_insn(OP_CALL, 1, 0, 1, pc_leaf_a)];
    for _ in 0..33 {
        mid_b.push(encode_insn(OP_ADD_IMM, 1, 1, 0, 1));
    }
    mid_b.push(encode_insn(OP_RET, 1, 0, 0, 0));
    let pc_mid_b = pc_leaf_a + (leaf_a.len() as i32);
    let top_c = vec![encode_insn(OP_CALL, 1, 0, 1, pc_mid_b), encode_insn(OP_RET, 1, 0, 0, 0)];
    // Driver for pointer-taking functions (`licm_and_gap_ldp`, `licm_store_safety`).
    let pc_licm = (fmul_two.len() + sroa_ldp_swap.len()) as i32;
    let pc_safety = pc_licm + (licm_and_gap_ldp.len() as i32);
    let driver = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 16),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 0),
        encode_insn(OP_LOAD_HI32, 3, 0, 0, 0x3FF0_0000), // 1.0f64
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 11),
        encode_insn(OP_STP64, 2, 3, 4, 0),
        encode_insn(OP_MOV, 5, 2, 0, 0),
        encode_insn(OP_MOV, 6, 0, 0, 0),
        encode_insn(OP_CALL, 7, 5, 2, pc_licm),
        encode_insn(OP_STORE64, 2, 1, 0, 0),
        encode_insn(OP_MOV, 5, 2, 0, 0),
        encode_insn(OP_MOV, 6, 0, 0, 0),
        encode_insn(OP_CALL, 8, 5, 2, pc_safety),
        encode_insn(OP_ADD, 7, 7, 8, 0),
        encode_insn(OP_RET, 7, 0, 0, 0),
    ];

    let prog = make_prog(vec![
        ("fmul_two", 1, 3, fmul_two),
        ("sroa_ldp_swap", 3, 6, sroa_ldp_swap),
        ("licm_and_gap_ldp", 2, 9, licm_and_gap_ldp),
        ("licm_store_safety", 2, 5, licm_store_safety),
        ("leaf_a", 1, 2, leaf_a),
        ("mid_b", 1, 2, mid_b),
        ("top_c", 1, 2, top_c),
        ("driver_m45", 2, 9, driver),
    ]);
    let opt = optimize_cpu_reference(&prog);
    if let Ok(mut ctx) = MetalContext::new(&[("scan.metal", scan::SHADER_SCAN)], scan::SCAN_KERNELS) {
        ctx.add_library("opt", &[("opt.metal", OPT_SHADER_SRC)], OPT_KERNELS).expect("Metal opt library");
        let gpu_opt = optimize_on_ctx(&ctx, &prog).expect("GPU opt failed").0;
        assert_eq!(opt.code, gpu_opt.code, "M45 GPU optimizer != CPU reference!");
    }

    let c_fmul = fn_code(&opt, "fmul_two");
    assert_eq!(count_op(c_fmul, OP_FMUL), 0, "15-C: FMUL 2.0 -> FADD:\n{}", vm::disassemble(&opt));
    assert_eq!(count_op(c_fmul, OP_FADD), 1, "15-C: expected FADD x, x:\n{}", vm::disassemble(&opt));
    assert_eq!(count_op(c_fmul, OP_LOAD_HI32), 0, "15-C: dead 2.0 const cleanup:\n{}", vm::disassemble(&opt));

    let c_sroa = fn_code(&opt, "sroa_ldp_swap");
    assert_eq!(count_op(c_sroa, OP_ALLOCA), 0, "15-F: ALLOCA with STP64+LDP64 SROA:\n{}", vm::disassemble(&opt));
    assert_eq!(count_op(c_sroa, OP_LDP64), 0, "15-F: LDP64 eliminated by SROA:\n{}", vm::disassemble(&opt));

    let c_licm = fn_code(&opt, "licm_and_gap_ldp");
    assert_eq!(count_op(c_licm, OP_LDP64), 1, "15-E: gap-aware LDP64 fusion:\n{}", vm::disassemble(&opt));
    // Verify 64-bit FP const (`LOAD_HI32`) AND store-free invariant `LOAD64` are hoisted before loop backedge target!
    let back_idx = c_licm
        .iter()
        .position(|&w| (w & 0xFF) as u8 == OP_CMP_JZ && ((w >> 32) as i32) < 0)
        .expect("expected inverted loop backedge in licm_and_gap_ldp");
    let hdr_idx = (back_idx as i32 + ((c_licm[back_idx] >> 32) as i32)) as usize;
    assert_eq!(
        count_op(&c_licm[hdr_idx..=back_idx], OP_LOAD_HI32),
        0,
        "15-D: expected 64-bit FP const hoisted out of loop:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(
        count_op(&c_licm[hdr_idx..=back_idx], OP_LOAD64),
        0,
        "15-D: expected store-free invariant LOAD64 hoisted out of loop:\n{}",
        vm::disassemble(&opt)
    );

    assert_eq!(
        count_op(fn_code(&opt, "top_c"), OP_CALL),
        0,
        "15-A: expected multi-round acyclic leaf inlining:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &x in &[0.0f64, -0.0, 1.0, -3.5, f64::MIN_POSITIVE, f64::from_bits(1), f64::INFINITY, f64::NEG_INFINITY] {
        let bits = x.to_bits() as i64;
        let e = vm::execute(&prog, "fmul_two", &[bits]).unwrap();
        assert_eq!(vm::execute(&opt, "fmul_two", &[bits]).unwrap(), e, "vm fmul_two({x})");
        assert_eq!(jit.call("fmul_two", &[bits]).unwrap(), e, "jit fmul_two({x})");
    }
    let nan_res = jit.call("fmul_two", &[f64::NAN.to_bits() as i64]).unwrap();
    assert!(f64::from_bits(nan_res as u64).is_nan());
    for &(a, b, c) in &[(10i64, 30, 5), (-7, 42, 100), (0, 0, -1)] {
        let e = vm::execute(&prog, "sroa_ldp_swap", &[a, b, c]).unwrap();
        assert_eq!(vm::execute(&opt, "sroa_ldp_swap", &[a, b, c]).unwrap(), e);
        assert_eq!(jit.call("sroa_ldp_swap", &[a, b, c]).unwrap(), e);
    }
    for &(n, init) in &[(0i64, 5i64), (1, 10), (6, 3)] {
        let e = vm::execute(&prog, "driver_m45", &[n, init]).unwrap();
        assert_eq!(vm::execute(&opt, "driver_m45", &[n, init]).unwrap(), e, "vm driver({n},{init})");
        assert_eq!(jit.call("driver_m45", &[n, init]).unwrap(), e, "jit driver({n},{init})");
    }
    for &x in &[-5i64, 0, 100] {
        let e = vm::execute(&prog, "top_c", &[x]).unwrap();
        assert_eq!(vm::execute(&opt, "top_c", &[x]).unwrap(), e);
        assert_eq!(jit.call("top_c", &[x]).unwrap(), e);
    }
}
