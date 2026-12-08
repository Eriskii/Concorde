//! Optimizer v11+ unit tests (Milestone 37+: 64-reg graph coloring, IV range-offset BCE,
//! monotonic sub-IV BCE, and indexed-offset base-pointer strength reduction).

use super::*;
use crate::arm64::Arm64Backend;
use crate::compiler::{CompileTimings, CompiledFn, CompiledProgram};
use crate::vm;

fn make_prog(fns: Vec<(&str, u32, u32, Vec<u64>)>) -> CompiledProgram {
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

fn fn_code<'a>(prog: &'a CompiledProgram, name: &str) -> &'a [u64] {
    let f = &prog.functions[prog.fn_by_name[name]];
    &prog.code[f.pc as usize..(f.pc + f.code_len) as usize]
}

fn count_op(slice: &[u64], op: u8) -> usize {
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
