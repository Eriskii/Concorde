//! Unit tests, CPU/JIT verification, and Apple M5 AGX safety checks for the GPU MIR optimizer.

use super::*;
use crate::arm64::Arm64Backend;
use crate::compiler::CompileTimings;
use crate::vm;

pub(super) fn make_prog(fns: Vec<(&str, u32, u32, Vec<u64>)>) -> CompiledProgram {
    let mut code = Vec::new();
    let mut functions = Vec::new();
    let mut fn_by_name = HashMap::new();
    for (fid, (name, params, max_regs, insns)) in fns.into_iter().enumerate() {
        let pc = code.len() as u32;
        let len = insns.len() as u32;
        code.extend(insns);
        fn_by_name.insert(name.to_string(), fid);
        functions.push(CompiledFn {
            name: name.to_string(),
            fn_id: fid as u32,
            pc,
            code_len: len,
            param_count: params,
            max_regs,
        });
    }
    let total_insns = code.len();
    let num_fns = functions.len();
    CompiledProgram {
        code,
        rodata: Vec::new(),
        functions,
        fn_by_name,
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
            num_fns,
            total_insns,
        },
    }
}

#[test]
fn test_opt_shader_agx_safety_and_exports() {
    assert!(!OPT_SHADER_SRC.contains("nullptr"), "opt.metal must never use nullptr");
    assert!(OPT_SHADER_SRC.contains("kernel void opt_measure_inline"));
    assert!(OPT_SHADER_SRC.contains("kernel void opt_expand_inline"));
    assert!(OPT_SHADER_SRC.contains("kernel void opt_optimize_functions"));
    assert!(OPT_SHADER_SRC.contains("kernel void opt_pack_and_patch_calls"));
    assert!(!OPT_SHADER_SRC.contains("k--"), "opt.metal must not use backwards k-- loops");
}

#[test]
fn test_opt_fib_tre_fuses_cmp_jz_add_imm_and_matches_vm_and_jit() {
    let fib_code = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 2),
        encode_insn(OP_LT, 1, 0, 1, 0),
        encode_insn(OP_JZ, 1, 0, 0, 2),
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 1),
        encode_insn(OP_SUB, 2, 0, 2, 0),
        encode_insn(OP_CALL, 1, 2, 1, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 2),
        encode_insn(OP_SUB, 3, 0, 3, 0),
        encode_insn(OP_CALL, 2, 3, 1, 0),
        encode_insn(OP_ADD, 1, 1, 2, 0),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    let prog = make_prog(vec![("fib", 1, 8, fib_code)]);
    let opt = optimize_cpu_reference(&prog);

    let call_count = opt.code.iter().filter(|&&w| (w & 0xFF) as u8 == OP_CALL).count();
    assert_eq!(call_count, 1, "expected TRE to eliminate tail fib(n-2) call:\n{}", vm::disassemble(&opt));
    assert!(opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_JZ), "expected OP_CMP_JZ fusion");
    assert!(opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_ADD_IMM), "expected OP_ADD_IMM fusion");

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for n in [0, 1, 2, 3, 5, 10, 20] {
        let expected = vm::execute(&prog, "fib", &[n]).unwrap();
        let got_vm = vm::execute(&opt, "fib", &[n]).unwrap();
        let got_jit = jit.call("fib", &[n]).unwrap();
        assert_eq!(got_vm, expected, "VM mismatch at fib({})", n);
        assert_eq!(got_jit, expected, "ARM64 JIT mismatch at fib({})", n);
    }
}

#[test]
fn test_opt_inline_const_fold_bounds_elim_and_ror_fusion() {
    // helper(x): computes (3 * 4 + 5) + x + 0 = 17 + x
    let helper = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 3),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 4),
        encode_insn(OP_MUL, 3, 1, 2, 0),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 5),
        encode_insn(OP_ADD, 5, 3, 4, 0),
        encode_insn(OP_ADD, 6, 5, 0, 0),
        encode_insn(OP_LOAD_IMM, 7, 0, 0, 0),
        encode_insn(OP_ADD, 8, 6, 7, 0),
        encode_insn(OP_MOV, 1, 8, 0, 0),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    // caller(x): calls helper(x) with constant-index bounds check eliminated -> inlined to ADD_IMM + RET!
    let caller = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 2),
        encode_insn(OP_BOUNDS_CHK, 1, 0, 1, 16),
        encode_insn(OP_MOV, 2, 0, 0, 0),
        encode_insn(OP_CALL, 3, 2, 1, 0),
        encode_insn(OP_MOV, 1, 3, 0, 0),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    let prog = make_prog(vec![("helper", 1, 10, helper), ("caller", 1, 8, caller)]);
    let opt = optimize_cpu_reference(&prog);

    assert!(opt.functions[0].code_len <= 2, "helper should fold down to ADD_IMM + RET:\n{}", vm::disassemble(&opt));
    assert!(
        opt.functions[1].code_len <= 2,
        "caller should inline helper & fold to ADD_IMM + RET:\n{}",
        vm::disassemble(&opt)
    );
    assert!(!opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK), "const bounds check must be eliminated");
    assert!(!opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_CALL), "small leaf helper must be inlined");

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for x in [-10, 0, 25, 1000] {
        assert_eq!(vm::execute(&opt, "caller", &[x]).unwrap(), x + 17);
        assert_eq!(jit.call("caller", &[x]).unwrap(), x + 17);
    }
}

#[test]
fn test_opt_m8_direct_tco_gcd_and_void_guarded() {
    // 1. gcd(a, b): if b == 0 { return a; } gcd(b, a % b)
    let gcd = vec![
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_EQ, 2, 1, 2, 0),
        encode_insn(OP_JZ, 2, 0, 0, 2),
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_MOV, 3, 1, 0, 0),
        encode_insn(OP_MOD, 4, 0, 1, 0),
        encode_insn(OP_CALL, 2, 3, 2, 0),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    // 2. count_down(n): if n > 0 { count_down(n - 1); }  (branch targets trailing OP_RET_VOID!)
    let count_down = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
        encode_insn(OP_GT, 1, 0, 1, 0),
        encode_insn(OP_JZ, 1, 0, 0, 4), // jumps directly to OP_RET_VOID at pc 6
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 1),
        encode_insn(OP_SUB, 2, 0, 2, 0),
        encode_insn(OP_CALL, 1, 2, 1, 8), // self pc = 8
        encode_insn(OP_RET_VOID, 0, 0, 0, 0),
    ];
    let prog = make_prog(vec![("gcd", 2, 6, gcd), ("count_down", 1, 4, count_down)]);
    let opt = optimize_cpu_reference(&prog);

    assert!(
        !opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_CALL),
        "both tail calls must be eliminated:\n{}",
        vm::disassemble(&opt)
    );
    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for (a, b) in [(48, 18), (1071, 462), (17, 13), (100, 0)] {
        let expected = vm::execute(&prog, "gcd", &[a, b]).unwrap();
        assert_eq!(vm::execute(&opt, "gcd", &[a, b]).unwrap(), expected);
        assert_eq!(jit.call("gcd", &[a, b]).unwrap(), expected);
    }
    // Deep recursion count_down(100_000) would overflow stack without TCO; succeeds instantly as a loop!
    assert_eq!(jit.call("count_down", &[100_000]).unwrap(), 0);
}

#[test]
fn test_opt_m8_ror32_and_mask_bypass_and_dead_hi32() {
    // rotr32(x, 7) with redundant & 0xFFFF_FFFF masks (matches SHA-256 pattern):
    //   v = x & 0xFFFF_FFFF
    //   r = ((v >> 7) | ((v << 25) & 0xFFFF_FFFF)) & 0xFFFF_FFFF
    let code = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, -1),
        encode_insn(OP_LOAD_HI32, 1, 0, 0, 0),
        encode_insn(OP_BIT_AND, 2, 0, 1, 0), // v = x & 0xFFFF_FFFF
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 7),
        encode_insn(OP_SHR, 4, 2, 3, 0), // v >> 7
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 25),
        encode_insn(OP_SHL, 6, 2, 5, 0), // v << 25
        encode_insn(OP_LOAD_IMM, 7, 0, 0, -1),
        encode_insn(OP_LOAD_HI32, 7, 0, 0, 0),
        encode_insn(OP_BIT_AND, 6, 6, 7, 0), // (v << 25) & 0xFFFF_FFFF
        encode_insn(OP_BIT_OR, 4, 4, 6, 0),  // fuse -> OP_ROR_IMM r4, r0, c=1, imm=7 (bypassing r2!)
        encode_insn(OP_LOAD_IMM, 8, 0, 0, -1),
        encode_insn(OP_LOAD_HI32, 8, 0, 0, 0),
        encode_insn(OP_BIT_AND, 4, 4, 8, 0), // redundant mask eliminated via zero_hi[r4] == 32!
        encode_insn(OP_RET, 4, 0, 0, 0),
    ];
    let prog = make_prog(vec![("rotr32_7", 1, 10, code)]);
    let opt = optimize_cpu_reference(&prog);

    assert!(
        opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_ROR_IMM && ((w >> 24) & 0xFF) == 1 && (w >> 32) as i32 == 7),
        "expected 32-bit OP_ROR_IMM(7):\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        !opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_LOAD_HI32),
        "dead 0xFFFF_FFFF 64-bit masks must be eliminated:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        opt.functions[0].code_len <= 2,
        "entire rotr32_7 must collapse to OP_ROR_IMM + OP_RET:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for x in [0i64, 1, 0x1234_5678, -1, 0xDEAD_BEEF_CAFE_BABEu64 as i64] {
        let expected = ((x as u32).rotate_right(7) as u64) as i64;
        assert_eq!(vm::execute(&opt, "rotr32_7", &[x]).unwrap(), expected);
        assert_eq!(jit.call("rotr32_7", &[x]).unwrap(), expected);
    }
}

#[test]
fn test_opt_m8_dominating_guard_bce_and_idx8_zero_store() {
    // Sieve-like byte-array loop:
    //   r1 = alloca(32); r2 = 0; while r2 <=u 31 { bounds_chk(r2 < 32); *(u8*)(r1 + r2) = 0; r2 += 1; }
    let code = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 32),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 31),
        encode_insn(OP_ULE, 3, 2, 3, 0),
        encode_insn(OP_JZ, 3, 0, 0, 8), // -> pc 12 (RET)
        encode_insn(OP_BOUNDS_CHK, 2, 0, 1, 32),
        encode_insn(OP_ADD, 4, 1, 2, 0),
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),
        encode_insn(OP_STORE8, 4, 5, 0, 0),
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 1),
        encode_insn(OP_ADD, 2, 2, 6, 0),
        encode_insn(OP_JMP, 0, 0, 0, -9), // -> pc 2
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    let prog = make_prog(vec![("zero_buf", 0, 8, code)]);
    let opt = optimize_cpu_reference(&prog);

    assert!(
        !opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK),
        "dominating unsigned loop guard must eliminate OP_BOUNDS_CHK:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        opt.code.iter().any(|&w| (w & 0xFF) as u8 == OP_STORE_IDX8 && (w >> 32) as i32 == 1),
        "zero byte store must fuse to OP_STORE_IDX8(imm=1 -> WZR):\n{}",
        vm::disassemble(&opt)
    );
    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    assert_eq!(vm::execute(&opt, "zero_buf", &[]).unwrap(), 32);
    assert_eq!(jit.call("zero_buf", &[]).unwrap(), 32);
}

#[test]
fn test_opt_m10_load_store_fwd_add_imm_fold_dynamic_bce_and_fcmp_jz() {
    // 1. Store-to-load & redundant load forwarding + chained OP_ADD_IMM offset folding
    let fwd_code = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 32),
        encode_insn(OP_ADD_IMM, 3, 2, 0, 8),
        encode_insn(OP_ADD_IMM, 4, 3, 0, 8), // r4 = r2 + 16
        encode_insn(OP_STORE64, 4, 0, 0, 0), // *(r2 + 16) = r0
        encode_insn(OP_LOAD64, 5, 2, 0, 16), // must fold & forward directly from r0!
        encode_insn(OP_LOAD64, 6, 4, 0, 0),  // must also forward from r0!
        encode_insn(OP_ADD, 7, 5, 6, 0),
        // Unmasked STORE8 must NOT forward unmasked >255 value!
        encode_insn(OP_STORE8, 2, 1, 0, 0),
        encode_insn(OP_LOAD8, 8, 2, 0, 0),
        encode_insn(OP_ADD, 0, 7, 8, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    // 2. Dynamic-register unsigned `idx < len` loop guard BCE + duplicate BCE elimination
    let bce_code = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 64),    // data buffer (8 i64s)
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),   // idx = 0
        encode_insn(OP_ULT, 3, 2, 0, 0),        // idx <u r0 (dynamic len)
        encode_insn(OP_JZ, 3, 0, 0, 6),         // -> pc 9 (RET)
        encode_insn(OP_BOUNDS_CHK, 2, 0, 0, 0), // dominated by `idx <u r0` -> ELIMINATED!
        encode_insn(OP_STORE_IDX64, 1, 2, 2, 0),
        encode_insn(OP_BOUNDS_CHK, 2, 0, 0, 0), // duplicate -> ALSO ELIMINATED!
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -6), // -> pc 2
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];

    // 3. Float comparison + JZ / JNZ -> OP_CMP_JZ (CMP_FLAG_FLOAT) with NaN exactness
    let fcmp_code = vec![
        encode_insn(OP_FLT, 2, 0, 1, 0),
        encode_insn(OP_JZ, 2, 0, 0, 3), // -> pc 4
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 10),
        encode_insn(OP_RET, 3, 0, 0, 0),
        encode_insn(OP_FGT, 2, 0, 1, 0),
        encode_insn(OP_JNZ, 2, 0, 0, 3), // -> pc 8
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 20),
        encode_insn(OP_RET, 3, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 30),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];

    let prog =
        make_prog(vec![("fwd_mem", 2, 10, fwd_code), ("dyn_bce", 1, 5, bce_code), ("fcmp_branch", 2, 5, fcmp_code)]);
    let opt = optimize_cpu_reference(&prog);

    // Check fwd_mem eliminated all OP_LOAD64s and OP_ADD_IMMs (kept OP_LOAD8 for unmasked r1!)
    let f0 = &opt.functions[0];
    let s0 = &opt.code[f0.pc as usize..(f0.pc + f0.code_len) as usize];
    assert!(
        !s0.iter().any(|&w| (w & 0xFF) as u8 == OP_LOAD64),
        "redundant LOAD64s must forward:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        !s0.iter().any(|&w| (w & 0xFF) as u8 == OP_ADD_IMM),
        "chained ADD_IMM must fold:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        s0.iter().any(|&w| (w & 0xFF) as u8 == OP_LOAD8),
        "unmasked STORE8 must NOT forward to LOAD8:\n{}",
        vm::disassemble(&opt)
    );

    // Check dyn_bce eliminated BOTH dynamic OP_BOUNDS_CHK instructions!
    let f1 = &opt.functions[1];
    let s1 = &opt.code[f1.pc as usize..(f1.pc + f1.code_len) as usize];
    assert!(
        !s1.iter().any(|&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK),
        "dynamic unsigned <u guard must eliminate BCE:\n{}",
        vm::disassemble(&opt)
    );

    // Check fcmp_branch fused BOTH OP_FLT+JZ and OP_FGT+JNZ into OP_CMP_JZ(CMP_FLAG_FLOAT)!
    let f2 = &opt.functions[2];
    let s2 = &opt.code[f2.pc as usize..(f2.pc + f2.code_len) as usize];
    let fcmp_jz_cnt =
        s2.iter().filter(|&&w| (w & 0xFF) as u8 == OP_CMP_JZ && (((w >> 24) as u8) & CMP_FLAG_FLOAT) != 0).count();
    assert_eq!(fcmp_jz_cnt, 2, "expected 2 fused float OP_CMP_JZ insns:\n{}", vm::disassemble(&opt));

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    // Verify unmasked r1 = 0x1234 truncates to 0x34 via LOAD8!
    assert_eq!(vm::execute(&opt, "fwd_mem", &[100, 0x1234]).unwrap(), 200 + 0x34);
    assert_eq!(jit.call("fwd_mem", &[100, 0x1234]).unwrap(), 200 + 0x34);
    assert_eq!(vm::execute(&opt, "dyn_bce", &[8]).unwrap(), 8);
    assert_eq!(jit.call("dyn_bce", &[8]).unwrap(), 8);
    for (a, b, exp) in [
        (1.0f64, 2.0, 10),
        (3.0, 2.0, 30),
        (2.0, 2.0, 20),
        (f64::NAN, 1.0, 20),
        (1.0, f64::NAN, 20),
        (f64::NAN, f64::NAN, 20),
    ] {
        let ab = a.to_bits() as i64;
        let bb = b.to_bits() as i64;
        assert_eq!(vm::execute(&prog, "fcmp_branch", &[ab, bb]).unwrap(), exp);
        assert_eq!(vm::execute(&opt, "fcmp_branch", &[ab, bb]).unwrap(), exp);
        assert_eq!(jit.call("fcmp_branch", &[ab, bb]).unwrap(), exp);
    }
}

#[test]
fn test_opt_m13_multi_return_inline_hoist_alloca_ifconv_and_sym_cse() {
    // 1. Multi-return leaf helper `clamp_pos(x)` -> early OP_RET + final OP_RET, RO param `r0`
    let clamp_pos = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
        encode_insn(OP_LT, 2, 0, 1, 0),
        encode_insn(OP_JZ, 2, 0, 0, 2),
        encode_insn(OP_RET, 1, 0, 0, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    // Caller of multi-return leaf helper: must inline completely (0 OP_CALL)!
    let call_clamp = vec![
        encode_insn(OP_MOV, 1, 0, 0, 0),
        encode_insn(OP_CALL, 2, 1, 1, 0),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 10),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];

    // 2. Loop with ALLOCA 4096 overwritten by [val; 512] STORE_IDX64 + CMP_FLAG_IMM_SH12 BCE + branchless if-conv!
    let hoist_and_ifconv = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),    // 0: acc = 0
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),    // 1: t = 0
        encode_insn(OP_LT, 3, 2, 0, 0),          // 2: t < iters
        encode_insn(OP_JZ, 3, 0, 0, 22),         // 3: -> 25
        encode_insn(OP_ALLOCA, 4, 0, 0, 4096),   // 4: ALLOCA inside loop! (must hoist to pc=0!)
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 1),    // 5: val = 1
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 0),    // 6: i = 0
        encode_insn(OP_LOAD_IMM, 7, 0, 0, 512),  // 7: n = 512 (512 * 8 == 4096)
        encode_insn(OP_LT, 8, 6, 7, 0),          // 8: i < 512
        encode_insn(OP_JZ, 8, 0, 0, 4),          // 9: -> 13
        encode_insn(OP_STORE_IDX64, 4, 6, 5, 0), // 10: a[i] = 1
        encode_insn(OP_ADD_IMM, 6, 6, 0, 1),     // 11: i += 1
        encode_insn(OP_JMP, 0, 0, 0, -4),        // 12: -> 8
        // Unsigned loop `j < 4096` -> CMP_FLAG_IMM_SH12 + BCE + branchless `if b[j] != 0 { acc += 1 }`!
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 0),      // 13: j = 0
        encode_insn(OP_LOAD_IMM, 7, 0, 0, 4096),   // 14: limit = 4096 (1 << 12)
        encode_insn(OP_ULT, 8, 6, 7, 0),           // 15: j <u 4096
        encode_insn(OP_JZ, 8, 0, 0, 8),            // 16: -> 24
        encode_insn(OP_BOUNDS_CHK, 6, 0, 1, 4096), // 17: MUST BE ELIMINATED by CMP_FLAG_IMM_SH12!
        encode_insn(OP_LOAD_IDX8, 9, 4, 6, 0),     // 18: byte = a_bytes[j]
        encode_insn(OP_LOAD_IMM, 10, 0, 0, 0),     // 19: 0
        encode_insn(OP_NE, 10, 9, 10, 0),          // 20: byte != 0
        encode_insn(OP_JZ, 10, 0, 0, 2),           // 21: -> 23 (if-converted to BOOL_NORM + ADD!)
        encode_insn(OP_ADD_IMM, 1, 1, 0, 1),       // 22: acc += 1
        encode_insn(OP_ADD_IMM, 6, 6, 0, 1),       // 23: j += 1
        encode_insn(OP_JMP, 0, 0, 0, -9),          // 24: -> 15 -> wait, target 15!
        // Actually patch jumps cleanly below!
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1), // 25: t += 1
        encode_insn(OP_JMP, 0, 0, 0, -24),   // 26: -> 2
        encode_insn(OP_RET, 1, 0, 0, 0),     // 27: ret acc
    ];
    // Fix exact relative jumps in `hoist_and_ifconv`:
    let mut hoist_fn = hoist_and_ifconv;
    hoist_fn[3] = encode_insn(OP_JZ, 3, 0, 0, 24); // 3 + 24 = 27 (RET)
    hoist_fn[16] = encode_insn(OP_JZ, 8, 0, 0, 9); // 16 + 9 = 25 (t += 1)
    hoist_fn[24] = encode_insn(OP_JMP, 0, 0, 0, -10); // 24 - 10 = 14 (loop header: LOAD_IMM 4096; ULT; JZ)

    // 3. Symbolic indexed-load + BOUNDS_CHK CSE: loads `arr[i - 2]` twice -> only 1 LOAD_IDX64 & 1 BOUNDS_CHK!
    let sym_cse = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 64),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 42),
        encode_insn(OP_STORE64, 1, 2, 0, 24),   // arr[3] = 42
        encode_insn(OP_ADD_IMM, 3, 0, 0, -2),   // idx1 = i - 2
        encode_insn(OP_BOUNDS_CHK, 3, 0, 1, 8), // chk #1
        encode_insn(OP_LOAD_IDX64, 3, 1, 3, 0), // v1 = arr[i - 2] (overwrites r3!)
        encode_insn(OP_ADD_IMM, 4, 0, 0, -2),   // idx2 = i - 2
        encode_insn(OP_BOUNDS_CHK, 4, 0, 1, 8), // chk #2 -> MUST BE ELIMINATED!
        encode_insn(OP_LOAD_IDX64, 4, 1, 4, 0), // v2 = arr[i - 2] -> MUST BE FORWARDED FROM r3!
        encode_insn(OP_ADD, 5, 3, 4, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];

    let prog = make_prog(vec![
        ("clamp_pos", 1, 4, clamp_pos),
        ("call_clamp", 1, 4, call_clamp),
        ("hoist_ifconv", 1, 12, hoist_fn),
        ("sym_cse", 1, 6, sym_cse),
    ]);
    let opt = optimize_cpu_reference(&prog);

    // 1. Multi-return leaf inlined into `call_clamp`
    let f1 = &opt.functions[1];
    let s1 = &opt.code[f1.pc as usize..(f1.pc + f1.code_len) as usize];
    assert!(
        !s1.iter().any(|&w| (w & 0xFF) as u8 == OP_CALL),
        "expected multi-return leaf `clamp_pos` to inline:\n{}",
        vm::disassemble(&opt)
    );

    // 2. ALLOCA hoisted to pc=0, BCE eliminated via CMP_FLAG_IMM_SH12, and if-converted via OP_BOOL_NORM!
    let f2 = &opt.functions[2];
    let s2 = &opt.code[f2.pc as usize..(f2.pc + f2.code_len) as usize];
    assert_eq!((s2[0] & 0xFF) as u8, OP_ALLOCA, "expected loop ALLOCA hoisted to entry:\n{}", vm::disassemble(&opt));
    assert!(
        !s2.iter().any(|&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK),
        "expected CMP_FLAG_IMM_SH12 to eliminate BOUNDS_CHK:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        s2.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_JZ && (((w >> 24) as u8) & CMP_FLAG_IMM_SH12) != 0),
        "expected CMP_FLAG_IMM_SH12 in loop header:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        s2.iter().any(|&w| (w & 0xFF) as u8 == OP_CINC),
        "expected branchless if-conversion (OP_CINC):\n{}",
        vm::disassemble(&opt)
    );

    // 3. Symbolic indexed-load + BOUNDS_CHK CSE
    let f3 = &opt.functions[3];
    let s3 = &opt.code[f3.pc as usize..(f3.pc + f3.code_len) as usize];
    let bchk_cnt = s3.iter().filter(|&&w| (w & 0xFF) as u8 == OP_BOUNDS_CHK).count();
    let ldi_cnt = s3.iter().filter(|&&w| (w & 0xFF) as u8 == OP_LOAD_IDX64).count();
    assert_eq!(bchk_cnt, 1, "expected 1 symbolic BOUNDS_CHK after CSE:\n{}", vm::disassemble(&opt));
    assert_eq!(ldi_cnt, 1, "expected 1 symbolic LOAD_IDX64 after CSE:\n{}", vm::disassemble(&opt));

    // Execute VM (unopt & opt) AND native ARM64 JIT!
    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for x in [-5, 0, 7] {
        let exp = vm::execute(&prog, "call_clamp", &[x]).unwrap();
        assert_eq!(vm::execute(&opt, "call_clamp", &[x]).unwrap(), exp);
        assert_eq!(jit.call("call_clamp", &[x]).unwrap(), exp);
    }
    for iters in [0, 2] {
        let exp = vm::execute(&prog, "hoist_ifconv", &[iters]).unwrap();
        assert_eq!(exp, iters * 512);
        assert_eq!(vm::execute(&opt, "hoist_ifconv", &[iters]).unwrap(), exp);
        assert_eq!(jit.call("hoist_ifconv", &[iters]).unwrap(), exp);
    }
    assert_eq!(vm::execute(&opt, "sym_cse", &[5]).unwrap(), 84);
    assert_eq!(jit.call("sym_cse", &[5]).unwrap(), 84);
}

#[test]
fn test_opt_m16_madd_msub_fusion_and_inline() {
    // 1. Leaf helper with `OP_MUL + OP_ADD` (MADD) and `OP_MUL + OP_SUB` (MSUB), plus live-temp negative case!
    let fma_helper = vec![
        encode_insn(OP_MUL, 3, 0, 1, 0), // r3 = a * b (dead after next ADD -> fuse to MADD!)
        encode_insn(OP_ADD, 4, 3, 2, 0), // r4 = a * b + c
        encode_insn(OP_MUL, 5, 0, 2, 0), // r5 = a * c (dead after next SUB -> fuse to MSUB!)
        encode_insn(OP_SUB, 6, 4, 5, 0), // r6 = r4 - a * c
        encode_insn(OP_RET, 6, 0, 0, 0),
    ];
    // 2. Caller that inlines `fma_helper` + preserves a live mul temp (must NOT fuse when prod is still used!)
    let caller = vec![
        encode_insn(OP_MOV, 3, 0, 0, 0),
        encode_insn(OP_MOV, 4, 1, 0, 0),
        encode_insn(OP_MOV, 5, 2, 0, 0),
        encode_insn(OP_CALL, 6, 3, 3, 0), // inline fma_helper(a, b, c)
        encode_insn(OP_MUL, 7, 0, 1, 0),  // r7 = a * b (LIVE after ADD!)
        encode_insn(OP_ADD, 8, 6, 7, 0),  // r8 = r6 + r7 (must NOT fuse because r7 is read below!)
        encode_insn(OP_ADD, 9, 8, 7, 0),  // r9 = r8 + r7
        encode_insn(OP_RET, 9, 0, 0, 0),
    ];
    // 3. FMADD helper inlined + copy-propagated on 4th operand (`imm`) + register-compacted!
    let fmadd_helper = vec![
        encode_insn(OP_MOV, 5, 2, 0, 0),   // copy of 3rd arg
        encode_insn(OP_FMADD, 6, 0, 1, 5), // r6 = fma(r0, r1, r5) -> copy-prop r5 -> r2!
        encode_insn(OP_RET, 6, 0, 0, 0),
    ];
    let fmadd_pc = (fma_helper.len() + caller.len()) as u32;
    let fmadd_caller = vec![
        encode_insn(OP_MOV, 10, 0, 0, 0),
        encode_insn(OP_MOV, 11, 1, 0, 0),
        encode_insn(OP_MOV, 12, 2, 0, 0),
        encode_insn(OP_CALL, 13, 10, 3, fmadd_pc as i32),
        encode_insn(OP_RET, 13, 0, 0, 0),
    ];

    let prog = make_prog(vec![
        ("fma_helper", 3, 8, fma_helper),
        ("caller", 3, 10, caller),
        ("fmadd_helper", 3, 8, fmadd_helper),
        ("fmadd_caller", 3, 16, fmadd_caller),
    ]);
    let opt = optimize_cpu_reference(&prog);

    let f0 = &opt.functions[0];
    let s0 = &opt.code[f0.pc as usize..(f0.pc + f0.code_len) as usize];
    assert!(
        s0.iter().any(|&w| (w & 0xFF) as u8 == OP_MADD),
        "expected OP_MADD fusion in fma_helper:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        s0.iter().any(|&w| (w & 0xFF) as u8 == OP_MSUB),
        "expected OP_MSUB fusion in fma_helper:\n{}",
        vm::disassemble(&opt)
    );

    let f3 = &opt.functions[3];
    let s3 = &opt.code[f3.pc as usize..(f3.pc + f3.code_len) as usize];
    assert!(
        !s3.iter().any(|&w| (w & 0xFF) as u8 == OP_CALL),
        "expected fmadd_helper to inline:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        s3.iter().any(|&w| (w & 0xFF) as u8 == OP_FMADD),
        "expected OP_FMADD preserved after inline + compaction:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for (a, b, c) in [(5, 7, 11), (-3, 13, 29), (100, -50, 7)] {
        for fname in ["fma_helper", "caller"] {
            let exp = vm::execute(&prog, fname, &[a, b, c]).unwrap();
            assert_eq!(vm::execute(&opt, fname, &[a, b, c]).unwrap(), exp, "opt VM mismatch on {fname}");
            assert_eq!(jit.call(fname, &[a, b, c]).unwrap(), exp, "JIT mismatch on {fname}");
        }
    }
    let eps = f64::EPSILON;
    let x = (1.0 + eps).to_bits() as i64;
    let z = (-(1.0 + 2.0 * eps)).to_bits() as i64;
    let exp_fma = vm::execute(&prog, "fmadd_caller", &[x, x, z]).unwrap();
    assert_eq!(vm::execute(&opt, "fmadd_caller", &[x, x, z]).unwrap(), exp_fma);
    assert_eq!(jit.call("fmadd_caller", &[x, x, z]).unwrap(), exp_fma);
}

#[test]
fn test_opt_m18_select_diamond_ifconv_and_byte_alloca_hoist() {
    // 1. 2-arm diamond `if a < b { a } else { b }` + 1-arm guarded MOV `if c != 0 { res = c }`
    let select_fn = vec![
        encode_insn(OP_LT, 3, 0, 1, 0),  // 0: r3 = a < b
        encode_insn(OP_JZ, 3, 0, 0, 3),  // 1: -> 4
        encode_insn(OP_MOV, 4, 0, 0, 0), // 2: res = a
        encode_insn(OP_JMP, 0, 0, 0, 2), // 3: -> 5
        encode_insn(OP_MOV, 4, 1, 0, 0), // 4: res = b
        encode_insn(OP_JZ, 2, 0, 0, 2),  // 5: if c == 0 -> 7
        encode_insn(OP_MOV, 4, 2, 0, 0), // 6: res = c
        encode_insn(OP_RET, 4, 0, 0, 0), // 7: ret res
    ];
    // 2. Byte-array ALLOCA inside loop overwritten by OP_STORE_IDX8 0..16 -> must hoist to pc=0!
    let byte_hoist = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),   // 0: acc = 0
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),   // 1: t = 0
        encode_insn(OP_LT, 3, 2, 0, 0),         // 2: t < n
        encode_insn(OP_JZ, 3, 0, 0, 13),        // 3: -> 16
        encode_insn(OP_ALLOCA, 4, 0, 0, 16),    // 4: ALLOCA 16B inside loop!
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),   // 5: i = 0
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 16),  // 6: 16
        encode_insn(OP_LOAD_IMM, 7, 0, 0, 3),   // 7: val = 3
        encode_insn(OP_LT, 8, 5, 6, 0),         // 8: i < 16
        encode_insn(OP_JZ, 8, 0, 0, 4),         // 9: -> 13
        encode_insn(OP_STORE_IDX8, 4, 5, 7, 0), // 10: buf[i] = 3
        encode_insn(OP_ADD_IMM, 5, 5, 0, 1),    // 11: i += 1
        encode_insn(OP_JMP, 0, 0, 0, -4),       // 12: -> 8
        encode_insn(OP_LOAD8, 9, 4, 0, 5),      // 13: v = buf[5]
        encode_insn(OP_ADD, 1, 1, 9, 0),        // 14: acc += v
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),    // 15: t += 1
        encode_insn(OP_JMP, 0, 0, 0, -14),      // 16: -> 2 (fix below)
        encode_insn(OP_RET, 1, 0, 0, 0),        // 17: ret acc
    ];
    let mut bh = byte_hoist;
    bh[3] = encode_insn(OP_JZ, 3, 0, 0, 14); // 3 + 14 = 17 (RET)
    bh[16] = encode_insn(OP_JMP, 0, 0, 0, -14); // 16 - 14 = 2

    let prog = make_prog(vec![("select_fn", 3, 5, select_fn), ("byte_hoist", 1, 10, bh)]);
    let opt = optimize_cpu_reference(&prog);

    let f0 = &opt.functions[0];
    let s0 = &opt.code[f0.pc as usize..(f0.pc + f0.code_len) as usize];
    let sel_cnt = s0.iter().filter(|&&w| matches!((w & 0xFF) as u8, OP_SELECT | OP_CMP_SELECT)).count();
    assert_eq!(sel_cnt, 2, "expected 2 selects (1 CMP_SELECT + 1 SELECT):\n{}", vm::disassemble(&opt));
    assert!(
        s0.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_SELECT),
        "expected OP_LT + OP_SELECT fused into OP_CMP_SELECT:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        !s0.iter().any(|&w| matches!((w & 0xFF) as u8, OP_JZ | OP_JNZ | OP_JMP | OP_CMP_JZ)),
        "expected zero branches left in select_fn:\n{}",
        vm::disassemble(&opt)
    );

    let f1 = &opt.functions[1];
    let s1 = &opt.code[f1.pc as usize..(f1.pc + f1.code_len) as usize];
    assert_eq!((s1[0] & 0xFF) as u8, OP_ALLOCA, "expected OP_STORE_IDX8 ALLOCA hoisted:\n{}", vm::disassemble(&opt));

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for (a, b, c) in [(3, 9, 0), (15, 4, 0), (15, 4, 77), (-8, -2, 0)] {
        let exp = vm::execute(&prog, "select_fn", &[a, b, c]).unwrap();
        assert_eq!(vm::execute(&opt, "select_fn", &[a, b, c]).unwrap(), exp);
        assert_eq!(jit.call("select_fn", &[a, b, c]).unwrap(), exp);
    }
    assert_eq!(vm::execute(&opt, "byte_hoist", &[5]).unwrap(), 15);
    assert_eq!(jit.call("byte_hoist", &[5]).unwrap(), 15);
}

#[test]
fn test_opt_m20_bit_intrinsics_const_fold_and_zero_hi() {
    // 1. Constant folding of CLZ/CTZ/BSWAP/POPCNT (64b & 32b)
    let cf = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0x0102_0304),
        encode_insn(OP_CLZ, 2, 1, 1, 0),    // clz32(0x01020304) = 7
        encode_insn(OP_CTZ, 3, 1, 1, 0),    // ctz32(0x01020304) = 2
        encode_insn(OP_POPCNT, 4, 1, 0, 0), // popcnt64(0x01020304) = 5
        encode_insn(OP_BSWAP, 5, 1, 1, 0),  // bswap32(0x01020304) = 0x04030201
        encode_insn(OP_ADD, 2, 2, 3, 0),
        encode_insn(OP_ADD, 2, 2, 4, 0),
        encode_insn(OP_ADD, 2, 2, 5, 0),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    // 2. Redundant OP_AND_MASK(..., 32) after OP_POPCNT/OP_BSWAP(32b) elided via zero_hi!
    let zh = vec![
        encode_insn(OP_POPCNT, 1, 0, 0, 0),
        encode_insn(OP_AND_MASK, 2, 1, 0, 32), // redundant!
        encode_insn(OP_BSWAP, 3, 0, 1, 0),
        encode_insn(OP_AND_MASK, 4, 3, 0, 32), // redundant!
        encode_insn(OP_ADD, 5, 2, 4, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    let prog = make_prog(vec![("cf_bits", 0, 6, cf), ("zh_bits", 1, 6, zh)]);
    let opt = optimize_cpu_reference(&prog);

    let f0 = &opt.functions[0];
    let s0 = &opt.code[f0.pc as usize..(f0.pc + f0.code_len) as usize];
    assert!(
        !s0.iter().any(|&w| matches!((w & 0xFF) as u8, OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT)),
        "expected all constant bit intrinsics folded:\n{}",
        vm::disassemble(&opt)
    );
    let f1 = &opt.functions[1];
    let s1 = &opt.code[f1.pc as usize..(f1.pc + f1.code_len) as usize];
    assert!(
        !s1.iter().any(|&w| (w & 0xFF) as u8 == OP_AND_MASK),
        "expected zero_hi to eliminate redundant AND_MASK 32:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    let exp0 = vm::execute(&prog, "cf_bits", &[]).unwrap();
    assert_eq!(exp0, 7 + 2 + 5 + 0x0403_0201);
    assert_eq!(vm::execute(&opt, "cf_bits", &[]).unwrap(), exp0);
    assert_eq!(jit.call("cf_bits", &[]).unwrap(), exp0);
    for &v in &[0i64, -1, 0x1234_5678_9ABC_DEF0u64 as i64] {
        let exp1 = vm::execute(&prog, "zh_bits", &[v]).unwrap();
        assert_eq!(vm::execute(&opt, "zh_bits", &[v]).unwrap(), exp1);
        assert_eq!(jit.call("zh_bits", &[v]).unwrap(), exp1);
    }
}

#[test]
fn test_opt_m21_cmp_select_fusion_and_const_fold() {
    // 1. Int CMP + SELECT -> OP_CMP_SELECT with immediate 42; 2. Float FCMP + SELECT -> float OP_CMP_SELECT; 3. Constant fold
    let int_fuse = vec![
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 42),
        encode_insn(OP_LT, 3, 0, 2, 0),
        encode_insn(OP_SELECT, 4, 0, 1, 3),
        encode_insn(OP_RET, 4, 0, 0, 0),
    ];
    let fp_fuse =
        vec![encode_insn(OP_FLT, 2, 0, 1, 0), encode_insn(OP_SELECT, 3, 0, 1, 2), encode_insn(OP_RET, 3, 0, 0, 0)];
    let cf_cs = vec![
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 10),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 20),
        encode_insn(OP_CMP_SELECT, 4, 0, 1, 2 | (3 << 8) | ((CMP_COND_LT as i32) << 16)),
        encode_insn(OP_RET, 4, 0, 0, 0),
    ];
    let prog = make_prog(vec![("int_fuse", 2, 5, int_fuse), ("fp_fuse", 2, 4, fp_fuse), ("cf_cs", 2, 5, cf_cs)]);
    let opt = optimize_cpu_reference(&prog);

    for (fid, name) in [(0, "int_fuse"), (1, "fp_fuse")] {
        let f = &opt.functions[fid];
        let sl = &opt.code[f.pc as usize..(f.pc + f.code_len) as usize];
        assert!(
            sl.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_SELECT),
            "expected OP_CMP_SELECT in {}:\n{}",
            name,
            vm::disassemble(&opt)
        );
        assert!(
            !sl.iter().any(|&w| (w & 0xFF) as u8 == OP_SELECT),
            "expected OP_SELECT eliminated in {}:\n{}",
            name,
            vm::disassemble(&opt)
        );
    }
    let f2 = &opt.functions[2];
    let s2 = &opt.code[f2.pc as usize..(f2.pc + f2.code_len) as usize];
    assert!(
        !s2.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_SELECT),
        "expected constant OP_CMP_SELECT folded in cf_cs:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &(a, b) in &[(10i64, 99), (42, 99), (100, 99), (-5, 7)] {
        assert_eq!(jit.call("int_fuse", &[a, b]).unwrap(), vm::execute(&prog, "int_fuse", &[a, b]).unwrap());
        assert_eq!(jit.call("cf_cs", &[a, b]).unwrap(), a);
    }
    for &(x, y) in &[(1.5f64, 2.5f64), (3.5, 2.5), (f64::NAN, 1.0)] {
        let args = [x.to_bits() as i64, y.to_bits() as i64];
        assert_eq!(jit.call("fp_fuse", &args).unwrap() as u64, vm::execute(&prog, "fp_fuse", &args).unwrap() as u64);
    }
}

#[test]
fn test_opt_m22_tail_return_cmp_select_ifconv() {
    // Tail-return if/else diamond:
    //   r2 = GT(r0, r1); JZ r2 -> 3; RET r0; RET r1
    // Must collapse to 2 MIR insns: OP_CMP_SELECT + OP_RET (zero branches!) for both int and f64.
    let max_i = vec![
        encode_insn(OP_GT, 2, 0, 1, 0),
        encode_insn(OP_JZ, 2, 0, 0, 2),
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    let min_f = vec![
        encode_insn(OP_FLT, 2, 0, 1, 0),
        encode_insn(OP_JZ, 2, 0, 0, 2),
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    let prog = make_prog(vec![("max_i", 2, 3, max_i), ("min_f", 2, 3, min_f)]);
    let opt = optimize_cpu_reference(&prog);

    for (fid, name) in [(0, "max_i"), (1, "min_f")] {
        let f = &opt.functions[fid];
        let sl = &opt.code[f.pc as usize..(f.pc + f.code_len) as usize];
        assert_eq!(
            sl.len(),
            2,
            "expected 2-insn branchless OP_CMP_SELECT; OP_RET in {}:\n{}",
            name,
            vm::disassemble(&opt)
        );
        assert_eq!((sl[0] & 0xFF) as u8, OP_CMP_SELECT);
        assert_eq!((sl[1] & 0xFF) as u8, OP_RET);
    }

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &(a, b) in &[(10i64, 20), (20, 10), (-5, -5), (i64::MIN, i64::MAX)] {
        let exp = vm::execute(&prog, "max_i", &[a, b]).unwrap();
        assert_eq!(vm::execute(&opt, "max_i", &[a, b]).unwrap(), exp);
        assert_eq!(jit.call("max_i", &[a, b]).unwrap(), exp);
    }
    for &(x, y) in &[(1.5f64, 2.5f64), (3.5, 2.5), (-0.0, 0.0), (f64::NAN, 1.0), (1.0, f64::NAN)] {
        let args = [x.to_bits() as i64, y.to_bits() as i64];
        let exp = vm::execute(&prog, "min_f", &args).unwrap() as u64;
        assert_eq!(vm::execute(&opt, "min_f", &args).unwrap() as u64, exp);
        assert_eq!(jit.call("min_f", &args).unwrap() as u64, exp);
    }
}

#[test]
fn test_opt_m24_slice_header_promo_and_loop_backedge_inversion() {
    // 1. Fat-pointer slice-header promotion: repeated LOAD64 [r0+8] & [r0+0] across block 0 & loop
    //    must collapse to just 2 LOAD64 instructions total!
    let slice_sum = vec![
        // Block 0: read a[0] (reuses temp r3 for len, r4 for ptr, then redefines r3=acc, r4=i)
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_LOAD64, 3, 0, 0, 8),
        encode_insn(OP_BOUNDS_CHK, 2, 3, 0, 0),
        encode_insn(OP_LOAD64, 4, 0, 0, 0),
        encode_insn(OP_LOAD_IDX64, 5, 4, 2, 0), // acc = a[0]
        encode_insn(OP_MOV, 3, 5, 0, 0),        // redef r3 in block 0
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 1),   // redef r4 = 1 in block 0
        // Loop header (pc 7): while i < n
        encode_insn(OP_CMP_JZ, 4, 1, CMP_COND_LT, 8), // -> 15
        encode_insn(OP_LOAD64, 6, 0, 0, 8),
        encode_insn(OP_BOUNDS_CHK, 4, 6, 0, 0),
        encode_insn(OP_LOAD64, 7, 0, 0, 0),
        encode_insn(OP_LOAD_IDX64, 8, 7, 4, 0),
        encode_insn(OP_ADD, 3, 3, 8, 0),
        encode_insn(OP_ADD_IMM, 4, 4, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -7), // -> 7
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];
    // Caller that stack-allocates `[10, 20, 30, 40]` + 16-byte slice header and calls slice_sum.
    let slice_caller = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 32), // data
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 10),
        encode_insn(OP_STORE64, 1, 2, 0, 0),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 20),
        encode_insn(OP_STORE64, 1, 2, 0, 8),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 30),
        encode_insn(OP_STORE64, 1, 2, 0, 16),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 40),
        encode_insn(OP_STORE64, 1, 2, 0, 24),
        encode_insn(OP_ALLOCA, 3, 0, 0, 16), // fat header
        encode_insn(OP_STORE64, 3, 1, 0, 0),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 4),
        encode_insn(OP_STORE64, 3, 4, 0, 8),
        encode_insn(OP_MOV, 5, 3, 0, 0),
        encode_insn(OP_MOV, 6, 0, 0, 0),
        encode_insn(OP_CALL, 7, 5, 2, 0), // calls slice_sum at pc 0
        encode_insn(OP_RET, 7, 0, 0, 0),
    ];
    // 2. NaN-exact floating-point loop for loop-backedge inversion (`while x < limit { x += 1.0; cnt += 1; }`).
    let fp_loop = vec![
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0), // cnt = 0
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 1),
        encode_insn(OP_I64_TO_F64, 3, 3, 0, 0),                        // 1.0
        encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LT | CMP_FLAG_FLOAT, 4), // -> 7
        encode_insn(OP_FADD, 0, 0, 3, 0),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -3), // -> 3
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    let prog = make_prog(vec![
        ("slice_sum", 2, 9, slice_sum),
        ("slice_caller", 1, 8, slice_caller),
        ("fp_loop", 2, 4, fp_loop),
    ]);
    let opt = optimize_cpu_reference(&prog);

    // Verify slice_sum promoted both [r0+0] and [r0+8] (2 header loads, possibly fused into 1 OP_LDP64!) AND inverted its backedge (0 JMPs!).
    let f_ss = opt.functions.iter().find(|f| f.name == "slice_sum").unwrap();
    let ss_code = &opt.code[f_ss.pc as usize..(f_ss.pc + f_ss.code_len) as usize];
    let hdr_ld64_cnt: usize = ss_code
        .iter()
        .map(|&w| {
            let op = (w & 0xFF) as u8;
            let b = ((w >> 16) & 0xFF) as u8;
            if b == 0 && op == OP_LOAD64 {
                1
            } else if b == 0 && op == OP_LDP64 {
                2
            } else {
                0
            }
        })
        .sum();
    assert_eq!(
        hdr_ld64_cnt,
        2,
        "expected slice_sum to promote [r0+0/8] leaving 2 header loads (LOAD64 or fused LDP64):\n{}",
        vm::disassemble(&opt)
    );
    let idx_ld64_cnt = ss_code.iter().filter(|&&w| (w & 0xFF) as u8 == OP_LOAD_IDX64).count();
    assert_eq!(
        idx_ld64_cnt,
        1,
        "expected constant index 0 LOAD_IDX64 to fold into LOAD64 leaving 1 loop LOAD_IDX64:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        !ss_code.iter().any(|&w| (w & 0xFF) as u8 == OP_JMP),
        "expected loop-backedge inversion to eliminate OP_JMP in slice_sum:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        ss_code.iter().any(|&w| (w & 0xFF) as u8 == OP_CMP_JZ && ((w >> 32) as i32) < 0),
        "expected negative-offset OP_CMP_JZ backedge in slice_sum:\n{}",
        vm::disassemble(&opt)
    );

    // Verify fp_loop inverted its backedge with CMP_FLAG_FLOAT | CMP_FLAG_JNZ.
    let f_fp = opt.functions.iter().find(|f| f.name == "fp_loop").unwrap();
    let fp_code = &opt.code[f_fp.pc as usize..(f_fp.pc + f_fp.code_len) as usize];
    assert!(
        !fp_code.iter().any(|&w| (w & 0xFF) as u8 == OP_JMP),
        "expected loop-backedge inversion to eliminate OP_JMP in fp_loop:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &n in &[1i64, 2, 3, 4] {
        let exp = vm::execute(&prog, "slice_caller", &[n]).unwrap();
        assert_eq!(vm::execute(&opt, "slice_caller", &[n]).unwrap(), exp);
        assert_eq!(jit.call("slice_caller", &[n]).unwrap(), exp);
    }
    for &(x, lim) in &[(0.0f64, 5.0), (5.0, 5.0), (1.5, 4.0), (f64::NAN, 5.0), (0.0, f64::NAN)] {
        let args = [x.to_bits() as i64, lim.to_bits() as i64];
        let exp = vm::execute(&prog, "fp_loop", &args).unwrap();
        assert_eq!(vm::execute(&opt, "fp_loop", &args).unwrap(), exp);
        assert_eq!(jit.call("fp_loop", &args).unwrap(), exp);
    }
}
