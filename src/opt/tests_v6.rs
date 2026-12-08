//! Milestone 27 (Optimizer v6) unit tests: magic const div/mod, TBZ fusion, dominator-safe
//! forward dataflow & redundant LOAD_IMM elim, entry-block + transitive + guarded do-while BCE,
//! and constant-index memory folding.

use super::tests::make_prog;
use super::*;
use crate::arm64::Arm64Backend;
use crate::vm;

fn fn_code<'a>(prog: &'a CompiledProgram, name: &str) -> &'a [u64] {
    let f = prog.functions.iter().find(|f| f.name == name).unwrap();
    &prog.code[f.pc as usize..(f.pc + f.code_len) as usize]
}

fn has_op(code: &[u64], op: u8) -> bool {
    code.iter().any(|&w| (w & 0xFF) as u8 == op)
}

fn count_op(code: &[u64], op: u8) -> usize {
    code.iter().filter(|&&w| (w & 0xFF) as u8 == op).count()
}

#[test]
fn test_opt_m27_magic_const_div_mod_and_pow2_strength_reduction() {
    // 1. Non-negative 31-bit value divided and modulo by 10000 -> OP_UDIV_IMM & OP_UMOD_IMM.
    let div_mod_10k = vec![
        encode_insn(OP_AND_MASK, 1, 0, 0, 31),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 10000),
        encode_insn(OP_DIV, 3, 1, 2, 0),
        encode_insn(OP_MOD, 4, 1, 2, 0),
        encode_insn(OP_ADD, 5, 3, 4, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    // 2. Non-negative signed pow2 div/mod -> OP_LSHR_IMM / OP_AND_MASK, and mod 1 -> 0.
    let signed_pow2 = vec![
        encode_insn(OP_AND_MASK, 1, 0, 0, 16),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 16),
        encode_insn(OP_DIV, 3, 1, 2, 0),
        encode_insn(OP_MOD, 4, 1, 2, 0),
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 1),
        encode_insn(OP_MOD, 6, 1, 5, 0),
        encode_insn(OP_ADD, 3, 3, 4, 0),
        encode_insn(OP_ADD, 3, 3, 6, 0),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];
    // 3. Safety negative test: full-64-bit unsigned r0 / 10 (unknown zero_hi) MUST stay OP_UDIV!
    let full_u64_div =
        vec![encode_insn(OP_LOAD_IMM, 1, 0, 0, 10), encode_insn(OP_UDIV, 2, 0, 1, 0), encode_insn(OP_RET, 2, 0, 0, 0)];
    let prog = make_prog(vec![
        ("div_mod_10k", 1, 6, div_mod_10k),
        ("signed_pow2", 1, 7, signed_pow2),
        ("full_u64_div", 1, 3, full_u64_div),
    ]);
    let opt = optimize_cpu_reference(&prog);

    let dm = fn_code(&opt, "div_mod_10k");
    assert!(has_op(dm, OP_UDIV_IMM), "expected OP_UDIV_IMM:\n{}", vm::disassemble(&opt));
    assert!(has_op(dm, OP_UMOD_IMM), "expected OP_UMOD_IMM:\n{}", vm::disassemble(&opt));
    assert!(!has_op(dm, OP_DIV) && !has_op(dm, OP_MOD), "expected 0 DIV/MOD:\n{}", vm::disassemble(&opt));

    let p2 = fn_code(&opt, "signed_pow2");
    assert!(has_op(p2, OP_LSHR_IMM), "expected OP_LSHR_IMM:\n{}", vm::disassemble(&opt));
    assert!(!has_op(p2, OP_DIV) && !has_op(p2, OP_MOD), "expected 0 DIV/MOD:\n{}", vm::disassemble(&opt));

    let u64d = fn_code(&opt, "full_u64_div");
    assert!(
        has_op(u64d, OP_UDIV) && !has_op(u64d, OP_UDIV_IMM),
        "unknown-range u64 UDIV must NOT use 63-bit magic UDIV_IMM:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &x in &[0i64, 1, 9999, 10000, 123456789, 0x7FFF_FFFF, -1, i64::MIN] {
        for name in &["div_mod_10k", "signed_pow2", "full_u64_div"] {
            let exp = vm::execute(&prog, name, &[x]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[x]).unwrap(), exp, "{name}({x}) vm");
            assert_eq!(jit.call(name, &[x]).unwrap(), exp, "{name}({x}) jit");
        }
    }
}

#[test]
fn test_opt_m27_tbz_fusion_and_branchless_counter_preservation() {
    // 1. Multi-insn bit-test branch (`if (x & (1 << 5)) != 0 { acc = acc * 3 + 7; }`) -> OP_TBZ!
    let bit5_branch = vec![
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 32), // 1 << 5
        encode_insn(OP_BIT_AND, 3, 0, 2, 0),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 0),
        encode_insn(OP_NE, 5, 3, 4, 0),
        encode_insn(OP_JZ, 5, 0, 0, 4), // -> 8
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 3),
        encode_insn(OP_MUL, 1, 1, 6, 0),
        encode_insn(OP_ADD_IMM, 1, 1, 0, 7),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    // 2. Low-bit branchless counter (`if (x & 1) != 0 { cnt += 1; }`) MUST stay branchless (0 OP_TBZ)!
    let bit0_counter = vec![
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 1),
        encode_insn(OP_BIT_AND, 3, 0, 2, 0),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 0),
        encode_insn(OP_NE, 5, 3, 4, 0),
        encode_insn(OP_JZ, 5, 0, 0, 2), // -> 6
        encode_insn(OP_ADD_IMM, 1, 1, 0, 1),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    let prog = make_prog(vec![("bit5_branch", 2, 7, bit5_branch), ("bit0_counter", 2, 6, bit0_counter)]);
    let opt = optimize_cpu_reference(&prog);

    let b5 = fn_code(&opt, "bit5_branch");
    assert!(has_op(b5, OP_TBZ), "expected OP_TBZ in bit5_branch:\n{}", vm::disassemble(&opt));
    assert!(!has_op(b5, OP_BIT_AND), "expected OP_BIT_AND fused away:\n{}", vm::disassemble(&opt));

    let b0 = fn_code(&opt, "bit0_counter");
    assert!(!has_op(b0, OP_TBZ), "branchless counter must NOT regress into OP_TBZ:\n{}", vm::disassemble(&opt));
    assert!(!has_op(b0, OP_JZ) && !has_op(b0, OP_CMP_JZ), "expected branchless counter:\n{}", vm::disassemble(&opt));

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &(x, y) in &[(0i64, 10), (1, 10), (31, 10), (32, 10), (33, -5), (-1, 42)] {
        for name in &["bit5_branch", "bit0_counter"] {
            let exp = vm::execute(&prog, name, &[x, y]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[x, y]).unwrap(), exp, "{name}({x},{y}) vm");
            assert_eq!(jit.call(name, &[x, y]).unwrap(), exp, "{name}({x},{y}) jit");
        }
    }
}

#[test]
fn test_opt_m27_dominator_forward_cse_and_redundant_load_imm() {
    // Load [r0+0] before a CMP_JZ early exit; fallthrough loads [r0+0] again -> CSE'd across CMP_JZ!
    // Also emits a redundant LOAD_IMM r4, 42 when r4 already holds 42.
    let dom_cse = vec![
        encode_insn(OP_LOAD64, 2, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 42),
        encode_insn(OP_CMP_JZ, 1, 4, CMP_COND_LT, 3), // if !(r1 < 42) -> 5
        encode_insn(OP_ADD, 5, 2, 4, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
        // Fallthrough target is pc=5 (NOT a fallthrough, it's a jump target); test true fallthrough:
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    let true_fallthrough_cse = vec![
        encode_insn(OP_LOAD64, 2, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 42),
        encode_insn(OP_CMP_JZ, 1, 4, CMP_COND_LT, 5), // if !(r1 < 42) -> 7
        // True fallthrough (NOT a target): [r0+0] and r4==42 are STILL dominated!
        encode_insn(OP_LOAD64, 3, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 42), // redundant LOAD_IMM!
        encode_insn(OP_ADD, 5, 2, 3, 0),
        encode_insn(OP_ADD, 5, 5, 4, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    let caller = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 16),
        encode_insn(OP_STORE64, 2, 0, 0, 0),
        encode_insn(OP_MOV, 3, 2, 0, 0),
        encode_insn(OP_MOV, 4, 1, 0, 0),
        encode_insn(OP_CALL, 5, 3, 2, 0), // calls dom_cse or true_fallthrough_cse
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    let prog = make_prog(vec![
        ("true_fallthrough_cse", 2, 6, true_fallthrough_cse),
        ("dom_cse", 2, 6, dom_cse),
        ("caller", 2, 6, caller),
    ]);
    let opt = optimize_cpu_reference(&prog);

    let f = fn_code(&opt, "true_fallthrough_cse");
    assert_eq!(
        count_op(f, OP_LOAD64),
        1,
        "expected second LOAD64 [r0+0] across CMP_JZ fallthrough to be CSE'd:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(
        count_op(f, OP_LOAD_IMM),
        1,
        "expected redundant LOAD_IMM r4, 42 to be eliminated:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &(v, cond) in &[(10i64, 5), (10, 42), (10, 100), (-7, 0)] {
        let exp = vm::execute(&prog, "caller", &[v, cond]).unwrap();
        assert_eq!(vm::execute(&opt, "caller", &[v, cond]).unwrap(), exp);
        assert_eq!(jit.call("caller", &[v, cond]).unwrap(), exp);
    }
}

#[test]
fn test_opt_m27_entry_transitive_bce_and_non_dominating_safety() {
    // 1. Entry block proves `hi <u len`; loop `while j < hi { BOUNDS_CHK j <u len; ... }`
    //    must eliminate the loop BOUNDS_CHK transitively (leaving only the 1 entry BOUNDS_CHK)!
    let transitive_bce = vec![
        encode_insn(OP_LOAD64, 3, 0, 0, 0),                               // ptr
        encode_insn(OP_LOAD64, 4, 0, 0, 8),                               // len
        encode_insn(OP_BOUNDS_CHK, 1, 4, 0, 0),                           // hi <u len (entry block!)
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),                             // j = 0
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),                             // acc = 0
        encode_insn(OP_CMP_JZ, 2, 1, CMP_COND_LT | CMP_FLAG_UNSIGNED, 6), // while j <u hi -> 11
        encode_insn(OP_BOUNDS_CHK, 2, 4, 0, 0),                           // j <u len (MUST be eliminated!)
        encode_insn(OP_LOAD_IDX64, 6, 3, 2, 0),
        encode_insn(OP_ADD, 5, 5, 6, 0),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -5), // -> 5
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    // 2. Negative safety test: BOUNDS_CHK inside conditional branch MUST NOT eliminate a later check!
    let cond_bce_unsafe = vec![
        encode_insn(OP_JZ, 0, 0, 0, 2),         // if cond == 0 -> pc 2
        encode_insn(OP_BOUNDS_CHK, 1, 2, 0, 0), // conditional check ONLY when cond != 0
        encode_insn(OP_BOUNDS_CHK, 1, 2, 0, 0), // unconditional check MUST survive!
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    let caller = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 32),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 5),
        encode_insn(OP_STORE64, 2, 3, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 10),
        encode_insn(OP_STORE64, 2, 3, 0, 8),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 15),
        encode_insn(OP_STORE64, 2, 3, 0, 16),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 20),
        encode_insn(OP_STORE64, 2, 3, 0, 24),
        encode_insn(OP_ALLOCA, 4, 0, 0, 16),
        encode_insn(OP_STORE64, 4, 2, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 4),
        encode_insn(OP_STORE64, 4, 3, 0, 8),
        encode_insn(OP_MOV, 5, 4, 0, 0),
        encode_insn(OP_MOV, 6, 0, 0, 0),
        encode_insn(OP_CALL, 7, 5, 2, 0), // calls transitive_bce at pc 0
        encode_insn(OP_RET, 7, 0, 0, 0),
    ];
    let prog = make_prog(vec![
        ("transitive_bce", 2, 7, transitive_bce),
        ("cond_bce_unsafe", 3, 3, cond_bce_unsafe),
        ("caller", 1, 8, caller),
    ]);
    let opt = optimize_cpu_reference(&prog);

    let tb = fn_code(&opt, "transitive_bce");
    assert_eq!(
        count_op(tb, OP_BOUNDS_CHK),
        1,
        "expected transitive BCE to eliminate loop BOUNDS_CHK leaving only 1 entry check:\n{}",
        vm::disassemble(&opt)
    );
    let cu = fn_code(&opt, "cond_bce_unsafe");
    assert_eq!(
        count_op(cu, OP_BOUNDS_CHK),
        2,
        "conditional BOUNDS_CHK must NOT be promoted to entry_chk:\n{}",
        vm::disassemble(&opt)
    );
    // Verify cond=0, idx=5, len=4 STILL traps in VM!
    assert!(vm::execute(&opt, "cond_bce_unsafe", &[0, 5, 4]).is_err());
    assert_eq!(vm::execute(&opt, "cond_bce_unsafe", &[0, 2, 4]).unwrap(), 2);

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &hi in &[0i64, 1, 2, 3] {
        let exp = vm::execute(&prog, "caller", &[hi]).unwrap();
        assert_eq!(vm::execute(&opt, "caller", &[hi]).unwrap(), exp);
        assert_eq!(jit.call("caller", &[hi]).unwrap(), exp);
    }
}

#[test]
fn test_opt_m27_const_index_mem_folding() {
    // 1. Constant-index STORE_IDX64 + LOAD_IDX64 -> folds to STORE64/LOAD64 -> store-to-load forwards!
    let idx64_fold = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 64),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 3),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 11),
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 22),
        encode_insn(OP_STORE_IDX64, 1, 2, 4, 0),
        encode_insn(OP_STORE_IDX64, 1, 3, 5, 0),
        encode_insn(OP_LOAD_IDX64, 6, 1, 2, 0),
        encode_insn(OP_LOAD_IDX64, 7, 1, 3, 0),
        encode_insn(OP_ADD, 8, 6, 7, 0),
        encode_insn(OP_ADD, 8, 8, 0, 0),
        encode_insn(OP_RET, 8, 0, 0, 0),
    ];
    // 2. Constant-index STORE_IDX8 + LOAD_IDX8 -> folds to STORE8/LOAD8!
    let idx8_fold = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 16),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 5),
        encode_insn(OP_STORE_IDX8, 1, 2, 0, 0),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 9),
        encode_insn(OP_STORE_IDX8, 1, 3, 4, 0),
        encode_insn(OP_LOAD_IDX8, 5, 1, 2, 0),
        encode_insn(OP_LOAD_IDX8, 6, 1, 3, 0),
        encode_insn(OP_ADD, 7, 5, 6, 0),
        encode_insn(OP_RET, 7, 0, 0, 0),
    ];
    let prog = make_prog(vec![("idx64_fold", 1, 9, idx64_fold), ("idx8_fold", 1, 8, idx8_fold)]);
    let opt = optimize_cpu_reference(&prog);

    let f64 = fn_code(&opt, "idx64_fold");
    assert!(
        !has_op(f64, OP_LOAD_IDX64) && !has_op(f64, OP_STORE_IDX64),
        "expected constant-index IDX64 ops to fold into LOAD64/STORE64:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        count_op(f64, OP_LOAD64) <= 1,
        "expected folded LOAD64s to forward/SROA (leaving at most 1 LOAD64):\n{}",
        vm::disassemble(&opt)
    );
    let f8 = fn_code(&opt, "idx8_fold");
    assert!(
        !has_op(f8, OP_LOAD_IDX8) && !has_op(f8, OP_STORE_IDX8),
        "expected constant-index IDX8 ops to fold into LOAD8/STORE8:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &x in &[0i64, 7, 200, 255] {
        for name in &["idx64_fold", "idx8_fold"] {
            let exp = vm::execute(&prog, name, &[x]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[x]).unwrap(), exp, "{name}({x}) vm");
            assert_eq!(jit.call(name, &[x]).unwrap(), exp, "{name}({x}) jit");
        }
    }
}

fn optimize_gpu_if_avail(prog: &CompiledProgram) -> Option<CompiledProgram> {
    let mut ctx = MetalContext::new(&[("scan.metal", scan::SHADER_SCAN)], scan::SCAN_KERNELS).ok()?;
    ctx.add_library("opt", &[("opt.metal", OPT_SHADER_SRC)], OPT_KERNELS).ok()?;
    Some(optimize_on_ctx(&ctx, prog).unwrap().0)
}

#[test]
fn test_opt_m29_redundant_and_mask_and_clobbered_cse() {
    // 1. Multi-hop redundant AND_MASK #32 (`BIT_NOT -> AND_MASK #32 -> BIT_AND -> BIT_XOR -> ADD -> AND_MASK #32`)
    //    collapses to a single final AND_MASK #32!
    let mask_chain = vec![
        encode_insn(OP_BIT_NOT, 3, 0, 0, 0),
        encode_insn(OP_AND_MASK, 3, 3, 0, 32),
        encode_insn(OP_BIT_AND, 3, 3, 1, 0),
        encode_insn(OP_BIT_XOR, 4, 2, 3, 0),
        encode_insn(OP_ADD, 5, 0, 4, 0),
        encode_insn(OP_AND_MASK, 5, 5, 0, 32),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    // 2. Negative test: AND_MASK #32 followed by LSHR_IMM #1 MUST be preserved (upper bits shift into low bits!).
    let mask_keep = vec![
        encode_insn(OP_BIT_NOT, 2, 0, 0, 0),
        encode_insn(OP_AND_MASK, 2, 2, 0, 32),
        encode_insn(OP_LSHR_IMM, 3, 2, 0, 1),
        encode_insn(OP_AND_MASK, 3, 3, 0, 32),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];
    // 3. Clobbered-temp `ADD_IMM r2, r0, -1; LOAD_IDX64 r3, [r1 + r2*8]` repeated CSE eliminates duplicate load!
    let clob_cse = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 64),
        encode_insn(OP_STORE64, 1, 0, 0, 16),
        encode_insn(OP_ADD_IMM, 2, 0, 0, -1),
        encode_insn(OP_LOAD_IDX64, 3, 1, 2, 0),
        encode_insn(OP_ADD_IMM, 2, 0, 0, -1),
        encode_insn(OP_LOAD_IDX64, 4, 1, 2, 0),
        encode_insn(OP_ADD, 5, 3, 4, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    let prog =
        make_prog(vec![("mask_chain", 3, 6, mask_chain), ("mask_keep", 1, 4, mask_keep), ("clob_cse", 1, 6, clob_cse)]);
    let opt = optimize_cpu_reference(&prog);
    if let Some(gpu_opt) = optimize_gpu_if_avail(&prog) {
        assert_eq!(opt.code, gpu_opt.code, "GPU vs CPU parity failed on M29 mask/CSE test");
    }
    assert_eq!(
        count_op(fn_code(&opt, "mask_chain"), OP_AND_MASK),
        0,
        "expected intermediate AND_MASK #32 eliminated and final ADD+AND_MASK #32 fused into 32-bit ADD:\n{}",
        vm::disassemble(&opt)
    );
    assert!(
        fn_code(&opt, "mask_chain").iter().any(|&w| (w & 0xFF) as u8 == OP_ADD && ((w >> 32) as u32 as i32) == 1),
        "expected fused 32-bit OP_ADD in mask_chain:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(
        count_op(fn_code(&opt, "mask_keep"), OP_AND_MASK),
        1, // Wait: second AND_MASK #32 after LSHR_IMM #1 of 32-bit value is redundant (zero_hi=31<=32), first MUST stay!
        "expected first AND_MASK #32 preserved before LSHR_IMM #1:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(
        count_op(fn_code(&opt, "clob_cse"), OP_LOAD_IDX64),
        1,
        "expected duplicate clobbered-temp LOAD_IDX64 CSE'd:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &(a, b, c) in &[(0x1_0000_0005i64, 0x2_0000_00FF, 0x3_0000_0F0F), (-1, 0x12345678, -99)] {
        let e1 = vm::execute(&prog, "mask_chain", &[a, b, c]).unwrap();
        assert_eq!(vm::execute(&opt, "mask_chain", &[a, b, c]).unwrap(), e1);
        assert_eq!(jit.call("mask_chain", &[a, b, c]).unwrap(), e1);
        let e2 = vm::execute(&prog, "mask_keep", &[a]).unwrap();
        assert_eq!(vm::execute(&opt, "mask_keep", &[a]).unwrap(), e2);
        assert_eq!(jit.call("mask_keep", &[a]).unwrap(), e2);
    }
    for &i in &[3i64, 4] {
        let e3 = vm::execute(&prog, "clob_cse", &[i]).unwrap();
        assert_eq!(vm::execute(&opt, "clob_cse", &[i]).unwrap(), e3);
        assert_eq!(jit.call("clob_cse", &[i]).unwrap(), e3);
    }
}

#[test]
fn test_opt_m29_straight_line_alloca_hoist_and_escape_safety() {
    // 1. Loop-inside 16-byte ALLOCA overwritten by 2 straight-line STORE64s + copied to r5 + r4 redefined -> HOISTED!
    let hoist_ok = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 16),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0), // i = 0
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 0), // acc = 0
        encode_insn(OP_CMP_JZ, 2, 0, CMP_COND_LT, 12),
        encode_insn(OP_ALLOCA, 4, 0, 0, 16), // loop-inside temp ALLOCA (redefined below!)
        encode_insn(OP_STORE64, 4, 2, 0, 0),
        encode_insn(OP_STORE64, 4, 0, 0, 8),
        encode_insn(OP_MOV, 5, 4, 0, 0),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 1),
        encode_insn(OP_LOAD64, 6, 5, 0, 0),
        encode_insn(OP_LOAD64, 5, 5, 0, 8), // redefines r5!
        encode_insn(OP_ADD, 3, 3, 6, 0),
        encode_insn(OP_ADD, 3, 3, 5, 0),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -11),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];
    // 2. Negative test: escaping ALLOCA stored to outer buffer MUST NOT be hoisted!
    let hoist_escape = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 64), // stores pointers per iteration
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_CMP_JZ, 2, 0, CMP_COND_LT, 7),
        encode_insn(OP_ALLOCA, 3, 0, 0, 16),
        encode_insn(OP_STORE64, 3, 2, 0, 0),
        encode_insn(OP_STORE64, 3, 0, 0, 8),
        encode_insn(OP_STORE_IDX64, 1, 2, 3, 0), // escapes `r3` to memory!
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -6),
        encode_insn(OP_LOAD64, 4, 1, 0, 0),
        encode_insn(OP_LOAD64, 5, 1, 0, 8),
        encode_insn(OP_LOAD64, 4, 4, 0, 0),
        encode_insn(OP_LOAD64, 5, 5, 0, 0),
        encode_insn(OP_ADD, 4, 4, 5, 0),
        encode_insn(OP_RET, 4, 0, 0, 0),
    ];
    let prog = make_prog(vec![("hoist_ok", 1, 7, hoist_ok), ("hoist_escape", 1, 6, hoist_escape)]);
    let opt = optimize_cpu_reference(&prog);
    if let Some(gpu_opt) = optimize_gpu_if_avail(&prog) {
        assert_eq!(opt.code, gpu_opt.code, "GPU vs CPU parity failed on M29 alloca hoist test");
    }
    let f_ok = fn_code(&opt, "hoist_ok");
    assert_eq!((f_ok[0] & 0xFF) as u8, OP_ALLOCA, "expected hoisted ALLOCA at pc=0:\n{}", vm::disassemble(&opt));
    assert_eq!(
        count_op(&f_ok[1..], OP_ALLOCA),
        0,
        "expected NO ALLOCA remaining inside loop (hoisted or SROA-eliminated):\n{}",
        vm::disassemble(&opt)
    );
    let f_esc = fn_code(&opt, "hoist_escape");
    assert_ne!(
        (f_esc[1] & 0xFF) as u8,
        OP_ALLOCA,
        "escaping ALLOCA must NOT be hoisted to entry:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &n in &[2i64, 4] {
        for name in &["hoist_ok", "hoist_escape"] {
            let exp = vm::execute(&prog, name, &[n]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[n]).unwrap(), exp, "{name}({n}) vm");
            assert_eq!(jit.call(name, &[n]).unwrap(), exp, "{name}({n}) jit");
        }
    }
}

#[test]
fn test_opt_m31_bic_add_shl_pair_fold_and_licm() {
    // 1. BIT_NOT + BIT_AND -> OP_BIT_BIC, MUL *17 -> OP_ADD_SHL, SHL_IMM + ADD/SUB -> OP_ADD_SHL.
    let alu_fuse = vec![
        encode_insn(OP_BIT_NOT, 3, 0, 0, 0),
        encode_insn(OP_BIT_AND, 4, 1, 3, 0), // -> BIT_BIC r4, r1, r0
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 17),
        encode_insn(OP_MUL, 5, 0, 5, 0), // -> ADD_SHL r5, r0 + (r0 << 4)
        encode_insn(OP_SHL_IMM, 6, 2, 0, 6),
        encode_insn(OP_ADD, 6, 5, 6, 0), // -> ADD_SHL r6, r5 + (r2 << 6)
        encode_insn(OP_SHL_IMM, 7, 1, 0, 3),
        encode_insn(OP_SUB, 7, 6, 7, 0), // -> ADD_SHL r7, r6 - (r1 << 3)
        encode_insn(OP_BIT_XOR, 0, 4, 7, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    // 2. LOAD_IMM + LOAD_HI32 + MOV pair folding -> zero OP_MOV.
    let pair_fold = vec![
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 16843009),
        encode_insn(OP_LOAD_HI32, 2, 0, 0, 16843009),
        encode_insn(OP_MOV, 1, 2, 0, 0),
        encode_insn(OP_ADD, 0, 0, 1, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    // 3. Inner-loop LICM Case 1 (0 extra regs, dead on exit) & Case 2 (redefined inside loop -> fresh HW reg).
    let licm_c1 = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0), // i = 0
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0), // acc = 0
        encode_insn(OP_CMP_JZ, 1, 0, CMP_COND_LT, 6),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 16843009),
        encode_insn(OP_MUL, 4, 1, 3, 0),
        encode_insn(OP_ADD, 2, 2, 4, 0),
        encode_insn(OP_ADD_IMM, 1, 1, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -5),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    let licm_c2 = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0), // i = 0
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 1), // state = 1
        encode_insn(OP_CMP_JZ, 1, 0, CMP_COND_LT, 7),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 1103515245),
        encode_insn(OP_MUL, 3, 2, 3, 0), // reads & redefines r3!
        encode_insn(OP_ADD_IMM, 2, 3, 0, 12345),
        encode_insn(OP_AND_MASK, 2, 2, 0, 31),
        encode_insn(OP_ADD_IMM, 1, 1, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -6),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];
    // 4. Negative LICM test: r3 is LIVE on loop exit (zero-iter returns initial 42, NOT 16843009!).
    let licm_live_exit = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 42),
        encode_insn(OP_CMP_JZ, 1, 0, CMP_COND_LT, 5),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 16843009),
        encode_insn(OP_ADD, 3, 3, 1, 0),
        encode_insn(OP_ADD_IMM, 1, 1, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -4),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];
    let prog = make_prog(vec![
        ("alu_fuse", 3, 8, alu_fuse),
        ("pair_fold", 1, 3, pair_fold),
        ("licm_c1", 1, 5, licm_c1),
        ("licm_c2", 1, 4, licm_c2),
        ("licm_live_exit", 1, 4, licm_live_exit),
    ]);
    let opt = optimize_cpu_reference(&prog);
    if let Some(gpu_opt) = optimize_gpu_if_avail(&prog) {
        assert_eq!(opt.code, gpu_opt.code, "GPU vs CPU parity failed on M31 opt tests");
    }
    let f_alu = fn_code(&opt, "alu_fuse");
    assert!(f_alu.iter().any(|&w| (w & 0xFF) as u8 == OP_BIT_BIC), "expected OP_BIT_BIC:\n{}", vm::disassemble(&opt));
    let add_shl_cnt = f_alu.iter().filter(|&&w| (w & 0xFF) as u8 == OP_ADD_SHL).count();
    assert_eq!(add_shl_cnt, 3, "expected 3 OP_ADD_SHL insns:\n{}", vm::disassemble(&opt));
    let f_pair = fn_code(&opt, "pair_fold");
    assert!(f_pair.iter().all(|&w| (w & 0xFF) as u8 != OP_MOV), "expected MOV folded away:\n{}", vm::disassemble(&opt));
    let f_c1 = fn_code(&opt, "licm_c1");
    let c1_hdr = f_c1.iter().position(|&w| (w & 0xFF) as u8 == OP_CMP_JZ).unwrap();
    let c1_ld =
        f_c1.iter().position(|&w| (w & 0xFF) as u8 == OP_LOAD_IMM && ((w >> 32) as u32 as i32) == 16843009).unwrap();
    assert!(c1_ld < c1_hdr, "expected Case-1 LICM before CMP_JZ:\n{}", vm::disassemble(&opt));
    let f_c2 = fn_code(&opt, "licm_c2");
    let c2_hdr = f_c2.iter().position(|&w| (w & 0xFF) as u8 == OP_CMP_JZ).unwrap();
    let c2_ld =
        f_c2.iter().position(|&w| (w & 0xFF) as u8 == OP_LOAD_IMM && ((w >> 32) as u32 as i32) == 1103515245).unwrap();
    assert!(c2_ld < c2_hdr, "expected Case-2 LICM before CMP_JZ:\n{}", vm::disassemble(&opt));

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &(a, b, c) in &[(7i64, 0xFF00, 13), (-5, 42, -9)] {
        let e = vm::execute(&prog, "alu_fuse", &[a, b, c]).unwrap();
        assert_eq!(vm::execute(&opt, "alu_fuse", &[a, b, c]).unwrap(), e);
        assert_eq!(jit.call("alu_fuse", &[a, b, c]).unwrap(), e);
    }
    for &n in &[0i64, 1, 10] {
        for name in &["pair_fold", "licm_c1", "licm_c2", "licm_live_exit"] {
            let e = vm::execute(&prog, name, &[n]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[n]).unwrap(), e, "{name}({n}) vm");
            assert_eq!(jit.call(name, &[n]).unwrap(), e, "{name}({n}) jit");
        }
    }
}

#[test]
fn test_opt_m33_alu32_ldp_stp_and_ret_coalesce() {
    // 1. 32-bit ALU + AND_MASK #32 fusion (same-dst, dead-temp, BIC, XOR) + live-temp negative case.
    let alu32_fuse = vec![
        encode_insn(OP_ADD, 3, 0, 1, 0),
        encode_insn(OP_AND_MASK, 3, 3, 0, 32), // -> ADD r3, r0, r1 (32b)
        encode_insn(OP_SUB, 4, 3, 2, 0),
        encode_insn(OP_AND_MASK, 5, 4, 0, 32), // r4 dead -> SUB r5, r3, r2 (32b)
        encode_insn(OP_BIT_NOT, 6, 1, 0, 0),
        encode_insn(OP_BIT_AND, 6, 5, 6, 0),
        encode_insn(OP_AND_MASK, 6, 6, 0, 32), // -> BIT_BIC r6, r5, r1 (32b)
        encode_insn(OP_RET, 6, 0, 0, 0),
    ];
    let alu32_live_neg = vec![
        encode_insn(OP_ADD, 2, 0, 1, 0),       // r2 stays 64-bit because read below!
        encode_insn(OP_AND_MASK, 3, 2, 0, 32), // MUST NOT fuse into ADD r3 (32b)!
        encode_insn(OP_ADD, 4, 2, 3, 0),
        encode_insn(OP_RET, 4, 0, 0, 0),
    ];
    // 2. Adjacent LOAD64/STORE64 -> LDP64/STP64 (forward + reverse + same-value STP) + aliasing/target safety!
    let ldp_stp_ok = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 48),
        encode_insn(OP_STORE64, 2, 0, 0, 0),
        encode_insn(OP_STORE64, 2, 1, 0, 8), // -> STP64 [r2 +0], r0, r1
        encode_insn(OP_STORE64, 2, 1, 0, 24),
        encode_insn(OP_STORE64, 2, 1, 0, 16), // reverse same-val -> STP64 [r2 +16], r1, r1
        encode_insn(OP_JMP, 0, 0, 0, 1),      // CFG leader barrier clears store-to-load forwarding
        encode_insn(OP_JZ, 0, 0, 0, 1),       // (keeps leader bit on next insn after JMP fold)
        encode_insn(OP_LOAD64, 3, 2, 0, 8),
        encode_insn(OP_LOAD64, 4, 2, 0, 0), // reverse -> LDP64 r4, r3, [r2 +0]
        encode_insn(OP_LOAD64, 5, 2, 0, 16),
        encode_insn(OP_LOAD64, 6, 2, 0, 24), // forward -> LDP64 r5, r6, [r2 +16]
        encode_insn(OP_ADD, 3, 3, 4, 0),
        encode_insn(OP_ADD, 5, 5, 6, 0),
        encode_insn(OP_ADD, 3, 3, 5, 0),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];
    let ldp_safety_neg = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 48),
        encode_insn(OP_STORE64, 2, 0, 0, 0),
        encode_insn(OP_STORE64, 2, 1, 0, 8),
        encode_insn(OP_JZ, 0, 0, 0, 1),
        encode_insn(OP_LOAD64, 3, 2, 0, 0),
        encode_insn(OP_LOAD64, 3, 2, 0, 8), // same dst r3 == r3 -> MUST NOT fuse!
        encode_insn(OP_JZ, 0, 0, 0, 2),
        encode_insn(OP_LOAD64, 4, 2, 0, 0),
        encode_insn(OP_LOAD64, 5, 2, 0, 8), // pc+1 is JZ target -> MUST NOT fuse!
        encode_insn(OP_ADD, 3, 3, 5, 0),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];
    // 3. SCRATCH_X0 tail-return destination coalescing (`ADD r1, r1, r2; RET r1` -> `ADD r2, r1, r2; RET r2`).
    let rec_callee = vec![
        encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LE | CMP_FLAG_IMM8, 2),
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_ADD_IMM, 2, 0, 0, -1),
        encode_insn(OP_CALL, 1, 2, 1, 0),
        encode_insn(OP_ADD_IMM, 2, 0, 0, -2),
        encode_insn(OP_CALL, 2, 2, 1, 0),
        encode_insn(OP_ADD, 1, 1, 2, 0),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    let prog = make_prog(vec![
        ("rec_callee", 1, 3, rec_callee),
        ("alu32_fuse", 3, 7, alu32_fuse),
        ("alu32_live_neg", 2, 5, alu32_live_neg),
        ("ldp_stp_ok", 2, 7, ldp_stp_ok),
        ("ldp_safety_neg", 2, 6, ldp_safety_neg),
    ]);
    let opt = optimize_cpu_reference(&prog);
    if let Some(gpu_opt) = optimize_gpu_if_avail(&prog) {
        assert_eq!(opt.code, gpu_opt.code, "GPU vs CPU parity failed on M33 opt tests");
    }
    assert_eq!(
        count_op(fn_code(&opt, "alu32_fuse"), OP_AND_MASK),
        0,
        "expected all 3 AND_MASK #32 fused:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(
        count_op(fn_code(&opt, "alu32_live_neg"), OP_AND_MASK),
        1,
        "expected live temp NOT fused:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(count_op(fn_code(&opt, "ldp_stp_ok"), OP_STP64), 2, "expected 2 STP64:\n{}", vm::disassemble(&opt));
    assert_eq!(count_op(fn_code(&opt, "ldp_stp_ok"), OP_LDP64), 2, "expected 2 LDP64:\n{}", vm::disassemble(&opt));
    assert_eq!(
        count_op(fn_code(&opt, "ldp_safety_neg"), OP_LDP64),
        0,
        "expected 0 unsafe LDP64:\n{}",
        vm::disassemble(&opt)
    );
    let f_rec = fn_code(&opt, "rec_callee");
    let last_ret = decode_insn(*f_rec.last().unwrap());
    assert_eq!(last_ret.0, OP_RET);
    assert_eq!(last_ret.1, 2, "expected tail RET coalesced into x0 scratch reg r2:\n{}", vm::disassemble(&opt));

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &(a, b, c) in &[(0x1_FFFF_FFFEi64, 7, 3), (-5, 0x8000_0005, 0xFFFF_FFFF)] {
        let e = vm::execute(&prog, "alu32_fuse", &[a, b, c]).unwrap();
        assert_eq!(vm::execute(&opt, "alu32_fuse", &[a, b, c]).unwrap(), e);
        assert_eq!(jit.call("alu32_fuse", &[a, b, c]).unwrap(), e);
    }
    for &(a, b) in &[(0x1_0000_0005i64, 0x2_0000_0003), (0, 9), (-3, 14)] {
        for name in &["alu32_live_neg", "ldp_stp_ok", "ldp_safety_neg"] {
            let e = vm::execute(&prog, name, &[a, b]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[a, b]).unwrap(), e, "{name}");
            assert_eq!(jit.call(name, &[a, b]).unwrap(), e, "{name}");
        }
    }
    for &n in &[0i64, 1, 2, 7, 10] {
        let e = vm::execute(&prog, "rec_callee", &[n]).unwrap();
        assert_eq!(vm::execute(&opt, "rec_callee", &[n]).unwrap(), e, "rec_callee({n})");
        assert_eq!(jit.call("rec_callee", &[n]).unwrap(), e, "rec_callee({n}) jit");
    }
}

#[test]
fn test_opt_m35_xor_shift_cinc_call_args_and_loop_cmp_imm() {
    // 1. Opt v10-A: SHA-256 s0 = rotr32(x,7) ^ rotr32(x,18) ^ (x >> 3) + 64-bit XOR_SHIFT + safety neg!
    let xor_shift_ok = vec![
        encode_insn(OP_AND_MASK, 1, 0, 0, 32),
        encode_insn(OP_ROR_IMM, 2, 1, 1, 7),
        encode_insn(OP_ROR_IMM, 3, 1, 1, 18),
        encode_insn(OP_BIT_XOR, 2, 2, 3, 0), // -> OP_XOR_SHIFT(32b, ROR #18)
        encode_insn(OP_LSHR_IMM, 3, 1, 0, 3),
        encode_insn(OP_BIT_XOR, 2, 2, 3, 0), // -> OP_XOR_SHIFT(64b, LSR #3)
        encode_insn(OP_SHL_IMM, 4, 0, 0, 5),
        encode_insn(OP_BIT_XOR, 5, 2, 4, 0), // -> OP_XOR_SHIFT(64b, LSL #5)
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];
    let xor_shift_hi64_neg = vec![
        // r0 has unknown upper 32 bits -> 32b ROR + 64b XOR MUST NOT become 32b XOR_SHIFT!
        encode_insn(OP_ROR_IMM, 2, 1, 1, 11),
        encode_insn(OP_BIT_XOR, 3, 0, 2, 0),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];
    // 2. Opt v10-B: OP_NOT + OP_ADD & OP_BOOL_NORM + OP_ADD -> OP_CINC!
    let cinc_ok = vec![
        encode_insn(OP_NOT, 3, 1, 0, 0),
        encode_insn(OP_ADD, 0, 0, 3, 0), // -> OP_CINC(imm=1)
        encode_insn(OP_BOOL_NORM, 4, 2, 0, 0),
        encode_insn(OP_ADD, 0, 0, 4, 0), // -> OP_CINC(imm=0)
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];
    // 3. Opt v10-C: Contiguous 3-arg call copy-run coalescing (+ safety test when arg reg is live after call!).
    let helper3 = vec![
        encode_insn(OP_ADD, 3, 0, 1, 0),
        encode_insn(OP_MUL, 3, 3, 2, 0),
        encode_insn(OP_ADD, 3, 3, 0, 0),
        encode_insn(OP_ADD, 3, 3, 1, 0),
        encode_insn(OP_ADD, 3, 3, 2, 0),
        encode_insn(OP_ADD_IMM, 3, 3, 0, 7),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];
    let call_coalesce_ok = vec![
        encode_insn(OP_MOV, 4, 0, 0, 0),
        encode_insn(OP_MOV, 5, 1, 0, 0),
        encode_insn(OP_MOV, 6, 2, 0, 0),
        encode_insn(OP_CALL, 3, 4, 3, 0), // helper3 at pc 0 -> coalesces to base=r0!
        encode_insn(OP_CALL, 4, 0, 3, 0), // second call prevents inlining
        encode_insn(OP_ADD, 3, 3, 4, 0),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];
    // 4. Opt v10-D: Preheader LOAD_IMM 256 & 64 fold into loop header & inverted backedge CMP_JZ!
    let loop_cmp_imm = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 256),
        encode_insn(OP_CMP_JZ, 2, 3, CMP_COND_LT, 4), // -> 7
        encode_insn(OP_ADD, 1, 1, 2, 0),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -3), // -> 3
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 64),
        encode_insn(OP_CMP_JZ, 0, 3, CMP_COND_LT, 4), // -> 12
        encode_insn(OP_ADD, 1, 1, 0, 0),
        encode_insn(OP_ADD_IMM, 0, 0, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -3), // -> 8
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];
    // Make helper3 > 32 insns? Better: give helper3 a self-call guard (r0 < 0 -> recurse) so it's not a leaf!
    let mut nonleaf_helper = vec![
        encode_insn(OP_CMP_JZ, 0, 0, CMP_COND_LT | CMP_FLAG_IMM8, 3),
        encode_insn(OP_ADD_IMM, 0, 0, 0, 1),
        encode_insn(OP_CALL, 3, 0, 3, 0),
    ];
    nonleaf_helper.extend(helper3);
    let prog = make_prog(vec![
        ("helper3", 3, 4, nonleaf_helper),
        ("xor_shift_ok", 1, 6, xor_shift_ok),
        ("xor_shift_hi64_neg", 2, 4, xor_shift_hi64_neg),
        ("cinc_ok", 3, 5, cinc_ok),
        ("call_coalesce_ok", 3, 7, call_coalesce_ok),
        ("loop_cmp_imm", 1, 4, loop_cmp_imm),
    ]);
    let opt = optimize_cpu_reference(&prog);
    if let Some(gpu_opt) = optimize_gpu_if_avail(&prog) {
        assert_eq!(opt.code, gpu_opt.code, "GPU vs CPU parity failed on M35 opt tests");
    }
    assert_eq!(
        count_op(fn_code(&opt, "xor_shift_ok"), OP_XOR_SHIFT),
        3,
        "expected 3 OP_XOR_SHIFT:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(
        count_op(fn_code(&opt, "xor_shift_hi64_neg"), OP_XOR_SHIFT),
        0,
        "unknown upper-32b XOR must NOT fuse with 32b ROR:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(count_op(fn_code(&opt, "cinc_ok"), OP_CINC), 2, "expected 2 OP_CINC:\n{}", vm::disassemble(&opt));
    assert_eq!(
        count_op(fn_code(&opt, "call_coalesce_ok"), OP_MOV),
        0,
        "expected 0 MOVs after 3-arg call run coalescing:\n{}",
        vm::disassemble(&opt)
    );
    let lci = fn_code(&opt, "loop_cmp_imm");
    let imm_cmps =
        lci.iter().filter(|&&w| (w & 0xFF) as u8 == OP_CMP_JZ && (((w >> 24) as u8) & CMP_FLAG_IMM8) != 0).count();
    let total_cmps = count_op(lci, OP_CMP_JZ);
    assert_eq!(
        imm_cmps,
        total_cmps,
        "expected every remaining CMP_JZ folded to IMM8 (dead 0 <= 255 entry branch folded away):\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(
        total_cmps,
        3,
        "expected 3 IMM8 CMP_JZ after folding constant 0 <= 255 entry:\n{}",
        vm::disassemble(&opt)
    );

    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &x in &[0i64, 1, 42, 0x1234_5678_9ABC_DEF0u64 as i64, -7] {
        let e = vm::execute(&prog, "xor_shift_ok", &[x]).unwrap();
        assert_eq!(vm::execute(&opt, "xor_shift_ok", &[x]).unwrap(), e);
        assert_eq!(jit.call("xor_shift_ok", &[x]).unwrap(), e);
    }
    for &(a, b) in &[(0xDEAD_BEEF_0000_0001u64 as i64, 0x1234_5678i64), (-1, 99)] {
        let e = vm::execute(&prog, "xor_shift_hi64_neg", &[a, b]).unwrap();
        assert_eq!(vm::execute(&opt, "xor_shift_hi64_neg", &[a, b]).unwrap(), e);
        assert_eq!(jit.call("xor_shift_hi64_neg", &[a, b]).unwrap(), e);
    }
    for &(a, b, c) in &[(10i64, 0, 0), (10, 5, 0), (10, 0, -3), (10, 7, 9)] {
        let e1 = vm::execute(&prog, "cinc_ok", &[a, b, c]).unwrap();
        assert_eq!(vm::execute(&opt, "cinc_ok", &[a, b, c]).unwrap(), e1);
        assert_eq!(jit.call("cinc_ok", &[a, b, c]).unwrap(), e1);
        let e2 = vm::execute(&prog, "call_coalesce_ok", &[a, b, c]).unwrap();
        assert_eq!(vm::execute(&opt, "call_coalesce_ok", &[a, b, c]).unwrap(), e2);
        assert_eq!(jit.call("call_coalesce_ok", &[a, b, c]).unwrap(), e2);
    }
    for &x in &[0i64, 30, 64, 100] {
        let e = vm::execute(&prog, "loop_cmp_imm", &[x]).unwrap();
        assert_eq!(vm::execute(&opt, "loop_cmp_imm", &[x]).unwrap(), e);
        assert_eq!(jit.call("loop_cmp_imm", &[x]).unwrap(), e);
    }
}
