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
