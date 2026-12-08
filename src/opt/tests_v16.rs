//! Milestone 47 (Opt v16) unit & GPU-parity tests:
//! - 16-A: Multi-block non-escaping small-`ALLOCA` SROA (diamond + enclosing loop + escape negative safety)
//! - 16-B: Unreachable instruction elimination + constant jump threading & straight-line `CMP_JZ` folding
//! - 16-C: Post-CSE basic-block redundant `LOAD64` forwarding + aliasing-store negative safety
//! - 16-D: Stride-disjoint `MADD` field-offset non-aliasing LICM + overlapping-offset negative safety

use super::tests_v11::{count_op, fn_code, make_prog};
use super::*;
use crate::arm64::Arm64Backend;
use crate::vm;

#[test]
fn test_opt_m47_v16_passes_and_safety() {
    // 1. 16-A + 16-B: Multi-block diamond Option-style ALLOCA with alias + tag check -> ALLOCA & tag branch eliminated!
    let mb_sroa_diamond = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 16),                                    // 0: sret slot
        encode_insn(OP_MOV, 2, 1, 0, 0),                                        // 1: alias r2 = r1
        encode_insn(OP_CMP_JZ, 0, 10, CMP_COND_GT | CMP_FLAG_IMM8, 5),          // 2: if !(r0 > 10) -> 7
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 1),                                   // 3: Some tag = 1
        encode_insn(OP_ADD_IMM, 4, 0, 0, 100),                                  // 4: payload = r0 + 100
        encode_insn(OP_STP64, 2, 3, 4, 0),                                      // 5: [r2+0]=1, [r2+8]=r0+100
        encode_insn(OP_JMP, 0, 0, 0, 3),                                        // 6: -> 9
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 0),                                   // 7: None tag = 0
        encode_insn(OP_STP64, 2, 3, 3, 0),                                      // 8: [r2+0]=0, [r2+8]=0
        encode_insn(OP_MOV, 1, 2, 0, 0),                                        // 9: rejoin r1 = r2
        encode_insn(OP_LOAD64, 5, 1, 0, 0),                                     // 10: load tag
        encode_insn(OP_CMP_JZ, 5, 1, CMP_COND_EQ | CMP_FLAG_IMM8, 3),           // 11: if !(tag == 1) -> 14
        encode_insn(OP_LOAD64, 6, 1, 0, 8),                                     // 12: load payload
        encode_insn(OP_RET, 6, 0, 0, 0),                                        // 13: return payload
        encode_insn(OP_LOAD_IMM, 0, 0, 0, -1),                                  // 14: return -1
        encode_insn(OP_RET, 0, 0, 0, 0),                                        // 15
        encode_insn(OP_LOAD_IMM, 0, 0, 0, 999),                                 // 16: unreachable!
        encode_insn(OP_RET, 0, 0, 0, 0),                                        // 17: unreachable!
    ];

    // 2. 16-A: Enclosing-loop multi-block ALLOCA (`origin` struct live across loop) -> ALLOCA eliminated!
    let mb_sroa_loop = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 16),                                    // 0
        encode_insn(OP_ADD_IMM, 2, 0, 0, 3),                                    // 1
        encode_insn(OP_ADD_IMM, 3, 0, 0, 7),                                    // 2
        encode_insn(OP_STP64, 1, 2, 3, 0),                                      // 3
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 0),                                   // 4: acc = 0
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),                                   // 5: i = 0
        encode_insn(OP_CMP_JZ, 5, 0, CMP_COND_LT, 7),                           // 6: if !(i < n) -> 13
        encode_insn(OP_LOAD64, 6, 1, 0, 0),                                     // 7
        encode_insn(OP_LOAD64, 7, 1, 0, 8),                                     // 8
        encode_insn(OP_ADD, 4, 4, 6, 0),                                        // 9
        encode_insn(OP_ADD, 4, 4, 7, 0),                                        // 10
        encode_insn(OP_ADD_IMM, 5, 5, 0, 1),                                    // 11
        encode_insn(OP_JMP, 0, 0, 0, -6),                                       // 12: -> 6
        encode_insn(OP_RET, 4, 0, 0, 0),                                        // 13
    ];

    // 3. 16-A negative safety: escaping ALLOCA stored to caller memory MUST NOT be eliminated!
    let mb_sroa_escape = vec![
        encode_insn(OP_ALLOCA, 2, 0, 0, 16),
        encode_insn(OP_STORE64, 2, 1, 0, 0),
        encode_insn(OP_STORE64, 0, 2, 0, 0),                                    // escapes `r2` into [r0+0]!
        encode_insn(OP_CMP_JZ, 1, 0, CMP_COND_GT | CMP_FLAG_IMM8, 2),
        encode_insn(OP_STORE64, 2, 1, 0, 8),
        encode_insn(OP_LOAD64, 3, 0, 0, 0),
        encode_insn(OP_LOAD64, 4, 3, 0, 0),
        encode_insn(OP_LOAD64, 5, 3, 0, 8),
        encode_insn(OP_ADD, 0, 4, 5, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    // 4. 16-C: Post-CSE redundant LOAD64 forwarding (both [r0+16] and [r0+24] reloaded in same block).
    let load_fwd_ok = vec![
        encode_insn(OP_LOAD64, 1, 0, 0, 16),
        encode_insn(OP_LOAD64, 2, 0, 0, 24),
        encode_insn(OP_LOAD64, 3, 0, 0, 16),
        encode_insn(OP_LOAD64, 4, 0, 0, 24),
        encode_insn(OP_MUL, 1, 1, 3, 0),
        encode_insn(OP_MUL, 2, 2, 4, 0),
        encode_insn(OP_ADD, 0, 1, 2, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    // 5. 16-C negative safety: aliasing STORE64 [r1+0] MUST invalidate cached [r0+0]!
    let load_fwd_alias_neg = vec![
        encode_insn(OP_LOAD64, 3, 0, 0, 0),
        encode_insn(OP_STORE64, 1, 2, 0, 0),                                    // may alias [r0+0] when r0 == r1!
        encode_insn(OP_LOAD64, 4, 0, 0, 0),
        encode_insn(OP_ADD, 0, 3, 4, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    // 6. 16-D: Stride-disjoint MADD LICM (loads [r5+0] & [r5+32] hoist over stores to [r5+16] & [r_j+16]).
    let madd_disjoint = vec![
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 40),                                  // 0: stride = 40
        encode_insn(OP_MADD, 4, 1, 3, 0),                                       // 1: r4 = base + i*40
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),                                   // 2: j = 0
        encode_insn(OP_CMP_JZ, 5, 2, CMP_COND_LT, 13),                          // 3: if !(j < n) -> 16
        encode_insn(OP_LOAD64, 6, 4, 0, 0),                                     // 4: [r4+0] (disjoint from +16!)
        encode_insn(OP_LOAD64, 7, 4, 0, 32),                                    // 5: [r4+32] (disjoint from +16!)
        encode_insn(OP_MADD, 8, 5, 3, 0),                                       // 6: r8 = base + j*40
        encode_insn(OP_LOAD64, 9, 4, 0, 16),                                    // 7: [r4+16]
        encode_insn(OP_ADD, 9, 9, 6, 0),                                        // 8
        encode_insn(OP_STORE64, 4, 9, 0, 16),                                   // 9: store [r4+16]
        encode_insn(OP_LOAD64, 9, 8, 0, 16),                                    // 10: [r8+16]
        encode_insn(OP_ADD, 9, 9, 7, 0),                                        // 11
        encode_insn(OP_STORE64, 8, 9, 0, 16),                                   // 12: store [r8+16]
        encode_insn(OP_ADD_IMM, 5, 5, 0, 1),                                    // 13
        encode_insn(OP_JMP, 0, 0, 0, -11),                                      // 14: -> 3
        encode_insn(OP_NOP, 0, 0, 0, 0),                                        // 15
        encode_insn(OP_LOAD64, 0, 4, 0, 16),                                    // 16
        encode_insn(OP_RET, 0, 0, 0, 0),                                        // 17
    ];

    // 7. 16-D negative safety: store to [r8+0] overlaps [r4+0] when j == i -> MUST NOT hoist [r4+0]!
    let madd_overlap_neg = vec![
        encode_insn(OP_LOAD_IMM, 3, 0, 0, 40),
        encode_insn(OP_MADD, 4, 1, 3, 0),
        encode_insn(OP_LOAD_IMM, 5, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 10, 0, 0, 0),                                  // acc = 0
        encode_insn(OP_CMP_JZ, 5, 2, CMP_COND_LT, 10),
        encode_insn(OP_LOAD64, 6, 4, 0, 0),                                     // [r4+0] overlaps store [r8+0]!
        encode_insn(OP_ADD, 10, 10, 6, 0),
        encode_insn(OP_MADD, 8, 5, 3, 0),
        encode_insn(OP_LOAD64, 9, 8, 0, 0),
        encode_insn(OP_ADD_IMM, 9, 9, 0, 5),
        encode_insn(OP_STORE64, 8, 9, 0, 0),                                    // mutates [r8+0] (aliases [r4+0] when j==i)!
        encode_insn(OP_ADD_IMM, 5, 5, 0, 1),
        encode_insn(OP_JMP, 0, 0, 0, -8),
        encode_insn(OP_NOP, 0, 0, 0, 0),
        encode_insn(OP_RET, 10, 0, 0, 0),
    ];

    // Driver to invoke memory-based helpers safely via stack ALLOCA buffers.
    let pc_esc = (mb_sroa_diamond.len() + mb_sroa_loop.len()) as i32;
    let pc_lfwd = pc_esc + (mb_sroa_escape.len() as i32);
    let pc_lneg = pc_lfwd + (load_fwd_ok.len() as i32);
    let pc_mdis = pc_lneg + (load_fwd_alias_neg.len() as i32);
    let pc_mneg = pc_mdis + (madd_disjoint.len() as i32);
    let driver = vec![
        // Call mb_sroa_escape(&mut ptr_slot, x)
        encode_insn(OP_ALLOCA, 2, 0, 0, 8),
        encode_insn(OP_MOV, 3, 0, 0, 0),
        encode_insn(OP_CALL, 4, 2, 2, pc_esc),
        // Call load_fwd_ok(&buf32) where [16]=x, [24]=y
        encode_insn(OP_ALLOCA, 5, 0, 0, 32),
        encode_insn(OP_STORE64, 5, 0, 0, 16),
        encode_insn(OP_STORE64, 5, 1, 0, 24),
        encode_insn(OP_CALL, 6, 5, 1, pc_lfwd),
        encode_insn(OP_ADD, 4, 4, 6, 0),
        // Call load_fwd_alias_neg(&slot, &slot, y) (r0 == r1 aliasing!)
        encode_insn(OP_ALLOCA, 5, 0, 0, 8),
        encode_insn(OP_STORE64, 5, 0, 0, 0),
        encode_insn(OP_MOV, 6, 5, 0, 0),
        encode_insn(OP_MOV, 7, 1, 0, 0),
        encode_insn(OP_CALL, 8, 5, 3, pc_lneg),
        encode_insn(OP_ADD, 4, 4, 8, 0),
        // Allocate 3 x 40B structs for madd_disjoint & madd_overlap_neg
        encode_insn(OP_ALLOCA, 5, 0, 0, 120),
        encode_insn(OP_STORE64, 5, 0, 0, 0),
        encode_insn(OP_STORE64, 5, 1, 0, 16),
        encode_insn(OP_STORE64, 5, 0, 0, 32),
        encode_insn(OP_STORE64, 5, 1, 0, 40),
        encode_insn(OP_STORE64, 5, 0, 0, 56),
        encode_insn(OP_STORE64, 5, 1, 0, 72),
        encode_insn(OP_STORE64, 5, 0, 0, 80),
        encode_insn(OP_STORE64, 5, 1, 0, 96),
        encode_insn(OP_STORE64, 5, 0, 0, 112),
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 1),                                   // i = 1
        encode_insn(OP_LOAD_IMM, 7, 0, 0, 3),                                   // n = 3
        encode_insn(OP_CALL, 8, 5, 3, pc_mdis),
        encode_insn(OP_ADD, 4, 4, 8, 0),
        encode_insn(OP_CALL, 8, 5, 3, pc_mneg),
        encode_insn(OP_ADD, 4, 4, 8, 0),
        encode_insn(OP_RET, 4, 0, 0, 0),
    ];

    let prog = make_prog(vec![
        ("mb_sroa_diamond", 1, 8, mb_sroa_diamond),
        ("mb_sroa_loop", 1, 9, mb_sroa_loop),
        ("mb_sroa_escape", 2, 6, mb_sroa_escape),
        ("load_fwd_ok", 1, 6, load_fwd_ok),
        ("load_fwd_alias_neg", 3, 6, load_fwd_alias_neg),
        ("madd_disjoint", 3, 11, madd_disjoint),
        ("madd_overlap_neg", 3, 12, madd_overlap_neg),
        ("driver_m47", 2, 10, driver),
    ]);

    let opt = optimize_cpu_reference(&prog);
    if let Ok(mut ctx) = MetalContext::new(&[("scan.metal", scan::SHADER_SCAN)], scan::SCAN_KERNELS) {
        ctx.add_library("opt", &[("opt.metal", OPT_SHADER_SRC)], OPT_KERNELS).expect("Metal opt library");
        let gpu_opt = optimize_on_ctx(&ctx, &prog).expect("GPU opt failed").0;
        assert_eq!(opt.code, gpu_opt.code, "M47 GPU optimizer != CPU reference!");
    }

    // Structural assertions for 16-A..16-D + negative safety:
    let c_diam = fn_code(&opt, "mb_sroa_diamond");
    assert_eq!(count_op(c_diam, OP_ALLOCA), 0, "16-A: diamond ALLOCA must be eliminated:\n{}", vm::disassemble(&opt));
    assert_eq!(
        count_op(c_diam, OP_CMP_JZ),
        1,
        "16-B: tag CMP_JZ must be threaded & eliminated (leaving only r0 > 10):\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(count_op(c_diam, OP_JMP), 0, "16-B: diamond JMPs must vanish:\n{}", vm::disassemble(&opt));
    assert_eq!(
        count_op(fn_code(&opt, "mb_sroa_loop"), OP_ALLOCA),
        0,
        "16-A: loop-spanning ALLOCA must be eliminated:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(
        count_op(fn_code(&opt, "mb_sroa_escape"), OP_ALLOCA),
        1,
        "16-A neg: escaping ALLOCA must remain:\n{}",
        vm::disassemble(&opt)
    );

    let c_lfwd = fn_code(&opt, "load_fwd_ok");
    assert_eq!(
        count_op(c_lfwd, OP_LOAD64),
        0,
        "16-C: duplicate loads must forward & fuse into 1 LDP64:\n{}",
        vm::disassemble(&opt)
    );
    assert_eq!(count_op(c_lfwd, OP_LDP64), 1, "16-C: expected 1 LDP64:\n{}", vm::disassemble(&opt));
    assert_eq!(
        count_op(fn_code(&opt, "load_fwd_alias_neg"), OP_LOAD64),
        2,
        "16-C neg: aliasing STORE64 must prevent forwarding:\n{}",
        vm::disassemble(&opt)
    );

    let c_mdis = fn_code(&opt, "madd_disjoint");
    // Locate inner loop backedge in `madd_disjoint` and verify BOTH `[r4+0]` and `[r4+32]` were hoisted before it!
    let back_pos = c_mdis
        .iter()
        .position(|&w| (w & 0xFF) as u8 == OP_CMP_JZ && ((w >> 32) as u32 as i32) < 0)
        .expect("expected inverted inner loop backedge in madd_disjoint");
    let hdr_pos = (back_pos as i32 + ((c_mdis[back_pos] >> 32) as u32 as i32)) as usize;
    let body_loads = count_op(&c_mdis[hdr_pos..=back_pos], OP_LOAD64) + count_op(&c_mdis[hdr_pos..=back_pos], OP_LDP64);
    assert_eq!(
        body_loads,
        2,
        "16-D: [r4+0] & [r4+32] must hoist out of inner loop, leaving only 2 +16 loads in body:\n{}",
        vm::disassemble(&opt)
    );

    let c_mneg = fn_code(&opt, "madd_overlap_neg");
    let neg_back = c_mneg
        .iter()
        .position(|&w| (w & 0xFF) as u8 == OP_CMP_JZ && ((w >> 32) as u32 as i32) < 0)
        .expect("expected inner loop backedge in madd_overlap_neg");
    let neg_hdr = (neg_back as i32 + ((c_mneg[neg_back] >> 32) as u32 as i32)) as usize;
    assert_eq!(
        count_op(&c_mneg[neg_hdr..=neg_back], OP_LOAD64),
        2,
        "16-D neg: overlapping [r4+0] must NOT be hoisted over store [r8+0]:\n{}",
        vm::disassemble(&opt)
    );

    // End-to-end VM & native ARM64 JIT semantic verification across all cases!
    let jit = Arm64Backend::compile_cpu_reference(&opt).unwrap().into_jit().unwrap();
    for &x in &[-5i64, 0, 10, 11, 42] {
        for name in ["mb_sroa_diamond", "mb_sroa_loop"] {
            let exp = vm::execute(&prog, name, &[x]).unwrap();
            assert_eq!(vm::execute(&opt, name, &[x]).unwrap(), exp, "vm {name}({x})");
            assert_eq!(jit.call(name, &[x]).unwrap(), exp, "jit {name}({x})");
        }
    }
    for &(x, y) in &[(3i64, 7i64), (-2, 11), (0, 5)] {
        let exp = vm::execute(&prog, "driver_m47", &[x, y]).unwrap();
        assert_eq!(vm::execute(&opt, "driver_m47", &[x, y]).unwrap(), exp, "vm driver({x},{y})");
        assert_eq!(jit.call("driver_m47", &[x, y]).unwrap(), exp, "jit driver({x},{y})");
    }
}
