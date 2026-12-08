//! Core AArch64 encoding, measure/emit parity, and MAP_JIT execution tests.

mod jit_ext;
mod jit_v2;

use super::*;
use crate::compiler::{CompileTimings, CompiledFn};
use crate::vm;

pub(super) fn make_program(fns: Vec<(&str, u32, u32, Vec<u64>)>) -> CompiledProgram {
    let mut code = Vec::new();
    let mut functions = Vec::new();
    let mut fn_by_name = HashMap::new();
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

#[test]

fn test_aarch64_bit_encodings() {
    // Prologue & epilogue staples
    assert_eq!(enc::stp_pre(29, 30, 31, -4), 0xA9BE_7BFD); // stp x29, x30, [sp, #-32]!
    assert_eq!(enc::ldp_post(29, 30, 31, 4), 0xA8C2_7BFD); // ldp x29, x30, [sp], #32
    assert_eq!(enc::stp_post(31, 31, 9, 2), 0xA881_7D3F); // stp xzr, xzr, [x9], #16
    assert_eq!(enc::mov_sp(29, 31), 0x9100_03FD); // mov x29, sp
    assert_eq!(enc::mov_sp(31, 29), 0x9100_03BF); // mov sp, x29
    assert_eq!(enc::str_uoff(19, 31, 2), 0xF900_0BF3); // str x19, [sp, #16]
    assert_eq!(enc::ldr_uoff(19, 31, 2), 0xF940_0BF3); // ldr x19, [sp, #16]
    assert_eq!(enc::ldur(0, 1, -8), 0xF85F_8020); // ldur x0, [x1, #-8]
    assert_eq!(enc::stur(0, 1, -8), 0xF81F_8020); // stur x0, [x1, #-8]
    assert_eq!(enc::ldur_d(2, 3, -16), 0xFC5F_0062); // ldur d2, [x3, #-16]
    assert_eq!(enc::stur_d(2, 3, -16), 0xFC1F_0062); // stur d2, [x3, #-16]
    assert_eq!(enc::ldurb(0, 1, -1), 0x385F_F020); // ldurb w0, [x1, #-1]
    assert_eq!(enc::sturb(0, 1, -1), 0x381F_F020); // sturb w0, [x1, #-1]
    assert_eq!(enc::ret(), 0xD65F_03C0); // ret
    assert_eq!(enc::nop(), 0xD503_201F); // nop

    // Arithmetic & bitops
    assert_eq!(enc::add_reg(0, 0, 1), 0x8B01_0000); // add x0, x0, x1
    assert_eq!(enc::sub_reg(9, 9, 10), 0xCB0A_0129); // sub x9, x9, x10
    assert_eq!(enc::sub_imm(31, 31, 32, 0), 0xD100_83FF); // sub sp, sp, #32
    assert_eq!(enc::sub_ext_sp(31, 31, 9), 0xCB29_63FF); // sub sp, sp, x9, uxtx #0
    assert_eq!(enc::add_ext_sp(31, 31, 9), 0x8B29_63FF); // add sp, sp, x9, uxtx #0
    assert_eq!(enc::neg_reg(9, 9), 0xCB09_03E9); // neg x9, x9
    assert_eq!(enc::mul(0, 0, 1), 0x9B01_7C00); // mul x0, x0, x1
    assert_eq!(enc::umulh(0, 1, 2), 0x9BC2_7C20); // umulh x0, x1, x2
    assert_eq!(enc::tbz(0, 0, 2), 0x3600_0040); // tbz x0, #0, #8
    assert_eq!(enc::tbnz(1, 63, -4), 0xB7FF_FF81); // tbnz x1, #63, #-16
    assert_eq!(enc::madd(0, 1, 2, 3), 0x9B02_0C20); // madd x0, x1, x2, x3
    assert_eq!(enc::sdiv(0, 0, 1), 0x9AC1_0C00); // sdiv x0, x0, x1
    assert_eq!(enc::msub(9, 11, 10, 9), 0x9B0A_A569); // msub x9, x11, x10, x9
    assert_eq!(enc::fmadd(0, 1, 2, 3), 0x1F42_0C20); // fmadd d0, d1, d2, d3
    assert_eq!(enc::fmadd(16, 17, 18, 19), 0x1F52_4E30); // fmadd d16, d17, d18, d19
    assert_eq!(enc::frintm(0, 1), 0x1E65_4020); // frintm d0, d1
    assert_eq!(enc::frintp(0, 1), 0x1E64_C020); // frintp d0, d1
    assert_eq!(enc::frinta(0, 1), 0x1E66_4020); // frinta d0, d1
    assert_eq!(enc::frintz(0, 1), 0x1E65_C020); // frintz d0, d1
    assert_eq!(enc::frintm(16, 17), 0x1E65_4230); // frintm d16, d17
    assert_eq!(enc::frinta(16, 17), 0x1E66_4230); // frinta d16, d17
    assert_eq!(enc::and_reg(0, 0, 1), 0x8A01_0000); // and x0, x0, x1
    assert_eq!(enc::bic_reg(0, 1, 2), 0x8A22_0020); // bic x0, x1, x2
    assert_eq!(enc::add_reg_lsl(0, 1, 2, 4), 0x8B02_1020); // add x0, x1, x2, lsl #4
    assert_eq!(enc::sub_reg_lsl(0, 1, 2, 3), 0xCB02_0C20); // sub x0, x1, x2, lsl #3
    assert_eq!(enc::orr_reg(0, 0, 1), 0xAA01_0000); // orr x0, x0, x1
    assert_eq!(enc::eor_reg(0, 0, 1), 0xCA01_0000); // eor x0, x0, x1
    assert_eq!(enc::eor_shift_reg(0, 1, 2, 0, 5, false), 0xCA02_1420); // eor x0, x1, x2, lsl #5
    assert_eq!(enc::eor_shift_reg(0, 1, 2, 1, 3, false), 0xCA42_0C20); // eor x0, x1, x2, lsr #3
    assert_eq!(enc::eor_shift_reg(0, 1, 2, 3, 18, true), 0x4AC2_4820); // eor w0, w1, w2, ror #18
    assert_eq!(enc::csinc(0, 1, 1, enc::COND_EQ), 0x9A81_0420); // csinc x0, x1, x1, eq
    assert_eq!(enc::csinc(0, 31, 31, enc::COND_NE), enc::cset(0, enc::COND_EQ));
    assert_eq!(enc::mvn_reg(9, 9), 0xAA29_03E9); // mvn x9, x9
    assert_eq!(enc::lslv(9, 9, 10), 0x9ACA_2129); // lslv x9, x9, x10
    assert_eq!(enc::asrv(9, 9, 10), 0x9ACA_2929); // asrv x9, x9, x10

    // Comparisons & conditional set
    assert_eq!(enc::cmp_reg(0, 1), 0xEB01_001F); // cmp x0, x1
    assert_eq!(enc::cmp_imm(0, 0), 0xF100_001F); // cmp x0, #0
    assert_eq!(enc::cset(0, enc::COND_EQ), 0x9A9F_17E0); // cset x0, eq
    assert_eq!(enc::cset(0, enc::COND_NE), 0x9A9F_07E0); // cset x0, ne
    assert_eq!(enc::cset(0, enc::COND_LT), 0x9A9F_A7E0); // cset x0, lt
    assert_eq!(enc::cset(0, enc::COND_LE), 0x9A9F_C7E0); // cset x0, le
    assert_eq!(enc::cset(0, enc::COND_GT), 0x9A9F_D7E0); // cset x0, gt
    assert_eq!(enc::cset(0, enc::COND_GE), 0x9A9F_B7E0); // cset x0, ge
    assert_eq!(enc::csel(0, 1, 2, enc::COND_EQ), 0x9A82_0020); // csel x0, x1, x2, eq
    assert_eq!(enc::csel(0, 1, 2, enc::COND_LT), 0x9A82_B020); // csel x0, x1, x2, lt
    assert_eq!(enc::csel(12, 13, 14, enc::COND_NE), 0x9A8E_11AC); // csel x12, x13, x14, ne
    assert_eq!(enc::fcsel(0, 1, 2, enc::COND_MI), 0x1E62_4C20); // fcsel d0, d1, d2, mi
    assert_eq!(enc::encode_f64_imm8(1.0_f64.to_bits()), Some(0x70));
    assert_eq!(enc::encode_f64_imm8((-1.0_f64).to_bits()), Some(0xF0));
    assert_eq!(enc::encode_f64_imm8(2.0_f64.to_bits()), Some(0x00));
    assert_eq!(enc::encode_f64_imm8(0.5_f64.to_bits()), Some(0x60));
    assert_eq!(enc::encode_f64_imm8(0.0_f64.to_bits()), None);
    assert_eq!(enc::encode_f64_imm8((-0.0_f64).to_bits()), None);
    assert_eq!(enc::encode_f64_imm8(core::f64::consts::PI.to_bits()), None);
    assert_eq!(enc::fmov_d_imm(0, 0x70), 0x1E6E_1000); // fmov d0, #1.0
    assert_eq!(enc::fmov_d_imm(16, 0xF0), 0x1E7E_1010); // fmov d16, #-1.0
    assert_eq!(enc::clz_x(0, 1), 0xDAC0_1020); // clz x0, x1
    assert_eq!(enc::clz_w(0, 1), 0x5AC0_1020); // clz w0, w1
    assert_eq!(enc::clz_x(12, 13), 0xDAC0_11AC); // clz x12, x13
    assert_eq!(enc::rbit_x(0, 1), 0xDAC0_0020); // rbit x0, x1
    assert_eq!(enc::rbit_w(0, 1), 0x5AC0_0020); // rbit w0, w1
    assert_eq!(enc::rev_x(0, 1), 0xDAC0_0C20); // rev x0, x1
    assert_eq!(enc::rev_w(0, 1), 0x5AC0_0820); // rev w0, w1
    assert_eq!(enc::rev_x(12, 13), 0xDAC0_0DAC); // rev x12, x13
    assert_eq!(enc::cnt_8b(0, 0), 0x0E20_5800); // cnt v0.8b, v0.8b
    assert_eq!(enc::addv_8b(0, 0), 0x0E31_B800); // addv b0, v0.8b
    assert_eq!(enc::umov_b0(0, 0), 0x0E01_3C00); // umov w0, v0.b[0]
    assert_eq!(enc::umov_b0(12, 0), 0x0E01_3C0C); // umov w12, v0.b[0]

    // Move wide
    assert_eq!(enc::movz(0, 0, 0), 0xD280_0000); // movz x0, #0
    assert_eq!(enc::movn(0, 0, 0), 0x9280_0000); // movn x0, #0  (-1)
    assert_eq!(enc::movk(9, 0x1234, 1), 0xF2A2_4689); // movk x9, #0x1234, lsl #16

    // Indexed loads/stores
    assert_eq!(enc::ldr_reg_lsl3(9, 9, 10), 0xF86A_7929); // ldr x9, [x9, x10, lsl #3]
    assert_eq!(enc::str_reg_lsl3(11, 9, 10), 0xF82A_792B); // str x11, [x9, x10, lsl #3]

    // Branches, calls, trap
    assert_eq!(enc::b(2), 0x1400_0002); // b +8
    assert_eq!(enc::b(-1), 0x17FF_FFFF); // b -4
    assert_eq!(enc::bl(1), 0x9400_0001); // bl +4
    assert_eq!(enc::bl(-1), 0x97FF_FFFF); // bl -4
    assert_eq!(enc::br(16), 0xD61F_0200); // br x16
    assert_eq!(enc::blr(16), 0xD63F_0200); // blr x16
    assert_eq!(enc::b_cond(enc::COND_LO, -2), 0x54FF_FFC3); // b.lo -8
    assert_eq!(enc::cbz(9, 2), 0xB400_0049); // cbz x9, +8
    assert_eq!(enc::cbnz(9, 2), 0xB500_0049); // cbnz x9, +8
    assert_eq!(enc::brk(1), 0xD420_0020); // brk #1
    assert_eq!(enc::svc(0x80), 0xD400_1001); // svc #0x80

    // Milestone 3 byte loads/stores, PC-relative rodata, unsigned div, bit clear, literal load
    assert_eq!(enc::ldrb_uoff(9, 9, 0), 0x3940_0129); // ldrb w9, [x9]
    assert_eq!(enc::ldrb_uoff(9, 9, 17), 0x3940_4529); // ldrb w9, [x9, #17]
    assert_eq!(enc::strb_uoff(10, 9, 0), 0x3900_012A); // strb w10, [x9]
    assert_eq!(enc::strb_uoff(10, 9, 255), 0x3903_FD2A); // strb w10, [x9, #255]
    assert_eq!(enc::adr(9, 0), 0x1000_0009); // adr x9, #0
    assert_eq!(enc::add_sxtw(9, 9, 10), 0x8B2A_C129); // add x9, x9, w10, sxtw
    assert_eq!(enc::ldr_lit(16, 2), 0x5800_0050); // ldr x16, #8
    assert_eq!(enc::udiv(13, 0, 12), 0x9ACC_080D); // udiv x13, x0, x12
    assert_eq!(enc::bic_reg(1, 1, 9), 0x8A29_0021); // bic x1, x1, x9
    assert_eq!(enc::stp_off(19, 20, 2, 0), 0xA900_5053); // stp x19, x20, [x2]
    assert_eq!(enc::ldp_off(19, 20, 16, 0), 0xA940_5213); // ldp x19, x20, [x16]
    assert_eq!(enc::stp_d_off(8, 9, 2, 14), 0x6D07_2448); // stp d8, d9, [x2, #112]
    assert_eq!(enc::ldp_d_off(8, 9, 16, 14), 0x6D47_2608); // ldp d8, d9, [x16, #112]
    // M33 32-bit W-register ALU (`sf = 0`, bit 31 cleared): zero-extends bits 32..63!
    assert_eq!(enc::add_reg(0, 1, 2) & 0x7FFF_FFFF, 0x0B02_0020); // add w0, w1, w2
    assert_eq!(enc::sub_reg(0, 1, 2) & 0x7FFF_FFFF, 0x4B02_0020); // sub w0, w1, w2
    assert_eq!(enc::mul(0, 1, 2) & 0x7FFF_FFFF, 0x1B02_7C20); // mul w0, w1, w2
    assert_eq!(enc::bic_reg(0, 1, 2) & 0x7FFF_FFFF, 0x0A22_0020); // bic w0, w1, w2
}

#[test]
fn test_measure_emit_exact_parity_all_37_opcodes() {
    // Exercises every opcode 0..=36 and every immediate range branch in measure/emit.
    let insns = vec![
        encode_insn(OP_NOP, 0, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 0, 0, 0, 0),
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 65535),
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 65536),
        encode_insn(OP_LOAD_IMM, 3, 0, 0, i32::MAX),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, -1),
        encode_insn(OP_LOAD_IMM, 5, 0, 0, -65536),
        encode_insn(OP_LOAD_IMM, 6, 0, 0, -65537),
        encode_insn(OP_LOAD_IMM, 7, 0, 0, -65538),
        encode_insn(OP_LOAD_IMM, 8, 0, 0, i32::MIN),
        encode_insn(OP_LOAD_HI32, 8, 0, 0, 0x1234_5678),
        encode_insn(OP_MOV, 9, 8, 0, 0),
        encode_insn(OP_ADD, 10, 1, 2, 0),
        encode_insn(OP_SUB, 10, 1, 2, 0),
        encode_insn(OP_MUL, 10, 1, 2, 0),
        encode_insn(OP_DIV, 10, 1, 2, 0),
        encode_insn(OP_MOD, 10, 1, 2, 0),
        encode_insn(OP_BIT_AND, 10, 1, 2, 0),
        encode_insn(OP_BIT_OR, 10, 1, 2, 0),
        encode_insn(OP_BIT_XOR, 10, 1, 2, 0),
        encode_insn(OP_SHL, 10, 1, 2, 0),
        encode_insn(OP_SHR, 10, 1, 2, 0),
        encode_insn(OP_NEG, 10, 1, 0, 0),
        encode_insn(OP_NOT, 10, 1, 0, 0),
        encode_insn(OP_BIT_NOT, 10, 1, 0, 0),
        encode_insn(OP_BOOL_NORM, 10, 1, 0, 0),
        encode_insn(OP_EQ, 10, 1, 2, 0),
        encode_insn(OP_NE, 10, 1, 2, 0),
        encode_insn(OP_LT, 10, 1, 2, 0),
        encode_insn(OP_LE, 10, 1, 2, 0),
        encode_insn(OP_GT, 10, 1, 2, 0),
        encode_insn(OP_GE, 10, 1, 2, 0),
        encode_insn(OP_ADD_IMM, 10, 1, 0, 0),
        encode_insn(OP_ADD_IMM, 10, 1, 0, 4095),
        encode_insn(OP_ADD_IMM, 10, 1, 0, -4095),
        encode_insn(OP_ADD_IMM, 10, 1, 0, 4096),
        encode_insn(OP_ADD_IMM, 10, 1, 0, i32::MIN),
        encode_insn(OP_ALLOCA, 11, 0, 0, 0),
        encode_insn(OP_ALLOCA, 11, 0, 0, 24),
        encode_insn(OP_ALLOCA, 11, 0, 0, 4096),
        encode_insn(OP_ALLOCA, 11, 0, 0, 4112),
        encode_insn(OP_ALLOCA, 11, 0, 0, 100_000),
        encode_insn(OP_LOAD64, 12, 11, 0, 0),
        encode_insn(OP_LOAD64, 12, 11, 0, 24),
        encode_insn(OP_LOAD64, 12, 11, 0, 3),
        encode_insn(OP_LOAD64, 12, 11, 0, -8),
        encode_insn(OP_LOAD64, 12, 11, 0, 40000),
        encode_insn(OP_STORE64, 11, 12, 0, 0),
        encode_insn(OP_STORE64, 11, 12, 0, 16),
        encode_insn(OP_STORE64, 11, 12, 0, 5),
        encode_insn(OP_STORE64, 11, 12, 0, -16),
        encode_insn(OP_STORE64, 11, 12, 0, 50000),
        encode_insn(OP_LOAD_IDX64, 12, 11, 1, 0),
        encode_insn(OP_STORE_IDX64, 11, 1, 12, 0),
        encode_insn(OP_JMP, 0, 0, 0, 1),
        encode_insn(OP_JZ, 10, 0, 0, 1),
        encode_insn(OP_JNZ, 10, 0, 0, 1),
        encode_insn(OP_CALL, 13, 0, 0, 0),
        encode_insn(OP_CALL, 13, 0, 8, 0),
        encode_insn(OP_CALL, 13, 0, 11, 0),
        encode_insn(OP_EXTERN_CALL, 14, 0, 0, BUILTIN_WRITE_NL),
        encode_insn(OP_EXTERN_CALL, 14, 0, 1, BUILTIN_PRINT_I64),
        encode_insn(OP_EXTERN_CALL, 14, 0, 2, BUILTIN_WRITE_STR),
        encode_insn(OP_EXTERN_CALL, 14, 0, 3, BUILTIN_REALLOC),
        encode_insn(OP_EXTERN_CALL, 14, 0, 1, 99), // invalid builtin id -> BRK
        encode_insn(OP_LOAD8, 15, 11, 0, 0),
        encode_insn(OP_LOAD8, 15, 11, 0, 4095),
        encode_insn(OP_LOAD8, 15, 11, 0, 4096),
        encode_insn(OP_LOAD8, 15, 11, 0, -1),
        encode_insn(OP_LOAD8, 15, 11, 0, -5000),
        encode_insn(OP_STORE8, 11, 15, 0, 0),
        encode_insn(OP_STORE8, 11, 15, 0, 4095),
        encode_insn(OP_STORE8, 11, 15, 0, 4096),
        encode_insn(OP_STORE8, 11, 15, 0, -1),
        encode_insn(OP_STORE8, 11, 15, 0, -5000),
        encode_insn(OP_RODATA_ADDR, 16, 0, 0, 0),
        encode_insn(OP_RODATA_ADDR, 16, 0, 0, 12345),
        encode_insn(OP_MADD, 10, 1, 2, 3),
        encode_insn(OP_MSUB, 16, 17, 18, 19),
        encode_insn(OP_FMADD, 10, 1, 2, 3),
        encode_insn(OP_FMADD, 16, 17, 18, 19),
        encode_insn(OP_FFLOOR, 10, 1, 0, 0),
        encode_insn(OP_FCEIL, 16, 17, 0, 0),
        encode_insn(OP_FROUND, 10, 1, 0, 0),
        encode_insn(OP_FTRUNC, 16, 17, 0, 0),
        encode_insn(OP_SELECT, 10, 1, 2, 3),
        encode_insn(OP_SELECT, 16, 17, 18, 19),
        encode_insn(OP_CMP_SELECT, 10, 1, 2, 3 | (4 << 8) | ((CMP_COND_LT as i32) << 16)),
        encode_insn(OP_CMP_SELECT, 16, 17, 18, 19 | (5 << 8) | (((CMP_COND_EQ | CMP_FLAG_IMM8) as i32) << 16)),
        encode_insn(OP_CMP_SELECT, 10, 1, 2, 3 | (4 << 8) | (((CMP_COND_LE | CMP_FLAG_FLOAT) as i32) << 16)),
        encode_insn(OP_CLZ, 10, 1, 0, 0),
        encode_insn(OP_CLZ, 16, 17, 1, 0),
        encode_insn(OP_CTZ, 10, 1, 0, 0),
        encode_insn(OP_CTZ, 16, 17, 1, 0),
        encode_insn(OP_BSWAP, 10, 1, 0, 0),
        encode_insn(OP_BSWAP, 16, 17, 1, 0),
        encode_insn(OP_POPCNT, 10, 1, 0, 0),
        encode_insn(OP_POPCNT, 16, 17, 1, 0),
        encode_insn(OP_BIT_BIC, 10, 1, 2, 0),
        encode_insn(OP_BIT_BIC, 16, 17, 18, 1),
        encode_insn(OP_ADD, 10, 1, 2, 1),
        encode_insn(OP_ADD_SHL, 10, 1, 2, 4),
        encode_insn(OP_ADD_SHL, 16, 17, 18, 0x80 | 6),
        encode_insn(OP_LDP64, 1, 11, 2, 0),
        encode_insn(OP_LDP64, 16, 11, 17, 64),
        encode_insn(OP_STP64, 11, 1, 2, 0),
        encode_insn(OP_STP64, 11, 16, 17, 504),
        encode_insn(OP_XOR_SHIFT, 10, 1, 2, 18 | (3 << 6) | (1 << 8)),
        encode_insn(OP_XOR_SHIFT, 16, 17, 18, 7 | (1 << 6)),
        encode_insn(OP_CINC, 10, 1, 2, 0),
        encode_insn(OP_CINC, 16, 17, 18, 1),
        encode_insn(OP_TRAP, 0, 0, 0, TRAP_BOUNDS),
        encode_insn(OP_RET_VOID, 0, 0, 0, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    let prog = make_program(vec![("all_ops", 11, 20, insns)]);
    let bin = Arm64Backend::compile_cpu_reference(&prog).expect("measure/emit parity must succeed");
    assert!(bin.word_count() > 200);
    assert!(bin.functions.contains_key("all_ops"));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_map_jit_hand_encoded_add_smoke() {
    // Hand-encoded Apple Silicon AArch64: `add x0, x0, x1; ret`
    let words = vec![enc::add_reg(0, 0, 1), enc::ret()];
    let mut fns = HashMap::new();
    fns.insert(
        "add".to_string(),
        Arm64FnEntry { name: "add".to_string(), word_offset: 0, byte_offset: 0, param_count: 2, max_regs: 2 },
    );
    let jit = Arm64Jit::from_words(&words, fns).expect("MAP_JIT allocation must succeed");
    assert_eq!(jit.call("add", &[17, 25]).unwrap(), 42);
    assert_eq!(jit.call("add", &[-100, 37]).unwrap(), -63);
    assert_eq!(jit.call("add", &[i64::MAX, 1]).unwrap(), i64::MIN);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_jit_matches_vm_alu_bitops_imms_and_cmps() {
    // Function testing signed arithmetic, wrapping overflow, div/mod, shifts, bitops,
    // 64-bit immediates, ADD_IMM (all range tiers), NOT/BIT_NOT/BOOL_NORM/NEG, and all 6 cmps.
    let insns = vec![
        // r0 = a, r1 = b
        encode_insn(OP_ADD, 2, 0, 1, 0),         // r2 = a + b
        encode_insn(OP_SUB, 3, 0, 1, 0),         // r3 = a - b
        encode_insn(OP_MUL, 4, 2, 3, 0),         // r4 = (a+b)*(a-b)
        encode_insn(OP_DIV, 5, 4, 1, 0),         // r5 = r4 / b
        encode_insn(OP_MOD, 6, 4, 1, 0),         // r6 = r4 % b
        encode_insn(OP_BIT_AND, 7, 5, 6, 0),     // r7 = r5 & r6
        encode_insn(OP_BIT_OR, 8, 5, 6, 0),      // r8 = r5 | r6
        encode_insn(OP_BIT_XOR, 9, 7, 8, 0),     // r9 = r7 ^ r8
        encode_insn(OP_LOAD_IMM, 10, 0, 0, 3),   // r10 = 3
        encode_insn(OP_SHL, 11, 9, 10, 0),       // r11 = r9 << 3
        encode_insn(OP_SHR, 12, 11, 10, 0),      // r12 = r11 >> 3 (arithmetic!)
        encode_insn(OP_NEG, 13, 12, 0, 0),       // r13 = -r12
        encode_insn(OP_BIT_NOT, 14, 13, 0, 0),   // r14 = !r13
        encode_insn(OP_NOT, 15, 14, 0, 0),       // r15 = (r14 == 0)
        encode_insn(OP_BOOL_NORM, 16, 14, 0, 0), // r16 = (r14 != 0)
        encode_insn(OP_LT, 17, 0, 1, 0),
        encode_insn(OP_LE, 18, 0, 1, 0),
        encode_insn(OP_GT, 19, 0, 1, 0),
        encode_insn(OP_GE, 20, 0, 1, 0),
        encode_insn(OP_EQ, 21, 0, 1, 0),
        encode_insn(OP_NE, 22, 0, 1, 0),
        // Combine all comparison & bool flags into r23
        encode_insn(OP_ADD, 23, 15, 16, 0),
        encode_insn(OP_ADD, 23, 23, 17, 0),
        encode_insn(OP_ADD, 23, 23, 18, 0),
        encode_insn(OP_ADD, 23, 23, 19, 0),
        encode_insn(OP_ADD, 23, 23, 20, 0),
        encode_insn(OP_ADD, 23, 23, 21, 0),
        encode_insn(OP_ADD, 23, 23, 22, 0),
        // Test 64-bit immediate & ADD_IMM across all boundary values
        encode_insn(OP_LOAD_IMM, 24, 0, 0, -65538),
        encode_insn(OP_LOAD_HI32, 24, 0, 0, 0x0123_4567),
        encode_insn(OP_ADD_IMM, 24, 24, 0, 0),
        encode_insn(OP_ADD_IMM, 24, 24, 0, 1234),
        encode_insn(OP_ADD_IMM, 24, 24, 0, -2345),
        encode_insn(OP_ADD_IMM, 24, 24, 0, 100_000),
        encode_insn(OP_ADD_IMM, 24, 24, 0, i32::MIN),
        encode_insn(OP_ADD, 25, 14, 23, 0),
        encode_insn(OP_ADD, 25, 25, 24, 0),
        encode_insn(OP_RET, 25, 0, 0, 0),
    ];

    // Also test i64::MIN / -1 and i64::MIN % -1 wrapping semantics!
    let div_edge = vec![
        encode_insn(OP_DIV, 2, 0, 1, 0),
        encode_insn(OP_MOD, 3, 0, 1, 0),
        encode_insn(OP_ADD, 4, 2, 3, 0),
        encode_insn(OP_RET, 4, 0, 0, 0),
    ];

    let prog = make_program(vec![("alu_mix", 2, 30, insns), ("div_edge", 2, 6, div_edge)]);
    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();

    for &(a, b) in &[(17i64, 5i64), (-100, 7), (42, -9), (-77, -13), (0, 1), (1_000_000_007, 1337)] {
        let expected = vm::execute(&prog, "alu_mix", &[a, b]).unwrap();
        let got = jit.call("alu_mix", &[a, b]).unwrap();
        assert_eq!(got, expected, "alu_mix({}, {}) mismatch", a, b);
    }

    // Signed wrapping division edge case: i64::MIN / -1 == i64::MIN, i64::MIN % -1 == 0
    let expected_edge = vm::execute(&prog, "div_edge", &[i64::MIN, -1]).unwrap();
    let got_edge = jit.call("div_edge", &[i64::MIN, -1]).unwrap();
    assert_eq!(got_edge, expected_edge);
    assert_eq!(got_edge, i64::MIN);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_jit_loop_at_fn_pc_skips_prologue() {
    // Loop starts at local_pc == 0 (fn_pc)! Tests that OP_JMP back to fn_pc skips prologue.
    // fn countdown(n: i64) -> i64 {
    //   loop { if n == 0 { return acc; } ... }
    // }
    // r0 = n, r1 = acc (init via parameter 1)
    let insns = vec![
        // pc 0 (fn_pc!): if r0 == 0 -> pc 5
        encode_insn(OP_JZ, 0, 0, 0, 5),
        // pc 1: r1 = r1 + r0
        encode_insn(OP_ADD, 1, 1, 0, 0),
        // pc 2: r0 = r0 - 1
        encode_insn(OP_ADD_IMM, 0, 0, 0, -1),
        // pc 3: nop
        encode_insn(OP_NOP, 0, 0, 0, 0),
        // pc 4: jump back to pc 0 (fn_pc!)
        encode_insn(OP_JMP, 0, 0, 0, -4),
        // pc 5: return r1
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];

    let prog = make_program(vec![("sum_down", 2, 4, insns)]);
    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();

    for n in [0, 1, 10, 100, 10_000] {
        let expected = vm::execute(&prog, "sum_down", &[n, 0]).unwrap();
        let got = jit.call("sum_down", &[n, 0]).unwrap();
        assert_eq!(got, expected);
        assert_eq!(got, n * (n + 1) / 2);
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_jit_recursion_multi_fn_and_10_arg_call() {
    // fn fib(n) at pc 0:
    let fib_pc = 0i32;
    let fib_insns = vec![
        encode_insn(OP_LOAD_IMM, 1, 0, 0, 2),  // 0: r1 = 2
        encode_insn(OP_LT, 2, 0, 1, 0),        // 1: r2 = (n < 2)
        encode_insn(OP_JZ, 2, 0, 0, 2),        // 2: if !r2 goto 4
        encode_insn(OP_RET, 0, 0, 0, 0),       // 3: return n
        encode_insn(OP_ADD_IMM, 3, 0, 0, -1),  // 4: r3 = n - 1
        encode_insn(OP_CALL, 4, 3, 1, fib_pc), // 5: r4 = fib(r3)
        encode_insn(OP_ADD_IMM, 5, 0, 0, -2),  // 6: r5 = n - 2
        encode_insn(OP_CALL, 6, 5, 1, fib_pc), // 7: r6 = fib(r5)
        encode_insn(OP_ADD, 7, 4, 6, 0),       // 8: r7 = r4 + r6
        encode_insn(OP_RET, 7, 0, 0, 0),       // 9: return r7
    ];

    // fn sum10(a0..a9) at pc 10 (tests 8 reg args + 2 Darwin stack args!):
    let sum10_pc = fib_insns.len() as i32;
    let sum10_insns = vec![
        encode_insn(OP_ADD, 0, 0, 1, 0),
        encode_insn(OP_ADD, 0, 0, 2, 0),
        encode_insn(OP_ADD, 0, 0, 3, 0),
        encode_insn(OP_ADD, 0, 0, 4, 0),
        encode_insn(OP_ADD, 0, 0, 5, 0),
        encode_insn(OP_ADD, 0, 0, 6, 0),
        encode_insn(OP_ADD, 0, 0, 7, 0),
        encode_insn(OP_ADD, 0, 0, 8, 0),
        encode_insn(OP_ADD, 0, 0, 9, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    // fn call_sum10(base) -> sum10(base+0, base+1, ..., base+9):
    let caller_insns = vec![
        encode_insn(OP_ADD_IMM, 1, 0, 0, 0),
        encode_insn(OP_ADD_IMM, 2, 0, 0, 1),
        encode_insn(OP_ADD_IMM, 3, 0, 0, 2),
        encode_insn(OP_ADD_IMM, 4, 0, 0, 3),
        encode_insn(OP_ADD_IMM, 5, 0, 0, 4),
        encode_insn(OP_ADD_IMM, 6, 0, 0, 5),
        encode_insn(OP_ADD_IMM, 7, 0, 0, 6),
        encode_insn(OP_ADD_IMM, 8, 0, 0, 7),
        encode_insn(OP_ADD_IMM, 9, 0, 0, 8),
        encode_insn(OP_ADD_IMM, 10, 0, 0, 9),
        encode_insn(OP_CALL, 11, 1, 10, sum10_pc),
        encode_insn(OP_RET, 11, 0, 0, 0),
    ];

    // fn sum8(a0..a7) -> direct external 8-arg AAPCS64 call:
    let sum8_insns = vec![
        encode_insn(OP_ADD, 0, 0, 1, 0),
        encode_insn(OP_ADD, 0, 0, 2, 0),
        encode_insn(OP_ADD, 0, 0, 3, 0),
        encode_insn(OP_ADD, 0, 0, 4, 0),
        encode_insn(OP_ADD, 0, 0, 5, 0),
        encode_insn(OP_ADD, 0, 0, 6, 0),
        encode_insn(OP_ADD, 0, 0, 7, 0),
        encode_insn(OP_RET, 0, 0, 0, 0),
    ];

    let prog = make_program(vec![
        ("fib", 1, 8, fib_insns),
        ("sum10", 10, 10, sum10_insns),
        ("call_sum10", 1, 12, caller_insns),
        ("sum8", 8, 8, sum8_insns),
    ]);
    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();

    for n in [0, 1, 2, 5, 10, 20] {
        let expected = vm::execute(&prog, "fib", &[n]).unwrap();
        let got = jit.call("fib", &[n]).unwrap();
        assert_eq!(got, expected, "fib({}) mismatch", n);
    }
    assert_eq!(jit.call("fib", &[20]).unwrap(), 6765);

    let expected10 = vm::execute(&prog, "call_sum10", &[100]).unwrap();
    let got10 = jit.call("call_sum10", &[100]).unwrap();
    assert_eq!(got10, expected10);
    assert_eq!(got10, 1045);

    let expected8 = vm::execute(&prog, "sum8", &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let got8 = jit.call("sum8", &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    assert_eq!(got8, expected8);
    assert_eq!(got8, 36);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_jit_alloca_memory_and_high_registers() {
    // Tests OP_ALLOCA (including deterministic zero-init & >4096 byte alloca),
    // OP_STORE64/OP_LOAD64 (scaled + negative offset via shifted ptr),
    // OP_STORE_IDX64/OP_LOAD_IDX64, pointer passing to a helper fn, and r255 virtual reg!
    let helper_pc = 0i32;
    // fn read_pair(ptr: i64) -> *(ptr+8) + *(ptr+16)
    let helper_insns = vec![
        encode_insn(OP_LOAD64, 1, 0, 0, 8),
        encode_insn(OP_LOAD64, 2, 0, 0, 16),
        encode_insn(OP_ADD, 3, 1, 2, 0),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];

    // fn mem_test(val: i64) -> i64
    let mem_insns = vec![
        // Small alloca (64 bytes = 8 i64 slots, zero-initialized)
        encode_insn(OP_ALLOCA, 1, 0, 0, 64),
        // Check zero-initialized slot 5 before writing anything to it!
        encode_insn(OP_LOAD64, 2, 1, 0, 40),
        // Store via OP_STORE64 (scaled offsets 8 and 16)
        encode_insn(OP_STORE64, 1, 0, 0, 8),
        encode_insn(OP_ADD_IMM, 3, 0, 0, 100),
        encode_insn(OP_STORE64, 1, 3, 0, 16),
        // Pass stack pointer to helper function
        encode_insn(OP_MOV, 4, 1, 0, 0),
        encode_insn(OP_CALL, 5, 4, 1, helper_pc), // r5 = val + (val + 100)
        // Test OP_STORE_IDX64 and OP_LOAD_IDX64 at index 6
        encode_insn(OP_LOAD_IMM, 6, 0, 0, 6),
        encode_insn(OP_STORE_IDX64, 1, 6, 5, 0),
        encode_insn(OP_LOAD_IDX64, 7, 1, 6, 0),
        // Test negative offset OP_LOAD64/OP_STORE64 by advancing ptr +24 and loading [ptr - 16] == slot 1
        encode_insn(OP_ADD_IMM, 8, 1, 0, 24),
        encode_insn(OP_LOAD64, 9, 8, 0, -16), // should equal val!
        // Large alloca (> 4096 bytes -> 5000 bytes, aligned to 5008 bytes) + high virtual reg r255
        encode_insn(OP_ALLOCA, 250, 0, 0, 5000),
        encode_insn(OP_LOAD_IMM, 251, 0, 0, 600), // slot 600 = byte 4800
        encode_insn(OP_STORE_IDX64, 250, 251, 9, 0),
        encode_insn(OP_LOAD_IDX64, 255, 250, 251, 0),
        // Combine: r2 (must be 0) + r7 (2*val+100) + r255 (val) = 3*val + 100
        encode_insn(OP_ADD, 255, 255, 7, 0),
        encode_insn(OP_ADD, 255, 255, 2, 0),
        encode_insn(OP_RET, 255, 0, 0, 0),
    ];

    let prog = make_program(vec![("read_pair", 1, 4, helper_insns), ("mem_test", 1, 256, mem_insns)]);
    let jit = Arm64Backend::compile_cpu_reference(&prog).unwrap().into_jit().unwrap();

    for v in [0i64, 7, -42, 123456] {
        let expected = vm::execute(&prog, "mem_test", &[v]).unwrap();
        let got = jit.call("mem_test", &[v]).unwrap();
        assert_eq!(got, expected, "mem_test({}) mismatch", v);
        assert_eq!(got, 3 * v + 100);
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_jit_jnz_ret_void_zero_arg_and_large_unaligned_mem_offsets() {
    // fn void_fn() -> 0 (via OP_RET_VOID, 0 params)
    let void_pc = 0i32;
    let void_insns = vec![encode_insn(OP_RET_VOID, 0, 0, 0, 0)];

    // fn jnz_loop(n) -> counts down with OP_JNZ jumping back to fn_pc (local_pc 0!)
    let jnz_insns = vec![
        // pc 0 (fn_pc!): r0 = r0 - 1
        encode_insn(OP_ADD_IMM, 0, 0, 0, -1),
        // pc 1: r1 = r1 + 10 (r1 starts at 0 from caller? Wait: init r1 outside or pass r1 as param)
        encode_insn(OP_ADD_IMM, 1, 1, 0, 10),
        // pc 2: if r0 != 0 goto pc 0 (skips prologue!)
        encode_insn(OP_JNZ, 0, 0, 0, -2),
        // pc 3: call void_fn() -> r2 = 0
        encode_insn(OP_CALL, 2, 0, 0, void_pc),
        // pc 4: r1 = r1 + r2
        encode_insn(OP_ADD, 1, 1, 2, 0),
        // pc 5: return r1
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];

    // fn large_offset_mem(x) -> allocates 40000B, writes & reads at offset 36000 (>32760 slow path)
    // and unaligned offset +4 (slow path)
    let large_mem_insns = vec![
        encode_insn(OP_ALLOCA, 1, 0, 0, 40000),
        encode_insn(OP_STORE64, 1, 0, 0, 36000),
        encode_insn(OP_LOAD64, 2, 1, 0, 36000),
        encode_insn(OP_ADD_IMM, 3, 0, 0, 77),
        encode_insn(OP_STORE64, 1, 3, 0, 4),
        encode_insn(OP_LOAD64, 4, 1, 0, 4),
        encode_insn(OP_ADD, 5, 2, 4, 0),
        encode_insn(OP_RET, 5, 0, 0, 0),
    ];

    let prog = make_program(vec![
        ("void_fn", 0, 1, void_insns),
        ("jnz_loop", 2, 4, jnz_insns),
        ("large_offset_mem", 1, 6, large_mem_insns),
    ]);
    let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    assert!(!bin.disassemble_hex().is_empty());
    let jit = bin.into_jit().unwrap();

    assert_eq!(jit.call("void_fn", &[]).unwrap(), 0);
    assert_eq!(jit.call("jnz_loop", &[5, 0]).unwrap(), vm::execute(&prog, "jnz_loop", &[5, 0]).unwrap());
    assert_eq!(jit.call("jnz_loop", &[5, 0]).unwrap(), 50);

    let expected_mem = vm::execute(&prog, "large_offset_mem", &[123]).unwrap();
    assert_eq!(jit.call("large_offset_mem", &[123]).unwrap(), expected_mem);
    assert_eq!(expected_mem, 323);

    // Arity & unknown function error paths
    assert!(jit.call("void_fn", &[1]).is_err());
    assert!(jit.call("nonexistent", &[]).is_err());
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_jit_m3_opcodes_extern_load8_store8_rodata_and_io_capture() {
    let mut prog = make_program(vec![(
        "m3_all",
        1,
        16,
        vec![
            // Print rodata greeting via OP_RODATA_ADDR + BUILTIN_WRITE_STR
            encode_insn(OP_RODATA_ADDR, 1, 0, 0, 0),
            encode_insn(OP_LOAD_IMM, 2, 0, 0, 6),
            encode_insn(OP_EXTERN_CALL, 3, 1, 2, BUILTIN_WRITE_STR), // "hello:"
            encode_insn(OP_EXTERN_CALL, 3, 0, 1, BUILTIN_WRITE_I64), // arg0
            encode_insn(OP_EXTERN_CALL, 3, 0, 0, BUILTIN_WRITE_NL),
            // Stack buffer byte load/store (fast + slow + zero-extend 0xFE)
            encode_insn(OP_ALLOCA, 4, 0, 0, 5000),
            encode_insn(OP_LOAD_IMM, 5, 0, 0, 0x1FE), // truncated to 0xFE = 254 on STORE8
            encode_insn(OP_STORE8, 4, 5, 0, 7),       // fast path
            encode_insn(OP_LOAD8, 6, 4, 0, 7),        // must zero-extend to 254 (not -2!)
            encode_insn(OP_STORE8, 4, 5, 0, 4500),    // slow path >= 4096
            encode_insn(OP_ADD_IMM, 7, 4, 0, 4510),
            encode_insn(OP_LOAD8, 8, 7, 0, -10), // slow path negative -> 254
            // Heap alloc + realloc + dealloc
            encode_insn(OP_LOAD_IMM, 9, 0, 0, 32),
            encode_insn(OP_EXTERN_CALL, 10, 9, 1, BUILTIN_ALLOC),
            encode_insn(OP_STORE8, 10, 6, 0, 3),
            encode_insn(OP_MOV, 11, 10, 0, 0),
            encode_insn(OP_LOAD_IMM, 12, 0, 0, 32),
            encode_insn(OP_LOAD_IMM, 13, 0, 0, 96),
            encode_insn(OP_EXTERN_CALL, 10, 11, 3, BUILTIN_REALLOC),
            encode_insn(OP_LOAD8, 14, 10, 0, 3),  // preserved 254
            encode_insn(OP_LOAD8, 15, 10, 0, 80), // zero-initialized 0
            encode_insn(OP_EXTERN_CALL, 3, 10, 1, BUILTIN_DEALLOC),
            // Read rodata byte at offset 5 (':' = 58)
            encode_insn(OP_LOAD8, 11, 1, 0, 5),
            // Sum = 254 + 254 + 254 + 0 + 58 = 820
            encode_insn(OP_ADD, 6, 6, 8, 0),
            encode_insn(OP_ADD, 6, 6, 14, 0),
            encode_insn(OP_ADD, 6, 6, 15, 0),
            encode_insn(OP_ADD, 6, 6, 11, 0),
            encode_insn(OP_EXTERN_CALL, 3, 6, 1, BUILTIN_PRINT_I64),
            encode_insn(OP_RET, 6, 0, 0, 0),
        ],
    )]);
    prog.rodata = b"hello:".to_vec();

    let (vm_ret, vm_io) = vm::execute_with_io(&prog, "m3_all", &[-99]).unwrap();
    let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    let jit = Arm64Jit::from_binary(&bin).unwrap();
    let (jit_ret, jit_io) = jit.call_with_io("m3_all", &[-99]).unwrap();

    assert_eq!(vm_ret, 820);
    assert_eq!(jit_ret, vm_ret);
    assert_eq!(vm_io, "hello:-99\n820\n");
    assert_eq!(jit_io, vm_io);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_jit_m5_leaf12_shrink_wrap_cmp_jz_bounds_and_hi32_zero() {
    // 1. 12-reg LEAF_FAST function using r0..r11 (x0..x7, x12..x15), OP_LOAD_HI32(0),
    //    OP_LOAD_HI32(nonzero), OP_BOUNDS_CHK (imm<4096, imm>=4096, reg), and all 6 OP_CMP_JZ conds.
    let leaf12_insns = vec![
        encode_insn(OP_LOAD_IMM, 8, 0, 0, -1), // r8 = 0xFFFF_FFFF_FFFF_FFFF
        encode_insn(OP_LOAD_HI32, 8, 0, 0, 0), // r8 = 0x0000_0000_FFFF_FFFF (1-insn MOV Wd,Wd)
        encode_insn(OP_LOAD_IMM, 9, 0, 0, 0x1234_5678u32 as i32),
        encode_insn(OP_LOAD_HI32, 9, 0, 0, 0x0000_0001), // r9 = 0x0000_0001_1234_5678
        encode_insn(OP_ADD_IMM, 10, 0, 0, 100),          // r10 = a + 100
        encode_insn(OP_ADD_IMM, 11, 1, 0, 200),          // r11 = b + 200
        encode_insn(OP_BOUNDS_CHK, 0, 0, 1, 64),         // a <u 64 (imm < 4096)
        encode_insn(OP_BOUNDS_CHK, 0, 0, 1, 10000),      // a <u 10000 (imm >= 4096)
        encode_insn(OP_BOUNDS_CHK, 0, 10, 0, 0),         // a <u r10 (reg len)
        // Exercise CMP_JZ imm8 & reg across conditions: accumulate bitmask in r2
        encode_insn(OP_LOAD_IMM, 2, 0, 0, 0),
        encode_insn(OP_CMP_JZ, 0, 5, CMP_COND_EQ | CMP_FLAG_IMM8, 2),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 1),
        encode_insn(OP_CMP_JZ, 0, 5, CMP_COND_NE | CMP_FLAG_IMM8, 2),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 2),
        encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LT, 2),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 4),
        encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_LE, 2),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 8),
        encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_GT, 2),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 16),
        encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_GE, 2),
        encode_insn(OP_ADD_IMM, 2, 2, 0, 32),
        // Combine r8, r9, r10, r11, r2 so all 12 regs are live & checked
        encode_insn(OP_ADD, 3, 10, 11, 0),
        encode_insn(OP_ADD, 3, 3, 2, 0),
        encode_insn(OP_BIT_XOR, 3, 3, 8, 0),
        encode_insn(OP_BIT_XOR, 3, 3, 9, 0),
        encode_insn(OP_RET, 3, 0, 0, 0),
    ];

    // 2. Shrink-wrapped recursive function (fib): must set A64_FN_SHRINK_WRAP + A64_FN_NO_ALLOCA
    let shrink_pc = leaf12_insns.len() as i32;
    let shrink_fib = vec![
        encode_insn(OP_CMP_JZ, 0, 2, CMP_COND_LT | CMP_FLAG_IMM8, 2),
        encode_insn(OP_RET, 0, 0, 0, 0),
        encode_insn(OP_ADD_IMM, 2, 0, 0, -1),
        encode_insn(OP_CALL, 1, 2, 1, shrink_pc),
        encode_insn(OP_ADD_IMM, 3, 0, 0, -2),
        encode_insn(OP_CALL, 2, 3, 1, shrink_pc),
        encode_insn(OP_ADD, 1, 1, 2, 0),
        encode_insn(OP_RET, 1, 0, 0, 0),
    ];

    // 3. Spilled non-leaf function (>8 regs) exercising OP_LOAD_HI32(0), OP_BOUNDS_CHK, OP_CMP_JZ on spilled regs
    let spilled_caller = vec![
        encode_insn(OP_LOAD_IMM, 10, 0, 0, -1),
        encode_insn(OP_LOAD_HI32, 10, 0, 0, 0), // spilled r10 = 0xFFFF_FFFF
        encode_insn(OP_MOV, 11, 0, 0, 0),
        encode_insn(OP_BOUNDS_CHK, 11, 0, 1, 100),      // spilled idx <u 100
        encode_insn(OP_CMP_JZ, 11, 10, CMP_COND_LT, 2), // spilled vs spilled
        encode_insn(OP_ADD_IMM, 12, 11, 0, 1),
        encode_insn(OP_CALL, 13, 12, 1, shrink_pc), // fib(x + 1)
        encode_insn(OP_BIT_XOR, 13, 13, 10, 0),
        encode_insn(OP_RET, 13, 0, 0, 0),
    ];

    let prog = make_program(vec![
        ("leaf12", 2, 12, leaf12_insns),
        ("shrink_fib", 1, 4, shrink_fib),
        ("spilled_caller", 1, 14, spilled_caller),
    ]);
    let metas = build_fn_metas(&prog).unwrap();
    assert_ne!(metas[0].max_regs & A64_FN_LEAF_FAST, 0, "leaf12 must use LEAF_FAST");
    assert_ne!(metas[1].max_regs & A64_FN_SHRINK_WRAP, 0, "shrink_fib must use SHRINK_WRAP");
    assert_ne!(metas[1].max_regs & A64_FN_NO_ALLOCA, 0, "shrink_fib must use NO_ALLOCA");
    assert_eq!(metas[2].max_regs & A64_FN_LEAF_FAST, 0, "spilled_caller must NOT use LEAF_FAST");

    let bin = Arm64Backend::compile_cpu_reference(&prog).unwrap();
    let jit = bin.into_jit().unwrap();

    for &(a, b) in &[(0, 5), (5, 5), (5, 3), (12, 20), (63, 0)] {
        assert_eq!(
            jit.call("leaf12", &[a, b]).unwrap(),
            vm::execute(&prog, "leaf12", &[a, b]).unwrap(),
            "leaf12 mismatch at ({}, {})",
            a,
            b
        );
    }
    for n in [0, 1, 2, 6, 12] {
        assert_eq!(jit.call("shrink_fib", &[n]).unwrap(), vm::execute(&prog, "shrink_fib", &[n]).unwrap());
        assert_eq!(jit.call("spilled_caller", &[n]).unwrap(), vm::execute(&prog, "spilled_caller", &[n]).unwrap());
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_jit_m6_unsigned_and_f64_opcodes_and_nan_semantics() {
    let u64_ops = vec![
        encode_insn(OP_UDIV, 2, 0, 1, 0),
        encode_insn(OP_UMOD, 3, 0, 1, 0),
        encode_insn(OP_LOAD_IMM, 4, 0, 0, 1),
        encode_insn(OP_LSHR, 5, 0, 4, 0),
        encode_insn(OP_ULT, 6, 0, 1, 0),
        encode_insn(OP_ULE, 7, 0, 1, 0),
        encode_insn(OP_UGT, 8, 0, 1, 0),
        encode_insn(OP_UGE, 9, 0, 1, 0),
        encode_insn(OP_LOAD_IMM, 10, 0, 0, 0),
        encode_insn(OP_CMP_JZ, 0, 1, CMP_COND_GT | CMP_FLAG_UNSIGNED, 2),
        encode_insn(OP_ADD_IMM, 10, 10, 0, 100),
        encode_insn(OP_ADD, 2, 2, 3, 0),
        encode_insn(OP_BIT_XOR, 2, 2, 5, 0),
        encode_insn(OP_ADD, 2, 2, 6, 0),
        encode_insn(OP_ADD, 2, 2, 7, 0),
        encode_insn(OP_ADD, 2, 2, 8, 0),
        encode_insn(OP_ADD, 2, 2, 9, 0),
        encode_insn(OP_ADD, 2, 2, 10, 0),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];

    let f64_ops = vec![
        encode_insn(OP_FADD, 2, 0, 1, 0),
        encode_insn(OP_FSUB, 3, 0, 1, 0),
        encode_insn(OP_FMUL, 4, 2, 3, 0),
        encode_insn(OP_FABS, 4, 4, 0, 0),
        encode_insn(OP_FSQRT, 5, 4, 0, 0),
        encode_insn(OP_FNEG, 6, 5, 0, 0),
        encode_insn(OP_FDIV, 7, 6, 1, 0),
        encode_insn(OP_F64_TO_I64, 8, 7, 0, 0),
        encode_insn(OP_I64_TO_F64, 9, 8, 0, 0),
        encode_insn(OP_F64_TO_U64, 10, 5, 0, 0),
        encode_insn(OP_U64_TO_F64, 11, 10, 0, 0),
        encode_insn(OP_FADD, 2, 9, 11, 0),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];

    let f64_cmp_mask = vec![
        encode_insn(OP_FEQ, 2, 0, 1, 0),
        encode_insn(OP_FNE, 3, 0, 1, 0),
        encode_insn(OP_FLT, 4, 0, 1, 0),
        encode_insn(OP_FLE, 5, 0, 1, 0),
        encode_insn(OP_FGT, 6, 0, 1, 0),
        encode_insn(OP_FGE, 7, 0, 1, 0),
        encode_insn(OP_LOAD_IMM, 8, 0, 0, 1),
        encode_insn(OP_SHL, 3, 3, 8, 0),
        encode_insn(OP_LOAD_IMM, 8, 0, 0, 2),
        encode_insn(OP_SHL, 4, 4, 8, 0),
        encode_insn(OP_LOAD_IMM, 8, 0, 0, 3),
        encode_insn(OP_SHL, 5, 5, 8, 0),
        encode_insn(OP_LOAD_IMM, 8, 0, 0, 4),
        encode_insn(OP_SHL, 6, 6, 8, 0),
        encode_insn(OP_LOAD_IMM, 8, 0, 0, 5),
        encode_insn(OP_SHL, 7, 7, 8, 0),
        encode_insn(OP_BIT_OR, 2, 2, 3, 0),
        encode_insn(OP_BIT_OR, 2, 2, 4, 0),
        encode_insn(OP_BIT_OR, 2, 2, 5, 0),
        encode_insn(OP_BIT_OR, 2, 2, 6, 0),
        encode_insn(OP_BIT_OR, 2, 2, 7, 0),
        encode_insn(OP_RET, 2, 0, 0, 0),
    ];

    let print_u64 = vec![
        encode_insn(OP_EXTERN_CALL, 1, 0, 1, BUILTIN_WRITE_U64),
        encode_insn(OP_EXTERN_CALL, 1, 0, 0, BUILTIN_WRITE_NL),
        encode_insn(OP_RET_VOID, 0, 0, 0, 0),
    ];

    let prog = make_program(vec![
        ("u64_ops", 2, 11, u64_ops),
        ("f64_ops", 2, 12, f64_ops),
        ("f64_cmp_mask", 2, 9, f64_cmp_mask),
        ("print_u64", 1, 2, print_u64),
    ]);
    let opt_prog = crate::opt::optimize_cpu_reference(&prog);
    let bin = Arm64Backend::compile_cpu_reference(&opt_prog).unwrap();
    let jit = bin.into_jit().unwrap();

    for &(a, b) in
        &[(u64::MAX as i64, 10i64), (0x8000_0000_0000_0000u64 as i64, 3i64), (5i64, u64::MAX as i64), (42i64, 42i64)]
    {
        assert_eq!(
            jit.call("u64_ops", &[a, b]).unwrap(),
            vm::execute(&prog, "u64_ops", &[a, b]).unwrap(),
            "u64_ops mismatch at ({:#x}, {:#x})",
            a,
            b
        );
    }

    for &(a, b) in &[(5.0f64, 3.0f64), (-7.25, 2.5), (100.0, 0.5)] {
        let ab = a.to_bits() as i64;
        let bb = b.to_bits() as i64;
        assert_eq!(
            jit.call("f64_ops", &[ab, bb]).unwrap(),
            vm::execute(&prog, "f64_ops", &[ab, bb]).unwrap(),
            "f64_ops mismatch at ({}, {})",
            a,
            b
        );
    }

    let cases: &[(f64, f64, i64)] = &[
        (1.0, 2.0, 0b001110),
        (2.0, 2.0, 0b101001),
        (3.0, 2.0, 0b110010),
        (-0.0, 0.0, 0b101001),
        (f64::NAN, 1.0, 0b000010),
        (f64::NAN, f64::NAN, 0b000010),
        (1.0, f64::NAN, 0b000010),
        (f64::INFINITY, 1.0, 0b110010),
    ];
    for &(a, b, expected) in cases {
        let ab = a.to_bits() as i64;
        let bb = b.to_bits() as i64;
        assert_eq!(vm::execute(&prog, "f64_cmp_mask", &[ab, bb]).unwrap(), expected);
        assert_eq!(jit.call("f64_cmp_mask", &[ab, bb]).unwrap(), expected, "f64_cmp_mask({a}, {b})");
    }

    let (_, vm_io) = vm::execute_with_io(&prog, "print_u64", &[u64::MAX as i64]).unwrap();
    let (_, jit_io) = jit.call_with_io("print_u64", &[u64::MAX as i64]).unwrap();
    assert_eq!(vm_io, "18446744073709551615\n");
    assert_eq!(jit_io, "18446744073709551615\n");
}
