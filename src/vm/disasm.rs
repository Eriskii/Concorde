//! Flat 64-bit register MIR disassembler.

use crate::bytecode::*;
use crate::compiler::CompiledProgram;

pub fn disassemble(prog: &CompiledProgram) -> String {
    let mut out = String::new();
    for func in &prog.functions {
        out.push_str(&format!(
            "fn {} (id={}, pc={}, len={}, params={}, regs={}):\n",
            func.name, func.fn_id, func.pc, func.code_len, func.param_count, func.max_regs
        ));
        let start = func.pc as usize;
        let end = start + func.code_len as usize;
        for (i, &word) in prog.code[start..end].iter().enumerate() {
            let pc = start + i;
            let (op, a, b, c, imm) = decode_insn(word);
            let name = op_name(op);
            match op {
                OP_LOAD_IMM | OP_LOAD_HI32 | OP_ALLOCA | OP_RODATA_ADDR => {
                    out.push_str(&format!("  {:05}: {:12} r{}, {}\n", pc, name, a, imm));
                }
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR
                | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64 | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}\n", pc, name, a, b));
                }
                OP_ADD_IMM => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, {:+}\n", pc, name, a, b, imm));
                }
                OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM | OP_AND_MASK | OP_UDIV_IMM | OP_UMOD_IMM => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, #{}\n", pc, name, a, b, imm as u32));
                }
                OP_ADD_SHL => {
                    let sign = if ((imm as u32) & 0x100) != 0 { "-" } else { "+" };
                    let sh = (imm as u32) & 63;
                    out.push_str(&format!("  {:05}: {:12} r{}, r{} {} (r{} << #{})\n", pc, name, a, b, sign, c, sh));
                }
                OP_ROR_IMM => {
                    let wbits = if c != 0 { 32 } else { 64 };
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, #{} ({}b)\n", pc, name, a, b, imm, wbits));
                }
                OP_LOAD64 | OP_LOAD8 => {
                    out.push_str(&format!("  {:05}: {:12} r{}, [r{} {:+}]\n", pc, name, a, b, imm));
                }
                OP_STORE64 => {
                    out.push_str(&format!("  {:05}: {:12} [r{} {:+}], r{}\n", pc, name, a, imm, b));
                }
                OP_STORE8 => {
                    if c != 0 {
                        out.push_str(&format!("  {:05}: {:12} [r{} {:+}], #0\n", pc, name, a, imm));
                    } else {
                        out.push_str(&format!("  {:05}: {:12} [r{} {:+}], r{}\n", pc, name, a, imm, b));
                    }
                }
                OP_LOAD_IDX64 => {
                    out.push_str(&format!("  {:05}: {:12} r{}, [r{} + r{}*8]\n", pc, name, a, b, c));
                }
                OP_STORE_IDX64 => {
                    if imm != 0 {
                        out.push_str(&format!("  {:05}: {:12} [r{} + r{}*8], #0\n", pc, name, a, b));
                    } else {
                        out.push_str(&format!("  {:05}: {:12} [r{} + r{}*8], r{}\n", pc, name, a, b, c));
                    }
                }
                OP_LOAD_IDX8 => {
                    out.push_str(&format!("  {:05}: {:12} r{}, [r{} + r{}]\n", pc, name, a, b, c));
                }
                OP_STORE_IDX8 => {
                    if imm != 0 {
                        out.push_str(&format!("  {:05}: {:12} [r{} + r{}], #0\n", pc, name, a, b));
                    } else {
                        out.push_str(&format!("  {:05}: {:12} [r{} + r{}], r{}\n", pc, name, a, b, c));
                    }
                }
                OP_EXTERN_CALL => {
                    out.push_str(&format!(
                        "  {:05}: {:12} r{} = builtin:{}(base=r{}, argc={})\n",
                        pc, name, a, imm, b, c
                    ));
                }
                OP_TRAP => {
                    out.push_str(&format!("  {:05}: {:12} code={}\n", pc, name, imm));
                }
                OP_BOUNDS_CHK => {
                    if c != 0 {
                        out.push_str(&format!("  {:05}: {:12} r{} <u #{}\n", pc, name, a, imm));
                    } else {
                        out.push_str(&format!("  {:05}: {:12} r{} <u r{}\n", pc, name, a, b));
                    }
                }
                OP_CMP_JZ => {
                    let target = (pc as isize + imm as isize) as usize;
                    let cc = match c & 7 {
                        CMP_COND_EQ => "==",
                        CMP_COND_NE => "!=",
                        CMP_COND_LT => "<",
                        CMP_COND_GE => ">=",
                        CMP_COND_LE => "<=",
                        CMP_COND_GT => ">",
                        _ => "?",
                    };
                    if (c & CMP_FLAG_IMM8) != 0 {
                        if (c & CMP_FLAG_FLOAT) != 0 {
                            out.push_str(&format!(
                                "  {:05}: {:12} !(r{} {} #0.0) -> {:05} ({:+})\n",
                                pc, name, a, cc, target, imm
                            ));
                        } else {
                            let iv = if (c & CMP_FLAG_IMM_SH12) != 0 { (b as i64) << 12 } else { b as i64 };
                            out.push_str(&format!(
                                "  {:05}: {:12} !(r{} {} #{}) -> {:05} ({:+})\n",
                                pc, name, a, cc, iv, target, imm
                            ));
                        }
                    } else {
                        out.push_str(&format!(
                            "  {:05}: {:12} !(r{} {} r{}) -> {:05} ({:+})\n",
                            pc, name, a, cc, b, target, imm
                        ));
                    }
                }
                OP_TBZ => {
                    let target = (pc as isize + imm as isize) as usize;
                    let mnem = if c != 0 { "TBNZ" } else { "TBZ" };
                    out.push_str(&format!(
                        "  {:05}: {:12} r{}, #{}, -> {:05} ({:+})\n",
                        pc,
                        mnem,
                        a,
                        b & 63,
                        target,
                        imm
                    ));
                }
                OP_RET => {
                    out.push_str(&format!("  {:05}: {:12} r{}\n", pc, name, a));
                }
                OP_RET_VOID | OP_NOP => {
                    out.push_str(&format!("  {:05}: {:12}\n", pc, name));
                }
                OP_JMP => {
                    let target = (pc as isize + imm as isize) as usize;
                    out.push_str(&format!("  {:05}: {:12} -> {:05} ({:+})\n", pc, name, target, imm));
                }
                OP_JZ | OP_JNZ => {
                    let target = (pc as isize + imm as isize) as usize;
                    out.push_str(&format!("  {:05}: {:12} r{}, -> {:05} ({:+})\n", pc, name, a, target, imm));
                }
                OP_CALL => {
                    out.push_str(&format!(
                        "  {:05}: {:12} r{} = pc:{:05}(base=r{}, argc={})\n",
                        pc, name, a, imm as u32, b, c
                    ));
                }
                OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, r{}, r{}\n", pc, name, a, b, c, imm as u32 & 0xFF));
                }
                OP_CMP_SELECT => {
                    let u = imm as u32;
                    let lhs = u & 0xFF;
                    let rhs = (u >> 8) & 0xFF;
                    let fl = ((u >> 16) & 0xFF) as u8;
                    if (fl & CMP_FLAG_IMM8) != 0 {
                        let iv = if (fl & CMP_FLAG_IMM_SH12) != 0 { rhs << 12 } else { rhs };
                        out.push_str(&format!(
                            "  {:05}: {:12} r{}, r{}, r{}, (r{} fl={:#x} #{})\n",
                            pc, name, a, b, c, lhs, fl, iv
                        ));
                    } else {
                        out.push_str(&format!(
                            "  {:05}: {:12} r{}, r{}, r{}, (r{} fl={:#x} r{})\n",
                            pc, name, a, b, c, lhs, fl, rhs
                        ));
                    }
                }
                OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT => {
                    let wbits = if c != 0 { 32 } else { 64 };
                    out.push_str(&format!("  {:05}: {:12} r{}, r{} ({}b)\n", pc, name, a, b, wbits));
                }
                OP_LDP64 => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, [r{} {:+}]\n", pc, name, a, c, b, imm));
                }
                OP_STP64 => {
                    out.push_str(&format!("  {:05}: {:12} [r{} {:+}], r{}, r{}\n", pc, name, a, imm, b, c));
                }
                OP_XOR_SHIFT => {
                    let u = imm as u32;
                    let is32 = (u >> 8) & 1;
                    let sh = if is32 != 0 { u & 31 } else { u & 63 };
                    let st = match (u >> 6) & 3 {
                        0 => "LSL",
                        1 => "LSR",
                        2 => "ASR",
                        _ => "ROR",
                    };
                    let wb = if is32 != 0 { " (32b)" } else { "" };
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, r{} {} #{}{}\n", pc, name, a, b, c, st, sh, wb));
                }
                OP_CINC => {
                    let cond = if imm != 0 { "==0" } else { "!=0" };
                    out.push_str(&format!("  {:05}: {:12} r{}, r{} + (r{}{})\n", pc, name, a, b, c, cond));
                }
                OP_ADD | OP_SUB | OP_MUL | OP_BIT_AND | OP_BIT_OR | OP_BIT_XOR | OP_BIT_BIC if imm == 1 => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, r{} (32b)\n", pc, name, a, b, c));
                }
                _ => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, r{}\n", pc, name, a, b, c));
                }
            }
        }
    }
    out
}
