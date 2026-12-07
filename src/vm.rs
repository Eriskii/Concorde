//! Fast 64-bit sliding-window register bytecode VM & disassembler.
//!
//! Calls require zero argument copying: the caller places arguments at `fp + arg_base`
//! and the callee's register frame starts directly at `new_fp = fp + arg_base`.

use crate::bytecode::*;
use crate::compiler::CompiledProgram;

struct CallFrame {
    ret_pc: usize,
    old_fp: usize,
    dst_abs: usize,
}

pub fn execute(prog: &CompiledProgram, fn_name: &str, args: &[i64]) -> Result<i64, String> {
    let &idx =
        prog.fn_by_name.get(fn_name).ok_or_else(|| format!("Function '{}' not found in compiled program", fn_name))?;
    let entry = &prog.functions[idx];
    if args.len() != entry.param_count as usize {
        return Err(format!("Function '{}' expects {} args, got {}", fn_name, entry.param_count, args.len()));
    }
    execute_at_pc(&prog.code, entry.pc as usize, args)
}

pub fn execute_at_pc(code: &[u64], entry_pc: usize, args: &[i64]) -> Result<i64, String> {
    let mut regs = vec![0i64; 4096];
    for (i, &arg) in args.iter().enumerate() {
        regs[i] = arg;
    }

    let mut frames: Vec<CallFrame> = Vec::with_capacity(256);
    let mut fp: usize = 0;
    let mut pc: usize = entry_pc;
    let code_len = code.len();

    while pc < code_len {
        let word = code[pc];
        let op = (word & 0xFF) as u8;
        let a = ((word >> 8) & 0xFF) as usize;
        let b = ((word >> 16) & 0xFF) as usize;
        let c = ((word >> 24) & 0xFF) as usize;
        let imm = (word >> 32) as u32 as i32;

        match op {
            OP_NOP => pc += 1,
            OP_LOAD_IMM => {
                regs[fp + a] = imm as i64;
                pc += 1;
            }
            OP_LOAD_HI32 => {
                let lo = (regs[fp + a] as u64) & 0xFFFF_FFFF;
                let hi = (imm as u32 as u64) << 32;
                regs[fp + a] = (lo | hi) as i64;
                pc += 1;
            }
            OP_MOV => {
                regs[fp + a] = regs[fp + b];
                pc += 1;
            }
            OP_ADD => {
                regs[fp + a] = regs[fp + b].wrapping_add(regs[fp + c]);
                pc += 1;
            }
            OP_SUB => {
                regs[fp + a] = regs[fp + b].wrapping_sub(regs[fp + c]);
                pc += 1;
            }
            OP_MUL => {
                regs[fp + a] = regs[fp + b].wrapping_mul(regs[fp + c]);
                pc += 1;
            }
            OP_DIV => {
                let rhs = regs[fp + c];
                if rhs == 0 {
                    return Err(format!("Runtime error: division by zero at pc {}", pc));
                }
                regs[fp + a] = regs[fp + b].wrapping_div(rhs);
                pc += 1;
            }
            OP_MOD => {
                let rhs = regs[fp + c];
                if rhs == 0 {
                    return Err(format!("Runtime error: remainder by zero at pc {}", pc));
                }
                regs[fp + a] = regs[fp + b].wrapping_rem(rhs);
                pc += 1;
            }
            OP_BIT_AND => {
                regs[fp + a] = regs[fp + b] & regs[fp + c];
                pc += 1;
            }
            OP_BIT_OR => {
                regs[fp + a] = regs[fp + b] | regs[fp + c];
                pc += 1;
            }
            OP_BIT_XOR => {
                regs[fp + a] = regs[fp + b] ^ regs[fp + c];
                pc += 1;
            }
            OP_SHL => {
                regs[fp + a] = regs[fp + b].wrapping_shl(regs[fp + c] as u32);
                pc += 1;
            }
            OP_SHR => {
                regs[fp + a] = regs[fp + b].wrapping_shr(regs[fp + c] as u32);
                pc += 1;
            }
            OP_NEG => {
                regs[fp + a] = regs[fp + b].wrapping_neg();
                pc += 1;
            }
            OP_NOT => {
                regs[fp + a] = if regs[fp + b] == 0 { 1 } else { 0 };
                pc += 1;
            }
            OP_BOOL_NORM => {
                regs[fp + a] = if regs[fp + b] != 0 { 1 } else { 0 };
                pc += 1;
            }
            OP_EQ => {
                regs[fp + a] = if regs[fp + b] == regs[fp + c] { 1 } else { 0 };
                pc += 1;
            }
            OP_NE => {
                regs[fp + a] = if regs[fp + b] != regs[fp + c] { 1 } else { 0 };
                pc += 1;
            }
            OP_LT => {
                regs[fp + a] = if regs[fp + b] < regs[fp + c] { 1 } else { 0 };
                pc += 1;
            }
            OP_LE => {
                regs[fp + a] = if regs[fp + b] <= regs[fp + c] { 1 } else { 0 };
                pc += 1;
            }
            OP_GT => {
                regs[fp + a] = if regs[fp + b] > regs[fp + c] { 1 } else { 0 };
                pc += 1;
            }
            OP_GE => {
                regs[fp + a] = if regs[fp + b] >= regs[fp + c] { 1 } else { 0 };
                pc += 1;
            }
            OP_JMP => {
                pc = (pc as isize + imm as isize) as usize;
            }
            OP_JZ => {
                if regs[fp + a] == 0 {
                    pc = (pc as isize + imm as isize) as usize;
                } else {
                    pc += 1;
                }
            }
            OP_JNZ => {
                if regs[fp + a] != 0 {
                    pc = (pc as isize + imm as isize) as usize;
                } else {
                    pc += 1;
                }
            }
            OP_CALL => {
                let target_pc = (imm as u32) as usize;
                let dst_abs = fp + a;
                let new_fp = fp + b;
                if new_fp + 256 > regs.len() {
                    regs.resize(new_fp + 4096, 0);
                }
                frames.push(CallFrame { ret_pc: pc + 1, old_fp: fp, dst_abs });
                fp = new_fp;
                pc = target_pc;
            }
            OP_RET => {
                let val = regs[fp + a];
                if let Some(frame) = frames.pop() {
                    regs[frame.dst_abs] = val;
                    fp = frame.old_fp;
                    pc = frame.ret_pc;
                } else {
                    return Ok(val);
                }
            }
            OP_RET_VOID => {
                if let Some(frame) = frames.pop() {
                    regs[frame.dst_abs] = 0;
                    fp = frame.old_fp;
                    pc = frame.ret_pc;
                } else {
                    return Ok(0);
                }
            }
            _ => {
                return Err(format!("Illegal opcode {} at pc {}", op, pc));
            }
        }
    }

    Err(format!("PC {} ran past end of bytecode ({})", pc, code_len))
}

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
                OP_LOAD_IMM | OP_LOAD_HI32 => {
                    out.push_str(&format!("  {:05}: {:10} r{}, {}\n", pc, name, a, imm));
                }
                OP_MOV | OP_NEG | OP_NOT | OP_BOOL_NORM => {
                    out.push_str(&format!("  {:05}: {:10} r{}, r{}\n", pc, name, a, b));
                }
                OP_RET => {
                    out.push_str(&format!("  {:05}: {:10} r{}\n", pc, name, a));
                }
                OP_RET_VOID | OP_NOP => {
                    out.push_str(&format!("  {:05}: {:10}\n", pc, name));
                }
                OP_JMP => {
                    let target = (pc as isize + imm as isize) as usize;
                    out.push_str(&format!("  {:05}: {:10} -> {:05} ({:+})\n", pc, name, target, imm));
                }
                OP_JZ | OP_JNZ => {
                    let target = (pc as isize + imm as isize) as usize;
                    out.push_str(&format!("  {:05}: {:10} r{}, -> {:05} ({:+})\n", pc, name, a, target, imm));
                }
                OP_CALL => {
                    out.push_str(&format!(
                        "  {:05}: {:10} r{} = pc:{:05}(base=r{}, argc={})\n",
                        pc, name, a, imm as u32, b, c
                    ));
                }
                _ => {
                    out.push_str(&format!("  {:05}: {:10} r{}, r{}, r{}\n", pc, name, a, b, c));
                }
            }
        }
    }
    out
}
