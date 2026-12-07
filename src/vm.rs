//! Fast 64-bit sliding-window register bytecode VM & disassembler.
//!
//! Calls require zero argument copying: the caller places arguments at `fp + arg_base`
//! and the callee's register frame starts directly at `new_fp = fp + arg_base`.
//! Linear stack memory (`mem`) supports `OP_ALLOCA`, `OP_LOAD64`, `OP_STORE64`,
//! `OP_LOAD_IDX64`, and `OP_STORE_IDX64` for structs, enums, arrays, slices, and references.

use crate::bytecode::*;
use crate::compiler::CompiledProgram;

/// Base address offset for VM stack memory so valid pointers are always non-zero.
const STACK_MEM_BASE: usize = 0x1000;

struct CallFrame {
    ret_pc: usize,
    old_fp: usize,
    old_sp: usize,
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

#[inline]
fn read_i64_mem(mem: &[u8], addr: i64, pc: usize) -> Result<i64, String> {
    if addr < STACK_MEM_BASE as i64 {
        return Err(format!("Runtime error: null/invalid memory load at addr {} (pc {})", addr, pc));
    }
    let off = (addr as usize) - STACK_MEM_BASE;
    if off + 8 > mem.len() {
        return Err(format!(
            "Runtime error: out-of-bounds memory load at addr {} (off {}, len {}, pc {})",
            addr,
            off,
            mem.len(),
            pc
        ));
    }
    let bytes: [u8; 8] = mem[off..off + 8].try_into().unwrap();
    Ok(i64::from_le_bytes(bytes))
}

#[inline]
fn write_i64_mem(mem: &mut [u8], addr: i64, val: i64, pc: usize) -> Result<(), String> {
    if addr < STACK_MEM_BASE as i64 {
        return Err(format!("Runtime error: null/invalid memory store at addr {} (pc {})", addr, pc));
    }
    let off = (addr as usize) - STACK_MEM_BASE;
    if off + 8 > mem.len() {
        return Err(format!(
            "Runtime error: out-of-bounds memory store at addr {} (off {}, len {}, pc {})",
            addr,
            off,
            mem.len(),
            pc
        ));
    }
    mem[off..off + 8].copy_from_slice(&val.to_le_bytes());
    Ok(())
}

pub fn execute_at_pc(code: &[u64], entry_pc: usize, args: &[i64]) -> Result<i64, String> {
    let mut regs = vec![0i64; 4096];
    for (i, &arg) in args.iter().enumerate() {
        regs[i] = arg;
    }

    let mut mem = vec![0u8; 64 * 1024];
    let mut sp: usize = 0;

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
            OP_ADD_IMM => {
                regs[fp + a] = regs[fp + b].wrapping_add(imm as i64);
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
            OP_BIT_NOT => {
                regs[fp + a] = !regs[fp + b];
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
            OP_ALLOCA => {
                let raw_size = (imm.max(0) as usize).max(8);
                let aligned = (raw_size + 15) & !15;
                if sp + aligned > mem.len() {
                    mem.resize((sp + aligned).next_power_of_two().max(mem.len() * 2), 0);
                }
                let addr = (STACK_MEM_BASE + sp) as i64;
                // Zero-initialize allocated stack memory for deterministic behavior.
                mem[sp..sp + aligned].fill(0);
                sp += aligned;
                regs[fp + a] = addr;
                pc += 1;
            }
            OP_LOAD64 => {
                let addr = regs[fp + b].wrapping_add(imm as i64);
                regs[fp + a] = read_i64_mem(&mem, addr, pc)?;
                pc += 1;
            }
            OP_STORE64 => {
                let addr = regs[fp + a].wrapping_add(imm as i64);
                let val = regs[fp + b];
                write_i64_mem(&mut mem, addr, val, pc)?;
                pc += 1;
            }
            OP_LOAD_IDX64 => {
                let addr = regs[fp + b].wrapping_add(regs[fp + c].wrapping_mul(8));
                regs[fp + a] = read_i64_mem(&mem, addr, pc)?;
                pc += 1;
            }
            OP_STORE_IDX64 => {
                let addr = regs[fp + a].wrapping_add(regs[fp + b].wrapping_mul(8));
                let val = regs[fp + c];
                write_i64_mem(&mut mem, addr, val, pc)?;
                pc += 1;
            }
            OP_TRAP => {
                let reason = match imm {
                    TRAP_BOUNDS => "index out of bounds",
                    TRAP_UNREACHABLE => "entered unreachable code / non-exhaustive match",
                    TRAP_DIV_ZERO => "division by zero",
                    _ => "runtime trap",
                };
                return Err(format!("Runtime panic ({}, code {}) at pc {}", reason, imm, pc));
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
                frames.push(CallFrame { ret_pc: pc + 1, old_fp: fp, old_sp: sp, dst_abs });
                fp = new_fp;
                pc = target_pc;
            }
            OP_RET => {
                let val = regs[fp + a];
                if let Some(frame) = frames.pop() {
                    regs[frame.dst_abs] = val;
                    fp = frame.old_fp;
                    sp = frame.old_sp;
                    pc = frame.ret_pc;
                } else {
                    return Ok(val);
                }
            }
            OP_RET_VOID => {
                if let Some(frame) = frames.pop() {
                    regs[frame.dst_abs] = 0;
                    fp = frame.old_fp;
                    sp = frame.old_sp;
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
                OP_LOAD_IMM | OP_LOAD_HI32 | OP_ALLOCA => {
                    out.push_str(&format!("  {:05}: {:12} r{}, {}\n", pc, name, a, imm));
                }
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}\n", pc, name, a, b));
                }
                OP_ADD_IMM => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, {:+}\n", pc, name, a, b, imm));
                }
                OP_LOAD64 => {
                    out.push_str(&format!("  {:05}: {:12} r{}, [r{} {:+}]\n", pc, name, a, b, imm));
                }
                OP_STORE64 => {
                    out.push_str(&format!("  {:05}: {:12} [r{} {:+}], r{}\n", pc, name, a, imm, b));
                }
                OP_LOAD_IDX64 => {
                    out.push_str(&format!("  {:05}: {:12} r{}, [r{} + r{}*8]\n", pc, name, a, b, c));
                }
                OP_STORE_IDX64 => {
                    out.push_str(&format!("  {:05}: {:12} [r{} + r{}*8], r{}\n", pc, name, a, b, c));
                }
                OP_TRAP => {
                    out.push_str(&format!("  {:05}: {:12} code={}\n", pc, name, imm));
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
                _ => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, r{}\n", pc, name, a, b, c));
                }
            }
        }
    }
    out
}
