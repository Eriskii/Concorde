//! Fast 64-bit sliding-window register bytecode VM & disassembler.
//!
//! Calls require zero argument copying: the caller places arguments at `fp + arg_base`
//! and the callee's register frame starts directly at `new_fp = fp + arg_base`.
//!
//! 3-region linear memory map (uniform across `OP_LOAD64`, `OP_STORE64`, `OP_LOAD8`, `OP_STORE8`,
//! `OP_LOAD_IDX64`, and `OP_STORE_IDX64`):
//!   - `0x0000_1000..` : Frame stack (`OP_ALLOCA`, reclaimed on `OP_RET`)
//!   - `0x1000_0000..` : Read-only static data (`OP_RODATA_ADDR`, string & byte literals)
//!   - `0x2000_0000..` : Dynamic heap (`BUILTIN_ALLOC`, `BUILTIN_REALLOC`, `BUILTIN_DEALLOC`)

use std::fmt::Write as _;

use crate::bytecode::*;
use crate::compiler::CompiledProgram;

const STACK_MEM_BASE: usize = 0x0000_1000;
const RODATA_MEM_BASE: usize = 0x1000_0000;
const HEAP_MEM_BASE: usize = 0x2000_0000;

struct CallFrame {
    ret_pc: usize,
    old_fp: usize,
    old_sp: usize,
    dst_abs: usize,
}

pub fn execute(prog: &CompiledProgram, fn_name: &str, args: &[i64]) -> Result<i64, String> {
    let (val, _stdout) = execute_with_io(prog, fn_name, args)?;
    Ok(val)
}

pub fn execute_with_io(prog: &CompiledProgram, fn_name: &str, args: &[i64]) -> Result<(i64, String), String> {
    let &idx =
        prog.fn_by_name.get(fn_name).ok_or_else(|| format!("Function '{}' not found in compiled program", fn_name))?;
    let entry = &prog.functions[idx];
    if args.len() != entry.param_count as usize {
        return Err(format!("Function '{}' expects {} args, got {}", fn_name, entry.param_count, args.len()));
    }
    execute_at_pc_full(&prog.code, &prog.rodata, entry.pc as usize, args)
}

pub fn execute_at_pc(code: &[u64], entry_pc: usize, args: &[i64]) -> Result<i64, String> {
    let (val, _stdout) = execute_at_pc_full(code, &[], entry_pc, args)?;
    Ok(val)
}

#[inline]
fn resolve_read_slice<'a>(
    stack: &'a [u8],
    rodata: &'a [u8],
    heap: &'a [u8],
    addr: i64,
    len: usize,
    pc: usize,
) -> Result<&'a [u8], String> {
    if addr < STACK_MEM_BASE as i64 {
        return Err(format!("Runtime error: null/invalid memory load at addr {} (pc {})", addr, pc));
    }
    let a = addr as usize;
    if a >= HEAP_MEM_BASE {
        let off = a - HEAP_MEM_BASE;
        if off + len > heap.len() {
            return Err(format!(
                "Runtime error: out-of-bounds heap load at addr {:#x} (off {}, len {}, heap {}, pc {})",
                a,
                off,
                len,
                heap.len(),
                pc
            ));
        }
        Ok(&heap[off..off + len])
    } else if a >= RODATA_MEM_BASE {
        let off = a - RODATA_MEM_BASE;
        if off + len > rodata.len() {
            return Err(format!(
                "Runtime error: out-of-bounds rodata load at addr {:#x} (off {}, len {}, rodata {}, pc {})",
                a,
                off,
                len,
                rodata.len(),
                pc
            ));
        }
        Ok(&rodata[off..off + len])
    } else {
        let off = a - STACK_MEM_BASE;
        if off + len > stack.len() {
            return Err(format!(
                "Runtime error: out-of-bounds stack load at addr {:#x} (off {}, len {}, stack {}, pc {})",
                a,
                off,
                len,
                stack.len(),
                pc
            ));
        }
        Ok(&stack[off..off + len])
    }
}

#[inline]
fn resolve_write_slice<'a>(
    stack: &'a mut [u8],
    heap: &'a mut [u8],
    addr: i64,
    len: usize,
    pc: usize,
) -> Result<&'a mut [u8], String> {
    if addr < STACK_MEM_BASE as i64 {
        return Err(format!("Runtime error: null/invalid memory store at addr {} (pc {})", addr, pc));
    }
    let a = addr as usize;
    if a >= HEAP_MEM_BASE {
        let off = a - HEAP_MEM_BASE;
        if off + len > heap.len() {
            return Err(format!(
                "Runtime error: out-of-bounds heap store at addr {:#x} (off {}, len {}, heap {}, pc {})",
                a,
                off,
                len,
                heap.len(),
                pc
            ));
        }
        Ok(&mut heap[off..off + len])
    } else if a >= RODATA_MEM_BASE {
        Err(format!("Runtime error: write to read-only rodata at addr {:#x} (pc {})", a, pc))
    } else {
        let off = a - STACK_MEM_BASE;
        if off + len > stack.len() {
            return Err(format!(
                "Runtime error: out-of-bounds stack store at addr {:#x} (off {}, len {}, stack {}, pc {})",
                a,
                off,
                len,
                stack.len(),
                pc
            ));
        }
        Ok(&mut stack[off..off + len])
    }
}

pub fn execute_at_pc_full(code: &[u64], rodata: &[u8], entry_pc: usize, args: &[i64]) -> Result<(i64, String), String> {
    let mut regs = vec![0i64; 4096];
    for (i, &arg) in args.iter().enumerate() {
        regs[i] = arg;
    }

    let mut stack = vec![0u8; 64 * 1024];
    let mut sp: usize = 0;
    let mut heap: Vec<u8> = Vec::with_capacity(64 * 1024);
    let mut stdout = String::new();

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
            OP_RODATA_ADDR => {
                regs[fp + a] = (RODATA_MEM_BASE as i64).wrapping_add(imm as i64);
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
            OP_UDIV => {
                let rhs = regs[fp + c] as u64;
                if rhs == 0 {
                    return Err(format!("Runtime error: unsigned division by zero at pc {}", pc));
                }
                regs[fp + a] = ((regs[fp + b] as u64) / rhs) as i64;
                pc += 1;
            }
            OP_UMOD => {
                let rhs = regs[fp + c] as u64;
                if rhs == 0 {
                    return Err(format!("Runtime error: unsigned remainder by zero at pc {}", pc));
                }
                regs[fp + a] = ((regs[fp + b] as u64) % rhs) as i64;
                pc += 1;
            }
            OP_LSHR => {
                regs[fp + a] = ((regs[fp + b] as u64).wrapping_shr(regs[fp + c] as u32)) as i64;
                pc += 1;
            }
            OP_ULT => {
                regs[fp + a] = if (regs[fp + b] as u64) < (regs[fp + c] as u64) { 1 } else { 0 };
                pc += 1;
            }
            OP_ULE => {
                regs[fp + a] = if (regs[fp + b] as u64) <= (regs[fp + c] as u64) { 1 } else { 0 };
                pc += 1;
            }
            OP_UGT => {
                regs[fp + a] = if (regs[fp + b] as u64) > (regs[fp + c] as u64) { 1 } else { 0 };
                pc += 1;
            }
            OP_UGE => {
                regs[fp + a] = if (regs[fp + b] as u64) >= (regs[fp + c] as u64) { 1 } else { 0 };
                pc += 1;
            }
            OP_FADD => {
                let r = f64::from_bits(regs[fp + b] as u64) + f64::from_bits(regs[fp + c] as u64);
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FSUB => {
                let r = f64::from_bits(regs[fp + b] as u64) - f64::from_bits(regs[fp + c] as u64);
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FMUL => {
                let r = f64::from_bits(regs[fp + b] as u64) * f64::from_bits(regs[fp + c] as u64);
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FDIV => {
                let r = f64::from_bits(regs[fp + b] as u64) / f64::from_bits(regs[fp + c] as u64);
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FNEG => {
                let r = -f64::from_bits(regs[fp + b] as u64);
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FSQRT => {
                let r = f64::from_bits(regs[fp + b] as u64).sqrt();
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FABS => {
                let r = f64::from_bits(regs[fp + b] as u64).abs();
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FFLOOR => {
                let r = f64::from_bits(regs[fp + b] as u64).floor();
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FCEIL => {
                let r = f64::from_bits(regs[fp + b] as u64).ceil();
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FROUND => {
                let r = f64::from_bits(regs[fp + b] as u64).round();
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FTRUNC => {
                let r = f64::from_bits(regs[fp + b] as u64).trunc();
                regs[fp + a] = r.to_bits() as i64;
                pc += 1;
            }
            OP_FEQ => {
                let l = f64::from_bits(regs[fp + b] as u64);
                let r = f64::from_bits(regs[fp + c] as u64);
                regs[fp + a] = i64::from(l == r);
                pc += 1;
            }
            OP_FNE => {
                let l = f64::from_bits(regs[fp + b] as u64);
                let r = f64::from_bits(regs[fp + c] as u64);
                regs[fp + a] = i64::from(l != r);
                pc += 1;
            }
            OP_FLT => {
                let l = f64::from_bits(regs[fp + b] as u64);
                let r = f64::from_bits(regs[fp + c] as u64);
                regs[fp + a] = i64::from(l < r);
                pc += 1;
            }
            OP_FLE => {
                let l = f64::from_bits(regs[fp + b] as u64);
                let r = f64::from_bits(regs[fp + c] as u64);
                regs[fp + a] = i64::from(l <= r);
                pc += 1;
            }
            OP_FGT => {
                let l = f64::from_bits(regs[fp + b] as u64);
                let r = f64::from_bits(regs[fp + c] as u64);
                regs[fp + a] = i64::from(l > r);
                pc += 1;
            }
            OP_FGE => {
                let l = f64::from_bits(regs[fp + b] as u64);
                let r = f64::from_bits(regs[fp + c] as u64);
                regs[fp + a] = i64::from(l >= r);
                pc += 1;
            }
            OP_I64_TO_F64 => {
                regs[fp + a] = (regs[fp + b] as f64).to_bits() as i64;
                pc += 1;
            }
            OP_U64_TO_F64 => {
                regs[fp + a] = ((regs[fp + b] as u64) as f64).to_bits() as i64;
                pc += 1;
            }
            OP_F64_TO_I64 => {
                regs[fp + a] = f64::from_bits(regs[fp + b] as u64) as i64;
                pc += 1;
            }
            OP_F64_TO_U64 => {
                regs[fp + a] = (f64::from_bits(regs[fp + b] as u64) as u64) as i64;
                pc += 1;
            }
            OP_ALLOCA => {
                let raw_size = (imm.max(0) as usize).max(8);
                let aligned = (raw_size + 15) & !15;
                if sp + aligned > stack.len() {
                    stack.resize((sp + aligned).next_power_of_two().max(stack.len() * 2), 0);
                }
                let addr = (STACK_MEM_BASE + sp) as i64;
                stack[sp..sp + aligned].fill(0);
                sp += aligned;
                regs[fp + a] = addr;
                pc += 1;
            }
            OP_LOAD64 => {
                let addr = regs[fp + b].wrapping_add(imm as i64);
                let bytes = resolve_read_slice(&stack, rodata, &heap, addr, 8, pc)?;
                regs[fp + a] = i64::from_le_bytes(bytes.try_into().unwrap());
                pc += 1;
            }
            OP_STORE64 => {
                let addr = regs[fp + a].wrapping_add(imm as i64);
                let val = regs[fp + b];
                let bytes = resolve_write_slice(&mut stack, &mut heap, addr, 8, pc)?;
                bytes.copy_from_slice(&val.to_le_bytes());
                pc += 1;
            }
            OP_LOAD8 => {
                let addr = regs[fp + b].wrapping_add(imm as i64);
                let bytes = resolve_read_slice(&stack, rodata, &heap, addr, 1, pc)?;
                regs[fp + a] = bytes[0] as i64;
                pc += 1;
            }
            OP_STORE8 => {
                let addr = regs[fp + a].wrapping_add(imm as i64);
                let val = regs[fp + b] as u8;
                let bytes = resolve_write_slice(&mut stack, &mut heap, addr, 1, pc)?;
                bytes[0] = val;
                pc += 1;
            }
            OP_LOAD_IDX64 => {
                let addr = regs[fp + b].wrapping_add(regs[fp + c].wrapping_mul(8));
                let bytes = resolve_read_slice(&stack, rodata, &heap, addr, 8, pc)?;
                regs[fp + a] = i64::from_le_bytes(bytes.try_into().unwrap());
                pc += 1;
            }
            OP_STORE_IDX64 => {
                let addr = regs[fp + a].wrapping_add(regs[fp + b].wrapping_mul(8));
                let val = regs[fp + c];
                let bytes = resolve_write_slice(&mut stack, &mut heap, addr, 8, pc)?;
                bytes.copy_from_slice(&val.to_le_bytes());
                pc += 1;
            }
            OP_SHL_IMM => {
                regs[fp + a] = regs[fp + b].wrapping_shl((imm as u32) & 63);
                pc += 1;
            }
            OP_SHR_IMM => {
                regs[fp + a] = regs[fp + b].wrapping_shr((imm as u32) & 63);
                pc += 1;
            }
            OP_LSHR_IMM => {
                regs[fp + a] = ((regs[fp + b] as u64).wrapping_shr((imm as u32) & 63)) as i64;
                pc += 1;
            }
            OP_AND_MASK => {
                let k = (imm as u32).clamp(1, 63);
                let mask = (1u64 << k) - 1;
                regs[fp + a] = ((regs[fp + b] as u64) & mask) as i64;
                pc += 1;
            }
            OP_ROR_IMM => {
                if c != 0 {
                    regs[fp + a] = ((regs[fp + b] as u32).rotate_right((imm as u32) & 31)) as u64 as i64;
                } else {
                    regs[fp + a] = ((regs[fp + b] as u64).rotate_right((imm as u32) & 63)) as i64;
                }
                pc += 1;
            }
            OP_LOAD_IDX8 => {
                let addr = regs[fp + b].wrapping_add(regs[fp + c]);
                let bytes = resolve_read_slice(&stack, rodata, &heap, addr, 1, pc)?;
                regs[fp + a] = bytes[0] as i64;
                pc += 1;
            }
            OP_STORE_IDX8 => {
                let addr = regs[fp + a].wrapping_add(regs[fp + b]);
                let val = if imm != 0 { 0u8 } else { regs[fp + c] as u8 };
                let bytes = resolve_write_slice(&mut stack, &mut heap, addr, 1, pc)?;
                bytes[0] = val;
                pc += 1;
            }
            OP_MADD => {
                let d = (imm as u32 & 0xFF) as usize;
                regs[fp + a] = regs[fp + b].wrapping_mul(regs[fp + c]).wrapping_add(regs[fp + d]);
                pc += 1;
            }
            OP_MSUB => {
                let d = (imm as u32 & 0xFF) as usize;
                regs[fp + a] = regs[fp + d].wrapping_sub(regs[fp + b].wrapping_mul(regs[fp + c]));
                pc += 1;
            }
            OP_FMADD => {
                let d = (imm as u32 & 0xFF) as usize;
                let fb = f64::from_bits(regs[fp + b] as u64);
                let fc = f64::from_bits(regs[fp + c] as u64);
                let fd = f64::from_bits(regs[fp + d] as u64);
                regs[fp + a] = fb.mul_add(fc, fd).to_bits() as i64;
                pc += 1;
            }
            OP_SELECT => {
                let d = (imm as u32 & 0xFF) as usize;
                regs[fp + a] = if regs[fp + d] != 0 { regs[fp + b] } else { regs[fp + c] };
                pc += 1;
            }
            OP_CLZ => {
                regs[fp + a] = if c != 0 {
                    (regs[fp + b] as u32).leading_zeros() as i64
                } else {
                    (regs[fp + b] as u64).leading_zeros() as i64
                };
                pc += 1;
            }
            OP_CTZ => {
                regs[fp + a] = if c != 0 {
                    (regs[fp + b] as u32).trailing_zeros() as i64
                } else {
                    (regs[fp + b] as u64).trailing_zeros() as i64
                };
                pc += 1;
            }
            OP_BSWAP => {
                regs[fp + a] = if c != 0 {
                    (regs[fp + b] as u32).swap_bytes() as u64 as i64
                } else {
                    (regs[fp + b] as u64).swap_bytes() as i64
                };
                pc += 1;
            }
            OP_POPCNT => {
                regs[fp + a] = if c != 0 {
                    (regs[fp + b] as u32).count_ones() as i64
                } else {
                    (regs[fp + b] as u64).count_ones() as i64
                };
                pc += 1;
            }
            OP_CMP_SELECT => {
                let u = imm as u32;
                let lhs_r = (u & 0xFF) as usize;
                let rhs_b = ((u >> 8) & 0xFF) as usize;
                let flags = ((u >> 16) & 0xFF) as u8;
                let cc = flags & 7;
                let cond_true = if (flags & CMP_FLAG_FLOAT) != 0 {
                    let fa = f64::from_bits(regs[fp + lhs_r] as u64);
                    let fb = f64::from_bits(regs[fp + rhs_b] as u64);
                    match cc {
                        CMP_COND_EQ => fa == fb,
                        CMP_COND_NE => fa != fb,
                        CMP_COND_LT => fa < fb,
                        CMP_COND_GE => fa >= fb,
                        CMP_COND_LE => fa <= fb,
                        _ => fa > fb,
                    }
                } else {
                    let lhs = regs[fp + lhs_r];
                    let rhs = if (flags & CMP_FLAG_IMM8) != 0 {
                        if (flags & CMP_FLAG_IMM_SH12) != 0 { (rhs_b as i64) << 12 } else { rhs_b as i64 }
                    } else {
                        regs[fp + rhs_b]
                    };
                    if (flags & CMP_FLAG_UNSIGNED) != 0 {
                        let lu = lhs as u64;
                        let ru = rhs as u64;
                        match cc {
                            CMP_COND_EQ => lu == ru,
                            CMP_COND_NE => lu != ru,
                            CMP_COND_LT => lu < ru,
                            CMP_COND_GE => lu >= ru,
                            CMP_COND_LE => lu <= ru,
                            _ => lu > ru,
                        }
                    } else {
                        match cc {
                            CMP_COND_EQ => lhs == rhs,
                            CMP_COND_NE => lhs != rhs,
                            CMP_COND_LT => lhs < rhs,
                            CMP_COND_GE => lhs >= rhs,
                            CMP_COND_LE => lhs <= rhs,
                            _ => lhs > rhs,
                        }
                    }
                };
                regs[fp + a] = if cond_true { regs[fp + b] } else { regs[fp + c] };
                pc += 1;
            }
            OP_EXTERN_CALL => {
                let ret = match imm {
                    BUILTIN_PRINT_I64 => {
                        let v = regs[fp + b];
                        let _ = writeln!(stdout, "{}", v);
                        0
                    }
                    BUILTIN_WRITE_I64 => {
                        let v = regs[fp + b];
                        let _ = write!(stdout, "{}", v);
                        0
                    }
                    BUILTIN_WRITE_U64 => {
                        let v = regs[fp + b] as u64;
                        let _ = write!(stdout, "{}", v);
                        0
                    }
                    BUILTIN_WRITE_STR => {
                        let ptr = regs[fp + b];
                        let len = regs[fp + b + 1].max(0) as usize;
                        if len > 0 {
                            let bytes = resolve_read_slice(&stack, rodata, &heap, ptr, len, pc)?;
                            stdout.push_str(&String::from_utf8_lossy(bytes));
                        }
                        len as i64
                    }
                    BUILTIN_WRITE_NL => {
                        stdout.push('\n');
                        0
                    }
                    BUILTIN_ALLOC => {
                        let size = (regs[fp + b].max(0) as usize).max(16);
                        let aligned = (size + 15) & !15;
                        let off = heap.len();
                        heap.resize(off + aligned, 0);
                        (HEAP_MEM_BASE + off) as i64
                    }
                    BUILTIN_REALLOC => {
                        let old_ptr = regs[fp + b];
                        let old_size = regs[fp + b + 1].max(0) as usize;
                        let new_size = (regs[fp + b + 2].max(0) as usize).max(16);
                        let aligned = (new_size + 15) & !15;
                        let new_off = heap.len();
                        heap.resize(new_off + aligned, 0);
                        if old_ptr >= HEAP_MEM_BASE as i64 && old_size > 0 {
                            let copy_len = old_size.min(new_size);
                            let old_off = (old_ptr as usize) - HEAP_MEM_BASE;
                            if old_off + copy_len <= new_off {
                                heap.copy_within(old_off..old_off + copy_len, new_off);
                            }
                        }
                        (HEAP_MEM_BASE + new_off) as i64
                    }
                    BUILTIN_DEALLOC => 0,
                    BUILTIN_EXIT => {
                        let code = regs[fp + b];
                        return Ok((code, stdout));
                    }
                    other => {
                        return Err(format!("Unknown extern builtin id {} at pc {}", other, pc));
                    }
                };
                regs[fp + a] = ret;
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
            OP_BOUNDS_CHK => {
                let idx = regs[fp + a] as u64;
                let len = if c != 0 { imm as i64 as u64 } else { regs[fp + b] as u64 };
                if idx >= len {
                    return Err(format!("Runtime panic (index out of bounds, code {}) at pc {}", TRAP_BOUNDS, pc));
                }
                pc += 1;
            }
            OP_CMP_JZ => {
                let c_u8 = c as u8;
                let lhs = regs[fp + a];
                let rhs = if (c_u8 & CMP_FLAG_IMM8) != 0 {
                    if (c_u8 & CMP_FLAG_IMM_SH12) != 0 { (b as i64) << 12 } else { b as i64 }
                } else {
                    regs[fp + b]
                };
                let cond_true = if (c_u8 & CMP_FLAG_FLOAT) != 0 {
                    let fl = f64::from_bits(lhs as u64);
                    let fr = f64::from_bits(rhs as u64);
                    match c_u8 & 7 {
                        CMP_COND_EQ => fl == fr,
                        CMP_COND_NE => fl != fr,
                        CMP_COND_LT => fl < fr,
                        CMP_COND_GE => fl >= fr,
                        CMP_COND_LE => fl <= fr,
                        CMP_COND_GT => fl > fr,
                        _ => false,
                    }
                } else if (c_u8 & CMP_FLAG_UNSIGNED) != 0 {
                    let ul = lhs as u64;
                    let ur = rhs as u64;
                    match c_u8 & 7 {
                        CMP_COND_EQ => ul == ur,
                        CMP_COND_NE => ul != ur,
                        CMP_COND_LT => ul < ur,
                        CMP_COND_GE => ul >= ur,
                        CMP_COND_LE => ul <= ur,
                        CMP_COND_GT => ul > ur,
                        _ => false,
                    }
                } else {
                    match c_u8 & 7 {
                        CMP_COND_EQ => lhs == rhs,
                        CMP_COND_NE => lhs != rhs,
                        CMP_COND_LT => lhs < rhs,
                        CMP_COND_GE => lhs >= rhs,
                        CMP_COND_LE => lhs <= rhs,
                        CMP_COND_GT => lhs > rhs,
                        _ => false,
                    }
                };
                let take_jump = if (c_u8 & CMP_FLAG_JNZ) != 0 { cond_true } else { !cond_true };
                if take_jump {
                    pc = (pc as isize + imm as isize) as usize;
                } else {
                    pc += 1;
                }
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
                    return Ok((val, stdout));
                }
            }
            OP_RET_VOID => {
                if let Some(frame) = frames.pop() {
                    regs[frame.dst_abs] = 0;
                    fp = frame.old_fp;
                    sp = frame.old_sp;
                    pc = frame.ret_pc;
                } else {
                    return Ok((0, stdout));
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
                OP_LOAD64 | OP_LOAD8 => {
                    out.push_str(&format!("  {:05}: {:12} r{}, [r{} {:+}]\n", pc, name, a, b, imm));
                }
                OP_STORE64 | OP_STORE8 => {
                    out.push_str(&format!("  {:05}: {:12} [r{} {:+}], r{}\n", pc, name, a, imm, b));
                }
                OP_LOAD_IDX64 => {
                    out.push_str(&format!("  {:05}: {:12} r{}, [r{} + r{}*8]\n", pc, name, a, b, c));
                }
                OP_STORE_IDX64 => {
                    out.push_str(&format!("  {:05}: {:12} [r{} + r{}*8], r{}\n", pc, name, a, b, c));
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
                        let iv = if (c & CMP_FLAG_IMM_SH12) != 0 { (b as i64) << 12 } else { b as i64 };
                        out.push_str(&format!(
                            "  {:05}: {:12} !(r{} {} #{}) -> {:05} ({:+})\n",
                            pc, name, a, cc, iv, target, imm
                        ));
                    } else {
                        out.push_str(&format!(
                            "  {:05}: {:12} !(r{} {} r{}) -> {:05} ({:+})\n",
                            pc, name, a, cc, b, target, imm
                        ));
                    }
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
                _ => {
                    out.push_str(&format!("  {:05}: {:12} r{}, r{}, r{}\n", pc, name, a, b, c));
                }
            }
        }
    }
    out
}
