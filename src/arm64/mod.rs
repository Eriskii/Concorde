//! Native Apple Silicon ARM64 (AArch64) GPU machine-code backend & `MAP_JIT` executor (Track 3).
//!
//! Lowers flat 64-bit register MIR (`CompiledProgram`) into native Apple Silicon AArch64
//! machine code (`u32[]`) in 3 fully parallel Metal GPU passes with zero linker and zero LLVM:
//!   1. `arm64_measure_insns` (1 GPU thread / MIR insn) — exact AArch64 word count per MIR insn
//!   2. `scan::encode_scan_u32` (hardware-SIMD GPU prefix sum) — exact word offset of every insn & fn
//!   3. `arm64_emit_code` (1 GPU thread / MIR insn) — parallel code emission + exact B/BL relocations
//!
//! Executable code is loaded directly into macOS `MAP_JIT` memory with `pthread_jit_write_protect_np`
//! and `sys_icache_invalidate`, callable directly from Rust via Darwin AAPCS64 (`extern "C" fn`).

use std::collections::HashMap;
use std::time::Instant;

use crate::bytecode::*;
use crate::compiler::CompiledProgram;
use crate::metal::MetalContext;
use crate::scan::{self, SCAN_KERNELS, SHADER_SCAN};

const SHADER_COMMON: &str = include_str!("../shaders/common.metal");

/// Embedded Metal compute shader source for GPU-parallel ARM64 code generation.
/// Concatenated modular Metal compute shader source for GPU-parallel ARM64 code generation.
pub const SHADER_ARM64: &str = concat!(
    include_str!("../shaders/arm64/encode.metal"),
    "\n",
    include_str!("../shaders/arm64/frame.metal"),
    "\n",
    include_str!("../shaders/arm64/measure.metal"),
    "\n",
    include_str!("../shaders/arm64/emit_mem.metal"),
    "\n",
    include_str!("../shaders/arm64/emit.metal"),
);

/// Metal compute kernel names exported by `SHADER_ARM64`.
pub const ARM64_KERNELS: &[&str] = &["arm64_measure_insns", "arm64_emit_code"];

/// Maximum signed 26-bit branch reach in 32-bit instruction words (±128 MB), with headroom for runtime stubs.
const MAX_ARM64_WORDS: usize = 0x01FF_FF00;

/// Number of runtime builtins in the unified dispatch stub table (`BUILTIN_*` `0..=8`).
pub const RT_NUM_BUILTINS: u32 = 9;

/// Size of each builtin jump stub in 32-bit instruction words (4 words = 16 bytes).
pub const RT_STUB_WORDS: u32 = 4;

/// Total size of the builtin stub table in 32-bit instruction words (36 words = 144 bytes).
pub const RT_TABLE_WORDS: u32 = RT_NUM_BUILTINS * RT_STUB_WORDS;

/// Word offset of the 16-byte-aligned builtin stub table immediately following user code.
#[inline]
pub const fn rt_table_word(total_arm64_words: u32) -> u32 {
    (total_arm64_words + 3) & !3
}

/// Word offset of the 16-byte-aligned read-only data section immediately following the stub table.
#[inline]
pub const fn rodata_word(total_arm64_words: u32) -> u32 {
    rt_table_word(total_arm64_words) + RT_TABLE_WORDS
}

pub const A64_FN_LEAF_FAST: u32 = 0x8000_0000;
pub const A64_FN_NO_ALLOCA: u32 = 0x4000_0000;
pub const A64_FN_SHRINK_WRAP: u32 = 0x2000_0000;
pub const A64_FN_LEAF_20: u32 = 0x1000_0000;
pub const A64_FN_SCRATCH4: u32 = 0x0800_0000;
pub const A64_FN_CALLEE_HW_SHIFT: u32 = 23;
pub const A64_FN_SCRATCH_X0: u32 = 0x0040_0000;
pub const A64_FN_SHORT_TBZ: u32 = 0x0020_0000;
pub const A64_SHORT_FN_MAX: u32 = 16_384;

/// Per-function GPU metadata uploaded to `arm64_measure_insns` and `arm64_emit_code` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arm64FnMeta {
    pub pc: u32,
    pub code_len: u32,
    pub param_count: u32,
    pub max_regs: u32, // bits 0..15 = effective regs (1..256); bit 31 = A64_FN_LEAF_FAST
}

const _: () = {
    assert!(std::mem::size_of::<Arm64FnMeta>() == 16);
};

mod cpu_emit;
mod cpu_emit_mem;
mod cpu_frame;
mod cpu_measure;
pub mod enc;
mod jit;
#[cfg(test)]
mod tests;

pub use jit::Arm64Jit;

/// Per-function entry in a compiled native AArch64 binary.
#[derive(Debug, Clone)]
pub struct Arm64FnEntry {
    pub name: String,
    pub word_offset: u32,
    pub byte_offset: usize,
    pub param_count: u32,
    pub max_regs: u32,
}

/// Compiled native AArch64 machine code buffer, read-only data & symbol table produced by `Arm64Backend`.
#[derive(Debug, Clone)]
pub struct Arm64Binary {
    pub words: Vec<u32>,
    pub rodata: Vec<u8>,
    pub functions: HashMap<String, Arm64FnEntry>,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

impl Arm64Binary {
    pub fn word_count(&self) -> usize {
        self.words.len()
    }

    pub fn byte_len(&self) -> usize {
        self.words.len() * std::mem::size_of::<u32>()
    }

    /// Map this binary (with runtime builtin stubs and rodata) into Apple Silicon executable
    /// `MAP_JIT` memory and invalidate icache.
    pub fn into_jit(self) -> Result<Arm64Jit, String> {
        Arm64Jit::from_words_and_rodata(&self.words, &self.rodata, self.functions)
    }

    /// Format a compact hex + symbol dump of the emitted AArch64 words.
    pub fn disassemble_hex(&self) -> String {
        let mut entries: Vec<&Arm64FnEntry> = self.functions.values().collect();
        entries.sort_by_key(|e| e.word_offset);

        let mut out = String::new();
        for (idx, entry) in entries.iter().enumerate() {
            let start = entry.word_offset as usize;
            let end = if idx + 1 < entries.len() { entries[idx + 1].word_offset as usize } else { self.words.len() };
            out.push_str(&format!(
                "fn {} @ +0x{:06x} (word {}, params={}, regs={}):\n",
                entry.name, entry.byte_offset, entry.word_offset, entry.param_count, entry.max_regs
            ));
            for (i, &w) in self.words[start.min(self.words.len())..end.min(self.words.len())].iter().enumerate() {
                out.push_str(&format!("  +0x{:06x}: {:08x}\n", (start + i) * 4, w));
            }
        }
        out
    }
}

/// Metal GPU-parallel ARM64 code generation backend.
pub struct Arm64Backend {
    ctx: MetalContext,
}

impl Arm64Backend {
    /// Initialize a standalone Metal compute context with `scan.metal` and `arm64.metal`.
    pub fn new() -> Result<Self, String> {
        let mut kernels = Vec::with_capacity(SCAN_KERNELS.len() + ARM64_KERNELS.len());
        kernels.extend_from_slice(SCAN_KERNELS);
        kernels.extend_from_slice(ARM64_KERNELS);

        let ctx = MetalContext::new(
            &[("common.metal", SHADER_COMMON), ("scan.metal", SHADER_SCAN), ("arm64.metal", SHADER_ARM64)],
            &kernels,
        )?;
        Ok(Self { ctx })
    }

    pub fn ctx(&self) -> &MetalContext {
        &self.ctx
    }

    /// Lower an entire `CompiledProgram` into native AArch64 machine code completely on the Metal GPU.
    pub fn compile(&self, prog: &CompiledProgram) -> Result<Arm64Binary, String> {
        Self::compile_on_ctx(&self.ctx, prog)
    }

    /// Lower a `CompiledProgram` on any `MetalContext` that has `SCAN_KERNELS` and `ARM64_KERNELS` loaded.
    pub fn compile_on_ctx(ctx: &MetalContext, prog: &CompiledProgram) -> Result<Arm64Binary, String> {
        let wall_t0 = Instant::now();
        let total_insns = prog.code.len();
        if total_insns == 0 {
            return Ok(Arm64Binary {
                words: Vec::new(),
                rodata: prog.rodata.clone(),
                functions: HashMap::new(),
                gpu_ms: 0.0,
                wall_ms: wall_t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let fn_metas = build_fn_metas(prog)?;
        let num_fns = fn_metas.len();
        let num_fns_u32 = num_fns as u32;
        let total_insns_u32 = total_insns as u32;

        // Upload MIR instructions and sorted function metadata to unified memory.
        let mir_buf = ctx.upload_slice(&prog.code)?;
        let meta_buf = ctx.upload_slice(&fn_metas)?;
        let counts_buf = ctx.alloc_buffer::<u32>(total_insns)?;
        let offsets_buf = ctx.alloc_buffer::<u32>(total_insns)?;

        // Batch 1: Pass A (measure exact AArch64 word count/insn) + Pass B (SIMD exclusive prefix sum).
        let batch1 = ctx.begin_batch()?;
        batch1.bind_pipeline(ctx.pipeline("arm64_measure_insns"));
        batch1.set_buffer(0, &mir_buf);
        batch1.set_buffer(1, &meta_buf);
        batch1.set_buffer(2, &counts_buf);
        batch1.set_bytes(3, &num_fns_u32);
        batch1.set_bytes(4, &total_insns_u32);
        batch1.dispatch_threads(total_insns, SCAN_TG_SIZE);

        let scan_scratch = scan::encode_scan_u32(ctx, &batch1, &counts_buf, &offsets_buf, total_insns)?;
        let gpu_ms_1 = batch1.commit_and_wait()?;

        let total_arm64_words = scan::scan_u32_total(&scan_scratch) as usize;
        if total_arm64_words > MAX_ARM64_WORDS {
            return Err(format!(
                "ARM64 binary size ({} words) exceeds 26-bit PC-relative branch reach ({} words)",
                total_arm64_words, MAX_ARM64_WORDS
            ));
        }

        // Batch 2: Pass C (parallel AArch64 machine-code scatter + exact B/BL relocation).
        let words_buf = ctx.alloc_buffer::<u32>(total_arm64_words)?;
        let total_words_u32 = total_arm64_words as u32;

        let batch2 = ctx.begin_batch()?;
        batch2.bind_pipeline(ctx.pipeline("arm64_emit_code"));
        batch2.set_buffer(0, &mir_buf);
        batch2.set_buffer(1, &meta_buf);
        batch2.set_buffer(2, &offsets_buf);
        batch2.set_buffer(3, &words_buf);
        batch2.set_bytes(4, &num_fns_u32);
        batch2.set_bytes(5, &total_insns_u32);
        batch2.set_bytes(6, &total_words_u32);
        batch2.dispatch_threads(total_insns, SCAN_TG_SIZE);
        let gpu_ms_2 = batch2.commit_and_wait()?;

        // Zero-copy readback from unified memory.
        let words = words_buf.as_slice().to_vec();
        let offsets = offsets_buf.as_slice();
        let functions = build_fn_table(prog, offsets);

        Ok(Arm64Binary {
            words,
            rodata: prog.rodata.clone(),
            functions,
            gpu_ms: gpu_ms_1 + gpu_ms_2,
            wall_ms: wall_t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Exact 1:1 CPU reference mirror of the 3-pass GPU pipeline (`arm64_measure_insns` ->
    /// prefix sum -> `arm64_emit_code`) for offline differential verification and testing.
    pub fn compile_cpu_reference(prog: &CompiledProgram) -> Result<Arm64Binary, String> {
        let wall_t0 = Instant::now();
        let total_insns = prog.code.len();
        if total_insns == 0 {
            return Ok(Arm64Binary {
                words: Vec::new(),
                rodata: prog.rodata.clone(),
                functions: HashMap::new(),
                gpu_ms: 0.0,
                wall_ms: wall_t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let fn_metas = build_fn_metas(prog)?;

        // Pass A: measure exact AArch64 word count per MIR instruction.
        let mut counts = vec![0u32; total_insns];
        for gid in 0..total_insns {
            counts[gid] = cpu_measure::measure_insn(&prog.code, &fn_metas, gid);
        }

        // Pass B: exclusive prefix sum.
        let mut offsets = vec![0u32; total_insns];
        let mut acc = 0u32;
        for gid in 0..total_insns {
            offsets[gid] = acc;
            acc = acc.checked_add(counts[gid]).ok_or_else(|| "ARM64 word offset overflow".to_string())?;
        }
        let total_arm64_words = acc as usize;
        if total_arm64_words > MAX_ARM64_WORDS {
            return Err(format!(
                "ARM64 binary size ({} words) exceeds 26-bit PC-relative branch reach ({} words)",
                total_arm64_words, MAX_ARM64_WORDS
            ));
        }

        // Pass C: emit code & verify exact emitted word count matches Pass A for every single MIR insn.
        let mut words = vec![0u32; total_arm64_words];
        for gid in 0..total_insns {
            let start = offsets[gid] as usize;
            let end = cpu_emit::emit_insn(&prog.code, &fn_metas, &offsets, &mut words, gid);
            let emitted = (end - start) as u32;
            if emitted != counts[gid] {
                return Err(format!(
                    "Internal ARM64 measure/emit mismatch at MIR pc {}: measured {} words, emitted {} words",
                    gid, counts[gid], emitted
                ));
            }
        }

        let functions = build_fn_table(prog, &offsets);
        Ok(Arm64Binary {
            words,
            rodata: prog.rodata.clone(),
            functions,
            gpu_ms: 0.0,
            wall_ms: wall_t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Exact iterative backward dataflow liveness over a function's MIR to find `max(r + 1)` over all
/// virtual registers live across any `OP_CALL` or `OP_EXTERN_CALL`. Returns `None` if convergence
/// cap is exceeded (caller falls back to conservative callee-saved allocation).
fn compute_max_live_across_call(insns: &[u64]) -> Option<u32> {
    #[inline]
    fn set_r(bs: &mut [u64; 4], r: u8) {
        bs[(r >> 6) as usize] |= 1u64 << (r & 63);
    }
    #[inline]
    fn clr_r(bs: &mut [u64; 4], r: u8) {
        bs[(r >> 6) as usize] &= !(1u64 << (r & 63));
    }

    let len = insns.len();
    if len == 0 {
        return Some(0);
    }
    let mut live_in = vec![[0u64; 4]; len];
    let mut live_out = vec![[0u64; 4]; len];
    let max_iters = len.saturating_add(16).min(128);
    let mut converged = false;

    for _ in 0..max_iters {
        let mut changed = false;
        for i in (0..len).rev() {
            let w = insns[i];
            let (op, a, b, c, imm) = decode_insn(w);
            let mut out = [0u64; 4];
            if i + 1 < len && !matches!(op, OP_JMP | OP_RET | OP_RET_VOID | OP_TRAP) {
                for k in 0..4 {
                    out[k] |= live_in[i + 1][k];
                }
            }
            if matches!(op, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                let t = (i as i32) + imm;
                if t >= 0 && (t as usize) < len {
                    for k in 0..4 {
                        out[k] |= live_in[t as usize][k];
                    }
                }
            }

            let mut in_s = out;
            // Clear unconditionally defined register (OP_LOAD_HI32 is a read-modify-write, NOT a full def).
            if !matches!(
                op,
                OP_NOP
                    | OP_LOAD_HI32
                    | OP_JMP
                    | OP_JZ
                    | OP_JNZ
                    | OP_RET
                    | OP_RET_VOID
                    | OP_STORE64
                    | OP_STP64
                    | OP_STORE_IDX64
                    | OP_STORE8
                    | OP_BOUNDS_CHK
                    | OP_CMP_JZ
                    | OP_TBZ
                    | OP_TRAP
                    | OP_STORE_IDX8
            ) {
                clr_r(&mut in_s, a);
                if op == OP_LDP64 {
                    clr_r(&mut in_s, c);
                }
            }
            // Add used registers.
            match op {
                OP_NOP | OP_LOAD_IMM | OP_JMP | OP_RET_VOID | OP_ALLOCA | OP_RODATA_ADDR | OP_TRAP => {}
                OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_TBZ | OP_RET => set_r(&mut in_s, a),
                OP_MOV | OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD64 | OP_LDP64 | OP_LOAD8 | OP_ADD_IMM
                | OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC | OP_I64_TO_F64
                | OP_U64_TO_F64 | OP_F64_TO_I64 | OP_F64_TO_U64 | OP_SHL_IMM | OP_SHR_IMM | OP_LSHR_IMM
                | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM | OP_UMOD_IMM => {
                    set_r(&mut in_s, b)
                }
                OP_STORE64 => {
                    set_r(&mut in_s, a);
                    set_r(&mut in_s, b);
                }
                OP_STORE8 => {
                    set_r(&mut in_s, a);
                    if c == 0 {
                        set_r(&mut in_s, b);
                    }
                }
                OP_BOUNDS_CHK => {
                    set_r(&mut in_s, a);
                    if c == 0 {
                        set_r(&mut in_s, b);
                    }
                }
                OP_CMP_JZ => {
                    set_r(&mut in_s, a);
                    if (c & CMP_FLAG_IMM8) == 0 {
                        set_r(&mut in_s, b);
                    }
                }
                OP_STP64 => {
                    set_r(&mut in_s, a);
                    set_r(&mut in_s, b);
                    set_r(&mut in_s, c);
                }
                OP_STORE_IDX64 | OP_STORE_IDX8 => {
                    set_r(&mut in_s, a);
                    set_r(&mut in_s, b);
                    if imm == 0 {
                        set_r(&mut in_s, c);
                    }
                }
                OP_CALL | OP_EXTERN_CALL => {
                    for k in 0..(c as usize) {
                        if (b as usize) + k < 256 {
                            set_r(&mut in_s, ((b as usize) + k) as u8);
                        }
                    }
                }
                OP_MADD | OP_MSUB | OP_FMADD | OP_SELECT => {
                    set_r(&mut in_s, b);
                    set_r(&mut in_s, c);
                    set_r(&mut in_s, (imm as u32 & 0xFF) as u8);
                }
                OP_CMP_SELECT => {
                    let u = imm as u32;
                    let fl = ((u >> 16) & 0xFF) as u8;
                    set_r(&mut in_s, b);
                    set_r(&mut in_s, c);
                    set_r(&mut in_s, (u & 0xFF) as u8);
                    if (fl & CMP_FLAG_IMM8) == 0 {
                        set_r(&mut in_s, ((u >> 8) & 0xFF) as u8);
                    }
                }
                _ => {
                    set_r(&mut in_s, b);
                    set_r(&mut in_s, c);
                }
            }

            if out != live_out[i] || in_s != live_in[i] {
                live_out[i] = out;
                live_in[i] = in_s;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return None;
    }

    let mut cross = [0u64; 4];
    for i in 0..len {
        let (op, a, _, _, _) = decode_insn(insns[i]);
        if op == OP_CALL || op == OP_EXTERN_CALL {
            let mut after = live_out[i];
            clr_r(&mut after, a); // `a` is written AFTER the call returns
            for k in 0..4 {
                cross[k] |= after[k];
            }
        }
    }
    let mut highest_plus1 = 0u32;
    for word_i in (0..4).rev() {
        let bits = cross[word_i];
        if bits != 0 {
            highest_plus1 = (word_i as u32) * 64 + (64 - bits.leading_zeros());
            break;
        }
    }
    Some(highest_plus1)
}

pub fn build_fn_metas(prog: &CompiledProgram) -> Result<Vec<Arm64FnMeta>, String> {
    if prog.functions.is_empty() {
        return Err("CompiledProgram has no function metadata (use compile(), not compile_fast_bench())".to_string());
    }
    let total_insns = prog.code.len() as u32;
    let mut metas: Vec<Arm64FnMeta> = Vec::with_capacity(prog.functions.len());
    for f in &prog.functions {
        if f.code_len == 0 {
            continue;
        }
        if f.param_count > 256 {
            return Err(format!("Function '{}' has {} parameters (max 256 virtual registers)", f.name, f.param_count));
        }
        if f.pc.saturating_add(f.code_len) > total_insns {
            return Err(format!(
                "Function '{}' MIR range {}..{} exceeds bytecode length {}",
                f.name,
                f.pc,
                f.pc.saturating_add(f.code_len),
                total_insns
            ));
        }
        let start = f.pc as usize;
        let end = start + f.code_len as usize;
        let mut max_used_plus1: u32 = f.param_count;
        let mut has_call = false;
        let mut max_call_argc: u32 = 0;
        let mut has_alloca = false;
        let mut fp_used_mask: u32 = 0;
        let mut int_used_mask: u32 = 0;
        let bit20 = |r: u32| -> u32 { if r < 20 { 1u32 << r } else { 0 } };
        for &word in &prog.code[start..end] {
            let (op, a, b, c, _imm) = decode_insn(word);
            let a_u = a as u32;
            let b_u = b as u32;
            let c_u = c as u32;
            match op {
                OP_NOP | OP_JMP | OP_RET_VOID | OP_TRAP => {}
                OP_LOAD_IMM | OP_RET => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                }
                OP_LOAD_HI32 | OP_JZ | OP_JNZ | OP_TBZ | OP_RODATA_ADDR => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    int_used_mask |= bit20(a_u);
                }
                OP_ALLOCA => {
                    has_alloca = true;
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    int_used_mask |= bit20(a_u);
                }
                OP_MOV => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                }
                OP_LOAD64 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    int_used_mask |= bit20(b_u);
                }
                OP_STORE64 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    int_used_mask |= bit20(a_u);
                }
                OP_LDP64 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1);
                    int_used_mask |= bit20(b_u);
                }
                OP_STP64 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1);
                    int_used_mask |= bit20(a_u);
                }
                OP_FNEG | OP_FSQRT | OP_FABS | OP_FFLOOR | OP_FCEIL | OP_FROUND | OP_FTRUNC => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    fp_used_mask |= bit20(a_u) | bit20(b_u);
                }
                OP_I64_TO_F64 | OP_U64_TO_F64 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    fp_used_mask |= bit20(a_u);
                    int_used_mask |= bit20(b_u);
                }
                OP_F64_TO_I64 | OP_F64_TO_U64 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    int_used_mask |= bit20(a_u);
                    fp_used_mask |= bit20(b_u);
                }
                OP_FADD | OP_FSUB | OP_FMUL | OP_FDIV => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1);
                    fp_used_mask |= bit20(a_u) | bit20(b_u) | bit20(c_u);
                }
                OP_FMADD => {
                    let d_u = (_imm as u32) & 0xFF;
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1).max(d_u + 1);
                    fp_used_mask |= bit20(a_u) | bit20(b_u) | bit20(c_u) | bit20(d_u);
                }
                OP_MADD | OP_MSUB => {
                    let d_u = (_imm as u32) & 0xFF;
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1).max(d_u + 1);
                    int_used_mask |= bit20(a_u) | bit20(b_u) | bit20(c_u) | bit20(d_u);
                }
                OP_SELECT => {
                    let d_u = (_imm as u32) & 0xFF;
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1).max(d_u + 1);
                    // Only condition `d` is strictly integer; `a, b, c` stay FP-neutral (like OP_MOV) so
                    // pure-FP selects emit hardware `FCSEL Dd, Dn, Dm, NE` with zero GPR transfers!
                    int_used_mask |= bit20(d_u);
                }
                OP_CMP_SELECT => {
                    let u = _imm as u32;
                    let lhs_u = u & 0xFF;
                    let rhs_u = (u >> 8) & 0xFF;
                    let fl = ((u >> 16) & 0xFF) as u8;
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1).max(lhs_u + 1);
                    if (fl & CMP_FLAG_FLOAT) != 0 {
                        fp_used_mask |= bit20(lhs_u);
                        if (fl & CMP_FLAG_IMM8) == 0 {
                            max_used_plus1 = max_used_plus1.max(rhs_u + 1);
                            fp_used_mask |= bit20(rhs_u);
                        }
                    } else {
                        int_used_mask |= bit20(lhs_u);
                        if (fl & CMP_FLAG_IMM8) == 0 {
                            max_used_plus1 = max_used_plus1.max(rhs_u + 1);
                            int_used_mask |= bit20(rhs_u);
                        }
                    }
                }
                OP_FEQ | OP_FNE | OP_FLT | OP_FLE | OP_FGT | OP_FGE => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1);
                    int_used_mask |= bit20(a_u);
                    fp_used_mask |= bit20(b_u) | bit20(c_u);
                }
                OP_NEG | OP_NOT | OP_BIT_NOT | OP_BOOL_NORM | OP_LOAD8 | OP_ADD_IMM | OP_SHL_IMM | OP_SHR_IMM
                | OP_LSHR_IMM | OP_AND_MASK | OP_ROR_IMM | OP_CLZ | OP_CTZ | OP_BSWAP | OP_POPCNT | OP_UDIV_IMM
                | OP_UMOD_IMM => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    int_used_mask |= bit20(a_u) | bit20(b_u);
                }
                OP_STORE8 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    int_used_mask |= bit20(a_u);
                    if c == 0 {
                        max_used_plus1 = max_used_plus1.max(b_u + 1);
                        int_used_mask |= bit20(b_u);
                    }
                }
                OP_STORE_IDX64 | OP_STORE_IDX8 => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1);
                    int_used_mask |= bit20(a_u) | bit20(b_u);
                    if _imm == 0 {
                        max_used_plus1 = max_used_plus1.max(c_u + 1);
                        int_used_mask |= bit20(c_u);
                    }
                }
                OP_BOUNDS_CHK => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    int_used_mask |= bit20(a_u);
                    if c == 0 {
                        max_used_plus1 = max_used_plus1.max(b_u + 1);
                        int_used_mask |= bit20(b_u);
                    }
                }
                OP_CMP_JZ => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    if (c & CMP_FLAG_FLOAT) != 0 {
                        fp_used_mask |= bit20(a_u);
                        if (c & CMP_FLAG_IMM8) == 0 {
                            max_used_plus1 = max_used_plus1.max(b_u + 1);
                            fp_used_mask |= bit20(b_u);
                        }
                    } else {
                        int_used_mask |= bit20(a_u);
                        if (c & CMP_FLAG_IMM8) == 0 {
                            max_used_plus1 = max_used_plus1.max(b_u + 1);
                            int_used_mask |= bit20(b_u);
                        }
                    }
                }
                OP_CALL | OP_EXTERN_CALL => {
                    has_call = true;
                    max_call_argc = max_call_argc.max(c_u);
                    max_used_plus1 = max_used_plus1.max(a_u + 1);
                    int_used_mask |= bit20(a_u);
                    if c_u > 0 {
                        max_used_plus1 = max_used_plus1.max(b_u + c_u);
                        for k in 0..c_u {
                            int_used_mask |= bit20(b_u + k);
                        }
                    }
                }
                _ => {
                    max_used_plus1 = max_used_plus1.max(a_u + 1).max(b_u + 1).max(c_u + 1);
                    int_used_mask |= bit20(a_u) | bit20(b_u) | bit20(c_u);
                }
            }
        }
        let eff_regs = f.max_regs.max(f.param_count).max(max_used_plus1).clamp(1, 256);
        let mut flags = 0u32;
        if !has_call && !has_alloca && eff_regs <= 15 && f.param_count <= 8 {
            flags |= A64_FN_LEAF_FAST;
        } else if !has_call && f.param_count <= 8 {
            flags |= A64_FN_LEAF_20;
        } else if has_call && f.param_count <= 8 && (end - start) <= 4096 {
            if let Some(highest_cross) = compute_max_live_across_call(&prog.code[start..end]) {
                if highest_cross <= 10 {
                    let callee_hw = highest_cross.max(f.param_count.saturating_sub(7)).min(eff_regs);
                    if callee_hw <= 9 || eff_regs <= callee_hw + 7 {
                        flags |= A64_FN_SCRATCH4 | (callee_hw << A64_FN_CALLEE_HW_SHIFT);
                        if max_call_argc <= 1 {
                            flags |= A64_FN_SCRATCH_X0;
                        }
                    }
                }
            }
        }
        if !has_alloca {
            flags |= A64_FN_NO_ALLOCA;
        }
        if f.code_len <= 640 && max_call_argc <= 8 && f.param_count <= 8 {
            flags |= A64_FN_SHORT_TBZ;
        }
        // Promote pure-FP non-param virtual registers directly into zero-prologue caller-saved hardware
        // `d`-registers (`d2..d7, d16..d29`), packed into `param_count >> 9`.
        // Safe for leaf functions (`LEAF_FAST` / `LEAF_23`) AND non-leaf `SCRATCH7` registers strictly
        // above `callee_hw` (proven dead across every `OP_CALL` / `OP_EXTERN_CALL`!).
        let mut fp_mask = 0u32;
        if (flags & (A64_FN_LEAF_FAST | A64_FN_LEAF_20)) != 0 {
            let lim = if (flags & A64_FN_LEAF_FAST) != 0 { eff_regs.min(15) } else { eff_regs.min(20) };
            let pure_fp = fp_used_mask & !int_used_mask;
            for r in f.param_count..lim {
                if ((pure_fp >> r) & 1) != 0 {
                    fp_mask |= 1u32 << r;
                }
            }
        } else if (flags & A64_FN_SCRATCH4) != 0 {
            let callee_hw = ((flags >> A64_FN_CALLEE_HW_SHIFT) & 0xF).min(10);
            let lo = f.param_count.max(callee_hw);
            let lim = eff_regs.min(20);
            let pure_fp = fp_used_mask & !int_used_mask;
            for r in lo..lim {
                if ((pure_fp >> r) & 1) != 0 {
                    fp_mask |= 1u32 << r;
                }
            }
        }
        // Early-exit shrink-wrapping: if insn 0 is `CMP_JZ(param, param/#imm) -> +2` and insn 1 is
        // `RET param` / `RET_VOID`, and no other branch targets insns 0..=1, run insns 0..1 on
        // incoming `x0..x7` BEFORE saving any registers or touching `sp`! Internal branches targeting
        // insn 2 skip the prologue (just like internal branches targeting insn 0 normally do).
        if (flags & A64_FN_LEAF_FAST) == 0 && f.code_len >= 3 && f.param_count <= 8 {
            let (op0, a0, b0, c0, imm0) = decode_insn(prog.code[start]);
            let (op1, a1, _, _, _) = decode_insn(prog.code[start + 1]);
            let p_lim = f.param_count as u8;
            let guard_ok = op0 == OP_CMP_JZ
                && (c0 & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) == 0
                && imm0 == 2
                && a0 < p_lim
                && ((c0 & CMP_FLAG_IMM8) != 0 || b0 < p_lim);
            let ret_ok = (op1 == OP_RET && a1 < p_lim) || op1 == OP_RET_VOID;
            if guard_ok && ret_ok {
                let mut inner_jump_hits_head = false;
                for i in 1..(f.code_len as usize) {
                    let (jop, _, _, _, jimm) = decode_insn(prog.code[start + i]);
                    if matches!(jop, OP_JMP | OP_JZ | OP_JNZ | OP_CMP_JZ | OP_TBZ) {
                        let t = (i as i32) + jimm;
                        if (0..=1).contains(&t) {
                            inner_jump_hits_head = true;
                            break;
                        }
                    }
                }
                if !inner_jump_hits_head {
                    flags |= A64_FN_SHRINK_WRAP;
                }
            }
        }
        metas.push(Arm64FnMeta {
            pc: f.pc,
            code_len: f.code_len,
            param_count: (f.param_count & 0x1FF) | (fp_mask << 9),
            max_regs: eff_regs | flags,
        });
    }
    metas.sort_by_key(|m| m.pc);
    Ok(metas)
}

fn build_fn_table(prog: &CompiledProgram, offsets: &[u32]) -> HashMap<String, Arm64FnEntry> {
    let mut functions = HashMap::with_capacity(prog.functions.len());
    for f in &prog.functions {
        let word_offset = if (f.pc as usize) < offsets.len() { offsets[f.pc as usize] } else { 0 };
        functions.insert(
            f.name.clone(),
            Arm64FnEntry {
                name: f.name.clone(),
                word_offset,
                byte_offset: (word_offset as usize) * 4,
                param_count: f.param_count,
                max_regs: f.max_regs,
            },
        );
    }
    functions
}
