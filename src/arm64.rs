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

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::io::Write as _;
use std::time::Instant;

use crate::bytecode::*;
use crate::compiler::CompiledProgram;
use crate::metal::MetalContext;
use crate::scan::{self, SCAN_KERNELS, SHADER_SCAN};

const SHADER_COMMON: &str = include_str!("shaders/common.metal");

/// Embedded Metal compute shader source for GPU-parallel ARM64 code generation.
pub const SHADER_ARM64: &str = include_str!("shaders/arm64.metal");

/// Metal compute kernel names exported by `SHADER_ARM64`.
pub const ARM64_KERNELS: &[&str] = &["arm64_measure_insns", "arm64_emit_code"];

/// Maximum signed 26-bit branch reach in 32-bit instruction words (±128 MB), with headroom for runtime stubs.
const MAX_ARM64_WORDS: usize = 0x01FF_FF00;

/// Number of runtime builtins in the unified dispatch stub table (`BUILTIN_*` `0..=7`).
pub const RT_NUM_BUILTINS: u32 = 8;

/// Size of each builtin jump stub in 32-bit instruction words (4 words = 16 bytes).
pub const RT_STUB_WORDS: u32 = 4;

/// Total size of the builtin stub table in 32-bit instruction words (32 words = 128 bytes).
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

/// Per-function GPU metadata uploaded to `arm64_measure_insns` and `arm64_emit_code` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arm64FnMeta {
    pub pc: u32,
    pub code_len: u32,
    pub param_count: u32,
    pub max_regs: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Arm64FnMeta>() == 16);
};

/// Pure-Rust AArch64 machine-word encoders mirroring `src/shaders/arm64.metal` 1:1.
#[allow(dead_code)]
pub mod enc {
    pub const COND_EQ: u32 = 0x0;
    pub const COND_NE: u32 = 0x1;
    pub const COND_CS: u32 = 0x2; // carry set / unsigned >= (HS)
    pub const COND_LO: u32 = 0x3; // unsigned < (CC)
    pub const COND_GE: u32 = 0xA; // signed >=
    pub const COND_LT: u32 = 0xB; // signed <
    pub const COND_GT: u32 = 0xC; // signed >
    pub const COND_LE: u32 = 0xD; // signed <=

    #[inline]
    pub const fn stp_off(rt1: u32, rt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0xA900_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    #[inline]
    pub const fn ldp_off(rt1: u32, rt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0xA940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    #[inline]
    pub const fn stp_d_off(dt1: u32, dt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0x6D00_0000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt1 & 31)
    }

    #[inline]
    pub const fn ldp_d_off(dt1: u32, dt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0x6D40_0000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt1 & 31)
    }

    #[inline]
    pub const fn stp_pre(rt1: u32, rt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0xA980_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    #[inline]
    pub const fn stp_post(rt1: u32, rt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0xA880_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    #[inline]
    pub const fn ldp_post(rt1: u32, rt2: u32, rn: u32, slot_off: i32) -> u32 {
        let imm7 = (slot_off as u32) & 0x7F;
        0xA8C0_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    #[inline]
    pub const fn str_uoff(rt: u32, rn: u32, slot: u32) -> u32 {
        0xF900_0000 | ((slot & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn ldr_uoff(rt: u32, rn: u32, slot: u32) -> u32 {
        0xF940_0000 | ((slot & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn strb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
        0x3900_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn ldrb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
        0x3940_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn ldr_lit(rt: u32, rel_words: i32) -> u32 {
        0x5800_0000 | (((rel_words as u32) & 0x7_FFFF) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn str_reg_lsl3(rt: u32, rn: u32, rm: u32) -> u32 {
        0xF820_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn ldr_reg_lsl3(rt: u32, rn: u32, rm: u32) -> u32 {
        0xF860_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn add_imm(rd: u32, rn: u32, imm12: u32, shift12: u32) -> u32 {
        0x9100_0000 | ((shift12 & 1) << 22) | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn sub_imm(rd: u32, rn: u32, imm12: u32, shift12: u32) -> u32 {
        0xD100_0000 | ((shift12 & 1) << 22) | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn mov_sp(rd: u32, rn: u32) -> u32 {
        add_imm(rd, rn, 0, 0)
    }

    #[inline]
    pub const fn add_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn sub_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0xCB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn add_ext_sp(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8B20_6000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn add_sxtw(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8B20_C000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn sub_ext_sp(rd: u32, rn: u32, rm: u32) -> u32 {
        0xCB20_6000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn neg_reg(rd: u32, rm: u32) -> u32 {
        sub_reg(rd, 31, rm)
    }

    #[inline]
    pub const fn mul(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9B00_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn sdiv(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9AC0_0C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn udiv(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9AC0_0800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn msub(rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
        0x9B00_8000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn and_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn bic_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8A20_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn orr_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0xAA00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn mov_reg(rd: u32, rm: u32) -> u32 {
        orr_reg(rd, 31, rm)
    }

    #[inline]
    pub const fn eor_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0xCA00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn mvn_reg(rd: u32, rm: u32) -> u32 {
        0xAA20_0000 | ((rm & 31) << 16) | (31 << 5) | (rd & 31)
    }

    #[inline]
    pub const fn lslv(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9AC0_2000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn asrv(rd: u32, rn: u32, rm: u32) -> u32 {
        0x9AC0_2800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn cmp_reg(rn: u32, rm: u32) -> u32 {
        0xEB00_001F | ((rm & 31) << 16) | ((rn & 31) << 5)
    }

    #[inline]
    pub const fn cmp_imm(rn: u32, imm12: u32) -> u32 {
        0xF100_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5)
    }

    #[inline]
    pub const fn cset(rd: u32, cond: u32) -> u32 {
        0x9A9F_07E0 | (((cond ^ 1) & 0xF) << 12) | (rd & 31)
    }

    #[inline]
    pub const fn movz(rd: u32, imm16: u32, hw: u32) -> u32 {
        0xD280_0000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn movn(rd: u32, imm16: u32, hw: u32) -> u32 {
        0x9280_0000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn movk(rd: u32, imm16: u32, hw: u32) -> u32 {
        0xF280_0000 | ((hw & 3) << 21) | ((imm16 & 0xFFFF) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn adr(rd: u32, imm21: i32) -> u32 {
        let u = (imm21 as u32) & 0x1F_FFFF;
        0x1000_0000 | ((u & 3) << 29) | (((u >> 2) & 0x7_FFFF) << 5) | (rd & 31)
    }

    #[inline]
    pub const fn b(rel_words: i32) -> u32 {
        0x1400_0000 | ((rel_words as u32) & 0x03FF_FFFF)
    }

    #[inline]
    pub const fn bl(rel_words: i32) -> u32 {
        0x9400_0000 | ((rel_words as u32) & 0x03FF_FFFF)
    }

    #[inline]
    pub const fn br(rn: u32) -> u32 {
        0xD61F_0000 | ((rn & 31) << 5)
    }

    #[inline]
    pub const fn blr(rn: u32) -> u32 {
        0xD63F_0000 | ((rn & 31) << 5)
    }

    #[inline]
    pub const fn b_cond(cond: u32, rel_words: i32) -> u32 {
        0x5400_0000 | (((rel_words as u32) & 0x7FFFF) << 5) | (cond & 0xF)
    }

    #[inline]
    pub const fn cbz(rt: u32, rel_words: i32) -> u32 {
        0xB400_0000 | (((rel_words as u32) & 0x7FFFF) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn cbnz(rt: u32, rel_words: i32) -> u32 {
        0xB500_0000 | (((rel_words as u32) & 0x7FFFF) << 5) | (rt & 31)
    }

    #[inline]
    pub const fn ret() -> u32 {
        0xD65F_03C0
    }

    #[inline]
    pub const fn nop() -> u32 {
        0xD503_201F
    }

    #[inline]
    pub const fn svc(imm16: u32) -> u32 {
        0xD400_0001 | ((imm16 & 0xFFFF) << 5)
    }

    #[inline]
    pub const fn brk(imm16: u32) -> u32 {
        0xD420_0000 | ((imm16 & 0xFFFF) << 5)
    }
}

/// Metadata for a compiled function inside an `Arm64Binary` / `Arm64Jit`.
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
            counts[gid] = cpu_ref::measure_insn(&prog.code, &fn_metas, gid);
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
            let end = cpu_ref::emit_insn(&prog.code, &fn_metas, &offsets, &mut words, gid);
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

fn build_fn_metas(prog: &CompiledProgram) -> Result<Vec<Arm64FnMeta>, String> {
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
        metas.push(Arm64FnMeta {
            pc: f.pc,
            code_len: f.code_len,
            param_count: f.param_count,
            max_regs: f.max_regs.max(f.param_count).max(1).min(256),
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

// --- Apple Silicon macOS `MAP_JIT` Native Executable Memory Runner ---

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}

#[repr(C, align(16))]
struct JitJumpBuf {
    regs: [u64; 22],
}

thread_local! {
    static JIT_STDOUT_CAPTURE: RefCell<Option<String>> = const { RefCell::new(None) };
    static JIT_HEAP_ALLOCS: RefCell<HashSet<usize>> = RefCell::new(HashSet::new());
    static JIT_EXIT_CTX: Cell<(*const JitJumpBuf, *const c_void)> = const { Cell::new((std::ptr::null(), std::ptr::null())) };
}

fn jit_emit_output(bytes: &[u8]) {
    let captured = JIT_STDOUT_CAPTURE.with(|cell| {
        if let Some(ref mut buf) = *cell.borrow_mut() {
            buf.push_str(&String::from_utf8_lossy(bytes));
            true
        } else {
            false
        }
    });
    if !captured {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(bytes);
        let _ = out.flush();
    }
}

extern "C" fn jit_print_i64(val: i64) -> i64 {
    let s = format!("{}\n", val);
    jit_emit_output(s.as_bytes());
    0
}

extern "C" fn jit_write_i64(val: i64) -> i64 {
    let s = format!("{}", val);
    jit_emit_output(s.as_bytes());
    0
}

extern "C" fn jit_write_str(ptr: i64, len: i64) -> i64 {
    if ptr == 0 || len <= 0 {
        return 0;
    }
    let n = len as usize;
    let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, n) };
    jit_emit_output(bytes);
    n as i64
}

extern "C" fn jit_write_nl() -> i64 {
    jit_emit_output(b"\n");
    0
}

extern "C" fn jit_alloc(bytes: i64) -> i64 {
    let size = (bytes.max(0) as usize).max(16);
    let p = unsafe { libc::calloc(1, size) };
    if p.is_null() {
        return 0;
    }
    let addr = p as usize;
    JIT_HEAP_ALLOCS.with(|set| {
        set.borrow_mut().insert(addr);
    });
    addr as i64
}

extern "C" fn jit_realloc(old_ptr: i64, old_bytes: i64, new_bytes: i64) -> i64 {
    let new_size = (new_bytes.max(0) as usize).max(16);
    let new_p = unsafe { libc::calloc(1, new_size) };
    if new_p.is_null() {
        return 0;
    }
    let copy_len = (old_bytes.max(0) as usize).min(new_size);
    if old_ptr != 0 && copy_len > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(old_ptr as *const u8, new_p as *mut u8, copy_len);
        }
    }
    if old_ptr != 0 {
        let old_addr = old_ptr as usize;
        let owned = JIT_HEAP_ALLOCS.with(|set| set.borrow_mut().remove(&old_addr));
        if owned {
            unsafe { libc::free(old_ptr as *mut c_void) };
        }
    }
    let new_addr = new_p as usize;
    JIT_HEAP_ALLOCS.with(|set| {
        set.borrow_mut().insert(new_addr);
    });
    new_addr as i64
}

extern "C" fn jit_dealloc(ptr: i64) -> i64 {
    if ptr != 0 {
        let addr = ptr as usize;
        let owned = JIT_HEAP_ALLOCS.with(|set| set.borrow_mut().remove(&addr));
        if owned {
            unsafe { libc::free(ptr as *mut c_void) };
        }
    }
    0
}

extern "C" fn jit_exit(code: i64) -> i64 {
    let (jbuf, longjmp_addr) = JIT_EXIT_CTX.with(|c| c.get());
    if !jbuf.is_null() && !longjmp_addr.is_null() {
        let f: extern "C" fn(*const JitJumpBuf, i64) -> ! = unsafe { std::mem::transmute(longjmp_addr) };
        f(jbuf, code);
    }
    unsafe { libc::_exit(code as i32) };
}

fn jit_builtin_ptrs() -> [u64; RT_NUM_BUILTINS as usize] {
    [
        jit_print_i64 as *const () as usize as u64,
        jit_write_i64 as *const () as usize as u64,
        jit_write_str as *const () as usize as u64,
        jit_write_nl as *const () as usize as u64,
        jit_alloc as *const () as usize as u64,
        jit_realloc as *const () as usize as u64,
        jit_dealloc as *const () as usize as u64,
        jit_exit as *const () as usize as u64,
    ]
}

/// Emit AArch64 `jit_trampoline(x0=fn_ptr, x1=args8_ptr, x2=jbuf_ptr) -> i64`
/// followed immediately by `jit_longjmp(x0=jbuf_ptr, x1=code) -> !`.
/// Returns `(words, longjmp_word_offset)`.
fn build_jit_trampoline_words() -> (Vec<u32>, usize) {
    let mut w = Vec::with_capacity(40);
    // jit_trampoline: save x19..x30, sp, d8..d15 into [x2]
    w.push(enc::stp_off(19, 20, 2, 0));
    w.push(enc::stp_off(21, 22, 2, 2));
    w.push(enc::stp_off(23, 24, 2, 4));
    w.push(enc::stp_off(25, 26, 2, 6));
    w.push(enc::stp_off(27, 28, 2, 8));
    w.push(enc::stp_off(29, 30, 2, 10));
    w.push(enc::mov_sp(9, 31));
    w.push(enc::str_uoff(9, 2, 12));
    w.push(enc::stp_d_off(8, 9, 2, 14));
    w.push(enc::stp_d_off(10, 11, 2, 16));
    w.push(enc::stp_d_off(12, 13, 2, 18));
    w.push(enc::stp_d_off(14, 15, 2, 20));
    w.push(enc::mov_reg(19, 2)); // x19 = jbuf_ptr (callee-saved)
    w.push(enc::mov_reg(16, 0)); // x16 = target fn_ptr
    w.push(enc::mov_reg(9, 1)); // x9  = args8_ptr
    w.push(enc::ldp_off(0, 1, 9, 0));
    w.push(enc::ldp_off(2, 3, 9, 2));
    w.push(enc::ldp_off(4, 5, 9, 4));
    w.push(enc::ldp_off(6, 7, 9, 6));
    w.push(enc::blr(16));
    w.push(enc::ldr_uoff(30, 19, 11));
    w.push(enc::ldr_uoff(19, 19, 0));
    w.push(enc::ret());

    let longjmp_word_off = w.len();
    // jit_longjmp(x0=jbuf_ptr, x1=code) -> !
    w.push(enc::mov_reg(16, 0));
    w.push(enc::mov_reg(0, 1));
    w.push(enc::ldp_off(19, 20, 16, 0));
    w.push(enc::ldp_off(21, 22, 16, 2));
    w.push(enc::ldp_off(23, 24, 16, 4));
    w.push(enc::ldp_off(25, 26, 16, 6));
    w.push(enc::ldp_off(27, 28, 16, 8));
    w.push(enc::ldp_off(29, 30, 16, 10));
    w.push(enc::ldr_uoff(9, 16, 12));
    w.push(enc::mov_sp(31, 9));
    w.push(enc::ldp_d_off(8, 9, 16, 14));
    w.push(enc::ldp_d_off(10, 11, 16, 16));
    w.push(enc::ldp_d_off(12, 13, 16, 18));
    w.push(enc::ldp_d_off(14, 15, 16, 20));
    w.push(enc::ret());
    (w, longjmp_word_off)
}

struct JitExitGuard {
    prev: (*const JitJumpBuf, *const c_void),
}

impl JitExitGuard {
    fn push(jbuf: *const JitJumpBuf, longjmp: *const c_void) -> Self {
        let prev = JIT_EXIT_CTX.with(|c| c.replace((jbuf, longjmp)));
        Self { prev }
    }
}

impl Drop for JitExitGuard {
    fn drop(&mut self) {
        JIT_EXIT_CTX.with(|c| c.set(self.prev));
    }
}

struct JitCaptureGuard {
    prev: Option<String>,
}

impl JitCaptureGuard {
    fn begin() -> Self {
        let prev = JIT_STDOUT_CAPTURE.with(|cell| cell.borrow_mut().replace(String::new()));
        Self { prev }
    }

    fn finish(mut self) -> String {
        let prev = self.prev.take();
        let captured = JIT_STDOUT_CAPTURE.with(|cell| {
            let mut slot = cell.borrow_mut();
            let out = slot.take().unwrap_or_default();
            *slot = prev;
            out
        });
        std::mem::forget(self);
        captured
    }
}

impl Drop for JitCaptureGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        JIT_STDOUT_CAPTURE.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Native Apple Silicon `MAP_JIT` executable code region with direct Rust-to-ARM64 FFI dispatch,
/// 8-entry runtime builtin stub table, read-only data section, and clean `BUILTIN_EXIT` capture.
pub struct Arm64Jit {
    ptr: *mut c_void,
    map_len: usize,
    code_bytes: usize,
    trampoline_off: usize,
    longjmp_off: usize,
    functions: HashMap<String, Arm64FnEntry>,
}

// Immutable executable machine code once mapped; freed exclusively on Drop.
unsafe impl Send for Arm64Jit {}
unsafe impl Sync for Arm64Jit {}

impl Arm64Jit {
    /// Map a compiled `Arm64Binary` (code + runtime builtin stubs + rodata) into `MAP_JIT` memory.
    pub fn from_binary(bin: &Arm64Binary) -> Result<Self, String> {
        Self::from_words_and_rodata(&bin.words, &bin.rodata, bin.functions.clone())
    }

    /// Allocate `MAP_JIT` executable memory on Apple Silicon for raw AArch64 words (empty rodata).
    pub fn from_words(words: &[u32], functions: HashMap<String, Arm64FnEntry>) -> Result<Self, String> {
        Self::from_words_and_rodata(words, &[], functions)
    }

    /// Allocate `MAP_JIT` executable memory containing `[user code][pad][8 builtin stubs][rodata][trampoline]`.
    pub fn from_words_and_rodata(
        words: &[u32],
        rodata: &[u8],
        functions: HashMap<String, Arm64FnEntry>,
    ) -> Result<Self, String> {
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (words, rodata, functions);
            return Err("Arm64Jit requires macOS on Apple Silicon (aarch64)".to_string());
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            if words.is_empty() {
                return Ok(Self {
                    ptr: std::ptr::null_mut(),
                    map_len: 0,
                    code_bytes: 0,
                    trampoline_off: 0,
                    longjmp_off: 0,
                    functions,
                });
            }

            let user_words = words.len();
            let code_bytes = user_words * std::mem::size_of::<u32>();
            let stub_start_word = rt_table_word(user_words as u32) as usize;
            let rodata_start_byte = (rodata_word(user_words as u32) as usize) * 4;
            let rodata_end_byte = rodata_start_byte + rodata.len();
            let trampoline_off = (rodata_end_byte + 15) & !15;
            let (tramp_words, longjmp_word_off) = build_jit_trampoline_words();
            let longjmp_off = trampoline_off + longjmp_word_off * 4;
            let total_bytes = trampoline_off + tramp_words.len() * 4;

            // Assemble contiguous image buffer: [user words][NOP pad][8 stubs][rodata][pad][trampoline].
            let mut image = vec![0u8; total_bytes];
            for (i, &w) in words.iter().enumerate() {
                image[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            for i in user_words..stub_start_word {
                image[i * 4..i * 4 + 4].copy_from_slice(&enc::nop().to_le_bytes());
            }
            let builtin_ptrs = jit_builtin_ptrs();
            for (id, &fn_addr) in builtin_ptrs.iter().enumerate() {
                let base = (stub_start_word + id * (RT_STUB_WORDS as usize)) * 4;
                let stub = [
                    enc::ldr_lit(16, 2), // LDR x16, #8
                    enc::br(16),         // BR x16
                    (fn_addr & 0xFFFF_FFFF) as u32,
                    (fn_addr >> 32) as u32,
                ];
                for (k, &sw) in stub.iter().enumerate() {
                    image[base + k * 4..base + k * 4 + 4].copy_from_slice(&sw.to_le_bytes());
                }
            }
            if !rodata.is_empty() {
                image[rodata_start_byte..rodata_end_byte].copy_from_slice(rodata);
            }
            for (i, &tw) in tramp_words.iter().enumerate() {
                let off = trampoline_off + i * 4;
                image[off..off + 4].copy_from_slice(&tw.to_le_bytes());
            }

            let raw_ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let page_size = if raw_ps > 0 { raw_ps as usize } else { 16384 };
            let map_len = total_bytes.div_ceil(page_size) * page_size;

            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return Err(format!("mmap(MAP_JIT, {} bytes) failed: {}", map_len, std::io::Error::last_os_error()));
            }

            // Switch thread JIT protection to RW-, copy image, restore R-X, and invalidate L1 icache.
            unsafe {
                pthread_jit_write_protect_np(0);
                std::ptr::copy_nonoverlapping(image.as_ptr(), ptr as *mut u8, total_bytes);
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(ptr, total_bytes);
            }

            Ok(Self { ptr, map_len, code_bytes, trampoline_off, longjmp_off, functions })
        }
    }

    pub fn fn_entry(&self, fn_name: &str) -> Option<&Arm64FnEntry> {
        self.functions.get(fn_name)
    }

    pub fn code_bytes(&self) -> usize {
        self.code_bytes
    }

    fn invoke_raw(&self, fn_name: &str, args: &[i64]) -> Result<i64, String> {
        let entry = self
            .functions
            .get(fn_name)
            .ok_or_else(|| format!("Function '{}' not found in ARM64 JIT binary", fn_name))?;
        if args.len() != entry.param_count as usize {
            return Err(format!("Function '{}' expects {} args, got {}", fn_name, entry.param_count, args.len()));
        }
        if args.len() > 8 {
            return Err(format!("Arm64Jit::call supports 0..=8 i64 arguments (got {} for '{}')", args.len(), fn_name));
        }
        if self.ptr.is_null() || entry.byte_offset >= self.code_bytes || (entry.byte_offset & 3) != 0 {
            return Err(format!(
                "Invalid ARM64 entry byte_offset {} for '{}' (code_bytes={})",
                entry.byte_offset, fn_name, self.code_bytes
            ));
        }

        let mut args8 = [0i64; 8];
        args8[..args.len()].copy_from_slice(args);
        let mut jbuf = JitJumpBuf { regs: [0u64; 22] };

        let fn_ptr = unsafe { (self.ptr as *const u8).add(entry.byte_offset) as *const c_void };
        let tramp_ptr = unsafe { (self.ptr as *const u8).add(self.trampoline_off) as *const c_void };
        let longjmp_ptr = unsafe { (self.ptr as *const u8).add(self.longjmp_off) as *const c_void };

        let _exit_guard = JitExitGuard::push(&jbuf as *const JitJumpBuf, longjmp_ptr);
        let tramp: extern "C" fn(*const c_void, *const i64, *mut JitJumpBuf) -> i64 =
            unsafe { std::mem::transmute(tramp_ptr) };
        Ok(tramp(fn_ptr, args8.as_ptr(), &mut jbuf as *mut JitJumpBuf))
    }

    /// Invoke a compiled native ARM64 function directly via Darwin AAPCS64 (`0..=8` `i64` args).
    pub fn call(&self, fn_name: &str, args: &[i64]) -> Result<i64, String> {
        self.invoke_raw(fn_name, args)
    }

    /// Invoke a compiled native ARM64 function while capturing all stdout produced by
    /// `BUILTIN_PRINT_I64`, `BUILTIN_WRITE_I64`, `BUILTIN_WRITE_STR`, and `BUILTIN_WRITE_NL`.
    pub fn call_with_io(&self, fn_name: &str, args: &[i64]) -> Result<(i64, String), String> {
        let capture = JitCaptureGuard::begin();
        let ret = self.invoke_raw(fn_name, args)?;
        let stdout = capture.finish();
        Ok((ret, stdout))
    }
}

impl Drop for Arm64Jit {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.map_len > 0 {
            unsafe {
                libc::munmap(self.ptr, self.map_len);
            }
            self.ptr = std::ptr::null_mut();
            self.map_len = 0;
        }
    }
}

// --- 1:1 CPU Reference Mirror of `src/shaders/arm64.metal` ---
mod cpu_ref {
    use super::Arm64FnMeta;
    use super::enc::*;
    use super::{RT_NUM_BUILTINS, RT_STUB_WORDS, rodata_word, rt_table_word};
    use crate::bytecode::*;

    #[inline]
    fn count_load_u32(u: u32) -> u32 {
        if (u >> 16) == 0 { 1 } else { 2 }
    }

    #[inline]
    fn emit_load_u32(out: &mut [u32], mut pos: usize, rd: u32, u: u32) -> usize {
        let lo16 = u & 0xFFFF;
        let hi16 = u >> 16;
        out[pos] = movz(rd, lo16, 0);
        pos += 1;
        if hi16 != 0 {
            out[pos] = movk(rd, hi16, 1);
            pos += 1;
        }
        pos
    }

    #[inline]
    fn count_load_imm32(imm: i32) -> u32 {
        let u = imm as u32;
        if imm >= 0 {
            return if (u >> 16) == 0 { 1 } else { 2 };
        }
        let inv = !u;
        let inv_lo16 = inv & 0xFFFF;
        let inv_hi16 = inv >> 16;
        if inv_hi16 == 0 || inv_lo16 == 0 { 1 } else { 2 }
    }

    #[inline]
    fn emit_load_imm32(out: &mut [u32], mut pos: usize, rd: u32, imm: i32) -> usize {
        let u = imm as u32;
        if imm >= 0 {
            let lo16 = u & 0xFFFF;
            let hi16 = u >> 16;
            out[pos] = movz(rd, lo16, 0);
            pos += 1;
            if hi16 != 0 {
                out[pos] = movk(rd, hi16, 1);
                pos += 1;
            }
            return pos;
        }
        let inv = !u;
        let inv_lo16 = inv & 0xFFFF;
        let inv_hi16 = inv >> 16;
        if inv_hi16 == 0 {
            out[pos] = movn(rd, inv_lo16, 0);
            pos += 1;
        } else if inv_lo16 == 0 {
            out[pos] = movn(rd, inv_hi16, 1);
            pos += 1;
        } else {
            out[pos] = movn(rd, inv_hi16, 1);
            pos += 1;
            out[pos] = movk(rd, u & 0xFFFF, 0);
            pos += 1;
        }
        pos
    }

    #[inline]
    fn count_adjust_sp(bytes: u32) -> u32 {
        if bytes == 0 {
            return 0;
        }
        if bytes < 4096 {
            return 1;
        }
        if (bytes & 0xFFF) == 0 && (bytes >> 12) < 4096 {
            return 1;
        }
        count_load_u32(bytes) + 1
    }

    #[inline]
    fn emit_sub_sp(out: &mut [u32], mut pos: usize, bytes: u32, tmp: u32) -> usize {
        if bytes == 0 {
            return pos;
        }
        if bytes < 4096 {
            out[pos] = sub_imm(31, 31, bytes, 0);
            return pos + 1;
        }
        if (bytes & 0xFFF) == 0 && (bytes >> 12) < 4096 {
            out[pos] = sub_imm(31, 31, bytes >> 12, 1);
            return pos + 1;
        }
        pos = emit_load_u32(out, pos, tmp, bytes);
        out[pos] = sub_ext_sp(31, 31, tmp);
        pos + 1
    }

    #[inline]
    fn emit_add_sp(out: &mut [u32], mut pos: usize, bytes: u32, tmp: u32) -> usize {
        if bytes == 0 {
            return pos;
        }
        if bytes < 4096 {
            out[pos] = add_imm(31, 31, bytes, 0);
            return pos + 1;
        }
        if (bytes & 0xFFF) == 0 && (bytes >> 12) < 4096 {
            out[pos] = add_imm(31, 31, bytes >> 12, 1);
            return pos + 1;
        }
        pos = emit_load_u32(out, pos, tmp, bytes);
        out[pos] = add_ext_sp(31, 31, tmp);
        pos + 1
    }

    #[inline]
    fn count_add_imm32_inplace(imm: i32) -> u32 {
        if imm == 0 {
            return 0;
        }
        if imm > 0 && imm < 4096 {
            return 1;
        }
        if imm < 0 && imm > -4096 {
            return 1;
        }
        count_load_imm32(imm) + 1
    }

    #[inline]
    fn emit_add_imm32_inplace(out: &mut [u32], mut pos: usize, reg: u32, tmp: u32, imm: i32) -> usize {
        if imm == 0 {
            return pos;
        }
        if imm > 0 && imm < 4096 {
            out[pos] = add_imm(reg, reg, imm as u32, 0);
            return pos + 1;
        }
        if imm < 0 && imm > -4096 {
            out[pos] = sub_imm(reg, reg, (-imm) as u32, 0);
            return pos + 1;
        }
        pos = emit_load_imm32(out, pos, tmp, imm);
        out[pos] = add_reg(reg, reg, tmp);
        pos + 1
    }

    #[inline]
    fn is_scaled_uoff64(imm: i32) -> bool {
        if imm < 0 {
            return false;
        }
        let u = imm as u32;
        (u & 7) == 0 && (u >> 3) < 4096
    }

    #[inline]
    fn is_uoff8(imm: i32) -> bool {
        imm >= 0 && (imm as u32) < 4096
    }

    #[inline]
    fn alloca_aligned(imm: i32) -> u32 {
        let raw = if imm > 8 { imm as u32 } else { 8 };
        (raw + 15) & !15
    }

    #[inline]
    fn fn_frame_bytes(f: Arm64FnMeta) -> u32 {
        let regs = f.max_regs.max(f.param_count).clamp(1, 256);
        (regs * 8 + 15) & !15
    }

    #[inline]
    fn count_prologue(f: Arm64FnMeta) -> u32 {
        let frame_bytes = fn_frame_bytes(f);
        let reg_args = f.param_count.min(8);
        let stack_args = f.param_count.saturating_sub(8);
        4 + count_adjust_sp(frame_bytes) + reg_args + stack_args * 2
    }

    #[inline]
    fn emit_prologue(out: &mut [u32], mut pos: usize, f: Arm64FnMeta) -> usize {
        let frame_bytes = fn_frame_bytes(f);
        out[pos] = stp_pre(29, 30, 31, -4);
        pos += 1;
        out[pos] = str_uoff(19, 31, 2);
        pos += 1;
        out[pos] = mov_sp(29, 31);
        pos += 1;
        pos = emit_sub_sp(out, pos, frame_bytes, 9);
        out[pos] = mov_sp(19, 31);
        pos += 1;
        let reg_args = f.param_count.min(8);
        for i in 0..reg_args {
            out[pos] = str_uoff(i, 19, i);
            pos += 1;
        }
        if f.param_count > 8 {
            let stack_args = f.param_count - 8;
            for j in 0..stack_args {
                out[pos] = ldr_uoff(9, 29, 4 + j);
                pos += 1;
                out[pos] = str_uoff(9, 19, 8 + j);
                pos += 1;
            }
        }
        pos
    }

    #[inline]
    fn find_fn(fn_metas: &[Arm64FnMeta], gid: u32) -> Option<usize> {
        let mut lo = 0usize;
        let mut hi = fn_metas.len();
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if fn_metas[mid].pc <= gid {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo > 0 { Some(lo - 1) } else { None }
    }

    pub fn measure_insn(mir_code: &[u64], fn_metas: &[Arm64FnMeta], gid: usize) -> u32 {
        let gid_u32 = gid as u32;
        let mut count = 0u32;
        if let Some(fid) = find_fn(fn_metas, gid_u32) {
            if fn_metas[fid].pc == gid_u32 {
                count += count_prologue(fn_metas[fid]);
            }
        }

        let (op, _a, _b, c, imm) = decode_insn(mir_code[gid]);
        let c_u32 = c as u32;
        count += match op {
            OP_NOP => 1,
            OP_LOAD_IMM => count_load_imm32(imm) + 1,
            OP_LOAD_HI32 => 4,
            OP_MOV => 2,
            OP_ADD | OP_SUB | OP_MUL | OP_DIV | OP_BIT_AND | OP_BIT_OR | OP_BIT_XOR | OP_SHL | OP_SHR => 4,
            OP_MOD => 5,
            OP_NEG | OP_BIT_NOT => 3,
            OP_NOT | OP_BOOL_NORM => 4,
            OP_EQ | OP_NE | OP_LT | OP_LE | OP_GT | OP_GE => 5,
            OP_JMP => 1,
            OP_JZ | OP_JNZ => 3,
            OP_CALL => {
                let reg_args = c_u32.min(8);
                let stack_args = c_u32.saturating_sub(8);
                let stack_bytes = if stack_args > 0 { (stack_args * 8 + 15) & !15 } else { 0 };
                let sp_adj = if stack_args > 0 { count_adjust_sp(stack_bytes) } else { 0 };
                sp_adj * 2 + stack_args * 2 + reg_args + 2
            }
            OP_RET | OP_RET_VOID => 5,
            OP_ALLOCA => 6 + count_adjust_sp(alloca_aligned(imm)),
            OP_LOAD64 | OP_STORE64 => {
                if is_scaled_uoff64(imm) {
                    3
                } else {
                    3 + count_add_imm32_inplace(imm)
                }
            }
            OP_LOAD_IDX64 | OP_STORE_IDX64 => 4,
            OP_ADD_IMM => 2 + count_add_imm32_inplace(imm),
            OP_EXTERN_CALL => {
                if imm < 0 || (imm as u32) >= RT_NUM_BUILTINS {
                    1
                } else {
                    c_u32.min(8) + 2
                }
            }
            OP_LOAD8 | OP_STORE8 => {
                if is_uoff8(imm) {
                    3
                } else {
                    3 + count_add_imm32_inplace(imm)
                }
            }
            OP_RODATA_ADDR => 5,
            OP_TRAP | _ => 1,
        };
        count
    }

    pub fn emit_insn(
        mir_code: &[u64],
        fn_metas: &[Arm64FnMeta],
        offsets: &[u32],
        out: &mut [u32],
        gid: usize,
    ) -> usize {
        let gid_u32 = gid as u32;
        let total_insns = mir_code.len() as u32;
        let mut pos = offsets[gid] as usize;
        let mut fn_pc = u32::MAX;
        let mut fn_prolog_len = 0u32;

        if let Some(fid) = find_fn(fn_metas, gid_u32) {
            let f = fn_metas[fid];
            fn_pc = f.pc;
            fn_prolog_len = count_prologue(f);
            if f.pc == gid_u32 {
                pos = emit_prologue(out, pos, f);
            }
        }

        let (op, a_u8, b_u8, c_u8, imm) = decode_insn(mir_code[gid]);
        let a = a_u8 as u32;
        let b = b_u8 as u32;
        let c = c_u8 as u32;

        match op {
            OP_NOP => {
                out[pos] = nop();
                pos += 1;
            }
            OP_LOAD_IMM => {
                pos = emit_load_imm32(out, pos, 9, imm);
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_LOAD_HI32 => {
                let hi = imm as u32;
                out[pos] = ldr_uoff(9, 19, a);
                pos += 1;
                out[pos] = movk(9, hi & 0xFFFF, 2);
                pos += 1;
                out[pos] = movk(9, hi >> 16, 3);
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_MOV => {
                out[pos] = ldr_uoff(9, 19, b);
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_ADD | OP_SUB | OP_MUL | OP_DIV | OP_BIT_AND | OP_BIT_OR | OP_BIT_XOR | OP_SHL | OP_SHR => {
                out[pos] = ldr_uoff(9, 19, b);
                pos += 1;
                out[pos] = ldr_uoff(10, 19, c);
                pos += 1;
                out[pos] = match op {
                    OP_ADD => add_reg(9, 9, 10),
                    OP_SUB => sub_reg(9, 9, 10),
                    OP_MUL => mul(9, 9, 10),
                    OP_DIV => sdiv(9, 9, 10),
                    OP_BIT_AND => and_reg(9, 9, 10),
                    OP_BIT_OR => orr_reg(9, 9, 10),
                    OP_BIT_XOR => eor_reg(9, 9, 10),
                    OP_SHL => lslv(9, 9, 10),
                    OP_SHR => asrv(9, 9, 10),
                    _ => unreachable!(),
                };
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_MOD => {
                out[pos] = ldr_uoff(9, 19, b);
                pos += 1;
                out[pos] = ldr_uoff(10, 19, c);
                pos += 1;
                out[pos] = sdiv(11, 9, 10);
                pos += 1;
                out[pos] = msub(9, 11, 10, 9);
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_NEG => {
                out[pos] = ldr_uoff(9, 19, b);
                pos += 1;
                out[pos] = neg_reg(9, 9);
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_BIT_NOT => {
                out[pos] = ldr_uoff(9, 19, b);
                pos += 1;
                out[pos] = mvn_reg(9, 9);
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_NOT | OP_BOOL_NORM => {
                out[pos] = ldr_uoff(9, 19, b);
                pos += 1;
                out[pos] = cmp_imm(9, 0);
                pos += 1;
                out[pos] = cset(9, if op == OP_NOT { COND_EQ } else { COND_NE });
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_EQ | OP_NE | OP_LT | OP_LE | OP_GT | OP_GE => {
                let cond = match op {
                    OP_EQ => COND_EQ,
                    OP_NE => COND_NE,
                    OP_LT => COND_LT,
                    OP_LE => COND_LE,
                    OP_GT => COND_GT,
                    OP_GE => COND_GE,
                    _ => unreachable!(),
                };
                out[pos] = ldr_uoff(9, 19, b);
                pos += 1;
                out[pos] = ldr_uoff(10, 19, c);
                pos += 1;
                out[pos] = cmp_reg(9, 10);
                pos += 1;
                out[pos] = cset(9, cond);
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_JMP => {
                let target_mir_s = (gid_u32 as i32).wrapping_add(imm);
                let mut target_word = pos as u32;
                if target_mir_s >= 0 && (target_mir_s as u32) < total_insns {
                    let target_mir = target_mir_s as u32;
                    target_word = offsets[target_mir as usize];
                    if target_mir == fn_pc {
                        target_word += fn_prolog_len;
                    }
                }
                let rel = (target_word as i32) - (pos as i32);
                out[pos] = self::b(rel);
                pos += 1;
            }
            OP_JZ | OP_JNZ => {
                out[pos] = ldr_uoff(9, 19, a);
                pos += 1;
                out[pos] = if op == OP_JZ { cbnz(9, 2) } else { cbz(9, 2) };
                pos += 1;
                let target_mir_s = (gid_u32 as i32).wrapping_add(imm);
                let mut target_word = pos as u32;
                if target_mir_s >= 0 && (target_mir_s as u32) < total_insns {
                    let target_mir = target_mir_s as u32;
                    target_word = offsets[target_mir as usize];
                    if target_mir == fn_pc {
                        target_word += fn_prolog_len;
                    }
                }
                let rel = (target_word as i32) - (pos as i32);
                out[pos] = self::b(rel);
                pos += 1;
            }
            OP_CALL => {
                let reg_args = c.min(8);
                let stack_args = c.saturating_sub(8);
                let stack_bytes = if stack_args > 0 { (stack_args * 8 + 15) & !15 } else { 0 };
                if stack_args > 0 {
                    pos = emit_sub_sp(out, pos, stack_bytes, 9);
                    for j in 0..stack_args {
                        out[pos] = ldr_uoff(9, 19, b + 8 + j);
                        pos += 1;
                        out[pos] = str_uoff(9, 31, j);
                        pos += 1;
                    }
                }
                for i in 0..reg_args {
                    out[pos] = ldr_uoff(i, 19, b + i);
                    pos += 1;
                }
                let target_mir = imm as u32;
                let target_word = if target_mir < total_insns { offsets[target_mir as usize] } else { pos as u32 };
                let rel = (target_word as i32) - (pos as i32);
                out[pos] = bl(rel);
                pos += 1;
                if stack_args > 0 {
                    pos = emit_add_sp(out, pos, stack_bytes, 9);
                }
                out[pos] = str_uoff(0, 19, a);
                pos += 1;
            }
            OP_RET | OP_RET_VOID => {
                out[pos] = if op == OP_RET { ldr_uoff(0, 19, a) } else { movz(0, 0, 0) };
                pos += 1;
                out[pos] = mov_sp(31, 29);
                pos += 1;
                out[pos] = ldr_uoff(19, 31, 2);
                pos += 1;
                out[pos] = ldp_post(29, 30, 31, 4);
                pos += 1;
                out[pos] = ret();
                pos += 1;
            }
            OP_ALLOCA => {
                let aligned = alloca_aligned(imm);
                out[pos] = mov_sp(11, 31);
                pos += 1;
                pos = emit_sub_sp(out, pos, aligned, 10);
                out[pos] = mov_sp(9, 31);
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
                out[pos] = stp_post(31, 31, 9, 2);
                pos += 1;
                out[pos] = cmp_reg(9, 11);
                pos += 1;
                out[pos] = b_cond(COND_LO, -2);
                pos += 1;
            }
            OP_LOAD64 => {
                if is_scaled_uoff64(imm) {
                    out[pos] = ldr_uoff(9, 19, b);
                    pos += 1;
                    out[pos] = ldr_uoff(9, 9, (imm as u32) >> 3);
                    pos += 1;
                    out[pos] = str_uoff(9, 19, a);
                    pos += 1;
                } else {
                    out[pos] = ldr_uoff(9, 19, b);
                    pos += 1;
                    pos = emit_add_imm32_inplace(out, pos, 9, 10, imm);
                    out[pos] = ldr_uoff(9, 9, 0);
                    pos += 1;
                    out[pos] = str_uoff(9, 19, a);
                    pos += 1;
                }
            }
            OP_STORE64 => {
                if is_scaled_uoff64(imm) {
                    out[pos] = ldr_uoff(9, 19, a);
                    pos += 1;
                    out[pos] = ldr_uoff(10, 19, b);
                    pos += 1;
                    out[pos] = str_uoff(10, 9, (imm as u32) >> 3);
                    pos += 1;
                } else {
                    out[pos] = ldr_uoff(9, 19, a);
                    pos += 1;
                    pos = emit_add_imm32_inplace(out, pos, 9, 10, imm);
                    out[pos] = ldr_uoff(10, 19, b);
                    pos += 1;
                    out[pos] = str_uoff(10, 9, 0);
                    pos += 1;
                }
            }
            OP_LOAD_IDX64 => {
                out[pos] = ldr_uoff(9, 19, b);
                pos += 1;
                out[pos] = ldr_uoff(10, 19, c);
                pos += 1;
                out[pos] = ldr_reg_lsl3(9, 9, 10);
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_STORE_IDX64 => {
                out[pos] = ldr_uoff(9, 19, a);
                pos += 1;
                out[pos] = ldr_uoff(10, 19, b);
                pos += 1;
                out[pos] = ldr_uoff(11, 19, c);
                pos += 1;
                out[pos] = str_reg_lsl3(11, 9, 10);
                pos += 1;
            }
            OP_ADD_IMM => {
                out[pos] = ldr_uoff(9, 19, b);
                pos += 1;
                pos = emit_add_imm32_inplace(out, pos, 9, 10, imm);
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_EXTERN_CALL => {
                let total_arm64_words = out.len() as u32;
                if imm < 0 || (imm as u32) >= RT_NUM_BUILTINS {
                    out[pos] = brk(0xFFFE);
                    pos += 1;
                } else {
                    let reg_args = c.min(8);
                    for i in 0..reg_args {
                        out[pos] = ldr_uoff(i, 19, b + i);
                        pos += 1;
                    }
                    let stub_word = rt_table_word(total_arm64_words) + (imm as u32) * RT_STUB_WORDS;
                    let rel = (stub_word as i32) - (pos as i32);
                    out[pos] = bl(rel);
                    pos += 1;
                    out[pos] = str_uoff(0, 19, a);
                    pos += 1;
                }
            }
            OP_LOAD8 => {
                if is_uoff8(imm) {
                    out[pos] = ldr_uoff(9, 19, b);
                    pos += 1;
                    out[pos] = ldrb_uoff(9, 9, imm as u32);
                    pos += 1;
                    out[pos] = str_uoff(9, 19, a);
                    pos += 1;
                } else {
                    out[pos] = ldr_uoff(9, 19, b);
                    pos += 1;
                    pos = emit_add_imm32_inplace(out, pos, 9, 10, imm);
                    out[pos] = ldrb_uoff(9, 9, 0);
                    pos += 1;
                    out[pos] = str_uoff(9, 19, a);
                    pos += 1;
                }
            }
            OP_STORE8 => {
                if is_uoff8(imm) {
                    out[pos] = ldr_uoff(9, 19, a);
                    pos += 1;
                    out[pos] = ldr_uoff(10, 19, b);
                    pos += 1;
                    out[pos] = strb_uoff(10, 9, imm as u32);
                    pos += 1;
                } else {
                    out[pos] = ldr_uoff(9, 19, a);
                    pos += 1;
                    pos = emit_add_imm32_inplace(out, pos, 9, 10, imm);
                    out[pos] = ldr_uoff(10, 19, b);
                    pos += 1;
                    out[pos] = strb_uoff(10, 9, 0);
                    pos += 1;
                }
            }
            OP_RODATA_ADDR => {
                let rodata_w = rodata_word(out.len() as u32);
                let delta_u = ((rodata_w - pos as u32).wrapping_mul(4)).wrapping_add(imm as u32);
                out[pos] = adr(9, 0);
                pos += 1;
                out[pos] = movz(10, delta_u & 0xFFFF, 0);
                pos += 1;
                out[pos] = movk(10, delta_u >> 16, 1);
                pos += 1;
                out[pos] = add_sxtw(9, 9, 10);
                pos += 1;
                out[pos] = str_uoff(9, 19, a);
                pos += 1;
            }
            OP_TRAP => {
                out[pos] = brk((imm as u32) & 0xFFFF);
                pos += 1;
            }
            _ => {
                out[pos] = brk(0xFFFF);
                pos += 1;
            }
        }
        pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{CompileTimings, CompiledFn};
    use crate::vm;

    fn make_program(fns: Vec<(&str, u32, u32, Vec<u64>)>) -> CompiledProgram {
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
        assert_eq!(enc::sdiv(0, 0, 1), 0x9AC1_0C00); // sdiv x0, x0, x1
        assert_eq!(enc::msub(9, 11, 10, 9), 0x9B0A_A569); // msub x9, x11, x10, x9
        assert_eq!(enc::and_reg(0, 0, 1), 0x8A01_0000); // and x0, x0, x1
        assert_eq!(enc::orr_reg(0, 0, 1), 0xAA01_0000); // orr x0, x0, x1
        assert_eq!(enc::eor_reg(0, 0, 1), 0xCA01_0000); // eor x0, x0, x1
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
}
