//! Live Apple Silicon `MAP_JIT` Hardware-in-the-Loop (HIL) Cycle-Counter Oracle.
//!
//! Directly emits executable ARM64 + 128-bit NEON machine code for [`SuperProg`] candidates
//! into `MAP_JIT` memory (`pthread_jit_write_protect_np` + `sys_icache_invalidate`),
//! bit-verifies execution against [`eval_prog_cpu`], and empirically ranks top-`K` SAT-proven
//! candidates across topological instruction schedules, `1x/2x/4x/8x` unroll factors, and
//! 64-byte loop-entry alignment using hardware `cntvct_el0` cycle/timebase counters.

use std::collections::HashSet;
use std::ffi::c_void;
use std::ptr;

use crate::isa::{
    AppleCost, AppleCostModel, MAX_SUPER_INPUTS, MAX_SUPER_REGS, SuperInst, SuperOp, SuperProg, SuperType, Val128,
    VecBank, eval_prog_cpu,
};
use crate::lemma_db::HardwareTimingSummary;

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Controls whether the `MAP_JIT` loop measures loop-carried latency or parallel throughput.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BenchMode {
    /// Loop-carried dependency (`in0 = out`): isolates critical-path latency + loop overhead.
    #[default]
    Latency,
    /// Independent unrolled chains mixed at loop exit: measures Apple Silicon issue throughput.
    Throughput,
}

/// Configuration for the live Apple Silicon hardware-in-the-loop oracle.
#[derive(Clone, Debug)]
pub struct OracleConfig {
    /// Number of inner-loop body executions per trial (rounded up to a multiple of `unroll`).
    pub iters: u32,
    /// Number of timed trials per configuration (median with min/max outlier rejection).
    pub trials: usize,
    /// Maximum topological instruction schedules explored per candidate program.
    pub max_schedules: usize,
    /// Unroll factors explored (`1`, `2`, `4`, `8`).
    pub unroll_factors: Vec<u8>,
    /// Whether to compare both 64-byte aligned and unaligned loop entry.
    pub search_alignment: bool,
    /// Latency vs throughput loop harness mode.
    pub mode: BenchMode,
    /// Number of test vectors verified bit-for-bit against `eval_prog_cpu` before timing.
    pub verify_vectors: usize,
    /// Nominal P-core clock in GHz for converting measured `ns/iter` into estimated core cycles.
    pub nominal_ghz: f64,
    /// If true, prefer code size when hardware timings are within noise (`<= 2%`).
    pub prefer_size: bool,
}

impl Default for OracleConfig {
    fn default() -> Self {
        Self {
            iters: 8_192,
            trials: 5,
            max_schedules: 4,
            unroll_factors: vec![1, 2, 4, 8],
            search_alignment: true,
            mode: BenchMode::Latency,
            verify_vectors: 16,
            nominal_ghz: 3.5,
            prefer_size: false,
        }
    }
}

impl OracleConfig {
    /// Fast preset for per-window interactive superoptimization (~1-2 ms per candidate).
    pub fn fast() -> Self {
        Self {
            iters: 2_048,
            trials: 4,
            max_schedules: 2,
            unroll_factors: vec![1, 4],
            search_alignment: false,
            mode: BenchMode::Latency,
            verify_vectors: 8,
            nominal_ghz: 3.5,
            prefer_size: false,
        }
    }

    /// Thorough preset for hours-long deep superoptimization (full schedule + `1x/2x/4x/8x` + `align64`).
    pub fn thorough() -> Self {
        Self {
            iters: 16_384,
            trials: 5,
            max_schedules: 6,
            unroll_factors: vec![1, 2, 4, 8],
            search_alignment: true,
            mode: BenchMode::Latency,
            verify_vectors: 32,
            nominal_ghz: 3.5,
            prefer_size: false,
        }
    }
}

/// Measured live hardware benchmark metrics for a single `(schedule, unroll, align64)` point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HardwareBenchResult {
    /// Median nanoseconds per body execution (after outlier rejection and empty-loop calibration).
    pub ns_per_iter: f64,
    /// Median hardware `cntvct_el0` ticks per body execution.
    pub ticks_per_iter: f64,
    /// Estimated core cycles per iteration (`ns_per_iter * nominal_ghz`).
    pub est_cycles_per_iter: f64,
    /// Actual emitted ARM64/NEON body size in bytes (single unrolled copy).
    pub code_bytes: u32,
    /// Winning loop unroll factor (`1`, `2`, `4`, or `8`).
    pub unroll: u8,
    /// Whether 64-byte loop entry alignment was used.
    pub align64: bool,
    /// Schedule index that produced this result (`0` = original order).
    pub schedule_index: usize,
    /// Whether bit-exact verification against `eval_prog_cpu` passed on all vectors.
    pub verified: bool,
}

impl HardwareBenchResult {
    /// Converts this measurement into a compact serializable [`HardwareTimingSummary`] for `LemmaDb`.
    #[inline]
    pub fn to_timing_summary(&self) -> HardwareTimingSummary {
        HardwareTimingSummary {
            ns_per_iter_x1000: (self.ns_per_iter.max(0.0) * 1000.0).round() as u64,
            est_cycles_x1000: (self.est_cycles_per_iter.max(0.0) * 1000.0).round() as u64,
            unroll: self.unroll,
            align64: self.align64,
            code_bytes: self.code_bytes,
        }
    }
}

/// Ranked candidate returned by [`BenchOracle::rank_candidates`].
#[derive(Clone, Debug)]
pub struct OracleCandidateResult {
    /// Index of this candidate in the input slice.
    pub candidate_index: usize,
    /// Best scheduled [`SuperProg`] (topologically equivalent to the input candidate).
    pub best_prog: SuperProg,
    /// Static Apple Silicon cost model evaluation.
    pub static_cost: AppleCost,
    /// Live hardware measurement (`None` if not supported on this host or unencodable).
    pub hardware: Option<HardwareBenchResult>,
}

// ============================================================================
// Apple Silicon `MAP_JIT` RAII Executable Memory & `cntvct_el0` Timer
// ============================================================================

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod jit_mem {
    use super::*;

    const PROT_READ: i32 = 0x01;
    const PROT_WRITE: i32 = 0x02;
    const PROT_EXEC: i32 = 0x04;
    const MAP_PRIVATE: i32 = 0x0002;
    const MAP_ANON: i32 = 0x1000;
    const MAP_JIT: i32 = 0x0800;
    const PAGE_SIZE: usize = 16_384;

    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn pthread_jit_write_protect_np(enabled: i32);
        fn sys_icache_invalidate(start: *mut c_void, len: usize);
    }

    pub struct JitRegion {
        ptr: *mut u8,
        len: usize,
    }

    impl JitRegion {
        pub fn alloc(min_bytes: usize) -> Option<Self> {
            let len = min_bytes.max(PAGE_SIZE).next_multiple_of(PAGE_SIZE);
            // SAFETY: Standard macOS Apple Silicon `MAP_JIT` anonymous RWX allocation.
            let p = unsafe {
                mmap(
                    ptr::null_mut(),
                    len,
                    PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANON | MAP_JIT,
                    -1,
                    0,
                )
            };
            if p.is_null() || p == (-1isize as *mut c_void) {
                return None;
            }
            Some(Self { ptr: p as *mut u8, len })
        }

        #[inline]
        pub fn base_addr(&self) -> usize {
            self.ptr as usize
        }

        pub fn write_code(&mut self, words: &[u32]) -> Option<*const u8> {
            let bytes = words.len() * 4;
            if bytes > self.len {
                return None;
            }
            // SAFETY: Toggle W^X write-enable on the current thread, copy words, restore RX, flush icache.
            unsafe {
                pthread_jit_write_protect_np(0);
                ptr::copy_nonoverlapping(words.as_ptr() as *const u8, self.ptr, bytes);
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(self.ptr as *mut c_void, bytes);
            }
            Some(self.ptr as *const u8)
        }
    }

    impl Drop for JitRegion {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` and `self.len` came from `mmap` above.
                unsafe {
                    munmap(self.ptr as *mut c_void, self.len);
                }
            }
        }
    }

    #[inline]
    pub fn read_cntvct() -> u64 {
        let t: u64;
        // SAFETY: `isb` + `mrs cntvct_el0` are unprivileged EL0 architectural reads on ARM64.
        unsafe {
            core::arch::asm!("isb\nmrs {}, cntvct_el0", out(reg) t, options(nomem, nostack));
        }
        t
    }

    #[inline]
    pub fn read_cntfrq() -> u64 {
        let f: u64;
        // SAFETY: `cntfrq_el0` is an unprivileged EL0 read-only counter frequency register on ARM64.
        unsafe {
            core::arch::asm!("mrs {}, cntfrq_el0", out(reg) f, options(nomem, nostack));
        }
        f.max(1)
    }
}

/// Returns `true` when this host supports live Apple Silicon ARM64 `MAP_JIT` benchmarking.
#[inline]
pub const fn is_hardware_oracle_supported() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

// ============================================================================
// ARM64 + 128-Bit NEON Machine-Code Emitter for `SuperProg`
// ============================================================================

/// Dedicated scratch GPRs (never assigned to virtual registers; `x18` is NEVER touched on macOS).
const TMP0: u32 = 15;
const TMP1: u32 = 16;
const TMP2: u32 = 17;

/// Dedicated scratch 128-bit NEON registers.
const VTMP0: u32 = 29;
const VTMP1: u32 = 30;
const VTMP2: u32 = 31;

/// Allocatable scalar GPR pool (23 registers, excludes `x15..x18`, `x27..x31`).
const SCALAR_POOL: &[u32] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 19, 20, 21, 22, 23, 24, 25, 26,
];

/// Allocatable 128-bit NEON pool (29 registers: caller-saved `v0..v7`, `v16..v28`, then callee-saved `v8..v15`).
const NEON_POOL: &[u32] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 8, 9, 10, 11, 12, 13, 14, 15,
];

const NOP_WORD: u32 = 0xD503_201F;
const RET_WORD: u32 = 0xD65F_03C0;

// Condition codes
const COND_EQ: u32 = 0x0;
const COND_NE: u32 = 0x1;
const COND_CS: u32 = 0x2; // HS / unsigned >=
const COND_CC: u32 = 0x3; // LO / unsigned <
const COND_VC: u32 = 0x7; // no signed overflow
const COND_LS: u32 = 0x9; // unsigned <=
const COND_GE: u32 = 0xA; // signed >=
const COND_LT: u32 = 0xB; // signed <
const COND_LE: u32 = 0xD; // signed <=

struct Asm {
    words: Vec<u32>,
}

impl Asm {
    fn new() -> Self {
        Self { words: Vec::with_capacity(128) }
    }

    #[inline]
    fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    #[inline]
    fn mov_reg(&mut self, sf: u32, rd: u32, rm: u32) {
        if rd != rm {
            // ORR Rd, XZR/WZR, Rm
            self.emit((sf << 31) | 0x2A00_03E0 | ((rm & 31) << 16) | (rd & 31));
        }
    }

    fn mov_imm(&mut self, sf: u32, rd: u32, val: u64) {
        let v = if sf == 0 { val & 0xFFFF_FFFF } else { val };
        let chunks = if sf == 0 { 2usize } else { 4usize };
        let inv = if sf == 0 { (!v) & 0xFFFF_FFFF } else { !v };
        let mut nz = 0usize;
        let mut iz = 0usize;
        for hw in 0..chunks {
            if ((v >> (hw * 16)) & 0xFFFF) != 0 {
                nz += 1;
            }
            if ((inv >> (hw * 16)) & 0xFFFF) != 0 {
                iz += 1;
            }
        }
        if nz == 0 {
            // MOVZ Rd, #0
            self.emit((sf << 31) | 0x5280_0000 | (rd & 31));
            return;
        }
        if iz < nz {
            // Use MOVN for the first inverted halfword, then MOVK for any non-0xFFFF halfwords.
            let mut first = true;
            for hw in 0..chunks {
                let piece = ((v >> (hw * 16)) & 0xFFFF) as u32;
                if piece != 0xFFFF {
                    if first {
                        let inv_piece = (!piece) & 0xFFFF;
                        self.emit((sf << 31) | 0x1280_0000 | ((hw as u32) << 21) | (inv_piece << 5) | (rd & 31));
                        first = false;
                    } else {
                        self.emit((sf << 31) | 0x7280_0000 | ((hw as u32) << 21) | (piece << 5) | (rd & 31));
                    }
                }
            }
            if first {
                // All 1s: MOVN Rd, #0
                self.emit((sf << 31) | 0x1280_0000 | (rd & 31));
            }
        } else {
            let mut first = true;
            for hw in 0..chunks {
                let piece = ((v >> (hw * 16)) & 0xFFFF) as u32;
                if piece != 0 {
                    if first {
                        self.emit((sf << 31) | 0x5280_0000 | ((hw as u32) << 21) | (piece << 5) | (rd & 31));
                        first = false;
                    } else {
                        self.emit((sf << 31) | 0x7280_0000 | ((hw as u32) << 21) | (piece << 5) | (rd & 31));
                    }
                }
            }
        }
    }

    // ---- Load/Store Helpers ----
    #[inline]
    fn ldr_x_off(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 8 == 0);
        let imm12 = (byte_off / 8) & 0xFFF;
        self.emit(0xF940_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    #[inline]
    fn str_x_off(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 8 == 0);
        let imm12 = (byte_off / 8) & 0xFFF;
        self.emit(0xF900_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    #[inline]
    fn ldr_q_off(&mut self, vt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 16 == 0);
        let imm12 = (byte_off / 16) & 0xFFF;
        self.emit(0x3DC0_0000 | (imm12 << 10) | ((rn & 31) << 5) | (vt & 31));
    }

    #[inline]
    fn str_q_off(&mut self, vt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 16 == 0);
        let imm12 = (byte_off / 16) & 0xFFF;
        self.emit(0x3D80_0000 | (imm12 << 10) | ((rn & 31) << 5) | (vt & 31));
    }

    #[inline]
    fn stp_x_pre(&mut self, rt: u32, rt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        self.emit(0xA980_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    #[inline]
    fn stp_x_off(&mut self, rt: u32, rt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        self.emit(0xA900_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    #[inline]
    fn ldp_x_off(&mut self, rt: u32, rt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        self.emit(0xA940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    #[inline]
    fn ldp_x_post(&mut self, rt: u32, rt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        self.emit(0xA8C0_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    #[inline]
    fn stp_d_off(&mut self, dt: u32, dt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        self.emit(0x6D00_0000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt & 31));
    }

    #[inline]
    fn ldp_d_off(&mut self, dt: u32, dt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        self.emit(0x6D40_0000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt & 31));
    }

    // ---- Scalar ALU / Bitfield / Compare / Select ----
    #[inline]
    fn add_shifted(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, shift_type: u32, amt: u32) {
        self.emit((sf << 31) | 0x0B00_0000 | ((shift_type & 3) << 22) | ((rm & 31) << 16) | ((amt & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn adds_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x2B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn sub_shifted(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, shift_type: u32, amt: u32) {
        self.emit((sf << 31) | 0x4B00_0000 | ((shift_type & 3) << 22) | ((rm & 31) << 16) | ((amt & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn subs_reg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x6B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn add_imm12(&mut self, sf: u32, rd: u32, rn: u32, imm12: u32, sh12: bool) {
        let sh = u32::from(sh12) << 22;
        self.emit((sf << 31) | 0x1100_0000 | sh | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn sub_imm12(&mut self, sf: u32, rd: u32, rn: u32, imm12: u32, sh12: bool) {
        let sh = u32::from(sh12) << 22;
        self.emit((sf << 31) | 0x5100_0000 | sh | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn subs_imm12(&mut self, sf: u32, rd: u32, rn: u32, imm12: u32) {
        self.emit((sf << 31) | 0x7100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn logic_shifted(&mut self, sf: u32, opc: u32, n: u32, rd: u32, rn: u32, rm: u32, shift_type: u32, amt: u32) {
        self.emit(
            (sf << 31)
                | (opc << 29)
                | 0x0A00_0000
                | ((shift_type & 3) << 22)
                | (n << 21)
                | ((rm & 31) << 16)
                | ((amt & 63) << 10)
                | ((rn & 31) << 5)
                | (rd & 31),
        );
    }

    #[inline]
    fn madd(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, ra: u32) {
        self.emit((sf << 31) | 0x1B00_0000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn msub(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, ra: u32) {
        self.emit((sf << 31) | 0x1B00_8000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn smull(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9B20_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn umull(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9BA0_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn smulh(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9B40_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn umulh(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x9BC0_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn udiv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x1AC0_0800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn sdiv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32) {
        self.emit((sf << 31) | 0x1AC0_0C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn shift_var(&mut self, sf: u32, op2: u32, rd: u32, rn: u32, rm: u32) {
        // op2: 0=LSLV, 1=LSRV, 2=ASRV, 3=RORV
        self.emit((sf << 31) | 0x1AC0_2000 | ((rm & 31) << 16) | ((op2 & 3) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn ubfm(&mut self, sf: u32, rd: u32, rn: u32, immr: u32, imms: u32) {
        self.emit((sf << 31) | 0x5300_0000 | (sf << 22) | ((immr & 63) << 16) | ((imms & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn sbfm(&mut self, sf: u32, rd: u32, rn: u32, immr: u32, imms: u32) {
        self.emit((sf << 31) | 0x1300_0000 | (sf << 22) | ((immr & 63) << 16) | ((imms & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn bfm(&mut self, sf: u32, rd: u32, rn: u32, immr: u32, imms: u32) {
        self.emit((sf << 31) | 0x3300_0000 | (sf << 22) | ((immr & 63) << 16) | ((imms & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn extr(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, lsb: u32) {
        self.emit((sf << 31) | 0x1380_0000 | (sf << 22) | ((rm & 31) << 16) | ((lsb & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn rbit(&mut self, sf: u32, rd: u32, rn: u32) {
        self.emit((sf << 31) | 0x5AC0_0000 | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn rev16(&mut self, sf: u32, rd: u32, rn: u32) {
        self.emit((sf << 31) | 0x5AC0_0400 | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn rev32(&mut self, rd: u32, rn: u32) {
        self.emit(0xDAC0_0800 | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn rev(&mut self, sf: u32, rd: u32, rn: u32) {
        let opc = if sf == 1 { 0x0C00 } else { 0x0800 };
        self.emit((sf << 31) | 0x5AC0_0000 | opc | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn clz(&mut self, sf: u32, rd: u32, rn: u32) {
        self.emit((sf << 31) | 0x5AC0_1000 | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn cls(&mut self, sf: u32, rd: u32, rn: u32) {
        self.emit((sf << 31) | 0x5AC0_1400 | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn csel(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, cond: u32) {
        self.emit((sf << 31) | 0x1A80_0000 | ((rm & 31) << 16) | ((cond & 15) << 12) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn csinc(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, cond: u32) {
        self.emit((sf << 31) | 0x1A80_0400 | ((rm & 31) << 16) | ((cond & 15) << 12) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn csinv(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, cond: u32) {
        self.emit((sf << 31) | 0x5A80_0000 | ((rm & 31) << 16) | ((cond & 15) << 12) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn csneg(&mut self, sf: u32, rd: u32, rn: u32, rm: u32, cond: u32) {
        self.emit((sf << 31) | 0x5A80_0400 | ((rm & 31) << 16) | ((cond & 15) << 12) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline]
    fn cset(&mut self, sf: u32, rd: u32, cond: u32) {
        self.csinc(sf, rd, 31, 31, cond ^ 1);
    }

    #[inline]
    fn b_cond(&mut self, cond: u32, word_off: i32) {
        let imm19 = (word_off as u32) & 0x7_FFFF;
        self.emit(0x5400_0000 | (imm19 << 5) | (cond & 15));
    }

    // ---- NEON 128-bit Helpers ----
    #[inline]
    fn fmov_d_x(&mut self, vd: u32, xn: u32) {
        self.emit(0x9E67_0000 | ((xn & 31) << 5) | (vd & 31));
    }

    #[inline]
    fn ins_d1_x(&mut self, vd: u32, xn: u32) {
        self.emit(0x4E18_1C00 | ((xn & 31) << 5) | (vd & 31));
    }

    #[inline]
    fn umov_w_b0(&mut self, wd: u32, vn: u32) {
        // UMOV Wd, Vn.B[0]: 0x0E01_3C00
        self.emit(0x0E01_3C00 | ((vn & 31) << 5) | (wd & 31));
    }

    #[inline]
    fn vec_mov(&mut self, vd: u32, vn: u32) {
        if vd != vn {
            self.emit(0x4EA0_1C00 | ((vn & 31) << 16) | ((vn & 31) << 5) | (vd & 31));
        }
    }

    #[inline]
    fn mask_narrow(&mut self, ty: SuperType, rd: u32) {
        match ty {
            SuperType::I8 => self.ubfm(0, rd, rd, 0, 7),
            SuperType::I16 => self.ubfm(0, rd, rd, 0, 15),
            SuperType::I32 | SuperType::I64 | SuperType::V128 => {}
        }
    }

    #[inline]
    fn sext_narrow(&mut self, ty: SuperType, rd: u32, rn: u32) {
        match ty {
            SuperType::I8 => self.sbfm(0, rd, rn, 0, 7),
            SuperType::I16 => self.sbfm(0, rd, rn, 0, 15),
            SuperType::I32 | SuperType::I64 | SuperType::V128 => self.mov_reg(u32::from(ty == SuperType::I64), rd, rn),
        }
    }
}

/// Virtual-to-physical register assignment computed via exact liveness analysis.
struct RegPlan {
    vreg_to_phys: [u32; MAX_SUPER_REGS],
    used_callee_neon: bool,
}

fn allocate_regs(prog: &SuperProg) -> Option<RegPlan> {
    let n_in = prog.n_inputs as usize;
    let n_ops = prog.insts.len();
    let total = n_in + n_ops;
    if total == 0 || total > MAX_SUPER_REGS || !prog.is_valid() {
        return None;
    }

    let is_vec = prog.ty.is_vec();
    let pool = if is_vec { NEON_POOL } else { SCALAR_POOL };

    let mut last_use = [0usize; MAX_SUPER_REGS];
    // Inputs stay live throughout the loop body so multi-iteration harnesses can reuse inputs[1..n_in].
    for i in 0..n_in {
        last_use[i] = n_ops + 1;
    }
    if (prog.out_reg as usize) < total {
        last_use[prog.out_reg as usize] = n_ops + 1;
    }
    for (k, inst) in prog.insts.iter().enumerate() {
        let ar = inst.op.arity();
        if ar >= 1 {
            last_use[inst.a as usize] = last_use[inst.a as usize].max(k);
        }
        if ar >= 2 {
            last_use[inst.b as usize] = last_use[inst.b as usize].max(k);
        }
        if ar >= 3 {
            last_use[inst.c as usize] = last_use[inst.c as usize].max(k);
        }
    }

    let mut vreg_to_phys = [0u32; MAX_SUPER_REGS];
    let mut in_use = [false; 32];
    let mut used_callee_neon = false;

    let mut take_reg = |in_use: &mut [bool; 32]| -> Option<u32> {
        for &r in pool {
            if !in_use[r as usize] {
                in_use[r as usize] = true;
                if is_vec && (8..=15).contains(&r) {
                    used_callee_neon = true;
                }
                return Some(r);
            }
        }
        None
    };

    for i in 0..n_in {
        vreg_to_phys[i] = take_reg(&mut in_use)?;
    }

    for k in 0..n_ops {
        // Reclaim any temporary whose last use was strictly before `k`.
        for r in n_in..(n_in + k) {
            if last_use[r] < k {
                in_use[vreg_to_phys[r] as usize] = false;
            }
        }
        vreg_to_phys[n_in + k] = take_reg(&mut in_use)?;
    }

    Some(RegPlan { vreg_to_phys, used_callee_neon })
}

fn emit_super_inst(a: &mut Asm, inst: &SuperInst, rd: u32, ra: u32, rb: u32, rc: u32, ty: SuperType) -> Option<()> {
    if inst.op.is_vec() {
        return emit_neon_inst(a, inst, rd, ra, rb, rc);
    }
    let sf = u32::from(ty == SuperType::I64);
    let bits = ty.bits().min(64);
    let mask = ty.scalar_mask();
    let sm = ty.shift_mask();
    let is_narrow = matches!(ty, SuperType::I8 | SuperType::I16);

    use SuperOp::*;
    match inst.op {
        Nop => a.mov_imm(sf, rd, 0),
        Const => a.mov_imm(sf, rd, inst.imm & mask),
        Copy => a.mov_reg(sf, rd, ra),
        Add => {
            a.add_shifted(sf, rd, ra, rb, 0, 0);
            a.mask_narrow(ty, rd);
        }
        Sub => {
            a.sub_shifted(sf, rd, ra, rb, 0, 0);
            a.mask_narrow(ty, rd);
        }
        Mul => {
            a.madd(sf, rd, ra, rb, 31);
            a.mask_narrow(ty, rd);
        }
        MAdd => {
            a.madd(sf, rd, ra, rb, rc);
            a.mask_narrow(ty, rd);
        }
        MSub => {
            a.msub(sf, rd, ra, rb, rc);
            a.mask_narrow(ty, rd);
        }
        SMulH => match ty {
            SuperType::I64 => a.smulh(rd, ra, rb),
            SuperType::I32 => {
                a.smull(TMP0, ra, rb);
                a.ubfm(1, rd, TMP0, 32, 63);
            }
            SuperType::I8 | SuperType::I16 => {
                a.sext_narrow(ty, TMP0, ra);
                a.sext_narrow(ty, TMP1, rb);
                a.madd(0, TMP0, TMP0, TMP1, 31);
                a.ubfm(0, rd, TMP0, bits, 31);
                a.mask_narrow(ty, rd);
            }
            SuperType::V128 => return None,
        },
        UMulH => match ty {
            SuperType::I64 => a.umulh(rd, ra, rb),
            SuperType::I32 => {
                a.umull(TMP0, ra, rb);
                a.ubfm(1, rd, TMP0, 32, 63);
            }
            SuperType::I8 | SuperType::I16 => {
                a.madd(0, TMP0, ra, rb, 31);
                a.ubfm(0, rd, TMP0, bits, 31);
                a.mask_narrow(ty, rd);
            }
            SuperType::V128 => return None,
        },
        UDiv => {
            a.udiv(sf, rd, ra, rb);
            a.mask_narrow(ty, rd);
        }
        SDiv => {
            if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.sext_narrow(ty, TMP1, rb);
                a.sdiv(0, rd, TMP0, TMP1);
                a.mask_narrow(ty, rd);
            } else {
                a.sdiv(sf, rd, ra, rb);
            }
        }
        URem => {
            a.udiv(sf, TMP0, ra, rb);
            a.msub(sf, rd, TMP0, rb, ra);
            a.mask_narrow(ty, rd);
        }
        SRem => {
            if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.sext_narrow(ty, TMP1, rb);
                a.sdiv(0, TMP2, TMP0, TMP1);
                a.msub(0, rd, TMP2, TMP1, TMP0);
                a.mask_narrow(ty, rd);
            } else {
                a.sdiv(sf, TMP0, ra, rb);
                a.msub(sf, rd, TMP0, rb, ra);
            }
        }
        Neg => {
            a.sub_shifted(sf, rd, 31, ra, 0, 0);
            a.mask_narrow(ty, rd);
        }
        Abs => {
            if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.subs_imm12(0, 31, TMP0, 0);
                a.csneg(0, rd, TMP0, TMP0, COND_GE);
                a.mask_narrow(ty, rd);
            } else {
                a.subs_imm12(sf, 31, ra, 0);
                a.csneg(sf, rd, ra, ra, COND_GE);
            }
        }
        And => a.logic_shifted(sf, 0, 0, rd, ra, rb, 0, 0),
        Or => a.logic_shifted(sf, 1, 0, rd, ra, rb, 0, 0),
        Xor => a.logic_shifted(sf, 2, 0, rd, ra, rb, 0, 0),
        Not => {
            a.logic_shifted(sf, 1, 1, rd, 31, ra, 0, 0);
            a.mask_narrow(ty, rd);
        }
        Bic => {
            a.logic_shifted(sf, 0, 1, rd, ra, rb, 0, 0);
            a.mask_narrow(ty, rd);
        }
        Orn => {
            a.logic_shifted(sf, 1, 1, rd, ra, rb, 0, 0);
            a.mask_narrow(ty, rd);
        }
        Eon => {
            a.logic_shifted(sf, 2, 1, rd, ra, rb, 0, 0);
            a.mask_narrow(ty, rd);
        }
        Shl => {
            if is_narrow {
                a.mov_imm(0, TMP0, sm as u64);
                a.logic_shifted(0, 0, 0, TMP0, rb, TMP0, 0, 0);
                a.shift_var(0, 0, rd, ra, TMP0);
                a.mask_narrow(ty, rd);
            } else {
                a.shift_var(sf, 0, rd, ra, rb);
            }
        }
        LShr => {
            if is_narrow {
                a.mov_imm(0, TMP0, sm as u64);
                a.logic_shifted(0, 0, 0, TMP0, rb, TMP0, 0, 0);
                a.shift_var(0, 1, rd, ra, TMP0);
            } else {
                a.shift_var(sf, 1, rd, ra, rb);
            }
        }
        AShr => {
            if is_narrow {
                a.sext_narrow(ty, TMP1, ra);
                a.mov_imm(0, TMP0, sm as u64);
                a.logic_shifted(0, 0, 0, TMP0, rb, TMP0, 0, 0);
                a.shift_var(0, 2, rd, TMP1, TMP0);
                a.mask_narrow(ty, rd);
            } else {
                a.shift_var(sf, 2, rd, ra, rb);
            }
        }
        Ror => {
            if is_narrow {
                a.mov_imm(0, TMP0, sm as u64);
                a.logic_shifted(0, 0, 0, TMP0, rb, TMP0, 0, 0); // s
                a.shift_var(0, 1, TMP1, ra, TMP0); // ra >> s
                a.mov_imm(0, TMP2, bits as u64);
                a.sub_shifted(0, TMP2, TMP2, TMP0, 0, 0); // bits - s
                a.shift_var(0, 0, TMP2, ra, TMP2); // ra << (bits - s)
                a.logic_shifted(0, 1, 0, TMP1, TMP1, TMP2, 0, 0);
                a.subs_imm12(0, 31, TMP0, 0);
                a.csel(0, rd, ra, TMP1, COND_EQ);
                a.mask_narrow(ty, rd);
            } else {
                a.shift_var(sf, 3, rd, ra, rb);
            }
        }
        Extr => {
            let s = (inst.imm as u32) & sm;
            if s == 0 {
                a.mov_reg(sf, rd, rb);
            } else if is_narrow {
                a.ubfm(0, TMP0, rb, s, 31); // rb >> s
                let sh_l = bits - s;
                a.ubfm(0, TMP1, ra, (32 - sh_l) & 31, 31 - sh_l); // ra << (bits - s)
                a.logic_shifted(0, 1, 0, rd, TMP0, TMP1, 0, 0);
                a.mask_narrow(ty, rd);
            } else {
                a.extr(sf, rd, ra, rb, s);
            }
        }
        AddImm => {
            let v = inst.imm & mask;
            if v <= 0xFFF {
                a.add_imm12(sf, rd, ra, v as u32, false);
            } else if (v & 0xFFF) == 0 && (v >> 12) <= 0xFFF {
                a.add_imm12(sf, rd, ra, (v >> 12) as u32, true);
            } else {
                a.mov_imm(sf, TMP0, v);
                a.add_shifted(sf, rd, ra, TMP0, 0, 0);
            }
            a.mask_narrow(ty, rd);
        }
        SubImm => {
            let v = inst.imm & mask;
            if v <= 0xFFF {
                a.sub_imm12(sf, rd, ra, v as u32, false);
            } else if (v & 0xFFF) == 0 && (v >> 12) <= 0xFFF {
                a.sub_imm12(sf, rd, ra, (v >> 12) as u32, true);
            } else {
                a.mov_imm(sf, TMP0, v);
                a.sub_shifted(sf, rd, ra, TMP0, 0, 0);
            }
            a.mask_narrow(ty, rd);
        }
        AndImm => {
            a.mov_imm(sf, TMP0, inst.imm & mask);
            a.logic_shifted(sf, 0, 0, rd, ra, TMP0, 0, 0);
        }
        OrImm => {
            a.mov_imm(sf, TMP0, inst.imm & mask);
            a.logic_shifted(sf, 1, 0, rd, ra, TMP0, 0, 0);
        }
        XorImm => {
            a.mov_imm(sf, TMP0, inst.imm & mask);
            a.logic_shifted(sf, 2, 0, rd, ra, TMP0, 0, 0);
        }
        ShlImm => {
            let s = (inst.imm as u32) & sm;
            if s == 0 {
                a.mov_reg(sf, rd, ra);
            } else {
                let dsz = if sf == 1 { 64 } else { 32 };
                a.ubfm(sf, rd, ra, (dsz - s) & (dsz - 1), dsz - 1 - s);
                a.mask_narrow(ty, rd);
            }
        }
        LShrImm => {
            let s = (inst.imm as u32) & sm;
            if s == 0 {
                a.mov_reg(sf, rd, ra);
            } else {
                let dsz = if sf == 1 { 64 } else { 32 };
                a.ubfm(sf, rd, ra, s, dsz - 1);
            }
        }
        AShrImm => {
            let s = (inst.imm as u32) & sm;
            if s == 0 {
                a.mov_reg(sf, rd, ra);
            } else if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.sbfm(0, rd, TMP0, s, 31);
                a.mask_narrow(ty, rd);
            } else {
                let dsz = if sf == 1 { 64 } else { 32 };
                a.sbfm(sf, rd, ra, s, dsz - 1);
            }
        }
        RorImm => {
            let s = (inst.imm as u32) & sm;
            if s == 0 {
                a.mov_reg(sf, rd, ra);
            } else if is_narrow {
                a.ubfm(0, TMP0, ra, s, 31);
                let sh_l = bits - s;
                a.ubfm(0, TMP1, ra, (32 - sh_l) & 31, 31 - sh_l);
                a.logic_shifted(0, 1, 0, rd, TMP0, TMP1, 0, 0);
                a.mask_narrow(ty, rd);
            } else {
                a.extr(sf, rd, ra, ra, s);
            }
        }
        AddLsl | AddLsr | AddAsr | SubLsl | SubLsr | SubAsr | AndLsl | AndLsr | AndAsr | OrLsl | OrLsr | OrAsr
        | XorLsl | XorLsr | XorAsr => {
            let s = (inst.imm as u32) & sm;
            let shift_kind = match inst.op {
                AddLsl | SubLsl | AndLsl | OrLsl | XorLsl => 0u32,
                AddLsr | SubLsr | AndLsr | OrLsr | XorLsr => 1u32,
                _ => 2u32,
            };
            if is_narrow {
                if s == 0 {
                    a.mov_reg(0, TMP0, rb);
                } else if shift_kind == 0 {
                    a.ubfm(0, TMP0, rb, (32 - s) & 31, 31 - s);
                } else if shift_kind == 1 {
                    a.ubfm(0, TMP0, rb, s, 31);
                } else {
                    a.sext_narrow(ty, TMP1, rb);
                    a.sbfm(0, TMP0, TMP1, s, 31);
                }
                match inst.op {
                    AddLsl | AddLsr | AddAsr => a.add_shifted(0, rd, ra, TMP0, 0, 0),
                    SubLsl | SubLsr | SubAsr => a.sub_shifted(0, rd, ra, TMP0, 0, 0),
                    AndLsl | AndLsr | AndAsr => a.logic_shifted(0, 0, 0, rd, ra, TMP0, 0, 0),
                    OrLsl | OrLsr | OrAsr => a.logic_shifted(0, 1, 0, rd, ra, TMP0, 0, 0),
                    _ => a.logic_shifted(0, 2, 0, rd, ra, TMP0, 0, 0),
                }
                a.mask_narrow(ty, rd);
            } else {
                match inst.op {
                    AddLsl | AddLsr | AddAsr => a.add_shifted(sf, rd, ra, rb, shift_kind, s),
                    SubLsl | SubLsr | SubAsr => a.sub_shifted(sf, rd, ra, rb, shift_kind, s),
                    AndLsl | AndLsr | AndAsr => a.logic_shifted(sf, 0, 0, rd, ra, rb, shift_kind, s),
                    OrLsl | OrLsr | OrAsr => a.logic_shifted(sf, 1, 0, rd, ra, rb, shift_kind, s),
                    _ => a.logic_shifted(sf, 2, 0, rd, ra, rb, shift_kind, s),
                }
            }
        }
        Clz => {
            a.clz(sf, rd, ra);
            if is_narrow {
                a.sub_imm12(0, rd, rd, 32 - bits, false);
            }
        }
        Cls => {
            if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.cls(0, rd, TMP0);
                a.sub_imm12(0, rd, rd, 32 - bits, false);
            } else {
                a.cls(sf, rd, ra);
            }
        }
        Ctz => {
            if is_narrow {
                a.mov_imm(0, TMP0, 1u64 << bits);
                a.logic_shifted(0, 1, 0, TMP0, ra, TMP0, 0, 0);
                a.rbit(0, TMP0, TMP0);
                a.clz(0, rd, TMP0);
            } else {
                a.rbit(sf, TMP0, ra);
                a.clz(sf, rd, TMP0);
            }
        }
        Rbit => {
            a.rbit(sf, rd, ra);
            if is_narrow {
                a.ubfm(0, rd, rd, 32 - bits, 31);
            }
        }
        Popcnt => {
            // Zero-extend scalar into 64-bit TMP0 -> fmov d31, xTMP0 -> cnt v31.8b -> addv b31, v31.8b -> umov wd, v31.b[0]
            if sf == 0 {
                a.mov_reg(0, TMP0, ra); // 32-bit write clears upper 32 bits of X15
            } else {
                a.mov_reg(1, TMP0, ra);
            }
            a.fmov_d_x(VTMP2, TMP0);
            // CNT V31.8B, V31.8B (Q=0): 0x0E20_5800
            a.emit(0x0E20_5800 | (VTMP2 << 5) | VTMP2);
            // ADDV B31, V31.8B (Q=0): 0x0E31_B800
            a.emit(0x0E31_B800 | (VTMP2 << 5) | VTMP2);
            a.umov_w_b0(rd, VTMP2);
        }
        Rev16 => match ty {
            SuperType::I8 => a.mov_reg(0, rd, ra),
            SuperType::I16 => {
                a.rev16(0, rd, ra);
                a.mask_narrow(ty, rd);
            }
            SuperType::I32 => a.rev16(0, rd, ra),
            SuperType::I64 => a.rev16(1, rd, ra),
            SuperType::V128 => return None,
        },
        Rev32 => match ty {
            SuperType::I8 => a.mov_reg(0, rd, ra),
            SuperType::I16 => {
                a.rev16(0, rd, ra);
                a.mask_narrow(ty, rd);
            }
            SuperType::I32 => a.rev(0, rd, ra),
            SuperType::I64 => a.rev32(rd, ra),
            SuperType::V128 => return None,
        },
        Rev64 => match ty {
            SuperType::I8 => a.mov_reg(0, rd, ra),
            SuperType::I16 => {
                a.rev16(0, rd, ra);
                a.mask_narrow(ty, rd);
            }
            SuperType::I32 => a.rev(0, rd, ra),
            SuperType::I64 => a.rev(1, rd, ra),
            SuperType::V128 => return None,
        },
        Ubfx => {
            let lsb = inst.bf_lsb().min(bits - 1);
            let fw = inst.bf_width().clamp(1, bits - lsb);
            a.ubfm(sf, rd, ra, lsb, lsb + fw - 1);
        }
        Sbfx => {
            let lsb = inst.bf_lsb().min(bits - 1);
            let fw = inst.bf_width().clamp(1, bits - lsb);
            a.sbfm(sf, rd, ra, lsb, lsb + fw - 1);
            a.mask_narrow(ty, rd);
        }
        Bfi => {
            let lsb = inst.bf_lsb().min(bits - 1);
            let fw = inst.bf_width().clamp(1, bits - lsb);
            let dsz = if sf == 1 { 64 } else { 32 };
            let immr = (dsz - lsb) % dsz;
            let imms = fw - 1;
            if rd == rb {
                a.mov_reg(sf, TMP0, rb);
                a.mov_reg(sf, rd, ra);
                a.bfm(sf, rd, TMP0, immr, imms);
            } else {
                a.mov_reg(sf, rd, ra);
                a.bfm(sf, rd, rb, immr, imms);
            }
            a.mask_narrow(ty, rd);
        }
        ICmpEq => {
            a.subs_reg(sf, 31, ra, rb);
            a.cset(sf, rd, COND_EQ);
        }
        ICmpNe => {
            a.subs_reg(sf, 31, ra, rb);
            a.cset(sf, rd, COND_NE);
        }
        ICmpULt => {
            a.subs_reg(sf, 31, ra, rb);
            a.cset(sf, rd, COND_CC);
        }
        ICmpULe => {
            a.subs_reg(sf, 31, ra, rb);
            a.cset(sf, rd, COND_LS);
        }
        ICmpSLt => {
            if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.sext_narrow(ty, TMP1, rb);
                a.subs_reg(0, 31, TMP0, TMP1);
                a.cset(0, rd, COND_LT);
            } else {
                a.subs_reg(sf, 31, ra, rb);
                a.cset(sf, rd, COND_LT);
            }
        }
        ICmpSLe => {
            if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.sext_narrow(ty, TMP1, rb);
                a.subs_reg(0, 31, TMP0, TMP1);
                a.cset(0, rd, COND_LE);
            } else {
                a.subs_reg(sf, 31, ra, rb);
                a.cset(sf, rd, COND_LE);
            }
        }
        ICmpEq0 => {
            a.subs_imm12(sf, 31, ra, 0);
            a.cset(sf, rd, COND_EQ);
        }
        ICmpSGe0 => {
            if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.subs_imm12(0, 31, TMP0, 0);
                a.cset(0, rd, COND_GE);
            } else {
                a.subs_imm12(sf, 31, ra, 0);
                a.cset(sf, rd, COND_GE);
            }
        }
        CSel => {
            a.subs_imm12(sf, 31, ra, 0);
            a.csel(sf, rd, rb, rc, COND_NE);
        }
        CSInc => {
            a.subs_imm12(sf, 31, ra, 0);
            a.csinc(sf, rd, rb, rc, COND_NE);
            a.mask_narrow(ty, rd);
        }
        CSInv => {
            a.subs_imm12(sf, 31, ra, 0);
            a.csinv(sf, rd, rb, rc, COND_NE);
            a.mask_narrow(ty, rd);
        }
        CSNeg => {
            a.subs_imm12(sf, 31, ra, 0);
            a.csneg(sf, rd, rb, rc, COND_NE);
            a.mask_narrow(ty, rd);
        }
        MinS => {
            if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.sext_narrow(ty, TMP1, rb);
                a.subs_reg(0, 31, TMP0, TMP1);
                a.csel(0, rd, ra, rb, COND_LE);
            } else {
                a.subs_reg(sf, 31, ra, rb);
                a.csel(sf, rd, ra, rb, COND_LE);
            }
        }
        MaxS => {
            if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.sext_narrow(ty, TMP1, rb);
                a.subs_reg(0, 31, TMP0, TMP1);
                a.csel(0, rd, ra, rb, COND_GE);
            } else {
                a.subs_reg(sf, 31, ra, rb);
                a.csel(sf, rd, ra, rb, COND_GE);
            }
        }
        MinU => {
            a.subs_reg(sf, 31, ra, rb);
            a.csel(sf, rd, ra, rb, COND_LS);
        }
        MaxU => {
            a.subs_reg(sf, 31, ra, rb);
            a.csel(sf, rd, ra, rb, COND_CS);
        }
        SatAddU => {
            if is_narrow {
                a.add_shifted(0, TMP0, ra, rb, 0, 0);
                a.mov_imm(0, TMP1, mask);
                a.subs_reg(0, 31, TMP0, TMP1);
                a.csel(0, rd, TMP0, TMP1, COND_LS);
            } else {
                a.adds_reg(sf, TMP0, ra, rb);
                a.csinv(sf, rd, TMP0, 31, COND_CC);
            }
        }
        SatSubU => {
            a.subs_reg(sf, TMP0, ra, rb);
            a.csel(sf, rd, TMP0, 31, COND_CS);
        }
        SatAddS | SatSubS => {
            let is_add = inst.op == SatAddS;
            if is_narrow {
                a.sext_narrow(ty, TMP0, ra);
                a.sext_narrow(ty, TMP1, rb);
                if is_add {
                    a.add_shifted(0, TMP0, TMP0, TMP1, 0, 0);
                } else {
                    a.sub_shifted(0, TMP0, TMP0, TMP1, 0, 0);
                }
                let min_s = (-(1i32 << (bits - 1))) as u32 as u64;
                let max_s = ((1i32 << (bits - 1)) - 1) as u32 as u64;
                a.mov_imm(0, TMP1, max_s);
                a.subs_reg(0, 31, TMP0, TMP1);
                a.csel(0, TMP0, TMP0, TMP1, COND_LE);
                a.mov_imm(0, TMP1, min_s);
                a.subs_reg(0, 31, TMP0, TMP1);
                a.csel(0, rd, TMP0, TMP1, COND_GE);
                a.mask_narrow(ty, rd);
            } else {
                let dsz = if sf == 1 { 64 } else { 32 };
                let int_min = 1u64 << (dsz - 1);
                if is_add {
                    a.adds_reg(sf, TMP0, ra, rb);
                } else {
                    a.subs_reg(sf, TMP0, ra, rb);
                }
                // Branchless saturation without clobbering NZCV:
                // TMP1 = (TMP0 >> (dsz-1)) ^ INT_MIN  ->  INT_MAX if TMP0 < 0, else INT_MIN.
                a.sbfm(sf, TMP1, TMP0, dsz - 1, dsz - 1);
                a.mov_imm(sf, TMP2, int_min);
                a.logic_shifted(sf, 2, 0, TMP1, TMP1, TMP2, 0, 0);
                a.csel(sf, rd, TMP0, TMP1, COND_VC);
            }
        }
        SExt => {
            let from_bits = (inst.imm as u32).clamp(1, bits);
            a.sbfm(sf, rd, ra, 0, from_bits - 1);
            a.mask_narrow(ty, rd);
        }
        ZExt | Trunc => {
            let w = (inst.imm as u32).clamp(1, bits);
            a.ubfm(sf, rd, ra, 0, w - 1);
        }
        _ => return None,
    }
    Some(())
}

fn emit_neon_inst(a: &mut Asm, inst: &SuperInst, vd: u32, va: u32, vb: u32, vc: u32) -> Option<()> {
    use SuperOp::*;
    let (d, na, nb, nc) = (vd & 31, va & 31, vb & 31, vc & 31);
    match inst.op {
        ConstVec => {
            a.mov_imm(1, TMP0, inst.imm);
            a.mov_imm(1, TMP1, inst.imm_hi);
            a.fmov_d_x(d, TMP0);
            a.ins_d1_x(d, TMP1);
        }
        VecAdd16B => a.emit(0x4E20_8400 | (0 << 22) | (nb << 16) | (na << 5) | d),
        VecAdd8H => a.emit(0x4E20_8400 | (1 << 22) | (nb << 16) | (na << 5) | d),
        VecAdd4S => a.emit(0x4E20_8400 | (2 << 22) | (nb << 16) | (na << 5) | d),
        VecAdd2D => a.emit(0x4E20_8400 | (3 << 22) | (nb << 16) | (na << 5) | d),
        VecSub16B => a.emit(0x6E20_8400 | (0 << 22) | (nb << 16) | (na << 5) | d),
        VecSub8H => a.emit(0x6E20_8400 | (1 << 22) | (nb << 16) | (na << 5) | d),
        VecSub4S => a.emit(0x6E20_8400 | (2 << 22) | (nb << 16) | (na << 5) | d),
        VecSub2D => a.emit(0x6E20_8400 | (3 << 22) | (nb << 16) | (na << 5) | d),
        VecMul8H => a.emit(0x4E20_9C00 | (1 << 22) | (nb << 16) | (na << 5) | d),
        VecMul4S => a.emit(0x4E20_9C00 | (2 << 22) | (nb << 16) | (na << 5) | d),
        VecAbs4S => a.emit(0x4E20_B800 | (2 << 22) | (na << 5) | d),
        VecAbs2D => a.emit(0x4E20_B800 | (3 << 22) | (na << 5) | d),
        VecSMin16B => a.emit(0x4E20_6C00 | (0 << 22) | (nb << 16) | (na << 5) | d),
        VecSMax16B => a.emit(0x4E20_6400 | (0 << 22) | (nb << 16) | (na << 5) | d),
        VecUMin16B => a.emit(0x6E20_6C00 | (0 << 22) | (nb << 16) | (na << 5) | d),
        VecUMax16B => a.emit(0x6E20_6400 | (0 << 22) | (nb << 16) | (na << 5) | d),
        VecSMin4S => a.emit(0x4E20_6C00 | (2 << 22) | (nb << 16) | (na << 5) | d),
        VecSMax4S => a.emit(0x4E20_6400 | (2 << 22) | (nb << 16) | (na << 5) | d),
        VecUMin4S => a.emit(0x6E20_6C00 | (2 << 22) | (nb << 16) | (na << 5) | d),
        VecUMax4S => a.emit(0x6E20_6400 | (2 << 22) | (nb << 16) | (na << 5) | d),
        VecCmEq16B => a.emit(0x6E20_8C00 | (0 << 22) | (nb << 16) | (na << 5) | d),
        VecCmEq4S => a.emit(0x6E20_8C00 | (2 << 22) | (nb << 16) | (na << 5) | d),
        VecCmGt4S => a.emit(0x4E20_3400 | (2 << 22) | (nb << 16) | (na << 5) | d),
        VecCmGt2D => a.emit(0x4E20_3400 | (3 << 22) | (nb << 16) | (na << 5) | d),
        VecAnd => a.emit(0x4E20_1C00 | (nb << 16) | (na << 5) | d),
        VecBic => a.emit(0x4E60_1C00 | (nb << 16) | (na << 5) | d),
        VecOr => a.emit(0x4EA0_1C00 | (nb << 16) | (na << 5) | d),
        VecXor => a.emit(0x6E20_1C00 | (nb << 16) | (na << 5) | d),
        VecNot => a.emit(0x6E20_5800 | (na << 5) | d),
        VecBsl | VecBit | VecBif => {
            // BSL/BIT/BIF overwrite Vd in place using original Vd as operand `a`, Vn as `b`, Vm as `c`.
            let op_base = match inst.op {
                VecBsl => 0x6E60_1C00u32,
                VecBit => 0x6EA0_1C00u32,
                _ => 0x6EE0_1C00u32,
            };
            let sb = if nb == d {
                a.vec_mov(VTMP0, nb);
                VTMP0
            } else {
                nb
            };
            let sc = if nc == d {
                a.vec_mov(VTMP1, nc);
                VTMP1
            } else {
                nc
            };
            a.vec_mov(d, na);
            a.emit(op_base | (sc << 16) | (sb << 5) | d);
        }
        VecShl4S => {
            let s = (inst.imm as u32) & 31;
            if s == 0 {
                a.vec_mov(d, na);
            } else {
                a.emit(0x4F00_5400 | ((32 + s) << 16) | (na << 5) | d);
            }
        }
        VecUShr4S => {
            let s = (inst.imm as u32) & 31;
            if s == 0 {
                a.vec_mov(d, na);
            } else {
                a.emit(0x6F00_0400 | ((64 - s) << 16) | (na << 5) | d);
            }
        }
        VecSShr4S => {
            let s = (inst.imm as u32) & 31;
            if s == 0 {
                a.vec_mov(d, na);
            } else {
                a.emit(0x4F00_0400 | ((64 - s) << 16) | (na << 5) | d);
            }
        }
        VecShl2D => {
            let s = (inst.imm as u32) & 63;
            if s == 0 {
                a.vec_mov(d, na);
            } else {
                a.emit(0x4F00_5400 | ((64 + s) << 16) | (na << 5) | d);
            }
        }
        VecCnt => a.emit(0x4E20_5800 | (na << 5) | d),
        VecAddv16B => a.emit(0x4E31_B800 | (na << 5) | d),
        VecAddv4S => a.emit(0x4EB1_B800 | (na << 5) | d),
        VecEor3 => a.emit(0xCE00_0000 | (nb << 16) | (nc << 10) | (na << 5) | d),
        VecPmull => a.emit(0x0EE0_E000 | (nb << 16) | (na << 5) | d),
        _ => return None,
    }
    Some(())
}

/// Emits the body instructions of `prog` using `plan`, returning the body size in bytes.
fn emit_body(a: &mut Asm, prog: &SuperProg, plan: &RegPlan) -> Option<u32> {
    let start_words = a.words.len();
    let n_in = prog.n_inputs as usize;
    for (k, inst) in prog.insts.iter().enumerate() {
        let rd = plan.vreg_to_phys[n_in + k];
        let ra = plan.vreg_to_phys.get(inst.a as usize).copied().unwrap_or(0);
        let rb = plan.vreg_to_phys.get(inst.b as usize).copied().unwrap_or(0);
        let rc = plan.vreg_to_phys.get(inst.c as usize).copied().unwrap_or(0);
        emit_super_inst(a, inst, rd, ra, rb, rc, prog.ty)?;
    }
    Some(((a.words.len() - start_words) * 4) as u32)
}

/// Emits a complete ABI-compliant ARM64 function:
/// `extern "C" fn(in_ptr: *const Val128, out_ptr: *mut Val128, iters: u64)`
///
/// - When `iters == 1` and `unroll == 1`: single-shot functional evaluation (for bit-exact verification).
/// - When `iters > 1`: executes `iters / unroll` loop iterations of `unroll` chained body copies,
///   optionally padding the loop header to a 64-byte boundary relative to `region_base_addr`.
fn compile_harness(
    prog: &SuperProg,
    unroll: u8,
    align64: bool,
    mode: BenchMode,
    region_base_addr: usize,
) -> Option<(Vec<u32>, u32)> {
    let plan = allocate_regs(prog)?;
    let unroll = unroll.clamp(1, 8);
    let mut a = Asm::new();

    // Frame size: 160 bytes (callee-saved x19..x28 = 80B + d8..d15 = 64B + x29,x30 = 16B).
    let save_neon = plan.used_callee_neon;
    let frame_bytes: i32 = if save_neon { 160 } else { 96 };

    // Prologue: save x19..x28, x29, x30 (and d8..d15 if used).
    a.stp_x_pre(19, 20, 31, -frame_bytes);
    a.stp_x_off(21, 22, 31, 16);
    a.stp_x_off(23, 24, 31, 32);
    a.stp_x_off(25, 26, 31, 48);
    a.stp_x_off(27, 28, 31, 64);
    a.stp_x_off(29, 30, 31, 80);
    if save_neon {
        a.stp_d_off(8, 9, 31, 96);
        a.stp_d_off(10, 11, 31, 112);
        a.stp_d_off(12, 13, 31, 128);
        a.stp_d_off(14, 15, 31, 144);
    }

    // Preserve ABI args: x28 = out_ptr (x1), x27 = loop_count (x2), TMP2 = in_ptr (x0).
    a.mov_reg(1, 28, 1);
    a.mov_reg(1, 27, 2);
    a.mov_reg(1, TMP2, 0);

    // Load live inputs from in_ptr (`Val128` stride = 16 bytes).
    let n_in = prog.n_inputs as usize;
    let is_vec = prog.ty.is_vec();
    let sf = u32::from(prog.ty == SuperType::I64);
    for i in 0..n_in {
        let p = plan.vreg_to_phys[i];
        if is_vec {
            a.ldr_q_off(p, TMP2, (i * 16) as u32);
        } else {
            a.ldr_x_off(p, TMP2, (i * 16) as u32);
            a.mask_narrow(prog.ty, p);
        }
    }

    // If loop_count == 0, jump straight to store/epilogue.
    let cbz_idx = a.words.len();
    a.emit(NOP_WORD); // patched below with `cbz x27, epilogue`

    // Align loop entry address to 64-byte boundary (or explicitly non-64-byte offset 28 when align64 == false).
    let target_mod = if align64 { 0usize } else { 28usize };
    while ((region_base_addr + a.words.len() * 4) & 63) != target_mod {
        a.emit(NOP_WORD);
    }

    let loop_start = a.words.len();
    let mut body_bytes = 0u32;
    let out_phys = plan.vreg_to_phys[prog.out_reg as usize];

    for u in 0..unroll {
        let b = emit_body(&mut a, prog, &plan)?;
        if u == 0 {
            body_bytes = b;
        }
        // Feed output back into input 0 so Apple Silicon OOO cannot hoist/DCE the loop body.
        if n_in > 0 {
            let in0 = plan.vreg_to_phys[0];
            match mode {
                BenchMode::Latency => {
                    if is_vec {
                        a.vec_mov(in0, out_phys);
                    } else {
                        a.mov_reg(sf, in0, out_phys);
                    }
                }
                BenchMode::Throughput => {
                    // Mix output via lightweight EOR on the final unroll step only, allowing
                    // earlier unrolled copies to overlap across execution pipes while staying live.
                    if u + 1 == unroll {
                        if is_vec {
                            a.emit(0x6E20_1C00 | (out_phys << 16) | (in0 << 5) | in0);
                        } else {
                            a.logic_shifted(sf, 2, 0, in0, in0, out_phys, 0, 0);
                        }
                    }
                }
            }
        }
    }

    // Decrement loop counter and branch if non-zero (`subs x27, x27, #1; b.ne loop_start`).
    a.subs_imm12(1, 27, 27, 1);
    let bne_off = (loop_start as i32) - (a.words.len() as i32);
    a.b_cond(COND_NE, bne_off);

    let after_loop = a.words.len();
    let cbz_off = (after_loop as i32) - (cbz_idx as i32);
    a.words[cbz_idx] = 0xB400_0000 | (((cbz_off as u32) & 0x7_FFFF) << 5) | 27;

    // Store final output to *out_ptr (`x28`).
    if is_vec {
        a.str_q_off(out_phys, 28, 0);
    } else {
        // Mask narrow scalar and zero `hi` word.
        if sf == 0 {
            // Ensure upper 32 bits are zeroed before 64-bit store.
            a.mov_reg(0, TMP0, out_phys);
            a.mask_narrow(prog.ty, TMP0);
            a.str_x_off(TMP0, 28, 0);
        } else {
            a.str_x_off(out_phys, 28, 0);
        }
        a.str_x_off(31, 28, 8);
    }

    // Epilogue: restore callee-saved registers and return.
    if save_neon {
        a.ldp_d_off(8, 9, 31, 96);
        a.ldp_d_off(10, 11, 31, 112);
        a.ldp_d_off(12, 13, 31, 128);
        a.ldp_d_off(14, 15, 31, 144);
    }
    a.ldp_x_off(21, 22, 31, 16);
    a.ldp_x_off(23, 24, 31, 32);
    a.ldp_x_off(25, 26, 31, 48);
    a.ldp_x_off(27, 28, 31, 64);
    a.ldp_x_off(29, 30, 31, 80);
    a.ldp_x_post(19, 20, 31, frame_bytes);
    a.emit(RET_WORD);

    Some((a.words, body_bytes))
}

// ============================================================================
// Topological Instruction Schedule Generator
// ============================================================================

#[derive(Clone, Copy)]
enum SchedPolicy {
    Original,
    CriticalPathFirst,
    MinRegPressure,
    MaxIlpBfs,
    HighLatencyEarly,
    InterleavePorts,
}

/// Enumerates up to `max_schedules` distinct, semantics-preserving topological schedules of `prog`.
pub fn enumerate_schedules(prog: &SuperProg, max_schedules: usize) -> Vec<SuperProg> {
    let canon = prog.dce();
    let max_s = max_schedules.max(1);
    if canon.insts.len() <= 1 || max_s == 1 {
        return vec![canon];
    }

    let policies = [
        SchedPolicy::Original,
        SchedPolicy::CriticalPathFirst,
        SchedPolicy::MinRegPressure,
        SchedPolicy::MaxIlpBfs,
        SchedPolicy::HighLatencyEarly,
        SchedPolicy::InterleavePorts,
    ];

    let mut seen = HashSet::with_capacity(max_s);
    let mut out = Vec::with_capacity(max_s);

    for policy in policies {
        if out.len() >= max_s {
            break;
        }
        let sched = match policy {
            SchedPolicy::Original => canon.clone(),
            _ => list_schedule(&canon, policy),
        };
        if sched.is_valid() && seen.insert(sched.canonical_hash()) {
            out.push(sched);
        }
    }
    out
}

fn list_schedule(prog: &SuperProg, policy: SchedPolicy) -> SuperProg {
    let n_in = prog.n_inputs as usize;
    let n_ops = prog.insts.len();
    if n_ops <= 1 {
        return prog.clone();
    }

    // Build DAG edges between instruction indices 0..n_ops.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_ops];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_ops];
    let mut in_deg = vec![0usize; n_ops];
    let mut lat = vec![0u32; n_ops];
    let mut port_class = vec![0u8; n_ops]; // 0=ALU, 1=MUL/DIV, 2=NEON

    for (k, inst) in prog.insts.iter().enumerate() {
        let info = AppleCostModel::op_info(inst.op, prog.ty, inst.imm);
        lat[k] = info.lat_x10 as u32;
        port_class[k] = if info.neon_uops > 0 {
            2
        } else if info.mul_uops > 0 || info.div_uops > 0 {
            1
        } else {
            0
        };
        let ar = inst.op.arity();
        let ops_in = [inst.a, inst.b, inst.c];
        for &r in ops_in.iter().take(ar as usize) {
            if (r as usize) >= n_in {
                let p = (r as usize) - n_in;
                if p < k && !preds[k].contains(&p) {
                    preds[k].push(p);
                    succs[p].push(k);
                    in_deg[k] += 1;
                }
            }
        }
    }

    // Compute remaining critical-path height from each node to sink.
    let mut height = vec![0u32; n_ops];
    for k in (0..n_ops).rev() {
        let mut h = lat[k];
        for &s in &succs[k] {
            h = h.max(lat[k] + height[s]);
        }
        height[k] = h;
    }

    // Track remaining uses of each producer for MinRegPressure.
    let mut rem_uses: Vec<usize> = succs.iter().map(|v| v.len()).collect();
    if (prog.out_reg as usize) >= n_in {
        let out_k = (prog.out_reg as usize) - n_in;
        if out_k < n_ops {
            rem_uses[out_k] += 1;
        }
    }

    let mut ready: Vec<usize> = (0..n_ops).filter(|&k| in_deg[k] == 0).collect();
    let mut order: Vec<usize> = Vec::with_capacity(n_ops);
    let mut depth = vec![0usize; n_ops];
    let mut last_port: u8 = 255;

    while !ready.is_empty() {
        let pick_pos = match policy {
            SchedPolicy::Original => 0,
            SchedPolicy::CriticalPathFirst => ready
                .iter()
                .enumerate()
                .max_by_key(|&(_, &k)| (height[k], std::cmp::Reverse(k)))
                .map(|(i, _)| i)
                .unwrap_or(0),
            SchedPolicy::MinRegPressure => ready
                .iter()
                .enumerate()
                .max_by_key(|&(_, &k)| {
                    // Prefer nodes that kill the most live predecessors right now.
                    let kills = preds[k].iter().filter(|&&p| rem_uses[p] == 1).count();
                    (kills, std::cmp::Reverse(succs[k].len()), std::cmp::Reverse(k))
                })
                .map(|(i, _)| i)
                .unwrap_or(0),
            SchedPolicy::MaxIlpBfs => ready
                .iter()
                .enumerate()
                .min_by_key(|&(_, &k)| (depth[k], k))
                .map(|(i, _)| i)
                .unwrap_or(0),
            SchedPolicy::HighLatencyEarly => ready
                .iter()
                .enumerate()
                .max_by_key(|&(_, &k)| (lat[k], height[k], std::cmp::Reverse(k)))
                .map(|(i, _)| i)
                .unwrap_or(0),
            SchedPolicy::InterleavePorts => ready
                .iter()
                .enumerate()
                .max_by_key(|&(_, &k)| {
                    let diff_port = u8::from(port_class[k] != last_port);
                    (diff_port, height[k], std::cmp::Reverse(k))
                })
                .map(|(i, _)| i)
                .unwrap_or(0),
        };

        let k = ready.remove(pick_pos);
        order.push(k);
        last_port = port_class[k];

        for &p in &preds[k] {
            rem_uses[p] = rem_uses[p].saturating_sub(1);
        }
        for &s in &succs[k] {
            depth[s] = depth[s].max(depth[k] + 1);
            in_deg[s] -= 1;
            if in_deg[s] == 0 {
                ready.push(s);
            }
        }
    }

    if order.len() != n_ops {
        return prog.clone();
    }

    // Remap virtual register indices according to `order`.
    let mut old_to_new = vec![0u8; n_in + n_ops];
    for i in 0..n_in {
        old_to_new[i] = i as u8;
    }
    let mut new_insts = Vec::with_capacity(n_ops);
    for (new_idx, &old_k) in order.iter().enumerate() {
        let mut ni = prog.insts[old_k];
        let ar = ni.op.arity();
        if ar >= 1 {
            ni.a = old_to_new[ni.a as usize];
        }
        if ar >= 2 {
            ni.b = old_to_new[ni.b as usize];
        }
        if ar >= 3 {
            ni.c = old_to_new[ni.c as usize];
        }
        old_to_new[n_in + old_k] = (n_in + new_idx) as u8;
        new_insts.push(ni);
    }

    SuperProg {
        ty: prog.ty,
        n_inputs: prog.n_inputs,
        insts: new_insts,
        out_reg: old_to_new[prog.out_reg as usize],
        live_in_types: prog.live_in_types,
    }
}

// ============================================================================
// Live Hardware-in-the-Loop Oracle
// ============================================================================

/// Live Apple Silicon `MAP_JIT` Hardware-in-the-Loop (HIL) Cycle-Counter Oracle.
pub struct BenchOracle {
    cfg: OracleConfig,
}

impl BenchOracle {
    pub fn new(cfg: OracleConfig) -> Self {
        Self { cfg }
    }

    pub fn with_defaults() -> Self {
        Self::new(OracleConfig::default())
    }

    #[inline]
    pub fn config(&self) -> &OracleConfig {
        &self.cfg
    }

    /// Compiles `prog` into `MAP_JIT` memory and executes it single-shot on `inputs`.
    /// Returns `None` if unsupported on this host or if `prog` cannot be encoded.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn eval_prog_jit(&self, prog: &SuperProg, inputs: &[Val128]) -> Option<Val128> {
        let mut region = jit_mem::JitRegion::alloc(4096)?;
        let (words, _) = compile_harness(prog, 1, true, BenchMode::Latency, region.base_addr())?;
        let entry = region.write_code(&words)?;
        let f: extern "C" fn(*const Val128, *mut Val128, u64) = unsafe { std::mem::transmute(entry) };

        let mut in_buf = [Val128::ZERO; MAX_SUPER_INPUTS];
        let n_in = (prog.n_inputs as usize).min(MAX_SUPER_INPUTS).min(inputs.len());
        for i in 0..n_in {
            in_buf[i] = inputs[i].mask_for(prog.ty);
        }
        let mut out = Val128::ZERO;
        f(in_buf.as_ptr(), &mut out, 1);
        Some(out.mask_for(prog.ty))
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    pub fn eval_prog_jit(&self, _prog: &SuperProg, _inputs: &[Val128]) -> Option<Val128> {
        None
    }

    /// Bit-verifies JIT execution of `prog` against [`eval_prog_cpu`] across `bank` vectors.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn verify_jit_against_cpu(&self, prog: &SuperProg, bank: Option<&VecBank>) -> bool {
        let mut region = match jit_mem::JitRegion::alloc(4096) {
            Some(r) => r,
            None => return false,
        };
        let (words, _) = match compile_harness(prog, 1, true, BenchMode::Latency, region.base_addr()) {
            Some(c) => c,
            None => return false,
        };
        let entry = match region.write_code(&words) {
            Some(p) => p,
            None => return false,
        };
        let f: extern "C" fn(*const Val128, *mut Val128, u64) = unsafe { std::mem::transmute(entry) };

        let owned_bank;
        let check_bank = match bank {
            Some(b) if !b.is_empty() && b.ty == prog.ty && b.n_inputs == prog.n_inputs => b,
            _ => {
                owned_bank = VecBank::generate_for(prog, self.cfg.verify_vectors.max(8), 0xC0DE_5AFE);
                &owned_bank
            }
        };

        let n_check = check_bank.len().min(self.cfg.verify_vectors.max(1));
        let n_in = (prog.n_inputs as usize).min(MAX_SUPER_INPUTS);
        for i in 0..n_check {
            let inp = &check_bank.inputs[i];
            let expected = eval_prog_cpu(prog, &inp[..n_in]).mask_for(prog.ty);
            let mut got = Val128::ZERO;
            f(inp.as_ptr(), &mut got, 1);
            if got.mask_for(prog.ty) != expected {
                return false;
            }
        }
        true
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    pub fn verify_jit_against_cpu(&self, _prog: &SuperProg, _bank: Option<&VecBank>) -> bool {
        false
    }

    /// Times a single `(prog, unroll, align64)` configuration directly on Apple Silicon hardware.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn benchmark_single(
        &self,
        prog: &SuperProg,
        unroll: u8,
        align64: bool,
        schedule_index: usize,
        bank: Option<&VecBank>,
    ) -> Option<HardwareBenchResult> {
        let unroll = unroll.clamp(1, 8);
        let mut region = jit_mem::JitRegion::alloc(16_384)?;
        let (words, body_bytes) = compile_harness(prog, unroll, align64, self.cfg.mode, region.base_addr())?;
        let entry = region.write_code(&words)?;
        let f: extern "C" fn(*const Val128, *mut Val128, u64) = unsafe { std::mem::transmute(entry) };

        // First verify bit-exact single-shot output against CPU reference!
        let verified = if self.cfg.verify_vectors > 0 {
            self.verify_jit_against_cpu(prog, bank)
        } else {
            true
        };
        if !verified {
            return None;
        }

        // Prepare non-trivial input vector so runtime data-dependent ops (e.g. UDiv) exercise real paths.
        let mut in_buf = [Val128::ZERO; MAX_SUPER_INPUTS];
        if let Some(b) = bank {
            if !b.is_empty() {
                in_buf = b.inputs[b.len() / 2];
            }
        } else {
            for (i, slot) in in_buf.iter_mut().enumerate() {
                *slot = Val128 {
                    lo: 0x1234_5678_9ABC_DEF1u64.wrapping_mul((i as u64) + 3),
                    hi: 0xFEDC_BA98_7654_3213u64.wrapping_mul((i as u64) + 5),
                }
                .mask_for(prog.ty);
            }
        }
        // Avoid accidental zero divisor in input slot 1 for timing stability.
        if prog.n_inputs >= 2 && in_buf[1].lo == 0 {
            in_buf[1].lo = 7;
        }

        let loop_iters = (self.cfg.iters.max(64) / (unroll as u32)).max(16) as u64;
        let total_body_execs = loop_iters * (unroll as u64);
        let mut out = Val128::ZERO;

        // Warmup pass (populates instruction cache + branch predictor).
        f(in_buf.as_ptr(), &mut out, loop_iters.min(256));
        std::hint::black_box(out);

        let trials = self.cfg.trials.max(3);
        let mut samples = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = jit_mem::read_cntvct();
            f(in_buf.as_ptr(), &mut out, loop_iters);
            let t1 = jit_mem::read_cntvct();
            std::hint::black_box(out);
            samples.push(t1.saturating_sub(t0));
        }

        samples.sort_unstable();
        // Outlier rejection: drop min and max when >= 3 trials, then take median.
        let trimmed = if samples.len() >= 3 {
            &samples[1..samples.len() - 1]
        } else {
            &samples[..]
        };
        let med_ticks = trimmed[trimmed.len() / 2] as f64;
        let freq_hz = jit_mem::read_cntfrq() as f64;
        let ticks_per_iter = med_ticks / (total_body_execs as f64);
        let ns_per_iter = (ticks_per_iter * 1e9) / freq_hz;
        let est_cycles_per_iter = ns_per_iter * self.cfg.nominal_ghz;

        Some(HardwareBenchResult {
            ns_per_iter,
            ticks_per_iter,
            est_cycles_per_iter,
            code_bytes: body_bytes,
            unroll,
            align64,
            schedule_index,
            verified: true,
        })
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    pub fn benchmark_single(
        &self,
        _prog: &SuperProg,
        _unroll: u8,
        _align64: bool,
        _schedule_index: usize,
        _bank: Option<&VecBank>,
    ) -> Option<HardwareBenchResult> {
        None
    }

    /// Searches topological schedules, `1x/2x/4x/8x` unroll factors, and 64-byte loop alignment
    /// directly on Apple Silicon hardware, returning the empirically fastest `(SuperProg, HardwareBenchResult)`.
    pub fn tune_program(
        &self,
        prog: &SuperProg,
        bank: Option<&VecBank>,
    ) -> Option<(SuperProg, HardwareBenchResult)> {
        if !is_hardware_oracle_supported() || !prog.is_valid() {
            return None;
        }
        let schedules = enumerate_schedules(prog, self.cfg.max_schedules);
        if schedules.is_empty() {
            return None;
        }

        // Verify once on schedule 0 before spending time sweeping schedules/unroll/alignment.
        if self.cfg.verify_vectors > 0 && !self.verify_jit_against_cpu(&schedules[0], bank) {
            return None;
        }

        let unrolls: &[u8] = if self.cfg.unroll_factors.is_empty() {
            &[1]
        } else {
            &self.cfg.unroll_factors
        };
        let alignments: &[bool] = if self.cfg.search_alignment {
            &[true, false]
        } else {
            &[true]
        };

        // Stage 1: Find the fastest topological schedule at representative unroll (`unrolls.last()`) & `align64=true`.
        let probe_unroll = *unrolls.last().unwrap_or(&4);
        let mut best_sched_idx = 0usize;
        let mut best_res: Option<HardwareBenchResult> = None;

        for (s_idx, sched) in schedules.iter().enumerate() {
            if let Some(res) = self.benchmark_single(sched, probe_unroll, true, s_idx, bank) {
                if best_res.map_or(true, |cur| res.ns_per_iter < cur.ns_per_iter) {
                    best_sched_idx = s_idx;
                    best_res = Some(res);
                }
            }
        }
        let mut winning_res = best_res?;
        let winning_sched = schedules[best_sched_idx].clone();

        // Stage 2: Sweep unroll factors (`1x/2x/4x/8x`) and 64-byte loop alignment on the winning schedule.
        for &u in unrolls {
            for &al in alignments {
                if u == probe_unroll && al {
                    continue;
                }
                if let Some(res) = self.benchmark_single(&winning_sched, u, al, best_sched_idx, bank) {
                    if res.ns_per_iter < winning_res.ns_per_iter {
                        winning_res = res;
                    }
                }
            }
        }

        Some((winning_sched, winning_res))
    }

    /// Empirically benchmarks and ranks top-`K` SAT-proven candidates on real Apple Silicon hardware.
    ///
    /// Returns candidates sorted from fastest/best (index `0`) to slowest/worst, seamlessly
    /// falling back to [`AppleCostModel`] if a candidate cannot be JIT-benchmarked.
    pub fn rank_candidates(
        &self,
        candidates: &[SuperProg],
        bank: Option<&VecBank>,
    ) -> Vec<OracleCandidateResult> {
        let model = AppleCostModel::new(self.cfg.prefer_size);
        let mut results: Vec<OracleCandidateResult> = candidates
            .iter()
            .enumerate()
            .map(|(idx, cand)| {
                let canon = cand.dce();
                let static_cost = model.cost(&canon);
                let tuned = self.tune_program(&canon, bank);
                match tuned {
                    Some((best_prog, hw)) => {
                        let cost = model.cost(&best_prog);
                        OracleCandidateResult {
                            candidate_index: idx,
                            best_prog,
                            static_cost: cost,
                            hardware: Some(hw),
                        }
                    }
                    None => OracleCandidateResult {
                        candidate_index: idx,
                        best_prog: canon,
                        static_cost,
                        hardware: None,
                    },
                }
            })
            .collect();

        results.sort_by(|a, b| compare_oracle_results(a, b, self.cfg.prefer_size));
        results
    }
}

fn compare_oracle_results(a: &OracleCandidateResult, b: &OracleCandidateResult, prefer_size: bool) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    if prefer_size {
        if a.static_cost.code_bytes != b.static_cost.code_bytes {
            return a.static_cost.code_bytes.cmp(&b.static_cost.code_bytes);
        }
    }
    match (a.hardware, b.hardware) {
        (Some(ha), Some(hb)) => {
            // Treat timings within 2% as noise-equivalent and break ties by static score & code size.
            let min_ns = ha.ns_per_iter.min(hb.ns_per_iter).max(1e-6);
            let rel_diff = (ha.ns_per_iter - hb.ns_per_iter).abs() / min_ns;
            if rel_diff > 0.02 {
                ha.ns_per_iter.total_cmp(&hb.ns_per_iter)
            } else {
                a.static_cost
                    .score
                    .cmp(&b.static_cost.score)
                    .then_with(|| ha.code_bytes.cmp(&hb.code_bytes))
                    .then_with(|| ha.ns_per_iter.total_cmp(&hb.ns_per_iter))
            }
        }
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => a.static_cost.score.cmp(&b.static_cost.score),
    }
}

// ============================================================================
// Unit Tests (Live Apple Silicon `MAP_JIT` Bit-Exactness + Hardware Timing)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_all_types_op(oracle: &BenchOracle, prog: SuperProg) {
        assert!(prog.is_valid(), "invalid test program: {prog:?}");
        if is_hardware_oracle_supported() {
            let bank = VecBank::generate_for(&prog, 24, 0x1337_BEEF);
            assert!(
                oracle.verify_jit_against_cpu(&prog, Some(&bank)),
                "MAP_JIT mismatch vs eval_prog_cpu for {prog:?}"
            );
        }
    }

    #[test]
    fn jit_scalar_ops_bit_exact_i64_i32_i16_i8() {
        let oracle = BenchOracle::new(OracleConfig::fast());
        for ty in [SuperType::I64, SuperType::I32, SuperType::I16, SuperType::I8] {
            // Core ALU + MAdd/MSub + MulH + Div/Rem
            for op in [
                SuperOp::Add,
                SuperOp::Sub,
                SuperOp::Mul,
                SuperOp::SMulH,
                SuperOp::UMulH,
                SuperOp::UDiv,
                SuperOp::SDiv,
                SuperOp::URem,
                SuperOp::SRem,
                SuperOp::And,
                SuperOp::Or,
                SuperOp::Xor,
                SuperOp::Bic,
                SuperOp::Orn,
                SuperOp::Eon,
                SuperOp::Shl,
                SuperOp::LShr,
                SuperOp::AShr,
                SuperOp::Ror,
                SuperOp::ICmpEq,
                SuperOp::ICmpNe,
                SuperOp::ICmpULt,
                SuperOp::ICmpULe,
                SuperOp::ICmpSLt,
                SuperOp::ICmpSLe,
                SuperOp::MinS,
                SuperOp::MaxS,
                SuperOp::MinU,
                SuperOp::MaxU,
                SuperOp::SatAddU,
                SuperOp::SatSubU,
                SuperOp::SatAddS,
                SuperOp::SatSubS,
            ] {
                verify_all_types_op(&oracle, SuperProg::new(ty, 2, vec![SuperInst::binary(op, 0, 1)], 2));
            }

            // Unary + Bitmanip
            for op in [
                SuperOp::Copy,
                SuperOp::Neg,
                SuperOp::Abs,
                SuperOp::Not,
                SuperOp::Clz,
                SuperOp::Cls,
                SuperOp::Ctz,
                SuperOp::Rbit,
                SuperOp::Popcnt,
                SuperOp::Rev16,
                SuperOp::Rev32,
                SuperOp::Rev64,
                SuperOp::ICmpEq0,
                SuperOp::ICmpSGe0,
            ] {
                verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::unary(op, 0)], 1));
            }

            // Ternary ops (MAdd, MSub, CSel, CSInc, CSInv, CSNeg)
            for op in [SuperOp::MAdd, SuperOp::MSub, SuperOp::CSel, SuperOp::CSInc, SuperOp::CSInv, SuperOp::CSNeg] {
                verify_all_types_op(&oracle, SuperProg::new(ty, 3, vec![SuperInst::ternary(op, 0, 1, 2)], 3));
            }

            // Shifted ALU (all 15 variants) + Extr + Bitfields + Ext/Trunc + All Imm ops + Const/Nop
            for op in [
                SuperOp::AddLsl,
                SuperOp::AddLsr,
                SuperOp::AddAsr,
                SuperOp::SubLsl,
                SuperOp::SubLsr,
                SuperOp::SubAsr,
                SuperOp::AndLsl,
                SuperOp::AndLsr,
                SuperOp::AndAsr,
                SuperOp::OrLsl,
                SuperOp::OrLsr,
                SuperOp::OrAsr,
                SuperOp::XorLsl,
                SuperOp::XorLsr,
                SuperOp::XorAsr,
            ] {
                verify_all_types_op(&oracle, SuperProg::new(ty, 2, vec![SuperInst::shifted(op, 0, 1, 3)], 2));
                verify_all_types_op(&oracle, SuperProg::new(ty, 2, vec![SuperInst::shifted(op, 0, 1, 0)], 2));
            }
            for op in [
                SuperOp::AddImm,
                SuperOp::SubImm,
                SuperOp::AndImm,
                SuperOp::OrImm,
                SuperOp::XorImm,
                SuperOp::ShlImm,
                SuperOp::LShrImm,
                SuperOp::AShrImm,
                SuperOp::RorImm,
            ] {
                verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::reg_imm(op, 0, 3)], 1));
                verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::reg_imm(op, 0, 0x12345)], 1));
            }
            verify_all_types_op(&oracle, SuperProg::new(ty, 0, vec![SuperInst::nop()], 0));
            verify_all_types_op(&oracle, SuperProg::new(ty, 0, vec![SuperInst::konst(0xDEAD_BEEF_CAFE_BABE)], 0));
            verify_all_types_op(&oracle, SuperProg::new(ty, 2, vec![SuperInst::extr(0, 1, 3)], 2));
            verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::bitfield(SuperOp::Ubfx, 0, 2, 4)], 1));
            verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::bitfield(SuperOp::Sbfx, 0, 2, 4)], 1));
            verify_all_types_op(&oracle, SuperProg::new(ty, 2, vec![SuperInst::bfi(0, 1, 2, 4)], 2));
            verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::reg_imm(SuperOp::SExt, 0, 5)], 1));
            verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::reg_imm(SuperOp::ZExt, 0, 5)], 1));
            verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::reg_imm(SuperOp::Trunc, 0, 5)], 1));
        }
    }

    #[test]
    fn jit_neon_v128_ops_bit_exact() {
        let oracle = BenchOracle::new(OracleConfig::fast());
        let ty = SuperType::V128;

        // ConstVec
        verify_all_types_op(
            &oracle,
            SuperProg::new(ty, 0, vec![SuperInst::konst_vec(0xDEAD_BEEF_1234_5678, 0xCAFE_BABE_9ABC_DEF0)], 0),
        );

        // Binary NEON ops
        for op in [
            SuperOp::VecAdd16B,
            SuperOp::VecAdd8H,
            SuperOp::VecAdd4S,
            SuperOp::VecAdd2D,
            SuperOp::VecSub16B,
            SuperOp::VecSub8H,
            SuperOp::VecSub4S,
            SuperOp::VecSub2D,
            SuperOp::VecMul4S,
            SuperOp::VecMul8H,
            SuperOp::VecSMin4S,
            SuperOp::VecSMax4S,
            SuperOp::VecUMin4S,
            SuperOp::VecUMax4S,
            SuperOp::VecSMin16B,
            SuperOp::VecSMax16B,
            SuperOp::VecUMin16B,
            SuperOp::VecUMax16B,
            SuperOp::VecCmEq16B,
            SuperOp::VecCmEq4S,
            SuperOp::VecCmGt4S,
            SuperOp::VecCmGt2D,
            SuperOp::VecAnd,
            SuperOp::VecOr,
            SuperOp::VecXor,
            SuperOp::VecBic,
            SuperOp::VecPmull,
        ] {
            verify_all_types_op(&oracle, SuperProg::new(ty, 2, vec![SuperInst::binary(op, 0, 1)], 2));
        }

        // Unary NEON ops
        for op in [SuperOp::VecAbs4S, SuperOp::VecAbs2D, SuperOp::VecNot, SuperOp::VecCnt, SuperOp::VecAddv16B, SuperOp::VecAddv4S] {
            verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::unary(op, 0)], 1));
        }

        // Shift NEON ops (including 0 and non-zero shifts)
        for op in [SuperOp::VecShl4S, SuperOp::VecUShr4S, SuperOp::VecSShr4S, SuperOp::VecShl2D] {
            verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::reg_imm(op, 0, 0)], 1));
            verify_all_types_op(&oracle, SuperProg::new(ty, 1, vec![SuperInst::reg_imm(op, 0, 7)], 1));
        }

        // Ternary NEON ops (BSL, BIT, BIF, Apple Silicon SHA3 EOR3)
        for op in [SuperOp::VecBsl, SuperOp::VecBit, SuperOp::VecBif, SuperOp::VecEor3] {
            verify_all_types_op(&oracle, SuperProg::new(ty, 3, vec![SuperInst::ternary(op, 0, 1, 2)], 3));
        }
    }

    #[test]
    fn hardware_oracle_ranks_fast_fused_over_slow_chain_and_searches_schedules() {
        // Slow: 6-step dependent chain computing x + (y << 3) with redundant arithmetic
        // vs Fast: 1-instruction `AddLsl(x, y, 3)`.
        let slow = SuperProg::new(
            SuperType::I64,
            2,
            vec![
                SuperInst::binary(SuperOp::Add, 1, 1), // r2 = 2y
                SuperInst::binary(SuperOp::Add, 2, 2), // r3 = 4y
                SuperInst::binary(SuperOp::Add, 3, 3), // r4 = 8y
                SuperInst::binary(SuperOp::Add, 0, 4), // r5 = x + 8y
                SuperInst::binary(SuperOp::Xor, 5, 1), // r6 = (x + 8y) ^ y
                SuperInst::binary(SuperOp::Xor, 6, 1), // r7 = x + 8y
            ],
            7,
        );
        let fast = SuperProg::new(
            SuperType::I64,
            2,
            vec![SuperInst::shifted(SuperOp::AddLsl, 0, 1, 3)],
            2,
        );

        let bank = VecBank::generate_for(&fast, 32, 42);
        let oracle = BenchOracle::new(OracleConfig::default());
        let ranked = oracle.rank_candidates(&[slow, fast.clone()], Some(&bank));
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].candidate_index, 1, "1-insn AddLsl must beat 6-insn chain on real silicon");
        if is_hardware_oracle_supported() {
            let hw_fast = ranked[0].hardware.expect("hardware timing for fast");
            let hw_slow = ranked[1].hardware.expect("hardware timing for slow");
            assert!(hw_fast.verified && hw_slow.verified);
            assert!(
                hw_fast.ns_per_iter < hw_slow.ns_per_iter,
                "expected fast ({:.3} ns/iter) < slow ({:.3} ns/iter)",
                hw_fast.ns_per_iter,
                hw_slow.ns_per_iter
            );
            assert_eq!(hw_fast.code_bytes, 4);
            assert!([1u8, 2, 4, 8].contains(&hw_fast.unroll));
        }
    }

    #[test]
    fn topological_schedule_enumeration_preserves_semantics() {
        // Diamond DAG with independent branches so multiple distinct topological schedules exist.
        let prog = SuperProg::new(
            SuperType::I64,
            4,
            vec![
                SuperInst::binary(SuperOp::Mul, 0, 1),  // r4 = a * b
                SuperInst::binary(SuperOp::Add, 2, 3),  // r5 = c + d
                SuperInst::binary(SuperOp::Xor, 4, 2),  // r6 = (a*b) ^ c
                SuperInst::binary(SuperOp::Sub, 5, 0),  // r7 = (c+d) - a
                SuperInst::binary(SuperOp::Add, 6, 7),  // r8 = r6 + r7
            ],
            8,
        );
        let scheds = enumerate_schedules(&prog, 6);
        assert!(scheds.len() >= 2, "expected >= 2 distinct schedules, got {}", scheds.len());
        let bank = VecBank::generate_for(&prog, 32, 99);
        for s in &scheds {
            assert!(s.is_valid());
            for (inp, &exp) in bank.inputs.iter().zip(&bank.expected) {
                assert_eq!(eval_prog_cpu(s, &inp[..4]), exp);
            }
        }
    }

    #[test]
    fn neon_eor3_beats_two_xor_and_converts_to_lemma_summary() {
        let slow = SuperProg::new(
            SuperType::V128,
            3,
            vec![
                SuperInst::binary(SuperOp::VecXor, 0, 1),
                SuperInst::binary(SuperOp::VecXor, 3, 2),
                SuperInst::binary(SuperOp::VecXor, 4, 1),
                SuperInst::binary(SuperOp::VecXor, 5, 1),
            ],
            6,
        );
        let fast = SuperProg::new(
            SuperType::V128,
            3,
            vec![SuperInst::ternary(SuperOp::VecEor3, 0, 1, 2)],
            3,
        );
        let bank = VecBank::generate_for(&fast, 24, 777);
        let oracle = BenchOracle::new(OracleConfig::default());
        let ranked = oracle.rank_candidates(&[slow, fast], Some(&bank));
        assert_eq!(ranked[0].candidate_index, 1, "1-insn Apple SHA3 EOR3 must beat 4-insn NEON XOR chain");
        if is_hardware_oracle_supported() {
            let hw = ranked[0].hardware.expect("NEON hardware timing");
            assert!(hw.verified);
            assert_eq!(hw.code_bytes, 4);
            let summary = hw.to_timing_summary();
            assert_eq!(summary.code_bytes, 4);
            assert!(summary.ns_per_iter_x1000 > 0);
        }
    }
}
