//! SME2 probes: streaming mode's entry and exit, the outer-product instructions' throughput and latency, ZA and
//! streaming-vector load and store bandwidth, streaming SVE's byte work against NEON's.
//!
//! Every kernel is one `asm!` block from `smstart` to `smstop`: no Rust code runs in streaming mode (it is compiled for
//! NEON, whose instructions are illegal there). The assembler takes SME with `.arch_extension`, so no unstable target
//! feature is needed. `smstart` and `smstop` zero the Z and P registers and the V registers they contain, so every
//! kernel clobbers all of `v0-v31`; ZA is off again when the block ends, as the ABI requires.
//!
//! Units of work per instruction (SVL is 512 bits here, `hw.optional.arm.sme_max_svl_b` 64):
//! - `fmopa za.s, z.s` (fp32): a 16 x 16 outer product, 256 multiply-adds;
//! - `fmopa za.s, z.h` (fp16 widening) and `bfmopa`: 16 x 16 x 2, 512;
//! - `fmopa za.h, z.h` (fp16, `SME_F16F16`): 32 x 32, 1,024;
//! - `smopa za.s, z.b` (int8, 4-way): 16 x 16 x 4, 1,024;
//! - `smopa za.d, z.h` (int16 into int64, `SME_I16I64`): 8 x 8 x 4, 256;
//! - `fmopa za.d, z.d` (fp64): 8 x 8, 64;
//! - `bmopa za.s, z.s` (1-bit: popcount of XNOR, 32 bits per element): 16 x 16 x 32, 8,192 bit products.

use std::arch::asm;

/// Clobbers of every streaming kernel: all vector registers (zeroed by `smstart`/`smstop`), the predicates, the
/// flags.
macro_rules! sme_asm {
    ($($body:tt)*) => {
        asm!(
            $($body)*
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _,
            out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
            out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _,
            out("v29") _, out("v30") _, out("v31") _,
            out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p8") _, out("ffr") _,
            options(nostack),
        )
    };
}

/// `smstart` then `smstop`, `n` times (streaming mode and ZA on and off, nothing between).
#[inline(never)]
pub fn enter_exit(n: u64) {
    unsafe {
        sme_asm!(
            ".arch_extension sme",
            "2:",
            "smstart",
            "smstop",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            n = inout(reg) n => _,
        );
    }
}

/// `smstart sm` / `smstop sm` (streaming mode only, ZA left off), `n` times.
#[inline(never)]
pub fn enter_exit_sm(n: u64) {
    unsafe {
        sme_asm!(
            ".arch_extension sme",
            "2:",
            "smstart sm",
            "smstop sm",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            n = inout(reg) n => _,
        );
    }
}

/// `n` round trips that each do real work in between: enter, one fp32 outer product, read one ZA row out to
/// memory, exit. What a short streaming call costs end to end.
#[inline(never)]
pub fn enter_work_exit(n: u64, out: &mut [f32; 16]) {
    unsafe {
        sme_asm!(
            ".arch_extension sme",
            "2:",
            "smstart",
            "ptrue p0.b",
            "fmov z0.s, #1.0",
            "fmopa za0.s, p0/m, p0/m, z0.s, z0.s",
            "mov w12, #0",
            "st1w {{za0h.s[w12, 0]}}, p0, [{o}]",
            "smstop",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            n = inout(reg) n => _,
            o = in(reg) out.as_mut_ptr(),
            out("x12") _,
        );
    }
}

/// The outer-product instructions measured: name, work units per instruction, unit name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mopa {
    F32,
    F16Wide,
    Bf16Wide,
    F16,
    I8,
    U8,
    I16Wide,
    I16To64,
    F64,
    B1,
}

impl Mopa {
    pub const ALL: [Mopa; 10] = [
        Mopa::F32,
        Mopa::F16Wide,
        Mopa::Bf16Wide,
        Mopa::F16,
        Mopa::I8,
        Mopa::U8,
        Mopa::I16Wide,
        Mopa::I16To64,
        Mopa::F64,
        Mopa::B1,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Mopa::F32 => "fmopa fp32",
            Mopa::F16Wide => "fmopa fp16->fp32",
            Mopa::Bf16Wide => "bfmopa bf16->fp32",
            Mopa::F16 => "fmopa fp16 (za.h)",
            Mopa::I8 => "smopa int8->int32",
            Mopa::U8 => "umopa uint8->int32",
            Mopa::I16Wide => "smopa int16->int32",
            Mopa::I16To64 => "smopa int16->int64",
            Mopa::F64 => "fmopa fp64",
            Mopa::B1 => "bmopa 1-bit",
        }
    }

    /// Multiply-adds (bit products for `B1`) per instruction.
    pub fn work(self) -> u64 {
        match self {
            Mopa::F32 => 256,
            Mopa::F16Wide | Mopa::Bf16Wide | Mopa::I16Wide => 512,
            Mopa::F16 | Mopa::I8 | Mopa::U8 => 1024,
            Mopa::I16To64 => 256,
            Mopa::F64 => 64,
            Mopa::B1 => 8192,
        }
    }

    /// Independent accumulator tiles the throughput loop rotates over.
    pub fn tiles(self) -> u32 {
        match self {
            Mopa::F16 => 2,
            Mopa::I16To64 | Mopa::F64 => 8,
            _ => 4,
        }
    }
}

/// Generates a loop of 8 outer products per iteration, `$a`..`$h` the eight instructions.
macro_rules! mopa_loop {
    ($name:ident, $ext:literal, $init:literal, $a:literal, $b:literal, $c:literal, $d:literal, $e:literal, $f:literal, $g:literal, $h:literal) => {
        #[inline(never)]
        fn $name(iters: u64) {
            unsafe {
                sme_asm!(
                    $ext,
                    "smstart",
                    "zero {{za}}",
                    "ptrue p0.b",
                    $init,
                    "2:",
                    $a, $b, $c, $d, $e, $f, $g, $h,
                    "subs {n}, {n}, #1",
                    "b.ne 2b",
                    "smstop",
                    n = inout(reg) iters => _,
                );
            }
        }
    };
}

mopa_loop!(
    f32_tp,
    ".arch_extension sme",
    "fmov z0.s, #1.0\nfmov z1.s, #0.5\nfmov z2.s, #2.0\nfmov z3.s, #-1.0",
    "fmopa za0.s, p0/m, p0/m, z0.s, z1.s",
    "fmopa za1.s, p0/m, p0/m, z1.s, z2.s",
    "fmopa za2.s, p0/m, p0/m, z2.s, z3.s",
    "fmopa za3.s, p0/m, p0/m, z3.s, z0.s",
    "fmopa za0.s, p0/m, p0/m, z1.s, z0.s",
    "fmopa za1.s, p0/m, p0/m, z2.s, z1.s",
    "fmopa za2.s, p0/m, p0/m, z3.s, z2.s",
    "fmopa za3.s, p0/m, p0/m, z0.s, z3.s"
);
mopa_loop!(
    f32_lat,
    ".arch_extension sme",
    "fmov z0.s, #1.0\nfmov z1.s, #0.5\nfmov z2.s, #2.0\nfmov z3.s, #-1.0",
    "fmopa za0.s, p0/m, p0/m, z0.s, z1.s",
    "fmopa za0.s, p0/m, p0/m, z1.s, z2.s",
    "fmopa za0.s, p0/m, p0/m, z2.s, z3.s",
    "fmopa za0.s, p0/m, p0/m, z3.s, z0.s",
    "fmopa za0.s, p0/m, p0/m, z1.s, z0.s",
    "fmopa za0.s, p0/m, p0/m, z2.s, z1.s",
    "fmopa za0.s, p0/m, p0/m, z3.s, z2.s",
    "fmopa za0.s, p0/m, p0/m, z0.s, z3.s"
);
mopa_loop!(
    f16w_tp,
    ".arch_extension sme",
    "fmov z0.h, #1.0\nfmov z1.h, #0.5\nfmov z2.h, #2.0\nfmov z3.h, #-1.0",
    "fmopa za0.s, p0/m, p0/m, z0.h, z1.h",
    "fmopa za1.s, p0/m, p0/m, z1.h, z2.h",
    "fmopa za2.s, p0/m, p0/m, z2.h, z3.h",
    "fmopa za3.s, p0/m, p0/m, z3.h, z0.h",
    "fmopa za0.s, p0/m, p0/m, z1.h, z0.h",
    "fmopa za1.s, p0/m, p0/m, z2.h, z1.h",
    "fmopa za2.s, p0/m, p0/m, z3.h, z2.h",
    "fmopa za3.s, p0/m, p0/m, z0.h, z3.h"
);
mopa_loop!(
    bf16w_tp,
    ".arch_extension sme",
    "fmov z0.h, #1.0\nfmov z1.h, #0.5\nfmov z2.h, #2.0\nfmov z3.h, #-1.0",
    "bfmopa za0.s, p0/m, p0/m, z0.h, z1.h",
    "bfmopa za1.s, p0/m, p0/m, z1.h, z2.h",
    "bfmopa za2.s, p0/m, p0/m, z2.h, z3.h",
    "bfmopa za3.s, p0/m, p0/m, z3.h, z0.h",
    "bfmopa za0.s, p0/m, p0/m, z1.h, z0.h",
    "bfmopa za1.s, p0/m, p0/m, z2.h, z1.h",
    "bfmopa za2.s, p0/m, p0/m, z3.h, z2.h",
    "bfmopa za3.s, p0/m, p0/m, z0.h, z3.h"
);
mopa_loop!(
    f16_tp,
    ".arch_extension sme-f16f16",
    "fmov z0.h, #1.0\nfmov z1.h, #0.5\nfmov z2.h, #2.0\nfmov z3.h, #-1.0",
    "fmopa za0.h, p0/m, p0/m, z0.h, z1.h",
    "fmopa za1.h, p0/m, p0/m, z1.h, z2.h",
    "fmopa za0.h, p0/m, p0/m, z2.h, z3.h",
    "fmopa za1.h, p0/m, p0/m, z3.h, z0.h",
    "fmopa za0.h, p0/m, p0/m, z1.h, z0.h",
    "fmopa za1.h, p0/m, p0/m, z2.h, z1.h",
    "fmopa za0.h, p0/m, p0/m, z3.h, z2.h",
    "fmopa za1.h, p0/m, p0/m, z0.h, z3.h"
);
mopa_loop!(
    i8_tp,
    ".arch_extension sme",
    "dup z0.b, #1\ndup z1.b, #2\ndup z2.b, #3\ndup z3.b, #-1",
    "smopa za0.s, p0/m, p0/m, z0.b, z1.b",
    "smopa za1.s, p0/m, p0/m, z1.b, z2.b",
    "smopa za2.s, p0/m, p0/m, z2.b, z3.b",
    "smopa za3.s, p0/m, p0/m, z3.b, z0.b",
    "smopa za0.s, p0/m, p0/m, z1.b, z0.b",
    "smopa za1.s, p0/m, p0/m, z2.b, z1.b",
    "smopa za2.s, p0/m, p0/m, z3.b, z2.b",
    "smopa za3.s, p0/m, p0/m, z0.b, z3.b"
);
mopa_loop!(
    u8_tp,
    ".arch_extension sme",
    "dup z0.b, #1\ndup z1.b, #2\ndup z2.b, #3\ndup z3.b, #-1",
    "umopa za0.s, p0/m, p0/m, z0.b, z1.b",
    "umopa za1.s, p0/m, p0/m, z1.b, z2.b",
    "umopa za2.s, p0/m, p0/m, z2.b, z3.b",
    "umopa za3.s, p0/m, p0/m, z3.b, z0.b",
    "umopa za0.s, p0/m, p0/m, z1.b, z0.b",
    "umopa za1.s, p0/m, p0/m, z2.b, z1.b",
    "umopa za2.s, p0/m, p0/m, z3.b, z2.b",
    "umopa za3.s, p0/m, p0/m, z0.b, z3.b"
);
mopa_loop!(
    i16w_tp,
    ".arch_extension sme2",
    "dup z0.h, #1\ndup z1.h, #2\ndup z2.h, #3\ndup z3.h, #-1",
    "smopa za0.s, p0/m, p0/m, z0.h, z1.h",
    "smopa za1.s, p0/m, p0/m, z1.h, z2.h",
    "smopa za2.s, p0/m, p0/m, z2.h, z3.h",
    "smopa za3.s, p0/m, p0/m, z3.h, z0.h",
    "smopa za0.s, p0/m, p0/m, z1.h, z0.h",
    "smopa za1.s, p0/m, p0/m, z2.h, z1.h",
    "smopa za2.s, p0/m, p0/m, z3.h, z2.h",
    "smopa za3.s, p0/m, p0/m, z0.h, z3.h"
);
mopa_loop!(
    i16d_tp,
    ".arch_extension sme-i16i64",
    "dup z0.h, #1\ndup z1.h, #2\ndup z2.h, #3\ndup z3.h, #-1",
    "smopa za0.d, p0/m, p0/m, z0.h, z1.h",
    "smopa za1.d, p0/m, p0/m, z1.h, z2.h",
    "smopa za2.d, p0/m, p0/m, z2.h, z3.h",
    "smopa za3.d, p0/m, p0/m, z3.h, z0.h",
    "smopa za4.d, p0/m, p0/m, z1.h, z0.h",
    "smopa za5.d, p0/m, p0/m, z2.h, z1.h",
    "smopa za6.d, p0/m, p0/m, z3.h, z2.h",
    "smopa za7.d, p0/m, p0/m, z0.h, z3.h"
);
mopa_loop!(
    f64_tp,
    ".arch_extension sme-f64f64",
    "fmov z0.d, #1.0\nfmov z1.d, #0.5\nfmov z2.d, #2.0\nfmov z3.d, #-1.0",
    "fmopa za0.d, p0/m, p0/m, z0.d, z1.d",
    "fmopa za1.d, p0/m, p0/m, z1.d, z2.d",
    "fmopa za2.d, p0/m, p0/m, z2.d, z3.d",
    "fmopa za3.d, p0/m, p0/m, z3.d, z0.d",
    "fmopa za4.d, p0/m, p0/m, z1.d, z0.d",
    "fmopa za5.d, p0/m, p0/m, z2.d, z1.d",
    "fmopa za6.d, p0/m, p0/m, z3.d, z2.d",
    "fmopa za7.d, p0/m, p0/m, z0.d, z3.d"
);
mopa_loop!(
    b1_tp,
    ".arch_extension sme2",
    "dup z0.s, #1\ndup z1.s, #2\ndup z2.s, #3\ndup z3.s, #-1",
    "bmopa za0.s, p0/m, p0/m, z0.s, z1.s",
    "bmopa za1.s, p0/m, p0/m, z1.s, z2.s",
    "bmopa za2.s, p0/m, p0/m, z2.s, z3.s",
    "bmopa za3.s, p0/m, p0/m, z3.s, z0.s",
    "bmopa za0.s, p0/m, p0/m, z1.s, z0.s",
    "bmopa za1.s, p0/m, p0/m, z2.s, z1.s",
    "bmopa za2.s, p0/m, p0/m, z3.s, z2.s",
    "bmopa za3.s, p0/m, p0/m, z0.s, z3.s"
);
mopa_loop!(
    b1_lat,
    ".arch_extension sme2",
    "dup z0.s, #1\ndup z1.s, #2\ndup z2.s, #3\ndup z3.s, #-1",
    "bmopa za0.s, p0/m, p0/m, z0.s, z1.s",
    "bmopa za0.s, p0/m, p0/m, z1.s, z2.s",
    "bmopa za0.s, p0/m, p0/m, z2.s, z3.s",
    "bmopa za0.s, p0/m, p0/m, z3.s, z0.s",
    "bmopa za0.s, p0/m, p0/m, z1.s, z0.s",
    "bmopa za0.s, p0/m, p0/m, z2.s, z1.s",
    "bmopa za0.s, p0/m, p0/m, z3.s, z2.s",
    "bmopa za0.s, p0/m, p0/m, z0.s, z3.s"
);

/// Runs `iters` iterations of 8 instructions of kind `m` (rotating over its tiles, or all into one tile when
/// `dependent`, for the latency).
pub fn mopa(m: Mopa, iters: u64, dependent: bool) {
    match (m, dependent) {
        (Mopa::F32, false) => f32_tp(iters),
        (Mopa::F32, true) => f32_lat(iters),
        (Mopa::F16Wide, _) => f16w_tp(iters),
        (Mopa::Bf16Wide, _) => bf16w_tp(iters),
        (Mopa::F16, _) => f16_tp(iters),
        (Mopa::I8, _) => i8_tp(iters),
        (Mopa::U8, _) => u8_tp(iters),
        (Mopa::I16Wide, _) => i16w_tp(iters),
        (Mopa::I16To64, _) => i16d_tp(iters),
        (Mopa::F64, _) => f64_tp(iters),
        (Mopa::B1, false) => b1_tp(iters),
        (Mopa::B1, true) => b1_lat(iters),
    }
}

/// Fills ZA from `buf` (64-byte array vectors, `ldr za`) `reps` times over; `buf.len()` a multiple of 1,024.
#[inline(never)]
pub fn za_load(buf: &[u8], reps: u64) {
    assert!(buf.len().is_multiple_of(1024) && !buf.is_empty());
    let blocks = (buf.len() / 1024) as u64;
    unsafe {
        sme_asm!(
            ".arch_extension sme",
            "smstart",
            "mov w12, #0",
            "3:",
            "mov {p}, {base}",
            "mov {k}, {blocks}",
            "2:",
            "ldr za[w12, 0], [{p}]", "ldr za[w12, 1], [{p}, #1, mul vl]",
            "ldr za[w12, 2], [{p}, #2, mul vl]", "ldr za[w12, 3], [{p}, #3, mul vl]",
            "ldr za[w12, 4], [{p}, #4, mul vl]", "ldr za[w12, 5], [{p}, #5, mul vl]",
            "ldr za[w12, 6], [{p}, #6, mul vl]", "ldr za[w12, 7], [{p}, #7, mul vl]",
            "ldr za[w12, 8], [{p}, #8, mul vl]", "ldr za[w12, 9], [{p}, #9, mul vl]",
            "ldr za[w12, 10], [{p}, #10, mul vl]", "ldr za[w12, 11], [{p}, #11, mul vl]",
            "ldr za[w12, 12], [{p}, #12, mul vl]", "ldr za[w12, 13], [{p}, #13, mul vl]",
            "ldr za[w12, 14], [{p}, #14, mul vl]", "ldr za[w12, 15], [{p}, #15, mul vl]",
            "add {p}, {p}, #1024",
            "subs {k}, {k}, #1",
            "b.ne 2b",
            "subs {r}, {r}, #1",
            "b.ne 3b",
            "smstop",
            base = in(reg) buf.as_ptr(),
            blocks = in(reg) blocks,
            r = inout(reg) reps => _,
            p = out(reg) _,
            k = out(reg) _,
            out("x12") _,
        );
    }
}

/// Stores ZA's array vectors over `buf` (`str za`) `reps` times; `buf.len()` a multiple of 1,024.
#[inline(never)]
pub fn za_store(buf: &mut [u8], reps: u64) {
    assert!(buf.len().is_multiple_of(1024) && !buf.is_empty());
    let blocks = (buf.len() / 1024) as u64;
    unsafe {
        sme_asm!(
            ".arch_extension sme",
            "smstart",
            "zero {{za}}",
            "mov w12, #0",
            "3:",
            "mov {p}, {base}",
            "mov {k}, {blocks}",
            "2:",
            "str za[w12, 0], [{p}]", "str za[w12, 1], [{p}, #1, mul vl]",
            "str za[w12, 2], [{p}, #2, mul vl]", "str za[w12, 3], [{p}, #3, mul vl]",
            "str za[w12, 4], [{p}, #4, mul vl]", "str za[w12, 5], [{p}, #5, mul vl]",
            "str za[w12, 6], [{p}, #6, mul vl]", "str za[w12, 7], [{p}, #7, mul vl]",
            "str za[w12, 8], [{p}, #8, mul vl]", "str za[w12, 9], [{p}, #9, mul vl]",
            "str za[w12, 10], [{p}, #10, mul vl]", "str za[w12, 11], [{p}, #11, mul vl]",
            "str za[w12, 12], [{p}, #12, mul vl]", "str za[w12, 13], [{p}, #13, mul vl]",
            "str za[w12, 14], [{p}, #14, mul vl]", "str za[w12, 15], [{p}, #15, mul vl]",
            "add {p}, {p}, #1024",
            "subs {k}, {k}, #1",
            "b.ne 2b",
            "subs {r}, {r}, #1",
            "b.ne 3b",
            "smstop",
            base = in(reg) buf.as_mut_ptr(),
            blocks = in(reg) blocks,
            r = inout(reg) reps => _,
            p = out(reg) _,
            k = out(reg) _,
            out("x12") _,
        );
    }
}

/// Streaming-SVE loads of `buf` into Z registers, four at a time (SME2's multi-vector `ld1b`), `reps` times, XORed
/// into four accumulators so every load is used; returns the 64-byte XOR of the whole buffer (of the last pass), which
/// `xor64` gives on the CPU.
#[inline(never)]
pub fn ssve_load(buf: &[u8], reps: u64) -> [u8; 64] {
    assert!(buf.len().is_multiple_of(1024) && !buf.is_empty());
    let blocks = (buf.len() / 1024) as u64;
    let mut out = [0u8; 64];
    unsafe {
        sme_asm!(
            ".arch_extension sme2",
            "smstart sm",
            "ptrue pn8.b",
            "ptrue p0.b",
            "3:",
            "mov {p}, {base}",
            "mov {k}, {blocks}",
            "eor z16.d, z16.d, z16.d", "eor z17.d, z17.d, z17.d", "eor z18.d, z18.d, z18.d", "eor z19.d, z19.d, z19.d",
            "2:",
            "ld1b {{z0.b-z3.b}}, pn8/z, [{p}]",
            "ld1b {{z4.b-z7.b}}, pn8/z, [{p}, #4, mul vl]",
            "ld1b {{z8.b-z11.b}}, pn8/z, [{p}, #8, mul vl]",
            "ld1b {{z12.b-z15.b}}, pn8/z, [{p}, #12, mul vl]",
            "eor3 z16.d, z16.d, z0.d, z4.d", "eor3 z17.d, z17.d, z1.d, z5.d",
            "eor3 z18.d, z18.d, z2.d, z6.d", "eor3 z19.d, z19.d, z3.d, z7.d",
            "eor3 z16.d, z16.d, z8.d, z12.d", "eor3 z17.d, z17.d, z9.d, z13.d",
            "eor3 z18.d, z18.d, z10.d, z14.d", "eor3 z19.d, z19.d, z11.d, z15.d",
            "add {p}, {p}, #1024",
            "subs {k}, {k}, #1",
            "b.ne 2b",
            "subs {r}, {r}, #1",
            "b.ne 3b",
            "eor3 z16.d, z16.d, z17.d, z18.d",
            "eor z16.d, z16.d, z19.d",
            "st1b {{z16.b}}, p0, [{o}]",
            "smstop sm",
            base = in(reg) buf.as_ptr(),
            blocks = in(reg) blocks,
            r = inout(reg) reps => _,
            p = out(reg) _,
            k = out(reg) _,
            o = in(reg) out.as_mut_ptr(),
        );
    }
    out
}

/// The XOR of `buf`'s 64-byte blocks (what `ssve_load` returns), on the CPU.
pub fn xor64(buf: &[u8]) -> [u8; 64] {
    let mut x = [0u8; 64];
    for blk in buf.as_chunks::<64>().0 {
        for (a, b) in x.iter_mut().zip(blk) {
            *a ^= b;
        }
    }
    x
}

/// The lexer's `find2` (first of two bytes) in streaming SVE: 64 bytes a step, `cmpeq` twice and a predicate test.
/// Returns the first index in `b` holding `n1` or `n2`, or `b.len()`. `b.len()` must be a multiple of 64.
#[inline(never)]
pub fn ssve_find2(b: &[u8], n1: u8, n2: u8) -> usize {
    assert!(b.len().is_multiple_of(64));
    let mut i: u64 = 0;
    let n = b.len() as u64;
    if n == 0 {
        return 0;
    }
    unsafe {
        sme_asm!(
            ".arch_extension sme",
            "smstart sm",
            "ptrue p0.b",
            "dup z30.b, {c1:w}",
            "dup z31.b, {c2:w}",
            "2:",
            "ld1b {{z0.b}}, p0/z, [{base}, {i}]",
            "cmpeq p1.b, p0/z, z0.b, z30.b",
            "cmpeq p2.b, p0/z, z0.b, z31.b",
            "orrs p3.b, p0/z, p1.b, p2.b",
            "b.ne 4f",
            "add {i}, {i}, #64",
            "cmp {i}, {n}",
            "b.lo 2b",
            "b 5f",
            "4:",
            // The first lane set: count the lanes before it (brkb keeps the lanes before the first true one).
            "brkb p4.b, p0/z, p3.b",
            "cntp {t}, p0, p4.b",
            "add {i}, {i}, {t}",
            "5:",
            "smstop sm",
            base = in(reg) b.as_ptr(),
            i = inout(reg) i,
            n = in(reg) n,
            c1 = in(reg) n1 as u32,
            c2 = in(reg) n2 as u32,
            t = out(reg) _,
            out("p4") _,
        );
    }
    (i as usize).min(b.len())
}
