//! Latency and throughput of single instructions, timed in loops of inline assembly: a chain of 64 dependent copies
//! (latency) or 8 independent chains (throughput). A chain of dependent `add`s, one cycle each, calibrates ns to cycles
//! on whichever core ran it (the thread's QoS class picks the cluster: `UserInteractive` the "Super" cores,
//! `Background` the "Performance" ones).

use std::time::Instant;

macro_rules! kernel {
    ($name:ident, [$($line:literal),+ $(,)?]) => {
        #[inline(never)]
        pub fn $name(iters: u64) {
            // SAFETY: the loop touches only the registers it declares clobbered; it reads and writes no memory.
            unsafe {
                std::arch::asm!(
                    "2:",
                    $($line,)+
                    "subs {n}, {n}, #1",
                    "b.ne 2b",
                    n = inout(reg) iters.max(1) => _,
                    out("x0") _, out("x1") _, out("x2") _, out("x3") _, out("x4") _, out("x5") _, out("x6") _,
                    out("x7") _, out("x8") _, out("x9") _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
                    out("v7") _, out("v8") _, out("v9") _,
                    options(nostack, nomem),
                );
            }
        }
    };
}

/// 64 dependent copies of one instruction.
macro_rules! lat {
    ($name:ident, $ins:literal) => {
        kernel!($name, [".rept 64", $ins, ".endr"]);
    };
}

/// 8 independent chains, 8 deep: 64 instructions per iteration (`$ins` with `R` for the chain's register number).
macro_rules! tput {
    ($name:ident, $($ins:literal),+) => {
        kernel!($name, [".rept 8", $($ins),+, ".endr"]);
    };
}

lat!(lat_add, "add x0, x0, x9");
lat!(lat_mul, "mul x0, x0, x9");
lat!(lat_crc32cx, "crc32cx w0, w0, x9");
lat!(lat_eor_v, "eor v0.16b, v0.16b, v9.16b");
kernel!(lat_aes_round, [".rept 64", "aese v0.16b, v9.16b", "aesmc v0.16b, v0.16b", ".endr"]);
lat!(lat_pmull, "pmull v0.1q, v0.1d, v9.1d");
lat!(lat_pmull2, "pmull2 v0.1q, v0.2d, v9.2d");
lat!(lat_sha256h, "sha256h q0, q8, v9.4s");
lat!(lat_sha512h, "sha512h q0, q8, v9.2d");
lat!(lat_eor3, "eor3 v0.16b, v0.16b, v8.16b, v9.16b");
lat!(lat_rax1, "rax1 v0.2d, v0.2d, v9.2d");
lat!(lat_xar, "xar v0.2d, v0.2d, v9.2d, #7");
lat!(lat_bcax, "bcax v0.16b, v0.16b, v8.16b, v9.16b");
kernel!(lat_fmov_roundtrip, [".rept 64", "fmov d0, x0", "fmov x0, d0", ".endr"]);

tput!(
    tput_add,
    "add x0, x0, x9",
    "add x1, x1, x9",
    "add x2, x2, x9",
    "add x3, x3, x9",
    "add x4, x4, x9",
    "add x5, x5, x9",
    "add x6, x6, x9",
    "add x7, x7, x9"
);
tput!(
    tput_mul,
    "mul x0, x0, x9",
    "mul x1, x1, x9",
    "mul x2, x2, x9",
    "mul x3, x3, x9",
    "mul x4, x4, x9",
    "mul x5, x5, x9",
    "mul x6, x6, x9",
    "mul x7, x7, x9"
);
tput!(
    tput_crc32cx,
    "crc32cx w0, w0, x9",
    "crc32cx w1, w1, x9",
    "crc32cx w2, w2, x9",
    "crc32cx w3, w3, x9",
    "crc32cx w4, w4, x9",
    "crc32cx w5, w5, x9",
    "crc32cx w6, w6, x9",
    "crc32cx w7, w7, x9"
);
tput!(
    tput_aes_round,
    "aese v0.16b, v9.16b",
    "aesmc v0.16b, v0.16b",
    "aese v1.16b, v9.16b",
    "aesmc v1.16b, v1.16b",
    "aese v2.16b, v9.16b",
    "aesmc v2.16b, v2.16b",
    "aese v3.16b, v9.16b",
    "aesmc v3.16b, v3.16b",
    "aese v4.16b, v9.16b",
    "aesmc v4.16b, v4.16b",
    "aese v5.16b, v9.16b",
    "aesmc v5.16b, v5.16b",
    "aese v6.16b, v9.16b",
    "aesmc v6.16b, v6.16b",
    "aese v7.16b, v9.16b",
    "aesmc v7.16b, v7.16b"
);
tput!(
    tput_pmull,
    "pmull v0.1q, v0.1d, v9.1d",
    "pmull v1.1q, v1.1d, v9.1d",
    "pmull v2.1q, v2.1d, v9.1d",
    "pmull v3.1q, v3.1d, v9.1d",
    "pmull v4.1q, v4.1d, v9.1d",
    "pmull v5.1q, v5.1d, v9.1d",
    "pmull v6.1q, v6.1d, v9.1d",
    "pmull v7.1q, v7.1d, v9.1d"
);
tput!(
    tput_sha256h,
    "sha256h q0, q8, v9.4s",
    "sha256h q1, q8, v9.4s",
    "sha256h q2, q8, v9.4s",
    "sha256h q3, q8, v9.4s",
    "sha256h q4, q8, v9.4s",
    "sha256h q5, q8, v9.4s",
    "sha256h q6, q8, v9.4s",
    "sha256h q7, q8, v9.4s"
);
tput!(
    tput_sha512h,
    "sha512h q0, q8, v9.2d",
    "sha512h q1, q8, v9.2d",
    "sha512h q2, q8, v9.2d",
    "sha512h q3, q8, v9.2d",
    "sha512h q4, q8, v9.2d",
    "sha512h q5, q8, v9.2d",
    "sha512h q6, q8, v9.2d",
    "sha512h q7, q8, v9.2d"
);
tput!(
    tput_eor3,
    "eor3 v0.16b, v0.16b, v8.16b, v9.16b",
    "eor3 v1.16b, v1.16b, v8.16b, v9.16b",
    "eor3 v2.16b, v2.16b, v8.16b, v9.16b",
    "eor3 v3.16b, v3.16b, v8.16b, v9.16b",
    "eor3 v4.16b, v4.16b, v8.16b, v9.16b",
    "eor3 v5.16b, v5.16b, v8.16b, v9.16b",
    "eor3 v6.16b, v6.16b, v8.16b, v9.16b",
    "eor3 v7.16b, v7.16b, v8.16b, v9.16b"
);
tput!(
    tput_xar,
    "xar v0.2d, v0.2d, v9.2d, #7",
    "xar v1.2d, v1.2d, v9.2d, #7",
    "xar v2.2d, v2.2d, v9.2d, #7",
    "xar v3.2d, v3.2d, v9.2d, #7",
    "xar v4.2d, v4.2d, v9.2d, #7",
    "xar v5.2d, v5.2d, v9.2d, #7",
    "xar v6.2d, v6.2d, v9.2d, #7",
    "xar v7.2d, v7.2d, v9.2d, #7"
);
tput!(
    tput_eor_v,
    "eor v0.16b, v0.16b, v9.16b",
    "eor v1.16b, v1.16b, v9.16b",
    "eor v2.16b, v2.16b, v9.16b",
    "eor v3.16b, v3.16b, v9.16b",
    "eor v4.16b, v4.16b, v9.16b",
    "eor v5.16b, v5.16b, v9.16b",
    "eor v6.16b, v6.16b, v9.16b",
    "eor v7.16b, v7.16b, v9.16b"
);

/// One measured instruction: name, ns per op (minimum over the repeats) and the loop that times it.
pub struct Probe {
    pub name: &'static str,
    /// `true`: 64 dependent ops per iteration (latency); `false`: 8 chains of 8 (throughput: ns per op).
    pub latency: bool,
    /// Instructions per op (an AES round is `aese` + `aesmc`; the `fmov` round trip two moves). Every loop runs 64
    /// ops per iteration.
    pub per_op: u32,
    pub run: fn(u64),
}

pub const PROBES: &[Probe] = &[
    Probe { name: "add (calibration)", latency: true, per_op: 1, run: lat_add },
    Probe { name: "mul", latency: true, per_op: 1, run: lat_mul },
    Probe { name: "crc32cx", latency: true, per_op: 1, run: lat_crc32cx },
    Probe { name: "eor (NEON)", latency: true, per_op: 1, run: lat_eor_v },
    Probe { name: "aese+aesmc", latency: true, per_op: 2, run: lat_aes_round },
    Probe { name: "pmull", latency: true, per_op: 1, run: lat_pmull },
    Probe { name: "pmull2", latency: true, per_op: 1, run: lat_pmull2 },
    Probe { name: "sha256h", latency: true, per_op: 1, run: lat_sha256h },
    Probe { name: "sha512h", latency: true, per_op: 1, run: lat_sha512h },
    Probe { name: "eor3", latency: true, per_op: 1, run: lat_eor3 },
    Probe { name: "rax1", latency: true, per_op: 1, run: lat_rax1 },
    Probe { name: "xar", latency: true, per_op: 1, run: lat_xar },
    Probe { name: "bcax", latency: true, per_op: 1, run: lat_bcax },
    Probe { name: "fmov x->d->x", latency: true, per_op: 2, run: lat_fmov_roundtrip },
    Probe { name: "add", latency: false, per_op: 1, run: tput_add },
    Probe { name: "mul", latency: false, per_op: 1, run: tput_mul },
    Probe { name: "crc32cx", latency: false, per_op: 1, run: tput_crc32cx },
    Probe { name: "eor (NEON)", latency: false, per_op: 1, run: tput_eor_v },
    Probe { name: "aese+aesmc", latency: false, per_op: 2, run: tput_aes_round },
    Probe { name: "pmull", latency: false, per_op: 1, run: tput_pmull },
    Probe { name: "sha256h", latency: false, per_op: 1, run: tput_sha256h },
    Probe { name: "sha512h", latency: false, per_op: 1, run: tput_sha512h },
    Probe { name: "eor3", latency: false, per_op: 1, run: tput_eor3 },
    Probe { name: "xar", latency: false, per_op: 1, run: tput_xar },
];

/// Ns per op of `p` (64 ops per loop iteration), the minimum of `repeats` timings of `iters` iterations.
pub fn time(p: &Probe, iters: u64, repeats: usize) -> f64 {
    let ops_per_iter = 64.0;
    (0..repeats)
        .map(|_| {
            let t = Instant::now();
            (p.run)(iters);
            t.elapsed().as_secs_f64() * 1e9 / (iters as f64 * ops_per_iter)
        })
        .fold(f64::INFINITY, f64::min)
}
