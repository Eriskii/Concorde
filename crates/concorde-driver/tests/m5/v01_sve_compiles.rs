// SVE intrinsics (core::arch::aarch64, `stdarch_aarch64_sve`): compiled always, run only where the CPU has SVE (this
// machine has SME but no SVE outside streaming mode, so the program prints the detection result and its fallback).
#![feature(stdarch_aarch64_sve)]
use core::arch::aarch64::*;

#[target_feature(enable = "sve,sve2")]
fn sum_sve(xs: &[i32]) -> i64 {
    let mut acc = svdup_n_s64(0);
    let mut i = 0usize;
    let n = xs.len();
    while i < n {
        let pg = svwhilelt_b32_u64(i as u64, n as u64);
        let v = unsafe { svld1_s32(pg, xs.as_ptr().add(i)) };
        // The load zeroes the inactive lanes: widen both halves and add them all.
        acc = svadd_s64_x(svptrue_b64(), acc, svunpklo_s64(v));
        acc = svadd_s64_x(svptrue_b64(), acc, svunpkhi_s64(v));
        i += svcntw() as usize;
    }
    svaddv_s64(svptrue_b64(), acc)
}

fn main() {
    let xs: Vec<i32> = (0..1000).map(|i| (i * 7919) % 1013 - 500).collect();
    let plain: i64 = xs.iter().map(|&x| x as i64).sum();
    let sve = std::arch::is_aarch64_feature_detected!("sve2");
    println!("sve2: {sve}");
    let s = if sve { unsafe { sum_sve(&xs) } } else { plain };
    println!("sum {s} {plain}");
}
