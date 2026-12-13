//! The GPU's arithmetic, measured: `cargo run --release -p concorde-hw --example hw_gpu [-- cold]`.
//! fp32 and fp16 fma on the shader ALUs, simdgroup matrices, Metal 4 tensor ops (fp16 and int8 matmul) and the
//! boolean closure built on them. Every kernel's worst case is checked before its commit (`gpumx`), results of the
//! matmuls against the CPU twin on the way. Run at most one GPU process at a time.

use concorde_hw::ane::f16_of;
use concorde_hw::gpumx::{Mx, matmul_twin};
use concorde_hw::util::{Rng, median};

fn main() {
    let cold = std::env::args().any(|a| a == "cold");
    let salt = format!("{}", std::process::id());
    let mx = Mx::new(cold.then_some(salt.as_str())).expect("GPU");
    for (l, ms) in &mx.compile_ms {
        println!(
            "library {l}: {ms:.0} ms to compile and make its pipelines ({})",
            if cold { "cold, salted" } else { "OS cache as it is" }
        );
    }
    let rep = |f: &dyn Fn() -> f64| -> f64 {
        let v: Vec<f64> = (0..7).map(|_| f()).collect();
        median(&v)
    };
    let threads = 81_920usize;
    let rounds = 2048u32;
    for f16 in [false, true] {
        let ms = rep(&|| mx.alu(f16, threads, rounds).expect("alu"));
        let flops = threads as f64 * rounds as f64 * if f16 { 16.0 } else { 8.0 } * 2.0;
        println!(
            "shader ALU fma {}: {ms:.3} ms GPU, {:.2} TFLOP/s",
            if f16 { "fp16 (half2)" } else { "fp32" },
            flops / ms / 1e9
        );
    }
    let (groups, sr) = (2560usize, 256u32);
    let ms = rep(&|| mx.simdgroup(groups, sr).expect("sg"));
    let flops = groups as f64 * 4.0 * sr as f64 * 4.0 * 512.0 * 2.0;
    println!("simdgroup_matrix 8x8x8 fp16->fp32: {ms:.3} ms GPU, {:.2} TFLOP/s", flops / ms / 1e9);
    let mut rng = Rng(1);
    for n in [256usize, 512, 1024, 2048] {
        let a: Vec<f64> = (0..n * n).map(|_| rng.below(3) as f64 - 1.0).collect();
        let b: Vec<f64> = (0..n * n).map(|_| rng.below(3) as f64 - 1.0).collect();
        let ah: Vec<u16> = a.iter().map(|&x| f16_of(x as f32)).collect();
        let bh: Vec<u16> = b.iter().map(|&x| f16_of(x as f32)).collect();
        let ai: Vec<i8> = a.iter().map(|&x| x as i8).collect();
        let bi: Vec<i8> = b.iter().map(|&x| x as i8).collect();
        let (c16, _) = mx.matmul_f16(&ah, &bh, n, n, n).expect("f16");
        let (c8, _) = mx.matmul_i8(&ai, &bi, n, n, n).expect("i8");
        if n <= 512 {
            let want = matmul_twin(&a, &b, n, n, n);
            assert!(c16.iter().zip(&want).all(|(g, w)| *g as f64 == *w), "fp16 matmul differs from the twin");
            assert!(c8.iter().zip(&want).all(|(g, w)| *g as f64 == *w), "int8 matmul differs from the twin");
        }
        let t16 = rep(&|| mx.matmul_f16(&ah, &bh, n, n, n).expect("f16").1);
        let t8 = rep(&|| mx.matmul_i8(&ai, &bi, n, n, n).expect("i8").1);
        let fl = 2.0 * (n as f64).powi(3);
        println!(
            "tensor ops matmul {n:>4}^3: fp16 {t16:7.3} ms GPU ({:5.2} TFLOP/s), int8 {t8:7.3} ms GPU ({:5.2} TOP/s)",
            fl / t16 / 1e9,
            fl / t8 / 1e9
        );
    }
    for n in [256usize, 512, 1024, 2048] {
        let mut r = vec![0u8; n * n];
        for i in 0..n {
            r[i * n + i] = 1;
            r[i * n + (i + 1) % n] = 1;
            if rng.below(4) == 0 {
                r[i * n + rng.below(n as u64) as usize] = 1;
            }
        }
        let k = (n as f64).log2().ceil() as usize;
        let (got, _) = mx.closure_i8(&r, n, k).expect("closure");
        if n <= 1024 {
            assert_eq!(got, concorde_hw::cfg::square_bytes(&r, n, k), "closure differs from the twin");
        }
        let t = rep(&|| mx.closure_i8(&r, n, k).expect("closure").1);
        println!("boolean closure N={n:>4} ({k} squarings, int8 tensor ops + threshold): {t:7.3} ms GPU");
    }
}
