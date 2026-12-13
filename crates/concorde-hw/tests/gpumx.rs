//! The GPU's matrix kernels against their CPU twins (rule 0), on small inputs. Run serially:
//! `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-hw --test gpumx -- --test-threads=1`.

use concorde_hw::ane::{f16_of, f32_of};
use concorde_hw::gpumx::{Mx, matmul_twin};
use concorde_hw::util::Rng;

fn small(rng: &mut Rng, n: usize, span: u64) -> Vec<f64> {
    (0..n).map(|_| rng.below(span) as f64 - (span / 2) as f64).collect()
}

#[test]
fn tensor_matmul_f16_equals_twin() {
    let mx = Mx::new(None).expect("GPU");
    let mut rng = Rng(5);
    for &(m, n, k) in &[(64usize, 32usize, 16usize), (64, 64, 64), (128, 96, 80), (100, 70, 50)] {
        let a = small(&mut rng, m * k, 7);
        let b = small(&mut rng, k * n, 7);
        let ah: Vec<u16> = a.iter().map(|&x| f16_of(x as f32)).collect();
        let bh: Vec<u16> = b.iter().map(|&x| f16_of(x as f32)).collect();
        assert!(ah.iter().zip(&a).all(|(&h, &x)| f32_of(h) as f64 == x));
        let (c, _) = mx.matmul_f16(&ah, &bh, m, n, k).expect("matmul");
        let want = matmul_twin(&a, &b, m, n, k);
        let bad = c.iter().zip(&want).filter(|(g, w)| **g as f64 != **w).count();
        assert_eq!(bad, 0, "fp16 matmul {m}x{n}x{k}: {bad} entries differ");
    }
}

#[test]
fn tensor_matmul_i8_equals_twin() {
    let mx = Mx::new(None).expect("GPU");
    let mut rng = Rng(6);
    for &(m, n, k) in &[(64usize, 32usize, 16usize), (64, 64, 64), (128, 96, 80), (100, 70, 50)] {
        let a = small(&mut rng, m * k, 255);
        let b = small(&mut rng, k * n, 255);
        let ai: Vec<i8> = a.iter().map(|&x| x as i8).collect();
        let bi: Vec<i8> = b.iter().map(|&x| x as i8).collect();
        let (c, _) = mx.matmul_i8(&ai, &bi, m, n, k).expect("matmul");
        let want = matmul_twin(&a, &b, m, n, k);
        let bad = c.iter().zip(&want).filter(|(g, w)| **g as f64 != **w).count();
        assert_eq!(bad, 0, "int8 matmul {m}x{n}x{k}: {bad} entries differ");
    }
}

#[test]
fn closure_i8_equals_twin() {
    let mx = Mx::new(None).expect("GPU");
    let mut rng = Rng(9);
    for &n in &[64usize, 96, 128] {
        let mut r = vec![0u8; n * n];
        for i in 0..n {
            r[i * n + i] = 1;
            r[i * n + (i + 1) % n] = (rng.below(3) != 0) as u8;
            r[i * n + rng.below(n as u64) as usize] = (rng.below(4) == 0) as u8;
        }
        let k = (n as f64).log2().ceil() as usize;
        let (got, _) = mx.closure_i8(&r, n, k).expect("closure");
        let want = concorde_hw::cfg::square_bytes(&r, n, k);
        assert_eq!(got, want, "closure n={n}");
    }
}
