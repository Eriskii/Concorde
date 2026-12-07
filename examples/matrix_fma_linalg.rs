// Real Rust Showcase #19 (Milestone 16):
// IEEE-754 Single-Rounding FMA (`f64::mul_add` -> ARM64 `FMADD`),
// Integer `MADD`/`MSUB` Auto-Fusion, 8x8 Dense Linear Algebra, Horner Polynomials,
// and Non-Leaf Hardware FP `d`-Register Promotion!

fn horner_fma(x: f64, c0: f64, c1: f64, c2: f64, c3: f64, c4: f64) -> f64 {
    let p = c4.mul_add(x, c3);
    let p = p.mul_add(x, c2);
    let p = p.mul_add(x, c1);
    p.mul_add(x, c0)
}

fn fma_single_rounding_residual() -> i64 {
    // eps = 2^-52
    let mut eps = 1.0f64;
    let mut i = 0;
    while i < 52 {
        eps = eps * 0.5;
        i += 1;
    }
    let a = 1.0 + eps;
    let neg_c = -(1.0 + 2.0 * eps);
    // Separate multiply + add rounds intermediate a*a to (1 + 2*eps), so (a*a + neg_c) == 0.0!
    let separate = a * a + neg_c;
    // IEEE-754 single-rounding FMA preserves exact 2^-104 residual!
    let fused = a.mul_add(a, neg_c);
    // Scale 2^-104 up by 2^104 to verify exact 1.0 (bit-exact with rustc!)
    let mut scaled = fused;
    let mut k = 0;
    while k < 104 {
        scaled = scaled * 2.0;
        k += 1;
    }
    let sep_zero = if separate == 0.0 { 1 } else { 0 };
    sep_zero * 100 + (scaled as i64)
}

fn matmul_f64_8x8(a: &[f64; 64], b: &[f64; 64], c: &mut [f64; 64]) {
    let mut i = 0usize;
    while i < 8 {
        let mut j = 0usize;
        while j < 8 {
            let mut acc = 0.0f64;
            let mut k = 0usize;
            while k < 8 {
                acc = a[i * 8 + k].mul_add(b[k * 8 + j], acc);
                k += 1;
            }
            c[i * 8 + j] = acc;
            j += 1;
        }
        i += 1;
    }
}

fn matmul_i64_8x8(a: &[i64; 64], b: &[i64; 64], c: &mut [i64; 64]) {
    let mut i = 0usize;
    while i < 8 {
        let mut j = 0usize;
        while j < 8 {
            let mut acc = 0i64;
            let mut k = 0usize;
            while k < 8 {
                // Triggers automatic `OP_MADD` fusion (`acc = a * b + acc`)!
                acc = acc + a[i * 8 + k] * b[k * 8 + j];
                k += 1;
            }
            c[i * 8 + j] = acc;
            j += 1;
        }
        i += 1;
    }
}

fn lcg_and_msub_checksum(seed: i64, rounds: i64) -> i64 {
    let mut s = seed & 0x7FFF_FFFF;
    let mut acc = 1000000i64;
    let mul_a = 1103515245i64;
    let inc_c = 12345i64;
    let mut i = 0i64;
    while i < rounds {
        // Auto-fused `OP_MADD` (bounded so debug rustc never panics on signed overflow!)
        s = (s * mul_a + inc_c) & 0x7FFF_FFFF;
        let x = (s >> 8) & 255;
        let y = (s >> 16) & 255;
        // Auto-fused `OP_MSUB`: `acc = acc - x * y`
        acc = acc - x * y;
        i += 1;
    }
    acc ^ (s & 0xFFFF)
}

fn scale_step(k: i64) -> i64 {
    k * 3 + 7
}

fn nonleaf_fp_pipeline(n: i64) -> i64 {
    // Non-leaf function calling `scale_step` + computing FP FMA results (tests SCRATCH7 + non-leaf d-reg promotion!)
    let mut total = 0.0f64;
    let mut i = 1i64;
    while i <= n {
        let m = scale_step(i);
        let x = (m as f64) * 0.125;
        let y = (i as f64) * 0.25;
        let z = 1.5f64;
        let v = x.mul_add(y, z);
        total = total + v;
        i += 1;
    }
    (total * 100.0) as i64
}

fn main() {
    // 1. IEEE-754 single-rounding FMA proof
    let fma_check = fma_single_rounding_residual();
    println!("fma_check={}", fma_check);
    assert_eq!(fma_check, 101);

    // 2. Horner polynomial with hardware FMA
    let h1 = horner_fma(2.5, 1.0, -0.5, 0.25, -0.125, 0.0625);
    let h2 = horner_fma(-1.75, 3.0, 2.0, -1.0, 0.5, 0.25);
    println!("horner={} {}", (h1 * 100000.0) as i64, (h2 * 100000.0) as i64);

    // 3. 8x8 f64 matrix multiplication via FMA
    let mut af = [0.0f64; 64];
    let mut bf = [0.0f64; 64];
    let mut cf = [0.0f64; 64];
    let mut idx = 0usize;
    while idx < 64 {
        let r = (idx / 8) as i64;
        let col = (idx % 8) as i64;
        af[idx] = ((r * 3 + col - 5) as f64) * 0.25;
        bf[idx] = ((col * 2 - r + 1) as f64) * 0.5;
        idx += 1;
    }
    matmul_f64_8x8(&af, &bf, &mut cf);
    let mut trace_f = 0.0f64;
    let mut frob_sq = 0.0f64;
    let mut i = 0usize;
    while i < 8 {
        trace_f = trace_f + cf[i * 8 + i];
        i += 1;
    }
    idx = 0;
    while idx < 64 {
        frob_sq = cf[idx].mul_add(cf[idx], frob_sq);
        idx += 1;
    }
    let frob = frob_sq.sqrt();
    println!("f64_mat trace={} frob={}", (trace_f * 1000.0) as i64, (frob * 1000.0) as i64);

    // 4. 8x8 i64 matrix multiplication + MADD/MSUB checksum
    let mut ai = [0i64; 64];
    let mut bi = [0i64; 64];
    let mut ci = [0i64; 64];
    idx = 0;
    while idx < 64 {
        let r = (idx / 8) as i64;
        let col = (idx % 8) as i64;
        ai[idx] = r * 7 + col * 3 - 11;
        bi[idx] = col * 5 - r * 2 + 4;
        idx += 1;
    }
    matmul_i64_8x8(&ai, &bi, &mut ci);
    let mut trace_i = 0i64;
    let mut sum_i = 0i64;
    i = 0;
    while i < 8 {
        trace_i += ci[i * 8 + i];
        i += 1;
    }
    idx = 0;
    while idx < 64 {
        sum_i += ci[idx];
        idx += 1;
    }
    println!("i64_mat trace={} sum={}", trace_i, sum_i);

    // 5. LCG + MSUB checksum & non-leaf FP pipeline
    let chk = lcg_and_msub_checksum(1234567, 64);
    let nl = nonleaf_fp_pipeline(20);
    println!("lcg_msub={} nonleaf_fp={}", chk, nl);
}
