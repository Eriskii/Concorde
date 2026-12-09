mod common;
use common::*;
use concorde_gpu::MetalContext;
use concorde_gpu::radix::*;

#[derive(Clone, Copy, Debug)]
enum Pattern {
    Random,
    FewDistinct,
    Constant,
    Ascending,
    Descending,
    Skewed,
}

const PATTERNS: &[Pattern] = &[
    Pattern::Random,
    Pattern::FewDistinct,
    Pattern::Constant,
    Pattern::Ascending,
    Pattern::Descending,
    Pattern::Skewed,
];

fn gen_keys(pattern: Pattern, n: usize, bits: u32, rng: &mut Rng) -> Vec<u64> {
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    (0..n as u64)
        .map(|i| {
            let v = match pattern {
                Pattern::Random => rng.next_u64(),
                Pattern::FewDistinct => (rng.below(5) as u64).wrapping_mul(0x0123_4567_89AB_CDEF),
                Pattern::Constant => 0xFEDC_BA98_7654_3210,
                Pattern::Ascending => i * 3,
                Pattern::Descending => (n as u64 - i) * 5,
                // Most keys share one digit value, a few differ: stresses the peer logic and the digit runs.
                Pattern::Skewed => {
                    if rng.below(50) == 0 {
                        rng.next_u64()
                    } else {
                        0x1111_1111_1111_1111
                    }
                }
            };
            v & mask
        })
        .collect()
}

fn expected(keys: &[u64], bits: u32) -> (Vec<u64>, Vec<u32>) {
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let mut pairs: Vec<(u64, u32)> = keys.iter().enumerate().map(|(i, &k)| (k, i as u32)).collect();
    pairs.sort_by_key(|p| p.0 & mask); // std's sort is stable
    pairs.into_iter().unzip()
}

#[allow(clippy::too_many_arguments)]
fn check_u32(ctx: &MetalContext, mode: Mode, n: usize, pattern: Pattern, bits: u32, in_place: bool, rng: &mut Rng) {
    let cap = capacity(mode, n);
    let keys64 = gen_keys(pattern, n, bits, rng);
    let mut keys: Vec<u32> = keys64.iter().map(|&k| k as u32).collect();
    keys.resize(cap, 0xFFFF_FFFF);
    let vals: Vec<u32> = (0..cap as u32).collect();
    let (k_in, v_in) = (ctx.upload_slice(&keys).unwrap(), ctx.upload_slice(&vals).unwrap());
    let (k_out, v_out) =
        (ctx.upload_slice(&vec![0x1357_9BDFu32; cap]).unwrap(), ctx.upload_slice(&vec![0x2468_ACE0u32; cap]).unwrap());
    run_with_len(ctx, mode, n, |b, len| {
        if in_place {
            encode_radix_sort_u32(ctx, b, &k_in, &v_in, len, bits)
        } else {
            encode_radix_sort_u32_to(ctx, b, (&k_in, &v_in), (&k_out, &v_out), len, bits)
        }
    });
    let (rk, rv) = if in_place { (&k_in, &v_in) } else { (&k_out, &v_out) };
    let k32: Vec<u64> = keys[..n].iter().map(|&k| k as u64).collect();
    let (want_k, want_v) = expected(&k32, bits);
    let ctxt = format!("{mode:?} n={n} {pattern:?} bits={bits} in_place={in_place}");
    let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
    for i in 0..n {
        assert_eq!(rk.as_slice()[i] & mask, want_k[i] as u32 & mask, "key {ctxt} i={i}");
        assert_eq!(rv.as_slice()[i], want_v[i], "value (stability) {ctxt} i={i}");
    }
    if !in_place && bits > 0 && n > 1 {
        assert_eq!(k_in.as_slice(), &keys[..], "input keys changed: {ctxt}");
        assert_eq!(v_in.as_slice(), &vals[..], "input values changed: {ctxt}");
        assert!(rk.as_slice()[n..].iter().all(|&v| v == 0x1357_9BDF), "wrote keys past n: {ctxt}");
        assert!(rv.as_slice()[n..].iter().all(|&v| v == 0x2468_ACE0), "wrote values past n: {ctxt}");
    }
}

fn check_u64(ctx: &MetalContext, mode: Mode, n: usize, pattern: Pattern, bits: u32, rng: &mut Rng) {
    let cap = capacity(mode, n);
    let mut keys = gen_keys(pattern, n, bits, rng);
    keys.resize(cap, u64::MAX);
    let vals: Vec<u32> = (0..cap as u32).collect();
    let (k_buf, v_buf) = (ctx.upload_slice(&keys).unwrap(), ctx.upload_slice(&vals).unwrap());
    run_with_len(ctx, mode, n, |b, len| encode_radix_sort_u64(ctx, b, &k_buf, &v_buf, len, bits));
    let (want_k, want_v) = expected(&keys[..n], bits);
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    for i in 0..n {
        assert_eq!(k_buf.as_slice()[i] & mask, want_k[i] & mask, "key {mode:?} n={n} {pattern:?} bits={bits} i={i}");
        assert_eq!(v_buf.as_slice()[i], want_v[i], "value (stability) {mode:?} n={n} {pattern:?} bits={bits} i={i}");
    }
}

#[test]
fn radix_u32_is_stable_and_matches_cpu() {
    let ctx = ctx();
    let mut rng = Rng(31337);
    for &mode in MODES {
        for &n in SMALL_SIZES {
            for &pattern in PATTERNS {
                check_u32(&ctx, mode, n, pattern, 32, true, &mut rng);
            }
            check_u32(&ctx, mode, n, Pattern::Random, 32, false, &mut rng);
            for bits in [0u32, 1, 3, 8, 13, 20, 24, 31] {
                check_u32(&ctx, mode, n, Pattern::Random, bits, bits % 2 == 0, &mut rng);
                check_u32(&ctx, mode, n, Pattern::FewDistinct, bits, true, &mut rng);
            }
        }
        for &pattern in &[Pattern::Random, Pattern::Skewed, Pattern::FewDistinct] {
            check_u32(&ctx, mode, (1 << 20) + 7, pattern, 32, true, &mut rng);
        }
    }
}

#[test]
fn radix_u64_is_stable_and_matches_cpu() {
    let ctx = ctx();
    let mut rng = Rng(9001);
    for &mode in MODES {
        for &n in SMALL_SIZES {
            for &pattern in PATTERNS {
                check_u64(&ctx, mode, n, pattern, 64, &mut rng);
            }
            for bits in [1u32, 8, 33, 40, 48, 57] {
                check_u64(&ctx, mode, n, Pattern::Random, bits, &mut rng);
                check_u64(&ctx, mode, n, Pattern::FewDistinct, bits, &mut rng);
            }
        }
        for &pattern in &[Pattern::Random, Pattern::Skewed] {
            check_u64(&ctx, mode, (1 << 20) + 7, pattern, 64, &mut rng);
        }
    }
}

#[test]
fn radix_is_deterministic_across_runs_and_scratch_reuse() {
    let ctx = ctx();
    let mut rng = Rng(77);
    let n = 300_000;
    let keys = gen_keys(Pattern::FewDistinct, n, 32, &mut rng);
    let keys: Vec<u32> = keys.iter().map(|&k| k as u32).collect();
    let vals: Vec<u32> = (0..n as u32).collect();
    let mut first: Option<(Vec<u32>, Vec<u32>)> = None;
    for _ in 0..4 {
        let (k, v) = (ctx.upload_slice(&keys).unwrap(), ctx.upload_slice(&vals).unwrap());
        run(&ctx, |b| encode_radix_sort_u32(&ctx, b, &k, &v, n, 32));
        let got = (k.as_slice().to_vec(), v.as_slice().to_vec());
        match &first {
            None => first = Some(got),
            Some(f) => assert!(*f == got, "output differs between runs"),
        }
    }
    let stats = ctx.scratch_stats();
    assert!(stats.reused > 0, "scratch pool was never reused: {stats:?}");
}

#[test]
fn radix_rejects_bad_arguments() {
    let ctx = ctx();
    let (k, v) = (ctx.alloc_zeroed::<u32>(100).unwrap(), ctx.alloc_zeroed::<u32>(100).unwrap());
    let batch = ctx.begin_batch().unwrap();
    assert!(encode_radix_sort_u32(&ctx, &batch, &k, &v, 100usize, 33).is_err());
    assert!(encode_radix_sort_u32(&ctx, &batch, &k, &v, 101usize, 32).is_err());
    assert!(encode_radix_sort_u32(&ctx, &batch, &k, &v, 100usize, 32).is_ok());
    batch.commit_and_wait().unwrap();
}
