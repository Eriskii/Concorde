mod common;

use common::*;
use concorde_webgpu::radix::*;

#[derive(Clone, Copy, Debug)]
enum Pattern {
    Random,
    Duplicates,
    Equal,
    Reverse,
    LowBits,
}

fn gen_keys(pattern: Pattern, n: usize, bits: u32, rng: &mut Rng) -> Vec<u64> {
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    (0..n)
        .map(|i| {
            let raw = match pattern {
                Pattern::Random => rng.next_u64(),
                Pattern::Duplicates => rng.below(11) as u64,
                Pattern::Equal => 42,
                Pattern::Reverse => (n - i) as u64,
                Pattern::LowBits => (i as u64 % 17) | (rng.next_u64() << 16),
            };
            raw & mask & if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
        })
        .collect()
}

fn expected(keys: &[u32], values: &[u32], bits: u32) -> (Vec<u64>, Vec<u32>) {
    let mask = if bits >= 32 { u64::MAX } else { (1u64 << bits) - 1 };
    let mut pairs: Vec<(u64, usize)> = keys.iter().enumerate().map(|(i, &k)| ((k as u64) & mask, i)).collect();
    pairs.sort_by_key(|&(k, idx)| (k, idx));
    let out_keys: Vec<u64> = pairs.iter().map(|&(k, _)| k).collect();
    let out_vals: Vec<u32> = pairs.iter().map(|&(_, idx)| values[idx]).collect();
    (out_keys, out_vals)
}

fn expected64(keys: &[u64], values: &[u32], bits: u32) -> (Vec<u64>, Vec<u32>) {
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let mut pairs: Vec<(u64, usize)> = keys.iter().enumerate().map(|(i, &k)| (k & mask, i)).collect();
    pairs.sort_by_key(|&(k, idx)| (k, idx));
    let out_keys: Vec<u64> = pairs.iter().map(|&(k, _)| k).collect();
    let out_vals: Vec<u32> = pairs.iter().map(|&(_, idx)| values[idx]).collect();
    (out_keys, out_vals)
}

fn check_u32(
    ctx: &concorde_webgpu::WebGpuContext,
    mode: Mode,
    n: usize,
    pattern: Pattern,
    bits: u32,
    in_place: bool,
    rng: &mut Rng,
) {
    let cap = capacity(mode, n);
    let keys64 = gen_keys(pattern, cap, bits, rng);
    let keys: Vec<u32> = keys64.iter().map(|&k| k as u32).collect();
    let values: Vec<u32> = (0..cap).map(|i| (i as u32) ^ 0xA5A5_0000).collect();
    let (exp_keys64, exp_vals) = expected(&keys[..n], &values[..n], bits);
    let exp_keys: Vec<u32> = exp_keys64.iter().map(|&k| k as u32).collect();

    let k_in = ctx.upload_slice(&keys).unwrap();
    let v_in = ctx.upload_slice(&values).unwrap();
    let k_out_sep = ctx.upload_slice(&vec![0xDEAD_BEEFu32; cap]).unwrap();
    let v_out_sep = ctx.upload_slice(&vec![0xDEAD_BEEFu32; cap]).unwrap();
    let (k_out, v_out) = if in_place { (&k_in, &v_in) } else { (&k_out_sep, &v_out_sep) };
    run_with_len(ctx, mode, n, |b, len| encode_radix_sort_u32_to(ctx, b, (&k_in, &v_in), (k_out, v_out), len, bits));
    let got_k = k_out.read(ctx).unwrap();
    let got_v = v_out.read(ctx).unwrap();
    assert_eq!(&got_k[..n], &exp_keys[..], "{mode:?} n={n} pattern={pattern:?} bits={bits} in_place={in_place} keys");
    assert_eq!(&got_v[..n], &exp_vals[..], "{mode:?} n={n} pattern={pattern:?} bits={bits} in_place={in_place} vals");
    if !in_place {
        assert_eq!(&k_in.read(ctx).unwrap()[..], &keys[..], "input keys modified");
        assert_eq!(&v_in.read(ctx).unwrap()[..], &values[..], "input values modified");
        assert!(got_k[n..].iter().all(|&v| v == 0xDEAD_BEEF), "output keys past n touched");
        assert!(got_v[n..].iter().all(|&v| v == 0xDEAD_BEEF), "output values past n touched");
    } else {
        assert_eq!(&k_in.read(ctx).unwrap()[n..], &keys[n..], "in-place keys past n touched");
        assert_eq!(&v_in.read(ctx).unwrap()[n..], &values[n..], "in-place values past n touched");
    }
}

fn check_u64(
    ctx: &concorde_webgpu::WebGpuContext,
    mode: Mode,
    n: usize,
    pattern: Pattern,
    bits: u32,
    in_place: bool,
    rng: &mut Rng,
) {
    let cap = capacity(mode, n);
    let keys = gen_keys(pattern, cap, bits, rng);
    let values: Vec<u32> = (0..cap).map(|i| (i as u32) ^ 0x5A5A_0000).collect();
    let (exp_keys, exp_vals) = expected64(&keys[..n], &values[..n], bits);

    let k_in = ctx.upload_slice(&keys).unwrap();
    let v_in = ctx.upload_slice(&values).unwrap();
    let k_out_sep = ctx.upload_slice(&vec![0xDEAD_BEEF_CAFE_F00Du64; cap]).unwrap();
    let v_out_sep = ctx.upload_slice(&vec![0xDEAD_BEEFu32; cap]).unwrap();
    let (k_out, v_out) = if in_place { (&k_in, &v_in) } else { (&k_out_sep, &v_out_sep) };
    run_with_len(ctx, mode, n, |b, len| encode_radix_sort_u64_to(ctx, b, (&k_in, &v_in), (k_out, v_out), len, bits));
    let got_k = k_out.read(ctx).unwrap();
    let got_v = v_out.read(ctx).unwrap();
    assert_eq!(&got_k[..n], &exp_keys[..], "{mode:?} n={n} pattern={pattern:?} bits={bits} in_place={in_place} keys");
    assert_eq!(&got_v[..n], &exp_vals[..], "{mode:?} n={n} pattern={pattern:?} bits={bits} in_place={in_place} vals");
    if !in_place {
        assert_eq!(&k_in.read(ctx).unwrap()[..], &keys[..], "input keys modified");
        assert!(got_k[n..].iter().all(|&v| v == 0xDEAD_BEEF_CAFE_F00D), "output keys past n touched");
    } else {
        assert_eq!(&k_in.read(ctx).unwrap()[n..], &keys[n..], "in-place keys past n touched");
    }
}

#[test]
fn radix_u32_is_stable_and_matches_cpu() {
    let ctx = ctx();
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    for &n in RADIX_SIZES {
        for &pattern in &[Pattern::Random, Pattern::Duplicates, Pattern::Equal, Pattern::Reverse, Pattern::LowBits] {
            let bits = match pattern {
                Pattern::LowBits => 5,
                _ => 8,
            };
            check_u32(&ctx, Mode::Host, n, pattern, bits, false, &mut rng);
        }
    }
    for &mode in MODES {
        for &bits in &[0u32, 1, 5, 8, 9, 13, 20, 32] {
            check_u32(&ctx, mode, 257, Pattern::Random, bits, false, &mut rng);
            check_u32(&ctx, mode, 257, Pattern::Random, bits, true, &mut rng);
            if bits > 0 {
                check_u32(&ctx, mode, 2049, Pattern::Duplicates, bits, false, &mut rng);
            }
        }
    }
}

#[test]
fn radix_u64_is_stable_and_matches_cpu() {
    let ctx = ctx();
    let mut rng = Rng(0x0FED_CBA9_8765_4321);
    for &n in &[0usize, 1, 2, 33, 255, 257, 2047, 2048, 2049, 4096] {
        check_u64(&ctx, Mode::Host, n, Pattern::Random, 64, false, &mut rng);
        check_u64(&ctx, Mode::Host, n, Pattern::Duplicates, 64, false, &mut rng);
    }
    for &mode in MODES {
        for &bits in &[0u32, 1, 7, 17, 33, 40, 64] {
            check_u64(&ctx, mode, 257, Pattern::Random, bits, false, &mut rng);
            check_u64(&ctx, mode, 257, Pattern::Random, bits, true, &mut rng);
        }
    }
}

#[test]
fn radix_in_place_matches_to() {
    let ctx = ctx();
    let mut rng = Rng(0xAAAA_BBBB_CCCC_DDDD);
    for &n in &[0usize, 1, 2, 255, 256, 2048, 2049] {
        check_u32(&ctx, Mode::Host, n, Pattern::Duplicates, 8, true, &mut rng);
        check_u64(&ctx, Mode::Host, n, Pattern::Random, 17, true, &mut rng);
    }
}

#[test]
fn radix_is_deterministic_across_runs() {
    let ctx = ctx();
    let n = 5000;
    let mut rng = Rng(99);
    let keys: Vec<u32> = (0..n).map(|_| rng.below(1000)).collect();
    let vals: Vec<u32> = (0..n as u32).collect();
    let mut first = None;
    for _ in 0..3 {
        let k = ctx.upload_slice(&keys).unwrap();
        let v = ctx.upload_slice(&vals).unwrap();
        run(&ctx, |b| encode_radix_sort_u32(&ctx, b, &k, &v, n, 16));
        let got = (k.read(&ctx).unwrap(), v.read(&ctx).unwrap());
        if let Some(prev) = &first {
            assert_eq!(prev, &got);
        } else {
            first = Some(got);
        }
    }
}

#[test]
fn radix_rejects_bad_arguments() {
    let ctx = ctx();
    let k32 = ctx.alloc_buffer::<u32>(4).unwrap();
    let v = ctx.alloc_buffer::<u32>(4).unwrap();
    let batch = ctx.begin_batch().unwrap();
    assert!(encode_radix_sort_u32(&ctx, &batch, &k32, &v, 4usize, 33).is_err());
    let k64 = ctx.alloc_buffer::<u64>(4).unwrap();
    assert!(encode_radix_sort_u64(&ctx, &batch, &k64, &v, 4usize, 65).is_err());
    let small = ctx.alloc_buffer::<u32>(2).unwrap();
    assert!(encode_radix_sort_u32(&ctx, &batch, &small, &v, 4usize, 8).is_err());
}
