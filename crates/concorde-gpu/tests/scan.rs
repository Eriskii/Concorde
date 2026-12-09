mod common;
use common::*;
use concorde_gpu::scan::*;

fn check(ctx: &concorde_gpu::MetalContext, mode: Mode, n: usize, in_place: bool) {
    let cap = capacity(mode, n);
    let mut rng = Rng(n as u64 + 99);
    let input: Vec<u32> = (0..cap).map(|_| rng.below(7)).collect();
    let in_buf = ctx.upload_slice(&input).unwrap();
    let out_sep = ctx.upload_slice(&vec![0xABCD_0123u32; cap]).unwrap();
    let total = ctx.alloc_zeroed::<u32>(1).unwrap();
    let out_buf = if in_place { &in_buf } else { &out_sep };
    run_with_len(ctx, mode, n, |b, len| encode_scan_u32_total(ctx, b, &in_buf, out_buf, &total, len));
    let mut acc = 0u32;
    for (i, &x) in input[..n].iter().enumerate() {
        assert_eq!(out_buf.as_slice()[i], acc, "{mode:?} n={n} in_place={in_place} i={i}");
        acc += x;
    }
    assert_eq!(total.as_slice()[0], acc, "{mode:?} n={n} total");
    if !in_place {
        assert!(out_buf.as_slice()[n..].iter().all(|&v| v == 0xABCD_0123), "{mode:?} n={n}: wrote past n");
    }
}

#[test]
fn scan_matches_cpu_across_level_boundaries() {
    let ctx = ctx();
    for &mode in MODES {
        for &n in BOUNDARY_SIZES {
            check(&ctx, mode, n, false);
            check(&ctx, mode, n, true);
        }
        // Three levels: more than 1024 * 1024 elements.
        check(&ctx, mode, 3 * 1024 * 1024 + 5, false);
    }
}

#[test]
fn scan_struct_reports_total() {
    let ctx = ctx();
    let n = 5000;
    let input = ctx.upload_slice(&vec![1u32; n]).unwrap();
    let out = ctx.alloc_zeroed::<u32>(n).unwrap();
    let batch = ctx.begin_batch().unwrap();
    let scan = encode_scan_u32(&ctx, &batch, &input, &out, n).unwrap();
    batch.commit_and_wait().unwrap();
    assert_eq!(scan.total(), n as u32);
    assert_eq!(out.as_slice()[n - 1], n as u32 - 1);
}
