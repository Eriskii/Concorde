mod common;

use common::*;
use concorde_webgpu::reduce::{ReduceOp, encode_reduce_u32};
use concorde_webgpu::scan::{encode_scan_u32, encode_scan_u32_total};

fn check_scan(ctx: &concorde_webgpu::WebGpuContext, mode: Mode, n: usize, in_place: bool) {
    let cap = capacity(mode, n);
    let mut rng = Rng(n as u64 + 99);
    let input: Vec<u32> = (0..cap).map(|_| rng.below(7)).collect();
    let in_buf = ctx.upload_slice(&input).unwrap();
    let out_sep = ctx.upload_slice(&vec![0xABCD_0123u32; cap]).unwrap();
    let total = ctx.alloc_zeroed::<u32>(1).unwrap();
    let out_buf = if in_place { &in_buf } else { &out_sep };
    run_with_len(ctx, mode, n, |b, len| encode_scan_u32_total(ctx, b, &in_buf, out_buf, &total, len));
    let got = out_buf.read(ctx).unwrap();
    let mut acc = 0u32;
    for (i, &x) in input[..n].iter().enumerate() {
        assert_eq!(got[i], acc, "{mode:?} n={n} in_place={in_place} i={i}");
        acc = acc.wrapping_add(x);
    }
    assert_eq!(total.read(ctx).unwrap()[0], acc, "{mode:?} n={n} total");
    if !in_place {
        assert!(got[n..].iter().all(|&v| v == 0xABCD_0123), "{mode:?} n={n}: wrote past n");
    }
}

#[test]
fn scan_matches_cpu_across_level_boundaries() {
    let ctx = ctx();
    for &mode in MODES {
        for &n in BOUNDARY_SIZES {
            check_scan(&ctx, mode, n, false);
            check_scan(&ctx, mode, n, true);
        }
        check_scan(&ctx, mode, 1_000_003, false);
    }
    // Three levels (> 1024 * 1024 elements), host length.
    check_scan(&ctx, Mode::Host, 3 * 1024 * 1024 + 5, false);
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
    assert_eq!(scan.total(&ctx).unwrap(), n as u32);
    assert_eq!(out.read(&ctx).unwrap()[n - 1], n as u32 - 1);
}

fn check_reduce(ctx: &concorde_webgpu::WebGpuContext, mode: Mode, n: usize, op: ReduceOp) {
    let cap = capacity(mode, n);
    let mut rng = Rng(n as u64 + 7 * (op as u64 + 1));
    let input: Vec<u32> = (0..cap).map(|_| rng.next_u32()).collect();
    let in_buf = ctx.upload_slice(&input).unwrap();
    let out = ctx.upload_slice(&[0xDEAD_BEEFu32]).unwrap();
    run_with_len(ctx, mode, n, |b, len| encode_reduce_u32(ctx, b, op, &in_buf, &out, len));
    let expected = match op {
        ReduceOp::Sum => input[..n].iter().fold(0u32, |a, &b| a.wrapping_add(b)),
        ReduceOp::Max => input[..n].iter().copied().max().unwrap_or(0),
        ReduceOp::Min => input[..n].iter().copied().min().unwrap_or(u32::MAX),
    };
    assert_eq!(out.read(ctx).unwrap()[0], expected, "{mode:?} n={n} op={op:?}");
}

#[test]
fn reduce_matches_cpu() {
    let ctx = ctx();
    for &mode in MODES {
        for &n in BOUNDARY_SIZES {
            for op in [ReduceOp::Sum, ReduceOp::Max, ReduceOp::Min] {
                check_reduce(&ctx, mode, n, op);
            }
        }
        check_reduce(&ctx, mode, 1_000_003, ReduceOp::Sum);
    }
    // Wrapping sum and all-ones min boundary.
    let input = ctx.upload_slice(&[u32::MAX, 2, u32::MAX]).unwrap();
    let out = ctx.alloc_zeroed::<u32>(1).unwrap();
    run(&ctx, |b| encode_reduce_u32(&ctx, b, ReduceOp::Sum, &input, &out, 3));
    assert_eq!(out.read(&ctx).unwrap()[0], 0u32.wrapping_add(u32::MAX).wrapping_add(2).wrapping_add(u32::MAX));
    run(&ctx, |b| encode_reduce_u32(&ctx, b, ReduceOp::Min, &input, &out, 3));
    assert_eq!(out.read(&ctx).unwrap()[0], 2);
}
