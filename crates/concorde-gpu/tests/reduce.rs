mod common;
use common::*;
use concorde_gpu::reduce::*;

#[test]
fn reductions_match_cpu() {
    let ctx = ctx();
    let mut sizes = BOUNDARY_SIZES.to_vec();
    sizes.extend([4096 * 4096 + 1, 4096 * 4096]); // three levels
    for &mode in MODES {
        for &n in &sizes {
            let cap = capacity(mode, n);
            let mut rng = Rng(n as u64 + 5);
            let data: Vec<u32> = (0..cap).map(|_| rng.next_u32()).collect();
            let buf = ctx.upload_slice(&data).unwrap();
            let [sum, max, min] = std::array::from_fn(|_| ctx.upload_slice(&[0xFFFF_FFFFu32; 2]).unwrap());
            run_with_len(&ctx, mode, n, |b, len| {
                encode_reduce_u32(&ctx, b, ReduceOp::Sum, &buf, &sum, len)?;
                encode_reduce_u32(&ctx, b, ReduceOp::Max, &buf, &max, len)?;
                encode_reduce_u32(&ctx, b, ReduceOp::Min, &buf, &min, len)
            });
            let live = &data[..n];
            let want_sum = live.iter().fold(0u32, |a, &v| a.wrapping_add(v));
            let want_max = live.iter().copied().max().unwrap_or(ReduceOp::Max.identity());
            let want_min = live.iter().copied().min().unwrap_or(ReduceOp::Min.identity());
            assert_eq!(sum.as_slice()[0], want_sum, "sum {mode:?} n={n}");
            assert_eq!(max.as_slice()[0], want_max, "max {mode:?} n={n}");
            assert_eq!(min.as_slice()[0], want_min, "min {mode:?} n={n}");
            assert_eq!(sum.as_slice()[1], 0xFFFF_FFFF, "wrote past out[0]");
        }
    }
}
