mod common;
use common::*;
use concorde_gpu::ops::*;

#[test]
fn fill_iota_copy_gather_scatter_match_cpu() {
    let ctx = ctx();
    let mut rng = Rng(7);
    for &mode in MODES {
        for &n in SMALL_SIZES {
            let cap = capacity(mode, n);
            let src: Vec<u32> = (0..cap).map(|_| rng.next_u32()).collect();
            // A permutation of 0..n as the index list (valid for gather and, being distinct, for scatter).
            let mut perm: Vec<u32> = (0..n as u32).collect();
            for i in (1..n).rev() {
                perm.swap(i, rng.below(i as u32 + 1) as usize);
            }
            perm.resize(cap, 0);
            let src_buf = ctx.upload_slice(&src).unwrap();
            let idx_buf = ctx.upload_slice(&perm).unwrap();
            let sentinel = vec![0xDEAD_BEEFu32; cap];
            let [filled, iota, copied, gathered, scattered] =
                std::array::from_fn(|_| ctx.upload_slice(&sentinel).unwrap());
            run_with_len(&ctx, mode, n, |b, len| {
                encode_fill_u32(&ctx, b, &filled, len, 42)?;
                encode_iota_u32(&ctx, b, &iota, len, 1000)?;
                encode_copy_u32(&ctx, b, &src_buf, &copied, len)?;
                encode_gather_u32(&ctx, b, &src_buf, &idx_buf, &gathered, len)?;
                encode_scatter_u32(&ctx, b, &src_buf, &idx_buf, &scattered, len)
            });
            for i in 0..cap {
                let live = i < n;
                let or = |v: u32| if live { v } else { 0xDEAD_BEEF };
                assert_eq!(filled.as_slice()[i], or(42), "fill {mode:?} n={n} i={i}");
                assert_eq!(iota.as_slice()[i], or(1000 + i as u32), "iota {mode:?} n={n} i={i}");
                assert_eq!(copied.as_slice()[i], or(src[i]), "copy {mode:?} n={n} i={i}");
                assert_eq!(gathered.as_slice()[i], or(src[perm[i] as usize]), "gather {mode:?} n={n} i={i}");
            }
            let mut expect = sentinel.clone();
            for i in 0..n {
                expect[perm[i] as usize] = src[i];
            }
            assert_eq!(scattered.as_slice(), &expect[..], "scatter {mode:?} n={n}");
        }
    }
}

#[test]
fn undersized_buffers_are_rejected() {
    let ctx = ctx();
    let small = ctx.alloc_zeroed::<u32>(10).unwrap();
    let batch = ctx.begin_batch().unwrap();
    assert!(encode_fill_u32(&ctx, &batch, &small, 11usize, 0).is_err());
    assert!(encode_fill_u32(&ctx, &batch, &small, 10usize, 0).is_ok());
    batch.commit_and_wait().unwrap();
}
