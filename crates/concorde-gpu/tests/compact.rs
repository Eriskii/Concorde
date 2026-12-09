mod common;
use common::*;
use concorde_gpu::compact::*;

fn flags_for(n: usize, density: u32, rng: &mut Rng) -> Vec<u32> {
    // density = keep one in `density` items on average; 0 = keep none, 1 = keep all.
    (0..n).map(|_| u32::from(density == 1 || (density > 1 && rng.below(density) == 0))).collect()
}

#[test]
fn compaction_matches_cpu() {
    let ctx = ctx();
    let mut rng = Rng(12345);
    for &mode in MODES {
        for &n in BOUNDARY_SIZES {
            for density in [0u32, 1, 2, 16, 1000] {
                if n > 10_000 && density != 2 {
                    continue; // keep the million-element runs to one density
                }
                let cap = capacity(mode, n);
                let mut flags = flags_for(n, density, &mut rng);
                flags.resize(cap, 1); // junk past n must be ignored
                let payload: Vec<u32> = (0..cap).map(|_| rng.next_u32()).collect();
                let flags_buf = ctx.upload_slice(&flags).unwrap();
                let payload_buf = ctx.upload_slice(&payload).unwrap();
                let sentinel = vec![0x5555_5555u32; cap];
                let [indices, selected, scattered, offsets] =
                    std::array::from_fn(|_| ctx.upload_slice(&sentinel).unwrap());
                let [count1, count2, count3] = std::array::from_fn(|_| ctx.alloc_zeroed::<u32>(1).unwrap());
                run_with_len(&ctx, mode, n, |b, len| {
                    encode_select_indices(&ctx, b, &flags_buf, &indices, &count1, len)?;
                    encode_select_u32(&ctx, b, &flags_buf, &payload_buf, &selected, &count2, len)?;
                    // Two-step form: shared offsets, payload scatter.
                    encode_compact_offsets(&ctx, b, &flags_buf, &offsets, &count3, len)?;
                    encode_scatter_kept_u32(&ctx, b, &flags_buf, &offsets, &payload_buf, &scattered, len)
                });
                let kept: Vec<usize> = (0..n).filter(|&i| flags[i] == 1).collect();
                for c in [&count1, &count2, &count3] {
                    assert_eq!(c.as_slice()[0] as usize, kept.len(), "count {mode:?} n={n} density={density}");
                }
                for (j, &i) in kept.iter().enumerate() {
                    assert_eq!(indices.as_slice()[j], i as u32, "indices {mode:?} n={n} d={density} j={j}");
                    assert_eq!(selected.as_slice()[j], payload[i], "select {mode:?} n={n} d={density} j={j}");
                    assert_eq!(scattered.as_slice()[j], payload[i], "scatter {mode:?} n={n} d={density} j={j}");
                }
                for buf in [&indices, &selected, &scattered] {
                    assert!(buf.as_slice()[kept.len()..].iter().all(|&v| v == 0x5555_5555), "wrote past count");
                }
            }
        }
    }
}
