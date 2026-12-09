mod common;
use common::*;
use concorde_gpu::segscan::*;

fn cpu(values: &[u32], flags: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(values.len());
    let mut run = 0u32;
    for i in 0..values.len() {
        if flags[i] != 0 {
            run = 0;
        }
        out.push(run);
        run = run.wrapping_add(values[i]);
    }
    out
}

fn check(ctx: &concorde_gpu::MetalContext, mode: Mode, n: usize, head_every: u32, in_place: bool, rng: &mut Rng) {
    let cap = capacity(mode, n);
    let values: Vec<u32> = (0..cap).map(|_| rng.below(1000)).collect();
    // head_every: 0 = no heads at all, 1 = every item, k = one in k on average. Non-zero flags may be any value.
    let flags: Vec<u32> = (0..cap)
        .map(|_| if head_every == 1 || (head_every > 1 && rng.below(head_every) == 0) { 1 + rng.below(5) } else { 0 })
        .collect();
    let val_buf = ctx.upload_slice(&values).unwrap();
    let flag_buf = ctx.upload_slice(&flags).unwrap();
    let out_sep = ctx.upload_slice(&vec![0x7777_7777u32; cap]).unwrap();
    let out = if in_place { &val_buf } else { &out_sep };
    run_with_len(ctx, mode, n, |b, len| encode_segmented_scan_u32(ctx, b, &val_buf, &flag_buf, out, len));
    let want = cpu(&values[..n], &flags[..n]);
    let got = &out.as_slice()[..n];
    if let Some(i) = (0..n).find(|&i| got[i] != want[i]) {
        panic!(
            "{mode:?} n={n} head_every={head_every} in_place={in_place}: first mismatch at {i}: got {} want {}",
            got[i], want[i]
        );
    }
    if !in_place {
        assert!(out.as_slice()[n..].iter().all(|&v| v == 0x7777_7777), "wrote past n");
    }
}

#[test]
fn segmented_scan_matches_cpu() {
    let ctx = ctx();
    let mut rng = Rng(2024);
    for &mode in MODES {
        for &n in BOUNDARY_SIZES {
            for head_every in [0u32, 1, 2, 7, 300, 5000] {
                if n > 10_000 && head_every != 300 && head_every != 5000 {
                    continue;
                }
                check(&ctx, mode, n, head_every, false, &mut rng);
            }
            check(&ctx, mode, n, 50, true, &mut rng);
        }
        // Three levels (> 1024 * 1024 items), with segments longer and shorter than a block.
        for head_every in [0u32, 100, 3000, 400_000] {
            check(&ctx, mode, 3 * 1024 * 1024 + 11, head_every, false, &mut rng);
        }
    }
}
