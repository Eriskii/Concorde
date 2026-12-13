//! The dataflow kernels against their CPU twins on synthetic problems (`flow::synthetic`). GPU tests: run serially,
//! `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-exotic -- --test-threads=1`.

use concorde_exotic::flow::{solve_jacobi, solve_rr_word, synthetic};
use concorde_exotic::gpu::FlowGpu;

#[test]
fn rr_equals_twin() {
    let p = synthetic(3000, 40, 200, 7);
    let g = FlowGpu::new().expect("GPU");
    let dev = g.load(&p).expect("upload");
    let items: Vec<(u32, u32)> =
        (0..p.funcs.len()).flat_map(|f| (0..p.funcs[f].w).map(move |k| (f as u32, k))).collect();
    let (_, _, status) = g.rr(&p, &dev, &items, 64).expect("fl_rr");
    let mut want = vec![0u64; p.words()];
    for (i, &(f, k)) in items.iter().enumerate() {
        let passes = solve_rr_word(&p, &p.funcs[f as usize], k as usize, &mut want, 64);
        assert_eq!(status[i], passes, "item {i}: passes");
    }
    assert!(dev.live.as_slice()[..p.words()] == want[..], "fl_rr differs from its twin");
}

#[test]
fn sg8_equals_twin() {
    let p = synthetic(2000, 8, 64, 9);
    let g = FlowGpu::new().expect("GPU");
    let dev = g.load(&p).expect("upload");
    let funcs: Vec<u32> = (0..p.funcs.len() as u32).collect();
    for rounds in [1u32, 3, 8] {
        g.sg8(&p, &dev, &funcs, rounds).expect("fl_sg8");
        let mut want = vec![0u64; p.words()];
        for f in &p.funcs {
            solve_jacobi(&p, f, &mut want, rounds);
        }
        assert!(dev.live.as_slice()[..p.words()] == want[..], "fl_sg8 differs from its twin at {rounds} rounds");
    }
}
