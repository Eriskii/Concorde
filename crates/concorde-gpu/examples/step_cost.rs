//! What one loop step costs on this GPU, for the fuel budgets of `docs/GPU-SAFETY.md`: every thread follows a random
//! cycle through a 64 MiB table (one dependent load per step, missing the caches: the worst case of the arena and
//! table walks), and the GPU time of the dispatch is read for 1 to 256k threads. From one thread: the latency of a
//! step; from many: how many threads the GPU keeps in flight before the time grows with the thread count.
//! `cargo run --release -p concorde-gpu --example step_cost [-- STEPS]` (default 1000; at most 4096). Run it with
//! `CONCORDE_GPU_MAX_MS=100`: the largest dispatch is 256k threads x STEPS steps.

use concorde_gpu::{LibrarySpec, MetalContext};

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `p` = (threads, steps, table mask, 0). Each thread starts at its own word and follows `next` for `steps` steps.
kernel void bench_chase(device const uint* next [[buffer(0)]], device uint* out [[buffer(1)]],
                        constant uint4& p [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    if (t >= p.x) return;
    uint steps = min(p.y, 4096u);
    uint x = (t * 2654435761u) & p.z;
    for (uint i = 0; i < steps; i++) { // fuel: bounded (4096)
        x = next[x];
    }
    out[t] = x;
}
"#;

fn main() {
    let steps: u32 = std::env::args().nth(1).map_or(1000, |v| v.parse().expect("steps")).min(4096);
    let mut ctx = MetalContext::empty().unwrap();
    ctx.add_libraries(&[LibrarySpec { label: "bench_chase", sources: &[("chase", SRC)], kernels: &["bench_chase"] }])
        .unwrap();
    let words = 1usize << 24;
    // One random cycle through every word (Sattolo's shuffle), so a walk never settles into the caches.
    let mut next = ctx.alloc_buffer::<u32>(words).unwrap();
    let nx = next.as_mut_slice();
    for (i, x) in nx.iter_mut().enumerate() {
        *x = i as u32;
    }
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for i in (1..words).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let j = (s % i as u64) as usize;
        nx.swap(i, j);
    }
    let out = ctx.alloc_buffer::<u32>(1 << 18).unwrap();
    println!("{} steps per thread; GPU ms (median of 5), ns per step per thread, steps per microsecond in all", steps);
    for &threads in &[1usize, 32, 256, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144] {
        let mut ms = vec![];
        for _ in 0..5 {
            let b = ctx.begin_batch().unwrap();
            b.bind_pipeline(ctx.pipeline("bench_chase"));
            b.set_buffer(0, &next);
            b.set_buffer(1, &out);
            b.set_bytes(2, &[threads as u32, steps, (words - 1) as u32, 0]);
            b.dispatch_threads(threads, 64);
            ms.push(b.commit_and_wait().unwrap());
        }
        ms.sort_by(f64::total_cmp);
        let m = ms[2];
        let per = m * 1e6 / steps as f64;
        println!(
            "threads {threads:>7}: {m:>8.3} ms, {per:>8.1} ns per step, {:>8.0} steps/us",
            threads as f64 * steps as f64 / (m * 1e3)
        );
    }
}
