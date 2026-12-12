//! What one loop step costs when the threads of a SIMD group take different branches (docs/GPU-SAFETY.md, "The model"):
//! `step_cost` measures a dependent cache-missing load that every thread runs the same way; here every step is a
//! `switch` over `K` cases picked by the value just loaded, each case a dependent load with its own arithmetic, so with
//! `K > 1` the lanes of a SIMD group spread over up to `K` paths, as an interpreter's threads do (the parser's
//! `syn_parse`, the checker's rule kernels). Prints, for K = 1, 2, 4, 8, 16, 32: ns per step for one thread (the latency
//! side) and steps per microsecond for 16k threads (the throughput side; 16k x 256 steps is 1.1 ms at the model's rate, 35 ms even if every SIMD group ran 32 paths one after another), against K = 1.
//! `cargo run --release -p concorde-gpu --example branch_cost [-- STEPS]` (default 256; at most 1024). Run it with
//! `CONCORDE_GPU_MAX_MS=100`: the largest dispatch is 16k threads x STEPS steps.

use concorde_gpu::{LibrarySpec, MetalContext};

/// The kernel's source: case `c` of 32 loads `next[(x op_c k_c) & mask]` with a different operation for each case.
fn source() -> String {
    let mut cases = String::new();
    for c in 0..32u32 {
        let k = 2 * c + 1;
        let expr = match c % 4 {
            0 => format!("x ^ {k}u"),
            1 => format!("x + {k}u"),
            2 => format!("x * {k}u"),
            _ => format!("rotate(x, {}u) ^ {k}u", c % 31 + 1),
        };
        cases.push_str(&format!("            case {c}: x = next[({expr}) & p.z]; break;\n"));
    }
    format!(
        r#"
#include <metal_stdlib>
using namespace metal;

// `p` = (threads, steps, table mask, cases K).
kernel void bench_branchy(device const uint* next [[buffer(0)]], device uint* out [[buffer(1)]],
                          constant uint4& p [[buffer(2)]], uint t [[thread_position_in_grid]]) {{
    if (t >= p.x) return;
    uint steps = min(p.y, 1024u);
    uint k = clamp(p.w, 1u, 32u);
    uint x = (t * 2654435761u) & p.z;
    for (uint i = 0; i < steps; i++) {{ // fuel: bounded (1024)
        switch ((x >> 7) % k) {{
{cases}            default: x = next[x]; break;
        }}
    }}
    out[t] = x;
}}
"#
    )
}

fn main() {
    let steps: u32 = std::env::args().nth(1).map_or(256, |v| v.parse().expect("steps")).min(1024);
    let mut ctx = MetalContext::empty().unwrap();
    let src: &'static str = Box::leak(source().into_boxed_str());
    let sources: &'static [(&str, &str)] = Box::leak(vec![("branchy", src)].into_boxed_slice());
    ctx.add_libraries(&[LibrarySpec { label: "bench_branchy", sources, kernels: &["bench_branchy"] }]).unwrap();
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
    let out = ctx.alloc_buffer::<u32>(1 << 14).unwrap();
    let run = |threads: usize, k: u32| -> f64 {
        let mut ms = vec![];
        for _ in 0..5 {
            let b = ctx.begin_batch().unwrap();
            b.bind_pipeline(ctx.pipeline("bench_branchy"));
            b.set_buffer(0, &next);
            b.set_buffer(1, &out);
            b.set_bytes(2, &[threads as u32, steps, (words - 1) as u32, k]);
            b.dispatch_threads(threads, 64);
            ms.push(b.commit_and_wait().unwrap());
        }
        ms.sort_by(f64::total_cmp);
        ms[2]
    };
    println!("{steps} steps per thread; GPU ms, median of 5");
    let (base_lat, base_thr) = (run(1, 1), run(1 << 14, 1));
    for k in [1u32, 2, 4, 8, 16, 32] {
        let (lat, thr) = (run(1, k), run(1 << 14, k));
        let ns = lat * 1e6 / steps as f64;
        let per_us = (1u64 << 16) as f64 * steps as f64 / (thr * 1e3);
        println!(
            "K {k:>2}: one thread {lat:>7.3} ms = {ns:>6.1} ns per step ({:.2}x K=1); 16k threads {thr:>7.3} ms = \
             {per_us:>6.0} steps/us ({:.2}x slower than K=1)",
            lat / base_lat,
            thr / base_thr
        );
    }
}
