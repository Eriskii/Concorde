//! What counting loop steps against the command buffer's pool costs (`FUEL_MSL`, docs/GPU-SAFETY.md): every thread
//! takes `STEPS` steps of a cached loop (a load near the last one), plain or through `fuel_take` with `free` steps of its
//! own and chunks of `GPU_FUEL_CHUNK` from the pool, for 64k to 4M threads. The difference is the price of the fuel: one
//! relaxed atomic on one shared word per chunk.
//! `cargo run --release -p concorde-gpu --example pool_cost [-- STEPS]` (default 32; at most 1024). Run it with
//! `CONCORDE_GPU_MAX_MS=100`: the largest dispatch is 4M threads x STEPS steps of a cached load.

use concorde_gpu::safety::FUEL_MSL;
use concorde_gpu::{LibrarySpec, MetalContext};

const SRC: &str = r#"
// `p` = (threads, steps, free, 0).
kernel void bench_pool(device const uint* tab [[buffer(0)]], device uint* out [[buffer(1)]],
                       device atomic_uint* pool [[buffer(2)]], constant uint4& p [[buffer(3)]],
                       uint t [[thread_position_in_grid]]) {
    if (t >= p.x) return;
    uint steps = min(p.y, 1024u);
    uint x = t & 4095u;
    if (p.z == 0xFFFFFFFFu) {
        for (uint i = 0; i < steps; i++) { // fuel: bounded (1024)
            x = tab[(x + i) & 4095u] ^ i;
        }
    } else {
        GpuFuel gf = fuel_begin(pool, 0xFFFFFFFFu, p.z);
        for (uint i = 0; i < steps; i++) { // fuel: bounded (1024)
            if (!fuel_take(gf)) break;
            x = tab[(x + i) & 4095u] ^ i;
        }
    }
    out[t] = x;
}
"#;

fn main() {
    let steps: u32 = std::env::args().nth(1).map_or(32, |v| v.parse().expect("steps")).min(1024);
    let mut ctx = MetalContext::empty().unwrap();
    let src = format!("#include <metal_stdlib>\nusing namespace metal;\n{FUEL_MSL}\n{SRC}");
    let src: &'static str = Box::leak(src.into_boxed_str());
    let sources: &'static [(&str, &str)] = Box::leak(vec![("pool", src)].into_boxed_slice());
    ctx.add_libraries(&[LibrarySpec { label: "bench_pool", sources, kernels: &["bench_pool"] }]).unwrap();
    let mut tab = ctx.alloc_buffer::<u32>(4096).unwrap();
    for (i, x) in tab.as_mut_slice().iter_mut().enumerate() {
        *x = (i as u32).wrapping_mul(2654435761) >> 20;
    }
    let out = ctx.alloc_buffer::<u32>(1 << 22).unwrap();
    let mut pool = ctx.alloc_buffer::<u32>(1).unwrap();
    println!("{steps} steps per thread; GPU ms, median of 5 (free = none: a plain loop)");
    for &threads in &[1usize << 16, 1 << 18, 1 << 20, 1 << 22] {
        let mut line = format!("threads {threads:>8}:");
        for free in [u32::MAX, 0, 8, 32, 256] {
            let mut ms = vec![];
            for _ in 0..5 {
                pool.as_mut_slice()[0] = (1u32 << 31) - 1;
                let b = ctx.begin_batch().unwrap();
                b.bind_pipeline(ctx.pipeline("bench_pool"));
                b.set_buffer(0, &tab);
                b.set_buffer(1, &out);
                b.set_buffer(2, &pool);
                b.set_bytes(3, &[threads as u32, steps, free, 0]);
                b.dispatch_threads(threads, 256);
                ms.push(b.commit_and_wait().unwrap());
            }
            ms.sort_by(f64::total_cmp);
            let name = if free == u32::MAX { "plain".to_string() } else { format!("free {free}") };
            line.push_str(&format!("  {name} {:.3}", ms[2]));
        }
        println!("{line}");
    }
}
