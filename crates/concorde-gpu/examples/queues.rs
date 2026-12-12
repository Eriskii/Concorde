//! Does a second command queue run beside the first? Two dispatches of a few SIMD groups each (every thread chases a
//! random cycle through a 64 MiB table for a fixed number of steps: a long, latency-bound kernel that leaves most of the
//! GPU idle, like the body resolver's tail) are run three ways: in one command buffer, as two command buffers on one
//! queue, and as one command buffer on each of two queues committed together. Equal wall times for the last two mean
//! the queues are serialized; about half means they run at once.
//! `CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-gpu --example queues [-- STEPS THREADS]` (default 8192 steps
//! of about 233 ns, 256 threads: about 2 ms per dispatch; at most 32768 steps).

use concorde_gpu::{CommandBatch, GpuBuffer, LibrarySpec, MetalContext, StartupReport};
use std::time::Instant;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `p` = (threads, steps, table mask, seed). Each thread starts at its own word and follows `next` for `steps` steps.
kernel void bench_queue_chase(device const uint* next [[buffer(0)]], device uint* out [[buffer(1)]],
                              constant uint4& p [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    if (t >= p.x) return;
    uint steps = min(p.y, 32768u);
    uint x = ((t + p.w) * 2654435761u) & p.z;
    for (uint i = 0; i < steps; i++) { // fuel: bounded (32768)
        x = next[x];
    }
    out[t] = x;
}

// The same chase with a word `w` the thread 0 writes at the end (`bench_queue_w`) or every thread reads at the start
// (`bench_queue_r`): Metal's hazard tracking orders command buffers by such bindings (`const` or not).
kernel void bench_queue_w(device const uint* next [[buffer(0)]], device uint* out [[buffer(1)]],
                          constant uint4& p [[buffer(2)]], device uint* w [[buffer(3)]],
                          uint t [[thread_position_in_grid]]) {
    if (t >= p.x) return;
    uint steps = min(p.y, 32768u);
    uint x = ((t + p.w) * 2654435761u) & p.z;
    for (uint i = 0; i < steps; i++) { // fuel: bounded (32768)
        x = next[x];
    }
    out[t] = x;
    if (t == 0) w[0] = x & 1u;
}

kernel void bench_queue_r(device const uint* next [[buffer(0)]], device uint* out [[buffer(1)]],
                          constant uint4& p [[buffer(2)]], device const uint* w [[buffer(3)]],
                          uint t [[thread_position_in_grid]]) {
    if (t >= p.x) return;
    uint steps = min(p.y, 32768u);
    uint x = ((t + p.w + w[0]) * 2654435761u) & p.z;
    for (uint i = 0; i < steps; i++) { // fuel: bounded (32768)
        x = next[x];
    }
    out[t] = x;
}
"#;

fn context(device: &concorde_gpu::device::Device) -> MetalContext {
    let queue = device.newCommandQueue().expect("queue");
    let mut ctx = MetalContext::from_parts(device.clone(), queue, StartupReport::default());
    let spec = LibrarySpec {
        label: "bench_queue_chase",
        sources: &[("chase", SRC)],
        kernels: &["bench_queue_chase", "bench_queue_w", "bench_queue_r"],
    };
    ctx.add_libraries(&[spec]).unwrap();
    ctx
}

fn encode(ctx: &MetalContext, b: &CommandBatch, next: &GpuBuffer<u32>, out: &GpuBuffer<u32>, p: [u32; 4]) {
    encode_k(ctx, b, "bench_queue_chase", next, out, p, None);
}

fn encode_k(
    ctx: &MetalContext,
    b: &CommandBatch,
    kernel: &str,
    next: &GpuBuffer<u32>,
    out: &GpuBuffer<u32>,
    p: [u32; 4],
    w: Option<&GpuBuffer<u32>>,
) {
    b.bind_pipeline(ctx.pipeline(kernel));
    b.set_buffer(0, next);
    b.set_buffer(1, out);
    b.set_bytes(2, &p);
    if let Some(w) = w {
        b.set_buffer(3, w);
    }
    b.dispatch_threads(p[0] as usize, 64);
}

use objc2_metal::MTLDevice;

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).map(|v| v.parse().expect("number")).collect();
    let steps = args.first().copied().unwrap_or(8192).min(32768);
    let threads = args.get(1).copied().unwrap_or(256).min(1 << 16);
    let device = concorde_gpu::device::select_device().unwrap();
    let (c1, c2) = (context(&device), context(&device));
    let words = 1usize << 24;
    let mut next = c1.alloc_buffer::<u32>(words).unwrap();
    let nx = next.as_mut_slice();
    for (i, x) in nx.iter_mut().enumerate() {
        *x = i as u32;
    }
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for i in (1..words).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        nx.swap(i, (s % i as u64) as usize);
    }
    let (o1, o2) = (c1.alloc_buffer::<u32>(1 << 16).unwrap(), c2.alloc_buffer::<u32>(1 << 16).unwrap());
    let (p1, p2) = ([threads, steps, (words - 1) as u32, 0], [threads, steps, (words - 1) as u32, 1 << 20]);
    println!("{threads} threads x {steps} steps per dispatch; wall ms (median of 7)");
    let mut rows: Vec<(&str, Vec<f64>)> = vec![("one buffer", vec![]), ("one queue", vec![]), ("two queues", vec![])];
    for _ in 0..7 {
        // Warm the clocks a little and touch the table.
        let b = c1.begin_batch().unwrap();
        encode(&c1, &b, &next, &o1, p1);
        b.commit_and_wait().unwrap();

        let t = Instant::now();
        let b = c1.begin_batch().unwrap();
        encode(&c1, &b, &next, &o1, p1);
        encode(&c1, &b, &next, &o2, p2);
        b.commit_and_wait().unwrap();
        rows[0].1.push(t.elapsed().as_secs_f64() * 1e3);

        let t = Instant::now();
        let (a, b) = (c1.begin_batch().unwrap(), c1.begin_batch().unwrap());
        encode(&c1, &a, &next, &o1, p1);
        encode(&c1, &b, &next, &o2, p2);
        let (a, b) = (a.commit(), b.commit());
        a.wait().unwrap();
        b.wait().unwrap();
        rows[1].1.push(t.elapsed().as_secs_f64() * 1e3);

        let t = Instant::now();
        let (a, b) = (c1.begin_batch().unwrap(), c2.begin_batch().unwrap());
        encode(&c1, &a, &next, &o1, p1);
        encode(&c2, &b, &next, &o2, p2);
        let (a, b) = (a.commit(), b.commit());
        a.wait().unwrap();
        b.wait().unwrap();
        rows[2].1.push(t.elapsed().as_secs_f64() * 1e3);
    }
    for (name, mut v) in rows {
        v.sort_by(f64::total_cmp);
        println!("{name:>12}: {:>7.2} ms", v[v.len() / 2]);
    }
    // Two command buffers on one queue sharing a word `w`: read/read, write then read, read then write, write/write.
    let w = c1.alloc_zeroed::<u32>(4).unwrap();
    let kinds = [("r", "bench_queue_r"), ("w", "bench_queue_w")];
    for (a_k, b_k) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let mut v = vec![];
        for _ in 0..7 {
            let t = Instant::now();
            let (a, b) = (c1.begin_batch().unwrap(), c1.begin_batch().unwrap());
            encode_k(&c1, &a, kinds[a_k].1, &next, &o1, p1, Some(&w));
            encode_k(&c1, &b, kinds[b_k].1, &next, &o2, p2, Some(&w));
            let (a, b) = (a.commit(), b.commit());
            a.wait().unwrap();
            b.wait().unwrap();
            v.push(t.elapsed().as_secs_f64() * 1e3);
        }
        v.sort_by(f64::total_cmp);
        println!("  one queue, shared word {} then {}: {:>7.2} ms", kinds[a_k].0, kinds[b_k].0, v[v.len() / 2]);
    }
    let _ = device.name();
}
