//! One-thread latency probe: dependent ALU chain and dependent loads at several working-set sizes.
use concorde_gpu::MetalContext;
use std::time::Instant;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void alu_chain(device uint* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    uint x = tid + 1;
    for (uint i = 0; i < n; i++) { x = x * 1664525u + 1013904223u; }
    out[tid] = x;
}
kernel void load_chain(device const uint* buf [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    uint p = tid;
    for (uint i = 0; i < n; i++) { p = buf[p]; }
    out[tid] = p;
}
"#;

fn main() {
    let mut ctx = MetalContext::empty().unwrap();
    ctx.add_library("probe", &[("p", SRC)], &["alu_chain", "load_chain"]).unwrap();
    let out = ctx.alloc_zeroed::<u32>(4096).unwrap();
    for (threads, n) in [
        (1usize, 200_000u32),
        (1, 2_000_000),
        (1, 20_000_000),
        (1, 200_000),
        (32, 2_000_000),
        (1024, 2_000_000),
        (1, 200_000),
    ] {
        let b = ctx.begin_batch().unwrap();
        b.bind_pipeline(ctx.pipeline("alu_chain"));
        b.set_buffer(0, &out);
        b.set_bytes(1, &n);
        b.dispatch_threads(threads, 32);
        let ms = b.commit_and_wait().unwrap();
        println!("alu chain, {threads:5} threads: {:.2} ns per dependent mul-add", ms * 1e6 / n as f64);
    }
    for (name, words) in [
        ("4 KB", 1024usize),
        ("64 KB", 16 * 1024),
        ("1 MB", 256 * 1024),
        ("16 MB", 4 * 1024 * 1024),
        ("128 MB", 32 * 1024 * 1024),
    ] {
        // pointer chase through a pseudo-random permutation cycle
        let mut perm: Vec<u32> = (0..words as u32).collect();
        let mut s = 12345u64;
        for i in (1..words).rev() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            perm.swap(i, (s >> 33) as usize % (i + 1));
        }
        let mut next = vec![0u32; words];
        for i in 0..words {
            next[perm[i] as usize] = perm[(i + 1) % words];
        }
        let buf = ctx.upload_slice(&next).unwrap();
        let n = 20_000u32;
        let t = Instant::now();
        let b = ctx.begin_batch().unwrap();
        b.bind_pipeline(ctx.pipeline("load_chain"));
        b.set_buffer(0, &buf);
        b.set_buffer(1, &out);
        b.set_bytes(2, &n);
        b.dispatch_threads(1, 1);
        let ms = b.commit_and_wait().unwrap();
        let _ = t;
        println!("dependent random loads over {name:>6}: {:.1} ns per load", ms * 1e6 / n as f64);
    }
}
