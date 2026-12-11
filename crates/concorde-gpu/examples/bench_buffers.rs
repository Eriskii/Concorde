//! What a big CPU-only buffer costs as a Metal buffer against plain anonymous memory: allocation, first touch, and
//! (timed from outside) process teardown. Lowering's shard modules are 48 Metal buffers of about 46 MB on average
//! (`merge::fork`), used by the CPU only. No command buffer is ever committed.
//!
//! `cargo run --release -p concorde-gpu --example bench_buffers -- metal|anon BUFFERS MB_EACH MB_TOUCHED_EACH`

use std::time::Instant;

use concorde_gpu::MetalContext;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let kind = a.get(1).map_or("metal", String::as_str).to_string();
    let n: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(48);
    let each = a.get(3).and_then(|v| v.parse::<usize>().ok()).unwrap_or(46) << 20;
    let touch = a.get(4).and_then(|v| v.parse::<usize>().ok()).unwrap_or(16) << 20;
    let page = 16 << 10;
    let ctx = (kind == "metal").then(|| MetalContext::empty().unwrap());
    let t = Instant::now();
    let mut keep_metal = vec![];
    let mut ptrs: Vec<*mut u8> = vec![];
    for _ in 0..n {
        if let Some(ctx) = &ctx {
            let mut b = ctx.alloc_buffer::<u8>(each).unwrap();
            ptrs.push(b.as_mut_slice().as_mut_ptr());
            keep_metal.push(b);
        } else {
            // SAFETY: a fresh anonymous mapping.
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    each,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            assert_ne!(p, libc::MAP_FAILED);
            ptrs.push(p.cast());
        }
    }
    let alloc = ms(t);
    let t = Instant::now();
    for &p in &ptrs {
        let mut off = 0;
        while off < touch.min(each) {
            // SAFETY: inside the buffer.
            unsafe { std::ptr::write_volatile(p.add(off), 1) };
            off += page;
        }
    }
    let touched = ms(t);
    println!(
        "{kind}: {n} x {} MB, {} MB touched each: alloc {alloc:.2} ms, touch {touched:.2} ms",
        each >> 20,
        touch >> 20
    );
    std::mem::forget(keep_metal);
}
