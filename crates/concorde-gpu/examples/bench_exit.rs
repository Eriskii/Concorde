//! What process teardown costs per kind of memory, timed from outside: Metal buffers made resident for the GPU (wired
//! and mapped by the driver, as the front's tables are), Metal buffers only the CPU touches, and plain anonymous
//! mappings. The process prints the `CLOCK_UPTIME_RAW` time right before it returns from `main`
//! (`[stamp] exit <ns>`); a parent reading the same clock after `wait4` has the teardown (docs/SPEED.md, "Exit").
//!
//! `cargo run --release -p concorde-gpu --example bench_exit -- WIRED_MB CPU_METAL_MB ANON_MB [BUFFERS] [MAPPINGS]
//! [RESERVED_MB] [RESERVATIONS]`: the wired and CPU-only Metal memory each in `BUFFERS` buffers (default 16), the
//! anonymous memory in `MAPPINGS` mappings (default 16), every page touched by the CPU; `RESERVED_MB` of address space
//! mapped in `RESERVATIONS` mappings (default 16) and never touched. The only kernel run is the copy of one element per buffer
//! that the front uses to make buffers resident (`ops_copy_u32`, n = 1).

use concorde_gpu::{GpuBuffer, MetalContext, ops};
use std::time::Instant;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn uptime_ns() -> u64 {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    // SAFETY: reads a clock (8 = CLOCK_UPTIME_RAW).
    unsafe { clock_gettime_nsec_np(8) }
}

/// One write per 16 KiB page.
fn touch(p: *mut u8, len: usize) {
    for off in (0..len).step_by(16 << 10) {
        // SAFETY: inside the caller's allocation.
        unsafe { std::ptr::write_volatile(p.add(off), 1) };
    }
}

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|v| v.parse().expect("a number")).collect();
    let mb = |i: usize| a.get(i).copied().unwrap_or(0) << 20;
    let (wired, cpu, anon) = (mb(0), mb(1), mb(2));
    let bufs = a.get(3).copied().unwrap_or(16).max(1);
    let maps = a.get(4).copied().unwrap_or(16).max(1);
    let mut ctx = MetalContext::empty().unwrap();
    concorde_gpu::register_all(&mut ctx).unwrap();
    let t = Instant::now();
    let mut keep: Vec<GpuBuffer<u32>> = vec![];
    if wired > 0 {
        let b = ctx.begin_batch().unwrap();
        for _ in 0..bufs {
            let mut g = ctx.alloc_buffer::<u32>(wired / bufs / 4).unwrap();
            touch(g.as_mut_slice().as_mut_ptr().cast(), wired / bufs);
            ops::encode_copy_u32(&ctx, &b, &g, &g, 1usize).unwrap();
            keep.push(g);
        }
        b.commit().wait().unwrap();
    }
    let t_wired = ms(t);
    let t = Instant::now();
    for _ in 0..if cpu > 0 { bufs } else { 0 } {
        let mut g = ctx.alloc_buffer::<u32>(cpu / bufs / 4).unwrap();
        touch(g.as_mut_slice().as_mut_ptr().cast(), cpu / bufs);
        keep.push(g);
    }
    let t_cpu = ms(t);
    let t = Instant::now();
    for _ in 0..if anon > 0 { maps } else { 0 } {
        let len = (anon / maps).next_multiple_of(16 << 10);
        // SAFETY: a fresh anonymous mapping.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(p, libc::MAP_FAILED);
        touch(p.cast(), len);
    }
    // Address space reserved and left untouched: `RESERVED_MB` in `RESERVATIONS` mappings (the loader's and the
    // allocator's reservations, thread stacks).
    let (res, nres) = (mb(5), a.get(6).copied().unwrap_or(16).max(1));
    for _ in 0..if res > 0 { nres } else { 0 } {
        let len = (res / nres).next_multiple_of(16 << 10);
        // SAFETY: a fresh anonymous mapping, never touched.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(p, libc::MAP_FAILED);
    }
    let t_anon = ms(t);
    eprintln!("wired {t_wired:.1} ms, cpu-only metal {t_cpu:.1} ms, anon {t_anon:.1} ms");
    std::mem::forget(keep);
    std::mem::forget(ctx);
    eprintln!("[stamp] exit {}", uptime_ns());
}
