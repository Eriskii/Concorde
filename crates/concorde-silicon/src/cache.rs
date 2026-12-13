//! The CPU's memory hierarchy over working-set size: dependent-load latency (a random cyclic chase over 128-byte
//! lines) and streaming read bandwidth (threads each summing their share of the set, over and over), so the L1, the
//! cluster's L2, the system level cache and DRAM show as plateaus.

use std::time::Instant;

/// A buffer of `bytes` (whole 128-byte lines) whose lines form one random cycle: line `i`'s first word holds the
/// offset (in words) of the next line. Deterministic (a fixed xorshift seed).
pub fn chase_ring(bytes: usize) -> Vec<u64> {
    let lines = (bytes / 128).max(2);
    let mut order: Vec<usize> = (0..lines).collect();
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    // Sattolo: a single cycle through every line.
    for i in (1..lines).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let j = (x % i as u64) as usize;
        order.swap(i, j);
    }
    let mut v = vec![0u64; lines * 16];
    for k in 0..lines {
        v[order[k] * 16] = (order[(k + 1) % lines] * 16) as u64;
    }
    v
}

/// Like `chase_ring`, but the cycle visits every line of a 16 KiB page (in random order) before it moves to the next
/// page (pages in random order): one TLB miss per 128 loads, so the curve shows the caches' latency without the
/// page walks a random chase over a large set adds.
pub fn chase_ring_paged(bytes: usize) -> Vec<u64> {
    let pages = (bytes / 16384).max(1);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |m: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % m as u64) as usize
    };
    let mut page_order: Vec<usize> = (0..pages).collect();
    for i in (1..pages).rev() {
        let j = next(i + 1);
        page_order.swap(i, j);
    }
    let mut seq = Vec::with_capacity(pages * 128);
    for &pg in &page_order {
        let mut lines: Vec<usize> = (0..128).collect();
        for i in (1..128).rev() {
            let j = next(i + 1);
            lines.swap(i, j);
        }
        seq.extend(lines.iter().map(|l| pg * 128 + l));
    }
    let mut v = vec![0u64; pages * 128 * 16];
    for k in 0..seq.len() {
        v[seq[k] * 16] = (seq[(k + 1) % seq.len()] * 16) as u64;
    }
    v
}

/// Ns per dependent load of `steps` steps around `ring` (minimum of `repeats`).
pub fn chase(ring: &[u64], steps: usize, repeats: usize) -> f64 {
    let mut best = f64::INFINITY;
    let mut p = 0usize;
    for _ in 0..repeats {
        let t = Instant::now();
        for _ in 0..steps {
            // SAFETY: every stored offset is a line start inside `ring`.
            p = unsafe { *ring.get_unchecked(p) } as usize;
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e9 / steps as f64);
    }
    std::hint::black_box(p);
    best
}

/// Sums `v` with four accumulators (the compiler vectorizes it into 128-bit loads).
#[inline(never)]
pub fn sum(v: &[u64]) -> u64 {
    let mut a = [0u64; 4];
    for c in v.as_chunks::<4>().0 {
        for k in 0..4 {
            a[k] = a[k].wrapping_add(c[k]);
        }
    }
    a[0] ^ a[1] ^ a[2] ^ a[3]
}

/// Streaming read bandwidth (GB/s, 10^9 bytes) of `threads` threads at `qos`, each summing its own `bytes / threads`
/// over and over until it has read `total` bytes. Every buffer is written first (faulted in, and warm).
pub fn read_bw(bytes: usize, threads: usize, total: usize, qos: concorde_cpu::qos::Qos) -> f64 {
    let per = (bytes / threads / 32 * 32).max(32);
    let bufs: Vec<Vec<u64>> = (0..threads).map(|t| vec![t as u64 + 1; per / 8]).collect();
    let rounds = (total / threads / per).max(1);
    let barrier = std::sync::Barrier::new(threads + 1);
    let t = std::thread::scope(|s| {
        for b in &bufs {
            let barrier = &barrier;
            s.spawn(move || {
                qos.set_current();
                std::hint::black_box(sum(b));
                barrier.wait();
                let mut x = 0;
                for _ in 0..rounds {
                    x ^= sum(std::hint::black_box(b));
                }
                std::hint::black_box(x);
                barrier.wait();
            });
        }
        barrier.wait();
        let t = Instant::now();
        barrier.wait();
        t.elapsed().as_secs_f64()
    });
    (rounds * per * threads) as f64 / t / 1e9
}
