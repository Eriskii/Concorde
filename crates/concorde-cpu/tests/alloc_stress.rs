//! The process allocator (`concorde_cpu::mem::Counting`) under threads: random allocations of every size range
//! (small, system, large), grown and shrunk, freed by other threads and after their threads ended, each filled with a
//! pattern that is checked before it is freed.

#[global_allocator]
static ALLOC: concorde_cpu::mem::Counting = concorde_cpu::mem::Counting;

use std::sync::Mutex;

fn rng(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn size(x: &mut u64) -> usize {
    match rng(x) % 100 {
        0..=79 => (rng(x) % 512) as usize + 1,
        80..=94 => (rng(x) % (32 << 10)) as usize + 1,
        95..=97 => (rng(x) % (200 << 10)) as usize + (32 << 10),
        _ => (rng(x) % (2 << 20)) as usize + (256 << 10),
    }
}

fn fill(v: &mut [u8], tag: u8) {
    let n = v.len();
    v.iter_mut().enumerate().for_each(|(i, b)| *b = tag ^ (i as u8) ^ (n as u8));
}

fn check(v: &[u8], tag: u8) {
    let n = v.len();
    for (i, &b) in v.iter().enumerate() {
        assert_eq!(b, tag ^ (i as u8) ^ (n as u8), "corrupted at {i} of {n}");
    }
}

/// Blocks handed between threads at most at once (about 0.5 GB at the mean block size).
const SHARED_MAX: usize = 20_000;

#[test]
fn threads_allocate_grow_and_free_each_others_blocks() {
    let shared: Mutex<Vec<(Vec<u8>, u8)>> = Mutex::new(Vec::new());
    let rounds: u64 = std::env::var("XR").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
    let threads: u64 = std::env::var("XT").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    for round in 0..rounds {
        std::thread::scope(|s| {
            for t in 0..threads {
                let shared = &shared;
                s.spawn(move || {
                    let mut x = (round * 8 + t + 1) * 0x9E37_79B9;
                    let mut mine: Vec<(Vec<u8>, u8)> = Vec::new();
                    for i in 0..20_000u64 {
                        let tag = (i ^ t) as u8;
                        match rng(&mut x) % 10 {
                            0..=4 => {
                                let mut v = vec![0u8; size(&mut x)];
                                fill(&mut v, tag);
                                mine.push((v, tag));
                            }
                            5 | 6 if !mine.is_empty() => {
                                let k = (rng(&mut x) as usize) % mine.len();
                                let (mut v, tag) = mine.swap_remove(k);
                                check(&v, tag);
                                let n = size(&mut x);
                                v.resize(n, 0);
                                fill(&mut v, tag);
                                if rng(&mut x).is_multiple_of(2) {
                                    v.shrink_to_fit();
                                }
                                mine.push((v, tag));
                            }
                            7 if !mine.is_empty() => {
                                let k = (rng(&mut x) as usize) % mine.len();
                                let item = mine.swap_remove(k);
                                let mut sh = shared.lock().unwrap();
                                sh.push(item);
                                // Bounded, so that more rounds and threads (XR, XT) do not mean unbounded memory:
                                // the oldest blocks are checked and freed here, by whichever thread comes by.
                                if sh.len() > SHARED_MAX {
                                    let (v, tag) = sh.swap_remove(0);
                                    check(&v, tag);
                                }
                            }
                            8 => {
                                let item = shared.lock().unwrap().pop();
                                if let Some((v, tag)) = item {
                                    check(&v, tag);
                                }
                            }
                            _ if !mine.is_empty() => {
                                let k = (rng(&mut x) as usize) % mine.len();
                                let (v, tag) = mine.swap_remove(k);
                                check(&v, tag);
                            }
                            _ => {}
                        }
                    }
                    for (v, tag) in &mine {
                        check(v, *tag);
                    }
                    // Half of what is left outlives this thread.
                    let keep = mine.split_off(mine.len() / 2);
                    let mut sh = shared.lock().unwrap();
                    sh.extend(keep);
                    while sh.len() > SHARED_MAX {
                        let (v, tag) = sh.swap_remove(0);
                        check(&v, tag);
                    }
                });
            }
        });
    }
    for (v, tag) in shared.into_inner().unwrap() {
        check(&v, tag);
    }
}

/// `alloc_zeroed` gives zeroed memory in every size class and range, also when the block it reuses was dirtied (by
/// another thread, or by a thread that ended), and after a large block was shrunk and regrown in place.
#[test]
fn zeroed_blocks_read_zero_after_reuse() {
    use std::alloc::{GlobalAlloc, Layout};
    let mut sizes: Vec<usize> = (1..=64).map(|k| k * 16 - 3).collect();
    sizes.extend([1000, 1024, 4000, 20 << 10, 32 << 10, (32 << 10) + 1, 100 << 10, 256 << 10, 1 << 20, 5 << 20]);
    for round in 0..4 {
        let dirty = |sizes: &[usize]| {
            for &s in sizes {
                let l = Layout::from_size_align(s, 8).unwrap();
                // SAFETY: plain allocator calls.
                unsafe {
                    let p = ALLOC.alloc(l);
                    std::ptr::write_bytes(p, 0xEE, s);
                    ALLOC.dealloc(p, l);
                }
            }
        };
        // Dirty blocks on this thread, then on a thread that ends (its lists go to the depot), then check from both.
        dirty(&sizes);
        std::thread::scope(|s| {
            s.spawn(|| dirty(&sizes));
        });
        let check = |sizes: &[usize]| {
            for &s in sizes {
                let l = Layout::from_size_align(s, 8).unwrap();
                // SAFETY: plain allocator calls.
                unsafe {
                    let p = ALLOC.alloc_zeroed(l);
                    assert!(std::slice::from_raw_parts(p, s).iter().all(|&b| b == 0), "round {round}: size {s}");
                    std::ptr::write_bytes(p, 0xDD, s);
                    ALLOC.dealloc(p, l);
                }
            }
        };
        check(&sizes);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| check(&sizes));
            }
        });
    }
    // A large block dirtied, shrunk and regrown in place, freed, then reused by `alloc_zeroed`.
    let mut v = vec![0u8; 1 << 20];
    v.fill(7);
    v.truncate(300 << 10);
    v.shrink_to_fit();
    v.reserve_exact(1 << 20);
    v.resize(1 << 20, 7);
    drop(v);
    let w = vec![0u8; 1 << 20];
    assert!(w.iter().all(|&b| b == 0));
}

/// Alignments above 16 for every size range, kept through growth and shrinking.
#[test]
fn large_alignments() {
    use std::alloc::{GlobalAlloc, Layout};
    for align in [32usize, 64, 128, 4096, 16384, 65536] {
        for size in [8usize, 100, 5000, 40 << 10, 300 << 10, 3 << 20] {
            let l = Layout::from_size_align(size, align).unwrap();
            // SAFETY: plain allocator calls; every pointer is checked before use.
            unsafe {
                let p = ALLOC.alloc(l);
                assert!(!p.is_null() && (p as usize).is_multiple_of(align), "{size} aligned {align}: {p:p}");
                fill(std::slice::from_raw_parts_mut(p, size), 3);
                let q = ALLOC.realloc(p, l, size * 3);
                assert!((q as usize).is_multiple_of(align), "grown {size} aligned {align}");
                check(std::slice::from_raw_parts(q, size), 3);
                let l3 = Layout::from_size_align(size * 3, align).unwrap();
                let r = ALLOC.realloc(q, l3, size / 2 + 1);
                assert!((r as usize).is_multiple_of(align), "shrunk {size} aligned {align}");
                let lr = Layout::from_size_align(size / 2 + 1, align).unwrap();
                ALLOC.dealloc(r, lr);
            }
        }
    }
}

/// Many short-lived threads, each handing its blocks to others and its free lists to the depot when it ends (often
/// after `thread::scope` returned: scoped threads run their thread-local destructors after the scope is done), while
/// long-lived threads keep allocating from the depot.
#[test]
fn short_lived_threads_and_the_depot() {
    let shared: Mutex<Vec<(Vec<u8>, u8)>> = Mutex::new(Vec::new());
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|outer| {
        for t in 0..3u64 {
            let (shared, stop) = (&shared, &stop);
            outer.spawn(move || {
                let mut x = 0x5555 + t;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let n = (rng(&mut x) % 600) as usize + 1;
                    let tag = rng(&mut x) as u8;
                    let mut v = vec![0u8; n];
                    assert!(v.iter().all(|&b| b == 0));
                    fill(&mut v, tag);
                    let item = shared.lock().unwrap().pop();
                    if let Some((w, wt)) = item {
                        check(&w, wt);
                    }
                    shared.lock().unwrap().push((v, tag));
                }
            });
        }
        for round in 0..200u64 {
            std::thread::scope(|s| {
                for t in 0..6u64 {
                    let shared = &shared;
                    s.spawn(move || {
                        let mut x = (round * 6 + t + 1) * 0x2545_F491;
                        let mut mine = Vec::new();
                        for _ in 0..300 {
                            let n = (rng(&mut x) % 2000) as usize + 1;
                            let tag = rng(&mut x) as u8;
                            let mut v = vec![0u8; n];
                            fill(&mut v, tag);
                            mine.push((v, tag));
                            if rng(&mut x).is_multiple_of(3) {
                                let k = (rng(&mut x) as usize) % mine.len();
                                let (v, tag) = mine.swap_remove(k);
                                check(&v, tag);
                            }
                        }
                        shared.lock().unwrap().extend(mine.drain(..mine.len() / 2));
                        for (v, tag) in &mine {
                            check(v, *tag);
                        }
                    });
                }
            });
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    for (v, tag) in shared.into_inner().unwrap() {
        check(&v, tag);
    }
}
