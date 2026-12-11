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
                                shared.lock().unwrap().push(item);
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
                    shared.lock().unwrap().extend(keep);
                });
            }
        });
    }
    for (v, tag) in shared.into_inner().unwrap() {
        check(&v, tag);
    }
}
