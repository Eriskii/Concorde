//! The machine's primitive CPU costs, for the floor analysis (docs/FLOOR.md): memory bandwidth (read, write, copy) on
//! 1 to 18 threads, the latency of a dependent random load, first-touch page faults (one thread, many threads on one
//! mapping, many threads on a mapping each) and their unmapping, atomics (uncontended, contended, a cache line passed
//! between two cores) and the wake of one parked thread. Threads are started and lined up at a barrier before the clock
//! starts, at `UserInitiated` as the driver's pools are after the boot, so wake-ups are not in the bandwidth numbers
//! (`examples/wake.rs` measures the pool's broadcast).
//!
//! `cargo run --release -p concorde-cpu --example machine [-- SECTION..]` with sections `bw`, `lat`, `fault`, `atomic`,
//! `wake` (default all). Every row is the median of several repetitions; the machine is shared, so say what the load
//! was when quoting them.

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use concorde_cpu::Qos;

const PAGE: usize = 16 << 10;

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Anonymous memory, mapped fresh (untouched: every page faults on first touch).
struct Map {
    p: *mut u8,
    len: usize,
}
unsafe impl Send for Map {}
unsafe impl Sync for Map {}

impl Map {
    fn new(len: usize) -> Map {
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
        assert!(p != libc::MAP_FAILED, "mmap of {len} bytes failed");
        Map { p: p as *mut u8, len }
    }
    fn touched(len: usize) -> Map {
        let m = Map::new(len);
        unsafe { std::ptr::write_bytes(m.p, 1, len) };
        m
    }
    fn u64s(&mut self) -> &mut [u64] {
        unsafe { std::slice::from_raw_parts_mut(self.p as *mut u64, self.len / 8) }
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.p as *mut _, self.len) };
    }
}

/// Runs `f(thread, threads)` on `t` threads lined up at a barrier; returns the wall time from the first thread's start
/// after the barrier to the last thread's end, in ms (each thread reads the clock itself: the spawning thread may be
/// descheduled after the barrier opens).
fn on_threads(t: usize, f: &(dyn Fn(usize, usize) + Sync)) -> f64 {
    let start = Barrier::new(t);
    let starts: Vec<AtomicU64> = (0..t).map(|_| AtomicU64::new(0)).collect();
    let ends: Vec<AtomicU64> = (0..t).map(|_| AtomicU64::new(0)).collect();
    std::thread::scope(|s| {
        for i in 0..t {
            let (start, starts, ends) = (&start, &starts, &ends);
            s.spawn(move || {
                Qos::UserInitiated.set_current();
                start.wait();
                starts[i].store(concorde_cpu::trace::uptime_ns(), Ordering::Relaxed);
                f(i, t);
                ends[i].store(concorde_cpu::trace::uptime_ns(), Ordering::Relaxed);
            });
        }
    });
    let t0 = starts.iter().map(|e| e.load(Ordering::Relaxed)).min().unwrap();
    let end = ends.iter().map(|e| e.load(Ordering::Relaxed)).max().unwrap();
    (end.saturating_sub(t0)) as f64 / 1e6
}

fn part(len: usize, i: usize, t: usize) -> std::ops::Range<usize> {
    let per = len.div_ceil(t);
    (i * per).min(len)..((i + 1) * per).min(len)
}

fn sum(v: &[u64]) -> u64 {
    let mut a = [0u64; 8];
    for c in v.as_chunks::<8>().0 {
        for k in 0..8 {
            a[k] = a[k].wrapping_add(c[k]);
        }
    }
    a.iter().fold(0, |x, y| x.wrapping_add(*y))
}

fn bandwidth() {
    const GB: usize = 1 << 30;
    let mut src = Map::touched(GB);
    let mut dst = Map::touched(GB);
    let (s, d) = (src.u64s(), dst.u64s());
    let sp = s.as_ptr() as usize;
    let dp = d.as_mut_ptr() as usize;
    let n = s.len();
    println!("memory bandwidth, 1 GiB buffers already touched (GB/s = 1e9 bytes; copy counts read + write)");
    println!("  {:>7} {:>10} {:>10} {:>10} {:>10}", "threads", "read", "write", "write 0", "copy");
    for t in [1usize, 2, 4, 6, 8, 12, 16, 18] {
        let reps = 5;
        let mut r = vec![];
        let mut w = vec![];
        let mut z = vec![];
        let mut c = vec![];
        for _ in 0..reps {
            r.push(on_threads(t, &|i, t| {
                let v = unsafe { std::slice::from_raw_parts(sp as *const u64, n) };
                black_box(sum(&v[part(n, i, t)]));
            }));
            w.push(on_threads(t, &|i, t| {
                let v = unsafe { std::slice::from_raw_parts_mut(dp as *mut u64, n) };
                v[part(n, i, t)].fill(0x0101_0101_0101_0101);
            }));
            z.push(on_threads(t, &|i, t| {
                let v = unsafe { std::slice::from_raw_parts_mut(dp as *mut u64, n) };
                v[part(n, i, t)].fill(0);
            }));
            c.push(on_threads(t, &|i, t| {
                let a = unsafe { std::slice::from_raw_parts(sp as *const u64, n) };
                let b = unsafe { std::slice::from_raw_parts_mut(dp as *mut u64, n) };
                let p = part(n, i, t);
                b[p.clone()].copy_from_slice(&a[p]);
            }));
        }
        let gbs = |ms: f64, bytes: f64| bytes / ms / 1e6;
        let b = GB as f64;
        println!(
            "  {t:>7} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
            gbs(med(r), b),
            gbs(med(w), b),
            gbs(med(z), b),
            gbs(med(c), 2.0 * b)
        );
    }
}

fn latency() {
    println!("dependent random loads (a single cycle through the buffer), one thread");
    for mb in [1usize, 8, 32, 256, 1024] {
        let n = (mb << 20) / 8;
        let mut m = Map::touched(mb << 20);
        let v = m.u64s();
        // Sattolo's shuffle: one cycle through all slots.
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for (i, x) in v.iter_mut().enumerate() {
            *x = i as u64;
        }
        for i in (1..n).rev() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let j = (x % i as u64) as usize;
            v.swap(i, j);
        }
        let steps = 4_000_000usize.min(n * 4).max(1_000_000);
        let mut ns = vec![];
        for _ in 0..3 {
            let t = Instant::now();
            let mut p = 0usize;
            for _ in 0..steps {
                p = v[p] as usize;
            }
            black_box(p);
            ns.push(t.elapsed().as_secs_f64() * 1e9 / steps as f64);
        }
        println!("  {mb:>5} MiB: {:>6.1} ns per load", med(ns));
    }
}

fn faults() {
    const LEN: usize = 512 << 20;
    let pages = LEN / PAGE;
    println!(
        "first-touch page faults ({} KiB pages, one byte written per page), {} MiB per run",
        PAGE >> 10,
        LEN >> 20
    );
    println!("  {:<34} {:>9} {:>11} {:>11} {:>12}", "layout", "threads", "us/page", "GB/s", "munmap us/pg");
    for (label, t, own) in [
        ("one mapping", 1usize, false),
        ("one mapping, shared", 4, false),
        ("one mapping, shared", 8, false),
        ("one mapping, shared", 16, false),
        ("a mapping per thread", 4, true),
        ("a mapping per thread", 8, true),
        ("a mapping per thread", 16, true),
        ("1 MiB mappings, dealt round robin", 16, true),
    ] {
        let mut us = vec![];
        let mut un = vec![];
        for _ in 0..5 {
            let maps: Vec<Map> = if !own {
                vec![Map::new(LEN)]
            } else if label.starts_with("1 MiB") {
                (0..LEN >> 20).map(|_| Map::new(1 << 20)).collect()
            } else {
                (0..t).map(|_| Map::new(LEN / t)).collect()
            };
            let ptrs: Vec<(usize, usize)> = maps.iter().map(|m| (m.p as usize, m.len)).collect();
            let ms = on_threads(t, &|i, t| {
                if ptrs.len() == 1 {
                    let (p, len) = ptrs[0];
                    // Interleaved runs of 64 pages, as threads writing one column do.
                    let run = 64 * PAGE;
                    let mut off = i * run;
                    while off < len {
                        for q in (off..(off + run).min(len)).step_by(PAGE) {
                            unsafe { *((p + q) as *mut u8) = 1 };
                        }
                        off += t * run;
                    }
                } else {
                    for (k, &(p, len)) in ptrs.iter().enumerate() {
                        if k % t != i {
                            continue;
                        }
                        for q in (0..len).step_by(PAGE) {
                            unsafe { *((p + q) as *mut u8) = 1 };
                        }
                    }
                }
            });
            us.push(ms * 1e3 / pages as f64);
            let t0 = Instant::now();
            drop(maps);
            un.push(t0.elapsed().as_secs_f64() * 1e6 / pages as f64);
        }
        let u = med(us);
        println!("  {label:<34} {t:>9} {u:>11.2} {:>11.2} {:>12.3}", PAGE as f64 / (u * 1e-6) / 1e9, med(un));
    }
    // A page written whole on first touch (the zero fill plus the writes) against a page already faulted.
    let m = Map::new(LEN);
    let t0 = Instant::now();
    unsafe { std::ptr::write_bytes(m.p, 1, LEN) };
    let first = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    unsafe { std::ptr::write_bytes(m.p, 2, LEN) };
    let again = t0.elapsed().as_secs_f64();
    println!(
        "  whole pages written, one thread: first touch {:.2} us/page ({:.1} GB/s), again {:.2} us/page ({:.1} GB/s)",
        first * 1e6 / pages as f64,
        LEN as f64 / first / 1e9,
        again * 1e6 / pages as f64,
        LEN as f64 / again / 1e9
    );
}

#[repr(align(128))]
struct Line(AtomicU64);

fn atomics() {
    println!("atomics (ns per operation per thread; 128-byte lines)");
    let ops = 2_000_000u64;
    let own: Vec<Line> = (0..18).map(|_| Line(AtomicU64::new(0))).collect();
    let one = Line(AtomicU64::new(0));
    println!("  {:>7} {:>16} {:>18} {:>18}", "threads", "own line add", "one line add", "one line CAS loop");
    for t in [1usize, 2, 4, 8, 12, 16, 18] {
        let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
        for _ in 0..3 {
            a.push(on_threads(t, &|i, _| {
                for _ in 0..ops {
                    own[i].0.fetch_add(1, Ordering::AcqRel);
                }
            }));
            b.push(on_threads(t, &|_, _| {
                for _ in 0..ops / 4 {
                    one.0.fetch_add(1, Ordering::AcqRel);
                }
            }));
            c.push(on_threads(t, &|_, _| {
                for _ in 0..ops / 8 {
                    let mut v = one.0.load(Ordering::Relaxed);
                    while let Err(w) = one.0.compare_exchange_weak(v, v + 1, Ordering::AcqRel, Ordering::Relaxed) {
                        v = w;
                    }
                }
            }));
        }
        println!(
            "  {t:>7} {:>16.2} {:>18.2} {:>18.2}",
            med(a) * 1e6 / ops as f64,
            med(b) * 1e6 / (ops / 4) as f64,
            med(c) * 1e6 / (ops / 8) as f64
        );
    }
    // A line passed back and forth: thread A writes 2k+1 and waits for 2k+2, thread B the other way round.
    let rounds = 200_000u64;
    let mut rt = vec![];
    for _ in 0..5 {
        let flag = Line(AtomicU64::new(0));
        let ms = on_threads(2, &|i, _| {
            for k in 0..rounds {
                let (wait, put) = if i == 0 { (2 * k, 2 * k + 1) } else { (2 * k + 1, 2 * k + 2) };
                while flag.0.load(Ordering::Acquire) != wait {
                    std::hint::spin_loop();
                }
                flag.0.store(put, Ordering::Release);
            }
        });
        rt.push(ms * 1e6 / rounds as f64);
    }
    println!("  a cache line between two spinning threads: {:.0} ns per round trip", med(rt));
}

fn wake() {
    println!("waking one parked thread (park / unpark round trips between two threads)");
    let rounds = 2000;
    let go = Arc::new(AtomicU64::new(0));
    let back = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let main = std::thread::current();
    let (g, b, s) = (go.clone(), back.clone(), stop.clone());
    let h = std::thread::spawn(move || {
        Qos::UserInitiated.set_current();
        let mut seen = 0;
        loop {
            while g.load(Ordering::Acquire) == seen {
                if s.load(Ordering::Acquire) {
                    return;
                }
                std::thread::park();
            }
            seen = g.load(Ordering::Acquire);
            b.store(seen, Ordering::Release);
            main.unpark();
        }
    });
    Qos::UserInitiated.set_current();
    let mut lat = vec![];
    let mut rt = vec![];
    for k in 1..=rounds {
        // Let the other thread park.
        std::thread::sleep(Duration::from_micros(300));
        let t0 = concorde_cpu::trace::uptime_ns();
        go.store(k, Ordering::Release);
        h.thread().unpark();
        while back.load(Ordering::Acquire) != k {
            std::thread::park_timeout(Duration::from_millis(5));
        }
        rt.push((concorde_cpu::trace::uptime_ns() - t0) as f64 / 1e3);
        lat.push(rt.last().copied().unwrap() / 2.0);
    }
    stop.store(true, Ordering::Release);
    h.thread().unpark();
    h.join().unwrap();
    let p90 = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() * 9 / 10]
    };
    println!(
        "  round trip (unpark, the other wakes, unparks back, this one wakes): median {:.1} us, p90 {:.1} us",
        med(rt.clone()),
        p90(rt)
    );
    println!("  so one wake about {:.1} us", med(lat));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let all = args.is_empty();
    let on = |s: &str| all || args.iter().any(|a| a == s);
    Qos::UserInitiated.set_current();
    if on("bw") {
        bandwidth();
    }
    if on("lat") {
        latency();
    }
    if on("fault") {
        faults();
    }
    if on("atomic") {
        atomics();
    }
    if on("wake") {
        wake();
    }
}
