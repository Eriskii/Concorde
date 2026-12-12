//! How long a broadcast takes to start every parked worker of a pool (`concorde_cpu::Pool`): each round sleeps 2 ms
//! (the workers park), then broadcasts a job in which each worker notes the clock as it starts; prints the median and
//! the 90th percentile of the time until the last worker started, of the whole broadcast, and the median start of the
//! k-th thread to start.
//!
//! Measured on the M5 Pro at load 11 (docs/SPEED.md, "The pool's wake-up"): 18 threads, the last worker starts after
//! 59-71 us whether the broadcaster unparks the 17 workers one by one (11 us of `unpark` calls, then the workers
//! start about 3.5 us apart), in a tree (each woken worker unparks two more) or all at once
//! (`os_sync_wake_by_address_all`, which itself takes 43 us): the kernel makes woken threads run one after the other.
//!
//! `cargo run --release -p concorde-cpu --example wake [-- THREADS [ROUNDS]]` (default 18 threads, 300 rounds).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use concorde_cpu::{Pool, PoolConfig, Qos};

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|v| v.parse().expect("a number")).collect();
    let (threads, rounds) = (a.first().copied().unwrap_or(18), a.get(1).copied().unwrap_or(300));
    let pool = Pool::with_config(PoolConfig::new(threads));
    // As in the driver once the device is up.
    pool.set_qos(Qos::UserInitiated);
    let starts: Vec<AtomicU64> = (0..threads).map(|_| AtomicU64::new(0)).collect();
    let (mut last, mut whole) = (vec![], vec![]);
    let mut profile: Vec<Vec<f64>> = vec![vec![]; threads];
    for _ in 0..rounds {
        std::thread::sleep(Duration::from_millis(2));
        let t0 = concorde_cpu::trace::uptime_ns();
        pool.run(&|id| starts[id].store(concorde_cpu::trace::uptime_ns(), Ordering::Relaxed));
        let t1 = concorde_cpu::trace::uptime_ns();
        let m = starts.iter().map(|s| s.load(Ordering::Relaxed)).max().unwrap_or(t0);
        let mut v: Vec<u64> = starts.iter().map(|s| s.load(Ordering::Relaxed) - t0).collect();
        v.sort_unstable();
        for (p, x) in profile.iter_mut().zip(&v) {
            p.push(*x as f64 / 1e3);
        }
        last.push((m - t0) as f64 / 1e3);
        whole.push((t1 - t0) as f64 / 1e3);
    }
    let q = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p) as usize]
    };
    println!(
        "{threads} threads: last worker started after {:.1} us (p90 {:.1}), broadcast {:.1} us (p90 {:.1})",
        q(&mut last, 0.5),
        q(&mut last, 0.9),
        q(&mut whole, 0.5),
        q(&mut whole, 0.9)
    );
    let p: Vec<String> = profile.iter_mut().map(|x| format!("{:.0}", q(x, 0.5))).collect();
    println!("  median start of the k-th thread to start (us): {}", p.join(" "));
}
