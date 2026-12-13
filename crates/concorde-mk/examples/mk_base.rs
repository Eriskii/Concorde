//! Probe 1 (docs/MEGAKERNEL.md): one tiny command buffer, commit to the CPU knowing it is done, by each way of
//! learning it, raw and through concorde-gpu's `CommandBatch`.
//!
//!     CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-mk --example mk_base -- [runs=200] [gap_us=50] [awake=1]
//!
//! The ways are interleaved run by run, so drift and other processes' load hit all of them alike.

use concorde_mk::base::{self, How, Trip};
use concorde_mk::clock::{Stats, now_ns, spin_until};
use concorde_mk::rig::{Rig, refuse_if_tripped};

fn num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    args.iter().find_map(|a| a.strip_prefix(key)?.strip_prefix('=')?.parse().ok()).unwrap_or(default)
}

fn us(ns: f64) -> f64 {
    ns / 1e3
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (runs, gap_us): (usize, u64) = (num(&args, "runs", 200), num(&args, "gap_us", 50));
    let awake = num(&args, "awake", 0) == 1;
    refuse_if_tripped();
    let mut rig = Rig::new().unwrap();
    base::load(&mut rig).unwrap();
    let out = base::out(&rig).unwrap();
    let keep = awake.then(|| base::Awake::start(&mut rig).unwrap());
    // Warm up both paths.
    for i in 0..20 {
        base::raw(&rig, &out, i + 1, How::Wait).unwrap();
        base::batch(&rig, &out, i + 1, How::Wait).unwrap();
    }
    let cases: Vec<(bool, How)> = [false, true].iter().flat_map(|&b| How::ALL.map(|h| (b, h))).collect();
    let mut trips: Vec<Vec<Trip>> = vec![Vec::new(); cases.len()];
    let mut v = 1000u32;
    for _ in 0..runs {
        for (c, &(batch, how)) in cases.iter().enumerate() {
            v += 1;
            let t = if batch { base::batch(&rig, &out, v, how) } else { base::raw(&rig, &out, v, how) };
            trips[c].push(t.unwrap());
            spin_until(now_ns() + gap_us * 1000);
        }
    }
    if let Some(k) = keep {
        println!("a one-thread lease kept the GPU busy on another queue all along ({} leases)", k.finish().unwrap());
    }
    println!(
        "one tiny command buffer (1 threadgroup of 32 threads, one store), {runs} runs per way, {gap_us} us apart;"
    );
    println!("us after the commit (encode: before it), median / p99 (min):");
    println!(
        "{:<10} {:<32} {:>18} {:>18} {:>18} {:>18} {:>18}",
        "path", "how", "CPU knows", "handler ran", "GPU start", "GPU end", "encode"
    );
    let cell = |s: &Stats| format!("{:.1} / {:.1} ({:.1})", s.median(), s.p99(), s.min());
    for (c, &(batch, how)) in cases.iter().enumerate() {
        let mut st: [Stats; 5] = Default::default();
        for t in &trips[c] {
            st[0].push(us(t.known as f64));
            if let Some(h) = t.handler {
                st[1].push(us(h as f64));
            }
            if !batch {
                st[2].push(us(t.gpu_start as f64));
                st[3].push(us(t.gpu_end as f64));
            }
            st[4].push(us(t.encode as f64));
        }
        let opt = |s: &Stats| if s.is_empty() { "-".to_string() } else { cell(s) };
        println!(
            "{:<10} {:<32} {:>18} {:>18} {:>18} {:>18} {:>18}",
            if batch { "batch" } else { "raw" },
            how.name(),
            cell(&st[0]),
            opt(&st[1]),
            opt(&st[2]),
            opt(&st[3]),
            cell(&st[4])
        );
    }
    refuse_if_tripped();
}
