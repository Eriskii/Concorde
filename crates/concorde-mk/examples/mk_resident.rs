//! Probe 5 (docs/MEGAKERNEL.md): how many threadgroups of 256 and 1,024 threads, with 0, 16 and 32 KiB of threadgroup
//! memory, are alive at once, measured with an arrival counter; then what a grid barrier (with fuel) would do at and
//! past that number.
//!
//!     CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-mk --example mk_resident -- [runs=5] [spin=200] [groups=..]

use concorde_mk::clock::Stats;
use concorde_mk::resident::{self, TG_BYTES};
use concorde_mk::rig::{Rig, refuse_if_tripped};

fn num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    args.iter().find_map(|a| a.strip_prefix(key)?.strip_prefix('=')?.parse().ok()).unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (runs, spin, groups): (usize, u32, usize) =
        (num(&args, "runs", 5), num(&args, "spin", 200), num(&args, "groups", 0));
    let barrier = num(&args, "barrier", 1) == 1;
    refuse_if_tripped();
    let mut rig = Rig::new().unwrap();
    resident::load(&mut rig).unwrap();
    println!("groups alive at once (arrival counter), {runs} dispatches each, {spin} spin steps per group:");
    let mut found = Vec::new();
    for threads in [256usize, 1024] {
        for tg in TG_BYTES {
            let max = resident::max_threads(&rig, tg);
            if threads > max {
                println!("  {threads:>4} threads, {:>2} KiB: the pipeline allows at most {max} threads", tg >> 10);
                continue;
            }
            let g = if groups > 0 { groups } else { 400 * 256 / threads };
            let (mut most, mut gpu) = (Stats::default(), Stats::default());
            for _ in 0..runs {
                let r = resident::run(&rig, tg, threads, g, spin, false).unwrap();
                most.push(r.most_alive() as f64);
                gpu.push(r.gpu_ms);
            }
            println!(
                "  {threads:>4} threads, {:>2} KiB ({} B allocated), {g} groups: most alive {} ; GPU ms median {:.2}",
                tg >> 10,
                resident::static_tg_bytes(&rig, tg),
                most.line(0),
                gpu.median()
            );
            found.push((threads, tg, most.max() as usize));
        }
    }
    if !barrier {
        return;
    }
    println!("\na grid barrier with fuel: every group waits (at most {spin} steps) until all groups arrived");
    for &(threads, tg, most) in &found {
        for g in [most.saturating_sub(4).max(1), most, most + 1, 2 * most, 4 * most] {
            let (mut out, mut gpu) = (Stats::default(), Stats::default());
            for _ in 0..runs {
                let r = resident::run(&rig, tg, threads, g, spin, true).unwrap();
                out.push(r.ran_out() as f64);
                gpu.push(r.gpu_ms);
            }
            println!(
                "  {threads:>4} threads, {:>2} KiB, {g:>4} groups: groups out of fuel {} ; GPU ms median {:.2}",
                tg >> 10,
                out.line(0),
                gpu.median()
            );
        }
    }
    refuse_if_tripped();
}
