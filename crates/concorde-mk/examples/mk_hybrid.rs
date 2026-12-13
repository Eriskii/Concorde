//! The hybrid runtime prototype (docs/MEGAKERNEL.md, "The hybrid runtime"): random graphs split between CPU workers
//! and GPU leases, against the twin, per CPU share and memory layout, with and without the keep-awake lease.
//!
//!     CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-mk --example mk_hybrid -- [runs=5] [n=4000]

use concorde_mk::clock::Stats;
use concorde_mk::hybrid::{self, Hybrid, Layout, Opts};
use concorde_mk::rig::{Rig, refuse_if_tripped};

fn num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    args.iter().find_map(|a| a.strip_prefix(key)?.strip_prefix('=')?.parse().ok()).unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (runs, n): (usize, u32) = (num(&args, "runs", 5), num(&args, "n", 4000));
    let (cores, fuel): (u32, u32) = (num(&args, "cores", 4), num(&args, "fuel", 12_000));
    refuse_if_tripped();
    let mut rig = Rig::new().unwrap();
    hybrid::load(&mut rig).unwrap();
    concorde_mk::base::load(&mut rig).unwrap();
    println!(
        "random graphs of {n}, {cores} GPU cores of 64 threads ({fuel} fuel each), 4 CPU workers, {runs} runs each"
    );
    println!(
        "{:>5} {:<12} {:>6} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "cpu %", "layout", "awake", "differ", "leases", "fuel-out", "wall ms", "GPU ms", "us/lease"
    );
    for cpu_pct in [0u32, 10, 50, 90] {
        for layout in [Layout::Split, Layout::Interleaved] {
            for awake in [false, true] {
                let (ops, inputs) = hybrid::random(cpu_pct as u64 * 31 + 7, n, 64, cpu_pct);
                let h = Hybrid::build(&ops, &inputs, layout).unwrap();
                let want = h.run_cpu();
                let opts = Opts { cores, threads: 64, fuel, workers: 4, awake };
                let (mut differ, mut leases, mut outs) = (0, Stats::default(), Stats::default());
                let (mut wall, mut gpu, mut per) = (Stats::default(), Stats::default(), Stats::default());
                for _ in 0..runs {
                    let (mem, st) = hybrid::run(&mut rig, &h, &opts).unwrap();
                    differ += (h.values(&mem) != want) as usize;
                    leases.push(st.leases as f64);
                    outs.push(st.fuel_outs as f64);
                    wall.push(st.wall_ms);
                    gpu.push(st.gpu_ms);
                    per.push(st.wall_ms * 1e3 / st.leases.max(1) as f64);
                }
                println!(
                    "{cpu_pct:>5} {:<12} {:>6} {:>8} {:>9.0} {:>9.0} {:>9.2} {:>9.2} {:>9.1}",
                    format!("{layout:?}"),
                    awake,
                    format!("{differ}/{runs}"),
                    leases.median(),
                    outs.median(),
                    wall.median(),
                    gpu.median(),
                    per.median()
                );
            }
        }
    }
    refuse_if_tripped();
}
