//! Probes 2 and 3 (docs/MEGAKERNEL.md): does a running kernel see the CPU's writes, does the CPU see a running
//! kernel's writes, and how late, for every shader variant and buffer kind.
//!
//!     CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-mk --example mk_live -- \
//!         [variants=0,1,...] [mem=shared,untracked,wc,wrapped] [leases=4] [lease_ms=2] [period_ns=2000]
//!         [tick=1] [count_steps=2000] [burn=16] [skip=ping|count]
//!
//! Each (variant, buffer kind) runs `leases` ping leases and `leases` count leases. Leases are short command buffers
//! (at most `budget::LEASE_MAX_MS` by construction) that end on their fuel whatever the CPU does.

use concorde_mk::clock::Stats;
use concorde_mk::live::{self, PingOpts, VARIANTS};
use concorde_mk::rig::{Mem, Rig, refuse_if_tripped};

fn arg<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter().find_map(|a| a.strip_prefix(key)?.strip_prefix('='))
}

fn num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    arg(args, key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn mems(spec: &str) -> Vec<Mem> {
    spec.split(',')
        .filter_map(|m| match m {
            "shared" => Some(Mem::Shared),
            "untracked" => Some(Mem::Untracked),
            "wc" => Some(Mem::WriteCombined),
            "wrapped" => Some(Mem::Wrapped),
            "all" => None,
            _ => panic!("unknown mem {m}"),
        })
        .collect::<Vec<_>>()
        .into_iter()
        .chain(if spec == "all" { Mem::ALL.to_vec() } else { Vec::new() })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let variants: Vec<usize> = arg(&args, "variants")
        .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|| (0..VARIANTS.len()).collect());
    let mems = mems(arg(&args, "mem").unwrap_or("all"));
    let leases: usize = num(&args, "leases", 4);
    let opts = PingOpts {
        lease_ms: num(&args, "lease_ms", 2.0),
        period_ns: num(&args, "period_ns", 2000),
        tick: num(&args, "tick", 0) == 1,
    };
    let (steps, burn): (u32, u32) = (num(&args, "count_steps", 2000), num(&args, "burn", 16));
    let skip = arg(&args, "skip").unwrap_or("");

    refuse_if_tripped();
    let mut rig = Rig::new().unwrap();
    concorde_mk::base::load(&mut rig).unwrap();
    println!("device {}; leases per case {leases}; {opts:?}; count {steps} steps, burn {burn}", rig.ctx.device_name());
    for &v in &variants {
        for &mem in &mems {
            let case = format!("[{v}] {} / {}", VARIANTS[v].name, mem.name());
            if skip != "ping" {
                let (mut rtt, mut c2g, mut g2c) = (Stats::default(), Stats::default(), Stats::default());
                let (mut poll_ns, mut gpu_ms, mut start) = (Stats::default(), Stats::default(), Stats::default());
                let (mut marks, mut seen, mut echoed, mut events, mut ticks, mut inside) = (0, 0, 0, 0, 0, 0);
                for _ in 0..leases {
                    let p = live::ping(&mut rig, v, mem, &opts).unwrap();
                    marks += p.start_mark.is_some() as usize;
                    events += p.start_event.is_some() as usize;
                    (ticks, inside) = (ticks + p.ticks, inside + p.ticks_inside);
                    seen += p.live_seen();
                    echoed += p.live_echoes();
                    if let Some(m) = p.start_mark {
                        start.push((m as f64 - p.gpu.0 as f64) / 1e3);
                    }
                    p.rtt_us().into_iter().for_each(|x| rtt.push(x));
                    p.c2g_us().into_iter().for_each(|x| c2g.push(x));
                    p.g2c_us().into_iter().for_each(|x| g2c.push(x));
                    poll_ns.push(p.poll_ns());
                    gpu_ms.push(p.gpu_ms());
                }
                println!("ping  {case}");
                println!(
                    "      start event seen in {events}/{leases} leases, the kernel's start mark live in {marks}; CPU \
                     writes seen by the running kernel {seen}; echoes seen by the CPU before the GPU's end {echoed}"
                );
                if opts.tick {
                    println!(
                        "      tick command buffers on a second queue: {ticks}, {inside} of them ran inside a lease"
                    );
                }
                println!("      round trip us:            {}", rtt.line(2));
                println!("      CPU->GPU us (est.):       {}", c2g.line(2));
                println!("      GPU->CPU us (est.):       {}", g2c.line(2));
                println!("      start mark after GPU start us: {}", start.line(2));
                println!("      ns per poll: {}", poll_ns.line(1));
                println!("      lease GPU ms: {}", gpu_ms.line(3));
            }
            if skip != "count" {
                let (mut lag, mut live_n, mut fin, mut gpu_ms) =
                    (Stats::default(), Stats::default(), Stats::default(), Stats::default());
                let (mut ticks, mut inside) = (0, 0);
                for _ in 0..leases {
                    let c = live::count(&mut rig, v, mem, steps, burn, opts.tick).unwrap();
                    c.lags_us().into_iter().for_each(|x| lag.push(x));
                    live_n.push(c.live_values() as f64);
                    if let Some(f) = c.final_after_end_us() {
                        fin.push(f);
                    }
                    gpu_ms.push(c.gpu_ms());
                    (ticks, inside) = (ticks + c.ticks, inside + c.ticks_inside);
                }
                println!("count {case}");
                if opts.tick {
                    println!(
                        "      tick command buffers on a second queue: {ticks}, {inside} of them ran inside a lease"
                    );
                }
                println!("      values seen live per lease (of {steps}): {}", live_n.line(0));
                println!("      lag us (est.): {}", lag.line(2));
                println!("      final value seen after GPU end us: {}; lease GPU ms {}", fin.line(2), gpu_ms.line(3));
            }
        }
    }
    refuse_if_tripped();
}
