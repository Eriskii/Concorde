//! Probe 4 (docs/MEGAKERNEL.md): pre-committed work gated by shared events. The CPU signals step k; how long until
//! it sees the step's kernel store, and the GPU's `done` signal? Metal 3 command buffers (one per step, or one with a
//! gated encoder per step) and Metal 4 (`MTL4CommandQueue`, queue-level waits).
//!
//!     CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-mk --example mk_chain -- [chains=20] [steps=8]
//!         [settle_us=500] [gap_us=20] [skip=mtl4] [awake=1]

use concorde_mk::base;
use concorde_mk::chain::{self, Shape, Step};
use concorde_mk::clock::Stats;
use concorde_mk::mtl4;
use concorde_mk::rig::{Rig, refuse_if_tripped};

fn num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    args.iter().find_map(|a| a.strip_prefix(key)?.strip_prefix('=')?.parse().ok()).unwrap_or(default)
}

fn report(name: &str, all: &[Step]) {
    let mut st: [Stats; 4] = Default::default();
    let mut missing = 0;
    for s in all {
        match s.word {
            Some(w) => st[0].push(w as f64 / 1e3),
            None => missing += 1,
        }
        if let Some(e) = s.event {
            st[1].push(e as f64 / 1e3);
        }
        if let Some((a, b)) = s.gpu {
            st[2].push(a as f64 / 1e3);
            st[3].push(b as f64 / 1e3);
        }
    }
    println!("{name}  ({} steps, {missing} stores never seen)", all.len());
    println!("    signal -> kernel's store seen us:  {}", st[0].line(1));
    println!("    signal -> done event seen us:      {}", st[1].line(1));
    if !st[2].is_empty() {
        println!("    signal -> GPU start (GPUStartTime) us: {}", st[2].line(1));
        println!("    signal -> GPU end (GPUEndTime) us:     {}", st[3].line(1));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (chains, steps): (usize, usize) = (num(&args, "chains", 20), num(&args, "steps", 8));
    let (settle, gap): (u64, u64) = (num(&args, "settle_us", 500), num(&args, "gap_us", 20));
    let skip = args.iter().find_map(|a| a.strip_prefix("skip=")).unwrap_or("");
    let awake = num(&args, "awake", 0) == 1;
    refuse_if_tripped();
    let mut rig = Rig::new().unwrap();
    base::load(&mut rig).unwrap();
    let keep = awake.then(|| base::Awake::start(&mut rig).unwrap());
    let mut all: [Vec<Step>; 3] = Default::default();
    for _ in 0..chains {
        all[0].extend(chain::run(&rig, Shape::Buffers, steps.min(8), settle, gap).unwrap());
        all[1].extend(chain::run(&rig, Shape::Encoders, steps, settle, gap).unwrap());
        if skip != "mtl4" {
            all[2].extend(mtl4::run(&rig, steps.min(8), settle, gap).unwrap());
        }
    }
    if let Some(k) = keep {
        println!("a one-thread lease kept the GPU busy on another queue all along ({} leases)", k.finish().unwrap());
    }
    println!(
        "event-gated steps: {chains} chains of {steps}, {settle} us settle, {gap} us between steps; us after the signal"
    );
    report(Shape::Buffers.name(), &all[0]);
    report(Shape::Encoders.name(), &all[1]);
    if skip != "mtl4" {
        report("Metal 4: a command buffer per step, queue-level waits", &all[2]);
    }
    refuse_if_tripped();
}
