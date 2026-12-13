//! Probe 6 (docs/MEGAKERNEL.md): what an instruction of the tiny VM costs, what a dependency wait between two cores
//! costs, and the same chain as separate dispatches and as separate command buffers.
//!
//!     CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-mk --example mk_vm -- [runs=9] [n=4000] [awake=1]

use concorde_mk::clock::Stats;
use concorde_mk::rig::{Rig, refuse_if_tripped};
use concorde_mk::vm::{self, Flavor, Mode, Program, ST_DONE};

fn num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    args.iter().find_map(|a| a.strip_prefix(key)?.strip_prefix('=')?.parse().ok()).unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (runs, n): (usize, u32) = (num(&args, "runs", 9), num(&args, "n", 4000));
    refuse_if_tripped();
    let mut rig = Rig::new().unwrap();
    vm::load(&mut rig).unwrap();

    println!("tiny VM, {runs} runs each, ns per instruction (GPU time / instructions):");
    type Case = (&'static str, Mode, u32, usize, (Vec<vm::Op>, Vec<u32>));
    let cases: Vec<Case> = vec![
        ("independent adds, 1 core, stream", Mode::Streams, 1, 32, vm::independent(n)),
        ("independent adds, 1 core, queue", Mode::Queue, 1, 32, vm::independent(n)),
        ("chain, 1 core (no waits)", Mode::Streams, 1, 32, vm::chain(n, 1)),
        ("chain, 2 cores (every step waits on the other)", Mode::Streams, 2, 32, vm::chain(n, 2)),
        ("chain, 2 cores, queue", Mode::Queue, 2, 32, vm::chain(n, 2)),
        // Each of 8 cores waits through 7 hops per instruction: a shorter chain keeps its polls within the fuel.
        ("chain, 8 cores (round robin), n / 8", Mode::Streams, 8, 32, vm::chain(n / 8, 8)),
        ("chain, 2 cores of 256 threads", Mode::Streams, 2, 256, vm::chain(n, 2)),
        ("random graph, 8 cores of 256, streams", Mode::Streams, 8, 256, vm::random_graph(7, n, 8, 256, 9)),
        ("random graph, 8 cores of 256, queue", Mode::Queue, 8, 256, vm::random_graph(7, n, 8, 256, 9)),
    ];
    for (name, mode, cores, threads, (ops, mem)) in cases {
        let p = Program::build(mode, cores, &ops, mem).unwrap();
        let (want, _) = p.run_cpu();
        let fuel = (48_000 / cores).min(40_000);
        let mut ns = Stats::default();
        for _ in 0..runs {
            let r = vm::run_gpu(&rig, &p, threads, fuel).unwrap();
            assert!(r.status.iter().all(|s| s.0 == ST_DONE), "{name}: {:?}", r.status);
            assert_eq!(r.mem, want, "{name}: differs from the twin");
            ns.push(r.gpu_ms * 1e6 / ops.len() as f64);
        }
        println!("  {name:<48} {}", ns.line(1));
    }

    println!("\nmemory-model pieces left out (ns per instruction; runs whose memory differs from the twin):");
    let graph = vm::random_graph(11, n, 8, 256, 9);
    for flavor in Flavor::ALL {
        let mut line = format!("  {flavor:?}:");
        for (name, mode, cores, (ops, mem)) in [
            ("1 core", Mode::Streams, 1, vm::independent(n)),
            ("2-core chain", Mode::Streams, 2, vm::chain(n, 2)),
            ("8-core graph", Mode::Streams, 8, graph.clone()),
            ("8-core graph, queue", Mode::Queue, 8, graph.clone()),
        ] {
            let p = Program::build(mode, cores, &ops, mem).unwrap();
            let (want, _) = p.run_cpu();
            let (mut ns, mut bad, mut fuel_out) = (Stats::default(), 0, 0);
            for _ in 0..runs * 2 {
                let r = vm::run_flavor(&rig, &p, 64, (48_000 / cores).min(40_000), flavor).unwrap();
                fuel_out += r.status.iter().any(|s| s.0 != ST_DONE) as usize;
                bad += (r.mem != want) as usize;
                ns.push(r.gpu_ms * 1e6 / ops.len() as f64);
            }
            line += &format!(" {name} {:.0} ns ({bad} differ, {fuel_out} out of fuel);", ns.median());
        }
        println!("{line}");
    }

    println!("\nthe same chain ({n} dependent adds) as separate dispatches of a one-instruction kernel:");
    let (ops, mem) = vm::chain(n, 1);
    let want = Program::build(Mode::Streams, 1, &ops, mem.clone()).unwrap().run_cpu().0;
    let (mut gpu, mut wall) = (Stats::default(), Stats::default());
    for _ in 0..runs {
        let (m, g, w) = vm::run_dispatches(&rig, &ops, &mem, ops.len()).unwrap();
        assert_eq!(m, want);
        gpu.push(g * 1e6 / ops.len() as f64);
        wall.push(w * 1e6 / ops.len() as f64);
    }
    println!("  one command buffer, ns per dispatch: GPU {} ; wall {}", gpu.line(1), wall.line(1));
    let small = 200usize;
    let keep = (num(&args, "awake", 0) == 1).then(|| concorde_mk::base::Awake::start(&mut rig).unwrap());
    let (mut gpu, mut wall) = (Stats::default(), Stats::default());
    for _ in 0..runs.min(5) {
        let (m, g, w) = vm::run_dispatches(&rig, &ops[..small], &mem, 1).unwrap();
        assert_eq!(m[small], small as u32);
        gpu.push(g * 1e3 / small as f64);
        wall.push(w * 1e3 / small as f64);
    }
    let awake = keep.map(|k| format!(", the GPU kept busy by a one-thread lease ({} leases)", k.finish().unwrap()));
    println!(
        "  a command buffer per dispatch ({small}{}), us each: GPU {} ; wall {}",
        awake.unwrap_or_default(),
        gpu.line(1),
        wall.line(1)
    );
    refuse_if_tripped();
}
