//! The hybrid runtime against its twin (sequential evaluation). GPU tests: run serially
//! (`cargo test -p concorde-mk -- --test-threads=1`); the first runs were tiny, at `CONCORDE_GPU_MAX_MS=100`.

use concorde_mk::hybrid::{self, HOp, Hybrid, Layout, Opts, Side};
use concorde_mk::rig::Rig;
use concorde_mk::vm::OP_ADD;

#[test]
fn the_encoded_queues_equal_the_twin() {
    for seed in 1..30u64 {
        for layout in [Layout::Split, Layout::Interleaved] {
            let (ops, inputs) = hybrid::random(seed, 500, 32, (seed * 7 % 101) as u32);
            let h = Hybrid::build(&ops, &inputs, layout).unwrap();
            assert_eq!(h.values(&h.run_queues_cpu()), h.run_cpu(), "seed {seed} {layout:?}");
            assert_eq!(h.gpu_len() + h.cpu_len(), 500);
        }
    }
}

#[test]
fn the_builder_refuses_a_value_not_made_yet() {
    let op = HOp { side: Side::Gpu, op: OP_ADD, a: 0, b: 5, imm: 0 };
    assert!(Hybrid::build(&[op], &[1, 2], Layout::Split).is_err());
}

fn rig() -> Rig {
    let mut r = Rig::new().expect("a GPU context");
    hybrid::load(&mut r).unwrap();
    concorde_mk::base::load(&mut r).unwrap();
    r
}

fn same(rig: &mut Rig, seed: u64, n: u32, cpu_pct: u32, layout: Layout, opts: &Opts) -> hybrid::Stats {
    let (ops, inputs) = hybrid::random(seed, n, 32, cpu_pct);
    let h = Hybrid::build(&ops, &inputs, layout).unwrap();
    let (mem, st) = hybrid::run(rig, &h, opts).unwrap();
    assert_eq!(h.values(&mem), h.run_cpu(), "seed {seed}, {cpu_pct}% CPU, {layout:?}, {opts:?}");
    st
}

#[test]
fn gpu_tiny_hybrid_equals_the_twin() {
    let mut rig = rig();
    let opts = Opts { cores: 2, threads: 32, fuel: 2000, workers: 2, awake: false };
    for layout in [Layout::Split, Layout::Interleaved] {
        same(&mut rig, 1, 32, 30, layout, &opts);
    }
}

#[test]
fn gpu_hybrid_graphs_equal_the_twin() {
    let mut rig = rig();
    for (i, cpu_pct) in [0u32, 10, 50, 90, 100].into_iter().enumerate() {
        for layout in [Layout::Split, Layout::Interleaved] {
            for awake in [false, true] {
                let opts = Opts { cores: 4, threads: 64, fuel: 12_000, workers: 4, awake };
                for rep in 0..3 {
                    same(&mut rig, 100 + i as u64 * 10 + rep, 1000, cpu_pct, layout, &opts);
                }
            }
        }
    }
}

#[test]
fn gpu_leases_out_of_fuel_are_relaunched() {
    let mut rig = rig();
    // Three steps per core: every lease ends on fuel after a claim or two; the next ones finish the work.
    let opts = Opts { cores: 2, threads: 32, fuel: 3, workers: 2, awake: false };
    let st = same(&mut rig, 9, 200, 20, Layout::Split, &opts);
    assert!(st.fuel_outs > 0 && st.leases > st.fuel_outs, "{st:?}");
}
