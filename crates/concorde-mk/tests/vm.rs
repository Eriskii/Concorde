//! The VM against its CPU twin, and the twin against plain sequential evaluation. GPU tests: run serially
//! (`cargo test -p concorde-mk -- --test-threads=1`); the first runs were tiny, at `CONCORDE_GPU_MAX_MS=100`.

use concorde_mk::rig::Rig;
use concorde_mk::vm::{self, Ins, Mode, NONE, OP_ADD, OP_MIX, OP_VSUM, Op, Program, ST_DONE, ST_FUEL};

/// The program's ops one after another, plainly.
fn sequential(ops: &[Op], mem: &[u32]) -> Vec<u32> {
    let mut m = mem.to_vec();
    for o in ops {
        let (a, b) = (o.a as usize, o.b as usize);
        m[o.dst as usize] = match o.op {
            OP_ADD => m[a].wrapping_add(m[b]).wrapping_add(o.imm),
            OP_MIX => (m[a].wrapping_mul(2654435761) ^ m[b]).wrapping_add(o.imm),
            OP_VSUM => m[a..a + b].iter().fold(o.imm, |t, &x| t.wrapping_add(x)),
            _ => m[o.dst as usize],
        };
    }
    m
}

#[test]
fn the_twin_equals_sequential_evaluation() {
    for seed in 1..40u64 {
        let (ops, mem) = vm::random_graph(seed, 300, 1 + (seed % 8) as u32, 64, 7);
        let want = sequential(&ops, &mem);
        for mode in [Mode::Streams, Mode::Queue] {
            let p = Program::build(mode, 1 + (seed % 8) as u32, &ops, mem.clone()).unwrap();
            let (got, status) = p.run_cpu();
            assert_eq!(got, want, "seed {seed} {mode:?}");
            assert!(status.iter().all(|s| s.0 == ST_DONE));
            assert_eq!(status.iter().map(|s| s.1).sum::<u32>(), 300);
        }
    }
    let (ops, mem) = vm::chain(100, 3);
    let (got, _) = Program::build(Mode::Streams, 3, &ops, mem).unwrap().run_cpu();
    assert_eq!(got[100], 100);
}

#[test]
fn the_builder_refuses_what_the_isa_cannot_wait_for() {
    // A word written twice.
    let ops = [
        Op { core: 0, op: OP_ADD, a: 0, b: 0, dst: 2, imm: 0 },
        Op { core: 1, op: OP_ADD, a: 0, b: 0, dst: 2, imm: 0 },
    ];
    assert!(Program::build(Mode::Streams, 2, &ops, vec![0; 3]).is_err());
    // A sum over three produced words: three writers to wait for.
    let mut ops: Vec<Op> = (0..3).map(|k| Op { core: k, op: OP_ADD, a: 3, b: 3, dst: k, imm: k }).collect();
    ops.push(Op { core: 3, op: OP_VSUM, a: 0, b: 3, dst: 4, imm: 0 });
    assert!(Program::build(Mode::Queue, 4, &ops, vec![0; 5]).is_err());
    // Out of range.
    assert!(
        Program::build(Mode::Queue, 1, &[Op { core: 0, op: OP_ADD, a: 9, b: 0, dst: 0, imm: 0 }], vec![0; 2]).is_err()
    );
}

/// Two cores each waiting for the other's first instruction: no order can run it.
fn deadlock() -> Program {
    let ins = |sig: u32, wait: u32| Ins {
        op: OP_ADD,
        a: 2,
        b: 2,
        dst: sig,
        imm: 1,
        sig,
        wc0: wait,
        wv0: 1,
        wc1: NONE,
        ..Ins::default()
    };
    Program {
        mode: Mode::Streams,
        cores: 2,
        prog: vec![ins(0, 1), ins(1, 0)],
        starts: vec![0, 1],
        lens: vec![1, 1],
        words: 3,
        ctrs: 2,
        mem: vec![0; 3],
    }
}

#[test]
fn the_twin_stops_a_deadlock() {
    let (mem, status) = deadlock().run_cpu();
    assert_eq!(mem, vec![0; 3]);
    assert_eq!(status, vec![(ST_FUEL, 0), (ST_FUEL, 0)]);
}

fn rig() -> Rig {
    let mut r = Rig::new().expect("a GPU context");
    vm::load(&mut r).unwrap();
    r
}

fn same(rig: &Rig, p: &Program, threads: usize, fuel: u32) {
    let (want, want_status) = p.run_cpu();
    let got = vm::run_gpu(rig, p, threads, fuel).unwrap();
    assert!(got.status.iter().all(|s| s.0 == ST_DONE), "GPU status {:?}", got.status);
    assert_eq!(got.mem, want, "GPU memory differs from the twin");
    let done = |s: &[(u32, u32)]| s.iter().map(|x| x.1).sum::<u32>();
    assert_eq!(done(&got.status), done(&want_status));
    if p.mode == Mode::Streams {
        assert_eq!(got.status, want_status);
    }
}

#[test]
fn gpu_tiny_chain_equals_the_twin() {
    let rig = rig();
    let (ops, mem) = vm::chain(4, 2);
    for mode in [Mode::Streams, Mode::Queue] {
        same(&rig, &Program::build(mode, 2, &ops, mem.clone()).unwrap(), 32, 1000);
    }
}

#[test]
fn gpu_random_graphs_equal_the_twin() {
    let rig = rig();
    for (seed, n, cores, threads) in
        [(1u64, 64u32, 4u32, 32usize), (2, 500, 8, 64), (3, 2000, 8, 256), (4, 2000, 16, 128)]
    {
        let (ops, mem) = vm::random_graph(seed, n, cores, 256, 9);
        for mode in [Mode::Streams, Mode::Queue] {
            let p = Program::build(mode, cores, &ops, mem.clone()).unwrap();
            // Fuel: every instruction and plenty of polls, within the target for all cores together.
            let fuel = (50_000 / cores).min(20_000);
            for _ in 0..5 {
                same(&rig, &p, threads, fuel);
            }
        }
    }
}

#[test]
fn gpu_deadlock_ends_on_fuel() {
    let rig = rig();
    let got = vm::run_gpu(&rig, &deadlock(), 32, 2000).unwrap();
    assert_eq!(got.status, vec![(ST_FUEL, 0), (ST_FUEL, 0)]);
    assert_eq!(got.mem, vec![0; 3]);
}
