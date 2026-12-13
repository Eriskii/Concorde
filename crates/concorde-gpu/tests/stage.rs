//! The stage interpreter against its CPU twin (and the keep-awake lease).

mod common;

use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering::Relaxed;

use concorde_gpu::MetalContext;
use concorde_gpu::awake::Awake;
use concorde_gpu::stage::{self, CAPPED, Items, Kernel, Lease, MAXED, Op, PC, Program, RAN};

/// The test kernels of `stage.metal` with their twins.
fn kernels() -> Vec<Kernel> {
    let add = |i: u32, n: u32, b: &[&[AtomicU32]]| {
        if i < n {
            let v = b[0][i as usize].load(Relaxed).wrapping_add(b[1][i as usize].load(Relaxed)).wrapping_add(1);
            b[0][i as usize].store(v, Relaxed);
        }
    };
    let dec = |i: u32, n: u32, b: &[&[AtomicU32]]| {
        if i < n {
            let v = b[0][i as usize].load(Relaxed).saturating_sub(1);
            b[0][i as usize].store(v, Relaxed);
            if v != 0 {
                b[1][1].fetch_add(1, Relaxed);
            }
        }
    };
    let zero = |i: u32, n: u32, b: &[&[AtomicU32]]| {
        if i == 0 && n > 0 {
            b[0][1].store(0, Relaxed);
        }
    };
    vec![
        Kernel { name: "vm_t_add".into(), count_at: 2, tg: 64, steps: 1, cpu: Box::new(add) },
        Kernel { name: "vm_t_dec".into(), count_at: 2, tg: 256, steps: 1, cpu: Box::new(dec) },
        Kernel { name: "vm_t_zero".into(), count_at: 1, tg: 32, steps: 1, cpu: Box::new(zero) },
    ]
}

const X: usize = 0;
const COUNTS: usize = 1;
const Y: usize = 2;

/// Counts every x down to 0 in a loop that runs while any is above 0 (at most `max` times), then adds y + 1 to the
/// first `counts[3]` items (at most `cap`).
fn countdown(n: u32, max: u32, cap: u32) -> Program {
    let ops = vec![
        Op::Loop { body: 2, word: 1, max },
        Op::Run { kernel: 2, set: vec![COUNTS], items: Items::Host(1), cap: 1 },
        Op::Run { kernel: 1, set: vec![X, COUNTS], items: Items::Host(n), cap: n },
        Op::Run { kernel: 0, set: vec![X, Y], items: Items::Word(3), cap },
    ];
    Program { kernels: kernels(), ops, counts: COUNTS }
}

/// The inputs: x of values below `top`, the counts (word 1 non-zero so the loop starts, word 3 the last op's count),
/// y.
fn inputs(seed: u64, n: u32, top: u32, last: u32) -> Vec<Vec<u32>> {
    let mut r = common::Rng(seed | 1);
    let x = (0..n).map(|_| r.below(top)).collect();
    let y = (0..n).map(|_| r.next_u64() as u32).collect();
    vec![x, vec![0, 1, 0, last, 0, 0, 0, 0], y]
}

fn twin(p: &Program, data: &[Vec<u32>], threads: usize) -> (Vec<Vec<u32>>, [u32; 8]) {
    let bufs: Vec<Vec<AtomicU32>> = data.iter().map(|d| stage::atomics(d)).collect();
    let st = p.run_cpu(&bufs, threads).unwrap();
    (bufs.iter().map(|b| stage::plain(b)).collect(), st)
}

#[test]
fn the_twin_counts_down_and_stops() {
    let p = countdown(1000, 64, 1000);
    let data = inputs(1, 1000, 20, 300);
    let (out, st) = twin(&p, &data, 4);
    assert!(out[X][300..].iter().all(|&v| v == 0));
    for i in 0..300 {
        assert_eq!(out[X][i], data[Y][i].wrapping_add(1));
    }
    let top = *data[X].iter().max().unwrap();
    assert_eq!(st[RAN], 2 * top + 1);
    assert_eq!((st[PC], st[CAPPED], st[MAXED]), (4, 0, 0));
    // One thread or many: the same.
    assert_eq!(twin(&p, &data, 1), (out, st));
}

#[test]
fn the_twin_clamps_and_leaves_a_loop_at_its_max() {
    let p = countdown(100, 5, 50);
    let data = inputs(2, 100, 20, 80);
    let (out, st) = twin(&p, &data, 3);
    assert_eq!((st[CAPPED], st[MAXED], st[RAN]), (1, 1, 11));
    for i in 0..100 {
        let left = data[X][i].saturating_sub(5);
        assert_eq!(out[X][i], if i < 50 { left.wrapping_add(data[Y][i]).wrapping_add(1) } else { left });
    }
}

#[test]
fn the_layout_resumes_inside_a_loop_and_fits_its_bounds() {
    let p = countdown(1000, 64, 1000);
    let lease = Lease { slots: 64, unroll: 4 };
    assert_eq!(p.layout(0, &lease).unwrap(), vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 3]);
    // A lease that ended inside the loop goes on from its body.
    assert_eq!(p.layout(1, &Lease { slots: 64, unroll: 1 }).unwrap(), vec![1, 2, 0, 1, 2, 0, 3]);
    assert_eq!(p.layout(4, &lease).unwrap(), Vec::<usize>::new());
    // Slots are fuel: a small lease lays out fewer iterations; one that cannot hold one iteration is refused.
    assert_eq!(p.layout(0, &Lease { slots: 7, unroll: 16 }).unwrap(), vec![0, 1, 2, 0, 1, 2, 0]);
    assert!(p.layout(0, &Lease { slots: 3, unroll: 16 }).is_err());
    // Every lease within the target, whatever the counts.
    let big = countdown(1 << 30, 64, 1 << 30);
    assert!(big.layout(0, &lease).is_err());
}

#[test]
fn the_checker_refuses_nested_loops_and_bad_kernels() {
    let mut p = countdown(10, 4, 10);
    p.ops.insert(1, Op::Loop { body: 1, word: 1, max: 2 });
    assert!(p.check().is_err());
    let mut p = countdown(10, 4, 10);
    p.ops.push(Op::Run { kernel: 9, set: vec![X], items: Items::Host(1), cap: 1 });
    assert!(p.check().is_err());
    let p = Program { kernels: kernels(), ops: vec![Op::Loop { body: 1, word: 1, max: 2 }], counts: COUNTS };
    assert!(p.check().is_err());
}

fn stage_ctx() -> MetalContext {
    let mut ctx = MetalContext::empty().expect("a GPU context");
    stage::load(&mut ctx).unwrap();
    ctx
}

/// Runs `p` on the GPU over `data` and checks it against the twin; returns the run's stats.
fn same(ctx: &MetalContext, p: &Program, data: &[Vec<u32>], lease: &Lease) -> stage::Stats {
    let (want, want_st) = twin(p, data, 4);
    let bufs: Vec<_> = data.iter().map(|d| ctx.upload_slice(d).unwrap()).collect();
    let refs: Vec<_> = bufs.iter().collect();
    let st = p.run_gpu(ctx, &refs, lease).unwrap();
    for (k, b) in bufs.iter().enumerate() {
        assert_eq!(b.as_slice(), &want[k][..], "buffer {k} differs from the twin ({lease:?})");
    }
    assert_eq!(st.state, want_st, "state differs from the twin ({lease:?})");
    assert!(st.bound_ms.iter().all(|&ms| ms <= concorde_gpu::safety::TARGET_MS));
    st
}

#[test]
fn gpu_tiny_program_equals_the_twin() {
    let ctx = stage_ctx();
    same(&ctx, &countdown(8, 8, 8), &inputs(3, 8, 4, 5), &Lease::default());
}

#[test]
fn gpu_programs_equal_the_twin_across_leases() {
    let ctx = stage_ctx();
    for (seed, n, top, max, cap, last) in
        [(4u64, 1000u32, 20u32, 64u32, 1000u32, 300u32), (5, 5000, 40, 64, 2000, 4000), (6, 300, 30, 7, 300, 10)]
    {
        let p = countdown(n, max, cap);
        let data = inputs(seed, n, top, last);
        let one = same(&ctx, &p, &data, &Lease { slots: 512, unroll: 64 });
        assert_eq!(one.leases, 1);
        // Leases of one or four iterations: the program counter carries the loop across them.
        let many = same(&ctx, &p, &data, &Lease { slots: 64, unroll: 4 });
        let few = same(&ctx, &p, &data, &Lease { slots: 7, unroll: 1 });
        assert!(many.leases > 1 && few.leases > many.leases, "{many:?} {few:?}");
    }
}

#[test]
fn awake_lease_runs_and_stops_cleanly() {
    let mut ctx = MetalContext::empty().expect("a GPU context");
    let awake = Awake::start(&mut ctx).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(15));
    let leases = awake.finish().unwrap();
    assert!(leases >= 1, "expected at least one keep-awake lease to run");
}
