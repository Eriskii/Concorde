//! The kernels of `shaders/superopt_eval.metal` against their CPU versions: the same words, the same steps charged to
//! the pool, the same end when the pool is empty.
//!
//! Without `CONCORDE_SUPEROPT_GPU=1` only the CPU versions run. First runs of a changed kernel: the test `tiny` alone,
//! with `CONCORDE_GPU_MAX_MS=100`. One thread (`--test-threads=1`).
use concorde_superopt::bound::{self, Part};
use concorde_superopt::gpu_eval::*;
use concorde_superopt::gpu_run::{Job, Kernel, Run, Session, bytes, view};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        self.0 ^ self.0 >> 29
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() >> 8) as u32 % n
    }

    /// Small numbers, powers of two and their neighbours, and anything.
    fn value(&mut self) -> u64 {
        let v = self.next();
        match v % 5 {
            0 => v >> 8 & 7,
            1 => 1 << (v >> 8 & 63),
            2 => (1u64 << (v >> 8 & 63)).wrapping_sub(1),
            3 => 0u64.wrapping_sub(v >> 8 & 7),
            _ => v,
        }
    }
}

fn gpu() -> Option<Session> {
    match Session::new() {
        Ok(s) => Some(s),
        Err(e) => {
            println!("no GPU: {e}");
            None
        }
    }
}

fn mask(ty: u32) -> (u32, u64) {
    [(8, 0xff), (16, 0xffff), (32, 0xffff_ffff), (64, !0), (128, !0)][ty as usize]
}

/// Test inputs, and as the wanted values what `prog` gives on them.
fn vectors(
    r: &mut Rng,
    ty: u32,
    n_inputs: u32,
    n_vecs: u32,
    prog: impl Fn(&GpuSuperVecs) -> GpuSuperCand,
) -> GpuSuperVecs {
    let (bits, mask) = mask(ty);
    let mut v = GpuSuperVecs { ty, bits, n_vecs, n_inputs, mask, ..Default::default() };
    v.consts.iter_mut().for_each(|c| *c = GpuVal128 { lo: r.value(), hi: r.value() });
    v.inputs.iter_mut().flatten().for_each(|c| *c = GpuVal128 { lo: r.value(), hi: r.value() });
    let p = prog(&v);
    for i in 0..n_vecs as usize {
        v.expected[i] = value_of(&p, &v, i);
    }
    v
}

/// What `p` gives on vector `i`: its own evaluator, by way of the CPU version's matches of single bits.
fn value_of(p: &GpuSuperCand, v: &GpuSuperVecs, i: usize) -> GpuVal128 {
    let mut one = GpuSuperVecs { n_vecs: 1, ..*v };
    one.inputs[0] = v.inputs[i];
    let differs = |lo: u64, hi: u64| {
        let mut w = one;
        w.expected[0] = GpuVal128 { lo, hi };
        score_super_batch_cpu(std::slice::from_ref(p), &w)[0].bit_err as i64
    };
    // With vectors the distance is 4 per wrong bit; without, a bit test after the program tells each bit.
    let mut got = GpuVal128::default();
    if v.ty == 4 {
        let base = differs(0, 0);
        for b in 0..128 {
            let bit = 1u128 << b;
            if differs(bit as u64, (bit >> 64) as u64) < base {
                if b < 64 { got.lo |= 1 << b } else { got.hi |= 1 << (b - 64) }
            }
        }
    } else {
        for b in 0..v.bits {
            // Bit b is set iff `x & (1 << b)` is right as "not zero": ask the program followed by a bit test.
            let mut q = *p;
            let n = (q.header & 0xff) as usize;
            let out = q.header >> 8 & 0xff;
            q.insts[n] = GpuSuperInst { word0: 61 | out << 8, imm: b | 1 << 8 };
            q.header = (n as u32 + 1) | (v.n_inputs + n as u32) << 8;
            let mut w = one;
            w.expected[0] = GpuVal128 { lo: 1, hi: 0 };
            if eval_super_batch_cpu(&[q], &w) == [0] {
                got.lo |= 1 << b;
            }
        }
    }
    got
}

/// Every operation, on operands made before.
fn program(r: &mut Rng, ty: u32, n_inputs: u32, most: u32) -> GpuSuperCand {
    let n = 1 + r.below(most);
    let mut c = GpuSuperCand { header: n | (n_inputs + n - 1) << 8, ..Default::default() };
    for k in 0..n {
        let op = match r.below(8) {
            0 if ty != 4 => 128,
            1.. if ty == 4 => 87 + r.below(43),
            _ => r.below(87),
        };
        // (3 is a constant of a vector.)
        let op = if op == 3 && ty != 4 { 4 } else { op };
        let mut reg = || r.below(n_inputs + k);
        let word0 = op | reg() << 8 | reg() << 16 | reg() << 24;
        // (A field with a start and a length for the operations that take one.)
        let imm = if (61..=63).contains(&op) { r.below(64) | r.below(64) << 8 } else { r.value() as u32 };
        c.insts[k as usize] = GpuSuperInst { word0, imm };
    }
    c
}

/// What a batch leaves: the words it wrote, the counters, the pool and the threads that ran out.
fn outcome(
    s: &mut Session,
    kernel: Kernel,
    input: &[u8],
    vecs: &[u8],
    params: &[u8],
    n: usize,
    part: Part,
) -> Result<(Vec<u32>, Vec<u32>, Vec<u32>), String> {
    let out = match kernel {
        Kernel::Batch | Kernel::Super => 8192 * 4,
        Kernel::Print => n * 16,
        Kernel::Score => n * 8,
        Kernel::Mutate => MAX_GPU_STOKE_HITS * size_of::<GpuStokeHit>(),
    };
    let job = Job { kernel, input, vecs, params, out, threads: part.threads, cap: part.cap, pool: part.pool };
    let t = s.submit(&job, n)?.expect("a free slot");
    s.collect(t, |s| {
        let counts = s.counts.as_slice()[..10].to_vec();
        let mut words = view::<u32>(&s.out, out / 4).to_vec();
        if matches!(kernel, Kernel::Batch | Kernel::Super) {
            words.truncate(counts[0] as usize);
            words.sort_unstable();
        }
        (words, counts, s.fuel.as_slice().to_vec())
    })
}

/// Runs one batch of each evaluating kernel on both sides. Returns how many programs were right.
fn both(gpu: &mut Option<Session>, twin: &mut Session, cands: &[GpuSuperCand], vecs: &GpuSuperVecs) -> usize {
    let parts = bound::split(Kernel::Score, cands.iter().map(|c| bound::super_steps(c, vecs).1), 1 << 18);
    let (mut at, mut right) = (0, 0);
    for part in parts {
        let c = &cands[at..at + part.threads];
        at += part.threads;
        let run = Run { n: c.len() as u32, max_matches: 8192, cap: part.cap, pad: 0 };
        for kernel in [Kernel::Super, Kernel::Print, Kernel::Score] {
            let go = |s: &mut Session| {
                outcome(s, kernel, bytes(c), bytes(std::slice::from_ref(vecs)), bytes(&[run]), c.len(), part).unwrap()
            };
            let cpu = go(twin);
            assert_eq!(cpu.2, [0, 0], "the pool is exactly what the threads need");
            if kernel == Kernel::Super {
                right += cpu.0.len();
                assert_eq!(cpu.0, eval_super_batch_cpu(c, vecs));
            }
            if let Some(g) = gpu.as_mut() {
                let got = go(g);
                assert_eq!(got.2, cpu.2, "{kernel:?} fuel");
                // (The program that differs: a match only one side has, or the words of its result.)
                let differs = |i: usize| match kernel {
                    Kernel::Super => got.0.contains(&(i as u32)) != cpu.0.contains(&(i as u32)),
                    _ => (0..cpu.0.len()).any(|w| w * c.len() / cpu.0.len() == i && got.0[w] != cpu.0[w]),
                };
                if got.0 != cpu.0 {
                    let i = (0..c.len()).find(|&i| differs(i)).unwrap();
                    let n = (c[i].header & 0xff) as usize;
                    panic!("{kernel:?}: program {i}, type {}: {:x?}", vecs.ty, &c[i].insts[..n]);
                }
                assert_eq!(got, cpu, "{kernel:?}");
            }
        }
    }
    right
}

fn sample(seed: u64, ty: u32, n: usize, n_inputs: u32, n_vecs: u32, most: u32) -> (Vec<GpuSuperCand>, GpuSuperVecs) {
    let mut r = Rng(seed);
    let goal = program(&mut r, ty, n_inputs, 2);
    let vecs = vectors(&mut r, ty, n_inputs, n_vecs, |_| goal);
    let mut cands: Vec<_> = (0..n).map(|_| program(&mut r, ty, n_inputs, most)).collect();
    cands.iter_mut().step_by(7).for_each(|c| *c = goal);
    (cands, vecs)
}

/// The legacy kernel's programs are packed from `slice::Program`s of every operation.
fn legacy(seed: u64, width: u32, n: usize) -> (Vec<GpuCand>, GpuVecs) {
    let mut r = Rng(seed);
    let (_, mask) = mask(width);
    let bits = 8 << width;
    let mut v = GpuVecs { width: bits, n_vecs: 64, n_inputs: 3, mask, sign_bit: 1 << (bits - 1), ..Default::default() };
    v.consts.iter_mut().for_each(|c| *c = r.value());
    v.inputs.iter_mut().flatten().for_each(|c| *c = r.value() & mask);
    for i in 0..64 {
        v.expected[i] = v.inputs[i][0] & v.inputs[i][1];
    }
    let cands = (0..n)
        .map(|i| {
            let n = 1 + r.below(8);
            let mut c = GpuCand { header: n | (2 + n) << 8, ..Default::default() };
            for k in 0..n {
                let mut reg = || r.below(3 + k);
                let word0 = if i % 5 == 0 && k == n - 1 { 6 | 1 << 16 } else { reg() << 8 | reg() << 16 | reg() << 24 };
                let op = if i % 5 == 0 && k == n - 1 { 0 } else { r.below(55) };
                c.insts[k as usize] = GpuInst { word0: word0 | op, imm: r.below(256) };
            }
            c
        })
        .collect();
    (cands, v)
}

fn legacy_both(gpu: &mut Option<Session>, twin: &mut Session, cands: &[GpuCand], v: &GpuVecs) -> usize {
    let [part] = bound::split(Kernel::Batch, cands.iter().map(|c| bound::batch_steps(c, v).1), 1 << 18)[..] else {
        panic!("one command buffer")
    };
    let run = Run { n: cands.len() as u32, max_matches: 8192, cap: part.cap, pad: 0 };
    let go = |s: &mut Session| {
        let vecs = bytes(std::slice::from_ref(v));
        outcome(s, Kernel::Batch, bytes(cands), vecs, bytes(&[run]), cands.len(), part).unwrap()
    };
    let cpu = go(twin);
    assert_eq!((&cpu.0, &cpu.2[..]), (&eval_batch_cpu(cands, v), &[0, 0][..]));
    if let Some(g) = gpu.as_mut() {
        assert_eq!(go(g), cpu);
    }
    cpu.0.len()
}

/// Mutations of three seeds.
fn mutations(
    seed: u64,
    ty: u32,
    threads: u32,
    n_vecs: u32,
    max_ops: u32,
) -> (Vec<GpuSuperCand>, GpuSuperVecs, GpuStokeParams) {
    let mut r = Rng(seed);
    let n_inputs = 1 + r.below(4);
    let goal = program(&mut r, ty, n_inputs, 2);
    let vecs = vectors(&mut r, ty, n_inputs, n_vecs, |_| goal);
    let mut seeds: Vec<_> = (0..2).map(|_| program(&mut r, ty, n_inputs, max_ops.min(12))).collect();
    seeds.push(goal);
    let mut p = GpuStokeParams {
        n_seeds: 3,
        n_cands: threads,
        max_ops,
        max_keep_dist: 20 + r.below(400),
        palette_len: 64,
        imms_len: 16,
        shifts_len: 16,
        n_const_pool: 8,
        rng_seed: r.next(),
        n_trials: 4,
        target_max_words: r.below(6),
        ..Default::default()
    };
    p.palette.iter_mut().for_each(|o| *o = [r.below(87), 128][(r.below(16) == 0) as usize]);
    p.imms.iter_mut().for_each(|o| *o = r.value() as u32);
    p.shifts.iter_mut().for_each(|o| *o = r.below(64));
    p.cap = bound::mutate_cap(&p, &vecs);
    (seeds, vecs, p)
}

/// The hits of both sides, by the thread and trial that made them. Where a tier overflows, which hits it keeps depends on
/// the threads' order: there each of the GPU's must be one the CPU version finds when it runs that thread alone.
fn mutate_both(
    gpu: &mut Option<Session>,
    twin: &mut Session,
    m: &(Vec<GpuSuperCand>, GpuSuperVecs, GpuStokeParams),
    pool: u32,
) -> usize {
    let (seeds, vecs, p) = m;
    let part = Part { threads: p.n_cands as usize, cap: p.cap, pool };
    let go = |s: &mut Session| {
        let vecs = bytes(std::slice::from_ref(vecs));
        outcome(s, Kernel::Mutate, bytes(seeds), vecs, bytes(&[*p]), part.threads, part).unwrap()
    };
    let hits = |words: &[u32], counts: &[u32]| {
        let mut all = vec![];
        for tier in 0..10 {
            let (first, room) = if tier == 0 {
                (0, 192)
            } else if tier == 1 {
                (192, 128)
            } else {
                (320 + (tier - 2) * 24, 24)
            };
            for i in first..first + (counts[tier] as usize).min(room) {
                let w = &words[i * 54..][..54];
                all.push((tier, w[5], w[..6 + 2 * (w[4] & 0xff) as usize].to_vec()));
            }
        }
        all.sort();
        all
    };
    let cpu = go(twin);
    let found = hits(&cpu.0, &cpu.1);
    if let Some(g) = gpu.as_mut() {
        let got = go(g);
        assert_eq!(got.2, cpu.2, "fuel");
        let theirs = hits(&got.0, &got.1);
        for tier in 0..10 {
            let room = [192, 128, 24][tier.min(2)];
            let of = |all: &[(usize, u32, Vec<u32>)]| all.iter().filter(|h| h.0 == tier).cloned().collect::<Vec<_>>();
            if cpu.1[tier] < room {
                assert_eq!(of(&theirs), of(&found), "tier {tier}");
                continue;
            }
            assert!(got.1[tier] >= room, "tier {tier}");
            for h in of(&theirs).iter().take(8) {
                let alone = GpuStokeParams { base: h.1 / 8, n_cands: 1, ..*p };
                let again = stoke_mutate_score_cpu(seeds, vecs, &alone);
                assert!(
                    again.iter().any(|a| bytes(std::slice::from_ref(a)).starts_with(bytes(&h.2))),
                    "tier {tier}: {h:?}"
                );
            }
        }
    }
    found.len()
}

/// A few threads of every kernel: what runs first after a change, with `CONCORDE_GPU_MAX_MS=100`.
#[test]
fn tiny() {
    let (mut g, mut twin) = (gpu(), Session::twin());
    let mut right = 0;
    for ty in 0..5 {
        let (cands, vecs) = sample(ty as u64 + 1, ty, 16, 2, 4, 3);
        right += both(&mut g, &mut twin, &cands, &vecs);
    }
    let (cands, vecs) = legacy(3, 3, 16);
    right += legacy_both(&mut g, &mut twin, &cands, &vecs);
    let mut hits = 0;
    for seed in 0..6 {
        let m = mutations(seed, 3, 16, 4, 4);
        hits += mutate_both(&mut g, &mut twin, &m, 16 * m.2.cap);
    }
    assert!(right > 10 && hits > 0, "{right} right, {hits} hits");
    print!("{}{}", twin.report(), g.map_or(String::new(), |g| g.report()));
}

/// Every operation and type, short and long programs, all vectors.
#[test]
fn programs() {
    let (mut g, mut twin) = (gpu(), Session::twin());
    let mut right = 0;
    for seed in 0..12 {
        for ty in 0..5 {
            let mut r = Rng(seed * 5 + ty as u64);
            let (n_inputs, n_vecs) = (1 + r.below(8), [1, 7, 32, 64][r.below(4) as usize]);
            let most = [2, 6, 12, 24][r.below(4) as usize];
            let (cands, vecs) = sample(r.next(), ty, 3000, n_inputs, n_vecs, most);
            right += both(&mut g, &mut twin, &cands, &vecs);
        }
        let (cands, vecs) = legacy(seed + 100, seed as u32 % 4, 5000);
        right += legacy_both(&mut g, &mut twin, &cands, &vecs);
    }
    assert!(right > 10_000, "{right}");
    print!("{}{}", twin.report(), g.map_or(String::new(), |g| g.report()));
}

#[test]
fn mutated_programs() {
    let (mut g, mut twin) = (gpu(), Session::twin());
    let mut hits = 0;
    for seed in 0..60 {
        let mut r = Rng(seed + 1000);
        let (ty, n_vecs, max_ops) = (r.below(4), [4, 16, 40, 64][r.below(4) as usize], 1 + r.below(16));
        // (Few threads fill no tier, so that all hits compare; many do.)
        let threads = [40, 500, 3000][seed as usize % 3];
        let m = mutations(r.next(), ty, threads, n_vecs, max_ops);
        hits +=
            mutate_both(&mut g, &mut twin, &m, (threads * m.2.cap).min(bound::room(Kernel::Mutate, m.2.cap) as u32));
    }
    assert!(hits > 3000, "{hits}");
    print!("{}{}", twin.report(), g.map_or(String::new(), |g| g.report()));
}

/// A pool that runs dry: the evaluating kernels fail, the mutations are done again in parts and find the same.
#[test]
fn empty_pools() {
    let (cands, vecs) = sample(77, 3, 500, 2, 32, 6);
    let [part] = bound::split(Kernel::Score, cands.iter().map(|c| bound::super_steps(c, &vecs).1), 1 << 18)[..] else {
        panic!()
    };
    let run = Run { n: 500, max_matches: 8192, cap: part.cap, pad: 0 };
    let m = mutations(78, 3, 400, 64, 6);
    let mut sides = vec![Session::twin()];
    sides.extend(gpu());
    let mut found = vec![];
    for s in &mut sides {
        for kernel in [Kernel::Super, Kernel::Print, Kernel::Score] {
            for part in
                [Part { pool: part.pool / 2, ..part }, Part { pool: 1, ..part }, Part { cap: part.cap / 2, ..part }]
            {
                let run = Run { cap: part.cap, ..run };
                let r = outcome(s, kernel, bytes(&cands), bytes(std::slice::from_ref(&vecs)), bytes(&[run]), 500, part);
                assert!(r.is_err_and(|e| e.contains("out of fuel")), "{kernel:?} {part:?}");
            }
        }
        // (A tenth of what they took with a full pool.)
        for pool in [1000, 400 * m.2.cap] {
            let part = Part { threads: 400, cap: m.2.cap, pool };
            let r =
                outcome(s, Kernel::Mutate, bytes(&m.0), bytes(std::slice::from_ref(&m.1)), bytes(&[m.2]), 400, part);
            found.push(r.unwrap().1);
        }
        assert_eq!(s.used[Kernel::Mutate as usize].again, 1);
    }
    assert!(found.iter().all(|f| f == &found[0]), "{found:?}");
}

/// More batches than slots, from several threads.
#[test]
fn many_at_once() {
    let ev = if gpu().is_some() { Evaluator::new(true) } else { Evaluator::twin() };
    let shared = std::sync::Arc::new(std::sync::Mutex::new(ev));
    std::thread::scope(|s| {
        for t in 0..6 {
            let shared = &shared;
            s.spawn(move || {
                for i in 0..10 {
                    let (cands, vecs) = sample(t * 100 + i, (t % 5) as u32, 1500, 3, 16, 5);
                    let (mut scores, mut prints) = (vec![], vec![]);
                    assert!(score_super_batch_unlocked(shared, &cands, &vecs, &mut scores));
                    assert!(fingerprint_super_batch_unlocked(shared, &cands, &vecs, &mut prints));
                    assert_eq!(scores, score_super_batch_cpu(&cands, &vecs));
                    assert_eq!(prints, fingerprint_super_batch_cpu(&cands, &vecs));
                }
            });
        }
    });
    assert_eq!(shared.lock().unwrap().gpu_dispatches(), 120);
}

/// The places on the GPU are the process's: while one session has both, another's batch waits, and the CPU does it in the
/// end. Nothing fails, and the next batch goes to the GPU again.
#[test]
fn two_sessions() {
    let (Some(mut a), Some(mut b)) = (gpu(), gpu()) else { return };
    let (cands, vecs) = sample(77, 3, 64, 2, 8, 4);
    let cap = cands.iter().map(|c| bound::super_steps(c, &vecs).1).max().unwrap();
    let run = Run { n: 64, max_matches: 8192, cap, pad: 0 };
    let job = Job {
        kernel: Kernel::Score,
        input: bytes(&cands),
        vecs: bytes(std::slice::from_ref(&vecs)),
        params: bytes(std::slice::from_ref(&run)),
        out: 64 * 8,
        threads: 64,
        cap,
        pool: 64 * cap,
    };
    let right = score_super_batch_cpu(&cands, &vecs);
    let end = |s: &mut Session, t| {
        let got = s.collect(t, |s| view::<GpuScore>(&s.out, 64).to_vec()).unwrap();
        assert_eq!(got, right);
        s.used[Kernel::Score as usize].cpu
    };
    let first = [(); 2].map(|()| a.submit(&job, 64).unwrap().unwrap());
    let waits = b.submit(&job, 64).unwrap().unwrap();
    assert_eq!(end(&mut b, waits), 1, "no place");
    first.into_iter().for_each(|t| assert_eq!(end(&mut a, t), 0));
    let next = b.submit(&job, 64).unwrap().unwrap();
    assert_eq!(end(&mut b, next), 1, "on the GPU again");
}

/// Each kernel's own time on the GPU, one command buffer at a time: from one thread to a full command buffer. The
/// longest thread decides while there are few, which gives the time of a step; every one of the 32 threads that run
/// together has another program, so each step is as many cases of the evaluator's `switch` one after the other.
/// Not a test: `CONCORDE_SUPEROPT_GPU=1 cargo test --release -p concorde-superopt --test kernels alone -- --ignored
/// --nocapture`.
#[test]
#[ignore = "measures"]
fn alone() {
    let Some(mut g) = gpu() else { return };
    println!(
        "{:28} {:14} {:>7} {:>7} {:>10} {:>8} {:>8} {:>8} {:>8}",
        "kernel", "", "threads", "cap", "steps", "ms", "longest", "model", "ns/step"
    );
    let mut row = |k: Kernel, what: &str, part: Part, input: &[u8], vecs: &[u8], params: &[u8]| {
        let mut ms = vec![];
        let (mut steps, mut again) = (0, 0);
        for _ in 0..5 {
            let before = g.used[k as usize];
            outcome(&mut g, k, input, vecs, params, part.threads, part).unwrap();
            let now = g.used[k as usize];
            let n = now.buffers - before.buffers;
            (steps, again) = ((now.steps - before.steps) / n, now.again - before.again);
            ms.push((now.ms - before.ms) / n as f64);
            assert!(now.longest < 50.0, "{k:?} {what}: {} ms", now.longest);
        }
        ms.sort_by(f64::total_cmp);
        let model = bound::ms(k, part.cap, steps as u32);
        println!(
            "{:28} {what:14} {:>7} {:>7} {steps:>10} {:>8.2} {:>8.2} {model:>8.2} {:>8.0}{}",
            k.name(),
            part.threads,
            part.cap,
            ms[2],
            ms[4],
            ms[2] * 1e6 / part.cap as f64,
            if again > 0 { "  in parts" } else { "" },
        );
    };
    let sizes = [1, 32, 128, 1024, 8192, 262_144];
    // (A copy of an input at the end keeps every program right.)
    let copy = GpuSuperInst { word0: 2, imm: 0 };
    let all: Vec<u32> = (4..87).collect();
    let slow = [9, 10, 11, 12, 13, 14, 53, 54, 55, 57, 59, 60, 61, 62, 63, 82, 83];
    let bytewise = [87, 91, 103, 104, 105, 106, 107, 123];
    let whole = [89, 90, 93, 94, 95, 97, 98, 99, 100, 101, 102, 108, 109, 110, 111, 116, 119, 121, 125, 126, 127];
    for (what, ty, ops) in
        [("all", 3, &all[..]), ("slow", 3, &slow), ("lanes of bytes", 4, &bytewise), ("whole vectors", 4, &whole)]
    {
        let mut r = Rng(5);
        let long: Vec<_> = (0..4096)
            .map(|_| {
                let mut c = GpuSuperCand { header: 24 | 31 << 8, insts: [copy; 24], ..Default::default() };
                for k in 0..23 {
                    c.insts[k] = program(&mut r, ty, 8 + k as u32, 1).insts[0];
                    c.insts[k].word0 = c.insts[k].word0 & !0xff | ops[r.below(ops.len() as u32) as usize];
                }
                c
            })
            .collect();
        let vecs = vectors(&mut r, ty, 8, 64, |_| GpuSuperCand { header: 1 | 8 << 8, insts: [copy; 24], pad: 0 });
        for kernel in [Kernel::Super, Kernel::Print, Kernel::Score] {
            for n in sizes {
                let cands: Vec<_> = long.iter().cycle().take(n).copied().collect();
                let part = bound::split(kernel, cands.iter().map(|c| bound::super_steps(c, &vecs).1), n)[0];
                let run = Run { n: part.threads as u32, max_matches: 8192, cap: part.cap, pad: 0 };
                let (c, v) = (bytes(&cands[..part.threads]), bytes(std::slice::from_ref(&vecs)));
                row(kernel, what, part, c, v, bytes(&[run]));
                if part.threads < n {
                    break;
                }
            }
        }
    }
    for n in sizes {
        let (mut cands, v) = legacy(8, 3, n);
        // (What is wanted is the and of the first two inputs.)
        cands.iter_mut().for_each(|c| {
            c.header = 8 | 10 << 8;
            c.insts[7] = GpuInst { word0: 6 | 1 << 16, imm: 0 };
        });
        let part = bound::split(Kernel::Batch, cands.iter().map(|c| bound::batch_steps(c, &v).1), n)[0];
        let run = Run { n: part.threads as u32, max_matches: 8192, cap: part.cap, pad: 0 };
        row(Kernel::Batch, "all", part, bytes(&cands[..part.threads]), bytes(std::slice::from_ref(&v)), bytes(&[run]));
        if part.threads < n {
            break;
        }
    }
    for (what, ops) in [("all", &all[..]), ("slow", &slow), ("as searched", &all[..])] {
        for n in [1, 32, 128, 1024, 8192, 65_536] {
            let (mut seeds, mut vecs, mut p) = mutations(4, 3, n, 64, 16);
            if what != "as searched" {
                // An input is the result, whatever becomes of the instructions: all vectors are looked at.
                let mut r = Rng(7);
                let input = GpuSuperCand { header: 1 | 4 << 8, insts: [copy; 24], pad: 0 };
                vecs = vectors(&mut r, 3, 4, 64, |_| input);
                seeds = (0..64)
                    .map(|_| {
                        let mut s = GpuSuperCand { header: 16, insts: [copy; 24], pad: 0 };
                        for k in 0..16 {
                            s.insts[k] = program(&mut r, 3, 4 + k as u32, 1).insts[0];
                            s.insts[k].word0 = s.insts[k].word0 & !0xff | ops[r.below(ops.len() as u32) as usize];
                        }
                        s
                    })
                    .collect();
                p.palette.iter_mut().for_each(|o| *o = ops[r.below(ops.len() as u32) as usize]);
                (p.max_ops, p.target_max_words, p.max_keep_dist) = (16, 16, u32::MAX);
                (p.n_seeds, p.cap) = (64, bound::mutate_cap(&p, &vecs));
            }
            let pool = bound::room(Kernel::Mutate, p.cap).min(n as u64 * p.cap as u64) as u32;
            let part = Part { threads: n as usize, cap: p.cap, pool };
            row(Kernel::Mutate, what, part, bytes(&seeds), bytes(std::slice::from_ref(&vecs)), bytes(&[p]));
        }
    }
}
