//! The kernels of `shaders/superopt_eval.metal` against their CPU versions: the same words, the same steps charged to
//! the pool, the same end when the pool is empty.
//!
//! After a change to a kernel (`gpu_run::REVIEWED` is `false` then) only the CPU versions run without
//! `CONCORDE_SUPEROPT_GPU=1`. Its first run: the test `tiny` alone, with `CONCORDE_GPU_MAX_MS=100`. One thread
//! (`--test-threads=1`).
use concorde_gpu::{GpuBuffer, MetalContext, PendingBatch, Place, safety};
use concorde_superopt::bound::{self, Part};
use concorde_superopt::gpu_eval::*;
use concorde_superopt::gpu_run::{Job, Kernel, Run, Session, bytes, too_long, view};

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

/// The words a batch wrote, its counters, and what is left of the pool with the threads that ran out.
type Left = (Vec<u32>, Vec<u32>, Vec<u32>);

/// What a batch leaves.
fn outcome(
    s: &mut Session,
    kernel: Kernel,
    input: &[u8],
    vecs: &[u8],
    params: &[u8],
    n: usize,
    part: Part,
) -> Result<Left, String> {
    let out = match kernel {
        Kernel::Batch | Kernel::Super => 8192 * 4,
        Kernel::Print => n * 16,
        Kernel::Score => n * 8,
        Kernel::Mutate => part.threads * 16,
    };
    let (threads, cap, pool) = (part.threads, part.cap, part.pool);
    let job = Job { kernel, input, vecs, params, out, threads, cap, pool, check: None };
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

/// Mutations of three seeds, 4 for each number.
fn mutations(
    seed: u64,
    ty: u32,
    numbers: u32,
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
        n_cands: numbers,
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
    (seeds, vecs, p)
}

/// The threads for the mutations `m`, each doing `share` of a number's trials.
fn mutate_part(m: &(Vec<GpuSuperCand>, GpuSuperVecs, GpuStokeParams), share: u32) -> (GpuStokeParams, Part) {
    let p = m.2.divide(share, &m.1);
    (p, Part { threads: p.n_cands as usize, cap: p.cap, pool: u32::MAX })
}

/// The first vectors, all that the kernel gets from the search.
fn first_vecs(v: &GpuSuperVecs) -> GpuSuperVecs {
    GpuSuperVecs { n_vecs: v.n_vecs.min(N_FIRST_VECS as u32), ..*v }
}

/// The hits of mutations as the search hands them in: the kernel gets the first vectors, and the scoring kernel tries the
/// programs that are right on those on the others.
fn checked(s: &mut Session, m: &(Vec<GpuSuperCand>, GpuSuperVecs, GpuStokeParams)) -> Vec<GpuStokeHit> {
    let few = [first_vecs(&m.1)];
    let (p, part) = mutate_part(&(m.0.clone(), few[0], m.2), 2);
    let job = Job {
        kernel: Kernel::Mutate,
        input: bytes(&m.0),
        vecs: bytes(&few),
        params: bytes(std::slice::from_ref(&p)),
        out: p.room as usize * 4,
        threads: part.threads,
        cap: part.cap,
        pool: part.pool,
        check: Some(&m.1),
    };
    let t = s.submit(&job, part.threads).unwrap().expect("a free slot");
    s.collect(t, |s| s.hits()).unwrap()
}

/// What both sides find, program by program, however the trials are divided among threads, and the hits kept of it.
/// Returns how many were found.
fn mutate_both(
    gpu: &mut Option<Session>,
    twin: &mut Session,
    m: &(Vec<GpuSuperCand>, GpuSuperVecs, GpuStokeParams),
) -> usize {
    let (seeds, vecs, all) = m;
    let hits = stoke_mutate_score_cpu(seeds, vecs, all);
    let mut first = None;
    for share in [2, 1] {
        let (p, part) = mutate_part(m, share);
        let go = |s: &mut Session| {
            let vecs = bytes(std::slice::from_ref(vecs));
            let mut got = outcome(s, Kernel::Mutate, bytes(seeds), vecs, bytes(&[p]), part.threads, part).unwrap();
            got.0.truncate(p.room as usize);
            got
        };
        let cpu = go(twin);
        assert_eq!(found_hits(&cpu.0, seeds, vecs, &p), hits, "programs made again");
        if let Some(g) = gpu.as_mut() {
            assert_eq!(go(g), cpu, "share {share}");
        }
        assert_eq!(*first.get_or_insert_with(|| cpu.0.clone()), cpu.0, "share {share}");
    }
    // With the first vectors only, as the search has it: the same hits once those that are right are tried on the others.
    let few = first_vecs(vecs);
    let (p, part) = mutate_part(&(seeds.clone(), few, *all), 2);
    for s in std::iter::once(twin).chain(gpu) {
        let got = outcome(s, Kernel::Mutate, bytes(seeds), bytes(&[few]), bytes(&[p]), part.threads, part).unwrap();
        assert_eq!(found_hits(&got.0[..p.room as usize], seeds, vecs, &p), hits, "the first vectors");
        assert_eq!(checked(s, m), hits, "the scoring kernel tries them on the others");
    }
    first.unwrap().iter().filter(|w| **w != 0).count()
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
        hits += mutate_both(&mut g, &mut twin, &m);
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
        hits += mutate_both(&mut g, &mut twin, &m);
    }
    assert!(hits > 3000, "{hits}");
    print!("{}{}", twin.report(), g.map_or(String::new(), |g| g.report()));
}

/// A pool that runs dry is an error, whatever the kernel.
#[test]
fn empty_pools() {
    let (cands, vecs) = sample(77, 3, 500, 2, 32, 6);
    let [part] = bound::split(Kernel::Score, cands.iter().map(|c| bound::super_steps(c, &vecs).1), 1 << 18)[..] else {
        panic!()
    };
    let run = Run { n: 500, max_matches: 8192, cap: part.cap, pad: 0 };
    let m = mutations(78, 3, 200, 64, 6);
    let (p, full) = mutate_part(&m, 2);
    let mut sides = vec![Session::twin()];
    sides.extend(gpu());
    for s in &mut sides {
        let dry = |r: Result<Left, String>| assert!(r.is_err_and(|e| e.contains("out of fuel")));
        for kernel in [Kernel::Super, Kernel::Print, Kernel::Score] {
            for part in
                [Part { pool: part.pool / 2, ..part }, Part { pool: 1, ..part }, Part { cap: part.cap / 2, ..part }]
            {
                let run = Run { cap: part.cap, ..run };
                dry(outcome(s, kernel, bytes(&cands), bytes(std::slice::from_ref(&vecs)), bytes(&[run]), 500, part));
            }
        }
        for pool in [1, 1000] {
            let part = Part { pool, ..full };
            dry(outcome(s, Kernel::Mutate, bytes(&m.0), bytes(&[m.1]), bytes(&[p]), part.threads, part));
        }
    }
}

/// As many mutations as the search hands in at once take several command buffers, and those leave what the CPU version
/// finds in one go.
#[test]
fn mutations_in_parts() {
    let (mut g, mut twin) = (gpu(), Session::twin());
    let m = mutations(5, 3, 49_152, 64, 12);
    let (p, part) = mutate_part(&m, 2);
    let parts = part.threads.div_ceil(bound::room(Kernel::Mutate, p.cap)) as u64;
    assert!(parts > 1);
    assert!(mutate_both(&mut g, &mut twin, &m) > 1000);
    for s in std::iter::once(&twin).chain(&g) {
        assert!(s.used[Kernel::Mutate as usize].buffers >= parts);
    }
    if let Some(g) = &mut g {
        // What the search gets from the GPU: the time from handing a batch in until it is back.
        let few = (m.0.clone(), first_vecs(&m.1), m.2);
        let (p, part) = mutate_part(&few, 2);
        let parts = part.threads.div_ceil(bound::room(Kernel::Mutate, p.cap));
        let vecs = bytes(std::slice::from_ref(&few.1));
        let ms: Vec<_> = [(); 9]
            .map(|()| {
                let t = std::time::Instant::now();
                outcome(g, Kernel::Mutate, bytes(&m.0), vecs, bytes(&[p]), part.threads, part).unwrap();
                t.elapsed().as_secs_f64() * 1e3
            })
            .into();
        println!("{} candidates in {parts} command buffers: {}", m.2.n_cands * m.2.n_trials, times(&ms));
        let ms: Vec<_> = [(); 9]
            .map(|()| {
                let t = std::time::Instant::now();
                checked(g, &m);
                t.elapsed().as_secs_f64() * 1e3
            })
            .into();
        println!("with those that are right tried on the other vectors: {}", times(&ms));
    }
    print!("{}{}", twin.report(), g.map_or(String::new(), |g| g.report()));
}

/// Programs that are right on the first 16 vectors and wrong on others are no hits, and the right ones after them move up:
/// more of them than are tried at once take the scoring kernel several times.
#[test]
fn right_on_the_first_vectors_only() {
    let (mut g, mut twin) = (gpu(), Session::twin());
    let (mut again, mut wrong, mut most) = (0, 0, 0);
    for (seed, numbers) in [(0, 2048), (1, 2048), (2, 2048), (3, 2048), (3, 49_152)] {
        let mut m = mutations(seed, 3, numbers, 64, 6);
        // (In the first vectors every input is 0 or 1: many programs agree with the goal there.)
        let goal = m.0[2];
        for i in 0..N_FIRST_VECS {
            m.1.inputs[i].iter_mut().enumerate().for_each(|(k, x)| x.lo = (i >> (k % 4) & 1) as u64);
            m.1.expected[i] = value_of(&goal, &m.1, i);
        }
        let first = stoke_mutate_score_cpu(&m.0, &first_vecs(&m.1), &m.2);
        let hits = stoke_mutate_score_cpu(&m.0, &m.1, &m.2);
        for s in std::iter::once(&mut twin).chain(&mut g) {
            let before = s.used[Kernel::Score as usize];
            assert_eq!(checked(s, &m), hits, "seed {seed}");
            let now = s.used[Kernel::Score as usize];
            again += (now.buffers - before.buffers > 1) as usize;
            most = most.max(now.threads - before.threads);
        }
        let right = |h: &[GpuStokeHit]| h.iter().filter(|h| h.vec_mismatches == 0).count();
        wrong += (right(&first) > right(&hits)) as usize;
        println!("seed {seed}: {} right on the first vectors, {} on all", right(&first), right(&hits));
    }
    assert!(again > 0 && wrong > 0 && most > Found::MOST as u64, "{most}");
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

/// Waits while another process has the GPU, as long as the session has a batch that waits for that.
fn when_free(g: &mut Session) {
    while g.kept_out() {
        assert!(concorde_gpu::wait_for_lock(None));
        g.pump();
        concorde_gpu::release_lock_when_idle();
    }
}

/// The places on the GPU are the process's: while others have both, a session's batch waits, and the CPU does it in the
/// end. Nothing fails, and the next batch goes to the GPU again, beside another session's.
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
        check: None,
    };
    let right = score_super_batch_cpu(&cands, &vecs);
    let end = |s: &mut Session, t| {
        let got = s.collect(t, |s| view::<GpuScore>(&s.out, 64).to_vec()).unwrap();
        assert_eq!(got, right);
        s.used[Kernel::Score as usize].cpu
    };
    let both = [(); 2].map(|()| Place::take().expect("a free place"));
    let waits = b.submit(&job, 64).unwrap().unwrap();
    assert_eq!((b.on_gpu(), b.kept_out()), (0, false));
    assert_eq!(end(&mut b, waits), 1, "no place");
    drop(both);
    let first = [(); 2].map(|()| a.submit(&job, 64).unwrap().unwrap());
    first.into_iter().for_each(|t| assert_eq!(end(&mut a, t), 0));
    let next = b.submit(&job, 64).unwrap().unwrap();
    assert_eq!(end(&mut b, next), 1, "on the GPU again");
}

/// Batches whose work together is over the bound of one command buffer take turns.
#[test]
fn large_batches_take_turns() {
    let Some(mut g) = gpu() else { return };
    let (cands, vecs) = sample(78, 3, 1024, 8, 64, 24);
    let cap = cands.iter().map(|c| bound::super_steps(c, &vecs).1).max().unwrap();
    let run = Run { n: 1024, max_matches: 8192, cap, pad: 0 };
    let job = Job {
        kernel: Kernel::Score,
        input: bytes(&cands),
        vecs: bytes(std::slice::from_ref(&vecs)),
        params: bytes(std::slice::from_ref(&run)),
        out: 1024 * 8,
        threads: 1024,
        cap,
        pool: 1024 * cap,
        check: None,
    };
    assert!(bound::DELAY_MS + 2.0 * bound::work_ms(Kernel::Score, cap, 1024) > bound::MS);
    let tickets = [(); 4].map(|()| {
        let t = g.submit(&job, 1024).unwrap().unwrap();
        when_free(&mut g);
        assert_eq!(g.on_gpu(), 1);
        t
    });
    let right = score_super_batch_cpu(&cands, &vecs);
    for t in tickets {
        assert_eq!(g.collect(t, |s| view::<GpuScore>(&s.out, 1024).to_vec()).unwrap(), right);
        assert!(g.on_gpu() <= 1);
    }
}

/// Chains of plain fills, to tell what a kernel takes from what the machine adds to any command buffer.
struct Fills {
    ctx: MetalContext,
    out: GpuBuffer<u32>,
}

impl Fills {
    const WORDS: usize = 1 << 20;
    /// The most fills of a chain, and the worst case of one: a step a thread.
    const MOST: usize = 100;

    fn worst(n: usize) -> f64 {
        n as f64 * safety::worst_ms(Self::WORDS as u64, 1, 1, 0, safety::STEP_NS)
    }

    fn new() -> Self {
        let mut ctx = MetalContext::empty().unwrap();
        concorde_gpu::ops::register(&mut ctx).unwrap();
        let out = ctx.alloc_zeroed(Self::WORDS).unwrap();
        Fills { ctx, out }
    }

    fn commit(&self, n: usize) -> PendingBatch {
        safety::check_budget("fills", Self::worst(n)).unwrap();
        let batch = self.ctx.begin_batch().unwrap();
        for i in 0..n {
            concorde_gpu::ops::encode_fill_u32(&self.ctx, &batch, &self.out, Self::WORDS, i as u32).unwrap();
        }
        batch.commit_queued(Place::take().expect("a free place"), || {})
    }
}

/// The times of one kind of command buffer, each after a pause: the median, the slowest, and how many came late.
fn times(v: &[f64]) -> String {
    let m = median(v);
    let late = v.iter().filter(|t| **t > m + 1.0).count();
    format!("{m:.2}, slowest {:.2}, {late} of {} over 1 ms later", v.iter().copied().fold(0.0, f64::max), v.len())
}

/// As many whole threadgroups as `ms` of calculated work allow when a thread may take `cap` steps, at least 1,024 threads.
fn threads_for(k: Kernel, cap: u32, ms: f64) -> usize {
    let most = ms.min(bound::MS - bound::DELAY_MS);
    (1024..).step_by(k.group()).take_while(|&n| n == 1024 || bound::work_ms(k, cap, n) <= most).last().unwrap()
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// What a series measures: one program for all threads, 64 slow ones, or those with few steps on full cores.
#[derive(Clone, Copy, PartialEq)]
enum Rows {
    Same,
    Differ,
    Full,
}

/// What a command buffer costs besides its steps, and what a step costs: a few sizes, each 20 times by itself after a
/// pause (0.1 s), in turn with a chain of fills of about the same length; then, if that kept the rule, 20 times two at
/// once. Two command buffers that share nothing they write to run side by side, and each one's time then holds the
/// other's work: a pair is compared with the longest thread and the steps of both. The first run of each kernel counts
/// apart. A command buffer over the limit of `gpu_run::too_long` ends it.
fn series(rows: Rows) {
    let differ = rows != Rows::Same;
    let mut g = gpu();
    let fills = g.is_some().then(Fills::new);
    let check = |what: &str, ms: f64, work: f64| {
        assert!(!too_long(ms, work), "TOO LONG: {what}: {ms:.2} ms, work at most {work:.2}");
        ms
    };
    let one_fill = fills.as_ref().map(|f| {
        let ms = [(); 5].map(|()| check("fills", f.commit(20).wait().unwrap(), Fills::worst(20)));
        println!("20 fills, five times: {ms:.2?} ms");
        median(&ms) / 20.0
    });
    // One row of the table a process, so that the GPU is not kept from others for long: `CLOCK=score,2` is the third.
    let wanted = std::env::var("CLOCK").ok();
    let skip = |k: &str, i: usize| wanted.as_ref().is_some_and(|w| *w != format!("{k},{i}"));
    // (Of each size: the steps that count, and the median by itself.)
    let mut points: Vec<(Kernel, f64, f64)> = vec![];
    let mut row = |k: Kernel, input: &[u8], vecs: &[u8], params: &[u8], out: usize, part: Part| {
        let (threads, cap, pool) = (part.threads, part.cap, part.pool);
        let job = Job { kernel: k, input, vecs, params, out, threads, cap, pool, check: None };
        let mut twin = Session::twin();
        let t = twin.submit(&job, part.threads).unwrap().unwrap();
        twin.collect(t, |_| ()).unwrap();
        let (most, steps) = (twin.most[k as usize], twin.used[k as usize].steps);
        let work = bound::work_ms(k, part.cap, part.threads);
        println!(
            "{}: work at most {work:.2} ms, {} threads of at most {} steps, the longest took {most}, together {steps}",
            k.name(),
            part.threads,
            part.cap,
        );
        let (Some(g), Some(fills), Some(one_fill)) = (g.as_mut(), &fills, one_fill) else { return };
        let mut run = |n: usize| {
            let mut tickets = vec![];
            (0..n).for_each(|_| tickets.push(g.submit(&job, part.threads).unwrap().unwrap()));
            tickets.into_iter().map(|t| check(k.name(), g.collect(t, |s| s.ms).unwrap(), work)).collect::<Vec<_>>()
        };
        if points.iter().all(|p| p.0 != k) {
            println!("  first run: {:.2} ms", run(1)[0]);
        }
        let n_fills = ((run(1)[0] / one_fill) as usize).clamp(1, Fills::MOST);
        let pause = || std::thread::sleep(std::time::Duration::from_millis(100));
        let (mut own, mut control) = (vec![], vec![]);
        for _ in 0..20 {
            pause();
            own.extend(run(1));
            pause();
            control.push(check("fills", fills.commit(n_fills).wait().unwrap(), Fills::worst(n_fills)));
        }
        println!("  alone: {}\n  {n_fills} fills: {}", times(&own), times(&control));
        // (The longest thread decides the mutations' time, all steps together that of the others.)
        points.push((k, if k == Kernel::Mutate || differ { most as f64 } else { steps as f64 }, median(&own)));
        // What a step is charged is confirmed if there is a fifth to spare, by the steps the longest thread took.
        let holds = |what: &str, ms: f64, work: f64| {
            println!(
                "  {what}: {:.0} % of the {work:.2} ms its steps are charged, {:.2} us a step of the longest thread",
                ms / work * 100.0,
                ms * 1e3 / most as f64
            );
            assert!(!differ || ms < work * 0.8, "TOO LONG: over four fifths of what the steps are charged");
        };
        holds("alone", median(&own), bound::work_ms(k, most, part.threads));
        if rows == Rows::Full {
            return;
        }
        // (Two at once only as far as both fit the bound of one.)
        if bound::DELAY_MS + 2.0 * work > bound::MS {
            return println!("  no pairs: two are over {:.0} ms", bound::MS);
        }
        let pairs: Vec<f64> = (0..20)
            .map(|_| {
                pause();
                run(2).into_iter().fold(0.0, f64::max)
            })
            .collect();
        println!("  the longer of two at once: {}", times(&pairs));
        holds("two at once", median(&pairs), bound::work_ms(k, most, 2 * part.threads));
    };
    let slow = [9, 10, 11, 12, 13, 14, 53, 54, 55, 57, 59, 60, 61, 62, 63, 82, 83];
    if rows == Rows::Full {
        // Few steps a thread, so that full cores take little time: whole threadgroups for every one of 20 cores.
        for (i, groups) in [3, 4, 5, 6].into_iter().enumerate() {
            if !skip("mutate", i) {
                let (seeds, vecs, p, part) = slow_mutations(&slow, 64, 2, 8, 12, |_| groups * 20 * 128);
                row(Kernel::Mutate, bytes(&seeds), bytes(&[vecs]), bytes(&[p]), p.room as usize * 4, part);
            }
        }
        for (i, groups) in [1, 2, 3].into_iter().enumerate() {
            if !skip("score", i) {
                let (cands, vecs, run, part) = slow_programs(&slow, 12, |_| groups * 20 * 256);
                row(Kernel::Score, bytes(&cands), bytes(&[vecs]), bytes(&[run]), part.threads * 8, part);
            }
        }
        return;
    }
    // Trials, vectors, and how much work (ms) the threads are to fill.
    let sizes: &[(u32, u32, f64)] =
        &[(1, 12, 3.5), (1, 38, 8.5), (2, 38, 17.0), (2, 64, 28.0), (2, 64, 99.0)][..if differ { 5 } else { 3 }];
    for (i, &(n_trials, n_vecs, ms)) in sizes.iter().enumerate() {
        if skip("mutate", i) {
            continue;
        }
        let ops = if differ { &slow[..] } else { &[] };
        let threads = |cap| threads_for(Kernel::Mutate, cap, ms);
        let (seeds, vecs, p, part) = slow_mutations(ops, if differ { 64 } else { 1 }, n_trials, n_vecs, 16, threads);
        row(Kernel::Mutate, bytes(&seeds), bytes(&[vecs]), bytes(&[p]), p.room as usize * 4, part);
    }
    for (i, &(_, _, ms)) in sizes.iter().enumerate().filter(|_| differ) {
        if skip("score", i) {
            continue;
        }
        // (The first three sizes by the number of vectors.)
        let threads = |cap| threads_for(Kernel::Score, cap, ms);
        let (cands, vecs, run, part) = slow_programs(&slow, [9, 26, 52, 64, 64][i], threads);
        row(Kernel::Score, bytes(&cands), bytes(&[vecs]), bytes(&[run]), part.threads * 8, part);
    }
    // Few threads, so that the longest decides, with a quarter of the vectors and with all: the difference is the cost of
    // its steps, without what every command buffer takes.
    for (i, n_vecs) in [16, 64].into_iter().enumerate() {
        if !differ || skip("few", i) {
            continue;
        }
        let (mut cands, mut v) = legacy(8, 3, 1024);
        v.n_vecs = n_vecs;
        cands.iter_mut().for_each(|c| {
            c.header = 8 | 10 << 8;
            c.insts[7] = GpuInst { word0: 6 | 1 << 16, imm: 0 };
        });
        let part = bound::split(Kernel::Batch, cands.iter().map(|c| bound::batch_steps(c, &v).1), 1024)[0];
        let run = Run { n: 1024, max_matches: 8192, cap: part.cap, pad: 0 };
        row(Kernel::Batch, bytes(&cands), bytes(&[v]), bytes(&[run]), 8192 * 4, part);
    }
    for (i, &(_, _, ms)) in sizes.iter().enumerate() {
        if skip("batch", i) {
            continue;
        }
        let (cands, v) = legacy(8, 3, 1 << 17);
        let most = cands.iter().map(|c| bound::batch_steps(c, &v).1).max().unwrap();
        let threads = threads_for(Kernel::Batch, most, ms).min(cands.len());
        let part = bound::split(Kernel::Batch, cands.iter().map(|c| bound::batch_steps(c, &v).1), threads)[0];
        let run = Run { n: part.threads as u32, max_matches: 8192, cap: part.cap, pad: 0 };
        row(Kernel::Batch, bytes(&cands[..part.threads]), bytes(&[v]), bytes(&[run]), 8192 * 4, part);
    }
    // The line through the medians (least squares).
    for k in [Kernel::Mutate, Kernel::Batch] {
        let of: Vec<_> = points.iter().filter(|p| p.0 == k).collect();
        if of.len() < 2 {
            continue;
        }
        let n = of.len() as f64;
        let (mx, my) = (of.iter().map(|p| p.1).sum::<f64>() / n, of.iter().map(|p| p.2).sum::<f64>() / n);
        let slope = of.iter().map(|p| (p.1 - mx) * (p.2 - my)).sum::<f64>()
            / of.iter().map(|p| (p.1 - mx) * (p.1 - mx)).sum::<f64>();
        println!(
            "{}: {:.2} ms + {:.3} ns a step ({})",
            k.name(),
            my - slope * mx,
            slope * 1e6,
            if k == Kernel::Mutate || differ { "of the longest thread" } else { "of all together" },
        );
    }
}

/// Mutations of `n_seeds` programs of `n_ops` instructions, all of `ops` if there are any, that look at every vector: an
/// input is the result, whatever becomes of the instructions. `threads` by the steps of the longest.
fn slow_mutations(
    ops: &[u32],
    n_seeds: usize,
    n_trials: u32,
    n_vecs: u32,
    n_ops: u32,
    threads: impl Fn(u32) -> usize,
) -> (Vec<GpuSuperCand>, GpuSuperVecs, GpuStokeParams, Part) {
    let mut r = Rng(9);
    let (_, _, mut p) = mutations(4, 3, 1024, 64, 16);
    let copy = GpuSuperInst { word0: 2, imm: 0 };
    let input = GpuSuperCand { header: 1 | 4 << 8, insts: [copy; 24], pad: 0 };
    let vecs = vectors(&mut r, 3, 4, n_vecs, |_| input);
    let mut seeds = vec![GpuSuperCand { header: n_ops, ..input }; n_seeds];
    for s in &mut seeds {
        for k in 0..n_ops as usize {
            s.insts[k] = program(&mut r, 3, 4 + k as u32, 1).insts[0];
            if !ops.is_empty() {
                s.insts[k].word0 = s.insts[k].word0 & !0xff | ops[r.below(ops.len() as u32) as usize];
            }
        }
    }
    if !ops.is_empty() {
        p.palette.iter_mut().for_each(|o| *o = ops[r.below(ops.len() as u32) as usize]);
    }
    (p.max_ops, p.target_max_words, p.max_keep_dist) = (n_ops, n_ops, u32::MAX);
    (p.n_seeds, p.n_trials) = (n_seeds as u32, n_trials);
    // (One thread a number.)
    p.n_cands = threads(p.divide(2, &vecs).cap) as u32;
    let p = p.divide(2, &vecs);
    let part = Part { threads: p.n_cands as usize, cap: p.cap, pool: u32::MAX };
    assert!(p.shares() == 1 && part.threads <= bound::room(Kernel::Mutate, p.cap), "one command buffer");
    (seeds, vecs, p, part)
}

/// 64 programs of 24 instructions of `ops`, over and over.
fn slow_programs(
    ops: &[u32],
    n_vecs: u32,
    threads: impl Fn(u32) -> usize,
) -> (Vec<GpuSuperCand>, GpuSuperVecs, Run, Part) {
    let mut r = Rng(5);
    let copy = GpuSuperInst { word0: 2, imm: 0 };
    let input = GpuSuperCand { header: 1 | 8 << 8, insts: [copy; 24], pad: 0 };
    let vecs = vectors(&mut r, 3, 8, n_vecs, |_| input);
    let some: Vec<_> = (0..64)
        .map(|_| {
            let mut c = GpuSuperCand { header: 24 | 31 << 8, ..input };
            for k in 0..23 {
                c.insts[k] = program(&mut r, 3, 8 + k as u32, 1).insts[0];
                c.insts[k].word0 = c.insts[k].word0 & !0xff | ops[r.below(ops.len() as u32) as usize];
            }
            c
        })
        .collect();
    let cap = bound::super_steps(&some[0], &vecs).1;
    let n = threads(cap);
    let cands: Vec<_> = some.iter().cycle().take(n).copied().collect();
    let run = Run { n: n as u32, max_matches: 8192, cap, pad: 0 };
    (cands, vecs, run, Part { threads: n, cap, pool: n as u32 * cap })
}

/// The mutations start from one program, so that threads side by side do nearly the same: up to 17 ms of work. Not a
/// test: `CONCORDE_SUPEROPT_GPU=1 CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-superopt --test kernels
/// clock_same -- --ignored --nocapture`.
#[test]
#[ignore = "measures"]
fn clock_same() {
    series(Rows::Same);
}

/// 64 different programs of the slowest instructions, so that threads side by side differ as much as they can: up to a
/// full command buffer. It confirms what a step is charged (docs/GPU-SAFETY.md). Not a test, and only for whoever has
/// asked: such inputs are the worst for the machine. Each row in a process of its own (`CLOCK=few,0`, `few,1`,
/// `batch,0` to `batch,4`, `score,0` to `score,4`, `mutate,0` to `mutate,4`), with pauses between them.
#[test]
#[ignore = "measures"]
fn clock_differ() {
    series(Rows::Differ);
}

/// The same programs on fuller cores, with few steps a thread: 12, 16, 20 and 24 SIMD groups a core for the mutations,
/// 8, 16 and 24 for the scores (docs/GPU-SAFETY.md). Not a test; `CLOCK=mutate,0` to `mutate,3`, `score,0` to `score,2`.
#[test]
#[ignore = "measures"]
fn clock_full() {
    series(Rows::Full);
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
        let mut steps = 0;
        for _ in 0..5 {
            let before = g.used[k as usize];
            outcome(&mut g, k, input, vecs, params, part.threads, part).unwrap();
            let now = g.used[k as usize];
            let n = now.buffers - before.buffers;
            steps = (now.steps - before.steps) / n;
            ms.push((now.ms - before.ms) / n as f64);
            assert!(now.longest < 100.0, "{k:?} {what}: {} ms", now.longest);
        }
        ms.sort_by(f64::total_cmp);
        // (Mutations can take several command buffers: the time of one.)
        let threads = part.threads.min(bound::room(k, part.cap));
        let model = bound::ms(k, part.cap, threads);
        println!(
            "{:28} {what:14} {:>7} {:>7} {steps:>10} {:>8.2} {:>8.2} {model:>8.2} {:>8.0}",
            k.name(),
            threads,
            part.cap,
            ms[2],
            ms[4],
            ms[2] * 1e6 / part.cap as f64,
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
                p.n_seeds = 64;
            }
            let (p, part) = mutate_part(&(vec![], vecs, p), 2);
            row(Kernel::Mutate, what, part, bytes(&seeds), bytes(std::slice::from_ref(&vecs)), bytes(&[p]));
        }
    }
}
