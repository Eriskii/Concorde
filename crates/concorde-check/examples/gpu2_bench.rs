//! The gpu2 kernels on a real build's workloads (`docs/GPU-FIRST.md`, "Measured"): each operation as today's checker
//! does it (one thread, and on 16 threads the way the workers do), the kernel-shaped twin on 1 and 16 threads, and the
//! GPU; every result compared.
//!
//! ```text
//! CONCORDE_ENV_TABLE=first CONCORDE_GPU2_DUMP=target/gpu2/std target/release/concorde build hello.rs -o /tmp/h
//! cargo run --release -p concorde-check --example gpu2_bench -- target/gpu2/std [--gpu] [--runs N] [--only intern|probe]
//! ```
//!
//! Without `--gpu` only the CPU runs (rule 0: the twin's measured maxima set the kernels' fuel).

use concorde_check::gpu2::file::Sections;
use concorde_check::gpu2::{dump, intern, probe};
use concorde_ty::interner::TyView;
use concorde_ty::solve_cpu::Tcx;
use std::time::Instant;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn med(mut v: Vec<f64>) -> String {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        return "-".into();
    }
    format!("median {:.2} (min {:.2}, max {:.2}, {} runs)", v[v.len() / 2], v[0], v[v.len() - 1], v.len())
}

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).cloned()
}

fn main() {
    let dir = std::env::args().nth(1).expect("dump directory");
    let gpu = std::env::args().any(|a| a == "--gpu");
    let runs: usize = arg("--runs").and_then(|v| v.parse().ok()).unwrap_or(7);
    let only = arg("--only");
    if only.as_deref() != Some("probe") {
        bench_intern(&dir, gpu, runs);
    }
    if only.as_deref() != Some("intern") {
        bench_probe(&dir, gpu, runs);
    }
}

fn bench_intern(dir: &str, gpu: bool, runs: usize) {
    let s = Sections::read(&std::path::Path::new(dir).join("intern.bin")).unwrap();
    let ents = dump::get_ents(&s, "base_ents").unwrap();
    let pool = s.get("base_pool").unwrap().to_vec();
    let req = dump::get_requests(&s).unwrap();
    let base = intern::Base::new(&ents, &pool);
    let base_tcx = Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types: ents.len() }, pool.len());
    let nl = req.levels();
    let mut per_level = vec![0usize; nl as usize];
    for &l in &req.level {
        per_level[l as usize] += 1;
    }
    let max_len = req.len.iter().max().copied().unwrap_or(0);
    let bodies = req.body_ranges();
    println!(
        "[intern] {} requests ({} types, {} lists), {} words, max {} words, {} levels {:?}, {} bodies; base {} types, {} \
         lists, pool {}",
        req.n(),
        req.kind.iter().filter(|&&k| k == intern::KIND_TY).count(),
        req.kind.iter().filter(|&&k| k == intern::KIND_LIST).count(),
        req.words.len(),
        max_len,
        nl,
        per_level,
        bodies.len(),
        ents.len(),
        base.lists.len(),
        pool.len()
    );
    // Today, one interner: every request in order through `Tcx::mk` / `intern_list`.
    let want = intern::replay_out(&req, &base_tcx);
    println!("[intern] today's interner: {} new types, {} new pool words", want.new_ents.len(), want.new_pool.len());
    let mut t_one = vec![];
    for _ in 0..runs {
        let mut tcx = base_tcx.clone();
        let mut ids = vec![0u32; req.n()];
        let t = Instant::now();
        intern::replay(&req, &mut tcx, 0..req.n(), &mut ids);
        t_one.push(ms(t));
    }
    println!("[intern] today, 1 thread, 1 interner: {} ms", med(t_one));
    // Today on 16 threads: chunks of 64 bodies dealt round robin, each worker interning into its own copy of the base
    // (the copy counted separately; the export and import after it not done here).
    let threads = 16;
    let chunks: Vec<std::ops::Range<usize>> = bodies.chunks(64).map(|c| c[0].start..c[c.len() - 1].end).collect();
    let (mut t16, mut t16c) = (vec![], vec![]);
    for _ in 0..runs {
        let t = Instant::now();
        let copy_ms: Vec<f64> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|w| {
                    let (chunks, req, base_tcx) = (&chunks, &req, &base_tcx);
                    sc.spawn(move || {
                        let tc = Instant::now();
                        let mut tcx = base_tcx.clone();
                        let c = ms(tc);
                        let mut ids = vec![0u32; req.n()];
                        for r in chunks.iter().skip(w).step_by(threads) {
                            intern::replay(req, &mut tcx, r.clone(), &mut ids);
                        }
                        c
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        t16.push(ms(t));
        t16c.push(copy_ms.iter().sum::<f64>() / threads as f64);
    }
    println!("[intern] today, 16 workers with their own copies: wall {} ms; a copy {} ms", med(t16), med(t16c));
    // The twin, kernel-shaped, on 1 and 16 threads.
    let bits = (2 * (ents.len() + base.lists.len() + req.n())).next_power_of_two().trailing_zeros().max(10);
    let (order, off) = req.level_order();
    for threads in [1usize, 16] {
        let mut tt = vec![];
        for i in 0..runs {
            let tw = intern::Twin::new(&req, &base, bits);
            let t = Instant::now();
            let out = tw.run(threads, &order, &off);
            tt.push(ms(t));
            if i == 0 {
                assert_eq!(out.status, 0, "twin status");
                let same = out == want;
                println!(
                    "[intern] twin on {threads} threads equals today's interner: {same} (steps {}, most per request \
                     {})",
                    tw.steps.load(std::sync::atomic::Ordering::Relaxed),
                    tw.max_steps.load(std::sync::atomic::Ordering::Relaxed)
                );
                assert!(same, "twin differs from Tcx replay");
            }
        }
        println!("[intern] twin, {threads} threads (table of 2^{bits}): {} ms", med(tt));
    }
    if gpu {
        intern_gpu(&req, &base, &want, runs);
    }
}

fn intern_gpu(req: &intern::Requests, base: &intern::Base, want: &intern::Out, runs: usize) {
    use concorde_check::gpu2::intern_metal::InternGpu;
    let mut g = InternGpu::new().expect("gpu");
    let mut walls = vec![];
    let mut gpus = vec![];
    for i in 0..runs {
        let t = Instant::now();
        let (out, rep) = g.run(req, base).expect("gpu run");
        walls.push(ms(t));
        gpus.push(rep.gpu_ms);
        if i == 0 {
            println!("[intern] GPU: {rep:?}");
            let same = &out == want;
            println!("[intern] GPU equals today's interner and the twin: {same}");
            assert!(same, "GPU differs");
        }
    }
    println!("[intern] GPU, GPU time (sum over its command buffers): {} ms", med(gpus));
    println!("[intern] GPU, wall (upload, encode, wait, read back): {} ms", med(walls));
}

fn bench_probe(dir: &str, gpu: bool, runs: usize) {
    let s = Sections::read(&std::path::Path::new(dir).join("probe.bin")).unwrap();
    let d = probe::ProbeData::load(&s).unwrap();
    let n = d.n();
    let fl = |f: u32| d.flags.iter().filter(|&&x| x & f != 0).count();
    println!(
        "[probe] {n} method calls ({} infer, {} no receiver, {} with a parameter step); deref table {}, inherent keys {}, \
         names {}, scope words {}",
        fl(probe::flag::INFER),
        fl(probe::flag::BAD_RECV),
        fl(probe::flag::PARAM_STEP),
        d.dr_ty.len(),
        d.ih_simp.len(),
        d.mb_name.len(),
        d.scope.len()
    );
    // Today's structures, one thread, then 16.
    let maps = probe::Maps::new(&d);
    let tcx0 = Tcx::from_view(TyView { ents: &d.ents, pool: &d.pool, n_types: d.ents.len() }, d.pool.len());
    let mut want = vec![];
    {
        let mut tcx = tcx0.clone();
        for p in 0..n {
            want.push(probe::reference(&d, &maps, &mut tcx, p));
        }
    }
    let mut t1 = vec![];
    for _ in 0..runs {
        let mut tcx = tcx0.clone();
        let t = Instant::now();
        for p in 0..n {
            std::hint::black_box(probe::reference(&d, &maps, &mut tcx, p));
        }
        t1.push(ms(t));
    }
    println!("[probe] today's structures, 1 thread: {} ms", med(t1));
    // 16 threads, calls dealt round robin; each thread's interner copy is made before the clock starts.
    let par = |f: &(dyn Fn(usize, &mut Tcx) + Sync), copy: bool| -> f64 {
        let empty = || Tcx::from_view(TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let mut copies: Vec<Tcx> = (0..16).map(|_| if copy { tcx0.clone() } else { empty() }).collect();
        let t = Instant::now();
        std::thread::scope(|sc| {
            for (w, tcx) in copies.iter_mut().enumerate() {
                sc.spawn(move || {
                    let mut p = w;
                    while p < n {
                        f(p, tcx);
                        p += 16;
                    }
                });
            }
        });
        ms(t)
    };
    let t16: Vec<f64> = (0..runs)
        .map(|_| par(&|p, tcx| drop(std::hint::black_box(probe::reference(&d, &maps, tcx, p))), true))
        .collect();
    println!("[probe] today's structures, 16 threads (interner copies made before): {} ms", med(t16));
    // The twin.
    let mut got = vec![];
    for p in 0..n {
        got.push(probe::decide(&d, p));
    }
    report_probe(&d, &want, &got);
    let mut tw1 = vec![];
    for _ in 0..runs {
        let t = Instant::now();
        for p in 0..n {
            std::hint::black_box(probe::decide(&d, p));
        }
        tw1.push(ms(t));
    }
    println!("[probe] twin, 1 thread: {} ms", med(tw1));
    let tw16: Vec<f64> =
        (0..runs).map(|_| par(&|p, _| drop(std::hint::black_box(probe::decide(&d, p))), false)).collect();
    println!("[probe] twin, 16 threads: {} ms", med(tw16));
    let max_tests = got.iter().map(|x| x.tests).max().unwrap_or(0);
    let sum_tests: u64 = got.iter().map(|x| x.tests as u64).sum();
    println!("[probe] twin matcher steps: {sum_tests} in all, at most {max_tests} for one call");
    if gpu {
        probe_gpu(&d, &got, runs);
    }
}

/// Twin against today's structures, and both against today's pick.
fn report_probe(d: &probe::ProbeData, want: &[probe::Decision], got: &[probe::Decision]) {
    use probe::st;
    let n = d.n();
    let key = |x: &probe::Decision| (x.status, x.step, x.mode, x.item, x.n_inh, x.n_tc, x.n_hits, x.hits.clone());
    let mut differ = 0;
    let mut cpu_only = 0;
    for p in 0..n {
        if got[p].status == st::CPU && want[p].status != st::CPU {
            cpu_only += 1;
            continue;
        }
        if key(&got[p]) != key(&want[p]) || (got[p].status != st::CPU && got[p].chain != want[p].chain) {
            differ += 1;
            if differ <= 5 {
                eprintln!("[probe] call {p}: twin {:?} today's structures {:?}", got[p], want[p]);
            }
        }
    }
    println!("[probe] twin against today's structures: {differ} differ, {cpu_only} more left to the CPU by the twin");
    let count = |s: u32| got.iter().filter(|x| x.status == s).count();
    println!(
        "[probe] twin decisions: inherent {} ({:.1}%), solver goals {} ({:.1}%), none {}, CPU {}",
        count(st::INH),
        100.0 * count(st::INH) as f64 / n as f64,
        count(st::NEED),
        100.0 * count(st::NEED) as f64 / n as f64,
        count(st::NONE),
        count(st::CPU)
    );
    // Against today's pick.
    let (mut inh_ok, mut inh_bad, mut need_in, mut need_one, mut need_out, mut none_pick) = (0, 0, 0, 0, 0, 0);
    for (g, &pick) in got.iter().zip(&d.pick) {
        match g.status {
            st::INH if g.item == pick => inh_ok += 1,
            st::INH => inh_bad += 1,
            st::NEED => {
                if g.hits.iter().any(|h| h.1 == pick) {
                    need_in += 1;
                    if g.n_hits == 1 {
                        need_one += 1;
                    }
                } else {
                    need_out += 1;
                }
            }
            st::NONE if pick != u32::MAX => none_pick += 1,
            _ => {}
        }
    }
    println!(
        "[probe] against today's pick: inherent same {inh_ok}, other {inh_bad}; solver goals holding the pick \
         {need_in} (a single goal {need_one}), not holding it {need_out}; no candidate but a pick {none_pick}"
    );
    // Why a decision misses today's pick: a parameter step (today's `param_cands`), several trait goals at the
    // position (today's evaluation may reject them all and go on), or neither.
    let (mut miss_param, mut miss_multi, mut miss_other) = (0, 0, 0);
    for ((g, &pick), &fl) in got.iter().zip(&d.pick).zip(&d.flags) {
        let miss = match g.status {
            st::INH => g.item != pick,
            st::NEED => !g.hits.iter().any(|h| h.1 == pick),
            _ => false,
        };
        if !miss {
            continue;
        }
        if fl & probe::flag::PARAM_STEP != 0 {
            miss_param += 1;
        } else if g.n_hits > 1 {
            miss_multi += 1;
        } else {
            miss_other += 1;
        }
    }
    println!(
        "[probe] decisions that miss today's pick: {miss_param} with a parameter step, {miss_multi} with several goals, \
         {miss_other} other (a goal the solver rejects, then a later position)"
    );
    // The goals the solver gets from the calls that need it, build-wide: one per (env, trait, step, mode).
    let mut goals: Vec<(u32, u32, u32, u32)> = vec![];
    let mut asked = 0usize;
    for (g, &env) in got.iter().zip(&d.env) {
        if g.status == st::NEED {
            for h in &g.hits {
                goals.push((env, h.0, g.chain[g.step as usize], g.mode));
                asked += 1;
            }
        }
    }
    goals.sort_unstable();
    goals.dedup();
    let mut steps: Vec<(u32, u32)> = vec![];
    for p in 0..n {
        let c = &d.chain[d.chain_off[p] as usize..d.chain_off[p + 1] as usize];
        steps.extend(c.iter().skip(1).map(|&t| (d.env[p], t)));
    }
    let deref_asked = steps.len();
    steps.sort_unstable();
    steps.dedup();
    println!(
        "[probe] trait goals asked by the calls that need the solver: {asked}, distinct build-wide {}; deref steps {}, \
         distinct (env, type) {}",
        goals.len(),
        deref_asked,
        steps.len()
    );
}

fn probe_gpu(d: &probe::ProbeData, want: &[probe::Decision], runs: usize) {
    use concorde_check::gpu2::probe_metal::ProbeGpu;
    let mut g = ProbeGpu::new(d).expect("gpu");
    let (mut walls, mut gpus) = (vec![], vec![]);
    for i in 0..runs {
        let t = Instant::now();
        let (got, rep) = g.run(d).expect("gpu run");
        walls.push(ms(t));
        gpus.push(rep.gpu_ms);
        if i == 0 {
            println!("[probe] GPU: {rep:?}");
            let differ = (0..d.n()).filter(|&p| got[p] != want[p]).count();
            for p in (0..d.n()).filter(|&p| got[p] != want[p]).take(5) {
                eprintln!("[probe] call {p}: GPU {:?} twin {:?}", got[p], want[p]);
            }
            println!("[probe] GPU against the twin: {differ} of {} differ", d.n());
            assert_eq!(differ, 0, "GPU differs from the twin");
        }
    }
    println!("[probe] GPU, GPU time: {} ms", med(gpus));
    println!("[probe] GPU, wall (encode, wait, read back): {} ms", med(walls));
}
