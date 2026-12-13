//! Bitset dataflow (slot liveness) for every std function, on every unit: `cargo run --release -p concorde-exotic
//! --example exotic_flow -- MODULE.dump [stats|cpu]...`.

use concorde_exotic::flow::{Ops, Problems, build, solve_all, solve_all_mt, solve_jacobi};
use concorde_hw::util::median;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|s| s.as_str()) == Some("tiny") {
        return tiny();
    }
    let path = args.first().expect("the module dump");
    let want = |s: &str| args.len() == 1 || args.iter().any(|a| a == s);
    let args: Vec<String> = args.clone();
    let t = Instant::now();
    let m = Ops::load(std::path::Path::new(path)).expect("dump");
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut builds = vec![];
    let mut p = build(&m);
    for _ in 0..3 {
        let t = Instant::now();
        p = build(&m);
        builds.push(t.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "{} ops, {} functions, {} blocks, {} edges ({} out of their function); read {load_ms:.0} ms; problems built in {:.1} ms (one thread, median of 3)",
        m.len(),
        p.funcs.len(),
        p.blocks(),
        p.succ.len(),
        p.outside,
        median(&builds)
    );
    if want("stats") {
        stats(&p);
    }
    if want("cpu") {
        cpu(&p);
    }
    if want("classes") {
        classes(&p);
    }
    if want("gpu") {
        gpu(&p);
    }
    if let Some(i) = args.iter().position(|a| a == "cpuloop") {
        // One thread solving every function over and over (the CPU control of `tools/overlap.py`).
        let secs: f64 = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(60.0);
        let mut li = vec![0u64; p.words()];
        let t = Instant::now();
        let mut n = 0;
        println!("ready");
        while t.elapsed().as_secs_f64() < secs {
            solve_all(&p, &mut li);
            n += 1;
        }
        println!("cpuloop: {n} solves in {:.1} s", t.elapsed().as_secs_f64());
    }
}

/// Both kernels on the real problems, against the CPU's answer: `fl_rr` on every function word, `fl_sg8` and `fl_rr`
/// on the matrix units' set. GPU time is the command buffers' own; wall includes the item upload and the waits.
fn gpu(p: &Problems) {
    use concorde_exotic::gpu::{FUEL, FlowGpu};
    let mut want = vec![0u64; p.words()];
    solve_all(p, &mut want);
    let g = FlowGpu::new().expect("GPU");
    let t = Instant::now();
    let dev = g.load(p).expect("upload");
    println!(
        "upload of the problems {:.1} ms (the producer would write these buffers in place)",
        t.elapsed().as_secs_f64() * 1e3
    );
    let all: Vec<(u32, u32)> = (0..p.funcs.len()).flat_map(|f| (0..p.funcs[f].w).map(move |k| (f as u32, k))).collect();
    let small: Vec<u32> =
        (0..p.funcs.len() as u32).filter(|&f| p.funcs[f as usize].nb <= 8 && p.funcs[f as usize].w == 1).collect();
    let small_items: Vec<(u32, u32)> = small.iter().map(|&f| (f, 0)).collect();
    let same = |dev: &concorde_exotic::gpu::Dev, fs: &mut dyn Iterator<Item = u32>| -> usize {
        let live = dev.live.as_slice();
        fs.filter(|&f| {
            let f = &p.funcs[f as usize];
            let r = f.word0 as usize..(f.word0 + f.nb * f.w) as usize;
            live[r.clone()] != want[r]
        })
        .count()
    };
    for (label, items) in [("fl_rr, every function word", &all), ("fl_rr, the matrix units' set", &small_items)] {
        let (mut gms, mut wms) = (vec![], vec![]);
        let mut bufs = 0;
        let mut fuel = 0;
        for _ in 0..5 {
            let t = Instant::now();
            let (ms, b, st) = g.rr(p, &dev, items, 16).expect("fl_rr");
            wms.push(t.elapsed().as_secs_f64() * 1e3);
            gms.push(ms);
            bufs = b;
            fuel = st.iter().filter(|&&s| s == FUEL).count();
        }
        let mut fs = items.iter().map(|x| x.0);
        let bad = same(&dev, &mut fs);
        println!(
            "{label}: {} items, GPU {:.2} ms (min {:.2}), wall {:.1} ms, {bufs} command buffers; {fuel} out of passes; {bad} functions differ from the CPU",
            items.len(),
            median(&gms),
            gms.iter().cloned().fold(f64::MAX, f64::min),
            median(&wms)
        );
    }
    // Per size class, and the feeding thread's CPU time (encode, commit, wait; the item lists uploaded).
    let classes = [(0u32, 8u32), (9, 32), (33, 256), (257, 1024), (1025, u32::MAX), (0, 1024)];
    for &(lo, hi) in &classes {
        let items: Vec<(u32, u32)> =
            all.iter().copied().filter(|&(f, _)| (lo..=hi).contains(&p.funcs[f as usize].nb)).collect();
        let (mut gms, mut cpu) = (vec![], vec![]);
        let mut bufs = 0;
        for _ in 0..5 {
            let c = concorde_exotic::ane::thread_cpu_ns();
            let (ms, b, _) = g.rr(p, &dev, &items, 16).expect("fl_rr");
            cpu.push((concorde_exotic::ane::thread_cpu_ns() - c) as f64 / 1e6);
            gms.push(ms);
            bufs = b;
        }
        println!(
            "fl_rr, functions of {lo}-{} blocks: {} items, GPU {:.3} ms, {bufs} command buffers, the feeding thread's CPU {:.2} ms",
            if hi == u32::MAX { "".to_string() } else { hi.to_string() },
            items.len(),
            median(&gms),
            median(&cpu)
        );
    }
    for rounds in [8u32, 4] {
        let (mut gms, mut wms) = (vec![], vec![]);
        let mut bufs = 0;
        for _ in 0..5 {
            let t = Instant::now();
            let (ms, b) = g.sg8(p, &dev, &small, rounds).expect("fl_sg8");
            wms.push(t.elapsed().as_secs_f64() * 1e3);
            gms.push(ms);
            bufs = b;
        }
        let bad = same(&dev, &mut small.iter().copied());
        println!(
            "fl_sg8 (simdgroup matrices), the matrix units' set, {rounds} rounds: {} functions, GPU {:.2} ms (min {:.2}), wall {:.1} ms, {bufs} command buffers; {bad} functions differ from the fixed point",
            small.len(),
            median(&gms),
            gms.iter().cloned().fold(f64::MAX, f64::min),
            median(&wms)
        );
    }
}

/// Per size class: the CPU's solve time on one thread, the passes it needed, the largest out-degree, and the work of a
/// pass (block visits plus edges, times words), which bounds the GPU kernel's loops.
fn classes(p: &Problems) {
    use concorde_exotic::flow::{solve_rr, solve_rr1};
    let classes = [(0usize, 8usize), (9, 32), (33, 256), (257, 1024), (1025, usize::MAX)];
    let mut out = vec![0u64; 64];
    println!(
        "{:>10} {:>8} {:>10} {:>11} {:>10} {:>8} {:>13} {:>12}",
        "blocks", "items", "1 thread", "max passes", "max deg", "max w", "pass work", "max per item"
    );
    for &(lo, hi) in &classes {
        let sel: Vec<_> = p.funcs.iter().filter(|f| (f.nb as usize) >= lo && (f.nb as usize) <= hi).copied().collect();
        let mut li = vec![0u64; p.words()];
        let mut runs = vec![];
        let mut maxp = 0;
        for _ in 0..5 {
            let t = Instant::now();
            for f in &sel {
                let ps = if f.w == 1 { solve_rr1(p, f, &mut li) } else { solve_rr(p, f, &mut li, &mut out) };
                maxp = maxp.max(ps);
            }
            runs.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let deg = sel.iter().flat_map(|f| (0..f.nb as usize).map(move |i| p.succ_of(f, i).len())).max().unwrap_or(0);
        let item_work =
            |f: &concorde_exotic::flow::Func| (0..f.nb as usize).map(|i| p.succ_of(f, i).len() + 2).sum::<usize>();
        let work: usize = sel.iter().map(|f| item_work(f) * f.w as usize).sum();
        let maxi = sel.iter().map(item_work).max().unwrap_or(0);
        println!(
            "{:>10} {:>8} {:>8.2}ms {:>11} {:>10} {:>8} {:>13} {:>12}",
            format!("{lo}-{}", if hi == usize::MAX { "".into() } else { hi.to_string() }),
            sel.iter().map(|f| f.w as usize).sum::<usize>(),
            median(&runs),
            maxp,
            deg,
            sel.iter().map(|f| f.w).max().unwrap_or(0),
            work,
            maxi
        );
    }
    let small: Vec<_> = p.funcs.iter().filter(|f| f.nb <= 8 && f.w == 1).copied().collect();
    let mut li = vec![0u64; p.words()];
    let mut runs = vec![];
    for _ in 0..5 {
        let t = Instant::now();
        for f in &small {
            solve_rr1(p, f, &mut li);
        }
        runs.push(t.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "the matrix units' set (<= 8 blocks, <= 64 facts): {} functions, {:.2} ms on one thread",
        small.len(),
        median(&runs)
    );
}

fn stats(p: &Problems) {
    let classes = [(0usize, 8usize), (9, 16), (17, 32), (33, 64), (65, 256), (257, 1024), (1025, usize::MAX)];
    println!(
        "{:>10} {:>8} {:>9} {:>11} {:>11} {:>9} {:>9} {:>9} {:>11}",
        "blocks", "funcs", "blocks", "facts p50", "facts p90", "max", "1 word", "<=2 words", "Jacobi max"
    );
    for &(lo, hi) in &classes {
        let sel: Vec<_> = p.funcs.iter().filter(|f| (f.nb as usize) >= lo && (f.nb as usize) <= hi).collect();
        if sel.is_empty() {
            continue;
        }
        let mut facts: Vec<u32> = sel.iter().map(|f| f.facts).collect();
        facts.sort_unstable();
        let pct = |q: f64| facts[((facts.len() - 1) as f64 * q) as usize];
        let mut li = vec![0u64; p.words()];
        let jac = sel.iter().map(|f| solve_jacobi(p, f, &mut li, 0)).max().unwrap_or(0);
        println!(
            "{:>10} {:>8} {:>9} {:>11} {:>11} {:>9} {:>9} {:>9} {:>11}",
            format!("{lo}-{}", if hi == usize::MAX { "".into() } else { hi.to_string() }),
            sel.len(),
            sel.iter().map(|f| f.nb as usize).sum::<usize>(),
            pct(0.5),
            pct(0.9),
            facts.last().unwrap(),
            sel.iter().filter(|f| f.w == 1).count(),
            sel.iter().filter(|f| f.w <= 2).count(),
            jac
        );
    }
    let bits: usize = p.funcs.iter().map(|f| f.nb as usize * f.facts as usize).sum();
    let uses: usize = p.uses.iter().map(|w| w.count_ones() as usize).sum();
    let defs: usize = p.defs.iter().map(|w| w.count_ones() as usize).sum();
    println!(
        "block x fact cells {bits} ({} MB as bits, {} MB as fp16); use bits {uses} ({:.1}%), def bits {defs} ({:.1}%); words {}",
        (bits / 8) >> 20,
        (bits * 2) >> 20,
        100.0 * uses as f64 / bits as f64,
        100.0 * defs as f64 / bits as f64,
        p.words()
    );
}

fn cpu(p: &Problems) {
    let mut li = vec![0u64; p.words()];
    let mut runs = vec![];
    let mut passes = vec![];
    for _ in 0..5 {
        li.fill(0);
        let t = Instant::now();
        passes = solve_all(p, &mut li);
        runs.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let want = li.clone();
    let mut hist = [0usize; 8];
    for &x in &passes {
        hist[(x as usize).min(7)] += 1;
    }
    println!(
        "CPU round-robin, one thread: {:.2} ms (median of 5); passes per function {hist:?} (index = passes, 7 = 7+)",
        median(&runs)
    );
    for threads in [16usize, 6, 1] {
        let mut runs = vec![];
        for _ in 0..7 {
            li.fill(0);
            let t = Instant::now();
            solve_all_mt(p, &mut li, threads);
            runs.push(t.elapsed().as_secs_f64() * 1e3);
        }
        assert!(li == want, "threads differ");
        println!("CPU round-robin, {threads} threads (spawned each run): {:.2} ms (median of 7)", median(&runs));
    }
    let mut li2 = vec![0u64; p.words()];
    let t = Instant::now();
    for f in &p.funcs {
        solve_jacobi(p, f, &mut li2, 0);
    }
    let jt = t.elapsed().as_secs_f64() * 1e3;
    let diff = (0..p.funcs.len())
        .filter(|&i| {
            let f = &p.funcs[i];
            let r = f.word0 as usize..(f.word0 + f.nb * f.w) as usize;
            li2[r.clone()] != want[r]
        })
        .count();
    println!(
        "CPU synchronous rounds to the fixed point, one thread: {jt:.1} ms; {diff} functions differ from round-robin"
    );
}

/// The first GPU run: 50 synthetic functions through both kernels, against the twins.
fn tiny() {
    use concorde_exotic::flow::{solve_rr_word, synthetic};
    use concorde_exotic::gpu::FlowGpu;
    let p = synthetic(50, 8, 64, 1);
    let g = FlowGpu::new().expect("GPU");
    let dev = g.load(&p).expect("upload");
    let items: Vec<(u32, u32)> = (0..p.funcs.len() as u32).map(|f| (f, 0)).collect();
    let (ms, bufs, status) = g.rr(&p, &dev, &items, 16).expect("fl_rr");
    let mut want = vec![0u64; p.words()];
    let mut bad = 0;
    for (i, &(f, k)) in items.iter().enumerate() {
        bad += (solve_rr_word(&p, &p.funcs[f as usize], k as usize, &mut want, 16) != status[i]) as usize;
    }
    let same = dev.live.as_slice()[..p.words()] == want[..];
    println!(
        "tiny fl_rr: {ms:.3} ms GPU in {bufs} buffer(s); live-in equal to the twin: {same}; {bad} pass counts differ"
    );
    let funcs: Vec<u32> = (0..p.funcs.len() as u32).collect();
    let (ms, bufs) = g.sg8(&p, &dev, &funcs, 8).expect("fl_sg8");
    let mut want = vec![0u64; p.words()];
    for f in &p.funcs {
        solve_jacobi(&p, f, &mut want, 8);
    }
    let same = dev.live.as_slice()[..p.words()] == want[..];
    println!("tiny fl_sg8: {ms:.3} ms GPU in {bufs} buffer(s); live-in equal to the twin: {same}");
}
