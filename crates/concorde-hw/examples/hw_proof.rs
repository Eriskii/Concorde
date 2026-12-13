//! The proof on real data: every std function's control flow (`CONCORDE_DUMP_MODULE` of a std hello build), its
//! all-pairs block reachability computed by today's way of walking graphs (a worklist per block), by components, and
//! by boolean squarings on the CPU, the Neural Engine and the GPU's tensor ops; every result compared.
//!
//! `cargo run --release -p concorde-hw --example hw_proof -- MODULE.dump [cpu|ane|gpu]...`

use concorde_hw::cfg::{Bits, Module, closure_scc, closure_squarings, closure_walks, graphs, squarings_for};
use concorde_hw::util::median;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("the module dump");
    let want = |s: &str| args.len() == 1 || args.iter().any(|a| a == s);
    let t = Instant::now();
    let m = Module::load(std::path::Path::new(path)).expect("dump");
    let (gs, outside) = graphs(&m);
    println!(
        "{} functions, {} blocks, {} edges ({} edges out of their function dropped); read and cut in {:.0} ms",
        gs.len(),
        gs.iter().map(|g| g.n).sum::<usize>(),
        gs.iter().map(|g| g.edges()).sum::<usize>(),
        outside,
        t.elapsed().as_secs_f64() * 1e3
    );
    let classes = [(0usize, 8usize), (9, 32), (33, 64), (65, 256), (257, 1024), (1025, 4096), (4097, usize::MAX)];
    println!("{:>14} {:>9} {:>10} {:>10}", "blocks", "functions", "blocks", "edges");
    for &(lo, hi) in &classes {
        let sel: Vec<_> = gs.iter().filter(|g| g.n >= lo && g.n <= hi).collect();
        if !sel.is_empty() {
            println!(
                "{:>14} {:>9} {:>10} {:>10}",
                format!("{lo}-{}", if hi == usize::MAX { "".into() } else { hi.to_string() }),
                sel.len(),
                sel.iter().map(|g| g.n).sum::<usize>(),
                sel.iter().map(|g| g.edges()).sum::<usize>()
            );
        }
    }
    let biggest = gs.iter().map(|g| g.n).max().unwrap_or(0);
    println!("largest function: {biggest} blocks");
    if want("cpu") {
        cpu(&gs);
    }
    let big: Vec<usize> = (0..gs.len()).filter(|&i| gs[i].n > 64 && gs[i].n <= 2048).collect();
    // What the dense squarings cost on SME2 at the measured `bmopa` rate (Super cluster: one 16 x 16 x 32-bit outer
    // product per 0.261 ns), the instructions alone: a lower bound (no packing, no thresholds, no transposes).
    let bmopas: f64 = big
        .iter()
        .map(|&i| {
            let n32 = gs[i].n.next_multiple_of(32) as f64;
            squarings_for(gs[i].n) as f64 * (n32 / 16.0).powi(2) * (n32 / 32.0)
        })
        .sum();
    let t = Instant::now();
    for &i in &big {
        std::hint::black_box(closure_scc(&gs[i]));
    }
    println!(
        "the {} functions of 65-2048 blocks: CPU components {:.2} ms; SME2 bmopa squarings at least {:.1} ms (instructions only, {:.2e} of them)",
        big.len(),
        t.elapsed().as_secs_f64() * 1e3,
        bmopas * 0.261e-6,
        bmopas
    );
    if want("ane") {
        ane(&gs, &big);
    }
    if want("gpu") {
        gpu(&gs, &big);
    }
    if want("sme") {
        sme(&gs, &big);
    }
}

/// The same functions on SME2's one-bit outer products (`bitmat`), one thread.
fn sme(gs: &[concorde_hw::cfg::Cfg], big: &[usize]) {
    concorde_hw::util::Qos::Interactive.set();
    let mut runs = vec![];
    let mut bad = 0;
    for r in 0..3 {
        let t = Instant::now();
        for &i in big {
            let g = &gs[i];
            let got = concorde_hw::bitmat::squarings(&Bits::reflexive(g), squarings_for(g.n));
            if r == 0 && got != closure_scc(g) {
                bad += 1;
            }
        }
        runs.push(t.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "SME2 bmopa squarings (with C^T beside C, NEON thresholds): {} functions of 65-2048 blocks: {:.1} ms (median of 3, one thread); {bad} differ",
        big.len(),
        median(&runs)
    );
}

/// One thread, every function: the three CPU ways, and whether they agree.
fn cpu(gs: &[concorde_hw::cfg::Cfg]) {
    let time = |f: &dyn Fn(&concorde_hw::cfg::Cfg) -> Bits| -> (f64, Vec<Bits>) {
        let mut runs = vec![];
        let mut out = vec![];
        for r in 0..3 {
            let t = Instant::now();
            let v: Vec<Bits> = gs.iter().map(f).collect();
            runs.push(t.elapsed().as_secs_f64() * 1e3);
            if r == 0 {
                out = v;
            }
        }
        (median(&runs), out)
    };
    let (tw, walks) = time(&closure_walks);
    let (ts, scc) = time(&closure_scc);
    let (tq, sq) = time(&|g| closure_squarings(g, squarings_for(g.n)));
    let diff = (0..gs.len()).filter(|&i| walks[i] != scc[i] || walks[i] != sq[i]).count();
    let bits: usize = scc.iter().map(|b| b.n * b.n).sum();
    let set: usize = scc.iter().map(|b| b.rows.iter().map(|w| w.count_ones() as usize).sum::<usize>()).sum();
    println!(
        "CPU, one thread, all {} functions: walks {tw:.1} ms, components {ts:.1} ms, squarings {tq:.1} ms; {diff} functions differ; closure density {:.1}% ({set} of {bits} pairs)",
        gs.len(),
        100.0 * set as f64 / bits.max(1) as f64
    );
}

fn class_of(n: usize) -> usize {
    n.next_power_of_two().max(64)
}

/// The functions of 65-2048 blocks on the engine, one call each, padded to the next power of two (a program per size).
fn ane(gs: &[concorde_hw::cfg::Cfg], big: &[usize]) {
    use concorde_hw::ane::{Ane, Program, f16_of, f32_of};
    let ane = Ane::open().expect("engine");
    let mut progs: std::collections::BTreeMap<usize, Program> = Default::default();
    let mut prep_ms = 0.0;
    let (mut eval_us, mut cpu_us, mut io_us) = (0.0, 0.0, 0.0);
    let mut bad = 0;
    for &i in big {
        let g = &gs[i];
        let size = class_of(g.n);
        let k = squarings_for(size);
        progs.entry(size).or_insert_with(|| {
            let t = Instant::now();
            let mil = closure_mil(size, k);
            let p = Program::compile(&ane, &mil, &[], &[size * size * 2], &[size * size * 2]).expect("compile");
            prep_ms += t.elapsed().as_secs_f64() * 1e3;
            println!(
                "  engine program N={size} K={k}: compile {:.1} ms{}, load {:.1} ms",
                p.prep.compile_ms,
                if p.prep.cached { " (aned had it)" } else { "" },
                p.prep.load_ms
            );
            p
        });
        let p = &progs[&size];
        let t = Instant::now();
        let bytes: Vec<u8> =
            Bits::reflexive(g).to_bytes(size).iter().flat_map(|&b| f16_of(b as f32).to_le_bytes()).collect();
        p.inputs[0].write(&bytes);
        let t1 = Instant::now();
        p.eval().expect("eval");
        let t2 = Instant::now();
        let mut out = vec![0u8; size * size * 2];
        p.outputs[0].read(&mut out);
        let got: Vec<u8> =
            out.as_chunks::<2>().0.iter().map(|c| (f32_of(u16::from_le_bytes(*c)) != 0.0) as u8).collect();
        let got = Bits::from_bytes(&got, size, g.n);
        io_us += (t1 - t).as_secs_f64() * 1e6 + t2.elapsed().as_secs_f64() * 1e6;
        eval_us += (t2 - t1).as_secs_f64() * 1e6;
        let t3 = Instant::now();
        let want = closure_scc(g);
        cpu_us += t3.elapsed().as_secs_f64() * 1e6;
        if got != want {
            bad += 1;
        }
    }
    println!(
        "engine: {} functions of 65-2048 blocks: eval {:.1} ms, packing and copies {:.1} ms, programs {prep_ms:.0} ms; CPU components on the same {:.2} ms; {bad} differ",
        big.len(),
        eval_us / 1e3,
        io_us / 1e3,
        cpu_us / 1e3
    );
}

fn closure_mil(n: usize, k: usize) -> String {
    use concorde_hw::ane::{mil_head, mil_tail};
    let ty = format!("tensor<fp16, [1, 1, {n}, {n}]>");
    let mut body = String::new();
    body += "        bool tx = const()[name = string(\"tx\"), val = bool(false)];\n";
    body += "        bool ty = const()[name = string(\"ty\"), val = bool(false)];\n";
    body += "        fp16 lo = const()[name = string(\"lo\"), val = fp16(0.0)];\n";
    body += "        fp16 hi = const()[name = string(\"hi\"), val = fp16(1.0)];\n";
    let mut cur = "x".to_string();
    for i in 0..k {
        body += &format!(
            "        {ty} p{i} = matmul(transpose_x = tx, transpose_y = ty, x = {cur}, y = {cur})[name = string(\"p{i}\")];\n"
        );
        body += &format!("        {ty} r{i} = clip(x = p{i}, alpha = lo, beta = hi)[name = string(\"r{i}\")];\n");
        cur = format!("r{i}");
    }
    format!("{}{}{}", mil_head(&format!("{ty} x")), body, mil_tail(&cur))
}

/// The same functions on the GPU's tensor ops (int8), one command buffer chain each.
fn gpu(gs: &[concorde_hw::cfg::Cfg], big: &[usize]) {
    let mx = concorde_hw::gpumx::Mx::new(None).expect("GPU");
    let (mut gpu_ms, mut wall_ms, mut cpu_us) = (0.0, 0.0, 0.0);
    let mut bad = 0;
    for &i in big {
        let g = &gs[i];
        let size = g.n.next_multiple_of(64);
        let k = squarings_for(g.n);
        let r = Bits::reflexive(g).to_bytes(size);
        let t = Instant::now();
        let (got, ms) = mx.closure_i8(&r, size, k).expect("closure");
        wall_ms += t.elapsed().as_secs_f64() * 1e3;
        gpu_ms += ms;
        let t3 = Instant::now();
        let want = closure_scc(g);
        cpu_us += t3.elapsed().as_secs_f64() * 1e6;
        if Bits::from_bytes(&got, size, g.n) != want {
            bad += 1;
        }
    }
    println!(
        "GPU tensor ops: {} functions of 65-2048 blocks: {gpu_ms:.1} ms of GPU, {wall_ms:.1} ms of wall; CPU components on the same {:.2} ms; {bad} differ",
        big.len(),
        cpu_us / 1e3
    );
}
