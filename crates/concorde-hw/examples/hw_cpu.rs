//! The CPU's units, measured: `cargo run --release -p concorde-hw --example hw_cpu -- [clock|neon|lexer|intern|sme|share]...`
//! (all of them without arguments). CPU only; nothing touches the GPU.

use concorde_hw::util::{
    Qos, clock_ghz, median, min_max, ns_per_step_96k, on_super_core, std_sources, sysctl_str, sysctl_u64, times,
};
use concorde_hw::{neon, sme};
use std::sync::{Arc, Barrier};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let all = args.is_empty();
    let want = |s: &str| all || args.iter().any(|a| a == s);
    header();
    if want("clock") {
        clock();
    }
    if want("neon") {
        neon_rates();
    }
    if want("lexer") {
        lexer();
    }
    if want("intern") {
        intern();
    }
    if want("sme") {
        sme_rates();
    }
    if want("share") {
        share();
    }
}

fn header() {
    println!("# {} ({} cores)", sysctl_str("machdep.cpu.brand_string"), sysctl_u64("hw.ncpu"));
    for lvl in 0..2 {
        let p = format!("hw.perflevel{lvl}");
        println!(
            "  perflevel{lvl} {:<12} {} cores, L1d {} KiB, L2 {} MiB per {} cores",
            sysctl_str(&format!("{p}.name")),
            sysctl_u64(&format!("{p}.physicalcpu")),
            sysctl_u64(&format!("{p}.l1dcachesize")) >> 10,
            sysctl_u64(&format!("{p}.l2cachesize")) >> 20,
            sysctl_u64(&format!("{p}.cpusperl2")),
        );
    }
    println!(
        "  SME {} SME2 {} SME2p1 {} SVL {} bytes; load {}",
        sysctl_u64("hw.optional.arm.FEAT_SME"),
        sysctl_u64("hw.optional.arm.FEAT_SME2"),
        sysctl_u64("hw.optional.arm.FEAT_SME2p1"),
        sysctl_u64("hw.optional.arm.sme_max_svl_b"),
        load()
    );
}

fn load() -> String {
    let mut l = [0f64; 3];
    // SAFETY: three doubles.
    unsafe { libc::getloadavg(l.as_mut_ptr(), 3) };
    format!("{:.1} {:.1} {:.1}", l[0], l[1], l[2])
}

/// The clock and the kind of core each QoS class lands on (16 fresh threads each; the kind from the 96 KiB walk).
fn clock() {
    println!("\n## clock and core kind per QoS class (16 samples each: GHz min / median / max, Super cores)");
    for q in [Qos::Interactive, Qos::Initiated, Qos::Utility, Qos::Background] {
        let s: Vec<(f64, f64)> = (0..16)
            .map(|_| {
                std::thread::spawn(move || {
                    q.set();
                    (clock_ghz(), ns_per_step_96k())
                })
                .join()
                .unwrap()
            })
            .collect();
        let ghz: Vec<f64> = s.iter().map(|x| x.0).collect();
        let sup = s.iter().filter(|x| x.1 < concorde_hw::util::SUPER_MAX_NS).count();
        let walks: Vec<f64> = s.iter().map(|x| x.1).collect();
        let (lo, hi) = min_max(&ghz);
        let (wlo, whi) = min_max(&walks);
        println!(
            "  {:<12} {lo:.2} / {:.2} / {hi:.2} GHz; {sup:>2} of 16 on Super cores (96 KiB walk {wlo:.2}-{whi:.2} ns/step)",
            q.name(),
            median(&ghz)
        );
    }
}

/// Runs `f` `trials` times on the calling thread and sorts each run's seconds by the kind of core it ran on (sampled
/// before and after; runs where they differ are dropped): (Super, Performance).
fn per_kind(trials: usize, mut f: impl FnMut()) -> (Vec<f64>, Vec<f64>) {
    let (mut sup, mut perf) = (vec![], vec![]);
    for _ in 0..trials {
        let a = on_super_core();
        let t = Instant::now();
        f();
        let s = t.elapsed().as_secs_f64();
        if on_super_core() == a {
            if a { sup.push(s) } else { perf.push(s) }
        }
    }
    (sup, perf)
}

fn fmt_kind(v: &[f64], unit: impl Fn(f64) -> f64) -> String {
    if v.is_empty() { "      -".to_string() } else { format!("{:7.3} ({:>2})", unit(median(v)), v.len()) }
}

fn gbs(bytes: usize, secs: f64) -> f64 {
    bytes as f64 / secs / 1e9
}

fn neon_rates() {
    let (src, _) = std_sources();
    println!(
        "\n## NEON, one thread, std sources ({:.1} MB), GB/s median of 9 (clock {:.2} GHz)",
        src.len() as f64 / 1e6,
        clock_ghz()
    );
    let t = neon::class_table();
    let mut out = vec![0u8; src.len()];
    let mut out2 = vec![0u8; src.len()];
    let s = median(&times(9, || neon::classify_scalar(&src, &mut out, &t)));
    let v = median(&times(9, || neon::classify_neon(&src, &mut out2, &t)));
    assert!(out == out2, "classify: NEON differs from scalar");
    println!("  class per byte (table)      scalar {:6.2}  neon {:6.2}", gbs(src.len(), s), gbs(src.len(), v));
    let mut m1 = vec![0u64; src.len() / 32 + 2];
    let mut m2 = vec![0u64; src.len() / 32 + 2];
    let s = median(&times(9, || neon::class_masks_scalar(&src, &mut m1)));
    let v = median(&times(9, || neon::class_masks_neon(&src, &mut m2)));
    assert!(m1 == m2, "class masks: NEON differs from scalar");
    println!("  class bitmasks (ident, ws)  scalar {:6.2}  neon {:6.2}", gbs(src.len(), s), gbs(src.len(), v));
    // A scan that finds nothing reads every byte: bytes 1 and 2 do not occur in the sources.
    let body = &src[..src.len() / 64 * 64];
    let sc = median(&times(9, || assert_eq!(neon::find2_scalar(body, 1, 2), body.len())));
    let ne = median(&times(9, || assert_eq!(neon::find2_neon(body, 1, 2), body.len())));
    let n64 = median(&times(9, || assert_eq!(neon::find2_neon64(body, 1, 2), body.len())));
    let ss = median(&times(9, || assert_eq!(sme::ssve_find2(body, 1, 2), body.len())));
    println!(
        "  find2 over everything       scalar {:6.2}  neon {:6.2}  neon x4 {:6.2}  ssve {:6.2}",
        gbs(body.len(), sc),
        gbs(body.len(), ne),
        gbs(body.len(), n64),
        gbs(body.len(), ss)
    );
    // Short scans, as the lexer makes them: the next quote or backslash from every 97th byte.
    let starts: Vec<usize> = (0..body.len() - 4096).step_by(97).collect();
    let mut acc = 0usize;
    let run = |f: &dyn Fn(&[u8]) -> usize, acc: &mut usize| {
        median(&times(5, || {
            for &st in &starts {
                *acc = acc.wrapping_add(f(&body[st..st + 4096]));
            }
        }))
    };
    let a = run(&|b| neon::find2_scalar(b, b'"', b'\\'), &mut acc);
    let b = run(&|b| neon::find2_neon(b, b'"', b'\\'), &mut acc);
    let c = run(&|b| sme::ssve_find2(b, b'"', b'\\'), &mut acc);
    println!(
        "  find2 short scans (ns/scan) scalar {:6.1}  neon {:6.1}  ssve {:6.1}  ({} scans; streaming entry per scan)",
        a * 1e9 / starts.len() as f64,
        b * 1e9 / starts.len() as f64,
        c * 1e9 / starts.len() as f64,
        starts.len()
    );
    std::hint::black_box(acc);
}

/// Today's CPU lexer (`concorde-lex`) on the same sources: bytes per ns on 1 and N threads.
fn lexer() {
    let (src, starts) = std_sources();
    println!(
        "\n## today's CPU lexer on {:.1} MB in {} files (ms, median of 7)",
        src.len() as f64 / 1e6,
        starts.len() - 1
    );
    for threads in [1usize, 6, 16] {
        let lx = concorde_lex::cpu::CpuLexer::new(threads);
        let mut toks = 0;
        let ts = times(7, || {
            let out = lx.lex_blocking(&src, &starts).expect("lex");
            toks = out.token_count();
        });
        let m = median(&ts);
        println!(
            "  {threads:>2} threads: {:7.2} ms, {:5.2} ns/byte of CPU, {:.2}M tokens, {:5.1} ns/token of CPU",
            m * 1e3,
            m * 1e9 * threads as f64 / src.len() as f64,
            toks as f64 / 1e6,
            m * 1e9 * threads as f64 / toks.max(1) as f64
        );
    }
}

/// Today's interner (`concorde-lex` `SymTab`, one table, one thread) over every identifier of std's sources, and the
/// part of it that is hashing (`text_key`'s arithmetic, copied).
fn intern() {
    let (src, _) = std_sources();
    let ids = concorde_hw::util::identifiers(&src);
    println!("\n## interning {} identifiers of std's sources, one thread (ns per identifier, median of 7)", ids.len());
    let mut distinct = 0;
    let t = median(&times(7, || {
        let mut tab = concorde_lex::cpu::stream::SymTab::empty();
        tab.init();
        for &(lo, len) in &ids {
            std::hint::black_box(tab.intern(&src, lo as usize, len as usize));
        }
        distinct = tab.keys.len();
    }));
    let h = median(&times(7, || {
        let mut acc = 0u32;
        for &(lo, len) in &ids {
            acc ^= key_hash(&src, lo as usize, len as usize);
        }
        std::hint::black_box(acc);
    }));
    println!(
        "  intern (hash, probe, compare, insert): {:.2} ns; the hash alone {:.2} ns; {distinct} distinct texts",
        t * 1e9 / ids.len() as f64,
        h * 1e9 / ids.len() as f64
    );
}

/// `concorde-lex` `cpu/symtab.rs` `text_key`'s hash (copied for timing).
fn key_hash(b: &[u8], lo: usize, len: usize) -> u32 {
    let load8 = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let w0 = if lo + 8 <= b.len() {
        let w = load8(lo);
        if len >= 8 { w } else { w & ((1u64 << (8 * len)) - 1) }
    } else {
        0
    };
    let w1 = if len <= 8 { 0 } else { load8(lo + len - 8) };
    let mut x = (w0 ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (w1.wrapping_add(len as u64)).wrapping_mul(0x94D0_49BB_1331_11EB);
    if len > 16 {
        let mut i = lo + 8;
        let end = lo + len - 8;
        while i < end {
            x = (x ^ load8(i)).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(29);
            i += 8;
        }
    }
    x ^= x >> 32;
    x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    (x >> 32) as u32
}

fn sme_rates() {
    Qos::Interactive.set();
    println!(
        "\n## SME2, one thread (interactive QoS); each run sorted by the kind of core it ran on (runs in parentheses)"
    );
    let n = 2_000_000u64;
    let e = median(&times(5, || sme::enter_exit(n))) * 1e9 / n as f64;
    let esm = median(&times(5, || sme::enter_exit_sm(n))) * 1e9 / n as f64;
    let mut row = [0f32; 16];
    let w = median(&times(5, || sme::enter_work_exit(n / 4, &mut row))) * 1e9 / (n / 4) as f64;
    println!(
        "  smstart+smstop {e:.1} ns; sm only {esm:.1} ns; enter + 1 fmopa + 1 ZA row out + exit {w:.1} ns (row[0] {})",
        row[0]
    );
    println!(
        "  {:<22} {:>22} {:>22}   {:>12}",
        "instruction", "Super: ns/instr (runs)", "Perf: ns/instr (runs)", "Super G ops/s"
    );
    let iters = 250_000u64;
    for m in sme::Mopa::ALL {
        let (sup, perf) = per_kind(40, || sme::mopa(m, iters, false));
        let per = |s: f64| s * 1e9 / (iters * 8) as f64;
        let ops = if sup.is_empty() { 0.0 } else { (iters * 8 * m.work()) as f64 / median(&sup) / 1e9 };
        println!("  {:<22} {:>22} {:>22}   {ops:>12.0}", m.name(), fmt_kind(&sup, per), fmt_kind(&perf, per));
    }
    for m in [sme::Mopa::F32, sme::Mopa::B1] {
        let iters = 100_000u64;
        let (sup, perf) = per_kind(30, || sme::mopa(m, iters, true));
        let per = |s: f64| s * 1e9 / (iters * 8) as f64;
        println!("  {:<22} {:>22} {:>22}   (one tile: latency)", m.name(), fmt_kind(&sup, per), fmt_kind(&perf, per));
    }
    println!("  bandwidth (GB/s, median; Super / Perf), buffer resident in:");
    for (what, size) in [("L1", 64usize << 10), ("L2", 4 << 20), ("DRAM", 256 << 20)] {
        let mut buf: Vec<u8> = (0..size).map(|i| (i * 31 + i / 977) as u8).collect();
        assert_eq!(sme::ssve_load(&buf, 1), sme::xor64(&buf), "streaming loads: wrong XOR");
        let reps = ((256u64 << 20) / size as u64).max(1);
        let total = size * reps as usize;
        let g = |v: (Vec<f64>, Vec<f64>)| {
            let f = |x: &Vec<f64>| {
                if x.is_empty() { "     -".to_string() } else { format!("{:6.1}", gbs(total, median(x))) }
            };
            format!("{} / {}", f(&v.0), f(&v.1))
        };
        let ld = g(per_kind(12, || sme::za_load(&buf, reps)));
        let ssl = g(per_kind(12, || {
            std::hint::black_box(sme::ssve_load(&buf, reps));
        }));
        let st = g(per_kind(12, || sme::za_store(&mut buf, reps)));
        let ne = g(per_kind(12, || {
            let mut acc = 0u64;
            for _ in 0..reps {
                acc = acc.wrapping_add(neon_sum(&buf));
            }
            std::hint::black_box(acc);
        }));
        println!("    {what:<5} {:>4} KiB  ldr za {ld}  ld1b x4 {ssl}  str za {st}  neon load {ne}", size >> 10);
    }
}

fn neon_sum(b: &[u8]) -> u64 {
    use std::arch::aarch64::*;
    unsafe {
        let mut a = [vdupq_n_u8(0); 4];
        let mut i = 0;
        while i + 64 <= b.len() {
            let p = b.as_ptr().add(i);
            a[0] = veorq_u8(a[0], vld1q_u8(p));
            a[1] = veorq_u8(a[1], vld1q_u8(p.add(16)));
            a[2] = veorq_u8(a[2], vld1q_u8(p.add(32)));
            a[3] = veorq_u8(a[3], vld1q_u8(p.add(48)));
            i += 64;
        }
        let x = veorq_u8(veorq_u8(a[0], a[1]), veorq_u8(a[2], a[3]));
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(x))
    }
}

/// How the SME units are shared: T threads issue outer products for the same 40 ms window (in chunks of about 40-150
/// us, each chunk's core kind sampled); the total done in the window against one thread's.
fn share() {
    println!("\n## SME sharing: T threads for one 40 ms window (median of 5 windows)");
    println!("   kind      T  total G ops/s   per thread   share of chunks on Super cores");
    for (m, label) in [(sme::Mopa::F32, "fmopa fp32"), (sme::Mopa::B1, "bmopa")] {
        for q in [Qos::Interactive, Qos::Background] {
            for t in [1usize, 2, 3, 4, 6, 9, 12, 18] {
                let runs: Vec<(f64, f64)> = (0..5).map(|_| share_window(t, q, m)).collect();
                let tot: Vec<f64> = runs.iter().map(|r| r.0).collect();
                let sup: Vec<f64> = runs.iter().map(|r| r.1).collect();
                println!(
                    "  {label:<11} {:<11} {t:>2}  {:>12.0}  {:>10.0}   {:.0}%",
                    q.name(),
                    median(&tot),
                    median(&tot) / t as f64,
                    100.0 * median(&sup)
                );
            }
        }
    }
}

/// One window: (G work units per second over all threads, share of chunks run on Super cores).
fn share_window(t: usize, q: Qos, m: sme::Mopa) -> (f64, f64) {
    let bar = Arc::new(Barrier::new(t + 1));
    let chunk = 20_000u64;
    let window = std::time::Duration::from_millis(40);
    let hs: Vec<_> = (0..t)
        .map(|_| {
            let bar = bar.clone();
            std::thread::spawn(move || {
                q.set();
                bar.wait();
                let end = Instant::now() + window;
                let (mut n, mut sup) = (0u64, 0u64);
                while Instant::now() < end {
                    let a = on_super_core();
                    sme::mopa(m, chunk, false);
                    n += 1;
                    sup += a as u64;
                }
                (n, sup)
            })
        })
        .collect();
    bar.wait();
    let st = Instant::now();
    let r: Vec<(u64, u64)> = hs.into_iter().map(|h| h.join().unwrap()).collect();
    let secs = st.elapsed().as_secs_f64();
    let chunks: u64 = r.iter().map(|x| x.0).sum();
    let sup: u64 = r.iter().map(|x| x.1).sum();
    ((chunks * chunk * 8 * m.work()) as f64 / secs / 1e9, sup as f64 / chunks.max(1) as f64)
}
