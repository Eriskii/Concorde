//! The front's CPU parse calls, replayed without the front, and digests of the CPU parser's results for the
//! differential test of one build of the parser against another.
//!
//! `CONCORDE_PARSE_CAPTURE=DIR concorde build hello.rs ..` writes every call's input to `DIR` (`src/cpu/capture.rs`).
//!
//! ```text
//! cpu_calls bench DIR [--runs 11] [--threads 18] [--gap-us 2000]   every call in order, per run; medians
//! cpu_calls digest DIR                     one digest line per captured call (header pass, then all bodies if deep)
//! cpu_calls digest-src [--threads 18]      the whole rust-src library (CPU lexer), all bodies, and every file alone
//! cpu_calls digest-soup [--cases 2000]     the soup corpora of the fuzz tests, valid and damaged, all bodies
//! ```
//!
//! A digest covers what the parser promises to be deterministic: the token trees, the arena (not the record
//! column), the positions, the body table (not the owner records, which are only checked against the arena's record
//! column), the errors without their unit index, and the units as a multiset without their owner record.

#[path = "../tests/cpu_support/mod.rs"]
mod cpu_support;

use concorde_syntax::cpu::{CpuOptions, CpuParser, CpuSyntax, Pool, Tokens};
use concorde_syntax::grammar;
use cpu_support::Host;
use cpu_support::soup::Rng;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

struct Call {
    name: String,
    host: Host,
    entries: Vec<u32>,
    threads: usize,
    deep: bool,
}

fn read_calls(dir: &Path) -> Vec<Call> {
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "call"))
        .collect();
    names.sort();
    names
        .into_iter()
        .map(|p| {
            let b = std::fs::read(&p).unwrap();
            assert_eq!(&b[..4], b"CPC1", "{}", p.display());
            let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            let (n, nf, ne, threads) =
                (u32_at(4) as usize, u32_at(8) as usize, u32_at(12) as usize, u32_at(16) as usize);
            let words = |off: usize, len: usize| (0..len).map(|i| u32_at(off + 4 * i)).collect::<Vec<u32>>();
            let o = 20 + 2 * n;
            let host = Host {
                kind: b[20..20 + n].to_vec(),
                flags: b[20 + n..o].to_vec(),
                lo: words(o, n),
                aux: words(o + 4 * n, n),
                file_start: words(o + 8 * n, nf + 1),
            };
            let entries = words(o + 8 * n + 4 * (nf + 1), ne);
            let deep = p.with_extension("deep").exists();
            Call { name: p.file_stem().unwrap().to_string_lossy().into(), host, entries, threads, deep }
        })
        .collect()
}

fn arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// 64-bit FNV-1a over words.
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Digest(0xcbf2_9ce4_8422_2325)
    }

    fn word(&mut self, w: u32) {
        for b in w.to_le_bytes() {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn words(&mut self, ws: &[u32]) {
        self.word(ws.len() as u32);
        ws.iter().for_each(|&w| self.word(w));
    }

    fn bytes(&mut self, bs: &[u8]) {
        self.word(bs.len() as u32);
        bs.iter().for_each(|&b| self.word(b as u32));
    }
}

/// The digest of one result, and a short summary.
fn digest(c: &CpuSyntax) -> (u64, String) {
    let mut d = Digest::new();
    let t = &c.trees;
    d.bytes(&t.class.as_slice()[..t.n]);
    d.words(&t.tree_match.as_slice()[..t.n]);
    d.words(t.file_tok.as_slice());
    d.words(t.file_err.as_slice());
    let (a, n) = (&c.ast, c.ast.n_nodes);
    for col in [&a.head, &a.parent, &a.size, &a.tok_lo, &a.tok_hi, &a.payload] {
        d.words(&col.as_slice()[..n]);
    }
    d.words(&c.positions.s.as_slice()[..c.positions.n + 1]);
    let nb = c.bodies.count;
    d.words(&c.bodies.nodes.as_slice()[..nb]);
    for (k, u) in c.bodies.units.as_slice()[..nb].iter().enumerate() {
        d.words(&[u[0], u[1], u[3]]);
        let node = c.bodies.nodes.as_slice()[k] as usize;
        assert_eq!(u[2], a.rec.as_slice()[node], "body unit {k}: the owner is not the record of its node");
    }
    d.word(c.errors.len() as u32);
    for e in &c.errors {
        d.words(&[e.file as u32, e.token, e.unit_range.0, e.unit_range.1]);
        d.bytes(e.message.as_bytes());
    }
    let mut units: Vec<[u32; 7]> = c
        .units
        .iter()
        .map(|u| {
            let r = u.result;
            [u.desc[0], u.desc[1], u.desc[3], r.err_pos, r.err_code, r.steps, r.max_sp]
        })
        .collect();
    units.sort_unstable();
    d.word(units.len() as u32);
    units.iter().for_each(|u| d.words(u));
    (d.0, format!("nodes {} bodies {} errors {} units {}", n, nb, c.errors.len(), units.len()))
}

/// The header pass and, if `deep`, every body pass, as the front's `Syn` runs them (`parse_deep`).
fn run(parser: &CpuParser, pool: &Pool, h: &Host, entries: &[u32], deep: bool) -> CpuSyntax {
    let opts = CpuOptions { file_entry: entries.to_vec(), ..CpuOptions::exact() };
    let toks: Tokens = h.tokens();
    if deep { parser.parse_deep(pool, &toks, &opts).unwrap().0 } else { parser.parse(pool, &toks, &opts).unwrap() }
}

/// The same as two calls: `parse`, then `parse_all_bodies`, and one call per body pass (`parse_bodies`): all must
/// give `run`'s digest.
fn run_split(parser: &CpuParser, pool: &Pool, h: &Host, entries: &[u32]) -> [CpuSyntax; 2] {
    let opts = CpuOptions { file_entry: entries.to_vec(), ..CpuOptions::exact() };
    let toks: Tokens = h.tokens();
    let out = parser.parse(pool, &toks, &opts).unwrap();
    let all = parser.parse_all_bodies(pool, &toks, out, &opts).unwrap().0;
    let mut one = parser.parse(pool, &toks, &opts).unwrap();
    let mut errors = std::mem::take(&mut one.errors);
    for _ in 0..8 {
        if one.bodies.count == 0 {
            break;
        }
        one = parser.parse_bodies(pool, &toks, one, concorde_syntax::bodies::Select::All, &opts).unwrap();
        errors.append(&mut one.errors);
    }
    errors.sort_by_key(|e| (e.file, e.token));
    one.errors = errors;
    [all, one]
}

/// `run`'s digest, checked against the split calls when `deep`.
fn checked(parser: &CpuParser, pool: &Pool, h: &Host, entries: &[u32], deep: bool) -> (u64, String) {
    let (d, sum) = digest(&run(parser, pool, h, entries, deep));
    if deep {
        for (k, other) in run_split(parser, pool, h, entries).iter().enumerate() {
            assert_eq!(digest(other).0, d, "split calls ({k}) differ from parse_deep");
        }
    }
    (d, sum)
}

fn bench(args: &[String]) {
    let mut calls = read_calls(Path::new(&args[1]));
    let only: String = arg(args, "--only", String::new());
    if !only.is_empty() {
        calls.retain(|c| only.split(',').any(|o| o == c.name));
    }
    let runs: usize = arg(args, "--runs", 11);
    let threads: usize = arg(args, "--threads", 18);
    let gap = Duration::from_micros(arg(args, "--gap-us", 2000));
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let (big, small) = (Pool::new(threads), Pool::new(1));
    let mut times = vec![Vec::new(); calls.len()];
    for _ in 0..runs {
        for (i, c) in calls.iter().enumerate() {
            // Memory as in the front: the first call's buffers are faulted in ahead (`Syn::prefault_job`), and the
            // buffers of the calls after it are recycled (`concorde_cpu::recycle_start`).
            if i == 0 {
                concorde_cpu::recycle_stop();
                let opts = CpuOptions::exact();
                parser.prefault(&small, c.host.n(), c.host.n_files(), &opts).unwrap();
            } else if i == 1 {
                concorde_cpu::recycle_start(256 << 20);
            }
            // The front's calls come between other work: the pool's workers are parked when a call starts.
            std::thread::sleep(gap);
            let pool = if c.threads <= 1 { &small } else { &big };
            let t0 = Instant::now();
            let out = run(&parser, pool, &c.host, &c.entries, c.deep);
            times[i].push(t0.elapsed().as_secs_f64() * 1e6);
            drop(out);
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let mut total = 0.0;
    let mut totals: Vec<f64> = vec![0.0; runs];
    for (i, c) in calls.iter().enumerate() {
        for (r, t) in times[i].iter().enumerate() {
            totals[r] += t;
        }
        let m = med(&mut times[i].clone());
        total += m;
        if m >= 100.0 {
            println!(
                "{} n={} files={} threads={} deep={} median {:.0} us (min {:.0})",
                c.name,
                c.host.n(),
                c.host.n_files(),
                c.threads,
                c.deep as u8,
                m,
                times[i].iter().cloned().fold(f64::MAX, f64::min)
            );
        }
    }
    println!(
        "{} calls: sum of medians {:.0} us; per-run totals median {:.0} us, min {:.0}",
        calls.len(),
        total,
        med(&mut totals.clone()),
        totals.iter().cloned().fold(f64::MAX, f64::min)
    );
}

fn digest_calls(args: &[String]) {
    let calls = read_calls(Path::new(&args[1]));
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let (big, small) = (Pool::new(arg(args, "--threads", 18)), Pool::new(1));
    for c in &calls {
        let pool = if c.threads <= 1 { &small } else { &big };
        let (d, sum) = checked(&parser, pool, &c.host, &c.entries, c.deep);
        println!("call {} deep={} {d:016x} {sum}", c.name, c.deep as u8);
        // The other pool too: the result must not depend on the thread count.
        let other = if c.threads <= 1 { &big } else { &small };
        assert_eq!(digest(&run(&parser, other, &c.host, &c.entries, c.deep)).0, d, "call {}: thread count", c.name);
    }
}

fn digest_src(args: &[String]) {
    let lib = cpu_support::library_dir();
    let paths = cpu_support::rs_files(&lib);
    let (mut src, mut fs) = (Vec::new(), vec![0u32]);
    for p in &paths {
        src.extend_from_slice(&std::fs::read(p).unwrap());
        fs.push(src.len() as u32);
    }
    let out = concorde_lex::cpu::CpuLexer::new(8).lex_blocking(&src, &fs).unwrap();
    let h = Host {
        kind: out.kind().to_vec(),
        flags: out.flags().to_vec(),
        lo: out.lo().to_vec(),
        aux: out.aux().to_vec(),
        file_start: fs.clone(),
    };
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(arg(args, "--threads", 18));
    let all = run(&parser, &pool, &h, &[], true);
    let (d, sum) = checked(&parser, &pool, &h, &[], true);
    println!("src all {} files {} tokens {d:016x} {sum}", paths.len(), h.n());
    // Every file alone (with all its bodies), on one thread and on the pool.
    let small = Pool::new(1);
    let ft = all.trees.file_tok.as_slice().to_vec();
    let mut agg = Digest::new();
    for f in 0..paths.len() {
        let one = h.single_file(f, fs[f + 1] - fs[f], &ft);
        let pool = if one.n() <= 24_000 { &small } else { &pool };
        let (d, _) = checked(&parser, pool, &one, &[], true);
        agg.word(d as u32);
        agg.word((d >> 32) as u32);
    }
    println!("src files {} {:016x}", paths.len(), agg.0);
}

fn digest_soup(args: &[String]) {
    let cases: usize = arg(args, "--cases", 2000);
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let (pool, small) = (Pool::new(arg(args, "--threads", 18)), Pool::new(1));
    let mut seeds = Rng(0x5EED_CA11_0000_0001);
    let mut agg = Digest::new();
    let (mut errors, mut unsupported) = (0, 0);
    for case in 0..cases {
        let damage = [0, 0, 0, 30, 100][case % 5];
        let h = cpu_support::corpus(seeds.next(), 1 + seeds.below(6), damage);
        // Every seventh case with tiny capacities: the passes overflow and are rerun.
        let capacity = (case % 7 == 3).then_some((64, 4));
        let opts = CpuOptions { capacity, ..CpuOptions::exact() };
        let toks = h.tokens();
        let one = |pool: &Pool| -> Option<u64> {
            let out = parser.parse(pool, &toks, &opts).ok()?;
            let out = parser.parse_all_bodies(pool, &toks, out, &opts).ok()?.0;
            let d = digest(&out).0;
            let deep = parser.parse_deep(pool, &toks, &opts).ok()?.0;
            assert_eq!(digest(&deep).0, d, "case {case}: parse_deep differs from parse + parse_all_bodies");
            Some(d)
        };
        match one(if case % 2 == 0 { &small } else { &pool }) {
            Some(d) => {
                agg.word(d as u32);
                agg.word((d >> 32) as u32);
                errors += 1;
            }
            None => unsupported += 1,
        }
    }
    println!("soup {cases} cases ({unsupported} unsupported) {:016x}", agg.0);
    let _ = errors;
}

/// The biggest units of each pass of a call, by interpreter steps.
fn units(args: &[String]) {
    let mut calls = read_calls(Path::new(&args[1]));
    let only: String = arg(args, "--only", String::new());
    if !only.is_empty() {
        calls.retain(|c| only.split(',').any(|o| o == c.name));
    }
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(arg(args, "--threads", 18));
    for c in &calls {
        let opts = CpuOptions { file_entry: c.entries.clone(), ..CpuOptions::exact() };
        let toks = c.host.tokens();
        let mut out = parser.parse(&pool, &toks, &opts).unwrap();
        let mut pass = 0;
        loop {
            let mut u: Vec<_> = out.units.iter().collect();
            let total: u64 = u.iter().map(|u| u.result.steps as u64).sum();
            u.sort_by_key(|u| std::cmp::Reverse(u.result.steps));
            let top: Vec<String> = u
                .iter()
                .take(6)
                .map(|u| format!("{}@{}..{}e{}", u.result.steps, u.desc[0], u.desc[1], u.desc[3]))
                .collect();
            println!(
                "{} pass {pass}: {} units, {total} steps, busy max {:.0} mean {:.0} us; top {}",
                c.name,
                u.len(),
                out.stats.worker_busy_us.iter().cloned().fold(0.0, f64::max),
                out.stats.worker_busy_us.iter().sum::<f64>() / out.stats.worker_busy_us.len() as f64,
                top.join(" ")
            );
            if !c.deep || out.bodies.count == 0 || pass == 8 {
                break;
            }
            out = parser.parse_bodies(&pool, &toks, out, concorde_syntax::bodies::Select::All, &opts).unwrap();
            pass += 1;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("bench") => bench(&args),
        Some("digest") => digest_calls(&args),
        Some("units") => units(&args),
        Some("digest-src") => digest_src(&args),
        Some("digest-soup") => digest_soup(&args),
        _ => eprintln!("usage: cpu_calls bench|digest DIR [options] | digest-src | digest-soup [--cases N]"),
    }
}
