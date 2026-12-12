//! Error paths and hostile input: the CPU parser must produce the GPU's arena and error list for sources with parse
//! errors, damaged token buffers (unbalanced and mismatched delimiters), a stack overflow and random token soup.
//! Run with `cargo test --release -p concorde-syntax --test cpu_errors`.

mod cpu_support;

use concorde_lex::TokenKind as K;
use concorde_syntax::cpu::{CpuOptions, CpuParser, Pool};
use concorde_syntax::grammar;
use concorde_syntax::parse::ParseLimits;
use concorde_syntax::program::Program;
use cpu_support::lockstep::{Choice, Config, lockstep};
use cpu_support::soup::Rng;
use cpu_support::{Gpu, Host, compare};

/// Stack words the GPU stack-limit test stops growing at (see `stack_limit_matches`).
const TEST_MAX_STACK: usize = 512;

struct Env {
    gpu: Gpu,
    program: Program,
    pool: Pool,
}

fn env() -> Env {
    Env { gpu: Gpu::new(), program: grammar::build().unwrap(), pool: Pool::new(6) }
}

enum Verdict {
    Same { errors: usize, passes: usize, nodes: usize },
    Unsupported,
}

/// The header pass and then every body pass on both paths (GPU decomposition: every status word compared).
fn check_with_bodies(e: &Env, h: &Host) -> Result<Verdict, String> {
    let parser = CpuParser::new(&e.program).unwrap();
    let cfg = Config { max_passes: 8, ..Config::default() };
    Ok(match lockstep(&e.gpu, &parser, &e.pool, h, &cfg, &mut |_, _| Choice::All)? {
        None => Verdict::Unsupported,
        Some(r) => Verdict::Same { errors: r.last.errors.len(), passes: r.passes, nodes: r.last.n_nodes },
    })
}

/// Parses `h` on both paths with the GPU's decomposition and compares everything, unit status words included.
fn check(e: &Env, h: &Host) -> Verdict {
    try_check(e, h).unwrap_or_else(|m| panic!("{m}"))
}

fn try_check(e: &Env, h: &Host) -> Result<Verdict, String> {
    let parser = CpuParser::new(&e.program).unwrap();
    let g = e.gpu.parse(h, None);
    match parser.parse(&e.pool, &h.tokens(), &CpuOptions::exact()) {
        Ok(c) => compare(&g, &c, true)?,
        Err(m) if m.contains("across the file boundary") => return Ok(Verdict::Unsupported),
        Err(m) => return Err(m),
    }
    Ok(Verdict::Same { errors: g.errors.len(), passes: 0, nodes: g.n_nodes })
}

#[test]
fn syntax_errors_are_reported_like_the_gpu() {
    let e = env();
    let sources: [&[u8]; 4] = [
        b"fn a() {} struct S;",
        b"fn b() {} struct T(u8) enum E { A }",
        b"const C: u8 = 1;",
        b"impl X { fn g() {} fn h(self: ) {} } pub(in) struct Z;",
    ];
    let h = e.gpu.lex_sources(&sources);
    match check(&e, &h) {
        Verdict::Same { errors, .. } => assert!(errors >= 2, "expected parse errors, saw {errors}"),
        Verdict::Unsupported => panic!("plain parse errors must be supported"),
    }
    // Errors inside big units that the GPU's decomposition cuts into chunks.
    let mut big = String::new();
    for i in 0..300 {
        big.push_str(&format!("fn f{i}(a: u8) -> Vec<u8> {{ }}\n"));
    }
    big.push_str(&format!("impl X {{ {} struct }}", "fn g() {} ".repeat(400)));
    let h = e.gpu.lex_sources(&[big.as_bytes(), b"fn ok() {}"]);
    assert!(matches!(check(&e, &h), Verdict::Same { errors, .. } if errors >= 1));
}

/// The scenarios of `tests/tree.rs`: a missing `}`, an extra `}`, a mismatched `)`/`]`, among clean files.
#[test]
fn damaged_delimiters_match() {
    let e = env();
    let files: [&[u8]; 5] = [b"fn a() { }", b"fn b() { ( ) }", b"fn c() { }", b"fn d() { ( ) }", b"fn e() {}"];
    let clean = e.gpu.lex_sources(&files);
    let first = |h: &Host, f: usize| h.lo.iter().position(|&l| l >= h.file_start[f]).unwrap();
    let remove = |h: &mut Host, i: usize| {
        h.kind.remove(i);
        h.flags.remove(i);
        h.lo.remove(i);
        h.aux.remove(i);
    };
    let dup = |h: &mut Host, i: usize| {
        h.kind.insert(i, h.kind[i]);
        h.flags.insert(i, h.flags[i]);
        h.lo.insert(i, h.lo[i]);
        h.aux.insert(i, h.aux[i]);
    };
    let mut h = clean.clone();
    let d = first(&h, 3);
    let d_close = (d..).find(|&i| h.kind[i] == K::CloseParen as u8).unwrap();
    h.kind[d_close] = K::CloseBracket as u8;
    let at = first(&h, 3) - 1;
    dup(&mut h, at);
    let b_last = first(&h, 2) - 1;
    remove(&mut h, b_last);
    assert!(matches!(check(&e, &h), Verdict::Same { errors, .. } if errors == 3));
    // One file with a missing close, followed by a file with an extra close: the leftovers match across files.
    let mut h = clean.clone();
    let a_last = first(&h, 1) - 1;
    remove(&mut h, a_last);
    let _ = check(&e, &h);
    let mut h = clean.clone();
    let at = first(&h, 2) - 1;
    dup(&mut h, at);
    let _ = check(&e, &h);
}

/// Capacities that are too small are detected and the parse rerun with larger ones, never silently truncated.
#[test]
fn capacity_overflow_reruns_and_matches() {
    let e = env();
    let mut src = String::new();
    for i in 0..300 {
        src.push_str(&format!("fn f{i}(a: u8) -> Vec<u8> {{ }}\n"));
    }
    src.push_str(&format!("impl X {{ {} }}", "fn g() {} ".repeat(400)));
    let h = e.gpu.lex_sources(&[src.as_bytes(), b"struct S;"]);
    let g = e.gpu.parse(&h, None);
    let parser = CpuParser::new(&e.program).unwrap();
    let opts = CpuOptions { capacity: Some((64, 2)), ..CpuOptions::exact() };
    let c = parser.parse(&e.pool, &h.tokens(), &opts).unwrap();
    assert!(c.stats.reruns >= 3, "reruns {}", c.stats.reruns);
    compare(&g, &c, true).unwrap();
}

/// The stack limit on the GPU, lowered to `TEST_MAX_STACK` words so that exceeding it takes shallow nesting and a few
/// milliseconds of GPU time: both paths report the same error.
#[test]
fn stack_limit_matches() {
    let e = env();
    let deep = format!("type T = {}u8{};", "Vec<".repeat(120), ">".repeat(120));
    let h = e.gpu.lex_sources(&[deep.as_bytes()]);
    let mut lim = ParseLimits::for_tokens(h.n(), h.n_files());
    lim.max_stack_words = TEST_MAX_STACK;
    let g = e.gpu.parse(&h, Some(lim));
    let parser = CpuParser::new(&e.program).unwrap();
    let opts = CpuOptions { stack_words: TEST_MAX_STACK as u32, ..CpuOptions::exact() };
    let c = parser.parse(&e.pool, &h.tokens(), &opts).unwrap();
    compare(&g, &c, true).unwrap();
    assert_eq!(g.errors.len(), 1, "{:?}", g.errors);
}

/// Nesting that grows the GPU stack (several retries) but fits: the same arena on both paths.
#[test]
fn moderate_nesting_matches() {
    let e = env();
    let ok = format!("type T = {}u8{};", "Vec<".repeat(100), ">".repeat(100));
    let h = e.gpu.lex_sources(&[ok.as_bytes()]);
    assert!(matches!(check(&e, &h), Verdict::Same { errors: 0, .. }));
}

/// The real cap (`MAX_STACK_WORDS`, 8192 words, which `CpuOptions::exact` runs with directly) is reported, on the CPU
/// only: the GPU needs well over 100 ms in one command buffer to get there.
#[test]
fn stack_limit_at_the_real_cap_is_reported() {
    let e = env();
    let deep = format!("type T = {}u8{};", "Vec<".repeat(900), ">".repeat(900));
    let h = e.gpu.lex_sources(&[deep.as_bytes()]);
    let parser = CpuParser::new(&e.program).unwrap();
    let c = parser.parse(&e.pool, &h.tokens(), &CpuOptions::exact()).unwrap();
    assert_eq!(c.errors.len(), 1, "{:?}", c.errors);
    assert!(c.errors[0].message.contains("stack limit of 8192 words"), "{}", c.errors[0].message);
}

/// Random grammar-shaped token streams with and without damage (`CONCORDE_FUZZ_CASES` corpora, default 400).
#[test]
fn random_token_soup_matches() {
    let e = env();
    let (mut same, mut unsupported, mut with_errors) = (0, 0, 0);
    let mut seeds = Rng(0xE215_0000_0001);
    let cases = std::env::var("CONCORDE_FUZZ_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    for case in 0..cases {
        let damage = [0, 0, 30, 100][case % 4];
        let h = cpu_support::corpus(seeds.next(), 1 + seeds.below(6), damage);
        let seed_info = format!("case {case}, {} files, {} tokens", h.n_files(), h.n());
        let with_bodies = case % 2 == 1;
        let verdict = if with_bodies { check_with_bodies(&e, &h) } else { try_check(&e, &h) };
        match verdict.unwrap_or_else(|m| panic!("{seed_info}: {m}")) {
            Verdict::Same { errors, .. } => {
                same += 1;
                with_errors += (errors > 0) as usize;
            }
            Verdict::Unsupported => unsupported += 1,
        }
    }
    println!("{same} corpora identical ({with_errors} with errors), {unsupported} unsupported");
    assert!(unsupported * 50 <= cases && with_errors * 10 > cases && with_errors < same);
}

/// Token soup with statements and expressions (`CONCORDE_FUZZ_CASES` corpora, default 400): header and body passes,
/// valid and damaged, on every corpus.
#[test]
fn random_body_soup_matches() {
    let e = env();
    let (mut same, mut unsupported, mut with_errors, mut passes, mut nodes, mut fuel) = (0, 0, 0, 0, 0, 0);
    let mut seeds = Rng(0xE215_0000_0B0D);
    let cases = std::env::var("CONCORDE_FUZZ_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    for case in 0..cases {
        let damage = [0, 0, 0, 30, 100][case % 5];
        let h = cpu_support::corpus(seeds.next(), 1 + seeds.below(5), damage);
        let seed_info = format!("case {case}, {} files, {} tokens", h.n_files(), h.n());
        // Damaged input on which the grammar makes no progress: the CPU twin's unit runs out of its budget, and the
        // GPU parse fails with the fuel error (docs/GPU-SAFETY.md) instead of reporting a syntax error.
        if cpu_runs_out_of_fuel(&e, &h) {
            println!("{seed_info}: the grammar runs out of fuel");
            fuel += 1;
            continue;
        }
        match check_with_bodies(&e, &h).unwrap_or_else(|m| panic!("{seed_info}: {m}")) {
            Verdict::Same { errors, passes: p, nodes: n } => {
                same += 1;
                with_errors += (errors > 0) as usize;
                passes += p;
                nodes += n;
            }
            Verdict::Unsupported => unsupported += 1,
        }
    }
    println!(
        "{same} corpora identical ({with_errors} with errors), {unsupported} unsupported, {fuel} out of fuel, {passes} \
         body passes, {nodes} nodes"
    );
    assert!(unsupported * 50 <= cases && fuel * 50 <= cases && with_errors * 10 > cases && with_errors < same);
}

/// Whether the CPU twin's header pass or one of its body passes has a unit that ran out of its budget.
fn cpu_runs_out_of_fuel(e: &Env, h: &Host) -> bool {
    let parser = CpuParser::new(&e.program).unwrap();
    let (toks, opts) = (h.tokens(), CpuOptions::exact());
    let out = |c: &concorde_syntax::cpu::CpuSyntax| {
        c.units.iter().any(|u| u.result.err_code & !0xFFF == concorde_syntax::isa::ERR_FUEL)
    };
    let Ok(mut cpu) = parser.parse(&e.pool, &toks, &opts) else { return false };
    for _ in 0..8 {
        if out(&cpu) {
            return true;
        }
        if cpu.bodies.count == 0 {
            return false;
        }
        match parser.parse_bodies(&e.pool, &toks, cpu, concorde_syntax::bodies::Select::All, &opts) {
            Ok(c) => cpu = c,
            Err(_) => return false,
        }
    }
    out(&cpu)
}

/// A token as the debugging aids print it.
fn token_text(h: &Host, i: usize) -> String {
    match K::from_u8(h.kind[i]).unwrap() {
        K::Ident => {
            if h.aux[i] < 60 {
                concorde_lex::sym::PRESEEDED[h.aux[i] as usize].to_string()
            } else {
                format!("id{}", h.aux[i])
            }
        }
        K::Punct => format!("{}{}", h.aux[i] as u8 as char, if h.flags[i] & 1 != 0 { "~" } else { "" }),
        K::OpenParen => "(".into(),
        K::CloseParen => ")".into(),
        K::OpenBracket => "[".into(),
        K::CloseBracket => "]".into(),
        K::OpenBrace => "{".into(),
        K::CloseBrace => "}".into(),
        K::Lifetime => format!("'l{}", h.aux[i]),
        k => format!("<{k:?}>"),
    }
}

/// Debugging aid: `CONCORDE_REPLAY_CASE=2450 cargo test --release -p concorde-syntax --test cpu_errors replay -- --ignored --nocapture`.
#[test]
#[ignore]
fn replay_case() {
    let case: usize = std::env::var("CONCORDE_REPLAY_CASE").unwrap().parse().unwrap();
    let e = env();
    let mut seeds = Rng(0xE215_0000_0001);
    let mut h = Host::default();
    for c in 0..=case {
        let damage = [0, 0, 30, 100][c % 4];
        h = cpu_support::corpus(seeds.next(), 1 + seeds.below(6), damage);
    }
    let g = e.gpu.parse(&h, None);
    let text = |i: usize| token_text(&h, i);
    if let Some(er) = g.errors.first() {
        let t = er.token as usize;
        println!(
            "tokens {}..{}: {}",
            er.unit_range.0,
            t + 4,
            (er.unit_range.0 as usize - 8..(t + 4).min(h.n())).map(text).collect::<Vec<_>>().join(" ")
        );
    }
    println!("gpu: {} nodes, {} units, errors {:?}", g.n_nodes, g.units, g.errors);
    let parser = CpuParser::new(&e.program).unwrap();
    let c = parser.parse(&e.pool, &h.tokens(), &CpuOptions::exact()).unwrap();
    println!("cpu: {} nodes, {} units, reruns {}, errors {:?}", c.ast.n_nodes, c.units.len(), c.stats.reruns, c.errors);
}

/// Debugging aid: which errors do undamaged soup corpora produce (the generator should mostly make valid code)?
/// `cargo test --release -p concorde-syntax --test cpu_errors survey -- --ignored --nocapture`.
#[test]
#[ignore]
fn soup_error_survey() {
    let e = env();
    let mut seeds = Rng(0xE215_0000_0B0D);
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    let (mut corpora, mut bad) = (0, 0);
    for _ in 0..400 {
        let h = cpu_support::corpus(seeds.next(), 1 + seeds.below(5), 0);
        let s = e.gpu.session(&h);
        let mut res = s.headers(None);
        for _ in 0..8 {
            let table = s.table(&res);
            if table.is_empty() {
                break;
            }
            res = s.bodies(res, &table, concorde_syntax::bodies::Select::All, None);
        }
        corpora += 1;
        bad += !res.errors.is_empty() as usize;
        for er in &res.errors {
            let key = er.message.chars().take(70).collect::<String>();
            let seen = counts.entry(key.clone()).or_default();
            if *seen < 2 && er.unit_range.1 > er.unit_range.0 {
                let (lo, t) = (er.unit_range.0 as usize, er.token as usize);
                let ctx: Vec<_> =
                    (lo.max(t.saturating_sub(10))..(t + 4).min(h.n())).map(|i| token_text(&h, i)).collect();
                println!("{key}: unit {lo}..{} at {t}: {}", er.unit_range.1, ctx.join(" "));
            }
            *seen += 1;
        }
    }
    println!("{bad} of {corpora} undamaged corpora have errors");
    let mut v: Vec<_> = counts.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1));
    for (m, c) in v.iter().take(15) {
        println!("{c:5} {m}");
    }
}
