//! Body parsing on the CPU must produce the GPU's arena: every pass of `parse_bodies`, for all bodies and for
//! selected ones, with the GPU's decomposition (every status word identical) and with other cuts. Tokens come from
//! the GPU lexer. Run with `cargo test --release -p concorde-syntax --test cpu_bodies`.

mod cpu_support;

use concorde_syntax::cpu::{CpuOptions, CpuParser, Pool};
use concorde_syntax::grammar;
use concorde_syntax::parse::ParseLimits;
use cpu_support::soup::Rng;
use cpu_support::{Choice, Config, Gpu, Host, core_alloc_std, library_dir, lockstep, rs_files};
use std::time::Instant;

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

struct Env {
    gpu: Gpu,
    pool: Pool,
}

fn env(threads: usize) -> Env {
    Env { gpu: Gpu::new(), pool: Pool::new(threads) }
}

fn run(
    e: &Env,
    h: &Host,
    cfg: &Config,
    choose: &mut dyn FnMut(usize, usize) -> Choice,
) -> cpu_support::lockstep::Report {
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    lockstep(&e.gpu, &parser, &e.pool, h, cfg, choose).unwrap_or_else(|m| panic!("{m}")).expect("supported input")
}

fn all(_: usize, _: usize) -> Choice {
    Choice::All
}

fn cfg() -> Config {
    Config { max_passes: 8, ..Config::default() }
}

/// The body snippets of `tests/oracle.rs`: every expression and statement form, several files in one corpus.
const SNIPPETS: [&str; 21] = [
    "fn f(a: u8) -> u8 { let x = a + 1 * 2; x.foo(1, 2).bar }",
    "fn g() { let y: Vec<u8> = vec![1, 2]; if y.len() > 1 && y[0] == 1 { return; } else if let Some(z) = y.get(0) { drop(z) } else { loop { break } } }",
    "fn h(x: Option<u8>) -> u8 { match x { Some(n) if n > 3 => n, Some(0) | None => 0, Some(n) => { n + 1 } } }",
    "fn c() { let f = |a: u8, b| a + b; let g = move || -> u8 { 3 }; f(1, 2); g(); }",
    "struct S { a: u8, b: u8 } fn s() -> S { let a = 1; S { a, b: 2 } } fn t(s: S) -> u8 { let S { a, .. } = s; a as u8 + s.b }",
    "fn r() { for i in 0..10 { if i % 2 == 0 { continue } } 'a: loop { while true { break 'a; } } let _ = (1, 2).0; let t = ((1, 2), 3); t.0.1; }",
    "fn u(p: *const u8) -> u8 { unsafe { *p.add(1) } } fn v() { let a = [0u8; 4]; let b = &a[1..3]; let c = &mut [1, 2]; x = y = 3; a += 1; }",
    "fn w() { foo!(1, 2); bar! { x } let z = baz![1, 2]; println!(\"{}\", 1) }",
    "fn x() { fn inner() -> u8 { 1 } struct L; impl L { fn m(&self) {} } use std::mem; const K: u8 = 3; inner(); }",
    "fn y() { let v = Vec::<u8>::new(); let w = <u8 as Default>::default(); let n = a.b::<u8>(); let q = x as usize + y as u8; }",
    "fn z(a: i32, b: i32) -> bool { -a < b || !(a == b) && a >= 0 || a << 2 >> 1 == b & 3 | 4 ^ 5 }",
    "const N: usize = 3 + 4; static S: [u8; N] = [0; N]; enum E { A = 1 + 2, B } fn arr(a: [u8; 2 * 3]) {}",
    "async fn af() { let x = async { 1 }.await; let y = async move { x }; y.await?; }",
    "fn lc() { if let Some(a) = x && a > 1 && let Ok(b) = y { } while let Some(i) = it.next() { } let Some(q) = r else { return }; }",
    "fn rg() { let a = ..; let b = 1..; let c = ..2; let d = 1..=2; let e = ..=3; for _ in 0.. {} match x { 1..=3 => {}, _ => {} } }",
    "fn blk() { { 1 } { 2 } if a { 1 } else { 2 }.to_string(); match a { _ => 1 }.foo(); unsafe { f() } - 1; let _ = 1; }",
    "fn attrs() { #[allow(unused)] let x = 1; #[cfg(a)] foo(); let s = S { #[cfg(b)] a: 1, c }; let t = [#[cfg(x)] 1, 2]; }",
    "fn py() { let c = #[coroutine] || { 1.yield; x.f().yield; }; } unsafe extern \"C\" { unsafe static A: u8; }",
    "fn bare_dyn(boxed: Box<Any + 'static>) { let _ = (boxed as Box<Any + 'static>); let _ = Box::<error::Error + Send + Sync>::from(0); let _ = 1 as usize + 2; }",
    "fn pm() { let v = 1.match { 2 => Some(0), _ => None }.match { None => Ok(true), Some(_) => Err(1) }; x.y.match { _ => {} } }",
    "fn pr() { if let ::A ... ::m::B = 1 {} match x { ::A ..= ::m::B => {}, ::A.. => {}, <T>::MIN ..= <T as Tr>::MAX => {}, _ => {} } }",
];

#[test]
fn snippet_bodies_match() {
    let e = env(4);
    let files: Vec<&[u8]> = SNIPPETS.iter().map(|s| s.as_bytes()).collect();
    let h = e.gpu.lex_sources(&files);
    let rep = run(&e, &h, &cfg(), &mut all);
    assert!(rep.passes >= 2, "nested items need a second pass, ran {}", rep.passes);
    assert!(rep.last.errors.is_empty(), "{:?}", rep.last.errors.first());
    // The other decompositions: the arena only.
    for coarse in [true, false] {
        for body in [None, Some((2, 1)), Some((8, 2)), Some((32, 8))] {
            let c = Config { coarse, body, ..cfg() };
            let r = run(&e, &h, &c, &mut all);
            assert_eq!(r.last.arena, rep.last.arena, "coarse {coarse} body {body:?}");
        }
    }
}

/// The constructs of the grammar check's last gaps: fn delegation (`reuse`, items, statements, lists, globs,
/// `reuse impl`), ergonomic clones (`use ||`, `x.use`), pin ergonomics (`&pin mut T`, `&pin const x`, `&pin mut
/// self`), `for await`, return-type notation and a brace macro call inside a match arm's expression.
#[test]
fn new_syntax_bodies_match() {
    let e = env(4);
    let src: [&[u8]; 6] = [
        b"fn re() { reuse to_reuse::foo; #[inline] reuse foo as bar { self + 1 } let v = x.use; let c = use || x; \
          let d = use |a| a + 1; let f = async use || 1; use std::mem; reuse::m!(1); let reuse = 1; reuse + 1 }",
        b"trait T { reuse Tr::{a, b as c}; } impl T for S { reuse <F as Tr>::* { self.0 } reuse Tr::bar { self.0 } } \
          reuse impl Tr for W { self.0 } reuse impl<X> Tr for V<X>; mod m { reuse super::f; }",
        b"fn pn(x: &pin mut T, y: &'a pin const U, z: &pin) { let a = &pin mut b; let c = &pin const d; let e = &pin; } \
          impl S { fn m(&pin mut self) {} fn n(&'a pin const self) {} }",
        b"async fn fa() { for await x in s { } 'l: for await y in t { } for z in u { } }",
        b"fn rtn<T: Tr<foo(..): Send, Item = u8>>() where T::bar(..): Send, T: Fn(u8) -> u8 {}",
        b"fn arms() { match x { X if false => unit! {} | X, X if false => if true {} | X if false => {} X => {} } }",
    ];
    let h = e.gpu.lex_sources(&src);
    let rep = run(&e, &h, &cfg(), &mut all);
    assert!(rep.last.errors.is_empty(), "{:?}", rep.last.errors.first());
    for coarse in [true, false] {
        for body in [None, Some((2, 1)), Some((8, 2)), Some((32, 8))] {
            let c = Config { coarse, body, ..cfg() };
            let r = run(&e, &h, &c, &mut all);
            assert_eq!(r.last.arena, rep.last.arena, "coarse {coarse} body {body:?}");
        }
    }
}

/// Edition 2015 (`concorde_lex::mark_edition`): `try`, `async`, `await` and `dyn` as identifiers, `dyn` as a trait
/// object where a bound follows (also in a cast type a cut must skip: `as &dyn Tr<A, B>` in an argument list).
#[test]
fn edition_2015_bodies_match() {
    let e = env(4);
    let src: [&[u8]; 3] = [
        b"fn e() { let try = 1; let async = 2; let await = 3; let dyn = 4; try!(x); let y = s.await; r#try!(z); try + dyn }",
        b"fn d(x: &dyn Tr, y: Box<dyn Tr + Send>) -> Box<dyn Fn(u8) -> u8> { let a = x as &dyn Tr; let b = dyn::f(); \
          f(a as &dyn Tr<A, B>, b, c, a as &dyn Tr<C, D>, dyn) }",
        b"fn gen() { let gen = 1; fn inner(dyn: &dyn Tr) {} gen + 1 }",
    ];
    let mut h = e.gpu.lex_sources(&src);
    let n = h.n();
    concorde_lex::mark_edition(&h.kind[..n], &mut h.flags[..n], &h.aux[..n], 2015);
    let rep = run(&e, &h, &cfg(), &mut all);
    assert!(rep.last.errors.is_empty(), "{:?}", rep.last.errors.first());
    for coarse in [true, false] {
        for body in [None, Some((2, 1)), Some((8, 2)), Some((32, 8))] {
            let c = Config { coarse, body, ..cfg() };
            let r = run(&e, &h, &c, &mut all);
            assert_eq!(r.last.arena, rep.last.arena, "coarse {coarse} body {body:?}");
        }
    }
}

#[test]
fn core_alloc_std_bodies_match() {
    let e = env(threads());
    let h = e.gpu.lex_paths(&core_alloc_std());
    let started = Instant::now();
    let rep = run(&e, &h, &cfg(), &mut all);
    println!(
        "{} tokens: {} nodes in {} body passes, {} errors, {:.1} s",
        h.n(),
        rep.last.n_nodes,
        rep.passes,
        rep.last.errors.len(),
        started.elapsed().as_secs_f64()
    );
    let coarse = run(&e, &h, &Config { coarse: true, ..cfg() }, &mut all);
    assert_eq!(coarse.last.arena, rep.last.arena, "coarse cuts");
}

/// Selected bodies: every kth entry, a prefix, the last one, a seeded random sample in random order, nothing, and
/// then all the rest, pass after pass.
#[test]
fn selected_bodies_match() {
    let e = env(threads());
    let h = e.gpu.lex_paths(&core_alloc_std());
    type Plan<'a> = &'a dyn Fn(usize, usize) -> Choice;
    let plans: [(&str, Plan); 6] = [
        ("every 7th", &|pass, n| {
            if pass == 0 { Choice::Indices((0..n as u32).step_by(7).collect()) } else { Choice::All }
        }),
        ("first 100, then every 3rd", &|pass, n| match pass {
            0 => Choice::Indices((0..n.min(100) as u32).collect()),
            1 => Choice::Indices((0..n as u32).step_by(3).collect()),
            _ => Choice::All,
        }),
        ("the last one", &|pass, n| if pass == 0 { Choice::Indices(vec![n as u32 - 1]) } else { Choice::All }),
        ("nothing, then all", &|pass, _| if pass == 0 { Choice::Indices(vec![]) } else { Choice::All }),
        ("random sample, shuffled", &|pass, n| {
            if pass > 0 {
                return Choice::All;
            }
            let mut rng = Rng(0xB0D1E5 + n as u64);
            let mut v: Vec<u32> = (0..n as u32).filter(|_| rng.chance(10)).collect();
            for i in (1..v.len()).rev() {
                v.swap(i, rng.below(i + 1));
            }
            Choice::Indices(v)
        }),
        ("small bodies only", &|pass, n| {
            if pass == 0 { Choice::Indices((0..n as u32).filter(|i| i % 11 < 2).collect()) } else { Choice::All }
        }),
    ];
    for (name, plan) in plans {
        let r = run(&e, &h, &cfg(), &mut |pass, n| plan(pass, n));
        println!("{name}: {} passes, {} nodes", r.passes, r.last.n_nodes);
    }
}

/// Header and body decompositions, each against the GPU with the same limits (every status word) and against the
/// default arena.
#[test]
fn body_and_header_cuts_match() {
    let e = env(threads());
    let h = e.gpu.lex_paths(&core_alloc_std());
    let default = run(&e, &h, &cfg(), &mut all);
    for (split_big, chunk) in [(u32::MAX, 512), (2048, 512), (256, 64), (64, 16), (16, 1)] {
        let mut lim = ParseLimits::for_tokens(h.n(), h.n_files());
        lim.split_big = split_big;
        lim.chunk = chunk;
        let c = Config { header: Some(lim), ..cfg() };
        let r = run(&e, &h, &c, &mut all);
        assert_eq!(r.last.arena, default.last.arena, "header split_big {split_big} chunk {chunk}");
    }
    for body in [(u32::MAX, 512), (96, 48), (32, 8), (8, 1), (2, 1)] {
        let r = run(&e, &h, &Config { body: Some(body), ..cfg() }, &mut all);
        assert_eq!(r.last.arena, default.last.arena, "body split {body:?}");
    }
}

#[test]
fn body_parse_is_deterministic_across_thread_counts() {
    let lib = library_dir();
    let h = Gpu::new().lex_paths(&rs_files(&lib.join("core/src")));
    for t in [1, 3, threads(), 2 * threads()] {
        let e = env(t);
        for _ in 0..2 {
            run(&e, &h, &cfg(), &mut all);
            run(&e, &h, &Config { coarse: true, ..cfg() }, &mut all);
        }
    }
}

/// Capacities that are too small are detected and the pass rerun with larger ones.
#[test]
fn body_capacity_overflow_reruns_and_matches() {
    let e = env(4);
    let files: Vec<&[u8]> = SNIPPETS.iter().map(|s| s.as_bytes()).collect();
    let h = e.gpu.lex_sources(&files);
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let s = e.gpu.session(&h);
    let gpu_res = {
        let res = s.headers(None);
        let table = s.table(&res);
        s.bodies(res, &table, concorde_syntax::bodies::Select::All, None)
    };
    let cpu = parser.parse(&e.pool, &h.tokens(), &CpuOptions::exact()).unwrap();
    let opts = CpuOptions { capacity: Some((16, 1)), ..CpuOptions::exact() };
    let cpu = parser.parse_bodies(&e.pool, &h.tokens(), cpu, concorde_syntax::bodies::Select::All, &opts).unwrap();
    assert!(cpu.stats.reruns >= 2, "reruns {}", cpu.stats.reruns);
    cpu_support::compare(&s.out(&gpu_res), &cpu, true).unwrap();
}

/// Bodies that stress the machine's limits: operator and method chains that start thousands of nodes at one token,
/// nesting deep enough to need a bigger stack, and nesting past the stack limit (an error on both paths).
#[test]
fn pathological_bodies_match() {
    let e = env(4);
    let sum = format!("fn sum() -> u64 {{ {}1 }}", "1 + ".repeat(6000));
    let chain = format!("fn chain(x: X) {{ x{}; }}", ".a(1, 2)".repeat(2500));
    let parens = format!("fn parens() {{ {}1{}; }}", "(".repeat(700), ")".repeat(700));
    let blocks = format!("fn blocks() {{ {}{} }}", "{ ".repeat(400), "} ".repeat(400));
    let ifs = format!("fn ifs(a: u8) -> u8 {{ {}{{ 0 }} }}", "if a == 1 { 1 } else ".repeat(900));
    let arms = format!("fn arms(a: u8) -> u8 {{ match a {{ {} _ => 0 }} }}", "1 | 2 => 5, ".repeat(3000));
    let lets = format!("fn lets() {{ {} }}", "let a = (1, [2, 3], S { x: 4 }); ".repeat(2000));
    let too_deep = format!("fn deep() {{ {}1{}; }}", "(".repeat(12000), ")".repeat(12000));
    for (name, src, errors) in [
        ("sum", &sum, false),
        ("chain", &chain, false),
        ("parens", &parens, false),
        ("blocks", &blocks, false),
        ("ifs", &ifs, false),
        ("arms", &arms, false),
        ("lets", &lets, false),
        ("too deep", &too_deep, true),
    ] {
        let h = e.gpu.lex_sources(&[src.as_bytes()]);
        println!("{name}: {} tokens", h.n());
        for coarse in [false, true] {
            let c = Config { coarse, ..cfg() };
            let r = if errors {
                try_run(&e, &h, &c).unwrap_or_else(|m| panic!("{name}: {m}"))
            } else {
                run(&e, &h, &c, &mut all)
            };
            assert_eq!(!r.last.errors.is_empty(), errors, "{name}: {:?}", r.last.errors.first());
        }
    }
}

fn try_run(e: &Env, h: &Host, cfg: &Config) -> Result<cpu_support::lockstep::Report, String> {
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    lockstep(&e.gpu, &parser, &e.pool, h, cfg, &mut all).map(|r| r.expect("supported input"))
}

/// `parse_all_bodies` on both paths: the same arena, and the errors of all passes merged the same way (damaged soup
/// corpora have errors in headers and in bodies).
#[test]
fn parse_all_bodies_merges_errors_like_the_gpu() {
    let e = env(4);
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let mut seeds = Rng(0xA11_B0D1E5);
    let (mut with_errors, mut total) = (0, 0);
    for case in 0..60 {
        let h = cpu_support::corpus(seeds.next(), 1 + seeds.below(4), [0, 30, 100][case % 3]);
        let s = e.gpu.session(&h);
        let gpu = s.headers(None);
        let (gpu, gpu_passes) = e.gpu.parser.parse_all_bodies(&e.gpu.ctx, s.trees(), &s.input(), gpu).unwrap();
        let cpu = match parser.parse(&e.pool, &h.tokens(), &CpuOptions::exact()) {
            Ok(c) => c,
            Err(m) if m.contains("across the file boundary") => continue,
            Err(m) => panic!("case {case}: {m}"),
        };
        let (cpu, cpu_passes) = parser.parse_all_bodies(&e.pool, &h.tokens(), cpu, &CpuOptions::exact()).unwrap();
        assert_eq!(gpu_passes, cpu_passes, "case {case}");
        let out = s.out(&gpu);
        // The final pass is compared as usual (this covers the merged error list, which `compare` checks).
        cpu_support::compare(&out, &cpu, false).unwrap_or_else(|m| panic!("case {case}: {m}"));
        with_errors += !out.errors.is_empty() as usize;
        total += 1;
    }
    assert!(with_errors * 4 > total, "{with_errors} of {total} corpora had errors");
}

/// Every `.rs` file of the toolchain's library on its own (headers and every body pass), then the whole library
/// (55 MB) as one corpus.
#[test]
fn every_library_file_bodies_match() {
    let e = env(threads());
    let paths = rs_files(&library_dir());
    let h = e.gpu.lex_paths(&paths);
    let file_tok: Vec<u32> = h.file_start.iter().map(|&start| h.lo.partition_point(|&l| l < start) as u32).collect();
    let started = Instant::now();
    let (mut checked, mut with_errors, mut passes) = (0, 0, 0);
    for (f, path) in paths.iter().enumerate() {
        let one = h.single_file(f, h.file_start[f + 1] - h.file_start[f], &file_tok);
        if one.n() == 0 {
            continue;
        }
        let program = grammar::build().unwrap();
        let parser = CpuParser::new(&program).unwrap();
        // The GPU's decomposition (every status word), then the coarse one (the arena).
        for coarse in [false, true] {
            let c = Config { coarse, ..cfg() };
            let rep = lockstep(&e.gpu, &parser, &e.pool, &one, &c, &mut all)
                .unwrap_or_else(|m| panic!("{} (coarse {coarse}): {m}", path.display()))
                .expect("one file is always supported");
            with_errors += !rep.last.errors.is_empty() as usize;
            passes += rep.passes;
        }
        checked += 1;
    }
    println!(
        "{checked} files identical in {passes} body passes, exact and coarse ({with_errors} runs with parse errors) in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let rep = run(&e, &h, &cfg(), &mut all);
    println!("whole library: {} nodes, {} passes", rep.last.n_nodes, rep.passes);
}
