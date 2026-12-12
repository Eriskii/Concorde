//! The CPU parser's calls against each other and against the arena they make, with no GPU: `parse_deep` (every pass,
//! one relocation), `parse` + `parse_all_bodies` and `parse` + one `parse_bodies` per pass must give the same arena,
//! body table, errors and units, and every body table must be the one the arena shows (the body nodes of subtree size
//! 1, in arena order), although the passes find it on the record pool. Inputs: the soup corpora of the fuzz tests
//! (valid and damaged, some with capacities so small that passes are rerun) and every file of the library alone.
//! `cpu_calls digest*` (examples) compares the same results with another build of the parser.

mod cpu_support;

use concorde_syntax::ast::{CONST_ARG, FN_BODY};
use concorde_syntax::bodies::Select;
use concorde_syntax::cpu::{CpuOptions, CpuParser, CpuSyntax, Pool};
use concorde_syntax::grammar;
use concorde_syntax::isa::ENTRY_BODY_BASE;
use cpu_support::Host;
use cpu_support::soup::Rng;

/// The body table as the arena shows it: `(node, lo, hi, entry)` of every body node with no children, in arena order.
fn table_of_arena(c: &CpuSyntax) -> Vec<[u32; 4]> {
    let (a, n) = (&c.ast, c.ast.n_nodes);
    let (head, size) = (&a.head.as_slice()[..n], &a.size.as_slice()[..n]);
    (0..n)
        .filter(|&i| (FN_BODY as u32..=CONST_ARG as u32).contains(&(head[i] & 0xFFFF)) && size[i] == 1)
        .map(|i| {
            let entry = ENTRY_BODY_BASE + ((head[i] & 0xFFFF) - FN_BODY as u32);
            [i as u32, a.tok_lo.as_slice()[i], a.tok_hi.as_slice()[i], entry]
        })
        .collect()
}

fn check_table(c: &CpuSyntax, what: &str) {
    let k = c.bodies.count;
    let (nodes, units) = (&c.bodies.nodes.as_slice()[..k], &c.bodies.units.as_slice()[..k]);
    let got: Vec<[u32; 4]> = (0..k).map(|i| [nodes[i], units[i][0], units[i][1], units[i][3]]).collect();
    assert_eq!(got, table_of_arena(c), "{what}: the body table is not the arena's");
    for i in 0..k {
        assert_eq!(units[i][2], c.ast.rec.as_slice()[nodes[i] as usize], "{what}: owner of body {i}");
    }
}

/// What must be equal between two results: the arena columns and positions, the body table, the errors and the
/// units as a multiset.
type Shape = (Vec<Vec<u32>>, Vec<[u32; 4]>, Vec<(usize, u32, (u32, u32), String)>, Vec<[u32; 7]>);

fn shape(c: &CpuSyntax) -> Shape {
    let (a, n) = (&c.ast, c.ast.n_nodes);
    let mut cols: Vec<Vec<u32>> = [&a.head, &a.parent, &a.size, &a.tok_lo, &a.tok_hi, &a.payload]
        .iter()
        .map(|b| b.as_slice()[..n].to_vec())
        .collect();
    cols.push(c.positions.s.as_slice()[..c.positions.n + 1].to_vec());
    let k = c.bodies.count;
    let table = (0..k)
        .map(|i| {
            let u = c.bodies.units.as_slice()[i];
            [c.bodies.nodes.as_slice()[i], u[0], u[1], u[3]]
        })
        .collect();
    let errors = c.errors.iter().map(|e| (e.file, e.token, e.unit_range, e.message.clone())).collect();
    let mut units: Vec<[u32; 7]> = c
        .units
        .iter()
        .map(|u| {
            let r = u.result;
            [u.desc[0], u.desc[1], u.desc[3], r.err_pos, r.err_code, r.steps, r.max_sp]
        })
        .collect();
    units.sort_unstable();
    (cols, table, errors, units)
}

/// Runs the three ways on `h` and checks them; `None` when the input is unsupported on the CPU.
fn check(parser: &CpuParser, pool: &Pool, h: &Host, opts: &CpuOptions, what: &str) -> Option<usize> {
    let toks = h.tokens();
    let header = parser.parse(pool, &toks, opts).ok()?;
    check_table(&header, what);
    let (all, passes) = parser.parse_all_bodies(pool, &toks, header, opts).unwrap();
    check_table(&all, what);
    let (deep, deep_passes) = parser.parse_deep(pool, &toks, opts).unwrap();
    assert_eq!(passes, deep_passes, "{what}: passes");
    assert!(shape(&deep) == shape(&all), "{what}: parse_deep differs from parse + parse_all_bodies");
    let mut one = parser.parse(pool, &toks, opts).unwrap();
    let mut errors = std::mem::take(&mut one.errors);
    for p in 0..passes {
        one = parser.parse_bodies(pool, &toks, one, Select::All, opts).unwrap();
        check_table(&one, &format!("{what}, pass {p}"));
        errors.append(&mut one.errors);
    }
    errors.sort_by_key(|e| (e.file, e.token));
    one.errors = errors;
    assert!(shape(&one) == shape(&all), "{what}: one call per pass differs from parse_all_bodies");
    Some(passes)
}

#[test]
fn soup_calls_agree() {
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let (pool, small) = (Pool::new(8), Pool::new(1));
    let mut seeds = Rng(0xDEE9_0000_0001);
    let cases = std::env::var("CONCORDE_FUZZ_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    let (mut passes, mut errors) = (0, 0);
    for case in 0..cases {
        let damage = [0, 0, 0, 30, 100][case % 5];
        let h = cpu_support::corpus(seeds.next(), 1 + seeds.below(6), damage);
        let capacity = (case % 7 == 3).then_some((64, 4));
        let opts = CpuOptions { capacity, ..CpuOptions::exact() };
        let what = format!("case {case}");
        if let Some(p) = check(&parser, if case % 2 == 0 { &small } else { &pool }, &h, &opts, &what) {
            passes += p;
            errors += parser.parse_deep(&pool, &h.tokens(), &opts).unwrap().0.errors.len().min(1);
        }
    }
    println!("{cases} corpora, {passes} body passes, {errors} with errors");
    assert!(passes > cases && errors * 10 > cases);
}

/// Selected bodies: the ones not picked stay in the table, and picking one twice parses it once.
#[test]
fn selected_bodies_agree() {
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(4);
    let mut seeds = Rng(0xDEE9_0000_0002);
    for case in 0..200 {
        let h = cpu_support::corpus(seeds.next(), 1 + seeds.below(4), [0, 30][case % 2]);
        let toks = h.tokens();
        let opts = CpuOptions::exact();
        let Ok(mut c) = parser.parse(&pool, &toks, &opts) else { continue };
        for round in 0..4 {
            let k = c.bodies.count as u32;
            if k == 0 {
                break;
            }
            let pick: Vec<u32> = (0..k).filter(|i| (i * 7 + round) % 3 != 0).chain((0..k).step_by(5)).collect();
            c = parser.parse_bodies(&pool, &toks, c, Select::Indices(&pick), &opts).unwrap();
            check_table(&c, &format!("case {case}, round {round}"));
        }
    }
}

#[test]
fn library_files_agree() {
    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let (pool, small) = (Pool::new(8), Pool::new(1));
    let paths = cpu_support::rs_files(&cpu_support::library_dir());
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
    let header = parser.parse(&pool, &h.tokens(), &CpuOptions::exact()).unwrap();
    let ft = header.trees.file_tok.as_slice().to_vec();
    for f in 0..paths.len() {
        let one = h.single_file(f, fs[f + 1] - fs[f], &ft);
        let what = paths[f].display().to_string();
        check(&parser, if one.n() <= 24_000 { &small } else { &pool }, &one, &CpuOptions::exact(), &what);
    }
}
