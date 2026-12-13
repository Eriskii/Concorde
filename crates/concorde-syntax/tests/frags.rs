//! Fragment passes on the GPU (`Parser::parse_frags`) against their CPU twin (`frags::cpu_parse_frags`): the same
//! arena, column by column, and the same errors, for bodies with nested bodies, every fragment entry point, units
//! with syntax errors, units whose delimiters do not match and empty units. GPU test: run with `--test-threads=1`.

use concorde_gpu::MetalContext;
use concorde_lex::cpu::CpuLexer;
use concorde_syntax::cpu::{CpuOptions, CpuParser, Pool};
use concorde_syntax::frags::{FragInput, cpu_parse_frags};
use concorde_syntax::grammar;
use concorde_syntax::isa::*;
use concorde_syntax::parse::Parser;

/// `kind`, `flags`, `aux`, the unit starts and their entries.
type Columns = (Vec<u8>, Vec<u8>, Vec<u32>, Vec<u32>, Vec<u32>);

/// Lexes the fragments back to back (one pseudo-file each) and returns token columns plus unit starts.
fn lex(frags: &[(&str, u32)]) -> Columns {
    let mut bytes = vec![];
    let mut fs = vec![0u32];
    for (t, _) in frags {
        bytes.extend_from_slice(t.as_bytes());
        bytes.push(b'\n');
        fs.push(bytes.len() as u32);
    }
    let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
    let starts = out.file_token_start[..frags.len()].to_vec();
    let entries = frags.iter().map(|f| f.1).collect();
    (out.kind().to_vec(), out.flags().to_vec(), out.aux().to_vec(), starts, entries)
}

fn compare(frags: &[(&str, u32)], deep: bool) {
    let (kind, flags, aux, starts, entries) = lex(frags);
    let inp = FragInput { kind: &kind, flags: &flags, aux: &aux, starts: &starts, entries: &entries, deep };
    let program = grammar::build().unwrap();
    let cpu = CpuParser::new(&program).unwrap();
    let (c, _) = cpu_parse_frags(&cpu, &Pool::new(2), &inp, &CpuOptions::exact()).unwrap();
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let gp = Parser::new(&ctx).unwrap();
    let (g, st) = gp.parse_frags(&ctx, &inp).unwrap();
    assert_eq!(g.ast.n_nodes, c.ast.n_nodes, "node counts ({st:?})");
    let n = g.ast.n_nodes;
    for (name, x, y) in [
        ("head", &g.ast.head, &c.ast.head),
        ("parent", &g.ast.parent, &c.ast.parent),
        ("size", &g.ast.size, &c.ast.size),
        ("tok_lo", &g.ast.tok_lo, &c.ast.tok_lo),
        ("tok_hi", &g.ast.tok_hi, &c.ast.tok_hi),
        ("payload", &g.ast.payload, &c.ast.payload),
    ] {
        let (x, y) = (&x.as_slice()[..n], &y.as_slice()[..n]);
        assert_eq!(x, y, "column {name}");
    }
    let ge: Vec<(usize, u32, String)> = g.errors.iter().map(|e| (e.file, e.token, e.message.clone())).collect();
    let ce: Vec<(usize, u32, String)> = c.errors.iter().map(|e| (e.file, e.token, e.message.clone())).collect();
    assert_eq!(ge, ce, "errors");
    if deep {
        // The same parse committed and waited for in two steps (`begin_frags`, `PendingFrags::finish`).
        let (h, _) = gp.begin_frags(&ctx, &inp, None).unwrap().expect("a deep input").finish(&gp, &ctx).unwrap();
        assert_eq!(h.ast.n_nodes, n, "node counts, two steps");
        for (name, x, y) in [
            ("head", &h.ast.head, &g.ast.head),
            ("parent", &h.ast.parent, &g.ast.parent),
            ("size", &h.ast.size, &g.ast.size),
            ("tok_lo", &h.ast.tok_lo, &g.ast.tok_lo),
            ("tok_hi", &h.ast.tok_hi, &g.ast.tok_hi),
            ("payload", &h.ast.payload, &g.ast.payload),
        ] {
            assert_eq!(&x.as_slice()[..n], &y.as_slice()[..n], "column {name}, two steps");
        }
        let he: Vec<(usize, u32, String)> = h.errors.iter().map(|e| (e.file, e.token, e.message.clone())).collect();
        assert_eq!(he, ge, "errors, two steps");
    }
}

const BODIES: &[(&str, u32)] = &[
    ("{ let x = 1; x + 1 }", ENTRY_BODY_BASE),
    ("{ fn inner(a: u8) -> u8 { a * 2 } const K: usize = 3; let v = [0u8; K]; inner(v[0]) }", ENTRY_BODY_BASE),
    ("{ match x { Some(y) if y > 0 => y, _ => { loop { break 7; } } } }", ENTRY_BODY_BASE),
    ("{ struct S { a: [u32; 2 + 2] } impl S { fn get(&self) -> u32 { self.a[0] } } }", ENTRY_BODY_BASE),
    ("1 + 2 * N", ENTRY_EXPR),
    ("let a = b; foo(a);", ENTRY_STMTS),
    ("Some(x) | None", ENTRY_PAT),
    ("&'a mut [u8; 4]", ENTRY_TYPE),
    // Box patterns in struct-field shorthand (`box_patterns`): read as `name: box [ref] [mut] name`.
    ("E::S { box a, box ref b, box mut c, box ref mut d, ref e, f: box g, .. }", ENTRY_PAT),
];

#[test]
fn gpu_fragment_pass_equals_cpu_twin() {
    compare(BODIES, true);
}

#[test]
fn gpu_fragment_pass_equals_cpu_twin_without_bodies() {
    compare(BODIES, false);
}

#[test]
fn errors_unbalanced_and_empty_units_match_too() {
    compare(
        &[
            ("{ let x = ; }", ENTRY_BODY_BASE),
            ("{ (a, b }", ENTRY_BODY_BASE),
            ("", ENTRY_EXPR),
            ("a + b c", ENTRY_EXPR),
            ("{ fn g() { let = 1; } g() }", ENTRY_BODY_BASE),
            ("{ x }", ENTRY_BODY_BASE),
        ],
        true,
    );
}

#[test]
fn many_units_with_long_bodies_split_alike() {
    // Long statement lists are cut into chunk units: the decomposition must not change the arena.
    let long: String =
        format!("{{ {} }}", (0..400).map(|i| format!("let v{i} = f({i}, [{i}; 3]);")).collect::<String>());
    let mut frags: Vec<(&str, u32)> = vec![];
    for _ in 0..50 {
        frags.push((&long, ENTRY_BODY_BASE));
        frags.extend_from_slice(BODIES);
    }
    compare(&frags, true);
}

/// A macro's output in statement position is one `ENTRY_STMTS` unit of any size: 480 statements of four
/// assignments ran out of the unit's instruction budget (an error the front ignored then, so the statements after
/// about 300 were dropped). Big lists are cut into chunk units like a block's contents, on both sides.
#[test]
fn big_statement_list_fragments_are_cut() {
    let step = "s = s.wrapping_add(id(x) + 1); b = b ^ (id(x as u8) < 7) as u8; w = w + id(x as u16) as u32 * 3; \
                x = id(x) + 1;";
    let big: String = (0..480).map(|_| step).collect();
    let lets: String = (0..2000).map(|i| format!("let v{i}: u64 = {i}; s += v{i};")).collect();
    let frags: Vec<(&str, u32)> = vec![(&big, ENTRY_STMTS), (&lets, ENTRY_STMTS), ("let a = 1;", ENTRY_STMTS)];
    compare(&frags, true);
    compare(&frags, false);
}

/// Bodies nested four deep (and errors and unbalanced delimiters inside nested bodies): the body passes in the units
/// pass's batch (`concorde_syntax::deep`), and the passes after them, give the CPU twin's arena and errors.
#[test]
fn deeply_nested_bodies_match() {
    compare(
        &[
            (
                "{ fn a() { fn b() { fn c() { fn d() { 4 } d() + [0u8; { const N: usize = 1; N }].len() } c() } b() } a() }",
                ENTRY_BODY_BASE,
            ),
            ("{ fn a() { fn b() { let = 1; } } }", ENTRY_BODY_BASE),
            ("{ fn a() { fn b() { fn c() { ( } } } }", ENTRY_BODY_BASE),
            ("{ struct S<const N: usize>; fn f() -> S<{ fn g() -> usize { 3 } g() }> { S } }", ENTRY_BODY_BASE),
            ("{ impl T { fn m(&self) { let x: [u8; { fn h() -> usize { 2 } h() }] = [0; 2]; } } }", ENTRY_BODY_BASE),
        ],
        true,
    );
}
