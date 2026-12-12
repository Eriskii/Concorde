//! A deep fragment batch the GPU does not finish is parsed by the CPU twin, with the same arena and errors
//! (`deep.rs`): legal input that needs more than a command buffer's path budget (a 6,000-term expression in a body:
//! 70k path steps), and a batch of more tokens than one takes (`CONCORDE_DEEP_MAX_TOKENS` lowered). A program that
//! never ends still fails with the fuel error on both. GPU test, tiny inputs:
//! `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-syntax --test deep_fallback -- --test-threads=1`.

use concorde_gpu::MetalContext;
use concorde_lex::cpu::CpuLexer;
use concorde_syntax::cpu::{CpuOptions, CpuParser, Pool};
use concorde_syntax::frags::{FragInput, cpu_parse_frags};
use concorde_syntax::grammar;
use concorde_syntax::isa::{ENTRY_BODY_BASE, ENTRY_EXPR};

/// A fn body (`FN_BODY`, the first body entry: a block).
const ENTRY_BLOCK: u32 = ENTRY_BODY_BASE;
use concorde_syntax::parse::{ParseResult, Parser};

/// Token columns (`kind`, `flags`, `aux`), unit starts and entries.
type Cols = (Vec<u8>, Vec<u8>, Vec<u32>, Vec<u32>, Vec<u32>);

/// Token columns of `frags`, one pseudo-file each.
fn lex(frags: &[(&str, u32)]) -> Cols {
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

/// The GPU parse of `frags` (deep), which must have been made by the CPU twin (`on_cpu`) and equal the twin's.
fn falls_back(frags: &[(&str, u32)]) -> ParseResult {
    let (kind, flags, aux, starts, entries) = lex(frags);
    let inp = FragInput { kind: &kind, flags: &flags, aux: &aux, starts: &starts, entries: &entries, deep: true };
    let program = grammar::build().unwrap();
    let cpu = CpuParser::new(&program).unwrap();
    let (c, _) = cpu_parse_frags(&cpu, &Pool::new(2), &inp, &CpuOptions::exact()).unwrap();
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let gp = Parser::new(&ctx).unwrap();
    let (g, _) = gp.parse_frags(&ctx, &inp).unwrap();
    assert!(g.stats.on_cpu, "the GPU finished it");
    let n = g.ast.n_nodes;
    assert_eq!(n, c.ast.n_nodes, "node counts");
    for (name, x, y) in [
        ("head", &g.ast.head, &c.ast.head),
        ("parent", &g.ast.parent, &c.ast.parent),
        ("size", &g.ast.size, &c.ast.size),
        ("tok_lo", &g.ast.tok_lo, &c.ast.tok_lo),
        ("tok_hi", &g.ast.tok_hi, &c.ast.tok_hi),
        ("payload", &g.ast.payload, &c.ast.payload),
    ] {
        assert_eq!(&x.as_slice()[..n], &y.as_slice()[..n], "column {name}");
    }
    let ge: Vec<_> = g.errors.iter().map(|e| (e.file, e.token, e.message.clone())).collect();
    let ce: Vec<_> = c.errors.iter().map(|e| (e.file, e.token, e.message.clone())).collect();
    assert_eq!(ge, ce, "errors");
    // The same through `begin_frags` and `PendingFrags::finish` (the front's early batch).
    let (h, _) = gp.begin_frags(&ctx, &inp, None).unwrap().expect("a deep input").finish(&gp, &ctx).unwrap();
    assert!(h.stats.on_cpu);
    assert_eq!(&h.ast.head.as_slice()[..n], &g.ast.head.as_slice()[..n]);
    g
}

#[test]
fn a_long_expression_chain_in_a_body_falls_back_to_the_twin() {
    // `{ let x = 1 + 1 + ...; fn f() { 2 } x }`: the chain's unit takes 70k steps on the path, the body fn a second pass.
    let mut body = String::from("{ let x = 1");
    for _ in 0..6000 {
        body.push_str(" + 1");
    }
    body.push_str("; fn f() -> u8 { 2 } x }");
    let g = falls_back(&[(&body, ENTRY_BLOCK), ("a + b", ENTRY_EXPR)]);
    assert!(g.ast.n_nodes > 12_000);
}

#[test]
fn a_batch_over_the_token_limit_falls_back_to_the_twin() {
    // SAFETY of the environment: GPU tests of this file run on one thread (`--test-threads=1`).
    unsafe { std::env::set_var("CONCORDE_DEEP_MAX_TOKENS", "8") };
    let g = falls_back(&[("{ let a = [1, 2, 3]; fn g() { a } }", ENTRY_BLOCK), ("x.y(z)", ENTRY_EXPR)]);
    unsafe { std::env::remove_var("CONCORDE_DEEP_MAX_TOKENS") };
    assert!(g.ast.n_nodes > 10);
}
