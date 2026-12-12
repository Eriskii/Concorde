//! The parser's fuel bound in time (docs/GPU-SAFETY.md): a program whose every entry loops without reading a token
//! makes every unit run out of fuel, the worst case the budgets are sized for; a program that spends its steps in scans
//! on level after level runs out of the command buffer's path budget. The parse must fail with the fuel error (never a
//! syntax error), and the command buffer must stay far below 100 ms. Tiny input first.
//! GPU test: `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-syntax --test fuel_bound -- --test-threads=1`.

use concorde_gpu::MetalContext;
use concorde_lex::TokenKind as K;
use concorde_syntax::frags::FragInput;
use concorde_syntax::isa::{ENTRY_EXPR, N_ENTRIES, PATH_MAX, unit_fuel};
use concorde_syntax::parse::Parser;
use concorde_syntax::program::{Asm, ident_like_classes};
use std::time::Instant;

/// `units` units of `len` identifiers each, parsed by the looping program; returns the error and the wall ms.
fn spin(ctx: &MetalContext, gp: &Parser, units: usize, len: usize) -> (String, f64) {
    let n = units * len;
    let kind = vec![K::Ident as u8; n];
    let flags = vec![0u8; n];
    let aux = vec![200u32; n];
    let starts: Vec<u32> = (0..units).map(|u| (u * len) as u32).collect();
    let entries = vec![ENTRY_EXPR; units];
    let inp = FragInput { kind: &kind, flags: &flags, aux: &aux, starts: &starts, entries: &entries, deep: false };
    let t = Instant::now();
    let r = gp.parse_frags(ctx, &inp);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    match r {
        Ok(_) => panic!("a program that never ends parsed {units} units"),
        Err(e) => (e, ms),
    }
}

#[test]
fn every_unit_out_of_fuel_fails_fast() {
    let mut a = Asm::new();
    let r = a.rule();
    a.def(r, "spin");
    let top = a.label();
    a.bind(top);
    a.jmp(top);
    for e in 0..N_ENTRIES as u32 {
        a.entry(e, r);
    }
    let program = a.finish().unwrap();
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let gp = Parser::with_program(&ctx, program).unwrap();
    for (units, len) in [(8, 16), (4096, 64), (32768, 64), (64, 8192)] {
        let (e, ms) = spin(&ctx, &gp, units, len);
        eprintln!("{units} units of {len} tokens (fuel {} each): {ms:.1} ms wall: {e}", unit_fuel(len as u32));
        assert!(e.contains("ran out of fuel"), "{e}");
        assert!(ms < 100.0, "{units} units of {len} tokens took {ms:.1} ms");
    }
}

/// Every unit skips its identifiers (one instruction, one step per token) and queues the `{..}` group after them as a
/// unit of the next level: `levels` levels of `ids` identifiers each take `levels * ids` steps in a row. Returns the
/// parse's result and the wall ms.
fn nest(ctx: &MetalContext, gp: &Parser, levels: usize, ids: usize) -> (Result<(), String>, f64) {
    let mut kind = Vec::new();
    let mut aux = Vec::new();
    for _ in 0..levels {
        kind.extend(std::iter::repeat_n(K::Ident as u8, ids));
        aux.extend(std::iter::repeat_n(200u32, ids));
        kind.push(K::OpenBrace as u8);
        aux.push(b'{' as u32);
    }
    kind.extend(std::iter::repeat_n(K::CloseBrace as u8, levels));
    aux.extend(std::iter::repeat_n(b'}' as u32, levels));
    let flags = vec![0u8; kind.len()];
    let inp = FragInput { kind: &kind, flags: &flags, aux: &aux, starts: &[0], entries: &[ENTRY_EXPR], deep: false };
    let t = Instant::now();
    let r = gp.parse_frags(ctx, &inp).map(|_| ());
    (r, t.elapsed().as_secs_f64() * 1e3)
}

#[test]
fn levels_in_a_row_stop_at_the_path_budget() {
    let mut a = Asm::new();
    let r = a.rule();
    a.def(r, "levels");
    let ids = a.s(&ident_like_classes());
    let done = a.label();
    a.skipset(ids);
    a.spawn(done);
    a.bind(done);
    a.ret();
    for e in 0..N_ENTRIES as u32 {
        a.entry(e, r);
    }
    let program = a.finish().unwrap();
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    let gp = Parser::with_program(&ctx, program).unwrap();
    // Within the budget: the scans of every level end and the parse succeeds (the program makes no nodes).
    let (ok, ms) = nest(&ctx, &gp, 4, 1000);
    eprintln!("4 levels of 1,000 identifiers: {ms:.1} ms wall: {ok:?}");
    assert!(ok.is_ok() && ms < 100.0, "{ok:?}, {ms:.1} ms");
    // Beyond it: 10 levels of PATH_MAX / 4 identifiers.
    let n = PATH_MAX as usize / 4;
    let (e, ms) = nest(&ctx, &gp, 10, n);
    eprintln!("10 levels of {n} identifiers: {ms:.1} ms wall: {e:?}");
    let e = e.expect_err("levels past the path budget must fail");
    assert!(e.contains("ran out of fuel"), "{e}");
    assert!(ms < 100.0, "10 levels took {ms:.1} ms");
}
