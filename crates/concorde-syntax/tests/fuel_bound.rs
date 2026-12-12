//! The parser's fuel bound in time (docs/GPU-SAFETY.md): a program whose every entry loops without reading a token
//! makes every unit run out of fuel, the worst case the budgets are sized for. The parse must fail with the fuel error
//! (never a syntax error), and the command buffer must stay far below 100 ms. Tiny input first.
//! GPU test: `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-syntax --test fuel_bound -- --test-threads=1`.

use concorde_gpu::MetalContext;
use concorde_lex::TokenKind as K;
use concorde_syntax::frags::FragInput;
use concorde_syntax::isa::{ENTRY_EXPR, N_ENTRIES, unit_fuel};
use concorde_syntax::parse::Parser;
use concorde_syntax::program::Asm;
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
