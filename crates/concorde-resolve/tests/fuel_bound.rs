//! The resolver's fuel bound in time (docs/GPU-SAFETY.md, `consts::cap`, `consts::pool`, `src/bound.rs`): every command
//! buffer has a worst case by construction, and a thread that runs out of fuel, or a pool that runs dry, either has the
//! stage redone (the header resolution with the wide caps, the body resolver and the header pass on their CPU twin,
//! with the same results) or, for a runaway, fails it with the fuel error. Tiny inputs: a crate whose kernels get pools
//! of one step (headers, body resolver, header pass, merge, queries) with the redo off, which must fail, and with it
//! on, which must give the default run's results; and arenas whose parent links loop, as a corrupt arena's would:
//! every walk up through them runs until its thread's cap, the wide run's too. Each must fail, and fast. Tiny case
//! first.
//! GPU test: `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-resolve --test fuel_bound -- --test-threads=1`.

mod common;
use common::tmp_dir;
use concorde_gpu::GpuBuffer;
use concorde_resolve::consts::{NONE, NS_VALUE};
use concorde_resolve::harness::{Corpus, Stack, write_crate};
use concorde_resolve::query::Query;
use concorde_resolve::{ArenaView, Limits, ResolveInput, resolve_headers, resolve_headers_with};
use concorde_syntax::ast;
use std::time::Instant;

const SRC: &str = "pub mod a { pub struct S(pub u8); pub fn f(x: u8) -> u8 { let y: u8 = x; y } }
pub use a::S;
pub fn g() -> a::S { let s: a::S = a::S(a::f(1)); s }";

fn corpus(stack: &Stack, src: &str, bodies: bool) -> Corpus {
    let dir = tmp_dir("fuel");
    Corpus::build_opts(stack, vec![write_crate(&dir, "t", &[("lib.rs", src)], 2021, &[])], bodies).unwrap()
}

/// Runs `f`, returning its error (it must fail) and the wall milliseconds.
fn fails<T>(what: &str, f: impl FnOnce() -> Result<T, String>) -> (String, f64) {
    let t = Instant::now();
    let r = f();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    match r {
        Ok(_) => panic!("{what}: resolved"),
        Err(e) => {
            eprintln!("{what}: {ms:.1} ms wall: {e}");
            (e, ms)
        }
    }
}

fn check(what: &str, e: &str, ms: f64) {
    assert!(e.contains("pool") || e.contains("fuel"), "{what}: {e}");
    assert!(ms < 100.0, "{what} took {ms:.1} ms");
}

#[test]
fn pools_of_one_step_fail_fast() {
    let stack = Stack::new().unwrap();
    let c = corpus(&stack, SRC, true);
    let input = c.input();
    // With the default pools it resolves (and every pipeline is built, outside the timed calls).
    let mut r = resolve_headers(&stack.ctx, &input).unwrap();
    let nodes = c.body_nodes();
    assert!(!nodes.is_empty());
    let br = r.resolve_bodies(&stack.ctx, &input.arena, None, &nodes, false).unwrap();
    let n = input.arena.head.len();
    let flags: GpuBuffer<u32> = stack.ctx.alloc_zeroed(n).unwrap();
    r.resolve_body_heads(&stack.ctx, &input.arena, None, &flags, &nodes).unwrap();
    let q = Query { segs: vec![c.symbols()[&b"g"[..]]], scope: r.croot.as_slice()[0], def: NONE, ns: NS_VALUE };
    r.query(&stack.ctx, &input.arena, std::slice::from_ref(&q)).unwrap();
    r.merge_body_paths(&stack.ctx, &input.arena, &br).unwrap();
    eprintln!("default pools: fuel {:?}", r.stats.fuel);

    let mut lim = Limits::for_nodes(n);
    lim.pool_max = 1;
    let (e, ms) = fails("headers", || resolve_headers_with(&stack.ctx, &input, lim));
    check("headers", &e, ms);
    // Valid input on starved pools: the body resolver and the header pass are redone by their twin, with the same
    // records.
    r.limits.pool_max = 1;
    let tw = r.resolve_bodies(&stack.ctx, &input.arena, None, &nodes, false).unwrap();
    assert!(tw.redone, "the bodies were redone");
    assert_eq!((&tw.recs, &tw.off, &tw.status), (&br.recs, &br.off, &br.status), "the twin's body records");
    let hw = r.resolve_body_heads(&stack.ctx, &input.arena, None, &flags, &nodes).unwrap();
    assert!(hw.redone, "the header pass was redone");
    // Without the redo, a runaway's error.
    r.limits.redo = false;
    let (e, ms) = fails("bodies", || r.resolve_bodies(&stack.ctx, &input.arena, None, &nodes, false));
    check("bodies", &e, ms);
    let (e, ms) = fails("header pass", || r.resolve_body_heads(&stack.ctx, &input.arena, None, &flags, &nodes));
    check("header pass", &e, ms);
    let (e, ms) = fails("queries", || r.query(&stack.ctx, &input.arena, std::slice::from_ref(&q)));
    check("queries", &e, ms);
    let (e, ms) = fails("merge", || r.merge_body_paths(&stack.ctx, &input.arena, &br));
    check("merge", &e, ms);
}

/// `c`'s input with every node that is not a def or a file made its own parent: a walk up through one never ends.
fn looped(stack: &Stack, c: &Corpus) -> (GpuBuffer<u32>, usize) {
    let a = &c.parsed.ast;
    let (head, parent) = (a.head.as_slice(), a.parent.as_slice());
    let mut p = parent[..a.n_nodes].to_vec();
    let mut loops = 0;
    for (i, x) in p.iter_mut().enumerate() {
        let k = ast::kind_of(head[i]);
        let def =
            [ast::FILE, ast::MOD, ast::STRUCT, ast::FN, ast::FIELD, ast::ENUM, ast::TRAIT, ast::IMPL].contains(&k);
        if *x != NONE && !def {
            *x = i as u32;
            loops += 1;
        }
    }
    (stack.ctx.upload_slice(&p).unwrap(), loops)
}

fn runaway(src: &str, what: &str) {
    let stack = Stack::new().unwrap();
    let c = corpus(&stack, src, false);
    let base = c.input();
    resolve_headers(&stack.ctx, &base).unwrap();
    let (parent, loops) = looped(&stack, &c);
    assert!(loops > 0);
    let input = ResolveInput {
        arena: ArenaView { parent: &parent, ..base.arena },
        crates: base.crates,
        mod_files: base.mod_files,
        dead: base.dead,
        hygiene: base.hygiene,
        wk: base.wk,
        n_symbols: base.n_symbols,
    };
    let (e, ms) = fails(what, || resolve_headers(&stack.ctx, &input));
    check(what, &e, ms);
}

#[test]
fn a_parent_loop_fails_fast() {
    runaway(SRC, "a tiny crate with parent loops");
}

#[test]
fn many_runaway_threads_fail_fast() {
    let mut src = String::new();
    for m in 0..64 {
        src.push_str(&format!("pub mod m{m} {{ "));
        for s in 0..64 {
            src.push_str(&format!("pub struct S{s}(pub u8, pub crate::m{m}::S0); "));
        }
        src.push_str("} ");
    }
    runaway(&src, "4,096 structs with parent loops");
}
