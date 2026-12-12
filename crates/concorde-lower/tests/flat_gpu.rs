//! The flat kernels against their CPU twin (docs/AGENTS.md, rule 0): hand-made programs that use every instruction
//! and every operand form, the library's cold compile time, and the fuel bound. GPU test, tiny inputs first:
//! `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-lower --test flat_gpu -- --test-threads=1`.
//! (The std-scale comparison is `CONCORDE_FLAT=gpucheck` on a std hello build.)

use concorde_codegen::opcodes::*;
use concorde_gpu::MetalContext;
use concorde_lower::flat::prog::{NO_SC, NONE, Prog, op, status};
use concorde_lower::flat::{gpu, twin};
use std::time::Instant;

const I8: u32 = TY_I8 as u32;
const I32: u32 = TY_I32 as u32;
const I64: u32 = TY_I64 as u32;
const I128: u32 = TY_I128 as u32;
const PTR: u32 = TY_PTR as u32;
/// Op index and block id the batches start at (as for a later batch of a build).
const BASE: (u32, u32) = (1000, 77);

fn ctx() -> MetalContext {
    let mut ctx = MetalContext::empty().unwrap();
    gpu::register(&mut ctx).unwrap();
    ctx
}

fn tail(p: &mut Prog) {
    p.ins(op::FIN_TRAP, &[]);
    p.ins(op::FIN_END, &[]);
    p.end();
}

/// `fn() -> u32 { 5 }`.
fn f_const(p: &mut Prog) {
    p.begin();
    p.ins2(op::PARAMS, &[0, 0], &[]);
    p.ins(op::BEGIN, &[]);
    let o = p.ins(op::OBJ, &[4, 4]);
    p.ins(op::NEW_BLOCK, &[]);
    let c = p.ins(op::CONST, &[I32, 5, 0]);
    p.ins(op::STORE_V, &[o, c, 4]);
    let v = p.ins(op::LOAD_V, &[o, 4, I32]);
    p.ins(op::RET, &[v, 4, 4]);
    tail(p);
}

/// Every ABI class in and out, far objects, fat places, diverging and narrow results.
fn f_rich(p: &mut Prog) {
    p.begin();
    p.ins2(op::PARAMS, &[4, 1], &[PTR, I64, I128, PTR]);
    let x = p.ins(op::PARAM_PL, &[1, 1]);
    let y = p.ins(op::PARAM_PL, &[2, 2]);
    let z = p.ins(op::PARAM_PL, &[3, 3]);
    let u = p.ins(op::PARAM_PL, &[4, 0]);
    p.ins(op::BEGIN, &[]);
    let a = p.ins(op::LOAD_V, &[x, 8, I64]);
    let b = p.ins(op::LOAD_V, &[y, 16, I128]);
    let ym = p.ins(op::LOAD_V, &[y, 16, NO_SC]);
    let zv = p.ins(op::LOAD_V, &[z, 32, NO_SC]);
    let far = p.ins(op::OBJ, &[40, 8]);
    p.ins(op::STORE_V, &[far, zv, 32]);
    let r = p.ins(op::BORROW, &[far]);
    let d = p.ins(op::DEREF, &[r, 0]);
    let fat = p.ins(op::DEREF, &[ym, 1]);
    let fr = p.ins(op::BORROW, &[fat]);
    let w = p.ins(op::LOAD_V, &[d, 4, I32]);
    let c8 = p.ins(op::CONST, &[I8, 7, 0]);
    let big = p.ins(op::CALL, &[7, 48, 8, NO_SC, 0, 6, a, 8, 8, b, 16, 16, zv, 32, 8, r, 8, 8, fr, 16, 8, c8, 1, 1]);
    let vp = p.ins(op::V_PLACE, &[w, 4, 4]);
    let _ = p.ins(op::V_PLACE, &[vp, 4, 4]);
    let un = p.ins(op::UNDEF, &[24, 8, NO_SC]);
    let _ = p.ins(op::UNDEF, &[0, 1, NO_SC]);
    let _ = p.ins(op::UNDEF, &[2, 2, TY_I16 as u32]);
    let small = p.ins(op::CALL, &[9, 1, 1, I8, 0, 2, un, 24, 8, u, 0, 1]);
    let _ = p.ins(op::CALL, &[10, 12, 4, NO_SC, 0, 1, small, 1, 1]);
    let _ = p.ins(op::CALL, &[11, 0, 1, NO_SC, 1, 0]);
    let _ = p.ins(op::ZST, &[]);
    p.ins(op::RET, &[big, 48, 8]);
    tail(p);
}

/// Parameters and arguments past the registers (I128s never straddle), and a return of nothing.
fn f_stack(p: &mut Prog) {
    p.begin();
    let tys = [I128, I64, I128, I128, I128, I64, I128, I64, I64, PTR, I64, I128];
    p.ins2(op::PARAMS, &[tys.len() as u32, 0], &tys);
    let mut pls = vec![];
    for (k, &t) in tys.iter().enumerate() {
        pls.push(p.ins(op::PARAM_PL, &[k as u32, if t == I128 { 2 } else { 1 }]));
    }
    p.ins(op::BEGIN, &[]);
    let mut args = vec![20, 0, 1, NO_SC, 0, tys.len() as u32];
    for (&pl, &t) in pls.iter().zip(&tys) {
        let (size, sc) = if t == I128 { (16, I128) } else { (8, t) };
        let v = p.ins(op::LOAD_V, &[pl, size, sc]);
        args.extend_from_slice(&[v, size, size]);
    }
    p.ins(op::CALL, &args);
    p.ins(op::RET, &[NONE, 0, 1]);
    tail(p);
}

/// The micro-instructions: ops with slot and literal operands, blocks and branches, an overflow pair, conversions, a
/// global address, field places, a fat pointer.
fn f_micro(p: &mut Prog) {
    p.begin();
    p.ins2(op::PARAMS, &[2, 0], &[I64, I128]);
    let x = p.ins(op::PARAM_PL, &[0, 1]);
    let y = p.ins(op::PARAM_PL, &[1, 2]);
    p.ins(op::BEGIN, &[]);
    let a = p.ins(op::LD, &[x, I32]);
    let b = p.ins(op::SC, &[a, I32]);
    let yv = p.ins(op::LOAD_V, &[y, 16, NO_SC]);
    let c = p.ins(op::SC, &[yv, I64]);
    let d = p.ins(op::TMP, &[I32]);
    let pr = p.ins(op::PAIR, &[I32]);
    p.ins(op::OP, &[OP_ADDOVF_S as u32, I32, 0, pr, a, b, 7]);
    let fl = p.ins(op::FLAG, &[pr, I32]);
    let pb = p.ins(op::BLK, &[]);
    p.ins(op::OP, &[OP_JMPNZ as u32, I8, 0, 0, fl, pb, 6]);
    p.ins(op::OP, &[OP_COPY as u32, I32, 0, d, pr, 0, 3]);
    let w = p.ins(op::INT_CONV, &[d, I32, I64, 1]);
    let nw = p.ins(op::INT_CONV, &[c, I64, TY_I16 as u32, 0]);
    let _ = p.ins(op::INT_CONV, &[w, I64, I64, 0]);
    let k = p.ins(op::CONST, &[I64, 9, 0]);
    let (t, e, end) = (p.ins(op::BLK, &[]), p.ins(op::BLK, &[]), p.ins(op::BLK, &[]));
    p.ins(op::OP, &[OP_JMP_ULT as u32, I64, 0, t, w, k, 7]);
    p.ins(op::OP, &[OP_BR as u32, I8, 0, 0, e, 0, 2]);
    p.ins(op::BLOCK, &[]);
    p.ins(op::PLACE, &[t]);
    let g = p.ins(op::GADDR, &[64, 1]);
    p.ins(op::GOTO, &[end]);
    p.ins(op::PLACE, &[e]);
    let o = p.ins(op::OBJ, &[24, 8]);
    let f = p.ins(op::FIELD, &[o, 8, 0]);
    p.ins(op::ST, &[f, TY_I16 as u32, nw]);
    let fv = p.ins(op::FAT, &[g, k]);
    let pl = p.ins(op::DEREF, &[fv, 1]);
    let f2 = p.ins(op::FIELD, &[pl, 4, 1]);
    let _ = p.ins(op::BORROW, &[f2]);
    p.ins(op::ENTER, &[end]);
    p.ins(op::RET, &[w, 8, 8]);
    p.ins(op::FIN_TRAP, &[]);
    p.ins(op::PLACE, &[pb]);
    let _ = p.ins(op::CALL, &[30, 0, 1, NO_SC, 1, 0]);
    p.ins(op::FIN_END, &[]);
    p.end();
}

fn compare(p: &Prog) {
    let (t_outs, t_ops, t_blocks) = twin::run_batch(&p.words, &p.fns, BASE);
    for o in &t_outs {
        assert_eq!(o.status, status::OK, "twin status");
    }
    let c = ctx();
    let (g_outs, g_ops, g_blocks, ms) = gpu::run_batch(&c, &p.words, &p.fns, BASE).unwrap();
    eprintln!("{} functions, {} ops, {} blocks, GPU {ms:.2} ms", p.fns.len(), t_ops.len(), t_blocks.len());
    assert_eq!(g_outs, t_outs);
    assert_eq!(g_ops, t_ops);
    assert_eq!(g_blocks, t_blocks);
}

#[test]
fn gpu_equals_twin_on_every_instruction() {
    let mut p = Prog::default();
    f_const(&mut p);
    f_rich(&mut p);
    f_stack(&mut p);
    f_micro(&mut p);
    compare(&p);
}

#[test]
fn gpu_equals_twin_on_a_thousand_copies() {
    let mut q = Prog::default();
    for i in 0..3000 {
        match i % 4 {
            0 => f_const(&mut q),
            1 => f_rich(&mut q),
            2 => f_micro(&mut q),
            _ => f_stack(&mut q),
        }
    }
    compare(&q);
}

#[test]
fn running_out_of_fuel_fails_fast() {
    // Functions of the most instructions the kernel takes, with an empty pool: each thread stops after its free steps.
    let mut p = Prog::default();
    for _ in 0..1024 {
        p.begin();
        for _ in 0..twin::MAX_INSTR - 2 {
            p.ins(op::ZST, &[]);
        }
        tail(&mut p);
    }
    let c = ctx();
    let t = Instant::now();
    let r = gpu::run_batch_pool(&c, &p.words, &p.fns, (0, 0), Some(0));
    let ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("1024 threads out of fuel: {ms:.1} ms wall, {r:?}", r = r.as_ref().map(|b| b.3));
    assert!(r.is_err_and(|e| e.contains("fuel")));
    assert!(ms < 100.0);
    // The same with the pool the batch needs: every thread runs to its end.
    let t = Instant::now();
    let (outs, ..) = gpu::run_batch(&c, &p.words, &p.fns, BASE).unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("1024 threads of {} instructions: {ms:.1} ms wall", twin::MAX_INSTR);
    assert!(outs.iter().all(|o| o.status == status::OK));
    assert!(ms < 100.0);
    assert!(gpu::worst_ms(1024, p.words.len()) < concorde_gpu::safety::TARGET_MS);
}

#[test]
fn library_compiles_cold_in_under_a_second() {
    let mut ctx = MetalContext::empty().unwrap();
    let salt = format!("t{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());
    ctx.set_source_salt(Some(salt));
    gpu::register(&mut ctx).unwrap();
    ctx.prewarm(&["fl_count", "fl_emit"]).unwrap();
    println!("{}", ctx.report());
    for lib in ctx.libraries().iter().filter(|l| l.label.starts_with("concorde-lower/")) {
        assert!(lib.total_ms() < 1000.0, "{} took {:.0} ms", lib.label, lib.total_ms());
    }
}

#[test]
fn twin_runs_the_hand_made_programs() {
    let mut p = Prog::default();
    f_const(&mut p);
    f_rich(&mut p);
    f_stack(&mut p);
    f_micro(&mut p);
    let (outs, ops, blocks) = twin::run_batch(&p.words, &p.fns, BASE);
    for (i, o) in outs.iter().enumerate() {
        assert_eq!(o.status, status::OK, "function {i}");
    }
    assert_eq!(ops[0].code, OP_PROLOGUE);
    eprintln!("{} ops, {} blocks: {:?}", ops.len(), blocks.len(), &ops[..12]);
}
