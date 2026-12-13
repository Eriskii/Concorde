//! GPU + CPU co-checker (`gpu2::co_check`): verifies `GPU == CPU twin == CPU checker (Chk)` on synthetic bodies
//! covering literals, locals, constants, non-generic calls, blocks, `let` bindings/annotations, tuples, refs,
//! parentheses, bool ops, returns, empty blocks, and fallback cases (mismatches, `&mut` coercions), plus end-to-end
//! dual-ended queue execution in `exec::run_typed` (bounded < 50 ms per command buffer, tested at
//! `CONCORDE_GPU_MAX_MS=100`).

use concorde_check::ast::{Body, NONE, k, lit};
use concorde_check::cx::{Chk, Lang};
use concorde_check::exec;
use concorde_check::facts::Facts;
use concorde_check::gpu::punify_metal::PunifyGpu;
use concorde_check::gpu2::co_check;
use concorde_check::merge::{Base, Export, Import};
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{tf, tk, ty};
use concorde_ty::interner::TyView;
use concorde_ty::solve_cpu::world::DefInfo;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::sync::atomic::{AtomicU8, AtomicUsize};

/// Builds a preseeded `Tcx` matching `concorde_ty::consts::ty::*`.
fn base_tcx() -> Tcx {
    let mut ents = vec![[0u32; 4]];
    for k_ in [tk::BOOL, tk::CHAR, tk::STR, tk::NEVER] {
        ents.push([k_, 0, 0, 0]);
    }
    for i in 0..6 {
        ents.push([tk::INT, i, 0, 0]);
    }
    for i in 0..6 {
        ents.push([tk::UINT, i, 0, 0]);
    }
    for i in 0..4 {
        ents.push([tk::FLOAT, i, 0, 0]);
    }
    ents.push([tk::ERROR, 0, 0, tf::HAS_ERROR]);
    ents.push([tk::TUPLE, 1, 0, 0]); // list 1 = empty list `[]`
    assert_eq!(ents.len() as u32, ty::UNIT + 1);
    let pool = vec![0u32]; // pool[0] = len 0 -> list id 1 is `[]`
    let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types: ents.len() }, pool.len());
    tcx.freeze();
    tcx
}

fn fn_sig(tcx: &mut Tcx, params: &[u32], ret: u32) -> u32 {
    let mut words = Vec::with_capacity(params.len() + 2);
    words.push(0u32); // header: safe, non-variadic, Rust ABI
    words.extend_from_slice(params);
    words.push(ret);
    let l = tcx.intern_list(&words);
    tcx.mk(tk::FN_PTR, l, 0)
}

struct Ast(Body);

impl Ast {
    fn new(def: u32) -> Ast {
        Ast(Body { def, ..Default::default() })
    }

    fn node(&mut self, kind: u16, flags: u32, payload: u32, parent: u32) -> u32 {
        self.0.push(kind, flags, payload, parent, [0, 0])
    }

    fn close(&mut self, n: u32) {
        self.0.size[n as usize] = self.0.len() as u32 - n;
    }

    fn finish(self) -> Body {
        self.0
    }
}

/// Synthetic world with 9 defs:
/// - 0: module root
/// - 1: `const C_I32: i32`
/// - 2: `fn helper(a: bool) -> i32` (returns `7`)
/// - 3: `fn add_bool(a: bool, b: bool) -> bool`
/// - 4: `fn lit_let() -> i32`
/// - 5: `fn tup_const() -> (i32, bool)`
/// - 6: `fn call_and_ret(a: bool) -> i32`
/// - 7: `fn early_ret(x: i32) -> i32`
/// - 8: `fn empty_unit()`
/// - 9: `fn mismatch_falls_back() -> bool { 5 }`
/// - 10: `fn ref_coerce_falls_back(x: &mut i32) -> &mut i32 { x }`
fn synthetic_world() -> (Facts, World, Tcx, Vec<Body>) {
    let mut tcx = base_tcx();
    let i32_ty = ty::INT0 + 2;
    let tup_ib = tcx.tuple(&[i32_ty, ty::BOOL]);
    let mut_ref_i32 = tcx.mk(tk::REF_MUT, i32_ty, 0);

    let n_defs = 11usize;
    let mut w = World {
        defs: vec![DefInfo::default(); n_defs],
        gen_total: vec![0; n_defs],
        gen_own: vec![0; n_defs],
        ty_of: vec![0; n_defs],
        lang: vec![0; n_defs],
        dflags: vec![0; n_defs],
        pred_first: vec![0; n_defs],
        pred_count: vec![0; n_defs],
        impl_trait: vec![NONE; n_defs],
        spec_parent: vec![NONE; n_defs],
        tseg: vec![[0; 3]; n_defs],
        ..Default::default()
    };
    w.lang_def.0.fill(NONE);
    w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
    w.defs[1] = DefInfo { kind: dk::CONST, parent: 0, name: 1, node: 0 };
    w.ty_of[1] = i32_ty;
    for d in 2..n_defs {
        w.defs[d] = DefInfo { kind: dk::FN, parent: 0, name: d as u32, node: 0 };
    }
    w.ty_of[2] = fn_sig(&mut tcx, &[ty::BOOL], i32_ty);
    w.ty_of[3] = fn_sig(&mut tcx, &[ty::BOOL, ty::BOOL], ty::BOOL);
    w.ty_of[4] = fn_sig(&mut tcx, &[], i32_ty);
    w.ty_of[5] = fn_sig(&mut tcx, &[], tup_ib);
    w.ty_of[6] = fn_sig(&mut tcx, &[ty::BOOL], i32_ty);
    w.ty_of[7] = fn_sig(&mut tcx, &[i32_ty], i32_ty);
    w.ty_of[8] = fn_sig(&mut tcx, &[], ty::UNIT);
    w.ty_of[9] = fn_sig(&mut tcx, &[], ty::BOOL);
    w.ty_of[10] = fn_sig(&mut tcx, &[mut_ref_i32], mut_ref_i32);
    tcx.freeze();

    let f = Facts {
        ctor: vec![2; n_defs],
        has_self: vec![false; n_defs],
        module_of: vec![0; n_defs],
        krate: vec![0; n_defs],
        gen_total: vec![0; n_defs],
        parents: vec![0; n_defs],
        names: (0..n_defs as u32).collect(),
        crate_features: vec![vec![]],
        crate_edition: vec![2024],
        ..Default::default()
    };

    // Body 0 (def 2): fn helper(a: bool) -> i32 { 7 }
    let b_helper = {
        let mut a = Ast::new(2);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let _pat = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let l = a.node(k::E_LIT, 0, 0, st);
        a.0.lit[l as usize] = lit::INT;
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Body 1 (def 3): fn add_bool(a: bool, b: bool) -> bool { let x = a && b; (x || b) }
    let b_add_bool = {
        let mut a = Ast::new(3);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pat_a = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        let p1 = a.node(k::PARAM, 0, 0, ps);
        let pat_b = a.node(k::PAT_IDENT, 0, 0, p1);
        a.close(p1);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let slet = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_x = a.node(k::PAT_IDENT, 0, 0, slet);
        let and = a.node(k::E_BINARY, k::B_AND, 0, slet);
        let ua = a.node(k::E_PATH, 0, 0, and);
        a.0.res[ua as usize] = res::make(res::LOCAL, pat_a);
        let ub = a.node(k::E_PATH, 0, 0, and);
        a.0.res[ub as usize] = res::make(res::LOCAL, pat_b);
        a.close(and);
        a.close(slet);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let par = a.node(k::E_PAREN, 0, 0, st);
        let or = a.node(k::E_BINARY, k::B_OR, 0, par);
        let ux = a.node(k::E_PATH, 0, 0, or);
        a.0.res[ux as usize] = res::make(res::LOCAL, pat_x);
        let ub2 = a.node(k::E_PATH, 0, 0, or);
        a.0.res[ub2 as usize] = res::make(res::LOCAL, pat_b);
        a.close(or);
        a.close(par);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Body 2 (def 4): fn lit_let() -> i32 { let x = 42; let y: i32 = x; y }
    let b_lit_let = {
        let mut a = Ast::new(4);
        let root = a.node(k::FN, 0, 0, NONE);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_x = a.node(k::PAT_IDENT, 0, 0, s1);
        let l = a.node(k::E_LIT, 0, 0, s1);
        a.0.lit[l as usize] = lit::INT;
        a.close(s1);
        let s2 = a.node(k::STMT_LET, k::F_LET_INIT | k::F_HAS_TY, 0, blk);
        let pat_y = a.node(k::PAT_IDENT, 0, 0, s2);
        let ty_i32 = a.node(k::TY_PATH, 0, 0, s2);
        a.0.res[ty_i32 as usize] = res::make(res::PRIM, 2); // i32
        let _seg = a.node(k::PATH_SEG, 0, 0, ty_i32);
        a.close(ty_i32);
        let ux = a.node(k::E_PATH, 0, 0, s2);
        a.0.res[ux as usize] = res::make(res::LOCAL, pat_x);
        a.close(s2);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let uy = a.node(k::E_PATH, 0, 0, st);
        a.0.res[uy as usize] = res::make(res::LOCAL, pat_y);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Body 3 (def 5): fn tup_const() -> (i32, bool) { let t = (C_I32, true); t }
    let b_tup_const = {
        let mut a = Ast::new(5);
        let root = a.node(k::FN, 0, 0, NONE);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_t = a.node(k::PAT_IDENT, 0, 0, s1);
        let tup = a.node(k::E_TUPLE, 0, 0, s1);
        let pc = a.node(k::E_PATH, 0, 0, tup);
        a.0.res[pc as usize] = res::def(1);
        let lb = a.node(k::E_LIT, 0, 0, tup);
        a.0.lit[lb as usize] = lit::BOOL;
        a.close(tup);
        a.close(s1);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let ut = a.node(k::E_PATH, 0, 0, st);
        a.0.res[ut as usize] = res::make(res::LOCAL, pat_t);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Body 4 (def 6): fn call_and_ret(a: bool) -> i32 { let _ = &10; let r = helper(a); r }
    let b_call_and_ret = {
        let mut a = Ast::new(6);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pat_a = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let _pw = a.node(k::PAT_WILD, 0, 0, s1);
        let rf = a.node(k::E_REF, 0, 0, s1);
        let l10 = a.node(k::E_LIT, 0, 0, rf);
        a.0.lit[l10 as usize] = lit::INT;
        a.close(rf);
        a.close(s1);
        let s2 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_r = a.node(k::PAT_IDENT, 0, 0, s2);
        let call = a.node(k::E_CALL, 0, 0, s2);
        let cal = a.node(k::E_PATH, 0, 0, call);
        a.0.res[cal as usize] = res::def(2);
        let ua = a.node(k::E_PATH, 0, 0, call);
        a.0.res[ua as usize] = res::make(res::LOCAL, pat_a);
        a.close(call);
        a.close(s2);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let ur = a.node(k::E_PATH, 0, 0, st);
        a.0.res[ur as usize] = res::make(res::LOCAL, pat_r);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Body 5 (def 7): fn early_ret(x: i32) -> i32 { return x; 0 }
    let b_early_ret = {
        let mut a = Ast::new(7);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pat_x = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_SEMI, 0, 0, blk);
        let eret = a.node(k::E_RETURN, 0, 0, s1);
        let ux = a.node(k::E_PATH, 0, 0, eret);
        a.0.res[ux as usize] = res::make(res::LOCAL, pat_x);
        a.close(eret);
        a.close(s1);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let l0 = a.node(k::E_LIT, 0, 0, st);
        a.0.lit[l0 as usize] = lit::INT;
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Body 6 (def 8): fn empty_unit() {}
    let b_empty_unit = {
        let mut a = Ast::new(8);
        let root = a.node(k::FN, 0, 0, NONE);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Body 7 (def 9): fn mismatch_falls_back() -> bool { 5 }
    let b_mismatch = {
        let mut a = Ast::new(9);
        let root = a.node(k::FN, 0, 0, NONE);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let l = a.node(k::E_LIT, 0, 0, st);
        a.0.lit[l as usize] = lit::INT;
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Body 8 (def 10): fn ref_coerce_falls_back(x: &mut i32) -> &mut i32 { x }
    let b_ref_coerce = {
        let mut a = Ast::new(10);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pat_x = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let ux = a.node(k::E_PATH, 0, 0, st);
        a.0.res[ux as usize] = res::make(res::LOCAL, pat_x);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    let bodies = vec![
        b_helper,
        b_add_bool,
        b_lit_let,
        b_tup_const,
        b_call_and_ret,
        b_early_ret,
        b_empty_unit,
        b_mismatch,
        b_ref_coerce,
    ];
    (f, w, tcx, bodies)
}

fn export_and_import(base: &Tcx, src: &Tcx, tb: &TypedBody) -> (TypedBody, Vec<[u32; 4]>, Vec<u32>) {
    let mut tb = tb.clone();
    let b = Base::of(base);
    let mut ex = Export::new(src, b);
    ex.body(&mut tb);
    let d = ex.finish();
    let mut dst = base.clone();
    let mut imp = Import::new(&mut dst, b, 1000);
    imp.chunk(&d).body(&mut tb);
    (tb, dst.to_ents_vec(), dst.to_pool_vec())
}

fn assert_typed_eq(a: &TypedBody, b: &TypedBody, label: &str) {
    assert_eq!(a.def, b.def, "{label}: def");
    assert_eq!(a.ty, b.ty, "{label}: ty");
    assert_eq!(a.pexp, b.pexp, "{label}: pexp");
    assert_eq!(a.bm, b.bm, "{label}: bm");
    assert_eq!(a.params, b.params, "{label}: params");
    assert_eq!(a.ret, b.ret, "{label}: ret");
    assert_eq!(a.callee, b.callee, "{label}: callee");
    assert_eq!(a.adj, b.adj, "{label}: adj");
    assert_eq!(a.coerce_to, b.coerce_to, "{label}: coerce_to");
    assert_eq!(a.unsupported, b.unsupported, "{label}: unsupported");
    assert_eq!(a.errors.len(), b.errors.len(), "{label}: errors");
}

#[test]
fn co_check_gpu_equals_twin_equals_cpu_checker() {
    let (f, w, base, bodies) = synthetic_world();
    let lang = Lang::new(&f);

    // Pack all 9 bodies.
    let mut twin_tcx = base.clone();
    let mut packed = Vec::new();
    let mut refs = Vec::new();
    for b in &bodies {
        let p = co_check::pack_body(&f, &w, &mut twin_tcx, b).expect("synthetic body should pack");
        packed.push(p);
        refs.push(b);
    }

    // 1. Run CPU twin (`punify::drain_par`).
    let twin_out = co_check::solve_twin(&mut twin_tcx, &refs, &packed);

    // 2. Run real GPU (`PunifyGpu`, bounded < 50 ms).
    let mut gpu_tcx = twin_tcx.clone();
    let mut gpu = PunifyGpu::new().expect("PunifyGpu");
    let (gpu_out, ms) = co_check::solve_gpu_with(&mut gpu, &mut gpu_tcx, &refs, &packed).expect("GPU co-check");
    println!("co_check GPU batch ({} bodies): {ms:.3} ms", bodies.len());

    // First 7 bodies succeed on GPU & twin; last 2 (mismatch, &mut coerce) fall back to CPU (`None`).
    for i in 0..7 {
        let tw = twin_out[i].as_ref().unwrap_or_else(|| panic!("body {i} should succeed on twin"));
        let gp = gpu_out[i].as_ref().unwrap_or_else(|| panic!("body {i} should succeed on GPU"));

        // Run real CPU checker `Chk` on body `i`.
        let s = Solver::new(&w, base.clone());
        let mut chk = Chk::new(&f, &w, s, &lang, vec![&bodies[i]]);
        chk.run();
        let cpu_tb = chk.typed_with(false).remove(0);

        // Export & import each into a fresh copy of `base`: TypedBody AND interner tables must be bit-for-bit equal!
        let (c_tb, c_e, c_p) = export_and_import(&base, &chk.s.tcx, &cpu_tb);
        let (t_tb, t_e, t_p) = export_and_import(&base, &twin_tcx, tw);
        let (g_tb, g_e, g_p) = export_and_import(&base, &gpu_tcx, gp);

        assert_typed_eq(&t_tb, &c_tb, &format!("twin vs cpu body {i}"));
        assert_typed_eq(&g_tb, &c_tb, &format!("gpu vs cpu body {i}"));
        assert_eq!((&t_e, &t_p), (&c_e, &c_p), "twin interner differs on body {i}");
        assert_eq!((&g_e, &g_p), (&c_e, &c_p), "gpu interner differs on body {i}");
    }
    assert!(twin_out[7].is_none() && gpu_out[7].is_none(), "mismatch must fall back to CPU");
    assert!(twin_out[8].is_none() && gpu_out[8].is_none(), "&mut reborrow coerce must fall back to CPU");
}

#[test]
fn typed_run_dual_ended_co_processing_matches_cpu_only() {
    let (f, w, base, unit_bodies) = synthetic_world();
    // Replicate to 36 bodies across 9 chunks (4 bodies/chunk) so `use_gpu` (`n_chunks >= 4`) engages.
    let mut bodies = Vec::new();
    for _ in 0..4 {
        bodies.extend(unit_bodies.iter().cloned());
    }

    // Reference: 100% CPU (single chunk, 1 thread).
    let mut tcx_cpu = base.clone();
    let cpu = exec::run_typed(&f, &w, &mut tcx_cpu, bodies.clone(), 1, 100_000, 1000);

    // Co-processed: GPU feeder + 2 CPU workers over 9 chunks (4 bodies per chunk).
    let mut tcx_co = base.clone();
    let co = exec::run_typed(&f, &w, &mut tcx_co, bodies, 2, 100_000, 4);

    assert_eq!(co.verdicts, cpu.verdicts, "verdicts must match 100%");
    assert_eq!(co.typed.len(), cpu.typed.len());
    for (i, (a, b)) in co.typed.iter().zip(&cpu.typed).enumerate() {
        assert_typed_eq(a, b, &format!("typed_run body {i}"));
    }
    assert_eq!(tcx_co.to_ents_vec(), tcx_cpu.to_ents_vec(), "interner ents must be bit-for-bit identical");
    assert_eq!(tcx_co.to_pool_vec(), tcx_cpu.to_pool_vec(), "interner pool must be bit-for-bit identical");
}

#[test]
fn dual_ended_queue_claims_every_chunk_exactly_once() {
    let n = 1024usize;
    let states: Vec<AtomicU8> = (0..n).map(|_| AtomicU8::new(co_check::UNCLAIMED)).collect();
    let cpu_next = AtomicUsize::new(0);
    let gpu_next = AtomicUsize::new(n);
    let counts: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();

    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| {
                while let Some(c) = co_check::claim_front(&states, &cpu_next) {
                    counts[c].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
        sc.spawn(|| {
            loop {
                let b = co_check::claim_back_batch(&states, &gpu_next, co_check::GPU_BATCH_CHUNKS);
                if b.is_empty() {
                    break;
                }
                for c in b {
                    counts[c].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        });
    });

    for (c, cnt) in counts.iter().enumerate() {
        assert_eq!(cnt.load(std::sync::atomic::Ordering::Relaxed), 1, "chunk {c} not claimed exactly once");
    }
}
