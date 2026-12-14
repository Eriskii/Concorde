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
use concorde_ty::consts::{ck, pk as ppk, tf, tk, ty};
use concorde_ty::interner::TyView;
use concorde_ty::solve_cpu::world::{DefInfo, Pred};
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

    // First 8 bodies succeed on GPU & twin (including `&mut i32 -> &mut i32` exact reborrow at index 8? No, index 7 is
    // mismatch, index 8 is `&mut i32 -> &mut i32` which now succeeds on GPU with exact reborrow Adj!).
    for i in [0usize, 1, 2, 3, 4, 5, 6, 8] {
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

fn push_prim_ty(a: &mut Ast, parent: u32, prim_idx: u32) -> u32 {
    let tp = a.node(k::TY_PATH, 0, 0, parent);
    a.0.res[tp as usize] = res::make(res::PRIM, prim_idx);
    let _seg = a.node(k::PATH_SEG, 0, 0, tp);
    a.close(tp);
    tp
}

/// Wave 3 world exercising structs, fields (direct + `&self` deref), tuple/ref patterns, binary/unary/shift/cast ops,
/// `if`/`else` + diverging early-return arms (`Adj::NeverToAny`), `while`/`loop`/`break`/`continue`/`=`/`+=`,
/// arrays/repeats, generic calls + turbofish + tuple-struct/variant ctors, plus negative fallback cases.
fn wave3_world() -> (Facts, World, Tcx, Vec<Body>, Vec<Body>) {
    let mut tcx = base_tcx();
    let i32_ty = ty::INT0 + 2;
    let u8_ty = ty::UINT0;
    let u32_ty = ty::UINT0 + 2;
    let u64_ty = ty::UINT0 + 3;
    let ref_i32 = tcx.mk(tk::REF, i32_ty, 0);
    let mut_ref_i32 = tcx.mk(tk::REF_MUT, i32_ty, 0);
    let tup_iu = tcx.tuple(&[i32_ty, u32_ty]);
    let c4 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 4, 0]);
    let arr_u8_4 = tcx.mk(tk::ARRAY, u8_ty, c4);
    let param_t = tcx.mk(tk::PARAM, 0, 100);

    // Def layout:
    //  0: MOD root, 1: MOD submod
    //  2: STRUCT Point { 3: x: i32, 4: y: i32 }
    //  5: STRUCT Secret { 6: priv_f: i32 (vis = submod 1) }
    //  7: STRUCT Wrap<T>(8: T)  [ctor=1]
    //  9: ENUM Opt<T> { 10: None [ctor=0], 11: Some(12: T) [ctor=1] }
    // 13: fn id<T>(x: T) -> T
    // 14: TRAIT Tr, 15: fn bounded<T: Tr>(x: T) -> T
    // 16: IMPL Point
    // 17..26: 9 positive bodies
    // 26..32: 6 negative fallback bodies
    // 32: TRAIT Deref, 33: ASSOC_TY Deref::Target (for CPU Chk::autoderef)
    let n_defs = 34usize;
    let point_ty = tcx.adt(2, &[]);
    let ref_point = tcx.mk(tk::REF, point_ty, 0);
    let secret_ty = tcx.adt(5, &[]);
    let opt_i32 = tcx.adt(9, &[i32_ty]);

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

    // Symbols: 0="u8", 1="usize", 2="x", 3="y", 4="priv_f"
    let sym_u8 = 0u32;
    let sym_usize = 1u32;
    let sym_x = 2u32;
    let sym_y = 3u32;
    let sym_priv = 4u32;

    w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
    w.defs[1] = DefInfo { kind: dk::MOD, parent: 0, name: 1, node: 0 };
    w.defs[2] = DefInfo { kind: dk::STRUCT, parent: 0, name: 2, node: 0 };
    w.defs[3] = DefInfo { kind: dk::FIELD, parent: 2, name: sym_x, node: 0 };
    w.defs[4] = DefInfo { kind: dk::FIELD, parent: 2, name: sym_y, node: 0 };
    w.ty_of[3] = i32_ty;
    w.ty_of[4] = i32_ty;

    w.defs[5] = DefInfo { kind: dk::STRUCT, parent: 1, name: 5, node: 0 };
    w.defs[6] = DefInfo { kind: dk::FIELD, parent: 5, name: sym_priv, node: 0 };
    w.ty_of[6] = i32_ty;

    w.defs[7] = DefInfo { kind: dk::STRUCT, parent: 0, name: 7, node: 0 };
    w.gen_total[7] = 1;
    w.gen_own[7] = 1;
    w.defs[8] = DefInfo { kind: dk::FIELD, parent: 7, name: 8, node: 0 };
    w.ty_of[8] = param_t;

    w.defs[9] = DefInfo { kind: dk::ENUM, parent: 0, name: 9, node: 0 };
    w.gen_total[9] = 1;
    w.gen_own[9] = 1;
    w.defs[10] = DefInfo { kind: dk::VARIANT, parent: 9, name: 10, node: 0 };
    w.defs[11] = DefInfo { kind: dk::VARIANT, parent: 9, name: 11, node: 0 };
    w.defs[12] = DefInfo { kind: dk::FIELD, parent: 11, name: 12, node: 0 };
    w.ty_of[12] = param_t;

    w.defs[13] = DefInfo { kind: dk::FN, parent: 0, name: 13, node: 0 };
    w.gen_total[13] = 1;
    w.gen_own[13] = 1;
    w.ty_of[13] = fn_sig(&mut tcx, &[param_t], param_t);

    w.defs[14] = DefInfo { kind: dk::TRAIT, parent: 0, name: 14, node: 0 };
    w.defs[15] = DefInfo { kind: dk::FN, parent: 0, name: 15, node: 0 };
    w.gen_total[15] = 1;
    w.gen_own[15] = 1;
    w.ty_of[15] = fn_sig(&mut tcx, &[param_t], param_t);
    let p_args = tcx.intern_list(&[param_t]);
    w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: p_args, b: 14 });
    w.pred_first[15] = 0;
    w.pred_count[15] = 1;

    w.defs[16] = DefInfo { kind: dk::IMPL, parent: 0, name: 16, node: 0 };
    w.ty_of[16] = point_ty;

    for d in 17..32 {
        w.defs[d] = DefInfo { kind: dk::FN, parent: 0, name: d as u32, node: 0 };
    }
    w.defs[18] = DefInfo { kind: dk::ASSOC_FN, parent: 16, name: 18, node: 0 };
    w.defs[32] = DefInfo { kind: dk::TRAIT, parent: 0, name: 32, node: 0 };
    w.defs[33] = DefInfo { kind: dk::ASSOC_TY, parent: 32, name: 33, node: 0 };

    // Positive fn signatures (17..26).
    w.ty_of[17] = fn_sig(&mut tcx, &[ref_point], i32_ty);
    w.ty_of[18] = fn_sig(&mut tcx, &[ref_point], ref_i32);
    w.ty_of[19] = fn_sig(&mut tcx, &[tup_iu], i32_ty);
    w.ty_of[20] = fn_sig(&mut tcx, &[u32_ty, u8_ty, ref_i32], u64_ty);
    w.ty_of[21] = fn_sig(&mut tcx, &[ty::BOOL, i32_ty], i32_ty);
    w.ty_of[22] = fn_sig(&mut tcx, &[i32_ty], i32_ty);
    w.ty_of[23] = fn_sig(&mut tcx, &[], arr_u8_4);
    w.ty_of[24] = fn_sig(&mut tcx, &[i32_ty], opt_i32);
    w.ty_of[25] = fn_sig(&mut tcx, &[], i32_ty);

    // Negative fallback fn signatures (26..32).
    w.ty_of[26] = fn_sig(&mut tcx, &[i32_ty, ty::BOOL], i32_ty);
    w.ty_of[27] = fn_sig(&mut tcx, &[u32_ty], u32_ty);
    w.ty_of[28] = fn_sig(&mut tcx, &[secret_ty], i32_ty);
    w.ty_of[29] = fn_sig(&mut tcx, &[i32_ty], i32_ty);
    w.ty_of[30] = fn_sig(&mut tcx, &[], i32_ty);
    w.ty_of[31] = fn_sig(&mut tcx, &[mut_ref_i32], ref_i32);
    tcx.freeze();

    let mut f = Facts {
        ctor: vec![2; n_defs],
        has_self: vec![false; n_defs],
        module_of: vec![0; n_defs],
        krate: vec![0; n_defs],
        gen_total: w.gen_total.clone(),
        parents: (0..n_defs).map(|d| w.defs[d].parent).collect(),
        names: (0..n_defs as u32).collect(),
        syms: vec!["u8".into(), "usize".into(), "x".into(), "y".into(), "priv_f".into()],
        crate_features: vec![vec![]],
        crate_edition: vec![2024],
        ..Default::default()
    };
    f.ctor[7] = 1;
    f.ctor[10] = 0;
    f.ctor[11] = 1;
    f.fields.insert(2, vec![3, 4]);
    f.fields.insert(5, vec![6]);
    f.fields.insert(7, vec![8]);
    f.fields.insert(11, vec![12]);
    f.field_vis.insert(6, 1); // Secret::priv_f restricted to submod 1

    // Pos 0 (def 17): fn struct_and_field(p: &Point) -> i32 { let q = Point { x: p.x, y: p.y }; q.x + q.y }
    let p0_body = {
        let mut a = Ast::new(17);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pat_p = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_q = a.node(k::PAT_IDENT, 0, 0, s1);
        let es = a.node(k::E_STRUCT, 0, 0, s1);
        let sp = a.node(k::E_PATH, 0, 0, es);
        a.0.res[sp as usize] = res::def(2);
        let fi1 = a.node(k::E_FIELD_INIT, 0, sym_x, es);
        let fx1 = a.node(k::E_FIELD, 0, sym_x, fi1);
        let up1 = a.node(k::E_PATH, 0, 0, fx1);
        a.0.res[up1 as usize] = res::make(res::LOCAL, pat_p);
        a.close(fx1);
        a.close(fi1);
        let fi2 = a.node(k::E_FIELD_INIT, 0, sym_y, es);
        let fy1 = a.node(k::E_FIELD, 0, sym_y, fi2);
        let up2 = a.node(k::E_PATH, 0, 0, fy1);
        a.0.res[up2 as usize] = res::make(res::LOCAL, pat_p);
        a.close(fy1);
        a.close(fi2);
        a.close(es);
        a.close(s1);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let add = a.node(k::E_BINARY, k::B_ADD, 0, st);
        let qx = a.node(k::E_FIELD, 0, sym_x, add);
        let uq1 = a.node(k::E_PATH, 0, 0, qx);
        a.0.res[uq1 as usize] = res::make(res::LOCAL, pat_q);
        a.close(qx);
        let qy = a.node(k::E_FIELD, 0, sym_y, add);
        let uq2 = a.node(k::E_PATH, 0, 0, qy);
        a.0.res[uq2 as usize] = res::make(res::LOCAL, pat_q);
        a.close(qy);
        a.close(add);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 1 (def 18): fn get_x(&self) -> &i32 { &self.x }
    let p1_body = {
        let mut a = Ast::new(18);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let sp = a.node(k::SELF_PARAM, 0, 0, ps);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let rf = a.node(k::E_REF, 0, 0, st);
        let fx = a.node(k::E_FIELD, 0, sym_x, rf);
        let us = a.node(k::E_PATH, 0, 0, fx);
        a.0.res[us as usize] = res::make(res::LOCAL, sp);
        a.close(fx);
        a.close(rf);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 2 (def 19): fn tuple_pat_and_field(t: (i32, u32)) -> i32 { let (a, _) = t; let &r = &a; r + t.0 }
    let p2_body = {
        let mut a = Ast::new(19);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pat_t = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pt = a.node(k::PAT_TUPLE, 0, 0, s1);
        let pat_a = a.node(k::PAT_IDENT, 0, 0, pt);
        let _pw = a.node(k::PAT_WILD, 0, 0, pt);
        a.close(pt);
        let ut1 = a.node(k::E_PATH, 0, 0, s1);
        a.0.res[ut1 as usize] = res::make(res::LOCAL, pat_t);
        a.close(s1);
        let s2 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pr = a.node(k::PAT_REF, 0, 0, s2);
        let pat_r = a.node(k::PAT_IDENT, 0, 0, pr);
        a.close(pr);
        let ra = a.node(k::E_REF, 0, 0, s2);
        let ua = a.node(k::E_PATH, 0, 0, ra);
        a.0.res[ua as usize] = res::make(res::LOCAL, pat_a);
        a.close(ra);
        a.close(s2);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let add = a.node(k::E_BINARY, k::B_ADD, 0, st);
        let ur = a.node(k::E_PATH, 0, 0, add);
        a.0.res[ur as usize] = res::make(res::LOCAL, pat_r);
        let tf0 = a.node(k::E_TUPLE_FIELD, 0, 0, add);
        a.0.litval[tf0 as usize] = 0;
        let ut2 = a.node(k::E_PATH, 0, 0, tf0);
        a.0.res[ut2 as usize] = res::make(res::LOCAL, pat_t);
        a.close(tf0);
        a.close(add);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 3 (def 20): fn ops_and_cast(a: u32, b: u8, p: &i32) -> u64 {
    //   let s = (a << b) & 255; let n = -(*p); let f = !b; ((s as i32) + n + (f as i32)) as u64
    // }
    let p3_body = {
        let mut a = Ast::new(20);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pat_a = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        let p1 = a.node(k::PARAM, 0, 0, ps);
        let pat_b = a.node(k::PAT_IDENT, 0, 0, p1);
        a.close(p1);
        let p2 = a.node(k::PARAM, 0, 0, ps);
        let pat_p = a.node(k::PAT_IDENT, 0, 0, p2);
        a.close(p2);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_s = a.node(k::PAT_IDENT, 0, 0, s1);
        let ba = a.node(k::E_BINARY, k::B_BITAND, 0, s1);
        let shl = a.node(k::E_BINARY, k::B_SHL, 0, ba);
        let ua = a.node(k::E_PATH, 0, 0, shl);
        a.0.res[ua as usize] = res::make(res::LOCAL, pat_a);
        let ub1 = a.node(k::E_PATH, 0, 0, shl);
        a.0.res[ub1 as usize] = res::make(res::LOCAL, pat_b);
        a.close(shl);
        let l255 = a.node(k::E_LIT, 0, 0, ba);
        a.0.lit[l255 as usize] = lit::INT;
        a.close(ba);
        a.close(s1);
        let s2 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_n = a.node(k::PAT_IDENT, 0, 0, s2);
        let neg = a.node(k::E_UNARY, k::U_NEG, 0, s2);
        let der = a.node(k::E_UNARY, k::U_DEREF, 0, neg);
        let up = a.node(k::E_PATH, 0, 0, der);
        a.0.res[up as usize] = res::make(res::LOCAL, pat_p);
        a.close(der);
        a.close(neg);
        a.close(s2);
        let s3 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_f = a.node(k::PAT_IDENT, 0, 0, s3);
        let not = a.node(k::E_UNARY, k::U_NOT, 0, s3);
        let ub2 = a.node(k::E_PATH, 0, 0, not);
        a.0.res[ub2 as usize] = res::make(res::LOCAL, pat_b);
        a.close(not);
        a.close(s3);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let cast_out = a.node(k::E_CAST, 0, 0, st);
        let add2 = a.node(k::E_BINARY, k::B_ADD, 0, cast_out);
        let add1 = a.node(k::E_BINARY, k::B_ADD, 0, add2);
        let cs = a.node(k::E_CAST, 0, 0, add1);
        let us = a.node(k::E_PATH, 0, 0, cs);
        a.0.res[us as usize] = res::make(res::LOCAL, pat_s);
        push_prim_ty(&mut a, cs, 2); // i32
        a.close(cs);
        let un = a.node(k::E_PATH, 0, 0, add1);
        a.0.res[un as usize] = res::make(res::LOCAL, pat_n);
        a.close(add1);
        let cf = a.node(k::E_CAST, 0, 0, add2);
        let uf = a.node(k::E_PATH, 0, 0, cf);
        a.0.res[uf as usize] = res::make(res::LOCAL, pat_f);
        push_prim_ty(&mut a, cf, 2); // i32
        a.close(cf);
        a.close(add2);
        push_prim_ty(&mut a, cast_out, 9); // u64
        a.close(cast_out);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 4 (def 21): fn if_and_early_ret(c: bool, x: i32) -> i32 { if c { return 1; } if x > 0 { x } else { 0 } }
    let p4_body = {
        let mut a = Ast::new(21);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pat_c = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        let p1 = a.node(k::PARAM, 0, 0, ps);
        let pat_x = a.node(k::PAT_IDENT, 0, 0, p1);
        a.close(p1);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_EXPR, 0, 0, blk);
        let if1 = a.node(k::E_IF, 0, 0, s1);
        let uc = a.node(k::E_PATH, 0, 0, if1);
        a.0.res[uc as usize] = res::make(res::LOCAL, pat_c);
        let tb1 = a.node(k::E_BLOCK, 0, 0, if1);
        let rs = a.node(k::STMT_SEMI, 0, 0, tb1);
        let er = a.node(k::E_RETURN, 0, 0, rs);
        let l1 = a.node(k::E_LIT, 0, 0, er);
        a.0.lit[l1 as usize] = lit::INT;
        a.close(er);
        a.close(rs);
        a.close(tb1);
        a.close(if1);
        a.close(s1);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let if2 = a.node(k::E_IF, k::F_HAS_ELSE, 0, st);
        let gt = a.node(k::E_BINARY, k::B_GT, 0, if2);
        let ux1 = a.node(k::E_PATH, 0, 0, gt);
        a.0.res[ux1 as usize] = res::make(res::LOCAL, pat_x);
        let l0 = a.node(k::E_LIT, 0, 0, gt);
        a.0.lit[l0 as usize] = lit::INT;
        a.close(gt);
        let tb2 = a.node(k::E_BLOCK, 0, 0, if2);
        let ts = a.node(k::STMT_EXPR, 0, 0, tb2);
        let ux2 = a.node(k::E_PATH, 0, 0, ts);
        a.0.res[ux2 as usize] = res::make(res::LOCAL, pat_x);
        a.close(ts);
        a.close(tb2);
        let eb2 = a.node(k::E_BLOCK, 0, 0, if2);
        let es = a.node(k::STMT_EXPR, 0, 0, eb2);
        let lz = a.node(k::E_LIT, 0, 0, es);
        a.0.lit[lz as usize] = lit::INT;
        a.close(es);
        a.close(eb2);
        a.close(if2);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 5 (def 22): fn while_assign_loop(n: i32) -> i32 {
    //   let mut i = 0; let mut s = 0;
    //   while i < n { i += 1; if i == 3 { continue; } s = s + i; }
    //   loop { break; }
    //   s
    // }
    let p5_body = {
        let mut a = Ast::new(22);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pat_n = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_i = a.node(k::PAT_IDENT, k::F_PAT_MUT, 0, s1);
        let l0a = a.node(k::E_LIT, 0, 0, s1);
        a.0.lit[l0a as usize] = lit::INT;
        a.close(s1);
        let s2 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_s = a.node(k::PAT_IDENT, k::F_PAT_MUT, 0, s2);
        let l0b = a.node(k::E_LIT, 0, 0, s2);
        a.0.lit[l0b as usize] = lit::INT;
        a.close(s2);
        let sw = a.node(k::STMT_EXPR, 0, 0, blk);
        let wh = a.node(k::E_WHILE, 0, 0, sw);
        let lt = a.node(k::E_BINARY, k::B_LT, 0, wh);
        let ui1 = a.node(k::E_PATH, 0, 0, lt);
        a.0.res[ui1 as usize] = res::make(res::LOCAL, pat_i);
        let un = a.node(k::E_PATH, 0, 0, lt);
        a.0.res[un as usize] = res::make(res::LOCAL, pat_n);
        a.close(lt);
        let wblk = a.node(k::E_BLOCK, 0, 0, wh);
        let ws1 = a.node(k::STMT_SEMI, 0, 0, wblk);
        let aop = a.node(k::E_ASSIGN_OP, k::B_ADD, 0, ws1);
        let ui2 = a.node(k::E_PATH, 0, 0, aop);
        a.0.res[ui2 as usize] = res::make(res::LOCAL, pat_i);
        let l1 = a.node(k::E_LIT, 0, 0, aop);
        a.0.lit[l1 as usize] = lit::INT;
        a.close(aop);
        a.close(ws1);
        let ws2 = a.node(k::STMT_EXPR, 0, 0, wblk);
        let wif = a.node(k::E_IF, 0, 0, ws2);
        let eq = a.node(k::E_BINARY, k::B_EQ, 0, wif);
        let ui3 = a.node(k::E_PATH, 0, 0, eq);
        a.0.res[ui3 as usize] = res::make(res::LOCAL, pat_i);
        let l3 = a.node(k::E_LIT, 0, 0, eq);
        a.0.lit[l3 as usize] = lit::INT;
        a.close(eq);
        let cblk = a.node(k::E_BLOCK, 0, 0, wif);
        let cs = a.node(k::STMT_SEMI, 0, 0, cblk);
        let _ec = a.node(k::E_CONTINUE, 0, 0, cs);
        a.close(cs);
        a.close(cblk);
        a.close(wif);
        a.close(ws2);
        let ws3 = a.node(k::STMT_SEMI, 0, 0, wblk);
        let asg = a.node(k::E_ASSIGN, 0, 0, ws3);
        let us1 = a.node(k::E_PATH, 0, 0, asg);
        a.0.res[us1 as usize] = res::make(res::LOCAL, pat_s);
        let add = a.node(k::E_BINARY, k::B_ADD, 0, asg);
        let us2 = a.node(k::E_PATH, 0, 0, add);
        a.0.res[us2 as usize] = res::make(res::LOCAL, pat_s);
        let ui4 = a.node(k::E_PATH, 0, 0, add);
        a.0.res[ui4 as usize] = res::make(res::LOCAL, pat_i);
        a.close(add);
        a.close(asg);
        a.close(ws3);
        a.close(wblk);
        a.close(wh);
        a.close(sw);
        let sl = a.node(k::STMT_EXPR, 0, 0, blk);
        let lp = a.node(k::E_LOOP, 0, 0, sl);
        let lblk = a.node(k::E_BLOCK, 0, 0, lp);
        let bs = a.node(k::STMT_SEMI, 0, 0, lblk);
        let _eb = a.node(k::E_BREAK, 0, 0, bs);
        a.close(bs);
        a.close(lblk);
        a.close(lp);
        a.close(sl);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let us3 = a.node(k::E_PATH, 0, 0, st);
        a.0.res[us3 as usize] = res::make(res::LOCAL, pat_s);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 6 (def 23): fn arrays_and_tys() -> [u8; 4] {
    //   let a: [u8; 4] = [0; 4]; let _ = [1u8, 2, 3]; let _: *const u8 = 0usize as *const u8; a
    // }
    let p6_body = {
        let mut a = Ast::new(23);
        let root = a.node(k::FN, 0, 0, NONE);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_LET, k::F_LET_INIT | k::F_HAS_TY, 0, blk);
        let pat_a = a.node(k::PAT_IDENT, 0, 0, s1);
        let tarr = a.node(k::TY_ARRAY, 0, 0, s1);
        push_prim_ty(&mut a, tarr, 6); // u8
        let alen = a.node(k::ARRAY_LEN, 0, 0, tarr);
        let l4 = a.node(k::E_LIT, 0, 0, alen);
        a.0.lit[l4 as usize] = lit::INT;
        a.0.litval[l4 as usize] = 4;
        a.close(alen);
        a.close(tarr);
        let rep = a.node(k::E_REPEAT, 0, 0, s1);
        let l0 = a.node(k::E_LIT, 0, 0, rep);
        a.0.lit[l0 as usize] = lit::INT;
        let rc = a.node(k::E_LIT, 0, 0, rep);
        a.0.lit[rc as usize] = lit::INT;
        a.0.litval[rc as usize] = 4;
        a.close(rep);
        a.close(s1);
        let s2 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let _pw1 = a.node(k::PAT_WILD, 0, 0, s2);
        let earr = a.node(k::E_ARRAY, 0, 0, s2);
        let e1 = a.node(k::E_LIT, 0, 0, earr);
        a.0.lit[e1 as usize] = lit::INT;
        a.0.suffix[e1 as usize] = sym_u8;
        let e2 = a.node(k::E_LIT, 0, 0, earr);
        a.0.lit[e2 as usize] = lit::INT;
        let e3 = a.node(k::E_LIT, 0, 0, earr);
        a.0.lit[e3 as usize] = lit::INT;
        a.close(earr);
        a.close(s2);
        let s3 = a.node(k::STMT_LET, k::F_LET_INIT | k::F_HAS_TY, 0, blk);
        let _pw2 = a.node(k::PAT_WILD, 0, 0, s3);
        let tptr1 = a.node(k::TY_PTR, 0, 0, s3);
        push_prim_ty(&mut a, tptr1, 6);
        a.close(tptr1);
        let cast = a.node(k::E_CAST, 0, 0, s3);
        let l0u = a.node(k::E_LIT, 0, 0, cast);
        a.0.lit[l0u as usize] = lit::INT;
        a.0.suffix[l0u as usize] = sym_usize;
        let tptr2 = a.node(k::TY_PTR, 0, 0, cast);
        push_prim_ty(&mut a, tptr2, 6);
        a.close(tptr2);
        a.close(cast);
        a.close(s3);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let ua = a.node(k::E_PATH, 0, 0, st);
        a.0.res[ua as usize] = res::make(res::LOCAL, pat_a);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 7 (def 24): fn generic_calls(x: i32) -> Opt<i32> {
    //   let _ = Wrap(x); let y = id::<i32>(x); if y == 0 { None } else { Some(y) }
    // }
    let p7_body = {
        let mut a = Ast::new(24);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pat_x = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let _pw = a.node(k::PAT_WILD, 0, 0, s1);
        let cw = a.node(k::E_CALL, 0, 0, s1);
        let pw = a.node(k::E_PATH, 0, 0, cw);
        a.0.res[pw as usize] = res::def(7);
        let _wseg = a.node(k::PATH_SEG, 0, 0, pw);
        a.close(pw);
        let ux1 = a.node(k::E_PATH, 0, 0, cw);
        a.0.res[ux1 as usize] = res::make(res::LOCAL, pat_x);
        a.close(cw);
        a.close(s1);
        let s2 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pat_y = a.node(k::PAT_IDENT, 0, 0, s2);
        let cid = a.node(k::E_CALL, 0, 0, s2);
        let pid = a.node(k::E_PATH, 0, 0, cid);
        a.0.res[pid as usize] = res::def(13);
        let iseg = a.node(k::PATH_SEG, k::F_ANGLE, 0, pid);
        push_prim_ty(&mut a, iseg, 2); // i32
        a.close(iseg);
        a.close(pid);
        let ux2 = a.node(k::E_PATH, 0, 0, cid);
        a.0.res[ux2 as usize] = res::make(res::LOCAL, pat_x);
        a.close(cid);
        a.close(s2);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let eif = a.node(k::E_IF, k::F_HAS_ELSE, 0, st);
        let eq = a.node(k::E_BINARY, k::B_EQ, 0, eif);
        let uy1 = a.node(k::E_PATH, 0, 0, eq);
        a.0.res[uy1 as usize] = res::make(res::LOCAL, pat_y);
        let l0 = a.node(k::E_LIT, 0, 0, eq);
        a.0.lit[l0 as usize] = lit::INT;
        a.close(eq);
        let tb = a.node(k::E_BLOCK, 0, 0, eif);
        let ts = a.node(k::STMT_EXPR, 0, 0, tb);
        let pn = a.node(k::E_PATH, 0, 0, ts);
        a.0.res[pn as usize] = res::def(10); // None
        let _nseg = a.node(k::PATH_SEG, 0, 0, pn);
        a.close(pn);
        a.close(ts);
        a.close(tb);
        let eb = a.node(k::E_BLOCK, 0, 0, eif);
        let es = a.node(k::STMT_EXPR, 0, 0, eb);
        let cs = a.node(k::E_CALL, 0, 0, es);
        let psome = a.node(k::E_PATH, 0, 0, cs);
        a.0.res[psome as usize] = res::def(11); // Some
        let _sseg = a.node(k::PATH_SEG, 0, 0, psome);
        a.close(psome);
        let uy2 = a.node(k::E_PATH, 0, 0, cs);
        a.0.res[uy2 as usize] = res::make(res::LOCAL, pat_y);
        a.close(cs);
        a.close(es);
        a.close(eb);
        a.close(eif);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 8 (def 25): fn ret_only_diverging_root() -> i32 { return 7; }
    let p8_body = {
        let mut a = Ast::new(25);
        let root = a.node(k::FN, 0, 0, NONE);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_SEMI, 0, 0, blk);
        let er = a.node(k::E_RETURN, 0, 0, s1);
        let l7 = a.node(k::E_LIT, 0, 0, er);
        a.0.lit[l7 as usize] = lit::INT;
        a.close(er);
        a.close(s1);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Neg 0 (def 26): fn bad_binop(a: i32, b: bool) -> i32 { a + b }
    let n0_body = {
        let mut a = Ast::new(26);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pa = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        let p1 = a.node(k::PARAM, 0, 0, ps);
        let pb = a.node(k::PAT_IDENT, 0, 0, p1);
        a.close(p1);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let add = a.node(k::E_BINARY, k::B_ADD, 0, st);
        let ua = a.node(k::E_PATH, 0, 0, add);
        a.0.res[ua as usize] = res::make(res::LOCAL, pa);
        let ub = a.node(k::E_PATH, 0, 0, add);
        a.0.res[ub as usize] = res::make(res::LOCAL, pb);
        a.close(add);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Neg 1 (def 27): fn bad_neg(a: u32) -> u32 { -a }
    let n1_body = {
        let mut a = Ast::new(27);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pa = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let neg = a.node(k::E_UNARY, k::U_NEG, 0, st);
        let ua = a.node(k::E_PATH, 0, 0, neg);
        a.0.res[ua as usize] = res::make(res::LOCAL, pa);
        a.close(neg);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Neg 2 (def 28): fn priv_field(s: Secret) -> i32 { s.priv_f }
    let n2_body = {
        let mut a = Ast::new(28);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let ps_ = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let ef = a.node(k::E_FIELD, 0, sym_priv, st);
        let us = a.node(k::E_PATH, 0, 0, ef);
        a.0.res[us as usize] = res::make(res::LOCAL, ps_);
        a.close(ef);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Neg 3 (def 29): fn bounded_call(x: i32) -> i32 { bounded(x) }
    let n3_body = {
        let mut a = Ast::new(29);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let px = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let c = a.node(k::E_CALL, 0, 0, st);
        let pc = a.node(k::E_PATH, 0, 0, c);
        a.0.res[pc as usize] = res::def(15);
        let ux = a.node(k::E_PATH, 0, 0, c);
        a.0.res[ux as usize] = res::make(res::LOCAL, px);
        a.close(c);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Neg 4 (def 30): fn val_break_loop() -> i32 { loop { break 1; } }
    let n4_body = {
        let mut a = Ast::new(30);
        let root = a.node(k::FN, 0, 0, NONE);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let lp = a.node(k::E_LOOP, 0, 0, st);
        let lb = a.node(k::E_BLOCK, 0, 0, lp);
        let bs = a.node(k::STMT_SEMI, 0, 0, lb);
        let eb = a.node(k::E_BREAK, 0, 0, bs);
        let l1 = a.node(k::E_LIT, 0, 0, eb);
        a.0.lit[l1 as usize] = lit::INT;
        a.close(eb);
        a.close(bs);
        a.close(lb);
        a.close(lp);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Neg 5 (def 31): fn mut_to_shared_ref(x: &mut i32) -> &i32 { x }
    let n5_body = {
        let mut a = Ast::new(31);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let px = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let ux = a.node(k::E_PATH, 0, 0, st);
        a.0.res[ux as usize] = res::make(res::LOCAL, px);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    let pos = vec![p0_body, p1_body, p2_body, p3_body, p4_body, p5_body, p6_body, p7_body, p8_body];
    let neg = vec![n0_body, n1_body, n2_body, n3_body, n4_body, n5_body];
    (f, w, tcx, pos, neg)
}

#[test]
fn co_check_wave3_constructs_and_fallbacks() {
    let (f, w, base, pos, neg) = wave3_world();
    let mut lang = Lang::new(&f);
    lang.deref = 32;
    lang.deref_target = 33;

    // 1. All positive Wave 3 bodies must pack, solve on both twin and Metal GPU, and match CPU `Chk` bit-for-bit.
    let mut twin_tcx = base.clone();
    let mut packed = Vec::with_capacity(pos.len());
    let mut refs = Vec::with_capacity(pos.len());
    for (i, b) in pos.iter().enumerate() {
        let p = co_check::pack_body(&f, &w, &mut twin_tcx, b).unwrap_or_else(|| panic!("pos body {i} should pack"));
        packed.push(p);
        refs.push(b);
    }

    let twin_out = co_check::solve_twin(&mut twin_tcx, &refs, &packed);
    let mut gpu_tcx = twin_tcx.clone();
    let mut gpu = PunifyGpu::new().expect("PunifyGpu");
    let (gpu_out, ms) = co_check::solve_gpu_with(&mut gpu, &mut gpu_tcx, &refs, &packed).expect("GPU wave3 batch");
    println!("co_check Wave 3 GPU batch ({} bodies): {ms:.3} ms", pos.len());

    for i in 0..pos.len() {
        let tw = twin_out[i].as_ref().unwrap_or_else(|| panic!("pos body {i} should succeed on twin"));
        let gp = gpu_out[i].as_ref().unwrap_or_else(|| panic!("pos body {i} should succeed on GPU"));

        let s = Solver::new(&w, base.clone());
        let mut chk = Chk::new(&f, &w, s, &lang, vec![&pos[i]]);
        chk.run();
        let cpu_tb = chk.typed_with(false).remove(0);

        let (c_tb, c_e, c_p) = export_and_import(&base, &chk.s.tcx, &cpu_tb);
        let (t_tb, t_e, t_p) = export_and_import(&base, &twin_tcx, tw);
        let (g_tb, g_e, g_p) = export_and_import(&base, &gpu_tcx, gp);

        assert_typed_eq(&t_tb, &c_tb, &format!("wave3 twin vs cpu body {i}"));
        assert_typed_eq(&g_tb, &c_tb, &format!("wave3 gpu vs cpu body {i}"));
        assert_eq!((&t_e, &t_p), (&c_e, &c_p), "wave3 twin interner differs on body {i}");
        assert_eq!((&g_e, &g_p), (&c_e, &c_p), "wave3 gpu interner differs on body {i}");
    }

    // 2. All negative fallback bodies must decline either at `pack_body` or at `finish_body` (both twin and GPU).
    let mut neg_tcx = base.clone();
    let mut neg_packed = Vec::new();
    let mut neg_refs = Vec::new();
    for b in &neg {
        if let Some(p) = co_check::pack_body(&f, &w, &mut neg_tcx, b) {
            neg_packed.push(p);
            neg_refs.push(b);
        }
    }
    if !neg_packed.is_empty() {
        let n_twin = co_check::solve_twin(&mut neg_tcx, &neg_refs, &neg_packed);
        let mut ng_tcx = neg_tcx.clone();
        let (n_gpu, _) = co_check::solve_gpu_with(&mut gpu, &mut ng_tcx, &neg_refs, &neg_packed).expect("GPU neg");
        for (i, (t, g)) in n_twin.iter().zip(&n_gpu).enumerate() {
            assert!(t.is_none() && g.is_none(), "neg packed body {i} must fall back to CPU");
        }
    }
}

#[test]
fn co_check_wave4_match_and_inherent_methods() {
    let mut tcx = base_tcx();
    let i32_ty = ty::INT0 + 2;
    let param_t = tcx.mk(tk::PARAM, 0, 100);

    // Defs:
    //  0: MOD root
    //  1: STRUCT Point { 2: x: i32 }
    //  3: IMPL Point
    //  4: fn Point::get_val(self) -> i32
    //  5: fn Point::get_ref(&self) -> i32
    //  6: fn Point::bump_mut(&mut self, d: i32) -> i32
    //  7: fn Point::tr_clash(&self) -> i32
    //  8: TRAIT ClashTr, 9: fn ClashTr::tr_clash(&self) -> i32
    // 10: ENUM Opt<T> { 11: None [ctor=0] }
    // 12: TRAIT Deref, 13: ASSOC_TY Deref::Target
    // 14..19: positive test fns (5 bodies)
    // 19..21: negative fallback fns (2 bodies)
    let n_defs = 21usize;
    let point_ty = tcx.adt(1, &[]);
    let ref_point = tcx.mk(tk::REF, point_ty, 0);
    let mut_ref_point = tcx.mk(tk::REF_MUT, point_ty, 0);
    let opt_i32 = tcx.adt(10, &[i32_ty]);
    let simp_point = concorde_ty::solve_cpu::simp_of(&tcx, point_ty);

    let sym_get_val = 0u32;
    let sym_get_ref = 1u32;
    let sym_bump_mut = 2u32;
    let sym_clash = 3u32;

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
    w.defs[1] = DefInfo { kind: dk::STRUCT, parent: 0, name: 1, node: 0 };
    w.defs[2] = DefInfo { kind: dk::FIELD, parent: 1, name: 2, node: 0 };
    w.ty_of[2] = i32_ty;
    w.defs[3] = DefInfo { kind: dk::IMPL, parent: 0, name: 3, node: 0 };
    w.ty_of[3] = point_ty;
    w.defs[4] = DefInfo { kind: dk::ASSOC_FN, parent: 3, name: sym_get_val, node: 0 };
    w.defs[5] = DefInfo { kind: dk::ASSOC_FN, parent: 3, name: sym_get_ref, node: 0 };
    w.defs[6] = DefInfo { kind: dk::ASSOC_FN, parent: 3, name: sym_bump_mut, node: 0 };
    w.defs[7] = DefInfo { kind: dk::ASSOC_FN, parent: 3, name: sym_clash, node: 0 };
    w.ty_of[4] = fn_sig(&mut tcx, &[point_ty], i32_ty);
    w.ty_of[5] = fn_sig(&mut tcx, &[ref_point], i32_ty);
    w.ty_of[6] = fn_sig(&mut tcx, &[mut_ref_point, i32_ty], i32_ty);
    w.ty_of[7] = fn_sig(&mut tcx, &[ref_point], i32_ty);

    w.defs[8] = DefInfo { kind: dk::TRAIT, parent: 0, name: 8, node: 0 };
    w.gen_total[8] = 1;
    w.gen_own[8] = 1;
    w.defs[9] = DefInfo { kind: dk::ASSOC_FN, parent: 8, name: sym_clash, node: 0 };
    w.gen_total[9] = 1;
    let ref_param = tcx.mk(tk::REF, param_t, 0);
    w.ty_of[9] = fn_sig(&mut tcx, &[ref_param], i32_ty);

    w.defs[10] = DefInfo { kind: dk::ENUM, parent: 0, name: 10, node: 0 };
    w.gen_total[10] = 1;
    w.gen_own[10] = 1;
    w.defs[11] = DefInfo { kind: dk::VARIANT, parent: 10, name: 11, node: 0 };
    w.defs[12] = DefInfo { kind: dk::TRAIT, parent: 0, name: 12, node: 0 };
    w.defs[13] = DefInfo { kind: dk::ASSOC_TY, parent: 12, name: 13, node: 0 };

    for d in 14..n_defs {
        w.defs[d] = DefInfo { kind: dk::FN, parent: 0, name: d as u32, node: 0 };
    }
    w.ty_of[14] = fn_sig(&mut tcx, &[i32_ty], i32_ty);
    w.ty_of[15] = fn_sig(&mut tcx, &[opt_i32, ty::BOOL], i32_ty);
    w.ty_of[16] = fn_sig(&mut tcx, &[point_ty], i32_ty);
    w.ty_of[17] = fn_sig(&mut tcx, &[ref_point], i32_ty);
    w.ty_of[18] = fn_sig(&mut tcx, &[mut_ref_point], i32_ty);
    w.ty_of[19] = fn_sig(&mut tcx, &[point_ty], i32_ty);
    w.ty_of[20] = fn_sig(&mut tcx, &[i32_ty], i32_ty);
    tcx.freeze();

    let mut f = Facts {
        ctor: vec![2; n_defs],
        has_self: vec![false; n_defs],
        module_of: vec![0; n_defs],
        krate: vec![0; n_defs],
        gen_total: w.gen_total.clone(),
        parents: (0..n_defs).map(|d| w.defs[d].parent).collect(),
        names: (0..n_defs as u32).collect(),
        syms: vec!["get_val".into(), "get_ref".into(), "bump_mut".into(), "tr_clash".into()],
        crate_features: vec![vec![]],
        crate_edition: vec![2024],
        ..Default::default()
    };
    f.ctor[11] = 0;
    f.fields.insert(1, vec![2]);
    for d in [4usize, 5, 6, 7, 9] {
        f.has_self[d] = true;
    }
    f.inherent_methods.insert((simp_point, sym_get_val), vec![(3, 4)]);
    f.inherent_methods.insert((simp_point, sym_get_ref), vec![(3, 5)]);
    f.inherent_methods.insert((simp_point, sym_bump_mut), vec![(3, 6)]);
    f.inherent_methods.insert((simp_point, sym_clash), vec![(3, 7)]);
    f.methods_by_name.insert(sym_clash, vec![(8, 9)]);
    f.scope_traits.insert(0, vec![8]);

    // Pos 0 (def 14): fn match_int_div(x: i32) -> i32 { match x { 0 => { return -1; }, 1 => 10, n => n + 1 } }
    let b0 = {
        let mut a = Ast::new(14);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let px = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let m = a.node(k::E_MATCH, 0, 0, st);
        let ux = a.node(k::E_PATH, 0, 0, m);
        a.0.res[ux as usize] = res::make(res::LOCAL, px);
        // Arm 0: 0 => { return -1; }
        let a0 = a.node(k::ARM, 0, 0, m);
        let pl0 = a.node(k::PAT_LIT, 0, 0, a0);
        a.0.lit[pl0 as usize] = lit::INT;
        let db = a.node(k::E_BLOCK, 0, 0, a0);
        let rs = a.node(k::STMT_SEMI, 0, 0, db);
        let er = a.node(k::E_RETURN, 0, 0, rs);
        let neg = a.node(k::E_UNARY, k::U_NEG, 0, er);
        let l1 = a.node(k::E_LIT, 0, 0, neg);
        a.0.lit[l1 as usize] = lit::INT;
        a.close(neg);
        a.close(er);
        a.close(rs);
        a.close(db);
        a.close(a0);
        // Arm 1: 1 => 10
        let a1 = a.node(k::ARM, 0, 0, m);
        let pl1 = a.node(k::PAT_LIT, 0, 0, a1);
        a.0.lit[pl1 as usize] = lit::INT;
        let l10 = a.node(k::E_LIT, 0, 0, a1);
        a.0.lit[l10 as usize] = lit::INT;
        a.close(a1);
        // Arm 2: n => n + 1
        let a2 = a.node(k::ARM, 0, 0, m);
        let pn = a.node(k::PAT_IDENT, 0, 0, a2);
        let add = a.node(k::E_BINARY, k::B_ADD, 0, a2);
        let un = a.node(k::E_PATH, 0, 0, add);
        a.0.res[un as usize] = res::make(res::LOCAL, pn);
        let l1b = a.node(k::E_LIT, 0, 0, add);
        a.0.lit[l1b as usize] = lit::INT;
        a.close(add);
        a.close(a2);
        a.close(m);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 1 (def 15): fn match_opt_bool(o: Opt<i32>, b: bool) -> i32 {
    //   let k = match o { None => 0, _ => 1 }; match b { true => k, false => 2 }
    // }
    let b1 = {
        let mut a = Ast::new(15);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let po = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        let p1 = a.node(k::PARAM, 0, 0, ps);
        let pb = a.node(k::PAT_IDENT, 0, 0, p1);
        a.close(p1);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let s1 = a.node(k::STMT_LET, k::F_LET_INIT, 0, blk);
        let pk = a.node(k::PAT_IDENT, 0, 0, s1);
        let m1 = a.node(k::E_MATCH, 0, 0, s1);
        let uo = a.node(k::E_PATH, 0, 0, m1);
        a.0.res[uo as usize] = res::make(res::LOCAL, po);
        let a0 = a.node(k::ARM, 0, 0, m1);
        let pn = a.node(k::PAT_IDENT, 0, 0, a0);
        a.0.res[pn as usize] = res::def(11); // None
        let l0 = a.node(k::E_LIT, 0, 0, a0);
        a.0.lit[l0 as usize] = lit::INT;
        a.close(a0);
        let a1 = a.node(k::ARM, 0, 0, m1);
        let _pw = a.node(k::PAT_WILD, 0, 0, a1);
        let l1 = a.node(k::E_LIT, 0, 0, a1);
        a.0.lit[l1 as usize] = lit::INT;
        a.close(a1);
        a.close(m1);
        a.close(s1);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let m2 = a.node(k::E_MATCH, 0, 0, st);
        let ub = a.node(k::E_PATH, 0, 0, m2);
        a.0.res[ub as usize] = res::make(res::LOCAL, pb);
        let b_a0 = a.node(k::ARM, 0, 0, m2);
        let pt = a.node(k::PAT_LIT, 0, 0, b_a0);
        a.0.lit[pt as usize] = lit::BOOL;
        let uk = a.node(k::E_PATH, 0, 0, b_a0);
        a.0.res[uk as usize] = res::make(res::LOCAL, pk);
        a.close(b_a0);
        let b_a1 = a.node(k::ARM, 0, 0, m2);
        let pf = a.node(k::PAT_LIT, 0, 0, b_a1);
        a.0.lit[pf as usize] = lit::BOOL;
        let l2 = a.node(k::E_LIT, 0, 0, b_a1);
        a.0.lit[l2 as usize] = lit::INT;
        a.close(b_a1);
        a.close(m2);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    let push_method = |a: &mut Ast, parent: u32, recv_local: u32, sym: u32, with_arg: bool| {
        let mc = a.node(k::E_METHOD, 0, 0, parent);
        let ur = a.node(k::E_PATH, 0, 0, mc);
        a.0.res[ur as usize] = res::make(res::LOCAL, recv_local);
        let _seg = a.node(k::PATH_SEG, 0, sym, mc);
        if with_arg {
            let l = a.node(k::E_LIT, 0, 0, mc);
            a.0.lit[l as usize] = lit::INT;
        }
        a.close(mc);
    };

    // Pos 2 (def 16): fn methods_by_val(mut p: Point) -> i32 { p.get_ref() + p.bump_mut(1) + p.get_val() }
    let b2 = {
        let mut a = Ast::new(16);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pp = a.node(k::PAT_IDENT, k::F_PAT_MUT, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let add2 = a.node(k::E_BINARY, k::B_ADD, 0, st);
        let add1 = a.node(k::E_BINARY, k::B_ADD, 0, add2);
        push_method(&mut a, add1, pp, sym_get_ref, false);
        push_method(&mut a, add1, pp, sym_bump_mut, true);
        a.close(add1);
        push_method(&mut a, add2, pp, sym_get_val, false);
        a.close(add2);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 3 (def 17): fn methods_on_ref(r: &Point) -> i32 { r.get_ref() + r.get_val() }
    let b3 = {
        let mut a = Ast::new(17);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pr = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let add = a.node(k::E_BINARY, k::B_ADD, 0, st);
        push_method(&mut a, add, pr, sym_get_ref, false);
        push_method(&mut a, add, pr, sym_get_val, false);
        a.close(add);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Pos 4 (def 18): fn methods_on_mut_ref(m: &mut Point) -> i32 { m.bump_mut(2) + m.get_ref() + m.get_val() }
    let b4 = {
        let mut a = Ast::new(18);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pm = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let add2 = a.node(k::E_BINARY, k::B_ADD, 0, st);
        let add1 = a.node(k::E_BINARY, k::B_ADD, 0, add2);
        push_method(&mut a, add1, pm, sym_bump_mut, true);
        push_method(&mut a, add1, pm, sym_get_ref, false);
        a.close(add1);
        push_method(&mut a, add2, pm, sym_get_val, false);
        a.close(add2);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Neg 0 (def 19): fn trait_clash_falls_back(p: Point) -> i32 { p.tr_clash() } (trait method in scope -> None)
    let neg0 = {
        let mut a = Ast::new(19);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let pp = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        push_method(&mut a, st, pp, sym_clash, false);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    // Neg 1 (def 20): fn guarded_match_falls_back(x: i32) -> i32 { match x { n if n > 0 => 1, _ => 0 } }
    let neg1 = {
        let mut a = Ast::new(20);
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let p0 = a.node(k::PARAM, 0, 0, ps);
        let px = a.node(k::PAT_IDENT, 0, 0, p0);
        a.close(p0);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        let st = a.node(k::STMT_EXPR, 0, 0, blk);
        let m = a.node(k::E_MATCH, 0, 0, st);
        let ux = a.node(k::E_PATH, 0, 0, m);
        a.0.res[ux as usize] = res::make(res::LOCAL, px);
        let a0 = a.node(k::ARM, k::F_HAS_GUARD, 0, m);
        let pn = a.node(k::PAT_IDENT, 0, 0, a0);
        let gt = a.node(k::E_BINARY, k::B_GT, 0, a0);
        let un = a.node(k::E_PATH, 0, 0, gt);
        a.0.res[un as usize] = res::make(res::LOCAL, pn);
        let l0 = a.node(k::E_LIT, 0, 0, gt);
        a.0.lit[l0 as usize] = lit::INT;
        a.close(gt);
        let l1 = a.node(k::E_LIT, 0, 0, a0);
        a.0.lit[l1 as usize] = lit::INT;
        a.close(a0);
        a.close(m);
        a.close(st);
        a.close(blk);
        a.close(root);
        a.finish()
    };

    let pos = vec![b0, b1, b2, b3, b4];
    let mut lang = Lang::new(&f);
    lang.deref = 12;
    lang.deref_target = 13;

    let mut twin_tcx = tcx.clone();
    let mut packed = Vec::with_capacity(pos.len());
    let mut refs = Vec::with_capacity(pos.len());
    for (i, b) in pos.iter().enumerate() {
        let p = co_check::pack_body(&f, &w, &mut twin_tcx, b).unwrap_or_else(|| panic!("wave4 pos {i} should pack"));
        packed.push(p);
        refs.push(b);
    }
    let twin_out = co_check::solve_twin(&mut twin_tcx, &refs, &packed);
    let mut gpu_tcx = twin_tcx.clone();
    let mut gpu = PunifyGpu::new().expect("PunifyGpu");
    let (gpu_out, ms) = co_check::solve_gpu_with(&mut gpu, &mut gpu_tcx, &refs, &packed).expect("GPU wave4 batch");
    println!("co_check Wave 4 GPU batch ({} bodies): {ms:.3} ms", pos.len());

    for i in 0..pos.len() {
        let tw = twin_out[i].as_ref().unwrap_or_else(|| panic!("wave4 pos {i} should succeed on twin"));
        let gp = gpu_out[i].as_ref().unwrap_or_else(|| panic!("wave4 pos {i} should succeed on GPU"));
        let s = Solver::new(&w, tcx.clone());
        let mut chk = Chk::new(&f, &w, s, &lang, vec![&pos[i]]);
        chk.run();
        let cpu_tb = chk.typed_with(false).remove(0);
        let (c_tb, c_e, c_p) = export_and_import(&tcx, &chk.s.tcx, &cpu_tb);
        let (t_tb, t_e, t_p) = export_and_import(&tcx, &twin_tcx, tw);
        let (g_tb, g_e, g_p) = export_and_import(&tcx, &gpu_tcx, gp);
        assert_typed_eq(&t_tb, &c_tb, &format!("wave4 twin vs cpu body {i}"));
        assert_typed_eq(&g_tb, &c_tb, &format!("wave4 gpu vs cpu body {i}"));
        assert_eq!((&t_e, &t_p), (&c_e, &c_p), "wave4 twin interner differs on body {i}");
        assert_eq!((&g_e, &g_p), (&c_e, &c_p), "wave4 gpu interner differs on body {i}");
    }

    let mut neg_tcx = tcx.clone();
    assert!(co_check::pack_body(&f, &w, &mut neg_tcx, &neg0).is_none(), "in-scope trait method must fall back");
    assert!(co_check::pack_body(&f, &w, &mut neg_tcx, &neg1).is_none(), "guarded match arm must fall back");
}
