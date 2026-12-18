//! GPU + CPU co-checker (`gpu2::co_check`): verifies `GPU == CPU twin == CPU checker (Chk)` on synthetic bodies
//! covering literals, locals, constants, non-generic calls, blocks, `let` bindings/annotations, tuples, refs,
//! parentheses, bool ops, returns, empty blocks, structs, fields, methods, `match`, control flow, arrays, generics,
//! and fallback cases, plus end-to-end dual-ended queue execution in `exec::run_typed` (bounded < 50 ms per command
//! buffer, tested at `CONCORDE_GPU_MAX_MS=100`).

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
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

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

fn def(kind: u32, parent: u32, name: u32) -> DefInfo {
    DefInfo { kind, parent, name, node: 0 }
}

fn empty_world(n_defs: usize) -> World {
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
    w
}

fn empty_facts(w: &World, syms: &[&str]) -> Facts {
    let n = w.defs.len();
    Facts {
        ctor: vec![2; n],
        has_self: vec![false; n],
        module_of: vec![0; n],
        krate: vec![0; n],
        gen_total: w.gen_total.clone(),
        parents: w.defs.iter().map(|d| d.parent).collect(),
        names: (0..n as u32).collect(),
        syms: syms.iter().map(|&s| s.into()).collect(),
        crate_features: vec![vec![]],
        crate_edition: vec![2024],
        ..Default::default()
    }
}

struct Ast(Body);

impl Ast {
    fn fn_body(def: u32, param_flags: &[u32], build: impl FnOnce(&mut Ast, u32, &[u32])) -> Body {
        let mut a = Ast(Body { def, ..Default::default() });
        let root = a.node(k::FN, 0, 0, NONE);
        let mut pats = Vec::with_capacity(param_flags.len());
        if !param_flags.is_empty() {
            let ps = a.node(k::PARAMS, 0, 0, root);
            for &fl in param_flags {
                let p = a.node(k::PARAM, 0, 0, ps);
                pats.push(a.node(k::PAT_IDENT, fl, 0, p));
                a.close(p);
            }
            a.close(ps);
        }
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        build(&mut a, blk, &pats);
        a.close(blk);
        a.close(root);
        a.0
    }

    fn fn_self_body(def: u32, build: impl FnOnce(&mut Ast, u32, u32)) -> Body {
        let mut a = Ast(Body { def, ..Default::default() });
        let root = a.node(k::FN, 0, 0, NONE);
        let ps = a.node(k::PARAMS, 0, 0, root);
        let sp = a.node(k::SELF_PARAM, 0, 0, ps);
        a.close(ps);
        let blk = a.node(k::E_BLOCK, 0, 0, root);
        build(&mut a, blk, sp);
        a.close(blk);
        a.close(root);
        a.0
    }

    fn node(&mut self, kind: u16, flags: u32, payload: u32, parent: u32) -> u32 {
        self.0.push(kind, flags, payload, parent, [0, 0])
    }

    fn close(&mut self, n: u32) {
        self.0.size[n as usize] = self.0.len() as u32 - n;
    }

    fn wrap<R>(&mut self, kind: u16, flags: u32, payload: u32, parent: u32, f: impl FnOnce(&mut Ast, u32) -> R) -> R {
        let n = self.node(kind, flags, payload, parent);
        let r = f(self, n);
        self.close(n);
        r
    }

    fn stmt_expr(&mut self, blk: u32, f: impl FnOnce(&mut Ast, u32)) {
        self.wrap(k::STMT_EXPR, 0, 0, blk, f);
    }

    fn stmt_semi(&mut self, blk: u32, f: impl FnOnce(&mut Ast, u32)) {
        self.wrap(k::STMT_SEMI, 0, 0, blk, f);
    }

    fn local(&mut self, parent: u32, pat: u32) -> u32 {
        let n = self.node(k::E_PATH, 0, 0, parent);
        self.0.res[n as usize] = res::make(res::LOCAL, pat);
        n
    }

    fn def_path(&mut self, parent: u32, d: u32) -> u32 {
        let n = self.node(k::E_PATH, 0, 0, parent);
        self.0.res[n as usize] = res::def(d);
        n
    }

    fn def_path_seg(&mut self, parent: u32, d: u32) {
        self.wrap(k::E_PATH, 0, 0, parent, |a, n| {
            a.0.res[n as usize] = res::def(d);
            a.node(k::PATH_SEG, 0, 0, n);
        });
    }

    fn lit(&mut self, parent: u32, kind: u8) -> u32 {
        let n = self.node(k::E_LIT, 0, 0, parent);
        self.0.lit[n as usize] = kind;
        n
    }

    fn lit_val(&mut self, parent: u32, kind: u8, val: u64) -> u32 {
        let n = self.lit(parent, kind);
        self.0.litval[n as usize] = val;
        n
    }

    fn lit_suf(&mut self, parent: u32, kind: u8, suf: u32) -> u32 {
        let n = self.lit(parent, kind);
        self.0.suffix[n as usize] = suf;
        n
    }

    fn prim_ty(&mut self, parent: u32, prim_idx: u32) {
        self.wrap(k::TY_PATH, 0, 0, parent, |a, tp| {
            a.0.res[tp as usize] = res::make(res::PRIM, prim_idx);
            a.node(k::PATH_SEG, 0, 0, tp);
        });
    }

    fn let_id(&mut self, blk: u32, pat_flags: u32, init: impl FnOnce(&mut Ast, u32)) -> u32 {
        self.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, s| {
            let p = a.node(k::PAT_IDENT, pat_flags, 0, s);
            init(a, s);
            p
        })
    }

    fn let_wild(&mut self, blk: u32, init: impl FnOnce(&mut Ast, u32)) {
        self.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, s| {
            a.node(k::PAT_WILD, 0, 0, s);
            init(a, s);
        });
    }

    fn field_local(&mut self, parent: u32, pat: u32, sym: u32) {
        self.wrap(k::E_FIELD, 0, sym, parent, |a, fx| {
            a.local(fx, pat);
        });
    }

    fn method(&mut self, parent: u32, recv: u32, sym: u32, with_arg: bool) {
        self.wrap(k::E_METHOD, 0, 0, parent, |a, mc| {
            a.local(mc, recv);
            a.node(k::PATH_SEG, 0, sym, mc);
            if with_arg {
                a.lit(mc, lit::INT);
            }
        });
    }
}

/// Synthetic world with 9 bodies (defs 2..=10): helper, add_bool, lit_let, tup_const, call_and_ret,
/// early_ret, empty_unit, mismatch_falls_back, ref_coerce_falls_back.
fn synthetic_world() -> (Facts, World, Tcx, Vec<Body>) {
    let mut tcx = base_tcx();
    let i32_ty = ty::INT0 + 2;
    let tup_ib = tcx.tuple(&[i32_ty, ty::BOOL]);
    let mut_ref_i32 = tcx.mk(tk::REF_MUT, i32_ty, 0);

    let mut w = empty_world(11);
    w.defs[0] = def(dk::MOD, NONE, 0);
    w.defs[1] = def(dk::CONST, 0, 1);
    w.ty_of[1] = i32_ty;
    for d in 2..11 {
        w.defs[d] = def(dk::FN, 0, d as u32);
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

    let f = empty_facts(&w, &[]);
    let bodies = vec![
        // 0 (def 2): fn helper(a: bool) -> i32 { 7 }
        Ast::fn_body(2, &[0], |a, blk, _| a.stmt_expr(blk, |a, st| { a.lit(st, lit::INT); })),
        // 1 (def 3): fn add_bool(a: bool, b: bool) -> bool { let x = a && b; (x || b) }
        Ast::fn_body(3, &[0, 0], |a, blk, p| {
            let x = a.let_id(blk, 0, |a, s| {
                a.wrap(k::E_BINARY, k::B_AND, 0, s, |a, e| { a.local(e, p[0]); a.local(e, p[1]); });
            });
            a.stmt_expr(blk, |a, st| a.wrap(k::E_PAREN, 0, 0, st, |a, par| {
                a.wrap(k::E_BINARY, k::B_OR, 0, par, |a, e| { a.local(e, x); a.local(e, p[1]); });
            }));
        }),
        // 2 (def 4): fn lit_let() -> i32 { let x = 42; let y: i32 = x; y }
        Ast::fn_body(4, &[], |a, blk, _| {
            let x = a.let_id(blk, 0, |a, s| { a.lit(s, lit::INT); });
            let y = a.wrap(k::STMT_LET, k::F_LET_INIT | k::F_HAS_TY, 0, blk, |a, s| {
                let p = a.node(k::PAT_IDENT, 0, 0, s);
                a.prim_ty(s, 2);
                a.local(s, x);
                p
            });
            a.stmt_expr(blk, |a, st| { a.local(st, y); });
        }),
        // 3 (def 5): fn tup_const() -> (i32, bool) { let t = (C_I32, true); t }
        Ast::fn_body(5, &[], |a, blk, _| {
            let t = a.let_id(blk, 0, |a, s| a.wrap(k::E_TUPLE, 0, 0, s, |a, tup| {
                a.def_path(tup, 1);
                a.lit(tup, lit::BOOL);
            }));
            a.stmt_expr(blk, |a, st| { a.local(st, t); });
        }),
        // 4 (def 6): fn call_and_ret(a: bool) -> i32 { let _ = &10; let r = helper(a); r }
        Ast::fn_body(6, &[0], |a, blk, p| {
            a.let_wild(blk, |a, s| a.wrap(k::E_REF, 0, 0, s, |a, rf| { a.lit(rf, lit::INT); }));
            let r = a.let_id(blk, 0, |a, s| a.wrap(k::E_CALL, 0, 0, s, |a, c| {
                a.def_path(c, 2);
                a.local(c, p[0]);
            }));
            a.stmt_expr(blk, |a, st| { a.local(st, r); });
        }),
        // 5 (def 7): fn early_ret(x: i32) -> i32 { return x; 0 }
        Ast::fn_body(7, &[0], |a, blk, p| {
            a.stmt_semi(blk, |a, s| a.wrap(k::E_RETURN, 0, 0, s, |a, r| { a.local(r, p[0]); }));
            a.stmt_expr(blk, |a, st| { a.lit(st, lit::INT); });
        }),
        // 6 (def 8): fn empty_unit() {}
        Ast::fn_body(8, &[], |_, _, _| {}),
        // 7 (def 9): fn mismatch_falls_back() -> bool { 5 }
        Ast::fn_body(9, &[], |a, blk, _| a.stmt_expr(blk, |a, st| { a.lit(st, lit::INT); })),
        // 8 (def 10): fn ref_coerce_falls_back(x: &mut i32) -> &mut i32 { x }
        Ast::fn_body(10, &[0], |a, blk, p| a.stmt_expr(blk, |a, st| { a.local(st, p[0]); })),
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

/// Packs `bodies`, runs twin + Metal GPU, and asserts every index in `pass` matches CPU `Chk` bit-for-bit
/// (both `TypedBody` and interner tables) while every index in `fail` falls back cleanly.
fn verify_batch(
    gpu: &mut PunifyGpu,
    f: &Facts,
    w: &World,
    base: &Tcx,
    lang: &Lang,
    bodies: &[Body],
    pass: &[usize],
    fail: &[usize],
    label: &str,
) {
    let mut twin_tcx = base.clone();
    let mut packed = Vec::with_capacity(bodies.len());
    let mut refs = Vec::with_capacity(bodies.len());
    for (i, b) in bodies.iter().enumerate() {
        packed.push(co_check::pack_body(f, w, &mut twin_tcx, b).unwrap_or_else(|| panic!("{label} body {i} should pack")));
        refs.push(b);
    }
    let twin_out = co_check::solve_twin(&mut twin_tcx, &refs, &packed);
    let mut gpu_tcx = twin_tcx.clone();
    let (gpu_out, ms) = co_check::solve_gpu_with(gpu, &mut gpu_tcx, &refs, &packed).expect("GPU co-check");
    println!("co_check {label} GPU batch ({} bodies): {ms:.3} ms", bodies.len());

    for &i in pass {
        let tw = twin_out[i].as_ref().unwrap_or_else(|| panic!("{label} body {i} should succeed on twin"));
        let gp = gpu_out[i].as_ref().unwrap_or_else(|| panic!("{label} body {i} should succeed on GPU"));
        let mut chk = Chk::new(f, w, Solver::new(w, base.clone()), lang, vec![&bodies[i]]);
        chk.run();
        let cpu_tb = chk.typed_with(false).remove(0);

        let (c_tb, c_e, c_p) = export_and_import(base, &chk.s.tcx, &cpu_tb);
        let (t_tb, t_e, t_p) = export_and_import(base, &twin_tcx, tw);
        let (g_tb, g_e, g_p) = export_and_import(base, &gpu_tcx, gp);

        assert_typed_eq(&t_tb, &c_tb, &format!("{label} twin vs cpu body {i}"));
        assert_typed_eq(&g_tb, &c_tb, &format!("{label} gpu vs cpu body {i}"));
        assert_eq!((&t_e, &t_p), (&c_e, &c_p), "{label} twin interner differs on body {i}");
        assert_eq!((&g_e, &g_p), (&c_e, &c_p), "{label} gpu interner differs on body {i}");
    }
    for &i in fail {
        assert!(twin_out[i].is_none() && gpu_out[i].is_none(), "{label} body {i} must fall back to CPU");
    }
}

#[test]
fn co_check_gpu_equals_twin_equals_cpu_checker() {
    let (f, w, base, bodies) = synthetic_world();
    let lang = Lang::new(&f);
    let mut gpu = PunifyGpu::new().expect("PunifyGpu");
    // Index 7 is mismatch (falls back); index 8 (`&mut i32 -> &mut i32`) succeeds with exact reborrow Adj.
    verify_batch(&mut gpu, &f, &w, &base, &lang, &bodies, &[0, 1, 2, 3, 4, 5, 6, 8], &[7], "base");
}

#[test]
fn typed_run_dual_ended_co_processing_matches_cpu_only() {
    let (f, w, base, unit_bodies) = synthetic_world();
    // Replicate to 36 bodies across 9 chunks (4 bodies/chunk) so `use_gpu` (`n_chunks >= 4`) engages.
    let mut bodies = Vec::new();
    for _ in 0..4 {
        bodies.extend(unit_bodies.iter().cloned());
    }

    let mut tcx_cpu = base.clone();
    let cpu = exec::run_typed(&f, &w, &mut tcx_cpu, bodies.clone(), 1, 100_000, 1000);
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
                    counts[c].fetch_add(1, Ordering::Relaxed);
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
                    counts[c].fetch_add(1, Ordering::Relaxed);
                }
            }
        });
    });

    for (c, cnt) in counts.iter().enumerate() {
        assert_eq!(cnt.load(Ordering::Relaxed), 1, "chunk {c} not claimed exactly once");
    }
}

/// Wave 3 world exercising structs, fields (direct + `&self` deref), tuple/ref patterns, binary/unary/shift/cast ops,
/// `if`/`else` + diverging early-return arms (`Adj::NeverToAny`), `while`/`loop`/`break`/`continue`/`=`/`+=`,
/// arrays/repeats, generic calls + turbofish + tuple-struct/variant ctors, plus negative fallback cases.
fn wave3_world() -> (Facts, World, Tcx, Vec<Body>, Vec<Body>) {
    let mut tcx = base_tcx();
    let (i32_ty, u8_ty, u32_ty, u64_ty) = (ty::INT0 + 2, ty::UINT0, ty::UINT0 + 2, ty::UINT0 + 3);
    let ref_i32 = tcx.mk(tk::REF, i32_ty, 0);
    let mut_ref_i32 = tcx.mk(tk::REF_MUT, i32_ty, 0);
    let tup_iu = tcx.tuple(&[i32_ty, u32_ty]);
    let c4 = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 4, 0]);
    let arr_u8_4 = tcx.mk(tk::ARRAY, u8_ty, c4);
    let param_t = tcx.mk(tk::PARAM, 0, 100);
    let point_ty = tcx.adt(2, &[]);
    let ref_point = tcx.mk(tk::REF, point_ty, 0);
    let secret_ty = tcx.adt(5, &[]);
    let opt_i32 = tcx.adt(9, &[i32_ty]);

    let (sym_u8, sym_usize, sym_x, sym_y, sym_priv) = (0u32, 1, 2, 3, 4);
    let mut w = empty_world(34);
    w.defs[0] = def(dk::MOD, NONE, 0);
    w.defs[1] = def(dk::MOD, 0, 1);
    w.defs[2] = def(dk::STRUCT, 0, 2);
    w.defs[3] = def(dk::FIELD, 2, sym_x);
    w.defs[4] = def(dk::FIELD, 2, sym_y);
    w.ty_of[3] = i32_ty;
    w.ty_of[4] = i32_ty;
    w.defs[5] = def(dk::STRUCT, 1, 5);
    w.defs[6] = def(dk::FIELD, 5, sym_priv);
    w.ty_of[6] = i32_ty;
    w.defs[7] = def(dk::STRUCT, 0, 7);
    (w.gen_total[7], w.gen_own[7]) = (1, 1);
    w.defs[8] = def(dk::FIELD, 7, 8);
    w.ty_of[8] = param_t;
    w.defs[9] = def(dk::ENUM, 0, 9);
    (w.gen_total[9], w.gen_own[9]) = (1, 1);
    w.defs[10] = def(dk::VARIANT, 9, 10);
    w.defs[11] = def(dk::VARIANT, 9, 11);
    w.defs[12] = def(dk::FIELD, 11, 12);
    w.ty_of[12] = param_t;
    w.defs[13] = def(dk::FN, 0, 13);
    (w.gen_total[13], w.gen_own[13]) = (1, 1);
    w.ty_of[13] = fn_sig(&mut tcx, &[param_t], param_t);
    w.defs[14] = def(dk::TRAIT, 0, 14);
    w.defs[15] = def(dk::FN, 0, 15);
    (w.gen_total[15], w.gen_own[15]) = (1, 1);
    w.ty_of[15] = fn_sig(&mut tcx, &[param_t], param_t);
    let p_args = tcx.intern_list(&[param_t]);
    w.preds.push(Pred { kind: ppk::TRAIT, tags: ppk::TAG_PRED, neg: false, a: p_args, b: 14 });
    w.pred_count[15] = 1;
    w.defs[16] = def(dk::IMPL, 0, 16);
    w.ty_of[16] = point_ty;
    for d in 17..32 {
        w.defs[d] = def(dk::FN, 0, d as u32);
    }
    w.defs[18] = def(dk::ASSOC_FN, 16, 18);
    w.defs[32] = def(dk::TRAIT, 0, 32);
    w.defs[33] = def(dk::ASSOC_TY, 32, 33);

    // Positive (17..26) & negative fallback (26..32) signatures.
    let sigs: &[(usize, &[u32], u32)] = &[
        (17, &[ref_point], i32_ty),
        (18, &[ref_point], ref_i32),
        (19, &[tup_iu], i32_ty),
        (20, &[u32_ty, u8_ty, ref_i32], u64_ty),
        (21, &[ty::BOOL, i32_ty], i32_ty),
        (22, &[i32_ty], i32_ty),
        (23, &[], arr_u8_4),
        (24, &[i32_ty], opt_i32),
        (25, &[], i32_ty),
        (26, &[i32_ty, ty::BOOL], i32_ty),
        (27, &[u32_ty], u32_ty),
        (28, &[secret_ty], i32_ty),
        (29, &[i32_ty], i32_ty),
        (30, &[], i32_ty),
        (31, &[mut_ref_i32], ref_i32),
    ];
    for &(d, params, ret) in sigs {
        w.ty_of[d] = fn_sig(&mut tcx, params, ret);
    }
    tcx.freeze();

    let mut f = empty_facts(&w, &["u8", "usize", "x", "y", "priv_f"]);
    (f.ctor[7], f.ctor[10], f.ctor[11]) = (1, 0, 1);
    f.fields.insert(2, vec![3, 4]);
    f.fields.insert(5, vec![6]);
    f.fields.insert(7, vec![8]);
    f.fields.insert(11, vec![12]);
    f.field_vis.insert(6, 1); // Secret::priv_f restricted to submod 1

    let pos = vec![
        // Pos 0 (def 17): fn struct_and_field(p: &Point) -> i32 { let q = Point { x: p.x, y: p.y }; q.x + q.y }
        Ast::fn_body(17, &[0], |a, blk, p| {
            let q = a.let_id(blk, 0, |a, s| a.wrap(k::E_STRUCT, 0, 0, s, |a, es| {
                a.def_path(es, 2);
                a.wrap(k::E_FIELD_INIT, 0, sym_x, es, |a, fi| a.field_local(fi, p[0], sym_x));
                a.wrap(k::E_FIELD_INIT, 0, sym_y, es, |a, fi| a.field_local(fi, p[0], sym_y));
            }));
            a.stmt_expr(blk, |a, st| a.wrap(k::E_BINARY, k::B_ADD, 0, st, |a, add| {
                a.field_local(add, q, sym_x);
                a.field_local(add, q, sym_y);
            }));
        }),
        // Pos 1 (def 18): fn get_x(&self) -> &i32 { &self.x }
        Ast::fn_self_body(18, |a, blk, sp| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_REF, 0, 0, st, |a, rf| a.field_local(rf, sp, sym_x)));
        }),
        // Pos 2 (def 19): fn tuple_pat_and_field(t: (i32, u32)) -> i32 { let (a, _) = t; let &r = &a; r + t.0 }
        Ast::fn_body(19, &[0], |a, blk, p| {
            let pa = a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, s| {
                let pa = a.wrap(k::PAT_TUPLE, 0, 0, s, |a, pt| {
                    let pa = a.node(k::PAT_IDENT, 0, 0, pt);
                    a.node(k::PAT_WILD, 0, 0, pt);
                    pa
                });
                a.local(s, p[0]);
                pa
            });
            let pr = a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, s| {
                let pr = a.wrap(k::PAT_REF, 0, 0, s, |a, r| a.node(k::PAT_IDENT, 0, 0, r));
                a.wrap(k::E_REF, 0, 0, s, |a, rf| { a.local(rf, pa); });
                pr
            });
            a.stmt_expr(blk, |a, st| a.wrap(k::E_BINARY, k::B_ADD, 0, st, |a, add| {
                a.local(add, pr);
                a.wrap(k::E_TUPLE_FIELD, 0, 0, add, |a, tf0| {
                    a.0.litval[tf0 as usize] = 0;
                    a.local(tf0, p[0]);
                });
            }));
        }),
        // Pos 3 (def 20): let s = (a << b) & 255; let n = -(*p); let f = !b; ((s as i32) + n + (f as i32)) as u64
        Ast::fn_body(20, &[0, 0, 0], |a, blk, p| {
            let s = a.let_id(blk, 0, |a, st| a.wrap(k::E_BINARY, k::B_BITAND, 0, st, |a, ba| {
                a.wrap(k::E_BINARY, k::B_SHL, 0, ba, |a, shl| { a.local(shl, p[0]); a.local(shl, p[1]); });
                a.lit(ba, lit::INT);
            }));
            let n = a.let_id(blk, 0, |a, st| a.wrap(k::E_UNARY, k::U_NEG, 0, st, |a, neg| {
                a.wrap(k::E_UNARY, k::U_DEREF, 0, neg, |a, der| { a.local(der, p[2]); });
            }));
            let fv = a.let_id(blk, 0, |a, st| a.wrap(k::E_UNARY, k::U_NOT, 0, st, |a, not| {
                a.local(not, p[1]);
            }));
            a.stmt_expr(blk, |a, st| a.wrap(k::E_CAST, 0, 0, st, |a, co| {
                a.wrap(k::E_BINARY, k::B_ADD, 0, co, |a, add2| {
                    a.wrap(k::E_BINARY, k::B_ADD, 0, add2, |a, add1| {
                        a.wrap(k::E_CAST, 0, 0, add1, |a, cs| { a.local(cs, s); a.prim_ty(cs, 2); });
                        a.local(add1, n);
                    });
                    a.wrap(k::E_CAST, 0, 0, add2, |a, cf| { a.local(cf, fv); a.prim_ty(cf, 2); });
                });
                a.prim_ty(co, 9); // u64
            }));
        }),
        // Pos 4 (def 21): if c { return 1; } if x > 0 { x } else { 0 }
        Ast::fn_body(21, &[0, 0], |a, blk, p| {
            a.stmt_expr(blk, |a, s1| a.wrap(k::E_IF, 0, 0, s1, |a, if1| {
                a.local(if1, p[0]);
                a.wrap(k::E_BLOCK, 0, 0, if1, |a, tb| {
                    a.stmt_semi(tb, |a, rs| a.wrap(k::E_RETURN, 0, 0, rs, |a, er| { a.lit(er, lit::INT); }));
                });
            }));
            a.stmt_expr(blk, |a, st| a.wrap(k::E_IF, k::F_HAS_ELSE, 0, st, |a, if2| {
                a.wrap(k::E_BINARY, k::B_GT, 0, if2, |a, gt| { a.local(gt, p[1]); a.lit(gt, lit::INT); });
                a.wrap(k::E_BLOCK, 0, 0, if2, |a, tb| a.stmt_expr(tb, |a, ts| { a.local(ts, p[1]); }));
                a.wrap(k::E_BLOCK, 0, 0, if2, |a, eb| a.stmt_expr(eb, |a, es| { a.lit(es, lit::INT); }));
            }));
        }),
        // Pos 5 (def 22): let mut i = 0; let mut s = 0; while i < n { i += 1; if i == 3 { continue; } s = s + i; } loop { break; } s
        Ast::fn_body(22, &[0], |a, blk, p| {
            let pi = a.let_id(blk, k::F_PAT_MUT, |a, s| { a.lit(s, lit::INT); });
            let ps = a.let_id(blk, k::F_PAT_MUT, |a, s| { a.lit(s, lit::INT); });
            a.stmt_expr(blk, |a, sw| a.wrap(k::E_WHILE, 0, 0, sw, |a, wh| {
                a.wrap(k::E_BINARY, k::B_LT, 0, wh, |a, lt| { a.local(lt, pi); a.local(lt, p[0]); });
                a.wrap(k::E_BLOCK, 0, 0, wh, |a, wb| {
                    a.stmt_semi(wb, |a, ws| a.wrap(k::E_ASSIGN_OP, k::B_ADD, 0, ws, |a, op| {
                        a.local(op, pi);
                        a.lit(op, lit::INT);
                    }));
                    a.stmt_expr(wb, |a, ws| a.wrap(k::E_IF, 0, 0, ws, |a, wif| {
                        a.wrap(k::E_BINARY, k::B_EQ, 0, wif, |a, eq| { a.local(eq, pi); a.lit(eq, lit::INT); });
                        a.wrap(k::E_BLOCK, 0, 0, wif, |a, cb| {
                            a.stmt_semi(cb, |a, cs| { a.node(k::E_CONTINUE, 0, 0, cs); });
                        });
                    }));
                    a.stmt_semi(wb, |a, ws| a.wrap(k::E_ASSIGN, 0, 0, ws, |a, asg| {
                        a.local(asg, ps);
                        a.wrap(k::E_BINARY, k::B_ADD, 0, asg, |a, add| { a.local(add, ps); a.local(add, pi); });
                    }));
                });
            }));
            a.stmt_expr(blk, |a, sl| a.wrap(k::E_LOOP, 0, 0, sl, |a, lp| {
                a.wrap(k::E_BLOCK, 0, 0, lp, |a, lb| {
                    a.stmt_semi(lb, |a, bs| { a.node(k::E_BREAK, 0, 0, bs); });
                });
            }));
            a.stmt_expr(blk, |a, st| { a.local(st, ps); });
        }),
        // Pos 6 (def 23): let a: [u8; 4] = [0; 4]; let _ = [1u8, 2, 3]; let _: *const u8 = 0usize as *const u8; a
        Ast::fn_body(23, &[], |a, blk, _| {
            let pa = a.wrap(k::STMT_LET, k::F_LET_INIT | k::F_HAS_TY, 0, blk, |a, s| {
                let pa = a.node(k::PAT_IDENT, 0, 0, s);
                a.wrap(k::TY_ARRAY, 0, 0, s, |a, ta| {
                    a.prim_ty(ta, 6); // u8
                    a.wrap(k::ARRAY_LEN, 0, 0, ta, |a, al| { a.lit_val(al, lit::INT, 4); });
                });
                a.wrap(k::E_REPEAT, 0, 0, s, |a, rep| {
                    a.lit(rep, lit::INT);
                    a.lit_val(rep, lit::INT, 4);
                });
                pa
            });
            a.let_wild(blk, |a, s| a.wrap(k::E_ARRAY, 0, 0, s, |a, ea| {
                a.lit_suf(ea, lit::INT, sym_u8);
                a.lit(ea, lit::INT);
                a.lit(ea, lit::INT);
            }));
            a.wrap(k::STMT_LET, k::F_LET_INIT | k::F_HAS_TY, 0, blk, |a, s| {
                a.node(k::PAT_WILD, 0, 0, s);
                a.wrap(k::TY_PTR, 0, 0, s, |a, tp| a.prim_ty(tp, 6));
                a.wrap(k::E_CAST, 0, 0, s, |a, c| {
                    a.lit_suf(c, lit::INT, sym_usize);
                    a.wrap(k::TY_PTR, 0, 0, c, |a, tp| a.prim_ty(tp, 6));
                });
            });
            a.stmt_expr(blk, |a, st| { a.local(st, pa); });
        }),
        // Pos 7 (def 24): let _ = Wrap(x); let y = id::<i32>(x); if y == 0 { None } else { Some(y) }
        Ast::fn_body(24, &[0], |a, blk, p| {
            a.let_wild(blk, |a, s| a.wrap(k::E_CALL, 0, 0, s, |a, c| {
                a.def_path_seg(c, 7);
                a.local(c, p[0]);
            }));
            let y = a.let_id(blk, 0, |a, s| a.wrap(k::E_CALL, 0, 0, s, |a, c| {
                a.wrap(k::E_PATH, 0, 0, c, |a, pid| {
                    a.0.res[pid as usize] = res::def(13);
                    a.wrap(k::PATH_SEG, k::F_ANGLE, 0, pid, |a, seg| a.prim_ty(seg, 2));
                });
                a.local(c, p[0]);
            }));
            a.stmt_expr(blk, |a, st| a.wrap(k::E_IF, k::F_HAS_ELSE, 0, st, |a, eif| {
                a.wrap(k::E_BINARY, k::B_EQ, 0, eif, |a, eq| { a.local(eq, y); a.lit(eq, lit::INT); });
                a.wrap(k::E_BLOCK, 0, 0, eif, |a, tb| a.stmt_expr(tb, |a, ts| a.def_path_seg(ts, 10)));
                a.wrap(k::E_BLOCK, 0, 0, eif, |a, eb| a.stmt_expr(eb, |a, es| a.wrap(k::E_CALL, 0, 0, es, |a, c| {
                    a.def_path_seg(c, 11);
                    a.local(c, y);
                })));
            }));
        }),
        // Pos 8 (def 25): fn ret_only_diverging_root() -> i32 { return 7; }
        Ast::fn_body(25, &[], |a, blk, _| {
            a.stmt_semi(blk, |a, s| a.wrap(k::E_RETURN, 0, 0, s, |a, er| { a.lit(er, lit::INT); }));
        }),
    ];

    let neg = vec![
        // Neg 0 (def 26): fn bad_binop(a: i32, b: bool) -> i32 { a + b }
        Ast::fn_body(26, &[0, 0], |a, blk, p| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_BINARY, k::B_ADD, 0, st, |a, add| {
                a.local(add, p[0]);
                a.local(add, p[1]);
            }));
        }),
        // Neg 1 (def 27): fn bad_neg(a: u32) -> u32 { -a }
        Ast::fn_body(27, &[0], |a, blk, p| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_UNARY, k::U_NEG, 0, st, |a, neg| { a.local(neg, p[0]); }));
        }),
        // Neg 2 (def 28): fn priv_field(s: Secret) -> i32 { s.priv_f }
        Ast::fn_body(28, &[0], |a, blk, p| a.stmt_expr(blk, |a, st| a.field_local(st, p[0], sym_priv))),
        // Neg 3 (def 29): fn bounded_call(x: i32) -> i32 { bounded(x) }
        Ast::fn_body(29, &[0], |a, blk, p| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_CALL, 0, 0, st, |a, c| {
                a.def_path(c, 15);
                a.local(c, p[0]);
            }));
        }),
        // Neg 4 (def 30): fn val_break_loop() -> i32 { loop { break 1; } }
        Ast::fn_body(30, &[], |a, blk, _| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_LOOP, 0, 0, st, |a, lp| {
                a.wrap(k::E_BLOCK, 0, 0, lp, |a, lb| {
                    a.stmt_semi(lb, |a, bs| a.wrap(k::E_BREAK, 0, 0, bs, |a, eb| { a.lit(eb, lit::INT); }));
                });
            }));
        }),
        // Neg 5 (def 31): fn mut_to_shared_ref(x: &mut i32) -> &i32 { x }
        Ast::fn_body(31, &[0], |a, blk, p| a.stmt_expr(blk, |a, st| { a.local(st, p[0]); })),
    ];
    (f, w, tcx, pos, neg)
}

#[test]
fn co_check_wave3_constructs_and_fallbacks() {
    let (f, w, base, pos, neg) = wave3_world();
    let mut lang = Lang::new(&f);
    (lang.deref, lang.deref_target) = (32, 33);
    let mut gpu = PunifyGpu::new().expect("PunifyGpu");

    let pass: Vec<usize> = (0..pos.len()).collect();
    verify_batch(&mut gpu, &f, &w, &base, &lang, &pos, &pass, &[], "wave3");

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
    let point_ty = tcx.adt(1, &[]);
    let ref_point = tcx.mk(tk::REF, point_ty, 0);
    let mut_ref_point = tcx.mk(tk::REF_MUT, point_ty, 0);
    let opt_i32 = tcx.adt(10, &[i32_ty]);
    let simp_point = concorde_ty::solve_cpu::simp_of(&tcx, point_ty);
    let (sym_get_val, sym_get_ref, sym_bump_mut, sym_clash) = (0u32, 1, 2, 3);

    let mut w = empty_world(21);
    w.defs[0] = def(dk::MOD, NONE, 0);
    w.defs[1] = def(dk::STRUCT, 0, 1);
    w.defs[2] = def(dk::FIELD, 1, 2);
    w.ty_of[2] = i32_ty;
    w.defs[3] = def(dk::IMPL, 0, 3);
    w.ty_of[3] = point_ty;
    for (d, sym, sig) in [
        (4, sym_get_val, fn_sig(&mut tcx, &[point_ty], i32_ty)),
        (5, sym_get_ref, fn_sig(&mut tcx, &[ref_point], i32_ty)),
        (6, sym_bump_mut, fn_sig(&mut tcx, &[mut_ref_point, i32_ty], i32_ty)),
        (7, sym_clash, fn_sig(&mut tcx, &[ref_point], i32_ty)),
    ] {
        w.defs[d] = def(dk::ASSOC_FN, 3, sym);
        w.ty_of[d] = sig;
    }
    w.defs[8] = def(dk::TRAIT, 0, 8);
    (w.gen_total[8], w.gen_own[8]) = (1, 1);
    w.defs[9] = def(dk::ASSOC_FN, 8, sym_clash);
    w.gen_total[9] = 1;
    let ref_param = tcx.mk(tk::REF, param_t, 0);
    w.ty_of[9] = fn_sig(&mut tcx, &[ref_param], i32_ty);
    w.defs[10] = def(dk::ENUM, 0, 10);
    (w.gen_total[10], w.gen_own[10]) = (1, 1);
    w.defs[11] = def(dk::VARIANT, 10, 11);
    w.defs[12] = def(dk::TRAIT, 0, 12);
    w.defs[13] = def(dk::ASSOC_TY, 12, 13);
    for (d, params) in [
        (14, &[i32_ty][..]),
        (15, &[opt_i32, ty::BOOL][..]),
        (16, &[point_ty][..]),
        (17, &[ref_point][..]),
        (18, &[mut_ref_point][..]),
        (19, &[point_ty][..]),
        (20, &[i32_ty][..]),
    ] {
        w.defs[d] = def(dk::FN, 0, d as u32);
        w.ty_of[d] = fn_sig(&mut tcx, params, i32_ty);
    }
    tcx.freeze();

    let mut f = empty_facts(&w, &["get_val", "get_ref", "bump_mut", "tr_clash"]);
    f.ctor[11] = 0;
    f.fields.insert(1, vec![2]);
    for d in [4, 5, 6, 7, 9] {
        f.has_self[d] = true;
    }
    for (sym, md) in [(sym_get_val, 4), (sym_get_ref, 5), (sym_bump_mut, 6), (sym_clash, 7)] {
        f.inherent_methods.insert((simp_point, sym), vec![(3, md)]);
    }
    f.methods_by_name.insert(sym_clash, vec![(8, 9)]);
    f.scope_traits.insert(0, vec![8]);

    let pos = vec![
        // Pos 0 (def 14): match x { 0 => { return -1; }, 1 => 10, n => n + 1 }
        Ast::fn_body(14, &[0], |a, blk, p| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_MATCH, 0, 0, st, |a, m| {
                a.local(m, p[0]);
                a.wrap(k::ARM, 0, 0, m, |a, arm| {
                    let pl = a.node(k::PAT_LIT, 0, 0, arm);
                    a.0.lit[pl as usize] = lit::INT;
                    a.wrap(k::E_BLOCK, 0, 0, arm, |a, db| a.stmt_semi(db, |a, rs| {
                        a.wrap(k::E_RETURN, 0, 0, rs, |a, er| {
                            a.wrap(k::E_UNARY, k::U_NEG, 0, er, |a, neg| { a.lit(neg, lit::INT); });
                        });
                    }));
                });
                a.wrap(k::ARM, 0, 0, m, |a, arm| {
                    let pl = a.node(k::PAT_LIT, 0, 0, arm);
                    a.0.lit[pl as usize] = lit::INT;
                    a.lit(arm, lit::INT);
                });
                a.wrap(k::ARM, 0, 0, m, |a, arm| {
                    let pn = a.node(k::PAT_IDENT, 0, 0, arm);
                    a.wrap(k::E_BINARY, k::B_ADD, 0, arm, |a, add| { a.local(add, pn); a.lit(add, lit::INT); });
                });
            }));
        }),
        // Pos 1 (def 15): let k = match o { None => 0, _ => 1 }; match b { true => k, false => 2 }
        Ast::fn_body(15, &[0, 0], |a, blk, p| {
            let pk = a.let_id(blk, 0, |a, s| a.wrap(k::E_MATCH, 0, 0, s, |a, m| {
                a.local(m, p[0]);
                a.wrap(k::ARM, 0, 0, m, |a, arm| {
                    let pn = a.node(k::PAT_IDENT, 0, 0, arm);
                    a.0.res[pn as usize] = res::def(11);
                    a.lit(arm, lit::INT);
                });
                a.wrap(k::ARM, 0, 0, m, |a, arm| { a.node(k::PAT_WILD, 0, 0, arm); a.lit(arm, lit::INT); });
            }));
            a.stmt_expr(blk, |a, st| a.wrap(k::E_MATCH, 0, 0, st, |a, m| {
                a.local(m, p[1]);
                a.wrap(k::ARM, 0, 0, m, |a, arm| {
                    let pt = a.node(k::PAT_LIT, 0, 0, arm);
                    a.0.lit[pt as usize] = lit::BOOL;
                    a.local(arm, pk);
                });
                a.wrap(k::ARM, 0, 0, m, |a, arm| {
                    let pf = a.node(k::PAT_LIT, 0, 0, arm);
                    a.0.lit[pf as usize] = lit::BOOL;
                    a.lit(arm, lit::INT);
                });
            }));
        }),
        // Pos 2 (def 16): fn methods_by_val(mut p: Point) -> i32 { p.get_ref() + p.bump_mut(1) + p.get_val() }
        Ast::fn_body(16, &[k::F_PAT_MUT], |a, blk, p| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_BINARY, k::B_ADD, 0, st, |a, add2| {
                a.wrap(k::E_BINARY, k::B_ADD, 0, add2, |a, add1| {
                    a.method(add1, p[0], sym_get_ref, false);
                    a.method(add1, p[0], sym_bump_mut, true);
                });
                a.method(add2, p[0], sym_get_val, false);
            }));
        }),
        // Pos 3 (def 17): fn methods_on_ref(r: &Point) -> i32 { r.get_ref() + r.get_val() }
        Ast::fn_body(17, &[0], |a, blk, p| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_BINARY, k::B_ADD, 0, st, |a, add| {
                a.method(add, p[0], sym_get_ref, false);
                a.method(add, p[0], sym_get_val, false);
            }));
        }),
        // Pos 4 (def 18): fn methods_on_mut_ref(m: &mut Point) -> i32 { m.bump_mut(2) + m.get_ref() + m.get_val() }
        Ast::fn_body(18, &[0], |a, blk, p| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_BINARY, k::B_ADD, 0, st, |a, add2| {
                a.wrap(k::E_BINARY, k::B_ADD, 0, add2, |a, add1| {
                    a.method(add1, p[0], sym_bump_mut, true);
                    a.method(add1, p[0], sym_get_ref, false);
                });
                a.method(add2, p[0], sym_get_val, false);
            }));
        }),
    ];

    // Neg 0 (def 19): trait_clash_falls_back; Neg 1 (def 20): guarded_match_falls_back.
    let neg0 = Ast::fn_body(19, &[0], |a, blk, p| a.stmt_expr(blk, |a, st| a.method(st, p[0], sym_clash, false)));
    let neg1 = Ast::fn_body(20, &[0], |a, blk, p| {
        a.stmt_expr(blk, |a, st| a.wrap(k::E_MATCH, 0, 0, st, |a, m| {
            a.local(m, p[0]);
            a.wrap(k::ARM, k::F_HAS_GUARD, 0, m, |a, arm| {
                let pn = a.node(k::PAT_IDENT, 0, 0, arm);
                a.wrap(k::E_BINARY, k::B_GT, 0, arm, |a, gt| { a.local(gt, pn); a.lit(gt, lit::INT); });
                a.lit(arm, lit::INT);
            });
        }));
    });

    let mut lang = Lang::new(&f);
    (lang.deref, lang.deref_target) = (12, 13);
    let mut gpu = PunifyGpu::new().expect("PunifyGpu");
    let pass: Vec<usize> = (0..pos.len()).collect();
    verify_batch(&mut gpu, &f, &w, &tcx, &lang, &pos, &pass, &[], "wave4");

    let mut neg_tcx = tcx.clone();
    assert!(co_check::pack_body(&f, &w, &mut neg_tcx, &neg0).is_none(), "in-scope trait method must fall back");
    assert!(co_check::pack_body(&f, &w, &mut neg_tcx, &neg1).is_none(), "guarded match arm must fall back");
}

#[test]
fn co_check_wave46_adt_patterns_if_let_and_inherent_calls() {
    let mut tcx = base_tcx();
    let i32_ty = ty::INT0 + 2;
    let param_t = tcx.mk(tk::PARAM, 0, 100);
    let point_ty = tcx.adt(1, &[]);
    let opt_i32 = tcx.adt(4, &[i32_ty]);
    let simp_point = concorde_ty::solve_cpu::simp_of(&tcx, point_ty);
    let (sym_x, sym_y, sym_origin) = (0u32, 1, 2);

    // Defs: 0=mod, 1=struct Point { x: i32, y: i32 } (2=x, 3=y),
    // 4=enum Opt<T> (5=None, 6=Some(T), 7=field0: T),
    // 8=impl Point (9=fn origin() -> Point),
    // 10..14=test fns, 14=Deref, 15=Deref::Target.
    let mut w = empty_world(16);
    w.defs[0] = def(dk::MOD, NONE, 0);
    w.defs[1] = def(dk::STRUCT, 0, 10);
    w.defs[2] = def(dk::FIELD, 1, sym_x);
    w.defs[3] = def(dk::FIELD, 1, sym_y);
    (w.ty_of[2], w.ty_of[3]) = (i32_ty, i32_ty);
    w.defs[4] = def(dk::ENUM, 0, 11);
    (w.gen_total[4], w.gen_own[4]) = (1, 1);
    w.defs[5] = def(dk::VARIANT, 4, 12);
    w.defs[6] = def(dk::VARIANT, 4, 13);
    w.defs[7] = def(dk::FIELD, 6, 14);
    w.ty_of[7] = param_t;
    w.defs[8] = def(dk::IMPL, 0, 15);
    w.ty_of[8] = point_ty;
    w.defs[9] = def(dk::ASSOC_FN, 8, sym_origin);
    w.ty_of[9] = fn_sig(&mut tcx, &[], point_ty);
    w.impls.push(concorde_ty::solve_cpu::world::ImplRec {
        def: 8,
        trait_def: NONE,
        self_ty: point_ty,
        flags: 0,
        simp: simp_point,
        tref: 0,
        node: 0,
        reservation: false,
    });
    w.assoc.insert((8, concorde_ty::solve_cpu::world::NS_VALUE | sym_origin), 9);
    for (d, ps, ret) in [
        (10, &[opt_i32][..], i32_ty),
        (11, &[point_ty][..], i32_ty),
        (12, &[opt_i32][..], i32_ty),
        (13, &[][..], i32_ty),
    ] {
        w.defs[d] = def(dk::FN, 0, 20 + d as u32);
        w.ty_of[d] = fn_sig(&mut tcx, ps, ret);
    }
    w.defs[14] = def(dk::TRAIT, 0, 40);
    w.defs[15] = def(dk::ASSOC_TY, 14, 41);
    tcx.freeze();

    let mut f = empty_facts(&w, &["x", "y", "origin"]);
    (f.ctor[5], f.ctor[6]) = (0, 1);
    f.fields.insert(1, vec![2, 3]);
    f.fields.insert(6, vec![7]);
    f.inherent.insert(simp_point, vec![0]);

    let pos = vec![
        // 0 (def 10): fn match_some(o: Opt<i32>) -> i32 { match o { Some(v) => v, None => 0 } }
        Ast::fn_body(10, &[0], |a, blk, p| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_MATCH, 0, 0, st, |a, m| {
                a.local(m, p[0]);
                a.wrap(k::ARM, 0, 0, m, |a, arm| {
                    let v = a.wrap(k::PAT_TUPLE_STRUCT, 0, 0, arm, |a, pts| {
                        let pn = a.node(k::PAT_PATH, 0, 0, pts);
                        a.0.res[pn as usize] = res::make(res::DEF, 6);
                        a.node(k::PAT_IDENT, 0, 0, pts)
                    });
                    a.local(arm, v);
                });
                a.wrap(k::ARM, 0, 0, m, |a, arm| {
                    let pn = a.node(k::PAT_PATH, 0, 0, arm);
                    a.0.res[pn as usize] = res::make(res::DEF, 5);
                    a.lit(arm, lit::INT);
                });
            }));
        }),
        // 1 (def 11): fn pat_struct(p: Point) -> i32 { let Point { x, y: b } = p; x + b }
        Ast::fn_body(11, &[0], |a, blk, p| {
            let (x_n, b_n) = a.wrap(k::STMT_LET, k::F_LET_INIT, 0, blk, |a, st| {
                let (x_n, b_n) = a.wrap(k::PAT_STRUCT, 0, 0, st, |a, ps| {
                    let pn = a.node(k::PAT_PATH, 0, 0, ps);
                    a.0.res[pn as usize] = res::make(res::DEF, 1);
                    let fx = a.node(k::PAT_FIELD, k::F_SHORTHAND, sym_x, ps);
                    let fb = a.wrap(k::PAT_FIELD, 0, sym_y, ps, |a, f| a.node(k::PAT_IDENT, 0, 0, f));
                    (fx, fb)
                });
                a.local(st, p[0]);
                (x_n, b_n)
            });
            a.stmt_expr(blk, |a, st| a.wrap(k::E_BINARY, k::B_ADD, 0, st, |a, add| {
                a.local(add, x_n);
                a.local(add, b_n);
            }));
        }),
        // 2 (def 12): fn if_let_some(o: Opt<i32>) -> i32 { if let Some(v) = o { v } else { 0 } }
        Ast::fn_body(12, &[0], |a, blk, p| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_IF, k::F_HAS_ELSE, 0, st, |a, ef| {
                let v = a.wrap(k::E_LET, 0, 0, ef, |a, el| {
                    let v = a.wrap(k::PAT_TUPLE_STRUCT, 0, 0, el, |a, pts| {
                        let pn = a.node(k::PAT_PATH, 0, 0, pts);
                        a.0.res[pn as usize] = res::make(res::DEF, 6);
                        a.node(k::PAT_IDENT, 0, 0, pts)
                    });
                    a.local(el, p[0]);
                    v
                });
                a.wrap(k::E_BLOCK, 0, 0, ef, |a, b| a.stmt_expr(b, |a, s| { a.local(s, v); }));
                a.wrap(k::E_BLOCK, 0, 0, ef, |a, b| a.stmt_expr(b, |a, s| { a.lit(s, lit::INT); }));
            }));
        }),
        // 3 (def 13): fn call_inherent() -> i32 { Point::origin().x }
        Ast::fn_body(13, &[], |a, blk, _| {
            a.stmt_expr(blk, |a, st| a.wrap(k::E_FIELD, 0, sym_x, st, |a, fld| {
                a.wrap(k::E_CALL, 0, 0, fld, |a, call| {
                    a.wrap(k::E_PATH, 0, 0, call, |a, ep| {
                        a.0.res[ep as usize] = res::make(res::DEF, 1);
                        a.0.rest[ep as usize] = 1;
                        a.node(k::PATH_SEG, 0, 10, ep);
                        a.node(k::PATH_SEG, 0, sym_origin, ep);
                    });
                });
            }));
        }),
    ];

    let mut lang = Lang::new(&f);
    (lang.deref, lang.deref_target) = (14, 15);
    let mut gpu = PunifyGpu::new().expect("PunifyGpu");
    let pass: Vec<usize> = (0..pos.len()).collect();
    verify_batch(&mut gpu, &f, &w, &tcx, &lang, &pos, &pass, &[], "wave46");
}
