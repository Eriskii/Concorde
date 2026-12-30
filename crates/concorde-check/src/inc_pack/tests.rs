use super::*;
use crate::ast::{NONE, k, lit};
use crate::errors::ek;
use concorde_ty::consts::ty;
use concorde_ty::print::Printer;
use std::path::PathBuf;

fn std_library_dir() -> PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"))
}

fn prepare_user_crate(tag: &str, src: &str, want: &[&str]) -> prep::Prepared {
    let library = std_library_dir();
    let path = std::env::temp_dir().join(format!("concorde_inc_pack_{tag}_{}.rs", std::process::id()));
    std::fs::write(&path, src).expect("write temp crate");
    let mut opts = concorde_front::Options::new(library);
    opts.lazy = true;
    opts.bodies = true;
    opts.lazy_std_bodies = true;
    opts.user = Some(concorde_load::UserCrate {
        name: format!("inc_pack_{tag}"),
        root: path.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let mut world = concorde_front::run(&opts, std::time::Instant::now())
        .expect("front")
        .into_world()
        .expect("world");
    let want_owned: Vec<String> = want.iter().map(|s| s.to_string()).collect();
    let prep = prep::prepare(&mut world, &[], &[], &want_owned).expect("prepare");
    let _ = std::fs::remove_file(&path);
    prep
}

fn assert_typed_body_eq(a: &TypedBody, b: &TypedBody, label: &str) {
    assert_eq!(a.def, b.def, "{label}: def");
    assert_eq!(a.ty, b.ty, "{label}: ty");
    assert_eq!(a.pexp, b.pexp, "{label}: pexp");
    assert_eq!(a.bm, b.bm, "{label}: bm");
    assert_eq!(a.callee, b.callee, "{label}: callee");
    assert_eq!(a.adj, b.adj, "{label}: adj");
    assert_eq!(a.padj, b.padj, "{label}: padj");
    assert_eq!(a.pderef, b.pderef, "{label}: pderef");
    assert_eq!(a.coerce_to, b.coerce_to, "{label}: coerce_to");
    assert_eq!(a.params, b.params, "{label}: params");
    assert_eq!(a.ret, b.ret, "{label}: ret");
    assert_eq!(a.unsupported, b.unsupported, "{label}: unsupported");
    assert_eq!(a.errors, b.errors, "{label}: errors");
    assert_eq!(a.closures.len(), b.closures.len(), "{label}: closures.len");
    for (ca, cb) in a.closures.iter().zip(b.closures.iter()) {
        assert_eq!(ca.def, cb.def, "{label}: closure def");
        assert_eq!(ca.node, cb.node, "{label}: closure node");
        assert_eq!(ca.kind, cb.kind, "{label}: closure kind");
        assert_eq!(ca.ty, cb.ty, "{label}: closure ty");
        assert_eq!(ca.params, cb.params, "{label}: closure params");
        assert_eq!(ca.ret, cb.ret, "{label}: closure ret");
        assert_eq!(ca.caps.len(), cb.caps.len(), "{label}: closure caps.len");
        for (xa, xb) in ca.caps.iter().zip(cb.caps.iter()) {
            assert_eq!(xa.var, xb.var, "{label}: cap var");
            assert_eq!(xa.projs, xb.projs, "{label}: cap projs");
            assert_eq!(xa.kind, xb.kind, "{label}: cap kind");
            assert_eq!(xa.place_ty, xb.place_ty, "{label}: cap place_ty");
            assert_eq!(xa.field_ty, xb.field_ty, "{label}: cap field_ty");
        }
    }
    assert_eq!(a.body.def, b.body.def, "{label}: body.def");
    assert_eq!(a.body.kind, b.body.kind, "{label}: body.kind");
    assert_eq!(a.body.flags, b.body.flags, "{label}: body.flags");
    assert_eq!(a.body.payload, b.body.payload, "{label}: body.payload");
    assert_eq!(a.body.res, b.body.res, "{label}: body.res");
    assert_eq!(a.body.lit, b.body.lit, "{label}: body.lit");
    assert_eq!(a.body.litval, b.body.litval, "{label}: body.litval");
}

/// Builds a synthetic flat `Body` for `fn f(_: u32) -> u32 { <lit_expr> }` bound to an existing `def`.
fn synthetic_fn_returning_lit(def: u32, lit_kind: u8, lit_val: u64) -> Body {
    let mut b = Body { def, ..Default::default() };
    let root = b.push(k::FN, 0, 0, NONE, [0, 0]);
    let ps = b.push(k::PARAMS, 0, 0, root, [0, 0]);
    let p = b.push(k::PARAM, 0, 0, ps, [0, 0]);
    let _pat = b.push(k::PAT_WILD, 0, 0, p, [0, 0]);
    b.size[p as usize] = b.len() as u32 - p;
    b.size[ps as usize] = b.len() as u32 - ps;
    let blk = b.push(k::E_BLOCK, 0, 0, root, [0, 0]);
    let st = b.push(k::STMT_EXPR, 0, 0, blk, [0, 0]);
    let e = b.push(k::E_LIT, 0, 0, st, [0, 0]);
    b.lit[e as usize] = lit_kind;
    b.litval[e as usize] = lit_val;
    b.size[st as usize] = b.len() as u32 - st;
    b.size[blk as usize] = b.len() as u32 - blk;
    b.size[root as usize] = b.len() as u32 - root;
    b
}

#[test]
fn checked_pack_roundtrip_bit_exact_and_checksum_validation() {
    let src = r#"extern crate alloc;
use alloc::vec::Vec;

pub trait Scale {
    fn scale(&self, k: u32) -> u32;
}
impl Scale for u32 {
    fn scale(&self, k: u32) -> u32 { *self * k }
}
pub fn ok_generic<T: Scale>(x: &T, k: u32) -> u32 {
    let f = |a: u32| x.scale(a) + 1;
    f(k)
}
pub fn ok_match_vec(v: &Option<Vec<u32>>) -> usize {
    match v {
        Some(xs) => xs.len(),
        None => 0,
    }
}
pub fn bad_ret_ty(x: u32) -> u32 {
    let _ = x;
    true
}
"#;
    let prep = prepare_user_crate(
        "rt",
        src,
        &["inc_pack_rt::ok_generic", "inc_pack_rt::ok_match_vec", "inc_pack_rt::bad_ret_ty"],
    );
    let mut tcx = prep.tcx;
    let run = exec::run_typed(&prep.facts, &prep.sworld, &mut tcx, prep.bodies, 16_000, 64, 1);
    assert_eq!(run.verdicts.len(), 3);
    assert_eq!(run.verdicts[0], Verdict::Clean);
    assert_eq!(run.verdicts[1], Verdict::Clean);
    assert!(matches!(run.verdicts[2], Verdict::TypeError(_)));

    let stamps = vec![
        CrateStamp { krate: 0, name: "core".into(), edition: 2024, fingerprint: 0x1111_2222_3333_4444 },
        CrateStamp { krate: 1, name: "inc_pack_rt".into(), edition: 2021, fingerprint: 0xDEAD_BEEF_CAFE_BABE },
    ];
    let pack = CheckedPack::new(
        "aarch64-apple-darwin",
        stamps.clone(),
        prep.facts,
        prep.sworld,
        tcx,
        run.typed,
        run.verdicts,
    );

    // Byte-for-byte determinism across repeated serializations.
    let bytes1 = pack.to_bytes();
    let bytes2 = pack.to_bytes();
    assert_eq!(bytes1, bytes2, "CheckedPack::to_bytes must be deterministic");

    // Atomic save/load round-trip.
    let path = std::env::temp_dir().join(format!("concorde_test_pack_{}.cpack", std::process::id()));
    pack.save(&path).expect("save pack");
    let loaded = CheckedPack::load(&path).expect("load pack");
    let _ = std::fs::remove_file(&path);

    assert_eq!(loaded.target, pack.target);
    assert_eq!(loaded.crates, pack.crates);
    assert_eq!(loaded.prefix_defs, pack.prefix_defs);
    assert_eq!(loaded.next_closure_def, pack.next_closure_def);
    assert!(loaded.verify_crates(&stamps));
    assert!(!loaded.verify_crates(&[CrateStamp {
        krate: 1,
        name: "inc_pack_rt".into(),
        edition: 2021,
        fingerprint: 0x9999,
    }]));

    // DefPaths::find & Lang::new must survive round-trip identically (`LISTED_BIT` preserved).
    assert_eq!(loaded.facts.lookup("core::ops::arith::Add"), pack.facts.lookup("core::ops::arith::Add"));
    assert_ne!(loaded.facts.lookup("core::ops::arith::Add"), u32::MAX);
    assert_eq!(loaded.lang().option, pack.lang().option);
    assert_eq!(loaded.lang().fn_mut, pack.lang().fn_mut);

    // Tcx ents & pool bit-exact.
    assert_eq!(loaded.tcx.n_ents(), pack.tcx.n_ents());
    assert_eq!(loaded.tcx.pool_len(), pack.tcx.pool_len());
    assert_eq!(loaded.tcx.view().base_ents, pack.tcx.view().base_ents);
    assert_eq!(loaded.tcx.view().base_pool, pack.tcx.view().base_pool);

    // All CheckedEntries bit-exact.
    assert_eq!(loaded.len(), pack.len());
    for (a, b) in pack.entries.iter().zip(loaded.entries.iter()) {
        assert_eq!(a.def, b.def);
        assert_eq!(a.verdict, b.verdict);
        assert_typed_body_eq(&a.typed, &b.typed, "roundtrip");
    }

    // Integrity / corruption checks.
    let mut bad_cksum = bytes1.clone();
    let mid = bad_cksum.len() / 2;
    bad_cksum[mid] ^= 0x55;
    assert!(CheckedPack::from_bytes(&bad_cksum).is_err(), "flipped byte must fail checksum");

    let mut bad_magic = bytes1.clone();
    bad_magic[0] = b'X';
    assert!(CheckedPack::from_bytes(&bad_magic).is_err(), "corrupted magic must fail");

    assert!(CheckedPack::from_bytes(&bytes1[..12]).is_err(), "truncated payload must fail");
}

#[test]
fn check_with_prefix_reuses_clean_crates_and_checks_only_dirty() {
    let src = r#"pub fn user_add(a: u32, b: u32) -> u32 {
    core::cmp::min(a, b) + 1
}
pub fn user_double(x: u32) -> u32 {
    user_add(x, x)
}
"#;
    let prep = prepare_user_crate(
        "prefix",
        src,
        &["core::cmp::min", "inc_pack_prefix::user_add", "inc_pack_prefix::user_double"],
    );
    assert_eq!(prep.bodies.len(), 3, "expected 1 core body + 2 user bodies, got {:?}", prep.body_paths);
    let std_krate = prep.facts.krate[prep.bodies[0].def as usize];
    let user_krate = prep.facts.krate[prep.bodies[1].def as usize];
    assert_ne!(user_krate, std_krate, "std and user crate ids must differ");

    // Full baseline check of all 3 bodies.
    let mut baseline_tcx = prep.tcx.clone();
    let baseline = exec::run_typed(&prep.facts, &prep.sworld, &mut baseline_tcx, prep.bodies.clone(), 16_000, 64, 1);
    assert_eq!(baseline.verdicts, vec![Verdict::Clean, Verdict::Clean, Verdict::Clean]);

    // Build a prefix CheckedPack containing ONLY the std body (`core::option::Option::is_some`).
    let mut prefix_tcx = prep.tcx.clone();
    let prefix_run =
        exec::run_typed(&prep.facts, &prep.sworld, &mut prefix_tcx, vec![prep.bodies[0].clone()], 16_000, 64, 1);
    assert_eq!(prefix_run.verdicts, vec![Verdict::Clean]);
    let prefix_pack = CheckedPack::new(
        "aarch64-apple-darwin",
        vec![CrateStamp { krate: std_krate, name: "core".into(), edition: 2024, fingerprint: 42 }],
        prep.facts,
        prep.sworld,
        prefix_tcx,
        prefix_run.typed,
        prefix_run.verdicts,
    );
    // Round-trip prefix pack through binary bytes to mimic real `.cpack` load.
    let prefix_pack = CheckedPack::from_bytes(&prefix_pack.to_bytes()).expect("roundtrip prefix pack");

    // 1. Fast path: `dst_tcx` seeded directly from `prefix_pack.tcx` (0 re-interning).
    let mut fast_tcx = prefix_pack.tcx.clone();
    let fast = check_with_prefix(
        &prefix_pack.world,
        &prefix_pack.facts,
        &mut fast_tcx,
        prep.bodies.clone(),
        &prefix_pack,
        &[user_krate],
        1,
    );
    assert_eq!(fast.reused_bodies, 1, "std body must be reused from prefix_pack");
    assert_eq!(fast.checked_bodies, 2, "only the 2 dirty user bodies must be checked");
    assert_eq!(fast.panics, 0);
    assert_eq!(fast.verdicts, vec![Verdict::Clean, Verdict::Clean, Verdict::Clean]);
    for i in 0..3 {
        let pa = Printer::new(baseline_tcx.view(), &prefix_pack.facts).ty(baseline.typed[i].ret);
        let pb = Printer::new(fast_tcx.view(), &prefix_pack.facts).ty(fast.typed[i].ret);
        assert_eq!(pa, pb, "fast path body {i} return type mismatch");
    }

    // 2. Fallback path: independent `dst_tcx` with extra interned noise before prefix reuse.
    let mut indep_tcx = prep.tcx.clone();
    let _noise = indep_tcx.mk(concorde_ty::consts::tk::SLICE, ty::BOOL, 0);
    let indep = check_with_prefix(
        &prefix_pack.world,
        &prefix_pack.facts,
        &mut indep_tcx,
        prep.bodies,
        &prefix_pack,
        &[user_krate],
        1,
    );
    assert_eq!(indep.reused_bodies, 1);
    assert_eq!(indep.checked_bodies, 2);
    assert_eq!(indep.verdicts, vec![Verdict::Clean, Verdict::Clean, Verdict::Clean]);
    let pa = Printer::new(baseline_tcx.view(), &prefix_pack.facts).ty(baseline.typed[0].ret);
    let pb = Printer::new(indep_tcx.view(), &prefix_pack.facts).ty(indep.typed[0].ret);
    assert_eq!(pa, pb, "cross-interner re-interned return type must match");
}

#[test]
fn check_dirty_bodies_valid_edit_type_error_and_recovery() {
    let src = r#"pub fn compute(x: u32) -> u32 {
    x + 1
}
pub fn untouched(y: u32) -> u32 {
    let f = |z: u32| y + z;
    f(7)
}
"#;
    let prep = prepare_user_crate("dirty", src, &["inc_pack_dirty::compute", "inc_pack_dirty::untouched"]);
    let compute_def = prep.bodies[0].def;
    let untouched_def = prep.bodies[1].def;
    let orig_compute_body = prep.bodies[0].clone();

    let mut tcx = prep.tcx;
    let run = exec::run_typed(&prep.facts, &prep.sworld, &mut tcx, prep.bodies, 16_000, 64, 1);
    assert_eq!(run.verdicts, vec![Verdict::Clean, Verdict::Clean]);

    let pack_bytes = CheckedPack::new(
        "aarch64-apple-darwin",
        vec![],
        prep.facts,
        prep.sworld,
        tcx,
        run.typed,
        run.verdicts,
    )
    .to_bytes();
    let mut pack = CheckedPack::from_bytes(&pack_bytes).expect("load pack");
    // Warm `OnceLock<Lang>` once as in a resident session.
    let _ = pack.lang();

    // 1. Valid `BodyOnly` edit: `fn compute(_: u32) -> u32 { 42 }` -> Clean!
    let valid_edit = synthetic_fn_returning_lit(compute_def, lit::INT, 42);
    let out1 = pack.check_dirty_bodies(vec![valid_edit]);
    assert_eq!(out1.deltas.len(), 1);
    assert_eq!(out1.panics, 0);
    assert!(!out1.has_errors(), "valid edit must be Clean, got {:?}", out1.deltas[0].verdict);
    assert_eq!(out1.deltas[0].def, compute_def);
    assert_eq!(out1.deltas[0].verdict, Verdict::Clean);
    assert_eq!(pack.get(compute_def).unwrap().typed.body.litval.last().copied(), Some(42));
    // Untouched function stayed cached untouched.
    assert_eq!(pack.get(untouched_def).unwrap().verdict, Verdict::Clean);

    // 2. Speculative readonly check of a type-error edit (`bool` returned for `u32`):
    // must report exact `ek::MISMATCH` (`E0308`) WITHOUT mutating `pack`.
    let bad_edit = synthetic_fn_returning_lit(compute_def, lit::BOOL, 1);
    let spec = pack.check_dirty_bodies_readonly(vec![bad_edit.clone()]);
    assert!(spec.has_errors(), "bool-for-u32 edit must report TypeError");
    assert!(matches!(spec.deltas[0].verdict, Verdict::TypeError(_)));
    let errs = spec.errors();
    assert!(!errs.is_empty(), "must produce structured TypeErr");
    assert_eq!(errs[0].0, compute_def);
    assert_eq!(errs[0].1.kind & !ek::LENIENT, ek::MISMATCH);
    assert_eq!(ek::code(errs[0].1.kind), Some("E0308"));
    assert_eq!(pack.get(compute_def).unwrap().verdict, Verdict::Clean, "readonly must not mutate pack");

    // 3. Mutating check of the type-error edit updates pack entry with exact error.
    let out2 = pack.check_dirty_bodies(vec![bad_edit]);
    assert!(out2.has_errors());
    assert!(matches!(pack.get(compute_def).unwrap().verdict, Verdict::TypeError(_)));

    // 4. Recovery edit back to original `x + 1` body -> Clean again!
    let out3 = pack.check_dirty_bodies(vec![orig_compute_body]);
    assert!(!out3.has_errors(), "recovery edit must be Clean, got {:?}", out3.deltas[0].verdict);
    assert_eq!(out3.deltas[0].verdict, Verdict::Clean);
    assert_eq!(pack.get(compute_def).unwrap().verdict, Verdict::Clean);
    eprintln!(
        "[inc_pack] check_dirty_bodies (1 fn): valid={:.3}ms bad={:.3}ms recover={:.3}ms",
        out1.check_ms, out2.check_ms, out3.check_ms
    );
}

#[test]
fn check_world_with_prefix_end_to_end_reuses_std_pack() {
    let library = std_library_dir();
    let path = std::env::temp_dir().join(format!("concorde_inc_pack_wpref_{}.rs", std::process::id()));
    let src = r#"pub fn greet(x: u32) -> u32 {
    core::cmp::max(x, 10)
}
pub fn combine(a: u32, b: u32) -> u32 {
    greet(a) + greet(b)
}
"#;
    std::fs::write(&path, src).expect("write temp crate");
    let mut opts = concorde_front::Options::new(library);
    opts.lazy = true;
    opts.bodies = true;
    opts.lazy_std_bodies = true;
    opts.user = Some(concorde_load::UserCrate {
        name: "inc_pack_wpref".into(),
        root: path.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let mut world = concorde_front::run(&opts, std::time::Instant::now())
        .expect("front")
        .into_world()
        .expect("world");
    let _ = std::fs::remove_file(&path);

    // Seed a prefix pack containing `core::cmp::max`.
    let prep = prep::prepare(&mut world, &[], &[], &["core::cmp::max".to_string()]).expect("prepare core::cmp::max");
    assert_eq!(prep.bodies.len(), 1);
    let max_def = prep.bodies[0].def;
    let user_krate = (prep.facts.crate_edition.len() - 1) as u32;
    let mut prefix_tcx = prep.tcx;
    let prefix_run = exec::run_typed(&prep.facts, &prep.sworld, &mut prefix_tcx, prep.bodies, 16_000, 64, 1);
    assert_eq!(prefix_run.verdicts, vec![Verdict::Clean]);
    let prefix_pack = CheckedPack::new(
        "aarch64-apple-darwin",
        vec![],
        prep.facts,
        prep.sworld,
        prefix_tcx,
        prefix_run.typed,
        prefix_run.verdicts,
    );

    // Run `check_world_with_prefix` marking ONLY the user crate dirty.
    let res = check_world_with_prefix(&mut world, &prefix_pack, &[user_krate], 1).expect("check_world_with_prefix");
    assert_eq!(res.out.reused_bodies, 1, "core::cmp::max must be reused without flattening or checking");
    assert_eq!(res.out.checked_bodies, 2, "only the 2 user crate fns must be checked");
    assert_eq!(res.out.panics, 0);
    assert!(res.out.verdicts.iter().all(|v| *v == Verdict::Clean), "all verdicts must be Clean: {:?}", res.out.verdicts);
    assert!(res.out.typed.iter().any(|tb| tb.def == max_def), "reused core::cmp::max must appear in output");
}

#[test]
fn recheck_reparsed_body_real_inc_diff_valid_error_and_fallback() {
    let src = r#"pub fn helper(v: u32) -> u32 {
    v * 2
}
pub fn compute(x: u32, opt: Option<u32>) -> u32 {
    match opt {
        Some(y) => helper(x) + y,
        None => x + 1,
    }
}
"#;
    let prep = prepare_user_crate("rep", src, &["inc_pack_rep::helper", "inc_pack_rep::compute"]);
    let compute_def = prep.bodies[1].def;
    let mut tcx = prep.tcx;
    let run = exec::run_typed(&prep.facts, &prep.sworld, &mut tcx, prep.bodies, 16_000, 64, 1);
    assert_eq!(run.verdicts, vec![Verdict::Clean, Verdict::Clean]);

    let path = std::env::temp_dir().join(format!("concorde_std_bench_{}.cpack", std::process::id()));
    let pack = CheckedPack::new("aarch64-apple-darwin", vec![], prep.facts, prep.sworld, tcx, run.typed, run.verdicts);
    let t_save = Instant::now();
    pack.save(&path).expect("save std pack");
    let save_ms = t_save.elapsed().as_secs_f64() * 1e3;
    let file_len = std::fs::metadata(&path).expect("meta").len();

    let t_load = Instant::now();
    let mut pack = CheckedPack::load(&path).expect("load std pack");
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let t_trusted = Instant::now();
    let _trusted = CheckedPack::load_trusted(&path).expect("load_trusted std pack");
    let trusted_ms = t_trusted.elapsed().as_secs_f64() * 1e3;
    let _ = std::fs::remove_file(&path);

    // Warm lazy `Lang` + `sym_by_name` caches as in a resident session.
    let _ = pack.lang();
    let warm_src = b"{ let k = helper(x); match opt { Some(z) => k + z + 10, None => k } }";
    let warm_rep = concorde_front::inc_diff::reparse_body_tokens(warm_src, (0, warm_src.len() as u32))
        .expect("reparse warm");
    let _ = pack.recheck_reparsed_body(compute_def, &warm_rep).expect("warm recheck");

    // 1. Valid `BodyOnly` edit with brand-new local variable, closure, sibling fn call, and `Option` match!
    let ok_src = b"{ let bonus = 7u32; let f = |n: u32| helper(n) + bonus; match opt { Some(v) => f(x) + v, None => f(x) } }";
    let rep_ok = concorde_front::inc_diff::reparse_body_tokens(ok_src, (0, ok_src.len() as u32)).expect("reparse ok");
    let t_recheck = Instant::now();
    let tb_ok = pack.recheck_reparsed_body(compute_def, &rep_ok).expect("valid reparsed body must be Clean");
    let recheck_ms = t_recheck.elapsed().as_secs_f64() * 1e3;
    assert_eq!(tb_ok.def, compute_def);
    assert!(tb_ok.errors.is_empty());
    assert_eq!(tb_ok.closures.len(), 1, "new closure inside edited body must be checked");

    // 1b. Newly introduced `std::` re-exports (`core::hint::black_box` & `alloc::vec::Vec::new`, both relative and `::std::`)!
    let std_reexp_src = b"{ let mut v: std::vec::Vec<u32> = std::vec::Vec::new(); v.push(::std::hint::black_box(x)); let y = std::hint::black_box(x); match opt { Some(z) => y + z + v.len() as u32, None => y } }";
    let rep_std = concorde_front::inc_diff::reparse_body_tokens(std_reexp_src, (0, std_reexp_src.len() as u32))
        .expect("reparse std re-export");
    let tb_std = pack
        .recheck_reparsed_body(compute_def, &rep_std)
        .expect("std::hint::black_box and std::vec::Vec::new must resolve via core/alloc re-export fallback");
    assert!(tb_std.errors.is_empty());

    // 2. Real type-error edit (`bool` returned for `-> u32`) -> `RecheckError::TypeErrors` with `E0308`!
    let bad_src = b"{ let _ = (x, opt); true }";
    let rep_bad = concorde_front::inc_diff::reparse_body_tokens(bad_src, (0, bad_src.len() as u32)).expect("reparse bad");
    match pack.recheck_reparsed_body(compute_def, &rep_bad) {
        Err(RecheckError::TypeErrors(errs)) => {
            assert!(!errs.is_empty());
            assert_eq!(ek::code(errs[0].kind), Some("E0308"));
        }
        Err(RecheckError::NeedFallback(r)) => panic!("expected TypeErrors(E0308), got NeedFallback({r})"),
        Ok(_) => panic!("expected TypeErrors(E0308), got Ok"),
    }

    // 3. Macro invocation -> sound `RecheckError::NeedFallback`!
    let mac_src = b"{ let _ = opt; core::assert_eq!(x, x); x }";
    let rep_mac = concorde_front::inc_diff::reparse_body_tokens(mac_src, (0, mac_src.len() as u32)).expect("reparse mac");
    assert!(
        matches!(pack.recheck_reparsed_body(compute_def, &rep_mac), Err(RecheckError::NeedFallback(_))),
        "macro invocation must trigger NeedFallback"
    );

    // 4. Newly referenced unknown path -> sound `RecheckError::NeedFallback`!
    let unk_src = b"{ let _ = opt; brand_new_unseen_import(x) }";
    let rep_unk = concorde_front::inc_diff::reparse_body_tokens(unk_src, (0, unk_src.len() as u32)).expect("reparse unk");
    assert!(
        matches!(pack.recheck_reparsed_body(compute_def, &rep_unk), Err(RecheckError::NeedFallback(_))),
        "unknown path must trigger NeedFallback"
    );

    eprintln!(
        "[inc_pack] full std pack ({:.2} MiB, {} defs): save={:.2}ms load={:.2}ms load_trusted={:.2}ms | recheck_reparsed_body={:.3}ms",
        file_len as f64 / (1024.0 * 1024.0),
        pack.world.defs.len(),
        save_ms,
        load_ms,
        trusted_ms,
        recheck_ms,
    );
}

#[test]
fn wave136_checked_pack_sig_consts_roundtrip_and_version_guard() {
    use crate::test_util::{Ast, base_tcx, def, empty_facts, empty_world, fn_sig};
    use crate::typed::ClosT;
    use concorde_resolve::consts::dk;

    let mut tcx = base_tcx();
    let usize_ty = ty::UINT0 + 5;
    let sig_usize = fn_sig(&mut tcx, &[], usize_ty);
    tcx.freeze();

    let mut w = empty_world(4);
    w.defs = vec![def(dk::MOD, NONE, 0), def(dk::FN, 0, 1), def(dk::FN, 0, 2), def(dk::FN, 0, 3)];
    w.ty_of[1] = sig_usize;
    w.ty_of[2] = sig_usize;
    w.ty_of[3] = sig_usize;
    let mut f = empty_facts(&w);
    f.sig_consts = vec![(1, 77), (2, 12)];

    let mut tb1 = TypedBody {
        body: Ast::fn_lit(1, 4, false).0,
        def: 1,
        ty: vec![usize_ty; 4],
        pexp: vec![0; 4],
        bm: vec![0; 4],
        ret: usize_ty,
        ..Default::default()
    };
    tb1.closures.push(ClosT {
        def: 11,
        node: 2,
        kind: 0,
        caps: vec![],
        ty: usize_ty,
        params: vec![],
        ret: usize_ty,
    });
    let tb2 = TypedBody {
        body: Ast::fn_lit(2, 16, false).0,
        def: 2,
        ty: vec![usize_ty; 4],
        pexp: vec![0; 4],
        bm: vec![0; 4],
        ret: usize_ty,
        ..Default::default()
    };

    // Insert keys in opposite orders across two maps and verify deterministic blob encoding.
    let mut map_a: FxMap<(u32, u32), Arc<TypedBody>> = FxMap::default();
    map_a.insert((2, 12), Arc::new(tb2.clone()));
    map_a.insert((1, 77), Arc::new(tb1.clone()));
    let mut map_b: FxMap<(u32, u32), Arc<TypedBody>> = FxMap::default();
    map_b.insert((1, 77), Arc::new(tb1.clone()));
    map_b.insert((2, 12), Arc::new(tb2.clone()));

    let blob_a = encode_sig_consts_blob(&map_a);
    let blob_b = encode_sig_consts_blob(&map_b);
    assert_eq!(blob_a, blob_b, "encode_sig_consts_blob must be key-order deterministic");
    let decoded_blob = decode_sig_consts_blob(&blob_a).expect("decode_sig_consts_blob");
    assert_eq!(decoded_blob.len(), 2);
    assert_typed_body_eq(&decoded_blob[&(1, 77)], &tb1, "blob (1, 77)");
    assert_typed_body_eq(&decoded_blob[&(2, 12)], &tb2, "blob (2, 12)");
    assert!(decode_sig_consts_blob(&blob_a[..blob_a.len() - 1]).is_err(), "truncated blob must fail");
    let mut trailing = blob_a.clone();
    trailing.push(0);
    assert!(decode_sig_consts_blob(&trailing).is_err(), "trailing bytes in blob must fail");

    let sig_arc = Arc::new(map_a);
    let stamps = vec![CrateStamp { krate: 0, name: "sig_pack_test".into(), edition: 2021, fingerprint: 0x42 }];
    let pack = CheckedPack::new("aarch64-apple-darwin", stamps.clone(), f, w, tcx, vec![], vec![])
        .with_sig_consts(Arc::clone(&sig_arc));
    assert_eq!(pack.next_closure_def, 12, "closure inside sig_const must advance next_closure_def");

    let bytes = pack.to_bytes();
    assert_eq!(bytes, pack.to_bytes(), "CheckedPack::to_bytes must be deterministic");

    // Verify `save_parts_with_sig_consts` emits bit-identical bytes to `CheckedPack::to_bytes`.
    let path = std::env::temp_dir().join(format!("concorde_w136_sig_pack_{}.cpack", std::process::id()));
    CheckedPack::save_parts_with_sig_consts(
        &path,
        &pack.target,
        &pack.crates,
        &pack.facts,
        &pack.world,
        &pack.tcx,
        &pack.entries,
        &sig_arc,
        pack.prefix_defs,
    )
    .expect("save_parts_with_sig_consts");
    let disk_bytes = std::fs::read(&path).expect("read saved pack");
    assert_eq!(disk_bytes, bytes, "save_parts_with_sig_consts must match CheckedPack::to_bytes bit-for-bit");

    let loaded = CheckedPack::load(&path).expect("load pack");
    let loaded_trusted = CheckedPack::load_trusted(&path).expect("load_trusted pack");
    let _ = std::fs::remove_file(&path);
    for (label, lp) in [("load", &loaded), ("load_trusted", &loaded_trusted)] {
        assert_eq!(lp.next_closure_def, 12, "{label}: next_closure_def");
        assert_eq!(lp.sig_consts.len(), 2, "{label}: sig_consts.len");
        assert_typed_body_eq(&lp.sig_consts[&(1, 77)], &tb1, label);
        assert_typed_body_eq(&lp.sig_consts[&(2, 12)], &tb2, label);
    }

    // Restore directly into a `Session` with O(1) `Arc::clone`.
    let mut sess = crate::session::Session::new(&loaded.facts, &loaded.world);
    sess.sig_consts = Arc::clone(&loaded.sig_consts);
    assert!(sess.sig_consts.contains_key(&(1, 77)));
    assert!(sess.sig_consts.contains_key(&(2, 12)));

    // Stale PACK_VERSION = 3 must be rejected cleanly (even with recomputed/bypassed checksum).
    let mut old_ver = bytes.clone();
    old_ver[PACK_MAGIC.len()..PACK_MAGIC.len() + 4].copy_from_slice(&3u32.to_le_bytes());
    let err = CheckedPack::from_bytes_trusted(&old_ver).err().expect("v3 pack must be rejected");
    assert!(err.contains("unsupported version 3"), "unexpected version error: {err}");

    // Flipping a byte inside the trailing sig_consts section must fail checksum.
    let mut bad_sig = bytes.clone();
    let idx = bad_sig.len() - 12;
    bad_sig[idx] ^= 0xFF;
    assert!(CheckedPack::from_bytes(&bad_sig).is_err(), "corrupted sig_consts section must fail checksum");
}
