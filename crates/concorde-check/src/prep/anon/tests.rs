use super::const_eval::fold_prim_layout;
use super::*;
use crate::test_util::base_tcx;
use concorde_ty::consts::ty;

fn has_candidate(tcx: &Tcx, t: u32) -> bool {
    has_candidate_with_memo(tcx, t, &mut Vec::new())
}

fn is_cand_arg(tcx: &Tcx, x: u32) -> bool {
    is_cand_arg_memo(tcx, x, &mut Vec::new())
}

/// Regression for `wgpu_core::command::render` (`type AttachmentDataVec<T> = ArrayVec<T, MAX_TOTAL_ATTACHMENTS>`):
/// generic type aliases whose body was rewritten to hold `ck::UNEVAL` must substitute use-site arguments (and any
/// omitted default parameters) cleanly into the rewritten alias body.
#[test]
fn generic_type_alias_substitutes_rewritten_const_and_default() {
    let mut tcx = base_tcx();
    let empty = tcx.intern_list(&[]);
    let attach_ty = tcx.mk(tk::ADT, 1, empty); // RenderAttachment
    let p0 = tcx.mk(tk::PARAM, 0, 0);
    let p1 = tcx.mk(tk::PARAM, 1, 1);
    let max_const = CONST_TAG | tcx.intern_list(&[ck::UNEVAL, 10, 0, CONST_ITEM]);
    // `type AttachmentDataVec<T> = ArrayVec<T, MAX_TOTAL_ATTACHMENTS>`
    let av_body_args = tcx.intern_list(&[p0, max_const]);
    let av_body = tcx.mk(tk::ADT, 2, av_body_args);
    let expected_args = tcx.intern_list(&[attach_ty, max_const]);
    let expected = tcx.mk(tk::ADT, 2, expected_args);

    let mut facts = crate::facts::Facts::default();
    let mut memo = Vec::new();
    let got = subst_alias(&mut tcx, &facts, 3, av_body, 1, &[attach_ty], &mut memo);
    assert_eq!(got, Some(expected));
    assert!(!has_candidate(&tcx, got.unwrap()));

    // Generic alias with an omitted trailing default parameter: `type WithDefault<T, U = ()> = Pair<T, U, MAX>`
    let pair_body_args = tcx.intern_list(&[p0, p1, max_const]);
    let pair_body = tcx.mk(tk::ADT, 4, pair_body_args);
    let expected_pair_args = tcx.intern_list(&[attach_ty, ty::UNIT, max_const]);
    let expected_pair = tcx.mk(tk::ADT, 4, expected_pair_args);
    facts.param_defs.insert(5, vec![6, 7]);
    facts.param_index.insert(6, 0);
    facts.param_index.insert(7, 1);
    facts.param_default.insert(7, ty::UNIT);

    let got_def = subst_alias(&mut tcx, &facts, 5, pair_body, 2, &[attach_ty], &mut memo);
    assert_eq!(got_def, Some(expected_pair));
    assert!(!has_candidate(&tcx, got_def.unwrap()));
}

fn run_temp_front(name: &str, src: &str, bodies: bool) -> concorde_front::World {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let library = std::path::PathBuf::from(format!("{sysroot}/lib/rustlib/src/rust/library"));
    let path = std::env::temp_dir().join(format!("concorde_{name}_{}.rs", std::process::id()));
    std::fs::write(&path, src).expect("write temp crate");
    let mut opts = concorde_front::Options::new(library);
    opts.lazy = true;
    opts.bodies = bodies;
    opts.lazy_std_bodies = bodies;
    opts.user = Some(concorde_load::UserCrate {
        name: name.into(),
        root: path.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let world = concorde_front::run(&opts, std::time::Instant::now())
        .expect("front")
        .into_world()
        .expect("world");
    let _ = std::fs::remove_file(&path);
    world
}

/// `type SpanZoneOffset = Ri32<{ -MAX_SEC }, MAX_SEC>;` used inside argument-position `impl Trait`
/// (`seconds: impl RInto<SpanZoneOffset>`) and `where` clauses (`where T: RInto<SpanZoneOffset>`) must have its
/// `{unsupported:const-expr}` and `{error}` const arguments rewritten in `w.preds`.
#[test]
fn pred_bound_consts_rewrites_apit_and_where_const_expr_aliases() {
    let src = r#"#![no_std]
pub struct Ri32<const MIN: i128, const MAX: i128>(pub i32);
pub trait RInto<T> { fn rinto(self) -> T; }
const MAX_SEC: i128 = 93599;
pub type SpanZoneOffset = Ri32<{ -MAX_SEC }, MAX_SEC>;
pub type OtherRange = Ri32<0, { MAX_SEC - 1 }>;
pub fn from_seconds_ranged(
_other: impl RInto<OtherRange>,
seconds: impl RInto<SpanZoneOffset>,
) -> SpanZoneOffset {
seconds.rinto()
}
pub fn where_ranged<T: RInto<SpanZoneOffset>>(seconds: T) -> SpanZoneOffset {
seconds.rinto()
}
"#;
    let world = run_temp_front("anon_pred_test", src, false);
    let dump = crate::prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let prep = crate::prep::prepare_world(&world, &dump, &[], 1);

    for fn_name in ["anon_pred_test::from_seconds_ranged", "anon_pred_test::where_ranged"] {
        let d = prep.facts.def(fn_name).unwrap_or_else(|| panic!("missing def {fn_name}"));
        let preds = prep.sworld.preds_of(d);
        assert!(!preds.is_empty(), "{fn_name} must have trait predicates");
        for pr in preds {
            if pr.kind == concorde_ty::consts::pk::TRAIT {
                for &arg in prep.tcx.list(pr.a) {
                    assert!(
                        !is_cand_arg(&prep.tcx, arg),
                        "{fn_name} predicate arg still holds unrewritten const-expr/error: {arg}"
                    );
                }
            } else if pr.kind == concorde_ty::consts::pk::PROJ {
                assert!(!is_cand_arg(&prep.tcx, pr.a), "{fn_name} proj LHS unrewritten");
                assert!(!is_cand_arg(&prep.tcx, pr.b), "{fn_name} proj RHS unrewritten");
            }
        }
    }
}

/// `fn new<F>(fill: F) where F: FnOnce(&mut [u8; MAX_LEN]) -> usize` (and `MAX_LEN + 1`) must NOT capture the
/// unmentioned closure type parameter `F` in the array-length `UNEVAL` args (avoiding occurs-check failure).
#[test]
fn fn_once_const_array_len_bound_infers_closure_param_without_occurs_cycle() {
    let src = r#"#![no_std]
pub const MAX_LEN: usize = 4627;
pub fn new_const<F>(fill: F) -> usize
where
F: FnOnce(&mut [u8; MAX_LEN]) -> usize,
{
let mut buf = [0u8; MAX_LEN];
fill(&mut buf)
}
pub fn new_expr<F>(fill: F) -> usize
where
F: FnOnce(&mut [u8; MAX_LEN + 1]) -> usize,
{
let mut buf = [0u8; MAX_LEN + 1];
fill(&mut buf)
}
pub fn caller_const() -> usize {
new_const(|slice| {
    slice[0] = 1;
    slice.len()
})
}
pub fn caller_expr() -> usize {
new_expr(|slice| {
    slice[0] = 1;
    slice.len()
})
}
"#;
    let mut world = run_temp_front("anon_fnonce_test", src, true);
    let want = vec!["anon_fnonce_test::caller_const".to_string(), "anon_fnonce_test::caller_expr".to_string()];
    let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
    drop(world);

    let lang = crate::cx::Lang::new(&prep.facts);
    let body_refs: Vec<&crate::ast::Body> = prep.bodies.iter().collect();
    let mut chk = crate::cx::Chk::new(
        &prep.facts,
        &prep.sworld,
        concorde_ty::solve_cpu::Solver::new(&prep.sworld, prep.tcx),
        &lang,
        body_refs,
    );
    chk.run();
    let (typed, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts.len(), 2);
    for (i, (v, tb)) in verdicts.iter().zip(typed.iter()).enumerate() {
        assert_eq!(v, &crate::exec::Verdict::Clean, "body {} must be Clean: {v:?}", prep.body_paths[i]);
        for (ni, &t) in tb.ty.iter().enumerate() {
            if t != 0 && t != concorde_ty::consts::UNSET {
                assert_eq!(
                    chk.s.tcx.flags(t) & concorde_ty::consts::tf::HAS_INFER,
                    0,
                    "body {} node {ni} left unbound infer var",
                    prep.body_paths[i]
                );
            }
        }
    }
}

/// Verifies `dyn FnMut` / `dyn Fn` array lengths in both inputs and return types match literal-length signatures.
#[test]
fn dyn_fn_const_lengths_in_inputs_and_output() {
    let src = r#"#![no_std]
mod limits { pub const MAX: i32 = 7; }
const N: usize = limits::MAX as usize;
pub type Reader<'a> = dyn Send + FnMut(usize, &mut [u8; N]) -> [u8; N + 2] + 'a;
pub fn lookup(_: &mut Reader<'_>, _: &dyn Fn(&[u8; N + 1]), _: &dyn Fn() -> [u8; N]) {}
pub fn literal(
    _: &mut (dyn Send + FnMut(usize, &mut [u8; 7]) -> [u8; 9]),
    _: &dyn Fn(&[u8; 8]),
    _: &dyn Fn() -> [u8; 7],
) {}
"#;
    let world = run_temp_front("anon_dyn_fn", src, false);
    let dump = crate::prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let prep = crate::prep::prepare_world(&world, &dump, &[], 1);
    let sig = |name| prep.sworld.ty_of[prep.facts.def(name).unwrap() as usize];
    let lookup = sig("anon_dyn_fn::lookup");
    assert_eq!(prep.tcx.kind(lookup), tk::FN_PTR);
    assert!(!has_candidate(&prep.tcx, lookup));
    assert_eq!(lookup, sig("anon_dyn_fn::literal"));
}

#[test]
fn enum_cast_selects_distinct_const_specializations() {
    let src = r#"#![no_std]
enum Lang { A = 12, B }
struct Parser<const N: u8>;
impl Parser<{ Lang::A as u8 }> { fn parse(self) -> bool { false } }
impl Parser<{ Lang::B as u8 }> { fn parse(self) -> u32 { 42 } }
pub fn use_both() -> (bool, u32) { (Parser::<12>.parse(), Parser::<{ Lang::B as u8 }>.parse()) }
"#;
    let mut world = run_temp_front("anon_enum_cast", src, true);
    let want = ["anon_enum_cast::use_both".to_owned()];
    let prep = crate::prep::prepare(&mut world, &[], &[], &want).expect("prepare");
    let lang = crate::cx::Lang::new(&prep.facts);
    let mut chk = crate::cx::Chk::new(
        &prep.facts,
        &prep.sworld,
        concorde_ty::solve_cpu::Solver::new(&prep.sworld, prep.tcx),
        &lang,
        prep.bodies.iter().collect(),
    );
    chk.run();
    let (_, verdicts) = chk.typed_with_verdicts(false);
    assert_eq!(verdicts, [crate::exec::Verdict::Clean]);
}

#[test]
fn fold_prim_layout_only_folds_std_core_mem_paths() {
    let s = |xs: &[&str]| xs.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();
    assert_eq!(fold_prim_layout(&s(&["size_of", ":", ":", "<", "u32", ">", "(", ")"])), s(&["4"]));
    assert_eq!(
        fold_prim_layout(&s(&["mem", ":", ":", "align_of", ":", ":", "<", "u64", ">", "(", ")"])),
        s(&["8"])
    );
    assert_eq!(
        fold_prim_layout(&s(&[":", ":", "core", ":", ":", "mem", ":", ":", "size_of", ":", ":", "<", "u16", ">", "(", ")"])),
        s(&["2"])
    );
    assert_eq!(
        fold_prim_layout(&s(&["1", "+", "std", ":", ":", "mem", ":", ":", "size_of", ":", ":", "<", "u128", ">", "(", ")"])),
        s(&["1", "+", "16"])
    );
    // Arbitrary user module paths and method calls must NOT be folded or stripped.
    let user_mod = s(&["my_mod", ":", ":", "size_of", ":", ":", "<", "u32", ">", "(", ")"]);
    assert_eq!(fold_prim_layout(&user_mod), user_mod);
    let user_mem = s(&["my_crate", ":", ":", "mem", ":", ":", "size_of", ":", ":", "<", "u32", ">", "(", ")"]);
    assert_eq!(fold_prim_layout(&user_mem), user_mem);
    let method_call = s(&["x", ".", "size_of", ":", ":", "<", "u32", ">", "(", ")"]);
    assert_eq!(fold_prim_layout(&method_call), method_call);
}

/// Transitive glob re-exports (`mod inner -> mod mid -> root`) resolve const symbols in `find_const_sym_in_mod`
/// via O(1) `Resolved::gseg` ranges.
#[test]
fn anon_const_glob_reexport_resolves_via_gseg() {
    let src = r#"#![no_std]
mod inner {
    pub const BASE: usize = 8;
}
mod mid {
    pub use super::inner::*;
}
use mid::*;
pub struct S;
impl S {
    pub fn buf() -> [u8; BASE + 1] {
        [0u8; BASE + 1]
    }
}
pub type Arr = [u8; BASE + 1];
"#;
    let world = run_temp_front("anon_gseg_test", src, false);
    let dump = crate::prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let prep = crate::prep::prepare_world(&world, &dump, &[], 1);
    let arr = prep.facts.def("anon_gseg_test::Arr").expect("Arr def");
    let ty = prep.sworld.ty_of[arr as usize];
    assert_eq!(prep.tcx.kind(ty), tk::ARRAY, "Arr must be an array type");
    let len_c = prep.tcx.ent(ty)[2];
    let len_list = prep.tcx.list(len_c);
    assert_eq!(len_list[0], ck::VALUE, "Arr len must evaluate via gseg to VALUE, got {len_list:?}");
    assert_eq!(len_list[2], 9, "BASE + 1 must evaluate to 9");
}

/// Regression for `gpui-0.3.0/src/gestures.rs:256,272` (`CONCORDE_REPORT.md` Bug #2):
/// `static SPLINE_POSITION: LazyLock<[f32; NB_SAMPLES + 1]>` omits defaulted type parameter `F = fn() -> T`;
/// `Rw::walk` must re-substitute omitted defaulted type parameters after rewriting `T`'s const-expr array length
/// so `F` becomes `fn() -> [f32; 101]` rather than retaining `{unsupported:const-expr}`.
#[test]
fn gpui_defaulted_type_param_const_expr_array_len() {
    let src = r#"#![no_std]
pub struct LazyLock<T, F = fn() -> T>(core::marker::PhantomData<(T, F)>);
impl<T, F> LazyLock<T, F> {
    pub const fn new(_: F) -> Self { Self(core::marker::PhantomData) }
}
const NB_SAMPLES: usize = 100;
pub static SPLINE_POSITION: LazyLock<[f32; NB_SAMPLES + 1]> =
    LazyLock::new(|| [0.0f32; NB_SAMPLES + 1]);
"#;
    let world = run_temp_front("anon_gpui_lazylock", src, false);
    let dump = crate::prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let prep = crate::prep::prepare_world(&world, &dump, &[], 1);
    let st = prep.facts.def("anon_gpui_lazylock::SPLINE_POSITION").expect("SPLINE_POSITION def");
    let ty = prep.sworld.ty_of[st as usize];
    assert_eq!(prep.tcx.kind(ty), tk::ADT);
    assert!(!has_candidate(&prep.tcx, ty), "LazyLock type must have no unresolved const-expr candidates");
    let args = prep.tcx.list(prep.tcx.ent(ty)[2]);
    assert_eq!(args.len(), 2);
    // Arg 0: `[f32; 101]`
    assert_eq!(prep.tcx.kind(args[0]), tk::ARRAY);
    let len0 = prep.tcx.list(prep.tcx.ent(args[0])[2]);
    assert_eq!((len0[0], len0[2]), (ck::VALUE, 101));
    // Arg 1: defaulted `fn() -> [f32; 101]` (must NOT still hold `{unsupported:const-expr}`)
    assert_eq!(prep.tcx.kind(args[1]), tk::FN_PTR);
    let ret1 = *prep.tcx.list(prep.tcx.ent(args[1])[1]).last().unwrap();
    assert_eq!(ret1, args[0], "defaulted `F = fn() -> T` must match rewritten `T = [f32; 101]`");
}
