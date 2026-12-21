//! End-to-end test for `#![feature(default_field_values)]` (`dk::FIELD` with `k::CONST_INIT`):
//! verifies both `OnDemand` (`Session::body_or_check` via lazy `parse_lazy_body_ro` + `resolve_one_cpu`)
//! and eager `prep::prepare_batch` + `exec::run_typed_beside` on:
//! - Concrete structs (`S { a: 7, .. }` with `F_STRUCT_REST`, `Option<u64> = None`, `u32 = 42`, `Vec::new()`, `Default::default()`, `Self::D`)
//! - Generic structs (`G<T> { a: T, b: Option<T> = None }`, `G<T: Default> { x: T = Default::default() }`)
//! - Enum struct variants (`E::V { a: u32, b: u32 = 1 }`, `E::V { a: 2, .. }`)
//! - Non-defaulted fields cleanly return `None` from `OnDemand` and `Pick::NoBody` (0 fails) from `prepare_batch`.

use concorde_check::exec::{Verdict, run_typed_beside};
use concorde_check::on_demand::OnDemand;
use concorde_check::prep::{self, BodySrc, WorldRefs};
use concorde_check::session::{Provider, Session};
use concorde_front::{Options, run};
use concorde_load::UserCrate;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{tf, tk, ty};
use std::time::Instant;

const SRC: &str = r#"
#![feature(default_field_values)]

pub struct S {
    pub a: u32,
    pub b: Option<u64> = None,
    pub c: u32 = 42,
    pub v: Vec<u32> = Vec::new(),
    pub d: u32 = Self::D,
    pub s: String = Default::default(),
}

impl S {
    pub const D: u32 = 9;
}

pub struct G<T> {
    pub a: T,
    pub b: Option<T> = None,
}

pub struct Arr<const N: usize> {
    pub tag: u32,
    pub buf: [u8; N] = [0; N],
}

pub struct WithSelf {
    pub a: u32,
    pub next: Option<Box<Self>> = None,
}

pub struct WithMacro {
    pub a: u32,
    pub items: Vec<u32> = vec![],
}

pub struct WithBound<T: Default> {
    pub a: u32,
    pub x: T = Default::default(),
}

pub enum E {
    V {
        a: u32,
        b: u32 = 11,
        c: Option<u32> = None,
    },
}

pub fn make_s() -> S {
    S { a: 7, .. }
}

pub fn make_g() -> G<u32> {
    G { a: 7u32, .. }
}

pub fn make_arr() -> Arr<4> {
    Arr { tag: 1, .. }
}

pub fn make_self() -> WithSelf {
    WithSelf { a: 3, .. }
}

pub fn make_macro() -> WithMacro {
    WithMacro { a: 5, .. }
}

pub fn make_bound() -> WithBound<u64> {
    WithBound { a: 1, .. }
}

pub fn make_enum() -> E {
    E::V { a: 2, .. }
}

fn main() {
    let _ = (make_s(), make_g(), make_arr(), make_self(), make_macro(), make_bound(), make_enum());
}
"#;

fn sysroot_library() -> (String, String) {
    let sysroot = std::env::var("CONCORDE_SYSROOT").unwrap_or_else(|_| {
        let out = std::process::Command::new("rustc")
            .args(["--print", "sysroot"])
            .output()
            .expect("rustc --print sysroot");
        assert!(out.status.success(), "rustc --print sysroot failed");
        String::from_utf8(out.stdout).expect("utf8 sysroot").trim().to_string()
    });
    let library = format!("{sysroot}/lib/rustlib/src/rust/library");
    let strip = format!("{sysroot}/lib/rustlib/src/rust/");
    (library, strip)
}

#[test]
fn default_field_values_on_demand_and_batch() {
    let (library, strip) = sysroot_library();
    let dir = std::env::temp_dir().join(format!("concorde_dfv_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let root = dir.join("main.rs");
    std::fs::write(&root, SRC).expect("write main.rs");

    let t0 = Instant::now();
    let mut opts = Options::new(&library);
    opts.lazy = true;
    opts.lazy_std_bodies = true;
    opts.bodies = true;
    opts.threads = 2;
    opts.user = Some(UserCrate {
        name: "dfv_test".into(),
        root: root.clone(),
        edition: 2024,
        debug: false,
        cfgs: vec![],
        features: vec![],
    });
    let front = run(&opts, t0).expect("front");
    let mut world = front.into_world().expect("world");
    let dump = prep::dump_with_items(&world.corpus, &world.resolved, &world.lowered, &[]);
    let strips = vec![strip];
    let p = prep::prepare_world(&world, &dump, &strips, 2);
    let mut src = BodySrc::new(&world).expect("BodySrc");

    let user_krate = p.facts.krate.iter().copied().max().unwrap_or(0);
    let user_fields: Vec<u32> = (0..p.sworld.defs.len() as u32)
        .filter(|&d| p.sworld.kind(d) == dk::FIELD && p.facts.krate[d as usize] == user_krate)
        .collect();
    let user_fns: Vec<u32> = (0..p.sworld.defs.len() as u32)
        .filter(|&d| p.sworld.kind(d) == dk::FN && p.facts.krate[d as usize] == user_krate)
        .collect();

    let field_by_path = |suffix: &str| -> u32 {
        *user_fields
            .iter()
            .find(|&&d| p.facts.paths.get(d as usize).is_some_and(|s| s.ends_with(suffix)))
            .unwrap_or_else(|| panic!("missing field ending with `{suffix}`"))
    };

    let s_a = field_by_path("::S::a");
    let s_b = field_by_path("::S::b");
    let s_c = field_by_path("::S::c");
    let s_v = field_by_path("::S::v");
    let s_d = field_by_path("::S::d");
    let s_s = field_by_path("::S::s");
    let g_a = field_by_path("::G::a");
    let g_b = field_by_path("::G::b");
    let arr_buf = field_by_path("::Arr::buf");
    let ws_next = field_by_path("::WithSelf::next");
    let wm_items = field_by_path("::WithMacro::items");
    let wb_x = field_by_path("::WithBound::x");
    let ev_a = field_by_path("::E::V::a");
    let ev_b = field_by_path("::E::V::b");
    let ev_c = field_by_path("::E::V::c");

    // 1. Verify OnDemand (`Session::body_or_check`) BEFORE `prepare_batch` mutates `world.ex`
    //    (exercises `parse_lazy_body_ro` + `flatten_const_lazy` + `resolve_one_cpu`).
    {
        let refs = WorldRefs {
            corpus: &world.corpus,
            resolved: &world.resolved,
            ctx: &world.ctx,
            bodies: world.bodies.as_ref(),
            merged_old: &world.merged_old,
        };
        let prov = Provider { ex: &world.ex, refs, dump: &dump, src: &src };
        let od = OnDemand::new(p.tcx.clone(), p.sworld.defs.len());
        let mut sess = Session::new(&p.facts, &p.sworld);
        sess.set_on_demand(od);
        let mut tcx = p.tcx.clone();

        // Non-defaulted fields must return None cleanly.
        for &no_def in &[s_a, g_a, ev_a] {
            assert!(
                sess.body_or_check(&mut tcx, &prov, no_def).is_none(),
                "non-defaulted field {} should have no body",
                p.facts.paths[no_def as usize]
            );
        }

        // Defaulted macro-free fields must check cleanly with zero infer/error types.
        for &fd in &[s_b, s_c, s_v, s_d, s_s, g_b, arr_buf, ws_next, wb_x, ev_b, ev_c] {
            let tb = sess
                .body_or_check(&mut tcx, &prov, fd)
                .unwrap_or_else(|| panic!("defaulted field {} failed OnDemand check", p.facts.paths[fd as usize]));
            assert_ne!(tb.ret, ty::ERROR, "field {} ret is ERROR", p.facts.paths[fd as usize]);
            assert_eq!(
                tcx.flags(tb.ret) & (tf::HAS_ERROR | tf::HAS_INFER),
                0,
                "field {} ret has error/infer flags",
                p.facts.paths[fd as usize]
            );
            assert!(
                tb.ty.iter().all(|&t| t == 0 || tcx.flags(t) & (tf::HAS_ERROR | tf::HAS_INFER) == 0),
                "field {} had unresolved/error node type",
                p.facts.paths[fd as usize]
            );
        }
        // Spot-check concrete field types (`c: u32 = 42`, `d: u32 = Self::D`, `G::b: Option<T> = None`).
        let tb_c = sess.body(s_c).expect("S::c cached");
        assert_eq!(tb_c.ret, ty::UINT0 + 2, "S::c must be u32");
        let tb_d = sess.body(s_d).expect("S::d cached");
        assert_eq!(tb_d.ret, ty::UINT0 + 2, "S::d must be u32");
        let tb_gb = sess.body(g_b).expect("G::b cached");
        assert_eq!(tcx.kind(tb_gb.ret), tk::ADT, "G::b must be Option<T> ADT");
        assert_ne!(tcx.flags(tb_gb.ret) & tf::HAS_PARAM, 0, "G::b must reference generic param T");
        let tb_arr = sess.body(arr_buf).expect("Arr::buf cached");
        assert_eq!(tcx.kind(tb_arr.ret), tk::ARRAY, "Arr::buf must be [u8; N]");
    }

    // 2. Verify eager `prep::prepare_batch` + `exec::run_typed_beside` over ALL user fields + fns
    //    (including `WithMacro::items = vec![]` whose macro expands during `prepare_batch` staging).
    let mut defs = user_fields.clone();
    defs.extend_from_slice(&user_fns);
    let refs = WorldRefs {
        corpus: &world.corpus,
        resolved: &world.resolved,
        ctx: &world.ctx,
        bodies: world.bodies.as_ref(),
        merged_old: &world.merged_old,
    };
    let batch = prep::prepare_batch(&mut world.ex, &refs, &dump, &mut src, &p.facts, &p.sworld, &defs, 2)
        .expect("prepare_batch");
    assert!(batch.fails.is_empty(), "unexpected prepare_batch fails: {:?}", batch.fails);
    // 12 defaulted fields + 8 user fns = 20 bodies (non-defaulted fields count as `no_body`, not fails).
    assert_eq!(batch.bodies.len(), 12 + user_fns.len(), "expected 12 defaulted fields + {} fns", user_fns.len());
    assert!(batch.bodies.iter().any(|b| b.def == wm_items && b.n_unexpanded == 0), "WithMacro::items must expand vec![]");

    let (typed_run, _tcx) = run_typed_beside(&p.facts, &p.sworld, &p.tcx, batch.bodies, 2, 4000, 64, None);
    for (tb, v) in typed_run.typed.iter().zip(&typed_run.verdicts) {
        assert!(
            matches!(v, Verdict::Clean),
            "body {} was not Clean: {v:?}",
            p.facts.paths.get(tb.def as usize).map_or("?", String::as_str)
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
