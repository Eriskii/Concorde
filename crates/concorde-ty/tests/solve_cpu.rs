//! The CPU trait solver: unit goals on the std graph, the budget guarantee, and the comparison with rustc's
//! `--instances` dumps (`crates/concorde-oracle/instances.sh`). Only the proven header-collection path touches the GPU
//! (`lower_headers`, once per process); the solver itself is plain Rust. Run with `--test-threads=1`.

use concorde_resolve::harness::stdgraph;
use concorde_ty::Lowered;
use concorde_ty::dump::{Dump, OracleItems};
use concorde_ty::harness::World;
use concorde_ty::solve_cpu::oracle::{Harness, Rec, parse_records};
use concorde_ty::solve_cpu::{Solver, Status, Tcx, World as SWorld};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::OnceLock;

struct Fx {
    d: Dump<'static>,
    w: SWorld,
    merged: OracleItems,
    names: HashMap<String, Vec<u32>>,
}

// The Dump caches paths in a RefCell; the tests run one at a time (`--test-threads=1`) and the fixture is read-only.
unsafe impl Sync for Fx {}
unsafe impl Send for Fx {}

fn inst_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/oracle/inst")
}

fn fixture() -> &'static Fx {
    static FX: OnceLock<Fx> = OnceLock::new();
    FX.get_or_init(|| {
        let w: &'static World = Box::leak(Box::new(World::new(stdgraph::std_graph(None)).unwrap()));
        let l: &'static Lowered = Box::leak(Box::new(w.lower().unwrap()));
        let strip = format!("{}/", stdgraph::library_dir().parent().unwrap().display());
        let probe = Dump::new(&w.corpus, &w.r, l, Default::default());
        let mut overrides = HashMap::new();
        let mut merged = OracleItems::parse("");
        for krate in ["core", "alloc", "std"] {
            let Ok(text) = std::fs::read_to_string(inst_dir().join(krate).join("items.txt")) else { continue };
            let items = OracleItems::parse(&text);
            let k = w.corpus.specs.iter().position(|c| c.name == krate).unwrap() as u32;
            overrides.extend(probe.join_paths(&items, k, &strip));
            merged.macro_made.extend(items.macro_made);
        }
        let d = Dump::new(&w.corpus, &w.r, l, overrides);
        let t = std::time::Instant::now();
        let sw = SWorld::build(&d);
        eprintln!(
            "solver world: {:.0} ms ({} impls, {} defs)",
            t.elapsed().as_secs_f64() * 1e3,
            sw.impls.len(),
            sw.defs.len()
        );
        let mut names: HashMap<String, Vec<u32>> = HashMap::new();
        for def in &d.defs {
            if def.node != u32::MAX && def.kind != concorde_resolve::consts::dk::MACRO {
                names.entry(d.path(def.id)).or_default().push(def.id);
            }
        }
        Fx { d, w: sw, merged, names }
    })
}

fn tcx(fx: &Fx) -> Tcx {
    let il = &fx.d.l.interner;
    Tcx::from_view(il.view(), il.pool_words())
}

fn def(fx: &Fx, path: &str) -> u32 {
    let v = fx.names.get(path).unwrap_or_else(|| panic!("no def {path}"));
    v.iter().copied().min_by_key(|&d| fx.w.kind(d)).unwrap()
}

fn adt(fx: &Fx, t: &mut Tcx, path: &str, args: &[u32]) -> u32 {
    t.adt(def(fx, path), args)
}

fn vec_of(fx: &Fx, t: &mut Tcx, elem: u32) -> u32 {
    let g = adt(fx, t, "alloc::alloc::Global", &[]);
    adt(fx, t, "alloc::vec::Vec", &[elem, g])
}

const U8: u32 = concorde_ty::consts::ty::UINT0;

#[test]
fn tcx_flags_are_consistent() {
    let fx = fixture();
    let t = tcx(fx);
    assert_eq!(t.flag_fixups_left(), 0, "one pass of flag fix-up was not enough");
}

#[test]
fn unit_goals() {
    // Items made by macros (derives, `impl_clone!`, `add_impl!`) are not in the header arena yet, so the goals here
    // use impls written out in the library sources.
    let fx = fixture();
    let mut t = tcx(fx);
    let string = adt(fx, &mut t, "alloc::string::String", &[]);
    let vec_u8 = vec_of(fx, &mut t, U8);
    let mut s = Solver::new(&fx.w, t);
    let display = def(fx, "core::fmt::Display");
    assert!(s.eval(display, &[string], 0).ans.ok());
    assert_eq!(s.eval(display, &[vec_u8], 0).ans.status, Status::No);
    // Projection through an impl: `<Vec<u8> as IntoIterator>::Item == u8`.
    let into_iter = def(fx, "core::iter::traits::collect::IntoIterator");
    let item = def(fx, "core::iter::traits::collect::IntoIterator::Item");
    assert!(s.select(into_iter, &[vec_u8], 0).ans.ok());
    assert_eq!(s.project(item, &[vec_u8], 0).ans.term, U8);
    // `Sized` and `Pointee` are builtin; `str: Sized` does not hold.
    let sized = def(fx, "core::marker::Sized");
    assert!(s.eval(sized, &[vec_u8], 0).ans.ok());
    assert_eq!(s.eval(sized, &[concorde_ty::consts::ty::STR], 0).ans.status, Status::No);
    // An inference variable as the self type is ambiguous; in an argument position the only impl binds it.
    let v0 = s.tcx.infer(0, 0);
    assert_eq!(s.select(display, &[v0], 0).ans.status, Status::Ambig);
    let add = def(fx, "core::ops::arith::Add");
    let sol = s.select(add, &[string, v0], 0);
    let str_ref = s.tcx.mk(concorde_ty::consts::tk::REF, concorde_ty::consts::ty::STR, 0);
    println!("String: Add<?0>: {:?} binds {:?}", sol.ans.status, s.bindings(&sol));
    assert!(sol.ans.ok());
    assert_eq!(s.bindings(&sol), vec![(0, str_ref)]);
    println!("{}", s.stats.report());
}

#[test]
fn auto_trait_send_sync_on_std() {
    use concorde_ty::consts::tk;
    let fx = fixture();
    let mut t = tcx(fx);
    let send = def(fx, "core::marker::Send");
    let sync = def(fx, "core::marker::Sync");
    let display = def(fx, "core::fmt::Display");
    let global = adt(fx, &mut t, "alloc::alloc::Global", &[]);
    let string = adt(fx, &mut t, "alloc::string::String", &[]);
    let rc_u8 = adt(fx, &mut t, "alloc::rc::Rc", &[U8, global]);
    let arc_u8 = adt(fx, &mut t, "alloc::sync::Arc", &[U8, global]);
    let arc_rc = adt(fx, &mut t, "alloc::sync::Arc", &[rc_u8, global]);
    let refcell_u8 = adt(fx, &mut t, "core::cell::RefCell", &[U8]);
    let arc_refcell = adt(fx, &mut t, "alloc::sync::Arc", &[refcell_u8, global]);
    let vec_u8 = vec_of(fx, &mut t, U8);
    let vec_rc = vec_of(fx, &mut t, rc_u8);
    let ptr_u8 = t.mk(tk::PTR_CONST, U8, 0);
    let ptr_mut_u8 = t.mk(tk::PTR_MUT, U8, 0);
    let ref_u8 = t.mk(tk::REF, U8, 0);
    let ref_refcell = t.mk(tk::REF, refcell_u8, 0);
    let ref_mut_u8 = t.mk(tk::REF_MUT, U8, 0);
    let ref_mut_rc = t.mk(tk::REF_MUT, rc_u8, 0);
    let dyn_disp = {
        let l = t.intern_list(&[display, 0, 0, 0]);
        t.mk(tk::DYN, l, 0)
    };
    let dyn_disp_send = {
        let l = t.intern_list(&[display, 1, send, 0, 0]);
        t.mk(tk::DYN, l, 0)
    };
    let box_dyn_disp = adt(fx, &mut t, "alloc::boxed::Box", &[dyn_disp, global]);
    let box_dyn_disp_send = adt(fx, &mut t, "alloc::boxed::Box", &[dyn_disp_send, global]);
    let mut s = Solver::new(&fx.w, t);

    for (name, ty, want_send, want_sync) in [
        ("u8", U8, Status::Ok, Status::Ok),
        ("String", string, Status::Ok, Status::Ok),
        ("Vec<u8>", vec_u8, Status::Ok, Status::Ok),
        ("Vec<Rc<u8>>", vec_rc, Status::No, Status::No),
        ("Rc<u8>", rc_u8, Status::No, Status::No),
        ("Arc<u8>", arc_u8, Status::Ok, Status::Ok),
        ("Arc<Rc<u8>>", arc_rc, Status::No, Status::No),
        ("RefCell<u8>", refcell_u8, Status::Ok, Status::No),
        ("Arc<RefCell<u8>>", arc_refcell, Status::No, Status::No),
        ("*const u8", ptr_u8, Status::No, Status::No),
        ("*mut u8", ptr_mut_u8, Status::No, Status::No),
        ("&u8", ref_u8, Status::Ok, Status::Ok),
        ("&RefCell<u8>", ref_refcell, Status::No, Status::No),
        ("&mut u8", ref_mut_u8, Status::Ok, Status::Ok),
        ("&mut Rc<u8>", ref_mut_rc, Status::No, Status::No),
        ("dyn Display", dyn_disp, Status::No, Status::No),
        ("dyn Display + Send", dyn_disp_send, Status::Ok, Status::No),
        ("Box<dyn Display>", box_dyn_disp, Status::No, Status::No),
        ("Box<dyn Display + Send>", box_dyn_disp_send, Status::Ok, Status::No),
    ] {
        assert_eq!(s.eval(send, &[ty], 0).ans.status, want_send, "{name}: Send");
        assert_eq!(s.eval(sync, &[ty], 0).ans.status, want_sync, "{name}: Sync");
    }
}

#[test]
fn budget_reports_overflow_instead_of_looping() {
    let fx = fixture();
    let mut s = Solver::new(&fx.w, tcx(fx));
    s.cfg.step_budget = 3;
    let clone = def(fx, "core::iter::traits::collect::IntoIterator");
    let vec_u8 = vec_of(fx, &mut s.tcx, U8);
    let sol = s.eval(clone, &[vec_u8], 0);
    assert_eq!(sol.ans.status, Status::Err);
    assert_eq!(s.stats.overflows, 1);
}

fn records() -> Vec<Rec> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut dirs: Vec<_> =
        std::fs::read_dir(inst_dir()).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    dirs.sort();
    for d in dirs {
        if let Ok(t) = std::fs::read_to_string(d.join("instances.txt")) {
            for r in parse_records(&t) {
                if seen.insert(r.clone()) {
                    out.push(r);
                }
            }
        }
    }
    out
}

#[test]
fn solver_agrees_with_rustc() {
    let recs = records();
    if recs.is_empty() {
        eprintln!("skipping: no oracle instances (crates/concorde-oracle/instances.sh)");
        return;
    }
    let fx = fixture();
    let mut h = Harness::new(&fx.d, &fx.w, &fx.merged);
    let t0 = std::time::Instant::now();
    let (rep, timing) = h.run(&recs).unwrap();
    println!("{} distinct records, {:.2} s ({timing:?})\n{}", recs.len(), t0.elapsed().as_secs_f64(), rep.print());
    println!("{}", h.s.stats.report());
    let mut miss: Vec<_> = h.missing.iter().collect();
    miss.sort_by(|a, b| b.1.cmp(a.1));
    println!("unresolved adt paths ({}):", miss.len());
    for (p, n) in miss.iter().take(15) {
        println!("  {n:5} {p}");
    }
    assert_eq!(h.s.stats.overflows, 0, "a root goal ran out of budget");
}

/// Goals per second: the harvested goals solved cold (empty cache), again warm, and on all cores with one solver per
/// worker (each worker has its own copy of the interner and its own goal cache, no sharing).
#[test]
fn throughput() {
    let recs = records();
    if recs.is_empty() {
        return;
    }
    let fx = fixture();
    let mut h = Harness::new(&fx.d, &fx.w, &fx.merged);
    h.run(&recs).unwrap();
    let goals = h.solved.clone();
    let base = h.s.tcx.clone();
    let run = |s: &mut Solver, gs: &[(u8, u32, Vec<u32>)]| {
        for (kind, def, args) in gs {
            match kind {
                1 => drop(s.select(*def, args, 0)),
                2 => drop(s.project(*def, args, 0)),
                _ => drop(s.resolve_instance(*def, args, 0)),
            }
        }
    };
    let mut s = Solver::new(&fx.w, base.clone());
    let t = std::time::Instant::now();
    run(&mut s, &goals);
    let cold = t.elapsed().as_secs_f64();
    let cold_stats = s.stats.clone();
    let t = std::time::Instant::now();
    run(&mut s, &goals);
    let warm = t.elapsed().as_secs_f64();
    println!(
        "{} root goals: cold {:.1} ms ({:.2} M goals/s, {} goal nodes, {:.0} k steps, child-lookup hit rate {:.1}%), warm {:.1} ms ({:.1} M/s)",
        goals.len(),
        cold * 1e3,
        goals.len() as f64 / cold / 1e6,
        cold_stats.goals,
        cold_stats.steps as f64 / 1e3,
        100.0 * cold_stats.hit_rate(),
        warm * 1e3,
        goals.len() as f64 / warm / 1e6
    );
    println!("{}", cold_stats.report());
    // All cores: every worker solves every goal (a stress of independent solvers), then a split of one workload.
    let pool = concorde_cpu::Pool::new(std::thread::available_parallelism().map_or(4, |n| n.get()).min(16));
    let n = pool.threads();
    let reps = 20usize;
    let t = std::time::Instant::now();
    pool.run(&|_| {
        let mut s = Solver::new(&fx.w, base.clone());
        for _ in 0..reps {
            s.cache_clear();
            run(&mut s, &goals);
        }
    });
    let par = t.elapsed().as_secs_f64();
    println!(
        "{n} workers x {reps} cold passes: {:.0} ms, {:.2} M goals/s total ({:.2} M/s per worker, includes one interner copy per worker)",
        par * 1e3,
        (n * reps * goals.len()) as f64 / par / 1e6,
        (reps * goals.len()) as f64 / par / 1e6
    );
}

/// `&mut &mut .. IntoIter<u8>: Iterator` goes through `impl<I: Iterator + ?Sized> Iterator for &mut I` once per
/// reference: a chain of nested goals as deep as the type. Depth 100 is solved (measuring queue and rounds), depth 5000 reports the depth
/// limit instead of looping or overflowing the stack.
#[test]
fn deep_goal_chains() {
    let fx = fixture();
    let display = def(fx, "core::iter::traits::iterator::Iterator");
    let mut s = Solver::new(&fx.w, tcx(fx));
    let g = adt(fx, &mut s.tcx, "alloc::alloc::Global", &[]);
    let mut t = adt(fx, &mut s.tcx, "alloc::vec::into_iter::IntoIter", &[U8, g]);
    for depth in 1..=100 {
        t = s.tcx.mk(concorde_ty::consts::tk::REF_MUT, t, 0);
        if depth == 100 {
            let sol = s.eval(display, &[t], 0);
            assert!(sol.ans.ok(), "{:?}", sol.ans);
            println!("depth 100: {}", s.stats.report());
            assert!(s.stats.quantile(2, 1.0) >= 100 && s.stats.quantile(1, 1.0) >= 100);
        }
    }
    for _ in 0..5000 {
        t = s.tcx.mk(concorde_ty::consts::tk::REF_MUT, t, 0);
    }
    let sol = s.eval(display, &[t], 0);
    assert_ne!(sol.ans.status, Status::Ok);
    assert!(s.stats.depth_overflows > 0 || s.stats.overflows > 0);
    println!(
        "depth 5100: status {:?} why {:?}; depth-overflows {}",
        sol.ans.status, sol.ans.why, s.stats.depth_overflows
    );
}
