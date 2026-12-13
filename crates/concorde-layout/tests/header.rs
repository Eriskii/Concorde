//! The layout engine on concorde-ty's own types: the std graph is loaded and lowered (the proven GPU front half, once
//! per process; run with `--test-threads=1`), oracle type texts are parsed into the CPU interner, and the layouts
//! are computed from T1's field types, substituted and normalized by the CPU solver, then compared with rustc's.
//! Types the front end cannot supply yet (macro-made ADTs, `dyn`, ...) are reported as blocked, by reason.

use concorde_layout::compare::Report;
use concorde_layout::fed::{Rec, parse_records};
use concorde_layout::print::layout_fields;
use concorde_layout::{HeaderCx, LayoutCx};
use concorde_resolve::harness::{CrateSpec, stdgraph};
use concorde_ty::dump::Dump;
use concorde_ty::harness::World;
use concorde_ty::solve_cpu::World as SWorld;
use concorde_ty::solve_cpu::oracle::parse::{Ast, Parser};
use concorde_ty::solve_cpu::oracle::{PathMap, Rec as IRec};
use concorde_ty::solve_cpu::tcx::FxMap;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Instant;

fn tripped() -> bool {
    std::path::Path::new(&std::env::temp_dir()).join("concorde-gpu.tripped").exists()
}

/// The union of every dump's records, and the keys of each dump.
type Dumps = (BTreeMap<String, Rec>, Vec<(String, Vec<String>)>);

fn all_records() -> Dumps {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/oracle/layout");
    let (mut all, mut per) = (BTreeMap::new(), Vec::new());
    if let Ok(rd) = std::fs::read_dir(&dir) {
        let mut names: Vec<_> = rd.flatten().map(|e| e.path()).collect();
        names.sort();
        for p in names {
            if let Ok(t) = std::fs::read_to_string(p.join("layout.txt")) {
                let recs = parse_records(&t);
                let mut keys: Vec<String> = recs.keys().cloned().collect();
                keys.sort();
                per.push((p.file_name().unwrap().to_string_lossy().to_string(), keys));
                for (k, v) in recs {
                    all.entry(k).or_insert(v);
                }
            }
        }
    }
    (all, per)
}

#[test]
fn header_matches_rustc() {
    if tripped() {
        panic!("the GPU tripwire file exists: stop and report");
    }
    let (recs, per) = all_records();
    if recs.is_empty() {
        eprintln!("skipping: no oracle layout dumps (crates/concorde-oracle/layout.sh)");
        return;
    }
    let t0 = Instant::now();
    // std plus every single-file example as its own crate (their ADTs and closures are in the oracle's records).
    let mut specs = stdgraph::std_graph(None);
    let dep = |n: &str, specs: &[CrateSpec]| (n.to_string(), specs.iter().position(|c| c.name == n).unwrap());
    let deps = vec![dep("std", &specs), dep("core", &specs), dep("alloc", &specs)];
    let ex_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let mut stems: Vec<String> = std::fs::read_dir(&ex_dir)
        .unwrap()
        .flatten()
        .filter_map(|e| {
            e.path()
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .filter(|_| e.path().extension().is_some_and(|x| x == "rs"))
        })
        .collect();
    stems.sort();
    if std::env::var_os("LAYOUT_NO_EXAMPLES").is_none() {
        for stem in &stems {
            specs.push(CrateSpec {
                name: stem.clone(),
                root: ex_dir.join(format!("{stem}.rs")),
                edition: 2024,
                deps: deps.clone(),
                features: vec![],
                cfgs: vec![],
                debug_assertions: true,
                no_core: false,
                no_std: false,
            });
        }
    }
    let w: &'static World = Box::leak(Box::new(World::new(specs).unwrap()));
    let l: &'static concorde_ty::Lowered = Box::leak(Box::new(w.lower().unwrap()));
    let d = Dump::new(&w.corpus, &w.r, l, Default::default());
    let sw = SWorld::build(&d);
    println!("front half (GPU, std graph) + solver world: {:.2}s", t0.elapsed().as_secs_f64());

    // Closure keys become stand-in defs with their captures.
    let closures: Vec<IRec> = recs
        .iter()
        .filter(|(k, _)| k.starts_with("{closure "))
        .map(|(k, r)| IRec {
            tag: "closure".into(),
            key: k.clone(),
            fields: vec![
                ("kind".into(), r.get("kind").to_string()),
                ("sig".into(), r.get("sig").to_string()),
                ("upvars".into(), r.get("upvars").to_string()),
            ],
        })
        .collect();
    let mut paths = PathMap::new(&d);
    paths.add_closures(&closures);

    let mut h = HeaderCx::new(&d, &sw);
    // Parse every key (not pattern types) into the CPU interner.
    let t1 = Instant::now();
    let mut ast = Ast::default();
    let mut roots: Vec<(String, usize)> = Vec::new();
    let mut unparsed: Vec<(String, String)> = Vec::new();
    for k in recs.keys().filter(|k| !k.starts_with("{pattern ")) {
        let mut p = Parser::new(k, &paths, &mut ast);
        match p.ty() {
            Ok(n) if p.at_end() => roots.push((k.clone(), n)),
            Ok(_) => unparsed.push((k.clone(), "trailing text".into())),
            Err(e) => unparsed.push((k.clone(), e)),
        }
    }
    if std::env::var_os("LAYOUT_MISSING").is_some() {
        let mut m: Vec<_> = ast.missing.iter().collect();
        m.sort_by_key(|(k, n)| (std::cmp::Reverse(**n), (*k).clone()));
        for (k, n) in m.iter().take(60) {
            println!("missing {n:>5} {k}");
        }
        println!("missing: {} distinct ADT paths", m.len());
    }
    let idx: Vec<usize> = roots.iter().map(|r| r.1).collect();
    let ids = ast.build(h.tcx(), &idx).unwrap();
    let mut memo = HashMap::new();
    println!("parsed {} types into the interner in {:.2}s", ids.len(), t1.elapsed().as_secs_f64());

    let mut keyed: Vec<(&String, u32)> = Vec::new();
    let mut parse_blocked: Vec<(&String, String)> = Vec::new();
    for ((k, n), id) in roots.iter().zip(&ids) {
        if *id == u32::MAX {
            parse_blocked.push((k, ast.bad(*n, &mut memo).unwrap_or("unsupported").to_string()));
        } else {
            keyed.push((k, *id));
        }
    }
    let mut cx = LayoutCx::new(h);
    let mut rep = Report::default();
    for (k, why) in &parse_blocked {
        rep.blocked(k, &format!("not parsed: {why}"));
    }
    let mut why_parse: FxMap<&String, String> = FxMap::default();
    for (k, w) in parse_blocked.iter().map(|(k, w)| (*k, w.clone())).chain(unparsed.iter().map(|(k, w)| (k, w.clone())))
    {
        why_parse.insert(k, w);
    }
    let mut ids: FxMap<&String, u32> = FxMap::default();
    for (k, id) in &keyed {
        ids.insert(*k, *id);
    }
    for (k, why) in &unparsed {
        rep.blocked(k, &format!("not parsed: {why}"));
    }
    // Cold run over everything that parsed.
    let t2 = Instant::now();
    let mut ours: Vec<(&String, Result<concorde_layout::L, concorde_layout::LayoutError>)> = Vec::new();
    for (k, id) in &keyed {
        ours.push((k, cx.layout_of(*id)));
    }
    let cold = t2.elapsed().as_secs_f64();
    let n_ok = ours.iter().filter(|(_, r)| r.is_ok()).count();
    for (k, r) in &ours {
        match r {
            Ok(lay) => rep.ok(k, &layout_fields(lay), &recs[*k]),
            Err(e) => rep.blocked(k, &e.to_string()),
        }
    }
    println!(
        "layout_of, cold, all {} parsed types ({} with a layout) in {:.1} ms = {:.0} layouts/s (substitution + normalization included; {} normalizations)",
        keyed.len(),
        n_ok,
        cold * 1e3,
        n_ok as f64 / cold,
        cx.tcx.stats.normalizations
    );
    rep.print("header mode vs rustc, all dumps (union of distinct types)");
    // Per dump: how much of each oracle dump the front end supports.
    for (name, keys) in &per {
        let mut r = Report::default();
        for k in keys.iter().filter(|k| !k.starts_with("{pattern ")) {
            match ids.get(k).map(|&id| cx.layout_of(id)) {
                Some(Ok(l)) => r.ok(k, &layout_fields(&l), &recs[k]),
                Some(Err(e)) => r.blocked(k, &e.to_string()),
                None => r.blocked(k, &format!("not parsed: {}", why_parse.get(k).map(|s| s.as_str()).unwrap_or("?"))),
            }
        }
        let blocked: usize = r.blocked.values().map(|b| b.0).sum();
        if name == "hello" {
            r.print("hello (whole-program std mono set)");
        }
        println!(
            "   {name:<40} {:>6} types  {:>6} computed  {:>6} exact  {:>6} blocked",
            r.total + blocked,
            r.total,
            r.exact,
            blocked
        );
    }
    // Timing on one program's types (hello world: the whole-program std mono set), cold and warm.
    if let Some((_, keys)) = per.iter().find(|(n, _)| n == "hello") {
        let hello: Vec<u32> = keys.iter().filter_map(|k| ids.get(k).copied()).collect();
        for round in ["cold", "warm"] {
            if round == "cold" {
                cx.clear_cache();
                cx.tcx.forget();
            }
            let t = Instant::now();
            let n = hello.iter().filter(|&&id| cx.layout_of(id).is_ok()).count();
            let s = t.elapsed().as_secs_f64();
            println!(
                "hello world ({} types, {n} with a layout), {round}: {:.2} ms = {:.0} layouts/s",
                hello.len(),
                s * 1e3,
                n as f64 / s
            );
        }
    }
    println!("{} layouts in the TyId-keyed cache", cx.cache_len());
    if std::env::var_os("LAYOUT_ERROR_FIELDS").is_some() {
        for (path, v, f, text) in cx.tcx.error_fields() {
            println!("errfield {path} v{v} f{f}: {text}");
        }
    }
    let mism: usize = rep.mismatches.values().map(|m| m.0).sum();
    assert_eq!(mism, 0, "layouts differ from rustc's");
}
