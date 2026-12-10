//! The hybrid checker (`gpu::driver`) against `exec::run` on bodies of core: with the kernels' CPU twin, and with the
//! Metal kernels when `CONCORDE_CHECK_GPU=1`. Every body's result must be identical. Needs `CONCORDE_CHECK_ORACLE`
//! (see `tests/oracle.rs`, it only selects the bodies). Uses the GPU front half: run with `--test-threads=1`.

use concorde_check::gpu::{driver::Twin, flat::Statics, metal::Metal, run};
use concorde_check::{cx::Lang, exec, oracle, prep};
use concorde_front::{Options, run as front};
use std::time::Instant;

#[test]
fn hybrid_matches_the_cpu_checker() {
    let Some(dir) = std::env::var_os("CONCORDE_CHECK_ORACLE").map(std::path::PathBuf::from) else {
        eprintln!("skipping: set CONCORDE_CHECK_ORACLE to a directory with core's typeck.txt and items.txt");
        return;
    };
    std::thread::Builder::new().stack_size(512 << 20).spawn(move || body(dir)).unwrap().join().unwrap();
}

fn body(dir: std::path::PathBuf) {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let strip = format!("{sysroot}/lib/rustlib/src/rust/");
    let typeck = std::fs::read_to_string(dir.join("typeck.txt")).unwrap();
    let items = std::fs::read_to_string(dir.join("items.txt")).unwrap().replace("library/core/src/../../", "library/");
    let mut sel = oracle::select(&typeck, 400);
    sel.retain(|x| !x.0.starts_with("core::core_arch::") && !x.0.starts_with("core::simd::"));
    sel.sort();
    let want: Vec<String> = sel.iter().map(|x| x.0.clone()).collect();
    let mut opts = Options::new(format!("{sysroot}/lib/rustlib/src/rust/library"));
    opts.lazy = false;
    opts.bodies = true;
    let mut world = front(&opts, Instant::now()).expect("front").into_world().expect("world");
    let p = prep::prepare(&mut world, &[("core", items, strip.clone())], &[strip], &want).expect("prepare");
    drop(world);
    let cpu = exec::run(&p.facts, &p.sworld, &p.tcx, &p.bodies, 1, 4000, 64);
    let lang = Lang::new(&p.facts);
    let st = Statics::new(&p.facts, &p.sworld, &lang);
    let e = run::Env { f: &p.facts, w: &p.sworld, tcx: &p.tcx, lang: &lang, st: &st, bodies: &p.bodies };
    let (twin, rec) = run::run(&e, 1, 4000, 64, &|| Twin);
    println!("{} bodies; twin: {}", p.bodies.len(), rec.report());
    let d = run::diff(&cpu.results, &twin.results);
    for &i in d.iter().take(5) {
        println!("differs: {}\n  cpu  {:?}\n  twin {:?}", p.body_paths[i], cpu.results[i], twin.results[i]);
    }
    assert!(p.bodies.len() > 1000, "only {} bodies", p.bodies.len());
    assert!(d.is_empty(), "{} bodies differ between the twin and exec::run", d.len());
    if std::env::var_os("CONCORDE_CHECK_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping the Metal backend: set CONCORDE_CHECK_GPU=1 (and CONCORDE_GPU_MAX_MS=100 for first runs)");
        return;
    }
    let (gpu, rec) = run::run(&e, 1, 4000, 64, &|| Metal::new(&p.tcx, &st, true).expect("Metal backend"));
    println!("metal: {}", rec.report());
    let d = run::diff(&cpu.results, &gpu.results);
    assert_eq!(rec.verify[1], 0, "{} item records differ between the GPU and the twin", rec.verify[1]);
    assert_eq!(rec.verify[3], 0, "{} drains differ between the GPU and the twin", rec.verify[3]);
    assert!(rec.verify[0] > 10_000, "only {} item records verified", rec.verify[0]);
    assert!(d.is_empty(), "{} bodies differ between the GPU checker and exec::run", d.len());
}
