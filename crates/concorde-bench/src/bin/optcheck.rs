//! optcheck: do Concorde's optimized programs behave like rustc's?
//!
//!     cargo run --release -p concorde-bench --bin optcheck -- [--modes O2,O3] [--targets arm64,x64]
//!         [--sets m1,m2,..] [--seeds 5024:5048] [--jobs 5] [--concorde PATH]
//!
//! `gates.sh` builds the test programs unoptimized. This builds the same programs (`tests/m1`..`m12`) and the fuzzer's
//! with the optimizer on, by both compilers at the same level, and compares what they print. The parts are independent
//! and run `--jobs` at a time (Concorde's GPU stages still queue on the GPU lock). `x64` is x86_64-apple-darwin under
//! Rosetta; `linux-arm64` and `linux-x64` run their programs in a Linux VM (`Target::new`). The set `lib` calls a shared
//! and a static library from C (`libs::check`), and `cargo` builds a cargo project (`project::check`). One line per part;
//! exits 1 if any failed.
use std::process::{Command, exit};
use std::time::Instant;

use concorde_bench::*;

struct Part {
    name: String,
    mode: String,
    target: String,
    /// The Python runner and its arguments; empty for the sets `lib` and `cargo`.
    script: &'static str,
    args: Vec<String>,
}

fn main() {
    only_args(&["--concorde", "--modes", "--targets", "--sets", "--seeds", "--jobs"], &[]);
    let (root, path) = (root(), tool_path());
    let out = root.join("target/optcheck");
    std::fs::create_dir_all(&out).expect("the output directory");
    let concorde = arg("--concorde", &root.join("target/release/concorde").display().to_string());
    let (modes, targets) = (arg("--modes", "O2,O3"), arg("--targets", "arm64,x64"));
    let sets = arg("--sets", "m1,m2,m3,m4,m5,m6,m7,m8,m10,m11,m12,lib,cargo,fuzz");
    let seeds = arg("--seeds", "5024:5048");
    let mut parts = vec![];
    for mode in modes.split(',') {
        for target in targets.split(',') {
            for set in sets.split(',') {
                let mut add = |tag: String, script, args: Vec<String>| {
                    let name = format!("{target}-{mode}-{tag}");
                    let dir = out.join(&name).display().to_string();
                    let args = args.into_iter().chain(["--out".into(), dir]).collect();
                    parts.push(Part { name, mode: mode.into(), target: target.into(), script, args });
                };
                let runner = "crates/concorde-driver/tests/run_m1.py";
                match set {
                    // NEON and SVE programs.
                    "m5" if target != "arm64" => {}
                    "lib" => add("lib".into(), "", vec![]),
                    // (cargo knows no levels above 3.)
                    "cargo" if !["O0", "O1", "O2", "O3"].contains(&mode) => {}
                    "cargo" => add("cargo".into(), "", vec![]),
                    "fuzz" => {
                        let a = ["--seeds", &seeds, "--jobs", "2", "--quiet"].map(String::from).to_vec();
                        add("fuzz".into(), "crates/concorde-driver/tools/fuzz/fuzz.py", a);
                    }
                    // Several times the size of the others: four parts of it.
                    "m4" => {
                        let dir = std::fs::read_dir(root.join("crates/concorde-driver/tests/m4")).expect("tests/m4");
                        let mut names: Vec<String> =
                            dir.filter_map(|e| e.ok()?.file_name().into_string().ok()).collect();
                        names.retain(|n| n.ends_with(".rs"));
                        names.sort();
                        for i in 0..4 {
                            let mine = names.iter().skip(i).step_by(4).map(|n| n.trim_end_matches(".rs").to_string());
                            add(
                                format!("m4.{i}"),
                                runner,
                                ["--set".into(), "m4".into()].into_iter().chain(mine).collect(),
                            );
                        }
                    }
                    _ => add(set.into(), runner, vec!["--set".into(), set.into()]),
                }
            }
        }
    }
    let ok = parallel(arg("--jobs", "5").parse().expect("--jobs N"), &parts, |p| {
        if gpu_tripped() {
            println!("FAIL {:<16} not run: the GPU watchdog's file is set", p.name);
            return false;
        }
        let t = Instant::now();
        if p.script.is_empty() {
            let cargo = p.name.starts_with("cargo");
            let check = if cargo { project::check } else { libs::check };
            let r = check(&Target::new(&p.target), &p.mode, &concorde, &out.join(&p.name), &path);
            let _ = std::fs::write(out.join(format!("{}.log", p.name)), format!("{r:?}"));
            let (verdict, line) = match &r {
                Ok(()) => ("ok  ", if cargo { "the project works" } else { "both libraries work" }.to_string()),
                Err(e) => ("FAIL", e.replace('\n', " ")),
            };
            println!("{verdict} {:<16} {:>4} s  {line}", p.name, t.elapsed().as_secs());
            return r.is_ok();
        }
        let mut c = Command::new("python3");
        c.arg(root.join(p.script)).args(&p.args).env("PATH", &path);
        c.env("CONCORDE_TEST_OPT", &p.mode).env("CONCORDE_BIN", &concorde);
        no_gpu_for_superopt(&mut c, &p.mode);
        // Broken IR fails the build, also where the program would print the right thing by luck.
        c.env("CONCORDE_OPT_VERIFY", "1");
        let target = Target::new(&p.target);
        if target.triple != HOST {
            c.env("CONCORDE_TEST_TARGET", &target.triple);
        }
        if let Some(ssh) = &target.ssh {
            c.env("CONCORDE_TEST_SSH", ssh);
        }
        let (rc, text, err) = run(&mut c);
        let _ = std::fs::write(out.join(format!("{}.log", p.name)), format!("{text}{err}"));
        let fails: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("  FAIL ")?.split(' ').next()).collect();
        let passed = text.lines().find(|l| l.starts_with("passed "));
        let line = passed.map_or_else(|| tail(if text.trim().is_empty() { &err } else { &text }, 1), String::from);
        let good = rc == 0 && fails.is_empty() && (passed.is_none() || !line.starts_with("passed 0 "));
        let (verdict, secs) = (if good { "ok  " } else { "FAIL" }, t.elapsed().as_secs());
        println!("{verdict} {:<16} {secs:>4} s  {line} {}", p.name, fails.join(" "));
        good
    });
    let n = ok.iter().filter(|x| **x).count();
    println!("optcheck: {n} of {} parts passed (logs in {})", ok.len(), out.display());
    exit((n != ok.len() || gpu_tripped()) as i32);
}
