//! perf: how fast Concorde's optimized programs run, against rustc's builds of the same source.
//!
//!     cargo run --release -p concorde-bench --bin perf -- [--target TRIPLE] [--modes O2,O3,O4]
//!         [--files numeric,bytes,heap] [--kernels DIR] [--only KERNEL] [--concorde PATH] [--baseline FILE] [--save FILE]
//!     ... --bin perf -- --compile [--modes O0,O2,O3] [--concorde PATH]
//!
//! Builds every program of `kernels/` with `rustc -C opt-level=3` and with Concorde at each mode, checks that all print
//! the same checksums, runs them one after another and prints cycles and instructions relative to rustc's (below 1.00 is
//! better than rustc). `--baseline` also compares with what an earlier run `--save`d. `--compile` times Concorde's
//! builds instead (the best of 5 each, one after another). Exits 1 on a wrong checksum, a failed build or a crash.
//!
//! `--target` takes a triple or optcheck's name for it. arm64 is this Mac. x64 programs run under Rosetta, where a time
//! means something only relative to rustc's x86-64 build under Rosetta too. linux-arm64 programs run in colima's VM,
//! which has no cycle and instruction counters: the ratios are of times, so run it while the machine is quiet.
//! linux-x64 programs run under qemu: the checksums count, the times are the emulator's.
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, exit};
use std::time::{Duration, Instant};

use concorde_bench::*;

/// The programs of `kernels/`.
const FILES: &str = "numeric,bytes,heap,vector,loops";

/// Per kernel: nanoseconds, cycles, instructions of one call.
type Times = BTreeMap<String, [f64; 3]>;

fn times(text: &str) -> Vec<(String, [f64; 3])> {
    let line = |l: &str| {
        let mut w = l.strip_prefix("T ")?.split(' ');
        let k = w.next()?.to_string();
        let mut n = || w.next()?.parse::<f64>().ok();
        Some((k, [n()?, n()?, n()?]))
    };
    text.lines().filter_map(line).collect()
}

fn kernels() -> PathBuf {
    root().join(arg("--kernels", "crates/concorde-bench/kernels"))
}

fn build_rustc(file: &str, t: &Target, dir: &Path, path: &str) -> Result<PathBuf, String> {
    let target = &t.triple[..];
    let kernels = kernels();
    let (src, exe) = (kernels.join(format!("{file}.rs")), dir.join(format!("{file}.rustc")));
    let age = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    if age(&exe) > age(&src).max(age(&kernels.join("harness.rs"))) {
        return Ok(exe);
    }
    if target == HOST {
        let mut c = Command::new("rustc");
        c.env("PATH", path).args(["--edition", "2024", "-C", "opt-level=3", "-C", "codegen-units=1", "-A", "warnings"]);
        let (rc, _, err) = run(c.arg(&src).arg("-o").arg(&exe));
        return if rc == 0 { Ok(exe) } else { Err(tail(&err, 20)) };
    }
    // Another target: std built from the installed rust-src (`-Zbuild-std`, offline), so no target has to be installed.
    let pkg = dir.join("pkg");
    std::fs::create_dir_all(&pkg).map_err(|e| e.to_string())?;
    let mut toml = String::from("[package]\nname = \"perf\"\nversion = \"0.0.0\"\nedition = \"2024\"\n");
    toml += "[profile.release]\ncodegen-units = 1\n[workspace]\n";
    for f in arg("--files", FILES).split(',') {
        let _ = write!(toml, "[[bin]]\nname = \"{f}\"\npath = \"{}/{f}.rs\"\n", kernels.display());
    }
    std::fs::write(pkg.join("Cargo.toml"), toml).map_err(|e| e.to_string())?;
    let mut c = Command::new("cargo");
    c.current_dir(&pkg).env("PATH", path).env("RUSTC_BOOTSTRAP", "1").env("CARGO_BUILD_JOBS", "6");
    c.env("CARGO_TARGET_DIR", pkg.join("target"));
    if t.ssh.is_some() {
        let l = libs::LinuxLinker::new(t, dir, path)?;
        let flags = [
            format!("-Clinker={}", l.lld.display()),
            "-Clinker-flavor=ld.lld".into(),
            format!("-Lnative={}", l.lib.display()),
            format!("-Clink-arg={}", l.start.display()),
            format!("-Clink-arg=--dynamic-linker={}", l.loader),
        ];
        c.env("CARGO_ENCODED_RUSTFLAGS", flags.join("\x1f"));
    }
    c.args([
        "build",
        "--release",
        "--offline",
        "-q",
        "-Zbuild-std=std,panic_unwind",
        "--target",
        target,
        "--bin",
        file,
    ]);
    let (rc, _, err) = run(&mut c);
    if rc != 0 {
        return Err(tail(&err, 20));
    }
    std::fs::copy(pkg.join("target").join(target).join("release").join(file), &exe).map_err(|e| e.to_string())?;
    Ok(exe)
}

fn concorde_cmd(concorde: &str, file: &str, mode: &str, target: &str, exe: &Path) -> Command {
    let mut c = Command::new(concorde);
    c.arg("build").arg(kernels().join(format!("{file}.rs")));
    c.args(["--edition", "2024", &format!("-{mode}"), "-o"]).arg(exe);
    concorde_bench::no_gpu_for_superopt(&mut c, mode);
    if target != HOST {
        c.args(["--target", target]);
    }
    c
}

fn geomean(xs: &[f64]) -> f64 {
    (xs.iter().map(|x| x.ln()).sum::<f64>() / xs.len().max(1) as f64).exp()
}

/// `t` relative to `r`: by cycles where the counters work (programs of the host), else by time.
fn ratio(t: [f64; 3], r: [f64; 3]) -> f64 {
    if t[1] > 0.0 && r[1] > 0.0 { t[1] / r[1] } else { t[0] / r[0].max(1.0) }
}

fn compile_times(concorde: &str, modes: &[&str], files: &[&str], target: &str, dir: &Path) {
    println!("{:<10}{}", "build ms", files.iter().map(|f| format!("{f:>10}")).collect::<String>());
    for m in modes {
        let mut row = format!("-{m:<9}");
        for f in files {
            let best = (0..5).map(|_| {
                let t = Instant::now();
                let (rc, _, err) = run(&mut concorde_cmd(concorde, f, m, target, &dir.join("compile-time")));
                if rc != 0 {
                    println!("  FAIL build {f} -{m}: {}", tail(&err, 10));
                    exit(1);
                }
                t.elapsed().as_secs_f64() * 1e3
            });
            let _ = write!(row, "{:>10.0}", best.fold(f64::MAX, f64::min));
        }
        println!("{row}");
    }
}

fn main() {
    if gpu_tripped() {
        eprintln!("perf: the GPU watchdog's file is set: not running Concorde");
        exit(3);
    }
    let t = Target::new(&arg("--target", HOST));
    let target = &t.triple[..];
    let compile = has("--compile");
    let modes = arg("--modes", if compile { "O0,O2,O3" } else { "O2,O3" });
    let files = arg("--files", FILES);
    let concorde = arg("--concorde", &root().join("target/release/concorde").display().to_string());
    let dir = root().join("target/perf").join(target);
    std::fs::create_dir_all(&dir).expect("the output directory");
    let (modes, files): (Vec<&str>, Vec<&str>) = (modes.split(',').collect(), files.split(',').collect());
    if compile {
        return compile_times(&concorde, &modes, &files, target, &dir);
    }
    let path = tool_path();
    // (One cargo at a time off the host: the builds share a target directory.)
    let refs = parallel(if target == HOST { 3 } else { 1 }, &files, |f| build_rustc(f, &t, &dir, &path));
    let pairs: Vec<(&str, &str)> = files.iter().flat_map(|f| modes.iter().map(move |m| (*f, *m))).collect();
    let builds = parallel(4, &pairs, |(f, m)| {
        let exe = dir.join(format!("{f}.{m}"));
        let (rc, _, err) = run(&mut concorde_cmd(&concorde, f, m, target, &exe));
        if rc == 0 { Ok(exe) } else { Err(tail(&err, 10)) }
    });
    let only = arg("--only", "");
    let args = if only.is_empty() { vec![] } else { vec![&only[..]] };
    // (-1 over ssh: ssh itself did not start, which happens on this Mac.)
    let start = |exe: &Path| {
        let go = || run(&mut t.command(exe, &dir, &args, &[], Duration::from_secs(600)));
        let first = go();
        if first.0 == -1 && t.ssh.is_some() { go() } else { first }
    };
    let base: Times = match arg("--baseline", "").as_str() {
        "" => Times::new(),
        f => times(&std::fs::read_to_string(f).expect("the baseline file")).into_iter().collect(),
    };
    let (mut save, mut bad) = (String::new(), false);
    let mut all: Vec<(Vec<f64>, Vec<f64>)> = vec![(vec![], vec![]); modes.len()];
    let vs = if base.is_empty() { "" } else { "  vs base" };
    // Without counters (programs that run in Linux) the ratios are of times, and there is no column of instructions.
    let (unit, insn) = if t.ssh.is_none() { ("cyc", "   insn") } else { ("time", "") };
    println!(
        "{:<16}{:>10}{}",
        "kernel",
        "rustc ns",
        modes.iter().map(|m| format!("{:>10}{insn}{vs}", format!("{m} {unit}"))).collect::<String>()
    );
    for (fi, f) in files.iter().enumerate() {
        let (want, reference) = match &refs[fi] {
            Ok(exe) => {
                let (rc, out, err) = start(exe);
                if rc != 0 {
                    println!("  FAIL run rustc {f}: exit {rc}: {}", tail(&err, 5));
                    bad = true;
                    continue;
                }
                (out, times(&err))
            }
            Err(e) => {
                println!("  FAIL rustc {f}: {e}");
                bad = true;
                continue;
            }
        };
        let mut got: Vec<Times> = vec![];
        for (mi, m) in modes.iter().enumerate() {
            let (rc, out, err) = match &builds[fi * modes.len() + mi] {
                Ok(exe) => start(exe),
                Err(e) => {
                    println!("  FAIL build {f} -{m}: {e}");
                    bad = true;
                    got.push(Times::new());
                    continue;
                }
            };
            if rc != 0 || out != want {
                let wrong: Vec<&str> = out.lines().zip(want.lines()).filter(|(a, b)| a != b).map(|(a, _)| a).collect();
                println!("  FAIL run {f} -{m}: exit {rc}, wrong: {wrong:?}");
                bad = true;
            }
            got.push(times(&err).into_iter().collect());
        }
        for (k, r) in &reference {
            let mut row = format!("{k:<16}{:>10.0}", r[0]);
            for (mi, m) in modes.iter().enumerate() {
                let Some(&t) = got[mi].get(k) else {
                    row += if insn.is_empty() { "         -" } else { "         -      -" };
                    continue;
                };
                let x = ratio(t, *r);
                all[mi].0.push(x);
                let _ = write!(row, "{x:>10.2}");
                if !insn.is_empty() {
                    let _ = write!(row, "{:>7.2}", if r[2] > 0.0 { t[2] / r[2] } else { 0.0 });
                }
                let _ = writeln!(save, "T {m}/{k} {} {} {}", t[0], t[1], t[2]);
                if let Some(&b) = base.get(&format!("{m}/{k}")) {
                    all[mi].1.push(ratio(t, b));
                    let _ = write!(row, "{:>9.2}", ratio(t, b));
                }
            }
            println!("{row}");
        }
    }
    for (m, (r, b)) in modes.iter().zip(&all) {
        let (faster, worst) = (r.iter().filter(|x| **x < 0.99).count(), r.iter().copied().fold(0.0, f64::max));
        print!(
            "{target} -{m}: {:.3}x rustc -O3 over {} kernels, faster on {faster}, worst {worst:.2}x",
            geomean(r),
            r.len()
        );
        println!("{}", if b.is_empty() { String::new() } else { format!(" | {:.3}x the baseline", geomean(b)) });
    }
    let to = arg("--save", "");
    if !to.is_empty() {
        std::fs::write(to, save).expect("the --save file");
    }
    exit((bad || gpu_tripped()) as i32);
}
