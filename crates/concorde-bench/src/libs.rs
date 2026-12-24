//! Linking and running what Concorde builds as a library (optcheck's set `lib`), and linking Linux programs on this Mac.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use crate::{HOST, Target, no_gpu_for_superopt, root, run, run_for, tail};

/// How long one build may take, waiting for the GPU included, and one program.
const BUILD_TIME: Duration = Duration::from_secs(300);
const RUN_TIME: Duration = Duration::from_secs(60);

/// Maps a Concorde mode (`O0`..`O4`, `Os`, `Oz`) to a valid `rustc -C opt-level=...` value (`O4`+ -> `3`).
fn rustc_opt_level(mode: &str) -> &str {
    let lvl = mode.trim_start_matches('O');
    if lvl.parse::<u32>().is_ok_and(|n| n >= 4) { "3" } else { lvl }
}

fn ok((rc, out, err): (i32, String, String)) -> Result<String, String> {
    if rc == 0 { Ok(out) } else { Err(format!("exit {rc}: {}", tail(&format!("{out}{err}"), 10))) }
}

/// What it takes to link programs for a Linux target here: the toolchain's `rust-lld`, the C libraries of the machine
/// that runs them, and an entry point (`start.S`), since that machine has no C toolchain.
pub struct LinuxLinker {
    pub lld: PathBuf,
    /// The folder with the C libraries, as `lib<name>.so`.
    pub lib: PathBuf,
    pub start: PathBuf,
    pub loader: &'static str,
}

impl LinuxLinker {
    /// Makes the files in `dir/lib` (the C libraries are copied there once). `path`: a `PATH` with `rustc`.
    pub fn new(t: &Target, dir: &Path, path: &str) -> Result<LinuxLinker, String> {
        let sysroot = ok(run(Command::new("rustc").env("PATH", path).args(["--print", "sysroot"])))?;
        let lib = dir.join("lib");
        std::fs::create_dir_all(&lib).map_err(|e| e.to_string())?;
        let (src, start) = (lib.join("start.S"), lib.join("start.o"));
        std::fs::write(&src, include_str!("start.S")).map_err(|e| e.to_string())?;
        ok(run(Command::new("cc").arg(format!("--target={}", t.triple)).arg("-c").arg(&src).arg("-o").arg(&start)))?;
        let (arch, loader) = match t.triple.starts_with("x86_64") {
            true => ("x86_64", "/lib64/ld-linux-x86-64.so.2"),
            false => ("aarch64", "/lib/ld-linux-aarch64.so.1"),
        };
        for so in ["c.so.6", "m.so.6", "gcc_s.so.1", "dl.so.2", "pthread.so.0", "rt.so.1", "util.so.1"] {
            let to = lib.join(format!("lib{}.so", so.split('.').next().unwrap_or(so)));
            if !to.exists() {
                let (from, to) = (format!("/usr/lib/{arch}-linux-gnu/lib{so}"), to.display().to_string());
                ok(run(&mut t.command(Path::new("cp"), &lib, &["-L", &from, &to], &[], Duration::from_secs(60))))?;
            }
        }
        let lld = PathBuf::from(sysroot.trim()).join(format!("lib/rustlib/{HOST}/bin/rust-lld"));
        Ok(LinuxLinker { lld, lib, start, loader })
    }

    /// Links `inputs` to a program.
    fn link(&self, inputs: &[&Path], exe: &Path) -> Result<(), String> {
        let mut c = Command::new(&self.lld);
        c.args([
            "-flavor",
            "gnu",
            "-pie",
            "--eh-frame-hdr",
            "--as-needed",
            "-z",
            "now",
            "-dynamic-linker",
            self.loader,
        ]);
        c.arg(&self.start).args(inputs).arg("-L").arg(&self.lib);
        c.args(["-lgcc_s", "-lm", "-lc", "-ldl", "-lpthread", "-o"]).arg(exe);
        ok(run(&mut c)).map(drop)
    }
}

/// Builds `tests/lib/library.rs` (std, thread-locals, threads, a caught panic, callbacks) as a shared and as a static
/// library with both compilers, calls each from the C program beside it, and compares what they print. The shared library
/// is loaded with `dlopen`, as a plugin is. Then the other way round: `tests/lib/program.rs` is a program with C code in it
/// that calls it back, with and without its symbols. rustc's side always runs on this Mac: the output is the same everywhere.
pub fn check(t: &Target, mode: &str, concorde: &str, dir: &Path, path: &str) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let tests = root().join("crates/concorde-driver/tests/lib");
    let (library, main) = (tests.join("library.rs"), tests.join("main.c"));
    let host = Target::new(HOST);
    let linux = if t.ssh.is_some() { Some(LinuxLinker::new(t, dir, path)?) } else { None };

    // The program that calls the library `lib`: linked with it, or (`load`) opening the file it is given.
    let program = |t: &Target, lib: &Path, load: bool, exe: &Path| -> Result<(), String> {
        let mut c = Command::new("cc");
        c.arg(format!("--target={}", if t.triple == HOST { "arm64-apple-macos11" } else { &t.triple }));
        c.args(["-O1", "-w"]).args(load.then_some("-DLOAD")).arg(&main);
        if let Some(l) = linux.as_ref().filter(|_| t.ssh.is_some()) {
            let obj = exe.with_extension("o");
            ok(run(c.args(["-fPIC", "-c", "-o"]).arg(&obj)))?;
            return l.link(&[&obj, lib][..if load { 1 } else { 2 }], exe);
        }
        ok(run(c.args((!load).then_some(lib)).arg("-o").arg(exe))).map(drop)
    };
    let output = |t: &Target, exe: &Path, lib: &Path, load: bool| {
        let lib = lib.display().to_string();
        let args: &[&str] = if load { &[&lib] } else { &[] };
        let go = || run_for(&mut t.command(exe, dir, args, &[], RUN_TIME), RUN_TIME + Duration::from_secs(20));
        let mut r = go();
        // (A signal, or ssh dying, at launch: a thread injector on this Mac does that now and then.)
        for _ in 0..3 {
            if r.0 != -1 {
                break;
            }
            r = go();
        }
        r
    };
    let compiler = |who: &str, t: &Target| {
        let mut c = Command::new(if who == "rustc" { "rustc" } else { concorde });
        c.env("PATH", path);
        if who == "rustc" {
            c.args(["-A", "warnings", "-C", &format!("opt-level={}", rustc_opt_level(mode))]);
        } else {
            c.args(["build", &format!("-{mode}"), "--target", &t.triple]).env("CONCORDE_OPT_VERIFY", "1");
            no_gpu_for_superopt(&mut c, mode);
        }
        c.args(["--edition", "2024"]);
        c
    };
    let mut wrong = vec![];
    let mut compare = |kind: &str, outs: &[(i32, String, String)]| {
        if outs[0].0 != 0 {
            return Err(format!("rustc {kind}: exit {}: {}", outs[0].0, tail(&outs[0].2, 5)));
        }
        if (outs[0].0, &outs[0].1) != (outs[1].0, &outs[1].1) {
            wrong.push(format!("{kind}: exit {}, {:?} instead of {:?}", outs[1].0, outs[1].1, outs[0].1));
        }
        Ok(())
    };
    for (kind, ty, load) in [("shared", "cdylib", true), ("static", "staticlib", false)] {
        let mut outs = vec![];
        for (who, t) in [("rustc", &host), ("concorde", t)] {
            let (lib, exe) = (dir.join(format!("{who}-{kind}.lib.a")), dir.join(format!("{who}-{kind}")));
            let mut c = compiler(who, t);
            c.args(["--crate-type", ty, "-o"]).arg(&lib).arg(&library);
            let made = ok(run_for(&mut c, BUILD_TIME)).map_err(|e| format!("{who} {kind}: build: {e}"))?;
            drop(made);
            program(t, &lib, load, &exe).map_err(|e| format!("{who} {kind}: link: {e}"))?;
            let (rc, out, err) = output(t, &exe, &lib, load);
            outs.push((rc, out, err));
        }
        compare(kind, &outs)?;
    }

    // (Without its symbols a program must still have the names that the C code looks up.)
    for (kind, how) in [("program", &[][..]), ("program without symbols", &["-C", "strip=symbols"])] {
        let mut outs = vec![];
        for (who, t) in [("rustc", &host), ("concorde", t)] {
            let (exe, made) = (dir.join(format!("{who}-{}", kind.replace(' ', "-"))), dir.join(format!("{who}-c")));
            std::fs::create_dir_all(&made).map_err(|e| e.to_string())?;
            // (The C++ code gets by without a C++ library.)
            let cc_flags = ["-fno-exceptions", "-fno-rtti", "-fno-threadsafe-statics"];
            let objects = ["program_c.o", "program_cc.o"];
            for (from, to, flags) in [("program.c", objects[0], &[][..]), ("program_cc.cc", objects[1], &cc_flags)] {
                let mut c = Command::new("cc");
                c.arg(format!("--target={}", if t.triple == HOST { "arm64-apple-macos11" } else { &t.triple }));
                ok(run(c.args(flags).args(["-O1", "-fPIC", "-c", "-o"]).arg(made.join(to)).arg(tests.join(from))))?;
            }
            // (This Mac's `ar` cannot make an index of Linux objects; Concorde does not need one.)
            let index = if t.ssh.is_some() { "crS" } else { "crs" };
            ok(run(Command::new("ar").current_dir(&made).args([index, "libprogram_c.a"]).args(objects)))?;
            let mut c = compiler(who, t);
            c.args(how).arg("-L").arg(format!("native={}", made.display()));
            c.arg("-o").arg(&exe).arg(tests.join("program.rs"));
            ok(run_for(&mut c, BUILD_TIME)).map_err(|e| format!("{who} {kind}: build: {e}"))?;
            outs.push(output(t, &exe, &exe, false));
        }
        compare(kind, &outs)?;
    }
    if wrong.is_empty() { Ok(()) } else { Err(wrong.join("; ")) }
}

#[cfg(test)]
mod tests {
    use super::rustc_opt_level;

    #[test]
    fn maps_superopt_modes_to_rustc_opt_level_3() {
        assert_eq!(rustc_opt_level("O0"), "0");
        assert_eq!(rustc_opt_level("O2"), "2");
        assert_eq!(rustc_opt_level("O3"), "3");
        assert_eq!(rustc_opt_level("O4"), "3");
        assert_eq!(rustc_opt_level("O5"), "3");
        assert_eq!(rustc_opt_level("Os"), "s");
        assert_eq!(rustc_opt_level("Oz"), "z");
    }
}
