//! Building a cargo project as a user does (optcheck's set `cargo`).
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use crate::{HOST, Target, root, run, run_for, tail};

/// How long one `cargo build` may take, waiting for the GPU included, and one program.
const BUILD_TIME: Duration = Duration::from_secs(600);
const RUN_TIME: Duration = Duration::from_secs(60);

/// Builds `tests/project` (a program, a library, one with C code, a proc macro, build scripts, thread-locals, and all of
/// std's macros) with `cargo build` and with `concorde cargo build`, edits a file and builds again, and compares what the
/// programs print. `mode`: `O0` is a plain `cargo build`; the others are `--release`, at that level. rustc's side is
/// always for this Mac: the output is the same everywhere.
pub fn check(t: &Target, mode: &str, concorde: &str, dir: &Path, path: &str) -> Result<(), String> {
    // (All new, cargo's folder too: a build that is up to date would test nothing.)
    if dir.exists() {
        std::fs::remove_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut outs = vec![];
    for (who, t) in [("rustc", &Target::new(HOST)), ("concorde", t)] {
        let project = dir.join(who);
        let (rc, _, err) =
            run(Command::new("cp").arg("-R").arg(root().join("crates/concorde-driver/tests/project")).arg(&project));
        if rc != 0 {
            return Err(format!("cp: {err}"));
        }
        let made = project.join("target");
        let build = |what: &str| {
            let mut c = Command::new(if who == "rustc" { "cargo" } else { concorde });
            c.args((who != "rustc").then_some("cargo")).args(["build", "--offline", "--target-dir"]).arg(&made);
            c.current_dir(&project).env("PATH", path).env("CONCORDE_OPT_VERIFY", "1");
            for var in ["RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC", "CARGO_TARGET_DIR", "CONCORDE_NO_STD_PACK"] {
                c.env_remove(var);
            }
            if mode != "O0" {
                c.arg("--release").env("CARGO_PROFILE_RELEASE_OPT_LEVEL", mode.trim_start_matches('O'));
            }
            if t.triple != HOST {
                c.args(["--target", &t.triple]);
            }
            // (Its own process group: when the time is up, the compilers that cargo started must end too.)
            let (rc, _, err) = run_for(c.process_group(0), BUILD_TIME);
            if rc == 0 { Ok(()) } else { Err(format!("{who}: {what}: exit {rc}: {}", tail(&err, 12))) }
        };
        let triple = if t.triple == HOST { "" } else { &t.triple };
        let exe = made.join(triple).join(if mode == "O0" { "debug/app" } else { "release/app" });
        let output = || {
            let go = || run_for(&mut t.command(&exe, dir, &[], &[], RUN_TIME), RUN_TIME + Duration::from_secs(20));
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
        build("the first build")?;
        let first = output();
        let main = project.join("src/main.rs");
        let text = std::fs::read_to_string(&main).map_err(|e| e.to_string())?;
        let edited = text.replace("to be or not to be", "the second build is not the first build");
        assert_ne!(text, edited, "main.rs has the words to change");
        std::fs::write(&main, edited).map_err(|e| e.to_string())?;
        build("the build after an edit")?;
        outs.push([first, output()]);
    }
    for (i, what) in ["the first build", "the build after an edit"].iter().enumerate() {
        let ((rc, out, err), (rc2, out2, err2)) = (&outs[0][i], &outs[1][i]);
        if *rc != 0 {
            return Err(format!("rustc: {what}: exit {rc}: {}", tail(err, 5)));
        }
        if (rc, out) != (rc2, out2) {
            let line = out.lines().zip(out2.lines()).find(|(a, b)| a != b);
            let line = line.map_or(String::new(), |(a, b)| format!(", {b:?} instead of {a:?}"));
            return Err(format!("{what}: exit {rc2}{line}: {}", tail(err2, 5)));
        }
    }
    if outs[0][0].1 == outs[0][1].1 { Err("the edit changed nothing".into()) } else { Ok(()) }
}
