//! Wave 58 end-to-end integration tests for Concorde 2.0's three pillars:
//! 1. Precompiled `std` (`concorde precompile-std`) & library `.cpack` (`concorde precompile`, `--std-pack`, `--extern *.cpack`)
//! 2. Incremental compilation (`--incremental`: cold -> No-Op -> comment No-Op -> BodyOnly -> type-error -> sig fallback)
//! 3. Pure in-memory zero-disk-write execution (`concorde run --in-memory` & `concorde watch --in-memory --stdin`)
//! 4. Full optimization & storage tier ladder (`-O0`, `-O1`, `-O2`, `-O3`, `-Os`, `-Oz`, `-O4 --superopt`, `--fast`)

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn concorde_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_concorde"))
}

fn has_gpu() -> bool {
    concorde_cpu::Capabilities::global().has_gpu()
}

fn make_temp(tag: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("concorde-w58-{tag}-{}-{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn list_dir_entries(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

#[test]
fn precompile_std_and_precompile_lib_cpack_work_end_to_end() {
    let dir = make_temp("cpack");
    let std_pack = dir.join("std.cpack");
    let lib_rs = dir.join("lib.rs");
    let lib_pack = dir.join("libdemo.cpack");
    let main_rs = dir.join("main.rs");
    let app = dir.join("app");

    std::fs::write(&lib_rs, "pub fn answer() -> u32 { 42 }\n").unwrap();
    std::fs::write(&main_rs, "fn main() { println!(\"demo={}\", demo::answer()); }\n").unwrap();

    // 1. `concorde precompile-std` works in BOTH Metal GPU and CPU-only environments and embeds a real FrontSnapshot.
    let out = Command::new(concorde_bin())
        .args(["precompile-std", "--out"])
        .arg(&std_pack)
        .output()
        .expect("run precompile-std");
    assert!(
        out.status.success(),
        "precompile-std failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let pack_bytes = std::fs::read(&std_pack).expect("read std.cpack");
    assert!(pack_bytes.starts_with(b"CCPK\x00\x01"), "expected CCPK v1 magic");
    let std_front = PathBuf::from(format!("{}.front", std_pack.display()));
    let front_len = std::fs::metadata(&std_front).expect("std.cpack.front sidecar must exist").len();
    assert!(
        front_len > 1_000_000,
        "std.cpack.front zero-copy mmap sidecar should hold full FrontSnapshot (> 1 MiB), got {front_len} B"
    );
    assert!(
        pack_bytes.len() < 1_000_000,
        "std.cpack metadata container should stay compact (< 1 MiB), got {} B",
        pack_bytes.len()
    );

    // 2. `concorde precompile lib.rs` writes compact manifest + zero-copy `.front` sidecar.
    let out = Command::new(concorde_bin())
        .args(["precompile"])
        .arg(&lib_rs)
        .args(["--crate-type", "lib", "--crate-name", "demo", "-o"])
        .arg(&lib_pack)
        .output()
        .expect("run precompile lib");
    assert!(
        out.status.success(),
        "precompile lib failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let lib_bytes = std::fs::read(&lib_pack).unwrap();
    assert!(lib_bytes.starts_with(b"CCPK\x00\x01"));
    assert!(lib_bytes.len() < 1_000_000, "libdemo.cpack should stay compact (< 1 MiB), got {} B", lib_bytes.len());
    let lib_front = PathBuf::from(format!("{}.front", lib_pack.display()));
    assert!(std::fs::metadata(&lib_front).expect("libdemo.cpack.front sidecar must exist").len() > 1_000_000);

    // 3. On a Metal GPU host, compile & execute `main.rs` directly from `std.cpack` + `--extern demo=libdemo.cpack`.
    if !has_gpu() {
        eprintln!("[wave58_e2e] headless sandbox (no Metal GPU): verified precompile-std & precompile .cpack creation");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    let out = Command::new(concorde_bin())
        .arg("build")
        .arg(&main_rs)
        .arg("--std-pack")
        .arg(&std_pack)
        .arg("--extern")
        .arg(format!("demo={}", lib_pack.display()))
        .arg("--timings")
        .arg("-o")
        .arg(&app)
        .output()
        .expect("build with std.cpack");
    let combined = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "build with --std-pack failed:\n{combined}");
    assert!(combined.contains("front (from .cpack snapshot + user)"), "expected snapshot front stage:\n{combined}");

    let run = Command::new(&app).output().expect("exec app");
    assert!(run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "demo=42");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn incremental_cold_noop_comment_body_only_and_sig_fallback() {
    if !has_gpu() {
        eprintln!("[wave58_e2e] skipping Metal GPU incremental E2E test in headless sandbox");
        return;
    }
    let dir = make_temp("inc");
    let main_rs = dir.join("main.rs");
    let inc_dir = dir.join("concorde-inc");
    let app = dir.join("app");

    let run_build = || {
        let t0 = Instant::now();
        let out = Command::new(concorde_bin())
            .arg("build")
            .arg(&main_rs)
            .arg(format!("--incremental={}", inc_dir.display()))
            .arg("--timings")
            .arg("-o")
            .arg(&app)
            .output()
            .expect("run concorde build --incremental");
        (out, t0.elapsed().as_secs_f64() * 1e3)
    };

    // 1. Cold incremental build (`#[inline(never)]` keeps `compute` standalone for APFS binary patching).
    std::fs::write(
        &main_rs,
        "#[inline(never)]\nfn compute(x: i32) -> i32 { x + 5 }\nfn main() { println!(\"val={}\", compute(5)); }\n",
    )
    .unwrap();
    let (out, cold_ms) = run_build();
    assert!(out.status.success(), "cold build failed:\n{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&Command::new(&app).output().unwrap().stdout).trim(), "val=10");

    // 2. Exact No-Op rebuild -> cached fast path.
    let (out, noop_ms) = run_build();
    let txt = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "noop build failed:\n{txt}");
    assert!(txt.contains("incremental no-op (cached)"), "expected No-Op stage ({noop_ms:.1} ms):\n{txt}");

    // 3. Comment-only edit -> IncDiff NoOp fast path.
    std::fs::write(
        &main_rs,
        "// harmless comment\n#[inline(never)]\nfn compute(x: i32) -> i32 { x + 5 }\nfn main() { println!(\"val={}\", compute(5)); }\n",
    )
    .unwrap();
    let (out, comment_ms) = run_build();
    let txt = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "comment noop failed:\n{txt}");
    assert!(
        txt.contains("incremental no-op (comment/whitespace edit)"),
        "expected comment No-Op stage ({comment_ms:.1} ms):\n{txt}"
    );

    // 4. 1-line BodyOnly edit -> MUST hit zero-GPU APFS binary patch path (< 30 ms!) -> `val=20`.
    std::fs::write(
        &main_rs,
        "// harmless comment\n#[inline(never)]\nfn compute(x: i32) -> i32 { x + 15 }\nfn main() { println!(\"val={}\", compute(5)); }\n",
    )
    .unwrap();
    let (out, body_ms) = run_build();
    let txt = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "body edit failed:\n{txt}");
    assert!(
        txt.contains("incremental body-only APFS patch"),
        "expected BodyOnly APFS patch stage (not full rebuild! cold={cold_ms:.1}ms body={body_ms:.1}ms):\n{txt}"
    );
    assert!(body_ms < 30.0, "expected < 30 ms zero-GPU APFS body patch, got {body_ms:.1} ms:\n{txt}");
    assert_eq!(String::from_utf8_lossy(&Command::new(&app).output().unwrap().stdout).trim(), "val=20");

    // 4b. Chained 2nd BodyOnly edit (with new `b"cave_v2"` rodata in `__TEXT` code cave, 0 new callees!) -> `< 30 ms` -> `val=30`.
    std::fs::write(
        &main_rs,
        "// harmless comment\n#[inline(never)]\nfn compute(x: i32) -> i32 { let [c, ..] = *b\"cave_v2\"; x + 25 + (c as i32 - b'c' as i32) }\nfn main() { println!(\"val={}\", compute(5)); }\n",
    )
    .unwrap();
    let (out, body2_ms) = run_build();
    let txt = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "chained body edit failed:\n{txt}");
    assert!(
        txt.contains("incremental body-only APFS patch"),
        "expected chained BodyOnly APFS patch stage ({body2_ms:.1} ms):\n{txt}"
    );
    assert!(body2_ms < 30.0, "expected < 30 ms chained zero-GPU APFS body patch, got {body2_ms:.1} ms:\n{txt}");
    assert_eq!(String::from_utf8_lossy(&Command::new(&app).output().unwrap().stdout).trim(), "val=30");

    // 4c. Exact No-Op right after chained BodyOnly APFS patches -> cached fast path (verifies updated stamps & PatchMap).
    let (out, post_patch_noop_ms) = run_build();
    let txt = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "post-patch noop failed:\n{txt}");
    assert!(
        txt.contains("incremental no-op (cached)"),
        "expected No-Op right after APFS patch ({post_patch_noop_ms:.1} ms):\n{txt}"
    );
    eprintln!(
        "[wave58_e2e] incremental: cold={cold_ms:.1}ms noop={noop_ms:.1}ms comment={comment_ms:.1}ms body_apfs_patch={body_ms:.1}ms body2_cave_patch={body2_ms:.1}ms post_patch_noop={post_patch_noop_ms:.1}ms"
    );

    // 5. Type error in body -> fails fast with diagnostic (`< 3 ms` CheckedPack recheck).
    std::fs::write(
        &main_rs,
        "// harmless comment\n#[inline(never)]\nfn compute(x: i32) -> i32 { \"bad\" }\nfn main() { println!(\"val={}\", compute(5)); }\n",
    )
    .unwrap();
    let (out, _) = run_build();
    assert!(!out.status.success(), "expected type error failure on bad body edit");

    // 6. Signature change -> sound fallback produces `val=35`.
    std::fs::write(
        &main_rs,
        "#[inline(never)]\nfn compute(x: i32, y: i32) -> i32 { x * y }\nfn main() { println!(\"val={}\", compute(5, 7)); }\n",
    )
    .unwrap();
    let (out, _) = run_build();
    assert!(out.status.success(), "sig-change rebuild failed:\n{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&Command::new(&app).output().unwrap().stdout).trim(), "val=35");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn in_memory_run_and_watch_stdin_execute_with_zero_disk_writes() {
    if !has_gpu() {
        eprintln!("[wave58_e2e] skipping Metal GPU --in-memory E2E test in headless sandbox");
        return;
    }
    let dir = make_temp("inmem");
    let main_rs = dir.join("main.rs");
    std::fs::write(
        &main_rs,
        "#[inline(never)]\nfn val() -> i32 { 11 + (\"alpha\".as_bytes()[0] as i32 - b'a' as i32) }\nfn main() { let a: Vec<String> = std::env::args().skip(1).collect(); println!(\"in-mem={} args={:?}\", val(), a); }\n",
    )
    .unwrap();
    let before_files = list_dir_entries(&dir);

    // 1. `concorde run --in-memory` executes directly in MAP_JIT with 0 files written to disk & 0 stderr panic noise.
    let out = Command::new(concorde_bin())
        .args(["run", "--in-memory"])
        .arg(&main_rs)
        .args(["--", "arg1"])
        .current_dir(&dir)
        .output()
        .expect("run --in-memory");
    let run_stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "run --in-memory failed:\nstdout: {}\nstderr: {run_stderr}",
        String::from_utf8_lossy(&out.stdout),
    );
    assert!(!run_stderr.contains("panicked at"), "run --in-memory must not emit caught worker panics:\n{run_stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "in-mem=11 args=[\"arg1\"]");
    assert!(run_stderr.contains("0 bytes written to disk"));
    assert_eq!(list_dir_entries(&dir), before_files, "in-memory run must write 0 files to disk");

    // 2. `concorde watch --in-memory --stdin`: edit body -> `reload` -> live MAP_JIT hot-patch (< 20 ms!) -> 0 disk writes.
    let mut child = Command::new(concorde_bin())
        .args(["watch", "--in-memory", "--stdin", "--timings"])
        .arg(&main_rs)
        .current_dir(&dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn watch --in-memory");
    // Wait deterministically for the initial `[in-memory]` telemetry line on unbuffered stderr (zero sleep flakes!).
    let mut stderr_reader = std::io::BufReader::new(child.stderr.take().unwrap());
    let mut stderr = String::new();
    loop {
        let mut line = String::new();
        let n = std::io::BufRead::read_line(&mut stderr_reader, &mut line).expect("read watch stderr");
        if n == 0 {
            break;
        }
        stderr.push_str(&line);
        if line.contains("[in-memory]") {
            break;
        }
    }
    std::fs::write(
        &main_rs,
        "#[inline(never)]\nfn val() -> i32 { 77 + (\"zebra_cave_rodata\".as_bytes()[0] as i32 - b'z' as i32) }\nfn main() { let a: Vec<String> = std::env::args().skip(1).collect(); println!(\"in-mem={} args={:?}\", val(), a); }\n",
    )
    .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        stdin.write_all(b"reload\nstatus\nquit\n").unwrap();
        stdin.flush().unwrap();
    }
    drop(child.stdin.take());
    std::io::Read::read_to_string(&mut stderr_reader, &mut stderr).expect("drain watch stderr");
    let mut stdout = String::new();
    std::io::Read::read_to_string(&mut child.stdout.take().unwrap(), &mut stdout).expect("drain watch stdout");
    let status = child.wait().expect("wait watch");
    assert!(status.success(), "watch --in-memory failed:\nstdout: {stdout}\nstderr: {stderr}");
    assert!(!stderr.contains("panicked at"), "watch --in-memory must not emit caught worker panics:\n{stderr}");
    assert!(
        !stderr.contains("body-only patch fallback:"),
        "watch --in-memory must hit live MAP_JIT hot-patch (not fallback!):\n{stderr}"
    );
    assert!(stdout.contains("in-mem=11") && stdout.contains("in-mem=77"), "stdout:\n{stdout}");
    assert!(stderr.contains("0 bytes written to disk"), "stderr:\n{stderr}");
    // Parse `patch: <X> ms` from the reload telemetry line and verify sub-20ms resident hot-patch (never 140ms rebuild!).
    let patch_ms = stderr
        .lines()
        .filter(|l| l.contains("[in-memory]") && l.contains("compile: 0.0 ms"))
        .find_map(|l| {
            let after = l.split("patch: ").nth(1)?;
            after.split(" ms").next()?.trim().parse::<f64>().ok()
        })
        .unwrap_or_else(|| panic!("missing reload telemetry line in stderr:\n{stderr}"));
    eprintln!("[wave58_e2e] watch --in-memory live hot-patch: {patch_ms:.2} ms");
    assert!(patch_ms < 20.0, "expected sub-20ms resident MAP_JIT hot-patch, got {patch_ms:.2} ms:\n{stderr}");
    assert_eq!(list_dir_entries(&dir), before_files, "watch --in-memory must write 0 files to disk");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn opt_tiers_o0_through_o4_superopt_os_oz_execute_bit_exact() {
    if !has_gpu() {
        eprintln!("[wave58_e2e] skipping Metal GPU opt-tier E2E test in headless sandbox");
        return;
    }
    let dir = make_temp("tiers");
    let src = dir.join("bench.rs");
    std::fs::write(
        &src,
        r#"
#[inline(never)]
fn hash_mix(mut x: u64, n: u64) -> u64 {
    let mut acc: u64 = 0x1234_5678_9abc_def0;
    let mut i: u64 = 0;
    while i < n {
        x = x.rotate_left(13) ^ (i.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let lz = x.leading_zeros() as u64;
        let sw = x.swap_bytes();
        let q = (x / 10).wrapping_add(x % 7);
        acc = acc.wrapping_add(q ^ lz ^ sw);
        i += 1;
    }
    acc
}

#[inline(never)]
fn signed_abs(v: i64) -> i64 {
    if v < 0 { -v } else { v }
}

fn main() {
    let h = hash_mix(0xfeed_face_cafe_babe, 128);
    let a = signed_abs(-1234567) + signed_abs(7654321);
    let s1 = "hello_concorde_suffix_test";
    let s2 = "suffix_test";
    println!("{h:016x} {a} {} {}", s1.len(), s2.len());
}
"#,
    )
    .unwrap();

    let tiers: &[(&str, &[&str])] = &[
        ("O0", &["-O0"]),
        ("fast", &["--fast"]),
        ("O1", &["-O1"]),
        ("O2", &["-O2"]),
        ("O3", &["-O3"]),
        ("Os", &["-Os"]),
        ("Oz", &["-Oz"]),
        ("O4_superopt", &["-O4", "--superopt", "-C", "superopt-budget=200", "--superopt-stats"]),
    ];

    let mut baseline: Option<String> = None;
    let mut o0_size = 0u64;
    let mut oz_size = 0u64;
    for &(name, flags) in tiers {
        let bin = dir.join(format!("app_{name}"));
        let out = Command::new(concorde_bin())
            .arg("build")
            .arg(&src)
            .args(flags)
            .arg("-o")
            .arg(&bin)
            .output()
            .expect("build tier");
        assert!(
            out.status.success(),
            "tier {name} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let size = std::fs::metadata(&bin).unwrap().len();
        if name == "O0" {
            o0_size = size;
        } else if name == "Oz" {
            oz_size = size;
        }
        let run = Command::new(&bin).output().expect("run tier");
        assert!(run.status.success(), "tier {name} exited non-zero");
        let stdout = String::from_utf8_lossy(&run.stdout).trim().to_string();
        match &baseline {
            None => baseline = Some(stdout),
            Some(want) => assert_eq!(&stdout, want, "tier {name} output mismatch"),
        }
    }
    assert!(oz_size <= o0_size, "expected -Oz ({oz_size} B) <= -O0 ({o0_size} B)");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn panic_abort_compiles_cleanly_without_trapping_stubs() {
    if !has_gpu() {
        return;
    }
    let dir = make_temp("panic_abort");
    let src = dir.join("main.rs");
    let bin = dir.join("app");
    std::fs::write(
        &src,
        "fn main() {\n    if std::env::args().nth(1).as_deref() == Some(\"panic\") {\n        panic!(\"boom\");\n    }\n    println!(\"ok\");\n}\n",
    )
    .unwrap();

    let out = Command::new(concorde_bin())
        .arg(&src)
        .args(["--edition", "2024", "-C", "panic=abort", "-C", "opt-level=3", "-o"])
        .arg(&bin)
        .output()
        .expect("compile panic=abort");
    let combined = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "panic=abort compile failed:\n{combined}");
    assert!(
        !combined.contains("failed to compile") && !combined.contains("__rust_panic_cleanup"),
        "unexpected lowering warning under -C panic=abort:\n{combined}"
    );

    let ok_run = Command::new(&bin).output().expect("run ok");
    assert!(ok_run.status.success(), "ok run failed");
    assert_eq!(String::from_utf8_lossy(&ok_run.stdout).trim(), "ok");

    let panic_run = Command::new(&bin).arg("panic").output().expect("run panic");
    assert!(!panic_run.status.success(), "panicking under panic=abort must abort");
    let _ = std::fs::remove_dir_all(&dir);
}
