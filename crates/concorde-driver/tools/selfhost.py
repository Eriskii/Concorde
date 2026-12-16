#!/usr/bin/env python3
"""Self-hosting verification for Concorde (`Stage 0 -> Stage 1 -> Stage 2 -> Stage 3` fixed-point bootstrap,
Stage-1 real workloads + proc-macro host proof, and Concorde's own workspace `--lib` unit tests compiled by Concorde).

usage: selfhost.py [--debug | --release] [--stages 2|3] [--skip-workloads] [--skip-tests] [--only-tests] [--keep]

All temporary target directories live under `/tmp/concorde_selfhost_*` and are removed automatically on exit unless
`--keep` is given. Never overwrites `target/release/concorde` (`Stage 0`).
"""
import hashlib
import os
import shutil
import sys
import tempfile
import time

from harness import CONCORDE, ROOT, TESTS, first_error, run, text, tool_path

CANON_MTIME = 1_700_000_000

# Workspace `--lib` crates whose unit tests are compiled & executed by Concorde itself.
# `concorde-gpu` runs with `--test-threads=1` because its tests share the process GPU lock.
SELF_TEST_CRATES = [
    "concorde-cpu",
    "concorde-lex",
    "concorde-syntax",
    "concorde-resolve",
    "concorde-expand",
    "concorde-load",
    "concorde-layout",
    "concorde-ty",
    "concorde-front",
    "concorde-check",
    "concorde-borrowck",
    "concorde-codegen",
    "concorde-lower",
]
GPU_LIB_CRATE = "concorde-gpu"


def find_tool(name):
    p = tool_path(name)
    if os.path.isfile(p):
        return p
    home = os.path.expanduser("~")
    for d in (
        os.path.join(home, ".rustup", "toolchains", "stable-aarch64-apple-darwin", "bin"),
        os.path.join(home, ".cargo", "bin"),
    ):
        cand = os.path.join(d, name)
        if os.path.isfile(cand):
            return cand
    return p


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_env(rustc_bin, target_dir, cargo_bin, rustc_id=None):
    env = dict(os.environ)
    for k in ("RUSTC_BOOTSTRAP", "CONCORDE_TRACE", "RUSTC", "RUSTC_WRAPPER", "CARGO_TARGET_DIR", "CONCORDE_RUSTC_ID"):
        env.pop(k, None)
    tool_dir = os.path.dirname(os.path.abspath(cargo_bin))
    env["PATH"] = tool_dir + ":" + env.get("PATH", "")
    env["RUSTC"] = rustc_bin
    env["CARGO_TARGET_DIR"] = target_dir
    env["CARGO_BUILD_JOBS"] = "6"
    env["CARGO_TERM_COLOR"] = "never"
    if rustc_id is not None:
        env["CONCORDE_RUSTC_ID"] = rustc_id
    return env


def stage_runner(src_bin, runner_path):
    os.makedirs(os.path.dirname(runner_path), exist_ok=True)
    if os.path.exists(runner_path):
        os.unlink(runner_path)
    shutil.copy2(src_bin, runner_path)
    os.utime(runner_path, (CANON_MTIME, CANON_MTIME))
    return runner_path


def build_stage(stage_num, compiler_bin, work_dir, profile, cargo_bin):
    target_dir = os.path.join(work_dir, "target")
    shutil.rmtree(target_dir, ignore_errors=True)
    runner = stage_runner(compiler_bin, os.path.join(work_dir, "runner", "concorde"))
    cmd = [cargo_bin, "build", "--offline", "--locked", "-p", "concorde-driver", "--bin", "concorde"]
    if profile == "release":
        cmd.append("--release")
    env = build_env(runner, target_dir, cargo_bin, rustc_id="bootstrap")
    rc, out, err, ms = run(cmd, timeout=600, env=env, cwd=ROOT)
    err_s = text(err)
    if rc != 0:
        raise RuntimeError(f"Stage {stage_num} build failed (rc={rc}): {first_error(err)}\n{err_s[-1500:]}")
    if "failed to compile and abort if called" in err_s:
        warn = next(l for l in err_s.splitlines() if "failed to compile and abort if called" in l)
        raise RuntimeError(f"Stage {stage_num} has reachable stubs: {warn}")
    built = os.path.join(target_dir, profile, "concorde")
    if not os.path.isfile(built):
        raise RuntimeError(f"Stage {stage_num} missing output binary: {built}")
    saved = os.path.join(work_dir, f"concorde-stage{stage_num}")
    shutil.copy2(built, saved)
    shutil.rmtree(target_dir, ignore_errors=True)
    size = os.path.getsize(saved)
    digest = sha256_file(saved)
    print(f"  stage {stage_num} ({profile}): {ms / 1e3:.2f} s | {size:,} B ({size / (1 << 20):.2f} MiB) | sha256={digest[:16]}..", flush=True)
    return saved, ms, size, digest


def verify_workloads(stage1, stage2, work_dir):
    print("\n[2/3] Stage-1 real workloads & proc-macro host proof", flush=True)
    hello_src = os.path.join(ROOT, "examples", "hello_m3.rs")
    hello_digests = {}
    for label, compiler in (("stage0", CONCORDE), ("stage1", stage1), ("stage2", stage2)):
        if compiler is None:
            continue
        out_dir = os.path.join(work_dir, f"hello_{label}")
        os.makedirs(out_dir, exist_ok=True)
        # Same output basename (`hello_m3`) so Mach-O ad-hoc `LC_CODE_SIGNATURE` identifiers match bit-for-bit.
        out_bin = os.path.join(out_dir, "hello_m3")
        rc, _, err, ms = run([compiler, "build", hello_src, "-o", out_bin], timeout=120, cwd=ROOT)
        if rc != 0:
            raise RuntimeError(f"{label} build hello_m3 failed (rc={rc}): {first_error(err)}")
        rrc, rout, rerr, _ = run([out_bin], timeout=30)
        if rrc != 0 or text(rout) != "ErisM3 total = 138\n":
            raise RuntimeError(f"{label} hello_m3 run failed: rc={rrc} stdout={rout!r} stderr={rerr!r}")
        hello_digests[label] = sha256_file(out_bin)
        print(f"  {label} hello_m3: {ms:.1f} ms | exit 0 | sha256={hello_digests[label][:16]}..", flush=True)
    if "stage1" in hello_digests and "stage2" in hello_digests:
        if hello_digests["stage1"] != hello_digests["stage2"]:
            raise RuntimeError(
                f"stage1 vs stage2 hello_m3 binary mismatch: {hello_digests['stage1']} != {hello_digests['stage2']}"
            )
        same_s0 = hello_digests.get("stage0") == hello_digests["stage1"]
        note = " (AND == stage0!)" if same_s0 else ""
        print(f"  stage1(hello_m3) == stage2(hello_m3): BIT-EXACT{note}", flush=True)

    # M1..M3 under Stage 1 (`run_m1.py --set m1|m2|m3`).
    env_s1 = dict(os.environ, CONCORDE_BIN=stage1)
    env_s1["PATH"] = os.path.dirname(os.path.abspath(find_tool("cargo"))) + ":" + env_s1.get("PATH", "")
    for mset in ("m1", "m2", "m3"):
        m_out = os.path.join(work_dir, f"run_{mset}")
        rc, out, err, ms = run(
            [sys.executable, os.path.join(TESTS, "run_m1.py"), "--set", mset, "--out", m_out],
            timeout=300,
            env=env_s1,
            cwd=ROOT,
        )
        shutil.rmtree(m_out, ignore_errors=True)
        out_s = text(out)
        if rc != 0:
            raise RuntimeError(f"stage1 {mset} failed (rc={rc}): {first_error(err)}\n{out_s[-800:]}")
        summary = [l.strip() for l in out_s.splitlines() if "passed" in l][-1:] or ["ok"]
        print(f"  stage1 {mset}: {ms / 1e3:.2f} s | {summary[0]}", flush=True)

    # Proc-macro host proof under Stage 1 (`p02_serde_derive`).
    pm_out = os.path.join(work_dir, "pm_cargo")
    rc, out, err, ms = run(
        [sys.executable, os.path.join(ROOT, "crates", "concorde-driver", "tools", "cargo_corpus.py"), "--out", pm_out, "p02_serde_derive"],
        timeout=300,
        env=env_s1,
        cwd=ROOT,
    )
    shutil.rmtree(pm_out, ignore_errors=True)
    out_s = text(out)
    if rc != 0 or "passed 1 / 1" not in out_s:
        raise RuntimeError(f"stage1 p02_serde_derive failed (rc={rc}): {first_error(err)}\n{out_s[-800:]}")
    print(f"  stage1 p02_serde_derive (proc-macro host): {ms / 1e3:.2f} s | passed 1 / 1", flush=True)


def run_self_tests(compiler_bin, work_dir, cargo_bin):
    print("\n[3/3] Concorde workspace unit tests compiled & executed by Concorde", flush=True)
    target_dir = os.path.join(work_dir, "self_tests")
    shutil.rmtree(target_dir, ignore_errors=True)
    env = build_env(compiler_bin, target_dir, cargo_bin)
    total_passed = 0

    def parse_passed(stdout_s):
        n = 0
        for line in stdout_s.splitlines():
            if line.startswith("test result: ok."):
                parts = line.split()
                for i, tok in enumerate(parts):
                    if tok == "passed;" and i > 0:
                        n += int(parts[i - 1])
        return n

    # 1. All CPU/non-GPU-lock `--lib` suites in one Cargo invocation.
    cmd = [cargo_bin, "test", "--offline", "--locked", "--lib"]
    for c in SELF_TEST_CRATES:
        cmd.extend(["-p", c])
    rc, out, err, ms = run(cmd, timeout=600, env=env, cwd=ROOT)
    if rc != 0:
        raise RuntimeError(f"workspace --lib tests failed (rc={rc}): {first_error(err)}\n{text(out)[-1200:]}\n{text(err)[-1200:]}")
    n_lib = parse_passed(text(out))
    total_passed += n_lib
    print(f"  workspace --lib ({len(SELF_TEST_CRATES)} crates): {n_lib} passed in {ms / 1e3:.2f} s", flush=True)

    # 2. `concorde-gpu --lib` single-threaded (shared GPU lock).
    rc, out, err, ms = run(
        [cargo_bin, "test", "--offline", "--locked", "-p", GPU_LIB_CRATE, "--lib", "--", "--test-threads=1"],
        timeout=300,
        env=env,
        cwd=ROOT,
    )
    if rc != 0:
        raise RuntimeError(f"concorde-gpu --lib failed (rc={rc}): {first_error(err)}\n{text(out)[-800:]}")
    n_gpu = parse_passed(text(out))
    total_passed += n_gpu
    print(f"  {GPU_LIB_CRATE} --lib (--test-threads=1): {n_gpu} passed in {ms / 1e3:.2f} s", flush=True)

    # 3. `concorde-driver --bin concorde` unit tests.
    rc, out, err, ms = run(
        [cargo_bin, "test", "--offline", "--locked", "-p", "concorde-driver", "--bin", "concorde"],
        timeout=300,
        env=env,
        cwd=ROOT,
    )
    if rc != 0:
        raise RuntimeError(f"concorde-driver --bin concorde tests failed (rc={rc}): {first_error(err)}\n{text(out)[-800:]}")
    n_drv = parse_passed(text(out))
    total_passed += n_drv
    print(f"  concorde-driver --bin concorde: {n_drv} passed in {ms / 1e3:.2f} s", flush=True)

    shutil.rmtree(target_dir, ignore_errors=True)
    print(f"  SELF_TESTS_OK: {total_passed} total workspace unit tests passed under Concorde", flush=True)
    return total_passed


def main():
    args = sys.argv[1:]
    profile = "release"
    stages = 3
    skip_workloads = False
    skip_tests = False
    only_tests = False
    keep = False
    while args:
        a = args.pop(0)
        if a == "--debug":
            profile = "debug"
        elif a == "--release":
            profile = "release"
        elif a == "--stages":
            stages = int(args.pop(0))
        elif a == "--skip-workloads":
            skip_workloads = True
        elif a == "--skip-tests":
            skip_tests = True
        elif a == "--only-tests":
            only_tests = True
        elif a == "--keep":
            keep = True
        else:
            sys.exit(__doc__)

    if not os.path.isfile(CONCORDE):
        sys.exit(f"Stage-0 concorde binary not found: {CONCORDE}")
    cargo_bin = find_tool("cargo")
    work_dir = tempfile.mkdtemp(prefix="concorde_selfhost_")
    t0 = time.perf_counter()
    try:
        stage1 = stage2 = stage3 = None
        if not only_tests:
            print(f"[1/3] Self-hosting bootstrap ({profile}, {stages} stages, Stage 0 = {CONCORDE})", flush=True)
            stage1, _, _, d1 = build_stage(1, CONCORDE, work_dir, profile, cargo_bin)
            stage2, _, _, d2 = build_stage(2, stage1, work_dir, profile, cargo_bin)
            if stages >= 3:
                stage3, _, _, d3 = build_stage(3, stage2, work_dir, profile, cargo_bin)
                if d2 != d3:
                    raise RuntimeError(f"FIXED-POINT MISMATCH: stage2 ({d2}) != stage3 ({d3})")
                print(f"  FIXED-POINT VERIFIED: stage2 == stage3 (sha256={d2})", flush=True)
                if d1 == d2:
                    print("  BONUS: stage1 == stage2 == stage3 (immediate 1-step fixed point!)", flush=True)
            if not skip_workloads:
                verify_workloads(stage1, stage2, work_dir)
        if not skip_tests:
            run_self_tests(CONCORDE, work_dir, cargo_bin)
        print(f"\nSELFHOST_OK in {time.perf_counter() - t0:.2f} s", flush=True)
    finally:
        if keep:
            print(f"(kept work dir: {work_dir})", flush=True)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
