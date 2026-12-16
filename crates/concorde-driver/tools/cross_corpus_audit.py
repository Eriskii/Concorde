#!/usr/bin/env python3
"""Wave 42 full 110-crate cross-target correctness audit.

Builds every Cargo corpus project in `crates/concorde-driver/tests/cargo/`
with Concorde as `$RUSTC` under Linux cross targets:
  - `aarch64-unknown-linux-gnu`
  - `x86_64-unknown-linux-gnu`

For each project and target:
  1. Runs `cargo build --offline --locked --target <triple>` into an isolated
     `/tmp/concorde_cross_audit_<pid>/...` target directory and deletes that
     target directory immediately after inspection (zero `/tmp` bloat).
  2. Verifies exit code 0 and 0 reachable stubs (`failed to compile and abort if called`).
  3. Verifies ELF64 PIE container structure via `llvm-readobj` (`EM_AARCH64` / `EM_X86_64`,
     `PT_LOAD`, `PT_INTERP`, `PT_DYNAMIC`, `PT_GNU_EH_FRAME`, `PT_GNU_STACK`, `DT_NEEDED`,
     non-zero `Entry`).
  4. Runs `llvm-objdump -d --no-show-raw-insn` and asserts 0 `<unknown>` instructions.

Projects whose build script requires an external Linux C cross-compiler (`cc` crate
missing `aarch64-linux-gnu-gcc` / `x86_64-linux-gnu-gcc`) are reported explicitly as
`C_TOOLCHAIN` rather than silently skipped, while any Concorde compiler error, stub
warning, ELF defect, or `<unknown>` instruction fails the audit with exit code 1.

usage: cross_corpus_audit.py [--targets T1,T2] [--jobs N] [--concorde PATH]
                             [--fail-log DIR] [name-substring ...]
"""
import os
import re
import shutil
import sys
import tempfile
import time

from harness import CONCORDE, ROOT, TESTS, first_error, run, text, tool_path

LLVM_BIN = os.path.expanduser(
    "~/.rustup/toolchains/nightly-2026-11-02-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin"
)
LLVM_READOBJ = os.path.join(LLVM_BIN, "llvm-readobj")
LLVM_OBJDUMP = os.path.join(LLVM_BIN, "llvm-objdump")

TARGET_SPECS = {
    "aarch64-unknown-linux-gnu": {
        "format": "Format: elf64-littleaarch64",
        "machine": "EM_AARCH64",
        "interp": "/lib/ld-linux-aarch64.so.1",
        "needed": ("libc.so.6", "libm.so.6", "libgcc_s.so.1"),
    },
    "x86_64-unknown-linux-gnu": {
        "format": "Format: elf64-x86-64",
        "machine": "EM_X86_64",
        "interp": "/lib64/ld-linux-x86-64.so.2",
        "needed": ("libc.so.6", "libm.so.6", "libgcc_s.so.1"),
    },
}

DEFAULT_TARGETS = [
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-gnu",
]

CC_MISSING_MARKERS = (
    "failed to find tool \"aarch64-linux-gnu-gcc\"",
    "failed to find tool \"x86_64-linux-gnu-gcc\"",
    "failed to find tool \"aarch64-linux-gnu-cc\"",
    "failed to find tool \"x86_64-linux-gnu-cc\"",
    "ToolNotFound",
    "command did not execute successfully (status code exit status:",
)


def find_tool(name):
    p = tool_path(name)
    if os.path.isfile(p):
        return p
    home = os.path.expanduser("~")
    for d in (
        os.path.join(home, ".rustup", "toolchains", "stable-aarch64-apple-darwin", "bin"),
        os.path.join(home, ".cargo", "bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
    ):
        cand = os.path.join(d, name)
        if os.path.isfile(cand):
            return cand
    return shutil.which(name) or p


def is_offline_cache_miss(err_s):
    """Detect unambiguous Cargo `--offline` registry cache misses before `RUSTC` is invoked."""
    return "error: failed to download `" in err_s and "offline" in err_s and "Compiling " not in err_s


def is_missing_c_cross_compiler(err_s):
    """Detect unambiguous `cc` build-script failures due to missing Linux C cross-compiler."""
    if "error occurred in cc-rs" in err_s or "cc-rs:" in err_s:
        if any(m in err_s for m in ("ToolNotFound", "failed to find tool", "linux-gnu-gcc", "linux-gnu-cc")):
            return True
    if "failed to find tool" in err_s and ("linux-gnu-gcc" in err_s or "linux-gnu-cc" in err_s):
        return True
    return False


def inspect_elf_and_disasm(path, spec):
    with open(path, "rb") as f:
        hdr = f.read(20)
    if len(hdr) < 20 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
        return ("ELF", f"not ELF64 little-endian (magic={hdr[:4]!r})", 0, 0)

    rc, out, err, _ = run(
        [LLVM_READOBJ, "--file-header", "--program-headers", "--sections", "--dynamic-table", path],
        timeout=60,
    )
    if rc != 0:
        return ("ELF", f"llvm-readobj failed: {first_error(err)}", 0, 0)
    ro = text(out)
    if spec["format"] not in ro or spec["machine"] not in ro:
        return ("ELF", f"expected {spec['format']} / {spec['machine']}", 0, 0)
    if "SharedObject (0x3)" not in ro:
        return ("ELF", "expected ET_DYN PIE executable", 0, 0)
    for seg in ("PT_LOAD", "PT_INTERP", "PT_DYNAMIC", "PT_GNU_EH_FRAME", "PT_GNU_STACK"):
        if seg not in ro:
            return ("ELF", f"missing {seg}", 0, 0)
    with open(path, "rb") as f:
        raw = f.read()
    if spec["interp"].encode() not in raw:
        return ("ELF", f"missing PT_INTERP {spec['interp']!r}", 0, 0)
    for lib in spec["needed"]:
        if f"Shared library: [{lib}]" not in ro:
            return ("ELF", f"missing DT_NEEDED {lib!r}", 0, 0)
    m_entry = re.search(r"Entry:\s*(0x[0-9a-fA-F]+)", ro)
    if not m_entry or int(m_entry.group(1), 16) == 0:
        return ("ELF", "invalid or zero Entry address", 0, 0)
    entry = int(m_entry.group(1), 16)

    rc, dout, derr, _ = run([LLVM_OBJDUMP, "-d", "--no-show-raw-insn", path], timeout=120)
    if rc != 0:
        return ("DISASM", f"llvm-objdump failed: {first_error(derr)}", entry, 0)
    dis = text(dout)
    if "<unknown>" in dis:
        bad = next(l for l in dis.splitlines() if "<unknown>" in l)
        return ("DISASM", f"<unknown> instruction: {bad.strip()}", entry, 0)
    n_insns = sum(1 for l in dis.splitlines() if re.match(r"^\s*[0-9a-f]+:\s+\S+", l))
    if n_insns == 0:
        return ("DISASM", "llvm-objdump decoded 0 instructions", entry, 0)
    return ("PASS", "", entry, n_insns)


def find_output_binary(tdir, triple, proj):
    bin_dir = os.path.join(tdir, triple, "debug")
    if not os.path.isdir(bin_dir):
        return None
    exact = os.path.join(bin_dir, proj)
    if os.path.isfile(exact):
        return exact
    cands = sorted(
        os.path.join(bin_dir, f)
        for f in os.listdir(bin_dir)
        if os.path.isfile(os.path.join(bin_dir, f)) and "." not in f
    )
    return cands[0] if cands else None


def audit_one(proj, triple, spec, work_dir, cargo_bin, tool_dir, concorde_bin, jobs, fail_log_dir):
    pdir = os.path.join(TESTS, "cargo", proj)
    tdir = os.path.join(work_dir, f"{triple}_{proj}")
    env = dict(os.environ)
    for k in (
        "RUSTC_BOOTSTRAP",
        "CONCORDE_TRACE",
        "RUSTC",
        "RUSTC_WRAPPER",
        "CARGO_TARGET_DIR",
        "CONCORDE_CG",
    ):
        env.pop(k, None)
    env["PATH"] = tool_dir + ":" + env.get("PATH", "")
    env["RUSTC"] = concorde_bin
    env["CARGO_TARGET_DIR"] = tdir
    env["CARGO_BUILD_JOBS"] = str(jobs)
    env["CARGO_TERM_COLOR"] = "never"

    cmd = [cargo_bin, "build", "--offline", "--locked", "--target", triple]
    try:
        rc, err, ms = 0, b"", 0.0
        for attempt in range(3):
            shutil.rmtree(tdir, ignore_errors=True)
            rc, _, err, ms = run(cmd, timeout=300, env=env, cwd=pdir)
            err_s = text(err)
            silent = rc == "timeout" or (
                rc != 0 and not any("error" in l.lower() for l in err_s.splitlines())
            )
            if not silent or attempt == 2:
                break
            print(f"    note: {proj} [{triple}] died silently ({rc}); retrying", flush=True)

        err_s = text(err)
        if rc != 0:
            if is_offline_cache_miss(err_s):
                return ("OFFLINE_DEP", first_error(err), ms, 0, 0, err_s)
            if is_missing_c_cross_compiler(err_s):
                return ("C_TOOLCHAIN", first_error(err), ms, 0, 0, err_s)
            if fail_log_dir:
                os.makedirs(fail_log_dir, exist_ok=True)
                with open(os.path.join(fail_log_dir, f"{triple}__{proj}.log"), "w") as f:
                    f.write(err_s)
            return ("FAIL", first_error(err), ms, 0, 0, err_s)

        if "failed to compile and abort if called" in err_s:
            stub_line = next(
                (l.strip() for l in err_s.splitlines() if "failed to compile and abort if called" in l),
                "reachable stubs detected",
            )
            if fail_log_dir:
                os.makedirs(fail_log_dir, exist_ok=True)
                with open(os.path.join(fail_log_dir, f"{triple}__{proj}.stubs.log"), "w") as f:
                    f.write(err_s)
            return ("STUBS", stub_line, ms, 0, 0, err_s)

        out_bin = find_output_binary(tdir, triple, proj)
        if not out_bin:
            return ("FAIL", f"no output binary found in {triple}/debug", ms, 0, 0, err_s)

        size = os.path.getsize(out_bin)
        status, detail, _entry, n_insns = inspect_elf_and_disasm(out_bin, spec)
        if status != "PASS" and fail_log_dir:
            os.makedirs(fail_log_dir, exist_ok=True)
            with open(os.path.join(fail_log_dir, f"{triple}__{proj}.{status.lower()}.log"), "w") as f:
                f.write(f"{detail}\n")
        return (status, detail, ms, size, n_insns, err_s)
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def main():
    args = sys.argv[1:]
    targets = list(DEFAULT_TARGETS)
    jobs = 6
    concorde_bin = CONCORDE
    fail_log_dir = None
    filters = []
    while args:
        a = args.pop(0)
        if a == "--targets":
            targets = [t.strip() for t in args.pop(0).split(",") if t.strip()]
        elif a == "--jobs":
            jobs = int(args.pop(0))
        elif a == "--concorde":
            concorde_bin = os.path.abspath(args.pop(0))
        elif a == "--fail-log":
            fail_log_dir = os.path.abspath(args.pop(0))
        elif a in ("-h", "--help"):
            sys.exit(__doc__)
        elif a.startswith("--"):
            sys.exit(f"unknown option: {a}\n\n{__doc__}")
        else:
            filters.append(a)

    for t in targets:
        if t not in TARGET_SPECS:
            sys.exit(f"unsupported target {t!r}; supported: {', '.join(TARGET_SPECS)}")

    for tool in (concorde_bin, LLVM_READOBJ, LLVM_OBJDUMP):
        if not os.path.isfile(tool):
            sys.exit(f"required binary not found: {tool}")

    cargo_bin = find_tool("cargo")
    tool_dir = os.path.dirname(os.path.abspath(cargo_bin))
    cargo_root = os.path.join(TESTS, "cargo")
    progs = sorted(
        d for d in os.listdir(cargo_root)
        if os.path.isfile(os.path.join(cargo_root, d, "Cargo.toml"))
    )
    if filters:
        progs = [p for p in progs if any(f in p for f in filters)]
    if not progs:
        sys.exit("no cargo corpus projects matched")

    work_dir = tempfile.mkdtemp(prefix=f"concorde_cross_audit_{os.getpid()}_")
    t_start = time.perf_counter()
    overall_hard_fails = 0
    summaries = []

    try:
        for triple in targets:
            spec = TARGET_SPECS[triple]
            print(f"\n=== Cross-Target Corpus Audit: {triple} ({len(progs)} projects) ===", flush=True)
            counts = {"PASS": 0, "C_TOOLCHAIN": 0, "OFFLINE_DEP": 0, "STUBS": 0, "ELF": 0, "DISASM": 0, "FAIL": 0}
            total_insns = 0
            total_bytes = 0
            issues = []
            env_skips = []
            t_target = time.perf_counter()

            for idx, proj in enumerate(progs, start=1):
                status, detail, ms, size, n_insns, _err_s = audit_one(
                    proj, triple, spec, work_dir, cargo_bin, tool_dir, concorde_bin, jobs, fail_log_dir
                )
                counts[status] += 1
                total_insns += n_insns
                total_bytes += size
                if status == "PASS":
                    print(
                        f"  [{idx:3d}/{len(progs)}] PASS        {proj:<28s} {ms / 1e3:6.2f} s | "
                        f"{size / (1 << 20):6.2f} MiB | {n_insns:9,d} insns",
                        flush=True,
                    )
                elif status in ("C_TOOLCHAIN", "OFFLINE_DEP"):
                    env_skips.append((status, proj, detail))
                    print(
                        f"  [{idx:3d}/{len(progs)}] {status:<11s} {proj:<28s} {ms / 1e3:6.2f} s | {detail}",
                        flush=True,
                    )
                else:
                    issues.append((proj, status, detail))
                    print(
                        f"  [{idx:3d}/{len(progs)}] {status:<11s} {proj:<28s} {ms / 1e3:6.2f} s | {detail}",
                        flush=True,
                    )

            dt_target = time.perf_counter() - t_target
            hard_fails = counts["FAIL"] + counts["STUBS"] + counts["ELF"] + counts["DISASM"]
            overall_hard_fails += hard_fails
            summaries.append((triple, counts, total_insns, total_bytes, dt_target, env_skips, issues))

        total_dt = time.perf_counter() - t_start
        print(f"\n================ CROSS CORPUS AUDIT SUMMARY ({total_dt:.1f} s) ================", flush=True)
        for triple, counts, total_insns, total_bytes, dt_target, env_skips, issues in summaries:
            pure_total = len(progs) - counts["C_TOOLCHAIN"] - counts["OFFLINE_DEP"]
            print(
                f"  {triple}: PASS {counts['PASS']}/{pure_total} pure-Rust "
                f"(total {len(progs)}, C_TOOLCHAIN={counts['C_TOOLCHAIN']}, OFFLINE_DEP={counts['OFFLINE_DEP']}, "
                f"FAIL={counts['FAIL']}, STUBS={counts['STUBS']}, ELF={counts['ELF']}, DISASM={counts['DISASM']}) | "
                f"{total_bytes / (1 << 20):.1f} MiB | {total_insns:,d} decoded insns | {dt_target:.1f} s",
                flush=True,
            )
            for status, proj, detail in env_skips:
                print(f"    [{status}] {proj}: {detail}", flush=True)
            for proj, status, detail in issues:
                print(f"    [{status}] {proj}: {detail}", flush=True)

        if overall_hard_fails == 0:
            print("\nCROSS_CORPUS_AUDIT_OK", flush=True)
        else:
            print(f"\nCROSS_CORPUS_AUDIT_FAILED ({overall_hard_fails} failures)", flush=True)
            sys.exit(1)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
