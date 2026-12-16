#!/usr/bin/env python3
"""Wave 41 x86_64 cross-compilation verification across all 3 x86_64 Concorde 1.0 targets:
- `x86_64-apple-darwin` (direct Mach-O `CPU_TYPE_X86_64`)
- `x86_64-unknown-linux-gnu` (direct ELF64 `EM_X86_64` PIE, `/lib64/ld-linux-x86-64.so.2`)
- `x86_64-unknown-linux-musl` (direct ELF64 `EM_X86_64` PIE, `/lib/ld-musl-x86_64.so.1`)

Verifies:
1. GPU default vs `CONCORDE_CG=cpu` byte-identical output (`SHA-256` match) on `examples/hello_m3.rs`
   for all 3 x86_64 targets, 0 reachable stubs, container validity (`llvm-readobj` / `otool -hlv`),
   and `llvm-objdump -d` 0 `<unknown>` instructions across ~350k+ decoded x86_64 instructions.
2. Real Cargo cross-builds (`--target x86_64-unknown-linux-gnu` AND `--target x86_64-apple-darwin`)
   across 8 flagship Cargo corpus crates (`c01_itoa`, `c10_hashbrown`, `c17_indexmap`,
   `c20_regex_syntax`, `c22_regex`, `p02_serde_derive`, `c76_tokio`, `c80_rkyv`), verifying
   0 reachable stubs, container headers, and 0 `<unknown>` instructions via `llvm-objdump -d`.

usage: cross_x86_64_test.py [--keep] [--skip-cargo] [--only-cargo NAME ...] [--target TRIPLE]

All temporary build artifacts live under `/tmp/concorde_cross_x86_64_*` and are deleted
immediately after each check (and on exit unless `--keep` is given).
"""
import hashlib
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
OTOOL = "/usr/bin/otool"

X86_HELLO_SPECS = [
    ("x86_64-apple-darwin", "macho", None, ()),
    ("x86_64-unknown-linux-gnu", "elf", "/lib64/ld-linux-x86-64.so.2", ("libc.so.6", "libm.so.6", "libgcc_s.so.1")),
    ("x86_64-unknown-linux-musl", "elf", "/lib/ld-musl-x86_64.so.1", ("libc.so",)),
]

CARGO_PROJECTS = [
    "c01_itoa",
    "c10_hashbrown",
    "c17_indexmap",
    "c20_regex_syntax",
    "c22_regex",
    "p02_serde_derive",
    "c76_tokio",
    "c80_rkyv",
]

CARGO_TARGETS = [
    ("x86_64-unknown-linux-gnu", "elf", "/lib64/ld-linux-x86-64.so.2", ("libc.so.6", "libm.so.6", "libgcc_s.so.1")),
    ("x86_64-apple-darwin", "macho", None, ()),
]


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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_disasm(path):
    rc, dout, derr, _ = run([LLVM_OBJDUMP, "-d", "--no-show-raw-insn", path], timeout=120)
    if rc != 0:
        raise RuntimeError(f"llvm-objdump failed on {path}: {first_error(derr)}\n{text(derr)[:600]}")
    dis = text(dout)
    if "<unknown>" in dis:
        bad = next(l for l in dis.splitlines() if "<unknown>" in l)
        raise RuntimeError(f"{path}: invalid x86_64 encoding in disassembly: {bad.strip()}")
    n_insns = sum(1 for l in dis.splitlines() if re.match(r"^\s*[0-9a-f]+:\s+\S+", l))
    if n_insns == 0:
        raise RuntimeError(f"{path}: llvm-objdump decoded 0 x86_64 instructions")
    return n_insns


def inspect_elf_x86(path, expect_interp, expect_needed):
    with open(path, "rb") as f:
        hdr = f.read(20)
    if len(hdr) < 20 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
        raise RuntimeError(f"{path}: expected ELF64 little-endian binary")
    rc, out, err, _ = run(
        [LLVM_READOBJ, "--file-header", "--program-headers", "--sections", "--dynamic-table", path],
        timeout=60,
    )
    if rc != 0:
        raise RuntimeError(f"llvm-readobj failed on {path}: {first_error(err)}\n{text(err)[:600]}")
    ro = text(out)
    if "Format: elf64-x86-64" not in ro or "EM_X86_64" not in ro:
        raise RuntimeError(f"{path}: expected elf64-x86-64 / EM_X86_64 in llvm-readobj")
    if "SharedObject (0x3)" not in ro:
        raise RuntimeError(f"{path}: expected ET_DYN PIE executable")
    for seg in ("PT_LOAD", "PT_INTERP", "PT_DYNAMIC", "PT_GNU_EH_FRAME", "PT_GNU_STACK"):
        if seg not in ro:
            raise RuntimeError(f"{path}: missing {seg}")
    with open(path, "rb") as f:
        raw = f.read()
    if expect_interp.encode() not in raw:
        raise RuntimeError(f"{path}: missing PT_INTERP string {expect_interp!r}")
    for lib in expect_needed:
        if f"Shared library: [{lib}]" not in ro:
            raise RuntimeError(f"{path}: missing DT_NEEDED {lib!r}")
    m_entry = re.search(r"Entry:\s*(0x[0-9a-fA-F]+)", ro)
    if not m_entry or int(m_entry.group(1), 16) == 0:
        raise RuntimeError(f"{path}: invalid or zero Entry address")
    return int(m_entry.group(1), 16), inspect_disasm(path)


def inspect_macho_x86(path):
    with open(path, "rb") as f:
        hdr = f.read(8)
    if len(hdr) < 8 or hdr[:4] != b"\xcf\xfa\xed\xfe":
        raise RuntimeError(f"{path}: expected 64-bit Mach-O binary")
    rc, out, err, _ = run([OTOOL, "-hlv", path], timeout=60)
    if rc != 0:
        raise RuntimeError(f"otool -hlv failed on {path}: {first_error(err)}\n{text(err)[:600]}")
    ot = text(out)
    if "X86_64" not in ot:
        raise RuntimeError(f"{path}: expected X86_64 CPU type in otool -h")
    if "EXECUTE" not in ot:
        raise RuntimeError(f"{path}: expected MH_EXECUTE in otool -h")
    for lc in ("LC_MAIN", "LC_DYLD_CHAINED_FIXUPS", "LC_LOAD_DYLINKER", "LC_LOAD_DYLIB"):
        if lc not in ot:
            raise RuntimeError(f"{path}: missing {lc} in otool -lv")
    if "/usr/lib/libSystem.B.dylib" not in ot:
        raise RuntimeError(f"{path}: missing /usr/lib/libSystem.B.dylib in otool -lv")
    m_entry = re.search(r"entryoff\s+(\d+)", ot)
    entry = int(m_entry.group(1)) if m_entry else 0
    if entry == 0:
        raise RuntimeError(f"{path}: zero LC_MAIN entryoff")
    return entry, inspect_disasm(path)


def inspect_binary(path, kind, interp, needed):
    if kind == "elf":
        return inspect_elf_x86(path, interp, needed)
    return inspect_macho_x86(path)


def verify_hello_gpu_vs_cpu(work_dir, only_target=None):
    print("[1/3] x86_64 hello_m3.rs GPU vs CPU byte-identical + container + disasm verification", flush=True)
    hello_src = os.path.join(ROOT, "examples", "hello_m3.rs")
    for triple, kind, interp, needed in X86_HELLO_SPECS:
        if only_target and triple != only_target:
            continue
        # Same basename in separate directories so Mach-O ad-hoc signature identifiers (if any) match bit-for-bit.
        gpu_dir = os.path.join(work_dir, f"hello_gpu_{triple}")
        cpu_dir = os.path.join(work_dir, f"hello_cpu_{triple}")
        os.makedirs(gpu_dir, exist_ok=True)
        os.makedirs(cpu_dir, exist_ok=True)
        gpu_bin = os.path.join(gpu_dir, "hello_m3")
        cpu_bin = os.path.join(cpu_dir, "hello_m3")

        env_gpu = dict(os.environ)
        env_gpu.pop("CONCORDE_CG", None)
        rc, _, err, ms_gpu = run(
            [CONCORDE, "build", "--target", triple, hello_src, "-o", gpu_bin],
            timeout=180,
            env=env_gpu,
            cwd=ROOT,
        )
        err_s = text(err)
        if rc != 0:
            raise RuntimeError(f"{triple} (GPU) hello_m3 failed (rc={rc}): {first_error(err)}\n{err_s[-1500:]}")
        if "failed to compile and abort if called" in err_s:
            raise RuntimeError(f"{triple} (GPU) hello_m3 has reachable stubs: {err_s}")

        env_cpu = dict(env_gpu, CONCORDE_CG="cpu")
        rc, _, err, ms_cpu = run(
            [CONCORDE, "build", "--target", triple, hello_src, "-o", cpu_bin],
            timeout=180,
            env=env_cpu,
            cwd=ROOT,
        )
        err_s = text(err)
        if rc != 0:
            raise RuntimeError(f"{triple} (CPU) hello_m3 failed (rc={rc}): {first_error(err)}\n{err_s[-1500:]}")
        if "failed to compile and abort if called" in err_s:
            raise RuntimeError(f"{triple} (CPU) hello_m3 has reachable stubs: {err_s}")

        h_gpu = sha256_file(gpu_bin)
        h_cpu = sha256_file(cpu_bin)
        if h_gpu != h_cpu:
            raise RuntimeError(f"{triple} hello_m3 GPU != CPU byte mismatch: {h_gpu} != {h_cpu}")

        entry, n_insns = inspect_binary(gpu_bin, kind, interp, needed)
        size = os.path.getsize(gpu_bin)
        print(
            f"  {triple}: GPU {ms_gpu:.1f} ms | CPU {ms_cpu:.1f} ms | {size:,} B ({size / (1 << 20):.2f} MiB) | "
            f"GPU==CPU BIT-EXACT ({h_gpu[:12]}..) | entry=0x{entry:x} | {n_insns:,} x86_64 insns",
            flush=True,
        )
        shutil.rmtree(gpu_dir, ignore_errors=True)
        shutil.rmtree(cpu_dir, ignore_errors=True)


def verify_cargo_target(step_label, triple, kind, interp, needed, work_dir, projects):
    print(f"\n{step_label} Real Cargo cross-builds (--target {triple})", flush=True)
    cargo_bin = find_tool("cargo")
    tool_dir = os.path.dirname(os.path.abspath(cargo_bin))
    cargo_root = os.path.join(TESTS, "cargo")
    for proj in projects:
        pdir = os.path.join(cargo_root, proj)
        if not os.path.isdir(pdir):
            raise RuntimeError(f"missing cargo corpus project: {pdir}")
        tdir = os.path.join(work_dir, f"cargo_{triple}_{proj}")
        shutil.rmtree(tdir, ignore_errors=True)
        env = dict(os.environ)
        for k in ("RUSTC_BOOTSTRAP", "CONCORDE_TRACE", "RUSTC", "RUSTC_WRAPPER", "CARGO_TARGET_DIR", "CONCORDE_CG"):
            env.pop(k, None)
        env["PATH"] = tool_dir + ":" + env.get("PATH", "")
        env["RUSTC"] = CONCORDE
        env["CARGO_TARGET_DIR"] = tdir
        env["CARGO_BUILD_JOBS"] = "6"
        env["CARGO_TERM_COLOR"] = "never"
        cmd = [cargo_bin, "build", "--offline", "--locked", "--target", triple]
        rc, _, err, ms = run(cmd, timeout=300, env=env, cwd=pdir)
        err_s = text(err)
        if rc != 0:
            shutil.rmtree(tdir, ignore_errors=True)
            raise RuntimeError(f"cargo cross {triple} {proj} failed (rc={rc}): {first_error(err)}\n{err_s[-1500:]}")
        if "failed to compile and abort if called" in err_s:
            shutil.rmtree(tdir, ignore_errors=True)
            raise RuntimeError(f"cargo cross {triple} {proj} has reachable stubs: {err_s}")
        bin_dir = os.path.join(tdir, triple, "debug")
        cands = [
            os.path.join(bin_dir, f)
            for f in os.listdir(bin_dir)
            if os.path.isfile(os.path.join(bin_dir, f)) and "." not in f
        ]
        if not cands:
            shutil.rmtree(tdir, ignore_errors=True)
            raise RuntimeError(f"cargo cross {triple} {proj}: no output binary found in {bin_dir}")
        out_bin = cands[0]
        entry, n_insns = inspect_binary(out_bin, kind, interp, needed)
        size = os.path.getsize(out_bin)
        print(
            f"  {proj}: {ms / 1e3:.2f} s | {size:,} B ({size / (1 << 20):.2f} MiB) | entry=0x{entry:x} | {n_insns:,} insns",
            flush=True,
        )
        shutil.rmtree(tdir, ignore_errors=True)


def main():
    args = sys.argv[1:]
    keep = False
    skip_cargo = False
    only_cargo = []
    only_target = None
    while args:
        a = args.pop(0)
        if a == "--keep":
            keep = True
        elif a == "--skip-cargo":
            skip_cargo = True
        elif a == "--target":
            only_target = args.pop(0)
        elif a == "--only-cargo":
            only_cargo.extend(args)
            break
        else:
            sys.exit(__doc__)

    for tool in (CONCORDE, LLVM_READOBJ, LLVM_OBJDUMP, OTOOL):
        if not os.path.isfile(tool):
            sys.exit(f"required binary not found: {tool}")

    work_dir = tempfile.mkdtemp(prefix="concorde_cross_x86_64_")
    t0 = time.perf_counter()
    try:
        if not only_cargo:
            verify_hello_gpu_vs_cpu(work_dir, only_target=only_target)
        if not skip_cargo:
            projs = only_cargo or CARGO_PROJECTS
            for idx, (triple, kind, interp, needed) in enumerate(CARGO_TARGETS, start=2):
                if only_target and triple != only_target:
                    continue
                verify_cargo_target(f"[{idx}/3]", triple, kind, interp, needed, work_dir, projs)
        print(f"\nCROSS_X86_64_OK in {time.perf_counter() - t0:.2f} s", flush=True)
    finally:
        if keep:
            print(f"(kept work dir: {work_dir})", flush=True)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
