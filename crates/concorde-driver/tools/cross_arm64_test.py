#!/usr/bin/env python3
"""Wave 40 cross-compilation verification for generic ARM64 ELF64 targets
(`aarch64-unknown-none`, `aarch64-unknown-linux-gnu`, `aarch64-unknown-linux-musl`)
plus `--print target-list` / `--print cfg --target <triple>` across all 7 1.0 triples.

usage: cross_arm64_test.py [--keep] [--skip-cargo] [--only-cargo NAME ...]

All temporary build artifacts live under `/tmp/concorde_cross_arm64_*` and are deleted
immediately after each check (and on exit unless `--keep` is given).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

from harness import CONCORDE, ROOT, TESTS, first_error, run, text, tool_path

LLVM_BIN = os.path.expanduser(
    "~/.rustup/toolchains/nightly-2026-11-02-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin"
)
LLVM_READOBJ = os.path.join(LLVM_BIN, "llvm-readobj")
LLVM_OBJDUMP = os.path.join(LLVM_BIN, "llvm-objdump")

ALL_TRIPLES = [
    ("aarch64-apple-darwin", "aarch64", "macos", ""),
    ("aarch64-unknown-linux-gnu", "aarch64", "linux", "gnu"),
    ("aarch64-unknown-linux-musl", "aarch64", "linux", "musl"),
    ("aarch64-unknown-none", "aarch64", "none", ""),
    ("x86_64-apple-darwin", "x86_64", "macos", ""),
    ("x86_64-unknown-linux-gnu", "x86_64", "linux", "gnu"),
    ("x86_64-unknown-linux-musl", "x86_64", "linux", "musl"),
]

BARE_METAL_SRC = """\
#![no_std]
#![no_main]

use core::panic::PanicInfo;

#[inline(never)]
fn fib(n: u64) -> u64 {
    let (mut a, mut b) = (0u64, 1u64);
    let mut i = 0u64;
    while i < n {
        let c = a.wrapping_add(b);
        a = b;
        b = c;
        i += 1;
    }
    a
}

#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    let mut acc = fib(20);
    loop {
        acc = acc.wrapping_add(1);
        core::hint::black_box(acc);
    }
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {}
}
"""

CARGO_PROJECTS = [
    "c01_itoa",
    "c10_hashbrown",
    "c22_regex",
    "p02_serde_derive",
    "c76_tokio",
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


def check_elf_magic(path):
    with open(path, "rb") as f:
        hdr = f.read(20)
    if len(hdr) < 20 or hdr[:4] != b"\x7fELF":
        raise RuntimeError(f"{path}: not an ELF file (magic={hdr[:4]!r})")
    if hdr[4] != 2 or hdr[5] != 1:
        raise RuntimeError(f"{path}: expected ELF64 little-endian (class={hdr[4]} data={hdr[5]})")


def inspect_elf(path, *, expect_type, expect_interp=None, expect_needed=(), expect_eh_frame=False):
    check_elf_magic(path)
    rc, out, err, _ = run(
        [LLVM_READOBJ, "--file-header", "--program-headers", "--sections", "--dynamic-table", "--symbols", path],
        timeout=60,
    )
    if rc != 0:
        raise RuntimeError(f"llvm-readobj failed on {path}: {first_error(err)}\n{text(err)[:600]}")
    ro = text(out)
    if "Format: elf64-littleaarch64" not in ro:
        raise RuntimeError(f"{path}: expected elf64-littleaarch64 in llvm-readobj")
    if "EM_AARCH64" not in ro:
        raise RuntimeError(f"{path}: expected EM_AARCH64 in llvm-readobj")
    if expect_type not in ro:
        raise RuntimeError(f"{path}: expected ELF type {expect_type!r} in llvm-readobj")
    if "PT_LOAD" not in ro:
        raise RuntimeError(f"{path}: missing PT_LOAD segment")
    m_entry = re.search(r"Entry:\s*(0x[0-9a-fA-F]+)", ro)
    if not m_entry or int(m_entry.group(1), 16) == 0:
        raise RuntimeError(f"{path}: invalid or zero Entry address")

    if expect_interp is None:
        if "PT_INTERP" in ro:
            raise RuntimeError(f"{path}: unexpected PT_INTERP in bare-metal ELF")
        if "PT_DYNAMIC" in ro:
            raise RuntimeError(f"{path}: unexpected PT_DYNAMIC in bare-metal ELF")
    else:
        if "PT_INTERP" not in ro or "PT_DYNAMIC" not in ro:
            raise RuntimeError(f"{path}: missing PT_INTERP or PT_DYNAMIC")
        with open(path, "rb") as f:
            raw = f.read()
        if expect_interp.encode() not in raw:
            raise RuntimeError(f"{path}: missing PT_INTERP string {expect_interp!r}")
        for lib in expect_needed:
            if f"Shared library: [{lib}]" not in ro:
                raise RuntimeError(f"{path}: missing DT_NEEDED {lib!r}")

    if expect_eh_frame:
        if "PT_GNU_EH_FRAME" not in ro:
            raise RuntimeError(f"{path}: missing PT_GNU_EH_FRAME")
        if "PT_GNU_STACK" not in ro:
            raise RuntimeError(f"{path}: missing PT_GNU_STACK")

    # Verify disassembly succeeds cleanly via llvm-objdump.
    rc, dout, derr, _ = run([LLVM_OBJDUMP, "-d", "--no-show-raw-insn", path], timeout=60)
    if rc != 0:
        raise RuntimeError(f"llvm-objdump failed on {path}: {first_error(derr)}\n{text(derr)[:600]}")
    dis = text(dout)
    if "<unknown>" in dis:
        bad = next(l for l in dis.splitlines() if "<unknown>" in l)
        raise RuntimeError(f"{path}: invalid AArch64 encoding in disassembly: {bad.strip()}")
    n_insns = sum(1 for l in dis.splitlines() if re.match(r"^\s*[0-9a-f]+:\s+\S+", l))
    return int(m_entry.group(1), 16), n_insns


def verify_target_prints():
    print("[1/4] Verifying --print target-list and --print cfg across all 7 1.0 triples", flush=True)
    rc, out, err, _ = run([CONCORDE, "rustc", "--print", "target-list"], timeout=30, cwd=ROOT)
    if rc != 0:
        raise RuntimeError(f"--print target-list failed: {first_error(err)}")
    listed = set(text(out).splitlines())
    for triple, arch, os_name, env_name in ALL_TRIPLES:
        if triple not in listed:
            raise RuntimeError(f"--print target-list missing {triple!r} (got {sorted(listed)})")
        rc, cout, cerr, _ = run([CONCORDE, "rustc", "--print", "cfg", "--target", triple], timeout=30, cwd=ROOT)
        if rc != 0:
            raise RuntimeError(f"--print cfg --target {triple} failed: {first_error(cerr)}")
        cfgs = set(text(cout).splitlines())
        for want in (f'target_arch="{arch}"', f'target_os="{os_name}"', f'target_env="{env_name}"'):
            if want not in cfgs:
                raise RuntimeError(f"--print cfg --target {triple} missing {want!r}")
        rc, lout, lerr, _ = run([CONCORDE, "rustc", "--print", "target-libdir", "--target", triple], timeout=30, cwd=ROOT)
        if rc != 0 or f"/lib/rustlib/{triple}/lib" not in text(lout):
            raise RuntimeError(f"--print target-libdir --target {triple} unexpected: rc={rc} out={text(lout)!r} err={text(lerr)!r}")
    # Unknown target must fail cleanly.
    rc, _, _, _ = run([CONCORDE, "rustc", "--print", "cfg", "--target", "sparc64-unknown-none"], timeout=30, cwd=ROOT)
    if rc == 0:
        raise RuntimeError("expected unknown target triple to exit non-zero")
    print(f"  all {len(ALL_TRIPLES)} 1.0 triples verified (target-list, cfg, target-libdir, unknown-target error)", flush=True)


def verify_bare_metal(work_dir):
    print("\n[2/4] Bare-metal #![no_std] cross-compilation (aarch64-unknown-none)", flush=True)
    src = os.path.join(work_dir, "bare.rs")
    out_bin = os.path.join(work_dir, "bare.elf")
    with open(src, "w") as f:
        f.write(BARE_METAL_SRC)
    rc, _, err, ms = run(
        [CONCORDE, "build", "--target", "aarch64-unknown-none", src, "-o", out_bin],
        timeout=120,
        cwd=ROOT,
    )
    err_s = text(err)
    if rc != 0:
        raise RuntimeError(f"bare-metal build failed (rc={rc}): {first_error(err)}\n{err_s[-1200:]}")
    if "failed to compile and abort if called" in err_s:
        raise RuntimeError(f"bare-metal build has reachable stubs: {err_s}")
    entry, n_insns = inspect_elf(out_bin, expect_type="Executable (0x2)", expect_interp=None, expect_eh_frame=False)
    size = os.path.getsize(out_bin)
    print(
        f"  aarch64-unknown-none bare.elf: {ms:.1f} ms | {size:,} B | entry=0x{entry:x} | {n_insns} decoded AArch64 insns",
        flush=True,
    )


def detect_linux_arm64_runner():
    docker = find_tool("docker")
    if docker and os.path.isfile(docker):
        rc, out, _, _ = run([docker, "info", "--format", "{{.OSType}}/{{.Architecture}}"], timeout=10)
        if rc == 0 and "linux" in text(out).lower():
            # Verify an image is cached locally (offline-safe, no network pull).
            rc2, imgs, _, _ = run([docker, "images", "--format", "{{.Repository}}:{{.Tag}}"], timeout=10)
            if rc2 == 0:
                for line in text(imgs).splitlines():
                    if line and "<none>" not in line:
                        return ("docker", docker, line.strip())
    return None


def maybe_run_linux_elf(runner, bin_path, expected_stdout=None):
    if runner is None:
        return None
    kind, exe, image = runner
    if kind == "docker":
        bdir = os.path.dirname(os.path.abspath(bin_path))
        bname = os.path.basename(bin_path)
        rc, out, err, ms = run(
            [exe, "run", "--rm", "--platform", "linux/arm64", "-v", f"{bdir}:/work:ro", image, f"/work/{bname}"],
            timeout=60,
        )
        if rc != 0:
            raise RuntimeError(f"docker linux/arm64 exec of {bname} failed (rc={rc}): {text(err)[:400]}")
        out_s = text(out)
        if expected_stdout is not None and out_s != expected_stdout:
            raise RuntimeError(f"docker linux/arm64 stdout mismatch for {bname}: got {out_s!r} want {expected_stdout!r}")
        return ms
    return None


def verify_linux_hello(work_dir, runner):
    print("\n[3/4] Linux ARM64 std cross-compilation (examples/hello_m3.rs)", flush=True)
    hello_src = os.path.join(ROOT, "examples", "hello_m3.rs")
    specs = [
        ("aarch64-unknown-linux-gnu", "/lib/ld-linux-aarch64.so.1", ("libc.so.6", "libm.so.6", "libgcc_s.so.1")),
        ("aarch64-unknown-linux-musl", "/lib/ld-musl-aarch64.so.1", ("libc.so",)),
    ]
    for triple, interp, needed in specs:
        out_bin = os.path.join(work_dir, f"hello_m3.{triple}.elf")
        rc, _, err, ms = run(
            [CONCORDE, "build", "--target", triple, hello_src, "-o", out_bin],
            timeout=180,
            cwd=ROOT,
        )
        err_s = text(err)
        if rc != 0:
            raise RuntimeError(f"{triple} hello_m3 failed (rc={rc}): {first_error(err)}\n{err_s[-1500:]}")
        if "failed to compile and abort if called" in err_s:
            raise RuntimeError(f"{triple} hello_m3 has reachable stubs: {err_s}")
        entry, n_insns = inspect_elf(
            out_bin,
            expect_type="SharedObject (0x3)",
            expect_interp=interp,
            expect_needed=needed,
            expect_eh_frame=True,
        )
        size = os.path.getsize(out_bin)
        exec_note = ""
        if triple == "aarch64-unknown-linux-gnu" and runner is not None:
            ems = maybe_run_linux_elf(runner, out_bin, expected_stdout="ErisM3 total = 138\n")
            exec_note = f" | linux/arm64 exec OK ({ems:.0f} ms)"
        print(
            f"  {triple} hello_m3: {ms:.1f} ms | {size:,} B ({size / (1 << 20):.2f} MiB) | entry=0x{entry:x} | {n_insns} insns{exec_note}",
            flush=True,
        )


def verify_cargo_cross(work_dir, projects, runner):
    print("\n[4/4] Real Cargo cross-compilation (--target aarch64-unknown-linux-gnu)", flush=True)
    cargo_bin = find_tool("cargo")
    tool_dir = os.path.dirname(os.path.abspath(cargo_bin))
    cargo_root = os.path.join(TESTS, "cargo")
    for proj in projects:
        pdir = os.path.join(cargo_root, proj)
        if not os.path.isdir(pdir):
            raise RuntimeError(f"missing cargo corpus project: {pdir}")
        tdir = os.path.join(work_dir, f"cargo_{proj}")
        shutil.rmtree(tdir, ignore_errors=True)
        env = dict(os.environ)
        for k in ("RUSTC_BOOTSTRAP", "CONCORDE_TRACE", "RUSTC", "RUSTC_WRAPPER", "CARGO_TARGET_DIR"):
            env.pop(k, None)
        env["PATH"] = tool_dir + ":" + env.get("PATH", "")
        env["RUSTC"] = CONCORDE
        env["CARGO_TARGET_DIR"] = tdir
        env["CARGO_BUILD_JOBS"] = "6"
        env["CARGO_TERM_COLOR"] = "never"
        cmd = [cargo_bin, "build", "--offline", "--locked", "--target", "aarch64-unknown-linux-gnu"]
        rc, _, err, ms = run(cmd, timeout=300, env=env, cwd=pdir)
        err_s = text(err)
        if rc != 0:
            shutil.rmtree(tdir, ignore_errors=True)
            raise RuntimeError(f"cargo cross {proj} failed (rc={rc}): {first_error(err)}\n{err_s[-1500:]}")
        if "failed to compile and abort if called" in err_s:
            shutil.rmtree(tdir, ignore_errors=True)
            raise RuntimeError(f"cargo cross {proj} has reachable stubs: {err_s}")
        bin_dir = os.path.join(tdir, "aarch64-unknown-linux-gnu", "debug")
        cands = [
            os.path.join(bin_dir, f)
            for f in os.listdir(bin_dir)
            if os.path.isfile(os.path.join(bin_dir, f)) and "." not in f
        ]
        if not cands:
            shutil.rmtree(tdir, ignore_errors=True)
            raise RuntimeError(f"cargo cross {proj}: no output binary found in {bin_dir}")
        out_bin = cands[0]
        entry, n_insns = inspect_elf(
            out_bin,
            expect_type="SharedObject (0x3)",
            expect_interp="/lib/ld-linux-aarch64.so.1",
            expect_needed=("libc.so.6", "libm.so.6", "libgcc_s.so.1"),
            expect_eh_frame=True,
        )
        size = os.path.getsize(out_bin)
        exec_note = ""
        if runner is not None:
            ems = maybe_run_linux_elf(runner, out_bin)
            exec_note = f" | linux/arm64 exec OK ({ems:.0f} ms)"
        print(
            f"  {proj}: {ms / 1e3:.2f} s | {size:,} B ({size / (1 << 20):.2f} MiB) | entry=0x{entry:x} | {n_insns} insns{exec_note}",
            flush=True,
        )
        shutil.rmtree(tdir, ignore_errors=True)


def main():
    args = sys.argv[1:]
    keep = False
    skip_cargo = False
    only_cargo = []
    while args:
        a = args.pop(0)
        if a == "--keep":
            keep = True
        elif a == "--skip-cargo":
            skip_cargo = True
        elif a == "--only-cargo":
            only_cargo.extend(args)
            break
        else:
            sys.exit(__doc__)

    for tool in (CONCORDE, LLVM_READOBJ, LLVM_OBJDUMP):
        if not os.path.isfile(tool):
            sys.exit(f"required binary not found: {tool}")

    runner = detect_linux_arm64_runner()
    if runner is None:
        print("(note: no running docker/lima linux/arm64 runtime detected; running full ELF64 structural + disassembly + Cargo cross checks)", flush=True)
    else:
        print(f"(live linux/arm64 execution enabled via {runner[0]} image {runner[2]})", flush=True)

    work_dir = tempfile.mkdtemp(prefix="concorde_cross_arm64_")
    t0 = time.perf_counter()
    try:
        if not only_cargo:
            verify_target_prints()
            verify_bare_metal(work_dir)
            verify_linux_hello(work_dir, runner)
        if not skip_cargo:
            verify_cargo_cross(work_dir, only_cargo or CARGO_PROJECTS, runner)
        print(f"\nCROSS_ARM64_OK in {time.perf_counter() - t0:.2f} s", flush=True)
    finally:
        if keep:
            print(f"(kept work dir: {work_dir})", flush=True)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
