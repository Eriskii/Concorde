#!/usr/bin/env python3
"""Multi-arch cross-compilation bundle builder & Rosetta 2 / native Linux verifier for Concorde CI.

Built on Apple Silicon (`macos-15` or local M-series Mac), this script:
  1. Cross-compiles an end-to-end verification suite across:
       - `x86_64-apple-darwin` (Mach-O 64-bit, verified live via Rosetta 2 `arch -x86_64` when available)
       - `aarch64-unknown-linux-gnu` + `aarch64-unknown-linux-musl` -> packaged into `<out>/linux-arm64/`
       - `x86_64-unknown-linux-gnu` + `x86_64-unknown-linux-musl` -> packaged into `<out>/linux-x86_64/`
       - `aarch64-unknown-none` (`#![no_std]` freestanding ELF64 structural verification)
  2. Verifies each suite item:
       - `hello_m3`: `examples/hello_m3.rs`
       - `unwind_eh`: `std::panic::catch_unwind` + RAII `Drop` counter (`.eh_frame` / LSDA / compact unwind)
       - `tls_threads`: 4-thread `thread_local!` mutation + join (`TPIDR_EL0` / `%fs:0` / Darwin `__thread_vars`)
       - `libffi_ci.{so,dylib}`: `--crate-type cdylib` exporting `#[no_mangle] extern "C"` fns (`Vec` heap + static)
       - `ffi_c_archive`: Rust binary linked with `-l static=ci_c_helper` against a `clang`/`ar`-built C `.a`
       - `static_pie_musl`: `-C target-feature=+crt-static` zero-`PT_INTERP` / zero-`DT_NEEDED` static-PIE ELF64
       - `std_musl`: full `std` (`Vec` + `HashMap` + threads) on `*-unknown-linux-musl`
       - Real Cargo crates cross-compiled with `--target`: `c01_itoa`, `c10_hashbrown`, `c22_regex`, `c76_tokio`
  3. Writes a self-contained `verify_bundle.py` + `manifest.json` into each Linux bundle directory so GitHub Actions
     `ubuntu-24.04-arm` and `ubuntu-24.04` jobs can download the artifact and run `python3 verify_bundle.py` natively
     with zero checkout or toolchain dependencies.

usage:
  ci_cross_bundle.py build --out /tmp/ci_bundles [--online] [--skip-rosetta] [--skip-cargo] [--concorde PATH]
"""
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

from harness import CONCORDE, ROOT, cargo_env, first_error, run, text, tool_path

CORPUS = os.path.join(ROOT, "crates", "concorde-driver", "tests", "cargo")
HELLO_M3 = os.path.join(ROOT, "examples", "hello_m3.rs")
CLANG = "/usr/bin/clang"
AR_BSD = "/usr/bin/ar"

CARGO_CROSS_CRATES = ["c01_itoa", "c10_hashbrown", "c22_regex", "c76_tokio"]

UNWIND_RS = r"""
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};

static DROPS: AtomicUsize = AtomicUsize::new(0);

struct Guard(&'static str);
impl Drop for Guard {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::SeqCst);
    }
}

#[inline(never)]
fn level2(n: i32) {
    let _g2 = Guard("l2");
    if n > 0 {
        panic!("boom-{n}");
    }
}

#[inline(never)]
fn level1(n: i32) {
    let _g1 = Guard("l1");
    let _g1b = Guard("l1b");
    level2(n);
}

fn main() {
    let res = catch_unwind(AssertUnwindSafe(|| level1(42)));
    let payload = res.expect_err("must catch panic");
    let msg = if let Some(s) = payload.downcast_ref::<String>() {
        s.as_str()
    } else if let Some(s) = payload.downcast_ref::<&str>() {
        *s
    } else {
        "<unknown>"
    };
    let drops = DROPS.load(Ordering::SeqCst);
    assert_eq!(drops, 3, "expected 3 RAII drops");
    assert_eq!(msg, "boom-42");
    println!("unwind_eh_ok: drops={drops} msg={msg}");
}
"""

TLS_THREADS_RS = r"""
use std::cell::Cell;
use std::thread;

thread_local! {
    static ACC: Cell<u64> = const { Cell::new(10) };
}

fn main() {
    ACC.with(|c| c.set(c.get() + 5));
    let mut handles = Vec::new();
    for tid in 1u64..=4 {
        handles.push(thread::spawn(move || {
            for _ in 0..50 {
                ACC.with(|c| c.set(c.get() + tid));
            }
            ACC.with(|c| c.get())
        }));
    }
    let mut vals: Vec<u64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    vals.sort_unstable();
    let main_v = ACC.with(|c| c.get());
    assert_eq!(main_v, 15);
    assert_eq!(vals, vec![60, 110, 160, 210]);
    println!("tls_threads_ok: main={main_v} threads={vals:?}");
}
"""

FFI_CDYLIB_RS = r"""
#[unsafe(no_mangle)]
pub static CI_MAGIC: i64 = 1337;

#[unsafe(no_mangle)]
pub extern "C" fn ci_add(a: i64, b: i64) -> i64 {
    a + b
}

#[unsafe(no_mangle)]
pub extern "C" fn ci_vec_sum(n: i64) -> i64 {
    let v: Vec<i64> = (1..=n).collect();
    v.into_iter().sum()
}
"""

C_ARCHIVE_SRC = r"""
typedef long long i64;

static const i64 WEIGHTS[4] = { 3, 5, 7, 11 };
static i64 OFFSET = 12;

i64 ci_c_transform(i64 a, i64 b) {
    return a * WEIGHTS[0] + b + OFFSET - 12;
}
"""

FFI_C_ARCHIVE_RS = r"""
unsafe extern "C" {
    fn ci_c_transform(a: i64, b: i64) -> i64;
}

fn main() {
    let v = unsafe { ci_c_transform(10, 12) };
    assert_eq!(v, 42);
    println!("ffi_c_archive_ok: {v}");
}
"""

# Minimal zero-libc Linux syscall CRT + entry for true zero-PT_INTERP / zero-DT_NEEDED static-PIE (`+crt-static`).
CRT_SYSCALL_C = r"""
typedef unsigned long usize;

extern int main(void);

void ci_linux_write(const char *buf, usize len) {
#if defined(__aarch64__)
    register long x8 __asm__("x8") = 64; /* SYS_write */
    register long x0 __asm__("x0") = 1;  /* stdout */
    register const char *x1 __asm__("x1") = buf;
    register usize x2 __asm__("x2") = len;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
#elif defined(__x86_64__)
    long rax = 1; /* SYS_write */
    long rdi = 1; /* stdout */
    __asm__ volatile(
        "syscall"
        : "+a"(rax)
        : "D"(rdi), "S"(buf), "d"(len)
        : "rcx", "r11", "memory"
    );
#endif
}

__attribute__((noreturn)) void ci_linux_exit(int code) {
#if defined(__aarch64__)
    register long x8 __asm__("x8") = 94; /* SYS_exit_group */
    register long x0 __asm__("x0") = code;
    __asm__ volatile("svc #0" : : "r"(x8), "r"(x0) : "memory");
#elif defined(__x86_64__)
    long rax = 231; /* SYS_exit_group */
    __asm__ volatile("syscall" : : "a"(rax), "D"((long)code) : "rcx", "r11", "memory");
#endif
    __builtin_unreachable();
}

__attribute__((noreturn)) void _start(void) {
    int rc = main();
    ci_linux_exit(rc);
}
"""

STATIC_PIE_MUSL_RS = r"""
#![no_std]
#![no_main]

use core::panic::PanicInfo;

unsafe extern "C" {
    fn ci_linux_write(buf: *const u8, len: usize);
    fn ci_linux_exit(code: i32) -> !;
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    unsafe { ci_linux_exit(1) }
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> i32 {
    let mut sum: u32 = 0;
    let mut i: u32 = 1;
    while i <= 10 {
        sum += i * i;
        i += 1;
    }
    let msg: &[u8] = if sum == 385 {
        b"static_pie_musl_ok: sum_sq_10=385\n"
    } else {
        b"static_pie_musl_fail\n"
    };
    unsafe { ci_linux_write(msg.as_ptr(), msg.len()) };
    if sum == 385 { 0 } else { 2 }
}
"""

STD_MUSL_RS = r"""
use std::collections::HashMap;
use std::thread;

fn main() {
    let mut map = HashMap::new();
    for i in 1..=8 {
        map.insert(i, i * i);
    }
    let h = thread::spawn(move || {
        let mut v: Vec<i32> = map.values().copied().collect();
        v.sort_unstable();
        v.into_iter().sum::<i32>()
    });
    let total = h.join().unwrap();
    assert_eq!(total, 204);
    println!("std_musl_ok: total={total}");
}
"""

BARE_METAL_RS = r"""
#![no_std]
#![no_main]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {}
}

#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    let mut acc: u64 = 0;
    let mut i: u64 = 1;
    while i <= 16 {
        acc = acc.wrapping_add(i * 3);
        i += 1;
    }
    unsafe {
        core::ptr::write_volatile(0x4001_0000 as *mut u64, acc);
    }
    loop {}
}
"""

ROSETTA_DLOPEN_C = r"""
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 3;
    }
    int64_t (*ci_add)(int64_t, int64_t) = dlsym(h, "ci_add");
    int64_t (*ci_vec_sum)(int64_t) = dlsym(h, "ci_vec_sum");
    int64_t *ci_magic = dlsym(h, "CI_MAGIC");
    if (!ci_add || !ci_vec_sum || !ci_magic) {
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 4;
    }
    int64_t a = ci_add(20, 22);
    int64_t s = ci_vec_sum(10);
    int64_t m = *ci_magic;
    printf("cdylib_ok: add=%lld sum=%lld magic=%lld\n", a, s, m);
    return (a == 42 && s == 55 && m == 1337) ? 0 : 5;
}
"""

# Self-contained verifier dropped into each Linux artifact bundle (zero repo dependencies).
VERIFY_BUNDLE_PY = r'''#!/usr/bin/env python3
"""Self-contained native Linux runtime verifier for Concorde cross-compiled CI artifacts."""
import ctypes
import json
import os
import platform
import shutil
import stat
import struct
import subprocess
import sys


def check_static_pie_elf(path):
    """Verify `path` is an ELF64 ET_DYN binary with zero PT_INTERP and zero DT_NEEDED."""
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"\x7fELF", f"{path}: not an ELF file"
    assert data[4] == 2 and data[5] == 1, f"{path}: expected 64-bit little-endian ELF"
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    assert e_type == 3, f"{path}: expected ET_DYN (3), got {e_type}"
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    has_interp = False
    for i in range(e_phnum):
        p_type = struct.unpack_from("<I", data, e_phoff + i * e_phentsize)[0]
        if p_type == 3:  # PT_INTERP
            has_interp = True
    assert not has_interp, f"{path}: static-PIE must have zero PT_INTERP segments"
    if shutil.which("readelf"):
        r = subprocess.run(["readelf", "-l", "-d", path], capture_output=True, text=True, check=True)
        assert "INTERP" not in r.stdout, f"{path}: readelf reports PT_INTERP:\n{r.stdout}"
        assert "(NEEDED)" not in r.stdout, f"{path}: readelf reports DT_NEEDED:\n{r.stdout}"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    print(f"=== Concorde Native Linux Runtime Verification ({manifest['bundle']} on {platform.machine()}) ===", flush=True)
    failures = 0

    for item in manifest["binaries"]:
        name = item["name"]
        path = os.path.join(here, item["file"])
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        if item.get("static_pie"):
            check_static_pie_elf(path)
        if item.get("requires_musl"):
            interp = manifest.get("musl_interp")
            if interp and not os.path.exists(interp):
                print(f"  [SKIP] {name}: {interp} not installed on runner", flush=True)
                continue
        r = subprocess.run([path], capture_output=True, text=True, timeout=60, cwd=here)
        ok = r.returncode == item.get("exit_code", 0)
        if "exact_stdout" in item:
            ok = ok and (r.stdout == item["exact_stdout"])
        if "contains_stdout" in item:
            ok = ok and (item["contains_stdout"] in r.stdout)
        if ok:
            tag = "static-PIE, 0 INTERP, 0 NEEDED" if item.get("static_pie") else "native exec"
            print(f"  [PASS] {name} ({tag})", flush=True)
        else:
            failures += 1
            print(f"  [FAIL] {name}: rc={r.returncode} (want {item.get('exit_code', 0)})", flush=True)
            print(f"    got stdout:  {r.stdout!r}", flush=True)
            if "exact_stdout" in item:
                print(f"    want stdout: {item['exact_stdout']!r}", flush=True)
            if "contains_stdout" in item:
                print(f"    want substr: {item['contains_stdout']!r}", flush=True)
            if r.stderr:
                print(f"    stderr:      {r.stderr[:400]!r}", flush=True)

    for lib_item in manifest.get("cdylibs", []):
        name = lib_item["name"]
        path = os.path.join(here, lib_item["file"])
        try:
            lib = ctypes.CDLL(path)
            lib.ci_add.argtypes = [ctypes.c_int64, ctypes.c_int64]
            lib.ci_add.restype = ctypes.c_int64
            lib.ci_vec_sum.argtypes = [ctypes.c_int64]
            lib.ci_vec_sum.restype = ctypes.c_int64
            a = lib.ci_add(20, 22)
            s = lib.ci_vec_sum(10)
            m = ctypes.c_int64.in_dll(lib, "CI_MAGIC").value
            assert (a, s, m) == (42, 55, 1337), f"got {(a, s, m)}"
            print(f"  [PASS] {name} (ctypes.CDLL live: add={a}, sum={s}, magic={m})", flush=True)
        except Exception as e:
            failures += 1
            print(f"  [FAIL] {name}: {e}", flush=True)

    if failures:
        sys.exit(f"\nBUNDLE_VERIFY_FAILED: {failures} failure(s)")
    print(f"\nBUNDLE_VERIFY_OK ({manifest['bundle']})", flush=True)


if __name__ == "__main__":
    main()
'''


def find_llvm_ar():
    found = shutil.which("llvm-ar")
    if found:
        return found
    rustc = tool_path("rustc")
    rc, out, _, _ = run([rustc, "--print", "sysroot"], timeout=15)
    if rc == 0:
        sr = text(out).strip()
        for p in glob.glob(os.path.join(sr, "lib", "rustlib", "*", "bin", "llvm-ar")):
            if os.path.isfile(p):
                return p
    home = os.path.expanduser("~")
    for p in sorted(glob.glob(os.path.join(home, ".rustup", "toolchains", "*", "lib", "rustlib", "*", "bin", "llvm-ar")), reverse=True):
        if os.path.isfile(p):
            return p
    for cand in ("/opt/homebrew/opt/llvm/bin/llvm-ar", "/usr/local/opt/llvm/bin/llvm-ar"):
        if os.path.isfile(cand):
            return cand
    raise RuntimeError("llvm-ar not found (install rustup component `llvm-tools` or LLVM)")


def clean_concorde_env():
    env = dict(os.environ)
    for k in ("RUSTC", "RUSTC_WRAPPER", "RUSTC_BOOTSTRAP", "CONCORDE_TRACE", "CARGO_TARGET_DIR"):
        env.pop(k, None)
    cargo = tool_path("cargo")
    env["PATH"] = os.path.dirname(os.path.abspath(cargo)) + ":" + env.get("PATH", "")
    return env


def concorde_build(concorde_bin, args, env, cwd):
    rc, out, err, ms = run([concorde_bin] + args, timeout=300, env=env, cwd=cwd)
    if rc != 0:
        raise RuntimeError(f"concorde failed (rc={rc}): {' '.join(args)}\n{text(err)[-1500:]}")
    return ms


def compile_c_archive(c_src, triple, ar_tool, work_dir, name, extra_cflags=()):
    obj = os.path.join(work_dir, f"{name}.o")
    ar = os.path.join(work_dir, f"lib{name}.a")
    cmd = [
        CLANG,
        f"--target={triple}",
        "-c",
        "-O2",
        "-fPIC",
        "-fno-exceptions",
        "-fno-asynchronous-unwind-tables",
        *extra_cflags,
        c_src,
        "-o",
        obj,
    ]
    rc, _, err, _ = run(cmd, timeout=60, cwd=work_dir)
    if rc != 0:
        raise RuntimeError(f"clang ({triple}) failed: {text(err)[-1000:]}")
    rc, _, err, _ = run([ar_tool, "rcs", ar, obj], timeout=30, cwd=work_dir)
    if rc != 0:
        raise RuntimeError(f"{ar_tool} failed ({triple}): {text(err)[-1000:]}")
    return ar


def verify_bare_metal_elf(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"\x7fELF", f"{path}: not ELF"
    assert data[4] == 2 and data[5] == 1, f"{path}: expected ELF64 LE"
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    assert e_type == 2, f"{path}: expected ET_EXEC (2), got {e_type}"
    assert e_machine == 183, f"{path}: expected EM_AARCH64 (183), got {e_machine}"
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    for i in range(e_phnum):
        p_type = struct.unpack_from("<I", data, e_phoff + i * e_phentsize)[0]
        assert p_type not in (2, 3), f"{path}: bare-metal ELF must not have PT_DYNAMIC or PT_INTERP (got {p_type})"
    return len(data)


def verify_static_pie_elf_local(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"\x7fELF", f"{path}: not ELF"
    e_type = struct.unpack_from("<H", data, 16)[0]
    assert e_type == 3, f"{path}: expected ET_DYN (3), got {e_type}"
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    for i in range(e_phnum):
        p_type = struct.unpack_from("<I", data, e_phoff + i * e_phentsize)[0]
        assert p_type != 3, f"{path}: static-PIE must have zero PT_INTERP"


def cargo_cross_build(concorde_bin, crate_name, target_triple, target_dir, online):
    crate_dir = os.path.join(CORPUS, crate_name)
    env = cargo_env(target_dir, True)
    env["RUSTC"] = concorde_bin
    cmd = [tool_path("cargo"), "build", "--locked"]
    if not online:
        cmd.append("--offline")
    if target_triple is not None:
        cmd += ["--target", target_triple]
    rc, _, err, ms = run(cmd, timeout=600, env=env, cwd=crate_dir)
    if rc != 0:
        raise RuntimeError(
            f"cargo build {crate_name} (target={target_triple or 'host'}) failed: {first_error(err)}\n{text(err)[-1200:]}"
        )
    if target_triple is None:
        exe = os.path.join(target_dir, "debug", crate_name)
    else:
        exe = os.path.join(target_dir, target_triple, "debug", crate_name)
    if not os.path.isfile(exe):
        raise RuntimeError(f"missing expected cargo output: {exe}")
    return exe, ms


def rosetta_available():
    rc, _, _, _ = run(["/usr/bin/arch", "-x86_64", "/usr/bin/true"], timeout=10)
    return rc == 0


def build_bundles(out_dir, concorde_bin, online, skip_rosetta, skip_cargo):
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    llvm_ar = find_llvm_ar()
    env = clean_concorde_env()
    src_dir = tempfile.mkdtemp(prefix=f"concorde_ci_src_{os.getpid()}_")
    cargo_tmp = tempfile.mkdtemp(prefix=f"concorde_ci_cargo_{os.getpid()}_")
    try:
        unwind_rs = os.path.join(src_dir, "unwind_eh.rs")
        tls_rs = os.path.join(src_dir, "tls_threads.rs")
        cdylib_rs = os.path.join(src_dir, "ffi_cdylib.rs")
        c_helper = os.path.join(src_dir, "ci_c_helper.c")
        ffi_ar_rs = os.path.join(src_dir, "ffi_c_archive.rs")
        crt_sys_c = os.path.join(src_dir, "crt_syscall.c")
        static_pie_rs = os.path.join(src_dir, "static_pie_musl.rs")
        std_musl_rs = os.path.join(src_dir, "std_musl.rs")
        bare_rs = os.path.join(src_dir, "bare_metal.rs")
        rosetta_c = os.path.join(src_dir, "rosetta_dlopen.c")

        for path, body in (
            (unwind_rs, UNWIND_RS),
            (tls_rs, TLS_THREADS_RS),
            (cdylib_rs, FFI_CDYLIB_RS),
            (c_helper, C_ARCHIVE_SRC),
            (ffi_ar_rs, FFI_C_ARCHIVE_RS),
            (crt_sys_c, CRT_SYSCALL_C),
            (static_pie_rs, STATIC_PIE_MUSL_RS),
            (std_musl_rs, STD_MUSL_RS),
            (bare_rs, BARE_METAL_RS),
            (rosetta_c, ROSETTA_DLOPEN_C),
        ):
            with open(path, "w", encoding="utf-8") as f:
                f.write(body)

        # 0. Capture host expected stdout for the 4 real Cargo crates.
        cargo_expected = {}
        if not skip_cargo:
            print("[host] Building reference outputs for Cargo cross crates...", flush=True)
            for crate in CARGO_CROSS_CRATES:
                tdir = os.path.join(cargo_tmp, "host", crate)
                exe, ms = cargo_cross_build(concorde_bin, crate, None, tdir, online)
                rc, out, err, _ = run([exe], timeout=60)
                if rc != 0:
                    raise RuntimeError(f"host run of {crate} failed (rc={rc}): {text(err)}")
                cargo_expected[crate] = text(out)
                print(f"  [OK] host {crate} ({ms:.0f} ms, {len(cargo_expected[crate])} B stdout)", flush=True)

        # 1. Freestanding aarch64-unknown-none structural verification.
        bare_elf = os.path.join(src_dir, "bare_arm64.elf")
        ms = concorde_build(
            concorde_bin,
            ["build", bare_rs, "--target", "aarch64-unknown-none", "-o", bare_elf],
            env,
            src_dir,
        )
        nbytes = verify_bare_metal_elf(bare_elf)
        print(f"[PASS] aarch64-unknown-none freestanding ELF64 ({ms:.0f} ms, {nbytes} B, ET_EXEC EM_AARCH64)", flush=True)

        # 2. Linux bundles: linux-arm64 and linux-x86_64.
        linux_specs = [
            ("linux-arm64", "aarch64-unknown-linux-gnu", "aarch64-unknown-linux-musl", "/lib/ld-musl-aarch64.so.1"),
            ("linux-x86_64", "x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl", "/lib/ld-musl-x86_64.so.1"),
        ]
        for bundle_name, gnu_triple, musl_triple, musl_interp in linux_specs:
            bdir = os.path.join(out_dir, bundle_name)
            shutil.rmtree(bdir, ignore_errors=True)
            os.makedirs(bdir, exist_ok=True)
            print(f"\n[{bundle_name}] Cross-compiling for {gnu_triple} & {musl_triple}...", flush=True)
            binaries = []
            cdylibs = []

            # (a) hello_m3
            p = os.path.join(bdir, "hello_m3")
            ms = concorde_build(concorde_bin, ["build", HELLO_M3, "--target", gnu_triple, "-o", p], env, bdir)
            binaries.append({"name": "hello_m3", "file": "hello_m3", "contains_stdout": "ErisM3 total = 138"})
            print(f"  hello_m3 ({ms:.0f} ms)", flush=True)

            # (b) unwind_eh
            p = os.path.join(bdir, "unwind_eh")
            ms = concorde_build(concorde_bin, ["build", unwind_rs, "--target", gnu_triple, "-o", p], env, bdir)
            binaries.append({"name": "unwind_eh", "file": "unwind_eh", "exact_stdout": "unwind_eh_ok: drops=3 msg=boom-42\n"})
            print(f"  unwind_eh ({ms:.0f} ms)", flush=True)

            # (c) tls_threads
            p = os.path.join(bdir, "tls_threads")
            ms = concorde_build(concorde_bin, ["build", tls_rs, "--target", gnu_triple, "-o", p], env, bdir)
            binaries.append({"name": "tls_threads", "file": "tls_threads", "exact_stdout": "tls_threads_ok: main=15 threads=[60, 110, 160, 210]\n"})
            print(f"  tls_threads ({ms:.0f} ms)", flush=True)

            # (d) libffi_ci.so (cdylib)
            p = os.path.join(bdir, "libffi_ci.so")
            ms = concorde_build(
                concorde_bin,
                ["build", cdylib_rs, "--target", gnu_triple, "--crate-type", "cdylib", "-o", p],
                env,
                bdir,
            )
            cdylibs.append({"name": "libffi_ci.so", "file": "libffi_ci.so"})
            print(f"  libffi_ci.so ({ms:.0f} ms)", flush=True)

            # (e) ffi_c_archive (-l static=ci_c_helper)
            ar_dir = os.path.join(src_dir, f"ar_{bundle_name}")
            os.makedirs(ar_dir, exist_ok=True)
            compile_c_archive(c_helper, gnu_triple, llvm_ar, ar_dir, "ci_c_helper")
            p = os.path.join(bdir, "ffi_c_archive")
            ms = concorde_build(
                concorde_bin,
                ["build", ffi_ar_rs, "--target", gnu_triple, "-L", f"native={ar_dir}", "-l", "static=ci_c_helper", "-o", p],
                env,
                bdir,
            )
            binaries.append({"name": "ffi_c_archive", "file": "ffi_c_archive", "exact_stdout": "ffi_c_archive_ok: 42\n"})
            print(f"  ffi_c_archive ({ms:.0f} ms)", flush=True)

            # (f) static_pie_musl (-C target-feature=+crt-static, zero PT_INTERP / zero DT_NEEDED)
            crt_dir = os.path.join(src_dir, f"crt_{bundle_name}")
            os.makedirs(crt_dir, exist_ok=True)
            compile_c_archive(crt_sys_c, musl_triple, llvm_ar, crt_dir, "crt_syscall", ("-ffreestanding",))
            p = os.path.join(bdir, "static_pie_musl")
            ms = concorde_build(
                concorde_bin,
                [
                    "build",
                    static_pie_rs,
                    "--target",
                    musl_triple,
                    "-C",
                    "target-feature=+crt-static",
                    "-L",
                    f"native={crt_dir}",
                    "-l",
                    "static=crt_syscall",
                    "-o",
                    p,
                ],
                env,
                bdir,
            )
            verify_static_pie_elf_local(p)
            binaries.append({
                "name": "static_pie_musl",
                "file": "static_pie_musl",
                "exact_stdout": "static_pie_musl_ok: sum_sq_10=385\n",
                "static_pie": True,
            })
            print(f"  static_pie_musl ({ms:.0f} ms, 0 PT_INTERP verified)", flush=True)

            # (g) std_musl (full std + Vec + HashMap + threads on *-unknown-linux-musl)
            p = os.path.join(bdir, "std_musl")
            ms = concorde_build(concorde_bin, ["build", std_musl_rs, "--target", musl_triple, "-o", p], env, bdir)
            binaries.append({
                "name": "std_musl",
                "file": "std_musl",
                "exact_stdout": "std_musl_ok: total=204\n",
                "requires_musl": True,
            })
            print(f"  std_musl ({ms:.0f} ms)", flush=True)

            # (h) Cargo cross-compiled real crates
            if not skip_cargo:
                for crate in CARGO_CROSS_CRATES:
                    tdir = os.path.join(cargo_tmp, bundle_name, crate)
                    exe, ms = cargo_cross_build(concorde_bin, crate, gnu_triple, tdir, online)
                    dst = os.path.join(bdir, crate)
                    shutil.copy2(exe, dst)
                    binaries.append({"name": crate, "file": crate, "exact_stdout": cargo_expected[crate]})
                    print(f"  cargo:{crate} ({ms:.0f} ms)", flush=True)

            manifest = {
                "bundle": bundle_name,
                "gnu_triple": gnu_triple,
                "musl_triple": musl_triple,
                "musl_interp": musl_interp,
                "binaries": binaries,
                "cdylibs": cdylibs,
            }
            with open(os.path.join(bdir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
            vpy = os.path.join(bdir, "verify_bundle.py")
            with open(vpy, "w", encoding="utf-8") as f:
                f.write(VERIFY_BUNDLE_PY)
            os.chmod(vpy, 0o755)
            print(f"  Packaged {bdir} ({len(binaries)} binaries + {len(cdylibs)} cdylibs)", flush=True)

        # 3. x86_64-apple-darwin cross-compilation + live Rosetta 2 verification on macOS.
        x86_dir = os.path.join(out_dir, "macos-x86_64")
        shutil.rmtree(x86_dir, ignore_errors=True)
        os.makedirs(x86_dir, exist_ok=True)
        x86_triple = "x86_64-apple-darwin"
        print(f"\n[macos-x86_64] Cross-compiling for {x86_triple}...", flush=True)

        x86_checks = []
        p_hello = os.path.join(x86_dir, "hello_m3")
        ms = concorde_build(concorde_bin, ["build", HELLO_M3, "--target", x86_triple, "-o", p_hello], env, x86_dir)
        x86_checks.append(("hello_m3", p_hello, None, "ErisM3 total = 138"))
        print(f"  hello_m3 ({ms:.0f} ms)", flush=True)

        p_unwind = os.path.join(x86_dir, "unwind_eh")
        ms = concorde_build(concorde_bin, ["build", unwind_rs, "--target", x86_triple, "-o", p_unwind], env, x86_dir)
        x86_checks.append(("unwind_eh", p_unwind, "unwind_eh_ok: drops=3 msg=boom-42\n", None))
        print(f"  unwind_eh ({ms:.0f} ms)", flush=True)

        p_tls = os.path.join(x86_dir, "tls_threads")
        ms = concorde_build(concorde_bin, ["build", tls_rs, "--target", x86_triple, "-o", p_tls], env, x86_dir)
        x86_checks.append(("tls_threads", p_tls, "tls_threads_ok: main=15 threads=[60, 110, 160, 210]\n", None))
        print(f"  tls_threads ({ms:.0f} ms)", flush=True)

        p_dylib = os.path.join(x86_dir, "libffi_ci.dylib")
        ms = concorde_build(
            concorde_bin,
            ["build", cdylib_rs, "--target", x86_triple, "--crate-type", "cdylib", "-o", p_dylib],
            env,
            x86_dir,
        )
        print(f"  libffi_ci.dylib ({ms:.0f} ms)", flush=True)

        # C archive linked into x86_64-apple-darwin binary.
        ar_mac = os.path.join(src_dir, "ar_macos_x86_64")
        os.makedirs(ar_mac, exist_ok=True)
        compile_c_archive(c_helper, x86_triple, AR_BSD, ar_mac, "ci_c_helper")
        p_ar_bin = os.path.join(x86_dir, "ffi_c_archive")
        ms = concorde_build(
            concorde_bin,
            ["build", ffi_ar_rs, "--target", x86_triple, "-L", f"native={ar_mac}", "-l", "static=ci_c_helper", "-o", p_ar_bin],
            env,
            x86_dir,
        )
        x86_checks.append(("ffi_c_archive", p_ar_bin, "ffi_c_archive_ok: 42\n", None))
        print(f"  ffi_c_archive ({ms:.0f} ms)", flush=True)

        if not skip_cargo:
            for crate in CARGO_CROSS_CRATES:
                tdir = os.path.join(cargo_tmp, "macos-x86_64", crate)
                exe, ms = cargo_cross_build(concorde_bin, crate, x86_triple, tdir, online)
                dst = os.path.join(x86_dir, crate)
                shutil.copy2(exe, dst)
                x86_checks.append((f"cargo:{crate}", dst, cargo_expected[crate], None))
                print(f"  cargo:{crate} ({ms:.0f} ms)", flush=True)

        # Live Rosetta 2 verification of all x86_64-apple-darwin binaries + cdylib.
        if skip_rosetta:
            print("  [SKIP] Rosetta 2 execution (--skip-rosetta)", flush=True)
        elif rosetta_available():
            print("  [Rosetta 2] Executing x86_64-apple-darwin binaries + cdylib live via `arch -x86_64`...", flush=True)
            for name, exe, exact, contains in x86_checks:
                rc, out, err, _ = run(["/usr/bin/arch", "-x86_64", exe], timeout=60, cwd=x86_dir)
                out_s = text(out)
                ok = rc == 0 and (exact is None or out_s == exact) and (contains is None or contains in out_s)
                if not ok:
                    raise RuntimeError(
                        f"Rosetta 2 check failed for {name}: rc={rc} out={out_s!r} err={text(err)!r}"
                    )
                print(f"    [PASS] Rosetta 2 {name}", flush=True)

            # Compile tiny x86_64 C dlopen caller and run it under Rosetta 2 against libffi_ci.dylib.
            dl_caller = os.path.join(x86_dir, "rosetta_dlopen")
            rc, _, err, _ = run([CLANG, "-arch", "x86_64", rosetta_c, "-o", dl_caller], timeout=30, cwd=x86_dir)
            if rc != 0:
                raise RuntimeError(f"clang -arch x86_64 dlopen caller failed: {text(err)}")
            rc, out, err, _ = run(["/usr/bin/arch", "-x86_64", dl_caller, p_dylib], timeout=30, cwd=x86_dir)
            if rc != 0 or text(out).strip() != "cdylib_ok: add=42 sum=55 magic=1337":
                raise RuntimeError(f"Rosetta 2 cdylib dlopen failed: rc={rc} out={text(out)!r} err={text(err)!r}")
            print("    [PASS] Rosetta 2 libffi_ci.dylib (dlopen live: add=42, sum=55, magic=1337)", flush=True)
        else:
            print("  [NOTE] Rosetta 2 not installed on this machine; x86_64-apple-darwin binaries built & Mach-O verified", flush=True)
            for _, exe, _, _ in x86_checks:
                with open(exe, "rb") as f:
                    hdr = f.read(8)
                assert hdr[:4] == b"\xcf\xfa\xed\xfe" and struct.unpack_from("<I", hdr, 4)[0] == 0x01000007

        print(f"\nCI_CROSS_BUNDLE_OK in {time.perf_counter() - t0:.2f} s (out: {out_dir})", flush=True)
    finally:
        shutil.rmtree(src_dir, ignore_errors=True)
        shutil.rmtree(cargo_tmp, ignore_errors=True)


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        sys.exit(__doc__)
    cmd = args.pop(0)
    if cmd != "build":
        sys.exit(f"unknown subcommand `{cmd}`\n\n{__doc__}")
    out_dir = "/tmp/ci_bundles"
    online = os.environ.get("CONCORDE_CI_ONLINE") == "1"
    skip_rosetta = False
    skip_cargo = False
    concorde_bin = CONCORDE
    while args:
        a = args.pop(0)
        if a == "--out":
            out_dir = os.path.abspath(args.pop(0))
        elif a == "--online":
            online = True
        elif a == "--skip-rosetta":
            skip_rosetta = True
        elif a == "--skip-cargo":
            skip_cargo = True
        elif a == "--concorde":
            concorde_bin = os.path.abspath(args.pop(0))
        else:
            sys.exit(f"unknown option `{a}`\n\n{__doc__}")
    if not os.path.isfile(concorde_bin):
        sys.exit(f"concorde binary not found: {concorde_bin}")
    build_bundles(out_dir, concorde_bin, online, skip_rosetta, skip_cargo)


if __name__ == "__main__":
    main()
