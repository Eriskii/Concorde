#!/usr/bin/env python3
"""Concorde 1.0 end-to-end feature verification suite (Wave 43).

Exercises all five Concorde 1.0 release features in isolated `/tmp/concorde_1_0_*`
scratch directories (cleaned up immediately on exit):
  1. Zero-spawn portable sysroot discovery (moved binary with `CONCORDE_SYSROOT`
     unset, explicit `--sysroot` override, and friendly missing-`rust-src` error).
  2. `concorde cargo check` (metadata-only fast path, catches type errors, emits
     no executable binary) and `concorde cargo build` (emits and runs binary).
  3. Cold-path caret source-snippet diagnostics (human `-->` + `^`) and rich
     `--error-format=json` primary spans on both typeck and NLL borrowck errors.
  4. `cdylib` (host `.dylib` loaded live via `dlopen`/`ctypes` + cross Linux
     ARM64 & x86_64 `.so` ELF64 export/disasm verification) and `staticlib`
     (host `.a` linked with `clang` and executed live).
  5. ELF64 `.a` static C archive linking (`-L native=... -l static=...`) on both
     `aarch64-unknown-linux-gnu` and `x86_64-unknown-linux-gnu`.

usage: test_1_0_features.py [--only 1,2,3,4,5] [--online] [--keep] [--concorde PATH]
"""
import ctypes
import glob
import json
import os
import re
import shutil
import sys
import tempfile
import time

from harness import CONCORDE, ROOT, TESTS, first_error, run, text, tool_path


def _find_llvm_tool(name):
    found = shutil.which(name)
    if found:
        return found
    rustc = tool_path("rustc")
    rc, out, _, _ = run([rustc, "--print", "sysroot"], timeout=15)
    if rc == 0:
        sr = text(out).strip()
        for p in glob.glob(os.path.join(sr, "lib", "rustlib", "*", "bin", name)):
            if os.path.isfile(p):
                return p
    home = os.path.expanduser("~")
    for p in sorted(
        glob.glob(os.path.join(home, ".rustup", "toolchains", "*", "lib", "rustlib", "*", "bin", name)),
        reverse=True,
    ):
        if os.path.isfile(p):
            return p
    for d in ("/opt/homebrew/opt/llvm/bin", "/usr/local/opt/llvm/bin"):
        cand = os.path.join(d, name)
        if os.path.isfile(cand):
            return cand
    return name


LLVM_AR = _find_llvm_tool("llvm-ar")
LLVM_READOBJ = _find_llvm_tool("llvm-readobj")
LLVM_OBJDUMP = _find_llvm_tool("llvm-objdump")
CLANG = "/usr/bin/clang"
OTOOL = "/usr/bin/otool"

ELF_SPECS = {
    "aarch64-unknown-linux-gnu": ("Format: elf64-littleaarch64", "EM_AARCH64"),
    "x86_64-unknown-linux-gnu": ("Format: elf64-x86-64", "EM_X86_64"),
}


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


def clean_env():
    env = dict(os.environ)
    for k in (
        "CONCORDE_SYSROOT",
        "CONCORDE_TRACE",
        "CONCORDE_CG",
        "RUSTC",
        "RUSTC_WRAPPER",
        "RUSTC_BOOTSTRAP",
        "CARGO_TARGET_DIR",
    ):
        env.pop(k, None)
    cargo_dir = os.path.dirname(os.path.abspath(find_tool("cargo")))
    env["PATH"] = cargo_dir + ":" + env.get("PATH", "")
    return env


def verify_disasm(path):
    rc, dout, derr, _ = run([LLVM_OBJDUMP, "-d", "--no-show-raw-insn", path], timeout=120)
    if rc != 0:
        raise RuntimeError(f"llvm-objdump failed on {path}: {first_error(derr)}")
    dis = text(dout)
    if "<unknown>" in dis:
        bad = next(l for l in dis.splitlines() if "<unknown>" in l)
        raise RuntimeError(f"{path}: <unknown> instruction in disassembly: {bad.strip()}")
    n = sum(1 for l in dis.splitlines() if re.match(r"^\s*[0-9a-f]+:\s+\S+", l))
    if n == 0:
        raise RuntimeError(f"{path}: llvm-objdump decoded 0 instructions")
    return n


def test_1_portable_sysroot(work_dir, concorde_bin):
    print("[1/5] Portable sysroot discovery (moved binary, CONCORDE_SYSROOT unset)", flush=True)
    port_dir = os.path.join(work_dir, "portable")
    os.makedirs(port_dir, exist_ok=True)
    moved = os.path.join(port_dir, "concorde")
    shutil.copy2(concorde_bin, moved)
    src = os.path.join(port_dir, "hello.rs")
    exe = os.path.join(port_dir, "hello")
    with open(src, "w") as f:
        f.write('fn main() { println!("portable_ok"); }\n')

    env = clean_env()
    # Run from `/tmp` outside the Concorde workspace with `CONCORDE_SYSROOT` unset.
    rc, _, err, ms = run([moved, "build", src, "-o", exe], timeout=120, env=env, cwd=port_dir)
    if rc != 0:
        raise RuntimeError(f"moved portable binary failed (rc={rc}): {text(err)[-1000:]}")
    rrc, rout, rerr, _ = run([exe], timeout=30, cwd=port_dir)
    if rrc != 0 or text(rout) != "portable_ok\n":
        raise RuntimeError(f"portable binary run mismatch: rc={rrc} out={text(rout)!r} err={text(rerr)!r}")

    # Test explicit `--sysroot` pointing to a real toolchain sysroot.
    rustc_bin = find_tool("rustc")
    rc_s, sout, _, _ = run([rustc_bin, "--print", "sysroot"], timeout=30, env=env)
    if rc_s != 0:
        raise RuntimeError("failed to query rustc --print sysroot for override test")
    real_sysroot = text(sout).strip()
    exe2 = os.path.join(port_dir, "hello2")
    rc2, _, err2, _ = run(
        [moved, "rustc", "--sysroot", real_sysroot, "--crate-type", "bin", "--edition", "2024", src, "-o", exe2],
        timeout=120,
        env=env,
        cwd=port_dir,
    )
    if rc2 != 0:
        raise RuntimeError(f"--sysroot override failed (rc={rc2}): {text(err2)[-1000:]}")

    # Test explicit `--sysroot` pointing to an empty dir -> clear actionable error mentioning rust-src.
    empty_sr = os.path.join(port_dir, "empty_sysroot")
    os.makedirs(empty_sr, exist_ok=True)
    rc3, _, err3, _ = run(
        [moved, "rustc", "--sysroot", empty_sr, "--crate-type", "bin", "--edition", "2024", src, "-o", exe2],
        timeout=60,
        env=env,
        cwd=port_dir,
    )
    err3_s = text(err3)
    if rc3 == 0:
        raise RuntimeError("expected empty --sysroot to fail, but it exited 0")
    if "rust-src" not in err3_s and "sysroot" not in err3_s.lower():
        raise RuntimeError(f"missing helpful rust-src/sysroot error message: {err3_s!r}")

    print(f"  PASS portable binary ({ms:.1f} ms), explicit --sysroot, and missing-rust-src error", flush=True)


def test_2_concorde_cargo(work_dir, concorde_bin, online=False):
    print("[2/5] `concorde cargo check` (metadata-only) & `concorde cargo build`", flush=True)
    proj = os.path.join(work_dir, "cargo_demo")
    os.makedirs(os.path.join(proj, "src"), exist_ok=True)
    with open(os.path.join(proj, "Cargo.toml"), "w") as f:
        f.write(
            '[package]\nname = "cargo_demo"\nversion = "0.1.0"\nedition = "2024"\n\n[workspace]\n'
        )
    main_rs = os.path.join(proj, "src", "main.rs")
    good_src = 'fn main() { let v: Vec<i32> = vec![1, 2, 3]; println!("sum={}", v.iter().sum::<i32>()); }\n'
    bad_src = 'fn main() { let x: u32 = "wrong"; println!("{x}"); }\n'
    with open(main_rs, "w") as f:
        f.write(good_src)

    tdir = os.path.join(work_dir, "cargo_demo_target")
    env = clean_env()
    env["CARGO_TARGET_DIR"] = tdir
    env["CARGO_TERM_COLOR"] = "never"

    # 2a. `concorde cargo check` succeeds and produces no executable binary.
    rc, _, err, ms_chk = run([concorde_bin, "cargo", "check", "--offline"], timeout=180, env=env, cwd=proj)
    if rc != 0:
        raise RuntimeError(f"`concorde cargo check` failed (rc={rc}): {text(err)[-1200:]}")
    exe = os.path.join(tdir, "debug", "cargo_demo")
    if os.path.exists(exe):
        raise RuntimeError(f"`concorde cargo check` unexpectedly emitted executable {exe}")

    # 2b. `concorde cargo check` catches a real type error.
    with open(main_rs, "w") as f:
        f.write(bad_src)
    rc_bad, _, err_bad, _ = run([concorde_bin, "cargo", "check", "--offline"], timeout=180, env=env, cwd=proj)
    if rc_bad == 0:
        raise RuntimeError("`concorde cargo check` failed to reject type error")

    # 2c. `concorde cargo build` emits and runs the binary cleanly.
    with open(main_rs, "w") as f:
        f.write(good_src)
    shutil.rmtree(tdir, ignore_errors=True)
    rc_b, _, err_b, ms_bld = run([concorde_bin, "cargo", "build", "--offline"], timeout=180, env=env, cwd=proj)
    if rc_b != 0:
        raise RuntimeError(f"`concorde cargo build` failed (rc={rc_b}): {text(err_b)[-1200:]}")
    rrc, rout, rerr, _ = run([exe], timeout=30, cwd=proj)
    if rrc != 0 or text(rout) != "sum=6\n":
        raise RuntimeError(f"cargo_demo exec mismatch: rc={rrc} out={text(rout)!r} err={text(rerr)!r}")
    shutil.rmtree(tdir, ignore_errors=True)

    # 2d. Real Cargo corpus crate (`c01_itoa`) via `concorde cargo check [--offline] --locked`.
    itoa_dir = os.path.join(TESTS, "cargo", "c01_itoa")
    itoa_tdir = os.path.join(work_dir, "itoa_check_target")
    try:
        env2 = dict(env, CARGO_TARGET_DIR=itoa_tdir)
        itoa_cmd = [concorde_bin, "cargo", "check", "--locked"]
        if not online:
            itoa_cmd.insert(3, "--offline")
        rc_i, _, err_i, ms_itoa = run(itoa_cmd, timeout=180, env=env2, cwd=itoa_dir)
        if rc_i != 0:
            raise RuntimeError(f"`concorde cargo check` on c01_itoa failed (rc={rc_i}): {text(err_i)[-1200:]}")
        if os.path.exists(os.path.join(itoa_tdir, "debug", "c01_itoa")):
            raise RuntimeError("`concorde cargo check` on c01_itoa unexpectedly emitted executable")
    finally:
        shutil.rmtree(itoa_tdir, ignore_errors=True)

    print(
        f"  PASS cargo check ({ms_chk:.1f} ms) + error catch + cargo build ({ms_bld:.1f} ms) + c01_itoa check ({ms_itoa:.1f} ms)",
        flush=True,
    )


def check_diag_case(work_dir, concorde_bin, name, src_text, expect_line, expect_snippet, extra_env=None):
    src = os.path.join(work_dir, f"{name}.rs")
    out = os.path.join(work_dir, f"{name}.bin")
    with open(src, "w") as f:
        f.write(src_text)
    env = clean_env()
    if extra_env:
        env.update(extra_env)

    # Human caret snippet check.
    rc, _, err, _ = run([concorde_bin, "build", src, "-o", out], timeout=120, env=env, cwd=work_dir)
    err_s = text(err)
    if rc == 0:
        raise RuntimeError(f"{name}: expected compile error, got rc=0")
    if "-->" not in err_s or f"{name}.rs:{expect_line}:" not in err_s:
        raise RuntimeError(f"{name}: missing `--> {name}.rs:{expect_line}:` location in human output:\n{err_s}")
    if expect_snippet not in err_s:
        raise RuntimeError(f"{name}: missing source snippet {expect_snippet!r} in human output:\n{err_s}")
    if "^" not in err_s:
        raise RuntimeError(f"{name}: missing caret `^` underline in human output:\n{err_s}")

    # Rich `--error-format=json` primary span check.
    rc_j, _, err_j, _ = run(
        [concorde_bin, "rustc", "--error-format=json", "--crate-type", "bin", "--edition", "2024", src, "-o", out],
        timeout=120,
        env=env,
        cwd=work_dir,
    )
    err_js = text(err_j)
    if rc_j == 0:
        raise RuntimeError(f"{name} (json): expected compile error, got rc=0")
    found_span = None
    for line in err_js.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        obj = json.loads(line)
        if obj.get("level") == "error" and obj.get("spans"):
            for sp in obj["spans"]:
                if sp.get("is_primary") and str(sp.get("file_name", "")).endswith(f"{name}.rs"):
                    if int(sp.get("line_start", 0)) >= 1 and int(sp.get("column_start", 0)) >= 1:
                        found_span = sp
                        break
        if found_span:
            break
    if not found_span:
        raise RuntimeError(f"{name}: no valid JSON primary span found in:\n{err_js}")
    return found_span


def test_3_caret_and_json_diagnostics(work_dir, concorde_bin):
    print("[3/5] Caret source-snippet diagnostics + `--error-format=json` primary spans", flush=True)
    sp_ty = check_diag_case(
        work_dir,
        concorde_bin,
        "err_type",
        'fn main() {\n    let x: u32 = "not_a_number";\n    println!("{x}");\n}\n',
        2,
        'let x: u32 = "not_a_number";',
    )
    sp_bc = check_diag_case(
        work_dir,
        concorde_bin,
        "err_borrow",
        'fn take(s: String) { drop(s); }\nfn main() {\n    let s = String::from("hello");\n    take(s);\n    take(s);\n}\n',
        5,
        "take(s);",
        extra_env={"CONCORDE_BORROWCK": "1"},
    )
    print(
        f"  PASS typeck caret+JSON (line {sp_ty['line_start']}:{sp_ty['column_start']}) & "
        f"borrowck caret+JSON (line {sp_bc['line_start']}:{sp_bc['column_start']})",
        flush=True,
    )


def test_4_cdylib_and_staticlib(work_dir, concorde_bin):
    print("[4/5] `cdylib` (host `.dylib` live `dlopen` + Linux `.so`) & `staticlib` (`.a` + `clang`)", flush=True)
    lib_dir = os.path.join(work_dir, "ffi_lib")
    os.makedirs(lib_dir, exist_ok=True)
    lib_rs = os.path.join(lib_dir, "lib.rs")
    with open(lib_rs, "w") as f:
        f.write(
            """\
#[unsafe(no_mangle)]
pub extern "C" fn concorde_add_mul(a: i64, b: i64, c: i64) -> i64 {
    a * b + c
}

#[unsafe(no_mangle)]
pub extern "C" fn concorde_sum_range(n: i64) -> i64 {
    let mut v = Vec::new();
    let mut i = 1i64;
    while i <= n {
        v.push(i);
        i += 1;
    }
    let mut total = 0i64;
    for x in v {
        total += x;
    }
    total
}
"""
        )
    env = clean_env()

    # 4a. Host ARM64 Mach-O cdylib + live dlopen/dlsym via ctypes.
    dylib_path = os.path.join(lib_dir, "libffi_lib.dylib")
    rc, _, err, ms_dy = run(
        [concorde_bin, "rustc", "--crate-type", "cdylib", "--crate-name", "ffi_lib", "--edition", "2024", lib_rs, "-o", dylib_path],
        timeout=180,
        env=env,
        cwd=lib_dir,
    )
    if rc != 0:
        raise RuntimeError(f"host cdylib build failed (rc={rc}): {text(err)[-1200:]}")
    rc_ot, ot_out, _, _ = run([OTOOL, "-hv", dylib_path], timeout=30)
    if rc_ot != 0 or "DYLIB" not in text(ot_out):
        raise RuntimeError(f"expected MH_DYLIB in otool -hv:\n{text(ot_out)}")
    cdll = ctypes.CDLL(dylib_path)
    cdll.concorde_add_mul.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    cdll.concorde_add_mul.restype = ctypes.c_int64
    cdll.concorde_sum_range.argtypes = [ctypes.c_int64]
    cdll.concorde_sum_range.restype = ctypes.c_int64
    r1 = cdll.concorde_add_mul(6, 7, 10)
    r2 = cdll.concorde_sum_range(10)
    if (r1, r2) != (52, 55):
        raise RuntimeError(f"cdylib dlopen call mismatch: got ({r1}, {r2}), want (52, 55)")

    # 4b. Cross Linux ELF64 cdylib (`.so`) on both aarch64 and x86_64.
    so_notes = []
    for triple, (fmt, mach) in ELF_SPECS.items():
        so_path = os.path.join(lib_dir, f"libffi_lib.{triple}.so")
        rc_so, _, err_so, ms_so = run(
            [
                concorde_bin,
                "rustc",
                "--target",
                triple,
                "--crate-type",
                "cdylib",
                "--crate-name",
                "ffi_lib",
                "--edition",
                "2024",
                lib_rs,
                "-o",
                so_path,
            ],
            timeout=180,
            env=env,
            cwd=lib_dir,
        )
        if rc_so != 0:
            raise RuntimeError(f"{triple} cdylib (.so) failed (rc={rc_so}): {text(err_so)[-1200:]}")
        rc_ro, ro_out, ro_err, _ = run(
            [LLVM_READOBJ, "--file-header", "--program-headers", "--dyn-syms", so_path], timeout=60
        )
        if rc_ro != 0:
            raise RuntimeError(f"llvm-readobj failed on {so_path}: {first_error(ro_err)}")
        ro = text(ro_out)
        if fmt not in ro or mach not in ro or "SharedObject (0x3)" not in ro:
            raise RuntimeError(f"{so_path}: invalid ELF64 shared library headers")
        if "PT_INTERP" in ro:
            raise RuntimeError(f"{so_path}: cdylib .so must not contain PT_INTERP")
        if "Entry: 0x0" not in ro:
            raise RuntimeError(f"{so_path}: expected Entry: 0x0 in cdylib .so")
        for sym in ("concorde_add_mul", "concorde_sum_range"):
            if sym not in ro:
                raise RuntimeError(f"{so_path}: missing exported symbol {sym!r} in .dynsym")
        n_insns = verify_disasm(so_path)
        so_notes.append(f"{triple.split('-')[0]} .so ({ms_so:.0f} ms, {n_insns:,} insns)")

    # 4c. Host ARM64 Mach-O staticlib (`.a`) linked with `clang` and executed live.
    static_a = os.path.join(lib_dir, "libffi_lib.a")
    rc_a, _, err_a, ms_a = run(
        [concorde_bin, "rustc", "--crate-type", "staticlib", "--crate-name", "ffi_lib", "--edition", "2024", lib_rs, "-o", static_a],
        timeout=180,
        env=env,
        cwd=lib_dir,
    )
    if rc_a != 0:
        raise RuntimeError(f"host staticlib build failed (rc={rc_a}): {text(err_a)[-1200:]}")
    with open(static_a, "rb") as f:
        magic = f.read(8)
    if magic != b"!<arch>\n":
        raise RuntimeError(f"{static_a}: expected ar archive magic, got {magic!r}")
    main_c = os.path.join(lib_dir, "main.c")
    with open(main_c, "w") as f:
        f.write(
            """\
#include <stdint.h>
#include <stdio.h>
extern int64_t concorde_add_mul(int64_t a, int64_t b, int64_t c);
extern int64_t concorde_sum_range(int64_t n);
int main(void) {
    printf("%lld %lld\\n", (long long)concorde_add_mul(6, 7, 10), (long long)concorde_sum_range(10));
    return 0;
}
"""
        )
    c_bin = os.path.join(lib_dir, "ffi_c_bin")
    rc_cc, _, err_cc, _ = run([CLANG, main_c, static_a, "-o", c_bin], timeout=60, cwd=lib_dir)
    if rc_cc != 0:
        raise RuntimeError(f"clang link against Concorde staticlib failed (rc={rc_cc}): {text(err_cc)[-1000:]}")
    rc_run, out_run, err_run, _ = run([c_bin], timeout=30, cwd=lib_dir)
    if rc_run != 0 or text(out_run) != "52 55\n":
        raise RuntimeError(f"staticlib clang binary mismatch: rc={rc_run} out={text(out_run)!r} err={text(err_run)!r}")

    print(
        f"  PASS host .dylib dlopen OK ({ms_dy:.0f} ms) | {', '.join(so_notes)} | host .a + clang live exec OK ({ms_a:.0f} ms)",
        flush=True,
    )


def test_5_elf_static_archive_linking(work_dir, concorde_bin):
    print("[5/5] ELF64 `.a` static C archive linking (`-l static=...`) on ARM64 & x86_64", flush=True)
    c_src = os.path.join(work_dir, "chelper.c")
    with open(c_src, "w") as f:
        f.write(
            """\
#include <stdint.h>
int64_t concorde_c_mix(int64_t x, int64_t y) {
    return x * 3 + y;
}
"""
        )
    rs_src = os.path.join(work_dir, "use_c.rs")
    with open(rs_src, "w") as f:
        f.write(
            """\
unsafe extern "C" {
    fn concorde_c_mix(x: i64, y: i64) -> i64;
}
fn main() {
    let v = unsafe { concorde_c_mix(10, 12) };
    println!("mix={v}");
}
"""
        )
    env = clean_env()
    notes = []
    for triple, (fmt, mach) in ELF_SPECS.items():
        tdir = os.path.join(work_dir, f"elf_ar_{triple}")
        os.makedirs(tdir, exist_ok=True)
        obj = os.path.join(tdir, "chelper.o")
        ar = os.path.join(tdir, "libchelper.a")
        out_elf = os.path.join(tdir, "use_c")

        rc_c, _, err_c, _ = run(
            [CLANG, f"--target={triple}", "-c", "-O2", "-fno-exceptions", "-fno-asynchronous-unwind-tables", c_src, "-o", obj],
            timeout=60,
            cwd=tdir,
        )
        if rc_c != 0:
            raise RuntimeError(f"clang cross-compile ({triple}) failed: {text(err_c)[-800:]}")
        rc_ar, _, err_ar, _ = run([LLVM_AR, "rcs", ar, obj], timeout=30, cwd=tdir)
        if rc_ar != 0:
            raise RuntimeError(f"llvm-ar failed ({triple}): {text(err_ar)[-800:]}")

        rc_b, _, err_b, ms_b = run(
            [
                concorde_bin,
                "rustc",
                "--target",
                triple,
                "--crate-type",
                "bin",
                "--crate-name",
                "use_c",
                "--edition",
                "2024",
                "-L",
                f"native={tdir}",
                "-l",
                "static=chelper",
                rs_src,
                "-o",
                out_elf,
            ],
            timeout=180,
            env=env,
            cwd=tdir,
        )
        err_bs = text(err_b)
        if rc_b != 0:
            raise RuntimeError(f"ELF64 .a link ({triple}) failed (rc={rc_b}): {err_bs[-1200:]}")
        if "failed to compile and abort if called" in err_bs:
            raise RuntimeError(f"ELF64 .a link ({triple}) had reachable stubs: {err_bs}")

        rc_ro, ro_out, ro_err, _ = run(
            [LLVM_READOBJ, "--file-header", "--program-headers", "--dyn-syms", out_elf], timeout=60
        )
        if rc_ro != 0:
            raise RuntimeError(f"llvm-readobj failed on {out_elf}: {first_error(ro_err)}")
        ro = text(ro_out)
        if fmt not in ro or mach not in ro or "SharedObject (0x3)" not in ro:
            raise RuntimeError(f"{out_elf}: invalid ELF64 PIE headers")
        if "concorde_c_mix" in ro:
            raise RuntimeError(f"{out_elf}: `concorde_c_mix` still in .dynsym instead of statically linked from .a")
        n_insns = verify_disasm(out_elf)
        notes.append(f"{triple.split('-')[0]} ({ms_b:.0f} ms, {n_insns:,} insns)")

    print(f"  PASS ELF64 .a static linking: {', '.join(notes)}", flush=True)


def main():
    args = sys.argv[1:]
    only = None
    keep = False
    online = os.environ.get("CONCORDE_CI_ONLINE") == "1"
    concorde_bin = CONCORDE
    while args:
        a = args.pop(0)
        if a == "--only":
            only = {int(x) for x in args.pop(0).split(",") if x.strip()}
        elif a == "--online":
            online = True
        elif a == "--keep":
            keep = True
        elif a == "--concorde":
            concorde_bin = os.path.abspath(args.pop(0))
        elif a in ("-h", "--help"):
            sys.exit(__doc__)
        else:
            sys.exit(f"unknown argument: {a}\n\n{__doc__}")

    for tool in (concorde_bin, CLANG, OTOOL, LLVM_AR, LLVM_READOBJ, LLVM_OBJDUMP):
        if not os.path.isfile(tool):
            sys.exit(f"required tool not found: {tool}")

    tests = [
        (1, test_1_portable_sysroot),
        (2, lambda wd, cb: test_2_concorde_cargo(wd, cb, online=online)),
        (3, test_3_caret_and_json_diagnostics),
        (4, test_4_cdylib_and_staticlib),
        (5, test_5_elf_static_archive_linking),
    ]
    work_dir = tempfile.mkdtemp(prefix=f"concorde_1_0_{os.getpid()}_")
    t0 = time.perf_counter()
    try:
        for idx, fn in tests:
            if only is not None and idx not in only:
                continue
            fn(work_dir, concorde_bin)
        print(f"\nTEST_1_0_FEATURES_OK in {time.perf_counter() - t0:.2f} s", flush=True)
    finally:
        if keep:
            print(f"(kept work dir: {work_dir})", flush=True)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
