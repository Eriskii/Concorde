#!/usr/bin/env python3
"""Generates `src/arch_table.rs`: the machine code of every LLVM intrinsic core_arch declares for aarch64.

rustc itself is the oracle. Each `extern "unadjusted"` declaration of core_arch (link name, parameter and return
types, `archgen_parse.py`) is wrapped in a function of a C-like convention (`extern "C"` for NEON and the scalar
intrinsics, Rust's for SVE, which passes scalable vectors in z/p registers): rustc -O compiles each wrapper to the
intrinsic's instructions with the arguments in the convention's registers and the result in x0/v0/z0/p0. The table
keeps those instructions (without the `ret`) and the class of each argument and of the result, which tells lowering
(`llvm.rs`) where to put the arguments and where to find the result. An immediate argument (an LLVM `immarg`) is
compiled once per valid value.

    python3 crates/concorde-lower/tools/archgen.py [--work DIR]

Needs the toolchain's rustc (1.99.1, `RUSTC_BOOTSTRAP=1` for the internal features) and `objdump`/`nm`.
"""

import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
import archgen_parse  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "src", "arch_table.rs")

NEON_FEATURES = ("+neon,+aes,+sha2,+sha3,+sm4,+crc,+fullfp16,+fp16fml,+i8mm,+bf16,+dotprod,+rdm,+complxnum,+fptoint,"
                 "+jsconv,+rcpc,+lut,+faminmax,+fp8,+rand,+mte,+v8.5a,+fprcvt")
SVE_FEATURES = "sve,sve2,sve2-aes,sve2-sha3,sve2-sm4,sve2-bitperm,f32mm,f64mm,i8mm,bf16"

PRELUDE = r"""#![feature(simd_ffi, link_llvm_intrinsics, abi_unadjusted, stdarch_aarch64_sve, rustc_attrs, repr_simd, f16,
    stdarch_neon_f16, stdarch_neon_i8mm, stdarch_neon_fcma, stdarch_neon_dotprod, stdarch_aarch64_prefetch,
    stdarch_neon_sm4, stdarch_neon_sha3, stdarch_neon_ftts, stdarch_neon_feat_lut, stdarch_neon_fp8,
    adt_const_params, stdarch_aarch64_mte, stdarch_aarch64_rand, stdarch_neon_fp16)]
#![allow(improper_ctypes, improper_ctypes_definitions, internal_features, non_camel_case_types, unused, stable_features)]
use core::arch::aarch64::*;
use core::ffi::c_void;
macro_rules! sv { ($($n:ident $e:ty, $k:literal;)*) => { $(
    #[derive(Clone, Copy)] #[rustc_scalable_vector($k)] pub struct $n($e);
)* } }
sv! { nxv2i8 i8, 2; nxv4i8 i8, 4; nxv8i8 i8, 8; nxv2i16 i16, 2; nxv4i16 i16, 4; nxv2i32 i32, 2;
      nxv2u8 u8, 2; nxv4u8 u8, 4; nxv8u8 u8, 8; nxv2u16 u16, 2; nxv4u16 u16, 4; nxv2u32 u32, 2;
      nxv2f32 f32, 2; svbool2_t bool, 2; svbool4_t bool, 4; svbool8_t bool, 8; }
#[repr(C)] pub struct Tuple { bits: u64, status: bool }
"""


def vec_class(t):
    """Class of a NEON vector type name, `None` for others: `v8`/`v16` (bytes), `v8x2`.. for structs of vectors."""
    m = re.fullmatch(r'(?:u?int|float|poly|mfloat|bfloat)(\d+)x(\d+)(?:x(\d+))?_t', t)
    if not m:
        return None
    bytes_ = int(m.group(1)) * int(m.group(2)) // 8
    return f"v{bytes_}" + (f"x{m.group(3)}" if m.group(3) else "")


def sve_class(t):
    if re.fullmatch(r'svbool(\d*)_t', t):
        return "p"
    m = re.fullmatch(r'sv(?:u?int|float|bfloat|mfloat)\d+(?:x(\d))?_t', t)
    if m:
        return "z" + (f"x{m.group(1)}" if m.group(1) else "")
    if re.fullmatch(r'nxv\d+[iuf]\d+', t):
        return "z"
    return None


def scalar_class(t):
    if t in ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "p64", "bool", "svpattern", "svprfop"):
        return "x"
    if t.startswith("*"):
        return "x"
    if t in ("f16", "f32", "f64"):
        return {"f16": "h", "f32": "s", "f64": "d"}[t]
    if t == "()":
        return "-"
    if t == "Tuple":
        return "m16"
    return None


def cls(t):
    return vec_class(t) or sve_class(t) or scalar_class(t)


def rust_ty(t):
    """The type in the generated crate: enums of immediates as their `i32` (the same in LLVM), `p64` as `u64`."""
    if t in ("svpattern", "svprfop"):
        return "i32"
    return {"p64": "u64"}.get(t, t.replace("crate::ffi::c_void", "c_void"))


def is_sve(d):
    return d["link"].startswith("llvm.aarch64.sve.") or any(sve_class(t) for t in d["params"] + [d["ret"]])


F16_TUPLE = re.compile(r'(?:float16|bfloat16|mfloat8)x(\d+)x(\d)_t')


def abi_ty(t):
    """The wrapper's type for `t`: tuples of f16 (bf16, fp8) vectors as the same tuples of integer vectors, which the C
    convention passes and returns in vector registers like every other tuple (rustc does not treat the f16 ones as
    homogeneous aggregates and would return them through x8)."""
    m = F16_TUPLE.fullmatch(t)
    if m:
        bits = 16 if not t.startswith("mfloat8") else 8
        return f"int{bits}x{m.group(1)}x{m.group(2)}_t"
    return rust_ty(t)


def wrapper(i, d, imms):
    """A wrapper for declaration `d`; `imms` maps parameter index -> literal for the immediate parameters. Every wrapper
    has the C convention: integers in x0.., floats and vectors in v0.. (z0.. for SVE vectors), predicates in p0..,
    results in x0, v0, z0 or p0 (x0, x1 for a 16-byte struct)."""
    ps = [rust_ty(t) for t in d["params"]]
    ret = rust_ty(d["ret"])
    decl = f'    #[link_name = "{d["link"]}"] fn f{i}({", ".join(f"p{k}: {t}" for k, t in enumerate(ps))}) -> {ret};'
    wp = [abi_ty(t) for t in d["params"]]
    args = ", ".join(f"p{k}: {t}" for k, t in enumerate(wp) if k not in imms)
    def arg(k):
        if k in imms:
            return imms[k]
        return f"core::mem::transmute(p{k})" if wp[k] != ps[k] else f"p{k}"
    call = f"f{i}({', '.join(arg(k) for k in range(len(ps)))})"
    wret = abi_ty(d["ret"])
    if wret != ret:
        call = f"core::mem::transmute({call})"
    feat = f'#[target_feature(enable = "{SVE_FEATURES}")] ' if is_sve(d) else ""
    head = f"#[unsafe(no_mangle)] {feat}pub unsafe extern \"C\" fn w{i}"
    body = f"{head}({args}) -> {wret} {{ unsafe {{ {call} }} }}"
    return decl, body


def compile_unit(work, tag, items):
    """Compiles wrappers `items` = [(sym, decl, body)]; returns ({sym: [(word, text)]}, error text)."""
    src = os.path.join(work, f"{tag}.rs")
    obj = os.path.join(work, f"{tag}.o")
    with open(src, "w") as f:
        f.write(PRELUDE)
        f.write('unsafe extern "unadjusted" {\n')
        for _, decl, _ in items:
            f.write(decl + "\n")
        f.write("}\n")
        for _, _, body in items:
            f.write(body + "\n")
    env = dict(os.environ, RUSTC_BOOTSTRAP="1")
    r = subprocess.run(["rustc", "--edition", "2024", "--crate-type=lib", "--emit=obj", "-O", "-C",
                        f"target-feature={NEON_FEATURES}", "-C", "codegen-units=1", src, "-o", obj],
                       capture_output=True, text=True, env=env, close_fds=False)
    if r.returncode != 0:
        return None, r.stderr
    # Wrappers with the same code may share an address (merged functions): every name at an address gets its code.
    syms = {}
    nm = subprocess.run(["nm", "-n", obj], capture_output=True, text=True, close_fds=False).stdout
    for line in nm.splitlines():
        p = line.split()
        if len(p) == 3 and p[1] == "T":
            syms.setdefault(int(p[0], 16), []).append(p[2].lstrip("_"))
    dis = subprocess.run(["objdump", "-d", "--no-print-imm-hex", obj], capture_output=True, text=True,
                         close_fds=False).stdout
    out, cur = {}, None
    for line in dis.splitlines():
        m = re.match(r'\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(.*)', line)
        if not m:
            continue
        addr, word, text = int(m.group(1), 16), int(m.group(2), 16), m.group(3).strip()
        if addr in syms:
            cur = syms[addr]
            for name in cur:
                out[name] = []
        if cur is not None:
            for name in cur:
                out[name].append((word, re.sub(r'\s+', ' ', text)))
    return out, None


BAD_REG = re.compile(r'\b(sp|x(1[6-9]|2\d|30)|w(1[6-9]|2\d|30)|[vqdshbz](8|9|1[0-5])|fp|lr)\b')


SRET_STORE = re.compile(r'(stp|str) ([qd])(\d+), (?:([qd])(\d+), )?\[x8(?:, #(\d+))?\]')


def strip_sret(body, rcls):
    """rustc returns a struct of 2-4 vectors of more than 16 bytes through x8 (no homogeneous aggregate): drop the
    trailing stores of v0.. to `[x8, #k * size]`, leaving the members in v0.. like the shorter structs."""
    m = re.fullmatch(r'v(8|16)x(\d)', rcls or "")
    if not m:
        return body, None
    size, n = int(m.group(1)), int(m.group(2))
    got = set()
    while body:
        mm = SRET_STORE.fullmatch(body[-1][1])
        if not mm:
            break
        width = 8 if mm.group(2) == "d" else 16
        off = int(mm.group(6) or 0)
        got.add((int(mm.group(3)), off, width))
        if mm.group(1) == "stp":
            got.add((int(mm.group(5)), off + width, width))
        body = body[:-1]
    if not got:
        return body, None
    if got != {(k, k * size, size) for k in range(n)}:
        return None, f"result stores through x8 not of v0..v{n - 1}: {sorted(got)}"
    return body, None


def check_seq(seq, rcls=None):
    """The instructions before the `ret`, or an error: only registers the IR leaves free, no branches or loads of
    literals."""
    if not seq or seq[-1][1] != "ret":
        return None, "does not end in ret"
    body, err = strip_sret(seq[:-1], rcls)
    if err:
        return None, err
    for w, t in body:
        mn = t.split()[0]
        if mn in ("b", "bl", "br", "blr", "adrp", "ret", "cbz", "cbnz", "tbz", "tbnz") or mn.startswith("b."):
            return None, f"control flow or address: {t}"
        if mn == "adr" and " x" in t:
            return None, f"pc-relative address: {t}"
        if "[x8" in t:
            return None, f"result through x8: {t}"
        if mn.startswith("ldr") and "[" not in t:
            return None, f"literal load: {t}"
        if BAD_REG.search(t.split(None, 1)[1] if " " in t else ""):
            return None, f"register outside the free set: {t}"
    return [w for w, _ in body], None


def build_items(uniq, infos):
    """Every wrapper to compile: `(key, decl index, imm values)`."""
    items = []
    for i, d in enumerate(uniq):
        info = infos[i]
        if info is None:
            items.append((f"w{i}", i, None))
        else:
            for t, vals in enumerate(info[1]):
                items.append((f"w{i}_{t}", i, vals))
    return items


def compile_all(work, uniq, infos, items, jobs, chunk=300):
    """Compiles `items` in chunks; a chunk that fails is split until the failing wrappers are alone."""
    results, errors = {}, {}
    cache_path = os.path.join(work, "cache.json")
    import json
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

    def text_of(key, i, vals):
        imms = {} if vals is None else {k: archgen_parse.imm_literal(uniq[i]["link"], k, v) for k, v in zip(infos[i][0], vals)}
        decl, body = wrapper(i, uniq[i], imms)
        return decl + "\n" + body

    rest = []
    for it in items:
        t = text_of(*it)
        if t in cache:
            results[it[0]] = cache[t]
        else:
            rest.append(it)
    print(f"{len(items) - len(rest)} cached, {len(rest)} to compile", file=sys.stderr)
    items = rest

    def run(tag, part):
        src = []
        for key, i, vals in part:
            imms = {} if vals is None else {k: archgen_parse.imm_literal(uniq[i]["link"], k, v) for k, v in zip(infos[i][0], vals)}
            decl, body = wrapper(i, uniq[i], imms)
            decl = decl.replace(f" fn f{i}(", f" fn f{key}(")
            body = body.replace(f"fn w{i}(", f"fn {key}(").replace(f"f{i}(", f"f{key}(")
            src.append((key, decl, body))
        return part, compile_unit(work, tag, src)

    todo = [items[k:k + chunk] for k in range(0, len(items), chunk)]
    n = 0
    while todo:
        with cf.ThreadPoolExecutor(jobs) as ex:
            futs = []
            for part in todo:
                n += 1
                futs.append(ex.submit(run, f"u{n}", part))
            todo = []
            for f in futs:
                part, (out, err) = f.result()
                if out is not None:
                    for key, i, vals in part:
                        results[key] = out.get(key)
                        cache[text_of(key, i, vals)] = results[key]
                elif len(part) == 1:
                    errors[part[0][0]] = err
                else:
                    h = len(part) // 2
                    todo += [part[:h], part[h:]]
    json.dump(cache, open(cache_path, "w"))
    return results, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.path.join(HERE, "..", "..", "..", "target", "archgen"))
    ap.add_argument("--src", default=os.path.join(
        subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True).stdout.strip(),
        "lib/rustlib/src/rust/library/stdarch/crates/core_arch/src"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--emit-only", action="store_true", help="write the table from the last run's raw.json")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    import json
    import archgen_emit
    if a.emit_only:
        raw = json.load(open(os.path.join(a.work, "raw.json")))
        infos = [None if x is None else (x[0], [tuple(t) for t in x[1]]) for x in raw["infos"]]
        stats, rej = archgen_emit.emit(raw["uniq"], infos, raw["results"], OUT)
        print(stats, file=sys.stderr)
        for r in rej:
            print("  not in the table:", *r, file=sys.stderr)
        return
    ds = archgen_parse.decls(a.src)
    texts = {f: open(os.path.join(a.src, f)).read() for f in archgen_parse.FILES}
    consts = {}
    for t in texts.values():
        for n, v in re.findall(r'const (\w+): i32 = (\d+);', t):
            consts[n] = int(v)
    # One wrapper per distinct (link name, signature); the immediates of all its callers.
    by, uniq, infos = {}, [], []
    for d in ds:
        k = (d["link"], tuple(d["params"]), d["ret"])
        info = archgen_parse.imm_info(a.src, d, texts, consts)
        if k not in by:
            by[k] = len(uniq)
            uniq.append(d)
            infos.append(info)
        elif info is not None:
            j = by[k]
            old = infos[j]
            if old is None or old[0] != info[0]:
                infos[j] = info if old is None else old
            else:
                infos[j] = (old[0], sorted(set(old[1]) | set(info[1])))
    items = build_items(uniq, infos)
    print(f"{len(ds)} declarations, {len(uniq)} distinct, {len(items)} wrappers", file=sys.stderr)
    results, errors = compile_all(a.work, uniq, infos, items, a.jobs)
    print(f"{len(results)} compiled, {len(errors)} failed", file=sys.stderr)
    with open(os.path.join(a.work, "errors.txt"), "w") as f:
        for key, e in sorted(errors.items()):
            i = int(key[1:].split("_")[0])
            f.write(f"== {key} {uniq[i]['link']} {uniq[i]['params']} -> {uniq[i]['ret']}\n{e}\n")
    with open(os.path.join(a.work, "raw.json"), "w") as f:
        json.dump({"uniq": uniq, "infos": infos, "results": results, "errors": sorted(errors)}, f)
    stats, rej = archgen_emit.emit(uniq, infos, results, OUT)
    print(stats, file=sys.stderr)
    for r in rej:
        print("  not in the table:", *r, file=sys.stderr)


if __name__ == "__main__":
    main()
