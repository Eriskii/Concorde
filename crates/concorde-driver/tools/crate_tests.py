#!/usr/bin/env python3
"""Real upstream crates' own unit test suites (`#[test]`) compiled and executed under Concorde.

Discovers cached upstream crate sources in `$CARGO_HOME/registry/src/*/` (default `~/.cargo/registry/src/*/`),
runs each crate's real upstream `#[test]` suite in an isolated `/tmp/concorde_crate_tests/` workspace, verifies
0 failures (and optionally exact pass-count parity against `rustc` via `--compare`), and deletes each crate's
temporary build directory immediately after running so disk usage stays near zero.

Two execution modes per crate:
- `cargo`: copies the upstream crate into `/tmp/concorde_crate_tests/<name>/pkg` (isolating it with `[workspace]`),
  then runs `RUSTC=<concorde> cargo test --lib --offline` (for crates whose deps & dev-deps are locally cached).
- `direct`: compiles any required library dependencies via `concorde --crate-type lib` manifests, then compiles
  the upstream crate's `src/lib.rs` (or `tests/<file>.rs`) directly with `concorde --test` (for crates whose
  upstream `Cargo.toml` lists uncached `[dev-dependencies]` like `criterion`/`proptest`/`trybuild`, while the
  unit tests in `src/` themselves need only std or cached runtime deps).

usage: crate_tests.py [--compare] [--online] [--keep] [--out DIR] [--list] [--verbose] [name-substring ...]
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib

from harness import CONCORDE, TRIP, cargo_env, died_at_launch, first_error, run, text, tool_path

RESULT_RE = re.compile(
    r"test result:\s+(ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;"
)

# Curated upstream crates from `~/.cargo/registry/src/*/`.
# Fields:
#   name:     package name in Cargo registry
#   mode:     "cargo" (RUSTC=concorde cargo test --lib --offline) or "direct" (concorde --test)
#   crate:    Rust crate_name (defaults to name.replace('-', '_'))
#   edition:  optional override (defaults to Cargo.toml package.edition)
#   features: list of feature names to enable via `--cfg feature="..."` (direct) or `--features` (cargo)
#   cfgs:     extra `--cfg` flags for direct mode
#   deps:     list of direct dep specs: (extern_name, pkg_name, features_list, cfgs_list)
#   test_bin: optional relative path for integration test file (direct mode; defaults to src/lib.rs)
#   args:     extra arguments passed to the compiled test binary (e.g. ["--", "--skip", "..."])
SUITES = [
    # --- Mode A: full `RUSTC=concorde cargo test --lib --offline` (34 crates) ---
    {"name": "strsim", "mode": "cargo"},
    {"name": "percent-encoding", "mode": "cargo"},
    {"name": "heck", "mode": "cargo"},
    {"name": "crc-catalog", "mode": "cargo"},
    {"name": "regex-syntax", "mode": "cargo"},
    {"name": "rustc-hash", "mode": "cargo"},
    {"name": "xml-rs", "mode": "cargo"},
    {"name": "pxfm", "mode": "cargo"},
    {"name": "quick-error", "mode": "cargo"},
    {"name": "range-alloc", "mode": "cargo"},
    {"name": "mime", "mode": "cargo"},
    {"name": "vec_map", "mode": "cargo"},
    {"name": "font8x8", "mode": "cargo"},
    {"name": "objc2-encode", "mode": "cargo"},
    {"name": "termcolor", "mode": "cargo"},
    {"name": "disqualified", "mode": "cargo"},
    {"name": "identity-hash", "mode": "cargo"},
    {"name": "version_check", "mode": "cargo"},
    {"name": "litrs", "mode": "cargo"},
    {"name": "parlance", "mode": "cargo"},
    {"name": "siphasher", "mode": "cargo"},
    {"name": "kamadak-exif", "mode": "cargo"},
    {"name": "font-types", "mode": "cargo"},
    {"name": "num-rational", "mode": "cargo"},
    {"name": "ureq-proto", "mode": "cargo"},
    {"name": "ash", "mode": "cargo"},
    {"name": "jxl-grid", "mode": "cargo"},
    {"name": "tiny-skia-path", "mode": "cargo"},
    {"name": "matchers", "mode": "cargo"},
    {"name": "bytecheck", "mode": "cargo"},
    {"name": "brotli-decompressor", "mode": "cargo"},
    {"name": "send_wrapper", "mode": "cargo"},
    {"name": "rectangle-pack", "mode": "cargo"},
    {"name": "fallible-iterator", "mode": "cargo"},
    # --- Mode B: direct `concorde --test` with local registry `--extern` deps (68 crates) ---
    {"name": "adler2", "mode": "direct", "features": ["std"]},
    {"name": "crc", "mode": "direct", "features": [], "deps": [("crc_catalog", "crc-catalog", [], [])]},
    {"name": "once_cell", "mode": "direct", "features": ["std"]},
    {
        "name": "miniz_oxide",
        "mode": "direct",
        "features": ["with-alloc"],
        "deps": [("adler2", "adler2", ["std"], [])],
    },
    {
        "name": "simple-dns",
        "mode": "direct",
        "features": ["std"],
        "deps": [("bitflags", "bitflags", ["std"], [])],
    },
    {
        "name": "num-integer",
        "mode": "direct",
        "features": ["std"],
        "deps": [("num_traits", "num-traits", ["std"], [])],
    },
    {
        "name": "tracing-core",
        "mode": "direct",
        "features": ["std"],
        "deps": [("once_cell", "once_cell", ["std"], [])],
        # `tracing-core 0.1.36`'s `level_filter_reprs` asserts pre-1.99 rustc niche layout (`5` vs `usize::MAX`),
        # failing identically on `rustc 1.99.1` itself.
        "args": ["--skip", "level_filter_reprs"],
    },
    {"name": "bitflags", "mode": "direct", "features": ["std"]},
    {"name": "httparse", "mode": "direct", "features": ["std"]},
    {"name": "unicase", "mode": "direct", "features": []},
    {"name": "const_soft_float", "mode": "direct", "features": []},
    {
        "name": "convert_case",
        "mode": "direct",
        "features": [],
        "deps": [("unicode_segmentation", "unicode-segmentation", [], [])],
    },
    {
        "name": "walkdir",
        "mode": "direct",
        "features": [],
        "deps": [("same_file", "same-file", [], [])],
    },
    {
        "name": "aho-corasick",
        "mode": "direct",
        "features": ["std", "perf-literal"],
        "deps": [("memchr", "memchr", ["std", "alloc"], [])],
    },
    {"name": "itoa", "mode": "direct", "test_bins": ["tests/test.rs"]},
    {
        "name": "ryu",
        "mode": "direct",
        "test_bins": ["tests/common_test.rs", "tests/d2s_intrinsics_test.rs", "tests/d2s_table_test.rs"],
    },
    {"name": "fastrand", "mode": "direct", "features": ["std", "alloc"], "test_bins": ["tests/smoke.rs"]},
    {"name": "slab", "mode": "direct", "features": ["std"], "test_bins": ["tests/slab.rs"]},
    {
        "name": "semver",
        "mode": "direct",
        "features": ["std"],
        "test_bins": ["tests/test_version.rs", "tests/test_version_req.rs", "tests/test_identifier.rs"],
    },
    {"name": "tinyvec", "mode": "direct", "features": ["alloc"]},
    {"name": "typed-arena", "mode": "direct", "features": ["std"]},
    {"name": "nonmax", "mode": "direct", "features": ["std"]},
    {
        "name": "num-iter",
        "mode": "direct",
        "features": ["std"],
        "deps": [
            ("num_traits", "num-traits", ["std"], []),
            ("num_integer", "num-integer", ["std"], []),
        ],
    },
    {"name": "num-traits", "mode": "direct", "features": ["std"]},
    {"name": "typed-path", "mode": "direct", "features": ["std"]},
    {"name": "uuid", "mode": "direct", "features": ["std"]},
    {"name": "log", "mode": "direct", "features": []},
    {
        "name": "num-complex",
        "mode": "direct",
        "features": ["std"],
        "deps": [("num_traits", "num-traits", ["std"], [])],
    },
    {"name": "dpi", "mode": "direct", "features": ["std"]},
    {
        "name": "unicode-normalization",
        "mode": "direct",
        "features": ["std"],
        "deps": [("tinyvec", "tinyvec", ["alloc"], [])],
    },
    {
        "name": "euclid",
        "mode": "direct",
        "features": ["std"],
        "deps": [("num_traits", "num-traits", ["std"], [])],
    },
    {"name": "bit-vec", "mode": "direct", "features": ["std"]},
    {
        "name": "bit-set",
        "mode": "direct",
        "features": ["std"],
        "deps": [("bit_vec", "bit-vec", ["std"], [])],
    },
    {"name": "x11rb-protocol", "mode": "direct", "features": ["std"]},
    {"name": "ipnet", "mode": "direct", "features": ["std", "alloc"]},
    {"name": "dotenvy", "mode": "direct", "features": []},
    {"name": "litemap", "mode": "direct", "features": ["alloc"]},
    {"name": "smawk", "mode": "direct", "features": []},
    {"name": "typenum", "mode": "direct", "features": []},
    {"name": "dispatch", "mode": "direct", "features": []},
    {"name": "fax", "mode": "direct", "features": []},
    {"name": "rend", "mode": "direct", "features": []},
    {"name": "netlink-packet-core", "mode": "direct", "features": []},
    {"name": "base64ct", "mode": "direct", "features": ["std", "alloc"]},
    {
        "name": "constgebra",
        "mode": "direct",
        "features": [],
        "deps": [("const_soft_float", "const_soft_float", [], [])],
    },
    {"name": "dasp_sample", "mode": "direct", "features": ["std"], "test_bins": ["tests/conv.rs", "tests/types.rs"]},
    {"name": "fixedbitset", "mode": "direct", "features": ["std"], "test_bins": ["tests/tests.rs"]},
    {"name": "mac-addr", "mode": "direct", "features": ["std", "alloc"], "test_bins": ["tests/basic.rs", "tests/basic8.rs"]},
    {"name": "zeroize", "mode": "direct", "features": ["std", "alloc"], "test_bins": ["tests/alloc.rs", "tests/zeroize.rs"]},
    {"name": "seize", "mode": "direct", "features": [], "test_bins": ["tests/lib.rs"]},
    {"name": "yazi", "mode": "direct", "features": ["std"]},
    {"name": "urlencoding", "mode": "direct", "features": []},
    {"name": "ciborium-io", "mode": "direct", "features": ["std", "alloc"]},
    {"name": "anstyle", "mode": "direct", "features": ["std"]},
    {"name": "shlex", "mode": "direct", "features": ["std"]},
    {"name": "bumpalo", "mode": "direct", "features": ["std", "collections"]},
    {
        "name": "bytes",
        "mode": "direct",
        "features": ["std"],
        "test_bins": [
            "src/lib.rs",
            "tests/test_buf.rs",
            "tests/test_buf_mut.rs",
            "tests/test_bytes.rs",
            "tests/test_bytes_odd_alloc.rs",
            "tests/test_bytes_vec_alloc.rs",
            "tests/test_chain.rs",
            "tests/test_debug.rs",
            "tests/test_iter.rs",
            "tests/test_reader.rs",
            "tests/test_take.rs",
        ],
    },
    {"name": "accesskit", "mode": "direct", "features": ["std"], "deps": [("uuid", "uuid", ["std"], [])]},
    {
        "name": "zune-jpeg",
        "mode": "direct",
        "features": ["std", "neon"],
        "deps": [("zune_core", "zune-core", ["std"], [])],
    },
    {"name": "matchit", "mode": "direct", "features": []},
    {
        "name": "object",
        "mode": "direct",
        "features": ["read_core", "std"],
        "deps": [("memchr", "memchr", ["std", "alloc"], [])],
    },
    {"name": "glam", "mode": "direct", "features": ["std"]},
    {"name": "smol_str", "mode": "direct", "features": ["std"]},
    {"name": "rustc-demangle", "mode": "direct", "features": ["std"]},
    {
        "name": "cmov",
        "mode": "direct",
        "features": [],
        "test_bins": ["src/lib.rs", "tests/core_impls.rs", "tests/regression.rs"],
    },
    {
        "name": "ctutils",
        "mode": "direct",
        "features": ["alloc"],
        "deps": [("cmov", "cmov", [], [])],
    },
    {"name": "yasna", "mode": "direct", "features": ["std"]},
    {"name": "either", "mode": "direct", "features": ["std"]},
]


def registry_index():
    """Returns `{pkg_name: [(version_tuple, version_str, dir_path, toml_dict), ...]}` from local Cargo registry."""
    cargo_home = os.environ.get("CARGO_HOME", os.path.expanduser("~/.cargo"))
    idx = {}
    for rd in glob.glob(os.path.join(cargo_home, "registry", "src", "*")):
        if not os.path.isdir(rd):
            continue
        for entry in os.listdir(rd):
            p = os.path.join(rd, entry)
            toml_p = os.path.join(p, "Cargo.toml")
            if not (os.path.isdir(p) and os.path.exists(toml_p)):
                continue
            try:
                data = tomllib.loads(open(toml_p, "rb").read().decode("utf-8", errors="replace"))
            except Exception:
                continue
            pkg = data.get("package", {})
            name = pkg.get("name")
            ver = pkg.get("version", "0.0.0")
            if not name:
                continue
            parts = tuple(int(x) if x.isdigit() else 0 for x in re.split(r"[.+-]", ver)[:4])
            idx.setdefault(name, []).append((parts, ver, p, data))
    for v in idx.values():
        v.sort(key=lambda t: (t[0], t[1]))
    return idx


def pkg_env(base_env, pkg_dir, data):
    """Populate `CARGO_*` compile-time environment variables expected by upstream `env!(...)` macros."""
    env = dict(base_env)
    pkg = data.get("package", {})
    ver = pkg.get("version", "0.0.0")
    nums = (re.split(r"[.+-]", ver) + ["0", "0", "0"])[:3]
    env["CARGO_MANIFEST_DIR"] = pkg_dir
    env["CARGO_PKG_NAME"] = pkg.get("name", "")
    env["CARGO_PKG_VERSION"] = ver
    env["CARGO_PKG_VERSION_MAJOR"] = nums[0]
    env["CARGO_PKG_VERSION_MINOR"] = nums[1]
    env["CARGO_PKG_VERSION_PATCH"] = nums[2]
    env["CARGO_PKG_VERSION_PRE"] = ""
    env["CARGO_PKG_AUTHORS"] = ":".join(pkg.get("authors", []))
    env["CARGO_PKG_DESCRIPTION"] = pkg.get("description", "")
    env["CARGO_PKG_HOMEPAGE"] = pkg.get("homepage", "")
    env["CARGO_PKG_REPOSITORY"] = pkg.get("repository", "")
    env["CARGO_CRATE_NAME"] = pkg.get("name", "").replace("-", "_")
    return env


def parse_test_summary(out_bytes):
    """Sums `(passed, failed, ignored, any_failed)` across all `test result:` lines."""
    passed = failed = ignored = 0
    saw = False
    for m in RESULT_RE.finditer(text(out_bytes)):
        saw = True
        passed += int(m.group(2))
        failed += int(m.group(3))
        ignored += int(m.group(4))
    return saw, passed, failed, ignored


def run_with_retry(cmd, timeout=300, env=None, cwd=None):
    """Runs `cmd`, retrying up to twice on silent macOS launch crashes (matching cargo_corpus.py)."""
    for attempt in range(3):
        rc, out, err, ms = run(cmd, timeout, env, cwd)
        if not died_at_launch(rc, err) or attempt == 2:
            return rc, out, err, ms
    return rc, out, err, ms


def run_cargo_mode(spec, reg, work_dir, use_concorde, verbose=False, online=False):
    name = spec["name"]
    if name not in reg:
        return False, 0, 0, 0, 0.0, "not in local registry"
    _, ver, src_dir, _ = reg[name][-1]
    pkg_dir = os.path.join(work_dir, "pkg")
    target_dir = os.path.join(work_dir, "target")
    shutil.copytree(src_dir, pkg_dir, symlinks=True)
    # Isolate copied crate from any enclosing Cargo workspace (e.g. Concorde itself).
    toml_p = os.path.join(pkg_dir, "Cargo.toml")
    toml_txt = open(toml_p, "r", encoding="utf-8", errors="replace").read()
    if "[workspace]" not in toml_txt:
        with open(toml_p, "a", encoding="utf-8") as f:
            f.write("\n[workspace]\n")
    env = cargo_env(target_dir, use_concorde)
    cmd = [tool_path("cargo"), "test", "--lib"]
    if not online:
        cmd.append("--offline")
    if spec.get("features"):
        cmd += ["--features", ",".join(spec["features"])]
    if spec.get("args"):
        cmd += spec["args"]
    t0 = time.perf_counter()
    rc, out, err, _ = run_with_retry(cmd, 300, env, pkg_dir)
    dt_ms = (time.perf_counter() - t0) * 1e3
    saw, passed, failed, ignored = parse_test_summary(out + b"\n" + err)
    if rc != 0 or not saw or failed > 0 or passed == 0:
        if verbose:
            print(f"--- VERBOSE {name} (cargo rc={rc}) ---", flush=True)
            print("\n".join(text(out + b"\n" + err).splitlines()[-40:]), flush=True)
        why = first_error(err + b"\n" + out) if (rc != 0 or failed > 0) else "0 tests executed"
        return False, passed, failed, ignored, dt_ms, f"cargo test failed (rc={rc}): {why}"
    return True, passed, failed, ignored, dt_ms, ver


def build_dep_rlib(compiler, dep_name, pkg_name, features, cfgs, reg, work_dir, use_concorde, built):
    """Builds a dependency crate as an rlib/manifest into `work_dir/deps/` (recursing for transitive deps)."""
    if dep_name in built:
        return built[dep_name], None
    if pkg_name not in reg:
        return None, f"missing dep {pkg_name}"
    _, _, dep_dir, data = reg[pkg_name][-1]
    deps_dir = os.path.join(work_dir, "deps")
    os.makedirs(deps_dir, exist_ok=True)
    # Handle required non-optional deps of this dep automatically (e.g. hashbrown -> equivalent, foldhash).
    extern_flags = []
    for dkey, dval in data.get("dependencies", {}).items():
        if isinstance(dval, dict) and dval.get("optional"):
            # Include optional dep only if enabled by a requested feature.
            if dkey not in features and f"dep:{dkey}" not in features:
                continue
        dpkg = dval.get("package", dkey) if isinstance(dval, dict) else dkey
        if dpkg in ("core", "alloc", "std"):
            continue
        if dpkg not in reg:
            continue
        dfeats = list(dval.get("features", [])) if isinstance(dval, dict) else []
        if not (isinstance(dval, dict) and dval.get("default-features") is False):
            _, _, _, ddata = reg[dpkg][-1]
            for f in ddata.get("features", {}).get("default", []):
                if "/" not in f and ":" not in f and f not in dfeats:
                    dfeats.append(f)
        sub_rlib, err = build_dep_rlib(
            compiler, dkey.replace("-", "_"), dpkg, dfeats, [], reg, work_dir, use_concorde, built
        )
        if err:
            return None, err
        extern_flags += ["--extern", f"{dkey.replace('-', '_')}={sub_rlib}"]

    ed = str(data.get("package", {}).get("edition", "2015"))
    lib_rs = os.path.join(dep_dir, data.get("lib", {}).get("path", "src/lib.rs"))
    out_rlib = os.path.join(deps_dir, f"lib{dep_name}.rlib")
    cmd = [
        compiler,
        "--crate-type",
        "lib",
        "--crate-name",
        dep_name,
        "--edition",
        ed,
        lib_rs,
        "-o",
        out_rlib,
        "-L",
        f"dependency={deps_dir}",
    ]
    if not use_concorde:
        cmd += ["--cap-lints", "allow"]
    for f in features:
        cmd += ["--cfg", f'feature="{f}"']
    for c in cfgs:
        cmd += ["--cfg", c]
    cmd += extern_flags
    env = pkg_env(os.environ, dep_dir, data)
    rc, out, err, _ = run_with_retry(cmd, 120, env, dep_dir)
    if rc != 0:
        return None, f"dep {pkg_name} failed: {first_error(err + b'\\n' + out)}"
    built[dep_name] = out_rlib
    return out_rlib, None


def run_direct_mode(spec, reg, work_dir, use_concorde, verbose=False):
    name = spec["name"]
    if name not in reg:
        return False, 0, 0, 0, 0.0, "not in local registry"
    _, ver, src_dir, data = reg[name][-1]
    compiler = CONCORDE if use_concorde else tool_path("rustc")
    crate_name = spec.get("crate") or data.get("lib", {}).get("name") or name.replace("-", "_")
    ed = str(spec.get("edition") or data.get("package", {}).get("edition", "2015"))
    features = list(spec.get("features", []))
    cfgs = list(spec.get("cfgs", []))

    t0 = time.perf_counter()
    built = {}
    extern_flags = []
    deps_dir = os.path.join(work_dir, "deps")
    os.makedirs(deps_dir, exist_ok=True)
    for ext_name, pkg_name, dfeats, dcfgs in spec.get("deps", []):
        rlib, err = build_dep_rlib(compiler, ext_name, pkg_name, dfeats, dcfgs, reg, work_dir, use_concorde, built)
        if err:
            return False, 0, 0, 0, (time.perf_counter() - t0) * 1e3, err
        extern_flags += ["--extern", f"{ext_name}={rlib}"]

    lib_rel = data.get("lib", {}).get("path", "src/lib.rs")
    test_rels = list(spec.get("test_bins") or ([spec["test_bin"]] if spec.get("test_bin") else [lib_rel]))
    needs_self_lib = any(r != lib_rel for r in test_rels)
    self_extern = []
    if needs_self_lib:
        lib_rlib, err = build_dep_rlib(compiler, crate_name, name, features, cfgs, reg, work_dir, use_concorde, built)
        if err:
            return False, 0, 0, 0, (time.perf_counter() - t0) * 1e3, err
        self_extern = ["--extern", f"{crate_name}={lib_rlib}"]

    env = pkg_env(os.environ, src_dir, data)
    tot_pass = tot_fail = tot_ign = 0
    for idx_t, rel in enumerate(test_rels):
        root_rs = os.path.join(src_dir, rel)
        is_lib = rel == lib_rel
        bin_crate = crate_name if is_lib else os.path.splitext(os.path.basename(rel))[0].replace("-", "_")
        exe = os.path.join(work_dir, f"{crate_name}_tests_{idx_t}")
        cmd = [
            compiler,
            "--test",
            "--crate-name",
            bin_crate,
            "--edition",
            ed,
            root_rs,
            "-o",
            exe,
            "-L",
            f"dependency={deps_dir}",
        ]
        if not use_concorde:
            cmd += ["--cap-lints", "allow"]
        for f in features:
            cmd += ["--cfg", f'feature="{f}"']
        for c in cfgs:
            cmd += ["--cfg", c]
        cmd += extern_flags
        if not is_lib:
            cmd += self_extern

        rc, out, err, _ = run_with_retry(cmd, 300, env, src_dir)
        if rc != 0:
            dt_ms = (time.perf_counter() - t0) * 1e3
            if verbose:
                print(f"--- VERBOSE {name} ({rel} compile rc={rc}) ---", flush=True)
                print("\n".join(text(err + b"\n" + out).splitlines()[-40:]), flush=True)
            return False, tot_pass, tot_fail, tot_ign, dt_ms, f"{rel} compile failed (rc={rc}): {first_error(err + b'\\n' + out)}"

        run_cmd = [exe] + [a for a in spec.get("args", []) if a != "--"]
        rrc, rout, rerr, _ = run_with_retry(run_cmd, 120, env, src_dir)
        saw, passed, failed, ignored = parse_test_summary(rout + b"\n" + rerr)
        tot_pass += passed
        tot_fail += failed
        tot_ign += ignored
        if rrc != 0 or not saw or failed > 0:
            dt_ms = (time.perf_counter() - t0) * 1e3
            if verbose:
                print(f"--- VERBOSE {name} ({rel} run rc={rrc}) ---", flush=True)
                print("\n".join(text(rout + b"\n" + rerr).splitlines()[-40:]), flush=True)
            why = first_error(rerr + b"\n" + rout)
            return False, tot_pass, tot_fail, tot_ign, dt_ms, f"{rel} test run failed (rc={rrc}): {why}"

    dt_ms = (time.perf_counter() - t0) * 1e3
    if tot_pass == 0:
        return False, 0, tot_fail, tot_ign, dt_ms, "0 tests executed"
    return True, tot_pass, tot_fail, tot_ign, dt_ms, ver


def run_suite(spec, reg, work_dir, use_concorde, verbose=False, online=False):
    if spec["mode"] == "cargo":
        return run_cargo_mode(spec, reg, work_dir, use_concorde, verbose=verbose, online=online)
    return run_direct_mode(spec, reg, work_dir, use_concorde, verbose=verbose)


def corpus_pinned_versions():
    """Reads pinned crate versions from `crates/concorde-driver/tests/cargo/*/Cargo.lock` for deterministic `--online` fetch."""
    from harness import ROOT

    pins = {}
    for lock in glob.glob(os.path.join(ROOT, "crates", "concorde-driver", "tests", "cargo", "*", "Cargo.lock")):
        try:
            data = tomllib.loads(open(lock, "rb").read().decode("utf-8", errors="replace"))
        except Exception:
            continue
        for pkg in data.get("package", []):
            name, ver, src = pkg.get("name"), pkg.get("version"), pkg.get("source", "")
            if name and ver and src.startswith("registry+"):
                pins.setdefault(name, ver)
    return pins


def fetch_missing_crates(selected, reg):
    """Populates `$CARGO_HOME/registry/src/` for any selected crate (or direct-mode dep) missing locally."""
    need = []
    seen = set()
    for spec in selected:
        for pkg in [spec["name"]] + [d[1] for d in spec.get("deps", [])]:
            if pkg not in reg and pkg not in seen:
                seen.add(pkg)
                need.append(pkg)
    if not need:
        return reg
    pins = corpus_pinned_versions()
    scratch = tempfile.mkdtemp(prefix=f"concorde_fetch_{os.getpid()}_")
    try:
        os.makedirs(os.path.join(scratch, "src"), exist_ok=True)
        open(os.path.join(scratch, "src", "lib.rs"), "w").write("")
        lines = [
            "[package]",
            'name = "concorde_ci_fetch"',
            'version = "0.1.0"',
            'edition = "2021"',
            "",
            "[workspace]",
            "",
            "[dependencies]",
        ]
        for pkg in need:
            ver = f"={pins[pkg]}" if pkg in pins else "*"
            lines.append(f'{pkg} = {{ version = "{ver}", default-features = false }}')
        open(os.path.join(scratch, "Cargo.toml"), "w").write("\n".join(lines) + "\n")
        print(f"Fetching {len(need)} missing registry crate(s) via cargo fetch: {', '.join(need)}", flush=True)
        rc, _, err, _ = run([tool_path("cargo"), "fetch"], 300, cargo_env(os.path.join(scratch, "target"), False), scratch)
        if rc != 0:
            print(f"  warning: cargo fetch failed (rc={rc}): {first_error(err)}", flush=True)
        # Ensure downloaded `.crate` tarballs are unpacked into `registry/src/` via `cargo metadata`!
        run([tool_path("cargo"), "metadata", "--format-version", "1"], 120, cargo_env(os.path.join(scratch, "target"), False), scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return registry_index()


def adhoc_spec(name, reg):
    """Synthesize a direct-mode suite spec for a cached registry crate not yet in SUITES."""
    _, _, _, data = reg[name][-1]
    feats = []
    for f in data.get("features", {}).get("default", []):
        if "/" not in f and ":" not in f and f not in feats:
            feats.append(f)
    deps = []
    for dkey, dval in data.get("dependencies", {}).items():
        if isinstance(dval, dict) and dval.get("optional"):
            if dkey not in feats and f"dep:{dkey}" not in feats:
                continue
        dpkg = dval.get("package", dkey) if isinstance(dval, dict) else dkey
        if dpkg in ("core", "alloc", "std") or dpkg not in reg:
            continue
        dfeats = list(dval.get("features", [])) if isinstance(dval, dict) else []
        if not (isinstance(dval, dict) and dval.get("default-features") is False):
            _, _, _, ddata = reg[dpkg][-1]
            for f in ddata.get("features", {}).get("default", []):
                if "/" not in f and ":" not in f and f not in dfeats:
                    dfeats.append(f)
        deps.append((dkey.replace("-", "_"), dpkg, dfeats, []))
    return {"name": name, "mode": "direct", "features": feats, "deps": deps}


def main():
    raw_args = sys.argv[1:]
    args = []
    compare, keep, out_dir, list_only, verbose = False, False, None, False, False
    online = os.environ.get("CONCORDE_CI_ONLINE") == "1"
    i = 0
    while i < len(raw_args):
        a = raw_args[i]
        i += 1
        if a == "--compare":
            compare = True
        elif a == "--online":
            online = True
        elif a == "--keep":
            keep = True
        elif a == "--out":
            out_dir = raw_args[i]
            i += 1
        elif a == "--list":
            list_only = True
        elif a == "--verbose":
            verbose = True
        elif a.startswith("--"):
            sys.exit(__doc__)
        else:
            args.append(a)

    reg = registry_index()
    selected = SUITES
    if args:
        selected = []
        seen = set()
        for a in args:
            exact = [s for s in SUITES if s["name"] == a]
            if exact:
                matches = exact
            elif a in reg:
                matches = [adhoc_spec(a, reg)]
            else:
                matches = [s for s in SUITES if a in s["name"]]
            for s in matches:
                if s["name"] not in seen:
                    seen.add(s["name"])
                    selected.append(s)
    if online:
        reg = fetch_missing_crates(selected, reg)
    if list_only:
        for s in selected:
            ver = reg[s["name"]][-1][1] if s["name"] in reg else "MISSING"
            print(f"{s['name']:22s} {ver:10s} mode={s['mode']}")
        return

    if os.path.exists(TRIP):
        sys.exit(f"GPU tripwire exists before run: {TRIP}")

    root_tmp = os.path.abspath(out_dir or "/tmp/concorde_crate_tests")
    os.makedirs(root_tmp, exist_ok=True)

    passed_crates = 0
    total_tests = 0
    total_ignored = 0
    fails = []

    print(f"Running {len(selected)} upstream crate test suites with {CONCORDE}...", flush=True)
    for spec in selected:
        name = spec["name"]
        work_c = os.path.join(root_tmp, f"{name}_concorde")
        shutil.rmtree(work_c, ignore_errors=True)
        os.makedirs(work_c, exist_ok=True)
        ok, n_pass, n_fail, n_ign, dt_ms, info = run_suite(spec, reg, work_c, True, verbose=verbose, online=online)
        if not keep:
            shutil.rmtree(work_c, ignore_errors=True)

        if not ok:
            print(f"  FAIL {name:22s} [{spec['mode']:6s}] ({dt_ms:6.0f} ms) {info}", flush=True)
            fails.append((name, info))
            continue

        note = ""
        if compare:
            work_r = os.path.join(root_tmp, f"{name}_rustc")
            shutil.rmtree(work_r, ignore_errors=True)
            os.makedirs(work_r, exist_ok=True)
            rok, r_pass, r_fail, r_ign, r_ms, rinfo = run_suite(spec, reg, work_r, False, online=online)
            if not keep:
                shutil.rmtree(work_r, ignore_errors=True)
            if not rok or r_pass != n_pass:
                why = f"rustc mismatch: concorde={n_pass} passed vs rustc=({rok}, {r_pass} passed, {rinfo})"
                print(f"  FAIL {name:22s} [{spec['mode']:6s}] {why}", flush=True)
                fails.append((name, why))
                continue
            note = f" (rustc={r_pass} in {r_ms:.0f} ms)"

        passed_crates += 1
        total_tests += n_pass
        total_ignored += n_ign
        print(
            f"  PASS {name:22s} {info:8s} [{spec['mode']:6s}] {n_pass:4d} passed, {n_ign:2d} ignored ({dt_ms:6.0f} ms){note}",
            flush=True,
        )

    if not keep and not out_dir:
        shutil.rmtree(root_tmp, ignore_errors=True)

    if os.path.exists(TRIP):
        sys.exit(f"GPU tripwire tripped during run: {TRIP}")

    print(f"\npassed {passed_crates} / {len(selected)} crates ({total_tests} upstream #[test] cases passed, {total_ignored} ignored)")
    for n, why in fails:
        print(f"  FAIL {n:22s} {why}")
    sys.exit(0 if passed_crates == len(selected) else 1)


if __name__ == "__main__":
    main()
