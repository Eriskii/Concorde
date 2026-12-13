#!/usr/bin/env python3
"""Real crates through Cargo: each program of `tests/cargo/<name>/` (a Cargo project with its `Cargo.lock`, using crates
of the local registry cache) is built by `cargo build` with rustc and with Concorde as `$RUSTC`, both programs run, and
their stdout, stderr (thread ids taken out of panic lines) and exit status compared.

usage: cargo_corpus.py [--out DIR] [--runs N] [--results FILE] [--keep] [--set NAME] [name-substring ...]

`--runs N` (default 1) times N clean builds per compiler (interleaved; the target directory removed before each) and one
no-op rebuild after each, and reports medians. Concorde compiles the whole std graph in every build of a program (by
design: docs/AGENTS.md); rustc links its prebuilt std. `--results FILE` writes the table as Markdown. `--set gate`
takes the programs `GATE` lists (gates.sh). Every target directory is removed at the end unless `--keep` (a Concorde
target directory holds manifests and the executables, a rustc one the dependencies' rlibs: tens of MB each).
Builds run offline (`--offline --locked`), with `CARGO_BUILD_JOBS=6`. A build that dies silently (a signal, a
timeout, a failure without an `error` line) is retried up to twice, with a note. Prints `passed N / M` like run_m1.py.
"""
import os, re, shutil, statistics, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CORPUS = os.path.join(ROOT, "crates", "concorde-driver", "tests", "cargo")
CONCORDE = os.path.join(ROOT, "target", "release", "concorde")

# The programs gates.sh builds (`--set gate`): small, and between them libraries named like std-graph crates (`memchr`,
# `hashbrown`: the crate disambiguator), macros across crates, `#[cfg]` on call arguments (ryu), `expr` fragments
# without separators (hex), and a build script with generated code, cfgs and env; (agent "corpus") a 2015 build
# script dependency with a `let` struct pattern (memoffset), a static's length naming a const of its fn (crossbeam),
# arrays without an expectation (either), an 8064-element static (unicode-ident), `Lazy<T, F>`'s deref obligation
# (once_cell), and a `Log` impl (log); and (agent "pm2") a proc-macro crate (its manifest under rustc's dylib name, the
# program's build with its macro host); and (agent "corpus2") syn-based derives in macro hosts (thiserror, serde_derive
# with serde and serde_json), clap's builder, num-bigint and tinyvec; and (agent "corpus3") nom's 44-parameter tuple impls,
# rayon's thread pool, rand_chacha (zerocopy's opaque `&impl ByteSlice`), blake3 (an impl header's const length),
# petgraph with ordered-float (derive defaults with bindings, `self.0.$method`), smallvec's unions with arrayvec, and
# env_logger; and (agent "corpus4") futures (`select!`'s projection on an open alias, `Pin<Box<[T]>>`, `join!` through
# the crate's own `use`s), http with httparse (2018 `pat` fragments, nested statement macros) and flate2 with
# miniz_oxide (`::core::..` in a signature beside an `inflate::core` module).
GATE = ["b01_build_script", "b04_memoffset", "b07_crossbeam_utils", "c01_itoa", "c02_ryu", "c03_memchr", "c05_bitflags",
        "c06_either", "c10_hashbrown", "c12_hex_base64", "c15_unicode", "c16_once_cell_lazy_static", "c26_log",
        "p01_proc_macro", "p01_thiserror", "p02_serde_derive", "c30_serde_json", "c33_clap", "c31_num_bigint",
        "c18_tinyvec", "c25_nom", "c37_rayon", "c43_rand_chacha", "c45_blake3", "c55_petgraph_ordered_float",
        "c53_smallvec_arrayvec", "c48_env_logger", "c40_futures", "c56_http_httparse", "c57_flate2_miniz",
        # (Guards of agent mc1's memory-corrupting miscompiles: a moved receiver part dropped again, a tuple stored
        # short of its expected type's size.)
        "c21_aho_corasick", "c38_crossbeam_channel"]


def cargo_path():
    if shutil.which("cargo"):
        return "cargo"
    out = subprocess.run(["rustup", "which", "cargo"], capture_output=True, text=True, close_fds=False).stdout.strip()
    return out or "cargo"


CARGO = cargo_path()


def run(cmd, env=None, cwd=None, timeout=600):
    # `close_fds=False`: posix_spawn (see run_m1.py).
    t = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout, close_fds=False, env=env, cwd=cwd)
        return p.returncode, p.stdout, p.stderr, time.time() - t
    except subprocess.TimeoutExpired:
        return "timeout", b"", b"", time.time() - t


def norm_err(b):
    return re.sub(r"(thread '[^']*') \(\d+\)", r"\1", b.decode(errors="replace"))


def build(prog, target, concorde):
    env = dict(os.environ, CARGO_TARGET_DIR=target, CARGO_BUILD_JOBS="6", CARGO_TERM_COLOR="never")
    env.pop("RUSTC_BOOTSTRAP", None)
    env["PATH"] = os.path.dirname(shutil.which(CARGO) or CARGO) + ":" + env.get("PATH", "")
    if concorde:
        env["RUSTC"] = CONCORDE
    else:
        env.pop("RUSTC", None)
    return run([CARGO, "build", "--offline", "--locked"], env=env, cwd=os.path.join(CORPUS, prog))


def first_error(err):
    lines = [l for l in err.decode(errors="replace").splitlines() if l.strip()]
    pick = [l for l in lines if "error" in l.lower()]
    return (pick[0] if pick else (lines[-1] if lines else "?"))[:200]


def main():
    args = sys.argv[1:]
    out, runs, results, keep, pset = None, 1, None, False, None
    while args and args[0].startswith("--"):
        a = args.pop(0)
        if a == "--out":
            out = args.pop(0)
        elif a == "--runs":
            runs = int(args.pop(0))
        elif a == "--results":
            results = args.pop(0)
        elif a == "--keep":
            keep = True
        elif a == "--set":
            pset = args.pop(0)
        else:
            sys.exit(__doc__)
    out = os.path.abspath(out or tempfile.mkdtemp(prefix="concorde_cargo_"))
    os.makedirs(out, exist_ok=True)
    progs = sorted(d for d in os.listdir(CORPUS) if os.path.exists(os.path.join(CORPUS, d, "Cargo.toml")))
    if pset == "gate":
        progs = [p for p in progs if p in GATE]
    if args:
        progs = [p for p in progs if any(a in p for a in args)]
    passed, rows, fails = 0, [], []
    for p in progs:
        rt, ct = os.path.join(out, p, "rustc"), os.path.join(out, p, "concorde")
        times = {"rustc": [], "concorde": [], "rustc0": [], "concorde0": []}
        ok_build = True
        for i in range(runs):
            for name, target, conc in (("rustc", rt, False), ("concorde", ct, True)):
                # A build that dies silently (a signal, a timeout, or a failure with no `error` line: the launch crash
                # of run_m1.py's `run`, or a wait on a lock another agent holds) is retried, and said so, so a real
                # failure is never hidden.
                for attempt in range(3):
                    shutil.rmtree(target, ignore_errors=True)
                    rc, _, err, dt = build(p, target, conc)
                    silent = rc == "timeout" or (rc != 0 and not any("error" in l.lower() for l in err.decode(errors="replace").splitlines()))
                    if not silent or attempt == 2:
                        break
                    print("  note: %s: the %s build died silently (%s); retrying" % (p, name, rc), flush=True)
                if rc != 0:
                    why = ("rustc build" if not conc else "BUILD") + " failed: " + first_error(err)
                    fails.append((p, why))
                    if conc:
                        log = os.path.join(out, p + ".concorde.log")
                        open(log, "wb").write(err)
                    ok_build = False
                    break
                times[name].append(dt)
                # A no-op rebuild: nothing to do for Cargo.
                rc0, _, _, dt0 = build(p, target, conc)
                times[name + "0"].append(dt0 if rc0 == 0 else float("nan"))
            if not ok_build:
                break
        if not ok_build:
            continue
        exe = lambda t: os.path.join(t, "debug", p)
        rrc, rout, rerr, _ = run([exe(rt)], timeout=60)
        mrc, mout, merr, _ = run([exe(ct)], timeout=60)
        med = {k: statistics.median(v) * 1e3 if v else float("nan") for k, v in times.items()}
        if (rrc, rout, norm_err(rerr)) == (mrc, mout, norm_err(merr)):
            passed += 1
            rows.append((p, med))
        else:
            if mrc != rrc:
                why = "exit %s vs %s" % (mrc, rrc)
            elif mout != rout:
                a, b = mout.decode(errors="replace").splitlines(), rout.decode(errors="replace").splitlines()
                k = next((i for i in range(max(len(a), len(b))) if (a[i:i + 1] or ["<none>"]) != (b[i:i + 1] or ["<none>"])), 0)
                why = "stdout line %d: got %r want %r" % (k + 1, (a[k:k + 1] or ["<none>"])[0][:80], (b[k:k + 1] or ["<none>"])[0][:80])
            else:
                why = "stderr differs: got %r" % norm_err(merr)[-200:]
            fails.append((p, "RUN: " + why))
        if not keep:
            shutil.rmtree(os.path.join(out, p), ignore_errors=True)
    print("passed %d / %d" % (passed, len(progs)))
    for n, why in fails:
        print("  FAIL %-26s %s" % (n, why))
    if rows:
        print("\nwall ms of `cargo build` (clean; no-op rebuild), median of %d (under load: other agents share the machine)" % runs)
        print("  %-26s %9s %9s | %9s %9s" % ("program", "rustc", "concorde", "rustc 0", "conc 0"))
        for n, m in rows:
            print("  %-26s %9.0f %9.0f | %9.0f %9.0f" % (n, m["rustc"], m["concorde"], m["rustc0"], m["concorde0"]))
    if results:
        with open(results, "w") as f:
            f.write("# Cargo corpus results\n\n")
            f.write("`crates/concorde-driver/tools/cargo_corpus.py --runs %d` on %s: passed %d / %d.\n\n" % (runs, time.strftime("%Y-%m-%d"), passed, len(progs)))
            f.write("Wall ms of `cargo build` (a clean build; a no-op rebuild), medians, measured while other agents shared the machine.\n")
            f.write("Concorde compiles the whole std graph in every program build by design; rustc links its prebuilt std.\n\n")
            f.write("| program | result | rustc clean | concorde clean | rustc no-op | concorde no-op |\n|---|---|---:|---:|---:|---:|\n")
            for n, m in rows:
                f.write("| %s | same output | %.0f | %.0f | %.0f | %.0f |\n" % (n, m["rustc"], m["concorde"], m["rustc0"], m["concorde0"]))
            for n, why in fails:
                f.write("| %s | %s | | | | |\n" % (n, why.replace("|", "\\|")))
    sys.exit(0 if passed == len(progs) else 1)


main()
