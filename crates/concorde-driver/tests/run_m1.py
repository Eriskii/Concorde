#!/usr/bin/env python3
"""Differential runner for the milestone programs: rustc 1.99.1 against `concorde build`, stdout + exit status.

usage: run_m1.py [--set m1|m2|m3|m4|m5|m6|m7|m8|m9|m10|m11|m12] [--out DIR] [name-substring ...]
(`CONCORDE_BIN=path` runs another concorde than `target/release/concorde`; `CONCORDE_TEST_OPT=O3` builds optimized
programs with both compilers, `CONCORDE_TEST_TARGET` Concorde's for another target: `harness.opt_args`.)
`--set` picks the directory of programs (default m1). m1 and m2 are `no_std` programs built by rustc with
`-C panic=abort`; m3 (std) and m4 (std: regression programs of the tests/ui sweep) use rustc's default panic strategy,
whose exit status (101) phase-1 panics reproduce. m5 (std) holds the SIMD programs: core::arch NEON and SVE
intrinsics and core::simd. m6 (std) holds the unwinding programs (destructors during a panic, `catch_unwind`, thread
panics through `join`, `resume_unwind`, aborts); for them stderr is compared too, with thread ids taken out of the
panic lines (`thread 'main' (1234) panicked` names the OS thread) and backtrace frames left out. m7 (std) holds the
drop-order programs (stderr compared as for m6). m8 (std) holds the coroutine and async programs (stderr compared as
for m6). m9 (std) holds programs that print backtraces: they run with `RUST_BACKTRACE=1` and stderr is compared with the
frames' names (thread ids taken out, as for m6), but not their `at file:line` lines (std's line tables come from
DWARF, which our executables do not have). m12 (std) holds programs using proc macros (`//@ proc-macro: f.rs` in a
program or in a library's header, as tests/ui writes it, or `name=f.rs` to link it under another name: rustc builds a
dylib with `--crate-type proc-macro`, concorde its manifest, and the program's build compiles the macro host; an
auxiliary file in a subdirectory, `v1/f.rs`, is built into that subdirectory, so two crates may share a name). m10 (std) holds programs of several crates: a program names its library
crates as tests/ui does, `//@ aux-build: f.rs` (found by `extern crate f;` in the `-L` directory) and `//@ aux-crate:
name=f.rs` (`--extern name=..`), files of `m10/auxiliary/` with headers of their own (`//@ edition`, default 2015 as
compiletest's; `//@ compile-flags`; `//@ aux-build`; `//@ rustc-env: K=V`, the environment it is built in, which a
program may name too). rustc builds each as an rlib (`--crate-type lib`), concorde as
its library manifest (`concorde build f.rs --crate-type lib`, which compiles nothing; the program's build compiles every
crate from source); stderr is compared as for m6. m11 (std) holds test programs: both compilers build them with `--test` (the
libtest harness) and they run with `--test-threads=1` and their `//@ run-flags: ..`; stdout is compared with libtest's
`finished in` time and the thread ids of captured panic messages taken out. A program names its edition with
`//@ edition: N` (default 2021), or
several with `//@ editions: N M ..`: it is then built and compared once per edition, each counted as `name@N`;
`//@ compile-flags: ..` are given to both compilers (`-C panic=abort`). `//@ linux-lib: libz.so.1` is a library the
program links that Concorde needs a copy of to build it for Linux.
Each concorde build is a fresh process; its `--timings` breakdown is parsed and summarized at the end. Both compilers
run in this directory and get the program by its relative path (`m4/x.rs`), as tests/ui is built: `file!` and panic
locations show the path as given.
`--out` defaults to a new directory per run: runs sharing one delete and rebuild each other's binaries while they
execute. A reference that times out fails the program instead of comparing two timeouts.
"""
import os, re, shlex, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from harness import CONCORDE, TESTS as HERE, died_at_launch, first_diff, launch_noise, norm_err, opt_args, run, run_built

OPT, REF_OPT = opt_args()

def norm_test(b):
    """libtest's stdout (m11) without the run time (`finished in 0.00s`) and the thread ids of the panic messages it
    captured."""
    s = re.sub(rb"finished in \d+\.\d+s", b"finished in $TIME", b)
    return re.sub(rb"(thread '[^']*') \(\d+\)", rb"\1", s)

# Seconds a build may take. Many at a time wait for each other: only one uses the GPU.
BUILD_TIME = 400
AUX_DIR = "auxiliary"

def aux_headers(path):
    """(edition, compile-flags, aux-builds, rustc-env) of a library crate's own header (compiletest's defaults)."""
    text = open(path).read()
    m = re.search(r"^//@ edition: (\d+)", text, re.M)
    flags = []
    for f in re.findall(r"^//@ compile-flags: (.*)$", text, re.M):
        flags += shlex.split(f)
    return (m.group(1) if m else "2015"), flags, re.findall(r"^//@ aux-build: (\S+)", text, re.M), rustc_env(text)

def rustc_env(text):
    """`//@ rustc-env: K=V`: the environment the crate is compiled in (what its `env!` reads)."""
    return dict(x.split("=", 1) for x in re.findall(r"^//@ rustc-env: (\S+=.*)$", text, re.M))

def crate_name(path):
    m = re.search(r'#!\[crate_name\s*=\s*"([^"]+)"\]', open(path).read())
    return m.group(1) if m else os.path.splitext(os.path.basename(path))[0].replace("-", "_")

def build_aux(pset, src, out_dir, concorde):
    """The library crates of `src` (its `aux-build`s, `aux-crate`s and `proc-macro`s, and theirs), each built once into
    `out_dir` by rustc (an rlib; a proc-macro crate as rustc's dylib) or concorde (its manifest; `--crate-type
    proc-macro` for a proc-macro crate); returns the program's extra arguments, or an error string. A crate's own
    proc macros are named by `--extern` (as compiletest does)."""
    text = open(os.path.join(HERE, src)).read()
    builds = re.findall(r"^//@ aux-build: (\S+)", text, re.M)
    crates = [tuple(x.split("=", 1)) for x in re.findall(r"^//@ aux-crate: (\S+)", text, re.M)]
    procs = re.findall(r"^//@ proc-macro: (\S+)", text, re.M)
    if not builds and not crates and not procs:
        return []
    os.makedirs(out_dir, exist_ok=True)
    done = {}

    def artifact(f, proc):
        name = crate_name(os.path.join(HERE, pset, AUX_DIR, f))
        ext = "dylib" if proc and not concorde else "rlib"
        # A file in a subdirectory of `auxiliary` goes to that subdirectory (two crates of one name: two versions).
        return os.path.join(out_dir, os.path.dirname(f), "lib%s.%s" % (name, ext))

    def pm_extern(pm):
        """`--extern` of a `proc-macro: [name=]file` line: the name given, else the file's stem."""
        name, _, f = pm.rpartition("=")
        return ["--extern", "%s=%s" % (name or os.path.basename(f)[:-3].replace("-", "_"), artifact(f, True))]

    def build(f, proc):
        if f in done:
            return done[f]
        done[f] = None
        rel = os.path.join(pset, AUX_DIR, f)
        edition, flags, nested, cenv = aux_headers(os.path.join(HERE, rel))
        own = re.findall(r"^//@ proc-macro: (\S+)", open(os.path.join(HERE, rel)).read(), re.M)
        for n in nested:
            e = build(n, False)
            if e:
                return e
        externs = []
        for pm in own:
            e = build(pm.rpartition("=")[2], True)
            if e:
                return e
            externs += pm_extern(pm)
        ty = "proc-macro" if proc else "lib"
        dst = os.path.join(out_dir, os.path.dirname(f))
        os.makedirs(dst, exist_ok=True)
        if concorde:
            cmd = [CONCORDE, "build", rel, "--crate-type", ty, "--edition", edition, "--out-dir", dst, "-L", out_dir]
            env = dict(os.environ, CONCORDE_BOOT="0", RUSTC_BOOTSTRAP="1", **cenv)
        else:
            cmd = ["rustc", "--crate-type", ty, "--edition", edition, rel, "--out-dir", dst, "-L", out_dir]
            cmd += ["--extern", "proc_macro"] if proc else []
            env = dict(os.environ, RUSTC_BOOTSTRAP="1", **cenv)
        # A build killed by a signal with nothing on stderr (or only the OS's launch noise) died at launch (see `run`):
        # retried.
        for _ in range(3):
            rc, _, err, _ = run(cmd + externs + flags, BUILD_TIME, env, cwd=HERE)
            if not (isinstance(rc, int) and rc < 0 and launch_noise(err)):
                break
        if rc != 0:
            done[f] = "aux %s failed (%s): %s" % (f, rc, err.decode(errors="replace")[-300:])
        return done[f]

    for f in builds + [f for _, f in crates]:
        e = build(f, False)
        if e:
            return e
    for f in procs:
        e = build(f.rpartition("=")[2], True)
        if e:
            return e
    args = ["-L", out_dir]
    for name, f in crates:
        args += ["--extern", "%s=%s" % (name, artifact(f, False))]
    for f in procs:
        args += pm_extern(f)
    return args

def linux_libs(text, out):
    """`//@ linux-lib: libz.so.1`: a library of the Linux machine the programs run on, copied here for Concorde to link
    with. Returns the arguments for it (none for other targets)."""
    names, target = re.findall(r"^//@ linux-lib: (\S+)", text, re.M), os.environ.get("CONCORDE_TEST_TARGET", "")
    if not names or "-linux-gnu" not in target:
        return []
    folder = os.path.join(out, "linux-lib")
    os.makedirs(folder, exist_ok=True)
    for n in names:
        to = os.path.join(folder, n.split(".so")[0] + ".so")
        if not os.path.exists(to):
            rc, _, err, _ = run_built("/bin/cp", ["-L", "/usr/lib/%s-linux-gnu/%s" % (target.split("-")[0], n), to], 60)
            if rc != 0:
                raise SystemExit("cannot copy %s from the test machine: %s" % (n, err.decode(errors="replace")))
    return ["-L", folder]


def main():
    args = sys.argv[1:]
    out = None
    pset = "m1"
    if "--set" in args:
        i = args.index("--set"); pset = args[i + 1]; del args[i:i + 2]
    if "--out" in args:
        i = args.index("--out"); out = args[i + 1]; del args[i:i + 2]
    if out is None:
        out = tempfile.mkdtemp(prefix="concorde_%s_" % pset)
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    progs = sorted(f for f in os.listdir(os.path.join(HERE, pset)) if f.endswith(".rs"))
    if args:
        progs = [p for p in progs if any(a in p for a in args)]
    # (program, edition): a program may name its edition (`//@ edition: 2024`, as tests/ui does) or several
    # (`//@ editions: 2015 2021`, each run counted on its own); both compilers get it.
    runs = []
    for p in progs:
        text = open(os.path.join(HERE, pset, p)).read()
        m = re.search(r"^//@ editions: ([\d ]+)$", text, re.M)
        if m:
            runs += [(p, e, True) for e in m.group(1).split()]
        else:
            m = re.search(r"^//@ edition: (\d+)", text, re.M)
            runs.append((p, m.group(1) if m else "2021", False))
    passed, rows, fails = 0, [], []
    for p, edition, several in runs:
        name = p[:-3] + ("@" + edition if several else "")
        src = os.path.join(pset, p)
        ref, mine = os.path.join(out, name + ".rustc"), os.path.join(out, name + ".concorde")
        std_sets = ("m3", "m4", "m5", "m6", "m7", "m8", "m9", "m10", "m11", "m12")
        flags = [] if pset in std_sets else ["-C", "panic=abort", "-C", "link-arg=-lSystem"]
        # `//@ compile-flags: -C panic=abort`: flags both compilers get.
        m = re.search(r"^//@ compile-flags: (.*)$", open(os.path.join(HERE, src)).read(), re.M)
        extra = shlex.split(m.group(1)) if m else []
        # m11: test programs, built with `--test` and run single-threaded with their `//@ run-flags`.
        run_args = []
        if pset == "m11":
            extra = ["--test"] + extra
            m = re.search(r"^//@ run-flags: (.*)$", open(os.path.join(HERE, src)).read(), re.M)
            run_args = ["--test-threads=1"] + (m.group(1).split() if m else [])
        # `//@ rustc-env: K=V`: both compilers build the program in that environment.
        penv_build = rustc_env(open(os.path.join(HERE, src)).read())
        # m12: what the proc macros of `p10_env` read from the build's environment.
        if pset == "m12":
            penv_build = dict(penv_build or {}, M12_SET="from-the-build")
        # m10: the library crates, built by each compiler into a directory of its own.
        raux = build_aux(pset, src, os.path.join(out, name + ".raux"), False)
        if isinstance(raux, str):
            fails.append((name, "rustc: " + raux)); continue
        caux = build_aux(pset, src, os.path.join(out, name + ".caux"), True)
        if isinstance(caux, str):
            fails.append((name, "BUILD: " + caux)); continue
        caux = caux + linux_libs(open(os.path.join(HERE, src)).read(), out)
        # `RUSTC_BOOTSTRAP=1`: regression programs may use `#![feature]`s (intrinsics), as the tests/ui cases do.
        # A reference build that dies with nothing on stderr is a launch crash (see `run`), not a rustc error: retry. One
        # killed by a signal too, whatever it printed before: the injector also hits later, in the middle of its warnings.
        for _ in range(3):
            rc, _, err, _ = run(["rustc", "--edition", edition] + REF_OPT + flags + extra + raux + [src, "-o", ref], BUILD_TIME,
                                dict(os.environ, RUSTC_BOOTSTRAP="1", **penv_build), cwd=HERE)
            if rc == 0 or err.strip() and not (isinstance(rc, int) and rc < 0):
                break
        if rc != 0:
            fails.append((name, "rustc failed (%s): " % rc + err.decode()[-300:])); continue
        # m9: backtraces printed (`RUST_BACKTRACE=1`); m11: libtest's unstable options allowed (`RUSTC_BOOTSTRAP=1`).
        penv = dict(os.environ, RUST_BACKTRACE="1") if pset == "m9" else None
        if pset == "m11":
            penv = dict(os.environ, RUSTC_BOOTSTRAP="1")
        rrc, rout, rerr, _ = run([ref] + run_args, 20, env=penv)
        if rrc == "timeout":
            # A reference that never ends (a panic into a `loop {}` handler) tests nothing.
            fails.append((name, "rustc's build timed out")); continue
        if os.path.exists(mine): os.remove(mine)
        # A build that fails with nothing on stderr died at launch (the external injector, see `run`; once four builds in a
        # row exited 1 silently under load, an OS launch error): Concorde's own failures print an error and its crashes a
        # report. Retried, and said so, so a real failure is never hidden.
        for attempt in range(3):
            crc, _, cerr, wall = run([CONCORDE, "build", src, "-o", mine, "--timings", "--edition", edition] + OPT + extra + caux,
                                     BUILD_TIME, dict(os.environ, RUSTC_BOOTSTRAP="1", **penv_build), cwd=HERE)
            cerr = cerr.decode(errors="replace")
            if not died_at_launch(crc, cerr):
                break
            print("  note: %s: concorde died at launch (%s, no output); retrying"
                  % (name, "signal %d" % -crc if crc < 0 else "exit %d" % crc))
        if crc == "timeout":
            fails.append((name, f"BUILD: timed out after {BUILD_TIME} s (waiting for the GPU counts)")); continue
        if crc != 0 or not os.path.exists(mine):
            first = [l for l in cerr.splitlines() if "error" in l]
            how = "signal %d" % -crc if crc < 0 else "exit %d" % crc
            fails.append((name, "BUILD (%s): %s" % (how, first[0] if first else cerr[-300:]))); continue
        mrc, mout, merr, _ = run_built(mine, run_args, 20, env=penv)
        if pset == "m11":
            rout, mout = norm_test(rout), norm_test(mout)
        stages = {}
        for l in cerr.splitlines():
            m = re.match(r"\s{2}(\S.+?)\s+([\d.]+) ms$", l)  # top-level stages only (sub-stages are indented more)
            if m: stages[m.group(1).strip()] = float(m.group(2))
        tot = re.search(r"total ([\d.]+) ms", cerr)
        same_err = pset not in ("m6", "m7", "m8", "m9", "m10") or norm_err(merr) == norm_err(rerr)
        ok = (mrc == rrc and mout == rout and same_err)
        if ok:
            passed += 1; rows.append((name, wall, stages, float(tot.group(1)) if tot else 0))
        else:
            why = "exit %s vs %s" % (mrc, rrc) if mrc != rrc else "stdout differs" if mout != rout else "stderr differs"
            if mout != rout:
                line = first_diff(mout, rout)
            else:
                line = None if same_err else first_diff(norm_err(merr), norm_err(rerr))
            if line:
                why += " | " + line
            fails.append((name, "RUN: " + why))
    print("passed %d / %d" % (passed, len(runs)))
    for n, why in fails: print("  FAIL %-22s %s" % (n, why))
    if rows:
        print("\nper-program wall time of a fresh `concorde build` (ms) and stage breakdown:")
        # Stage names as `--timings` prints them, matched by prefix (the type check line names its thread count).
        keys = ["front", "tables", "bodies", "type check", "lower", "codegen"]
        def get(st, k):
            return next((v for name, v in st.items() if name.startswith(k)), 0)
        print("  %-22s %7s | %s" % ("program", "wall", " | ".join("%6s" % k.split(" ")[0][:6] for k in keys)))
        for n, w, st, tot in rows:
            print("  %-22s %7.0f | %s" % (n, w, " | ".join("%6.1f" % get(st, k) for k in keys)))
        ws = sorted(r[1] for r in rows)
        print("  median %.0f ms, min %.0f ms, max %.0f ms" % (ws[len(ws) // 2], ws[0], ws[-1]))

if __name__ == "__main__":
    main()
