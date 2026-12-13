#!/usr/bin/env python3
"""Real Cargo projects for the floor analysis (docs/FLOOR.md): where a program's build goes beyond the std graph's fixed
cost, the edit loop (a one-line edit, then `cargo build`) against rustc's incremental debug rebuild, and release builds
(`cargo build --release`: compile time and the produced program's run time) against rustc's.

usage: floor_cargo.py OUT [--runs N] [--edits N] [--exec N] [--hello FILE] [name ...]
       floor_cargo.py OUT --interleave N [--trace] [name ...]

For each corpus program (`tests/cargo/<name>/`, copied to OUT so the edits never touch the repository):

1. `cargo build -v` with Concorde as `$RUSTC` (the libraries write manifests; the program's invocation compiles
   everything), then that last invocation (taken from Cargo's `Running` line, environment included) run again `--runs`
   times by itself with `--timings`: the stages, the bodies and the output, and the GPU lock's wait (`ctx`) to take out.
2. The edit loop: `cargo build` (dev profile, rustc's incremental cache on as Cargo's default) once per compiler, then
   `--edits` times: replace one line at the end of `src/main.rs` (`fn floor_edit() -> u64 { K }`, K new each time) and
   time `cargo build` with each compiler, interleaved. Concorde's builds are traced (`CONCORDE_TRACE`) so that the GPU
   lock's wait can be taken out.
3. `cargo build --release` clean with each compiler (timed), then each executable run `--exec` times (median wall).

The std hello's `--timings` (`--hello`, default examples/hello_m3.rs) gives the fixed cost to subtract. Writes
OUT/floor_cargo.json and prints a table. Builds run offline, `CARGO_BUILD_JOBS=6`, launched with posix_spawn.

`--interleave N` only does step 1, for every program at once: each is prepared (`cargo build -v`), then the std hello
and every program's own invocation run in turn, N rounds, so that the differences against the std hello are taken
under the same load (medians per stage, the GPU lock's wait taken out). `--trace` also writes one `CONCORDE_TRACE`
per program (OUT/<name>.trace.tsv).
"""
import json, os, re, shutil, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CORPUS = os.path.join(ROOT, "crates", "concorde-driver", "tests", "cargo")
CONCORDE = os.path.join(ROOT, "target", "release", "concorde")
PROGS = ["c36_syn", "c42_toml", "p02_serde_derive", "c41_indexmap_serde", "p03_bytemuck", "p04_zerocopy", "c37_rayon"]


def cargo_path():
    if shutil.which("cargo"):
        return shutil.which("cargo")
    return subprocess.run(["rustup", "which", "cargo"], capture_output=True, text=True, close_fds=False).stdout.strip()


CARGO = cargo_path()


def run(cmd, env=None, cwd=None, timeout=900, shell=False):
    t = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, timeout=timeout, close_fds=False, env=env, cwd=cwd, shell=shell)
    return p.returncode, p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace"), (time.perf_counter() - t) * 1e3


def cargo_env(target, concorde, trace=None):
    env = dict(os.environ, CARGO_TARGET_DIR=target, CARGO_BUILD_JOBS="6", CARGO_TERM_COLOR="never")
    env.pop("RUSTC_BOOTSTRAP", None)
    env.pop("CONCORDE_TRACE", None)
    env["PATH"] = os.path.dirname(CARGO) + ":" + env.get("PATH", "")
    if concorde:
        env["RUSTC"] = CONCORDE
        if trace:
            env["CONCORDE_TRACE"] = trace
    else:
        env.pop("RUSTC", None)
    return env


def timings(text):
    """The `--timings` scoreboard: stage ms, the front's parts, counts."""
    st = {}
    for line in text.splitlines():
        m = re.match(r"^concorde build .*: total ([\d.]+) ms", line)
        if m:
            st["total"] = float(m.group(1))
        m = re.match(r"^  front: (load .*)$", line)
        if m:
            for part in m.group(1).split("|"):
                mm = re.match(r"^\s*([a-z -]+?) ([\d.]+)", part)
                if mm:
                    st["f." + mm.group(1).strip()] = float(mm.group(2))
        m = re.match(r"^  (front|tables|type check|lower|codegen \+ link \+ sign)\b.*?([\d.]+) ms$", line)
        if m:
            st.setdefault(m.group(1), float(m.group(2)))
        m = re.match(r"^\s+total\s+(\d+)\s+\(fns (\d+)", line)
        if m:
            st["bodies"] = int(m.group(1))
        m = re.match(r"^  output: (\d+) functions, (\d+) ops, (\d+) blocks.*executable (\d+) bytes", line)
        if m:
            st["functions"], st["ops"], st["blocks"], st["exe"] = map(int, m.groups())
        m = re.match(r"^  crates: (.*) \(\d+ threads\)", line)
        if m:
            st["crates"] = len(m.group(1).split(", "))
    st["total-ctx"] = st.get("total", 0) - st.get("f.ctx", 0)
    return st


def lock_wait(trace):
    """ms the traced process waited for another process's GPU lock (0 without a trace)."""
    w = 0.0
    try:
        for line in open(trace):
            f = line.split("\t")
            if len(f) > 5 and f[0] == "span" and f[3].startswith("gpu: waiting for the GPU lock"):
                w += (int(f[5]) - int(f[4])) / 1e3
        os.unlink(trace)
    except OSError:
        pass
    return w


def med(v):
    v = [x for x in v if x == x]
    return statistics.median(v) if v else float("nan")


def source_bytes(target, prog):
    """Bytes and lines of every non-std source the program's crates read (from the dep-info files Concorde wrote)."""
    files = set()
    for d in (os.path.join(target, "debug", "deps"),):
        if not os.path.isdir(d):
            continue
        for n in os.listdir(d):
            if not n.endswith(".d"):
                continue
            for line in open(os.path.join(d, n), errors="replace"):
                if line.startswith("#") or ":" not in line:
                    continue
                head, _, rest = line.partition(": ")
                for f in [head] + rest.split():
                    if f.endswith(".rs") and os.path.isfile(f) and "/rustlib/" not in f:
                        files.add(os.path.abspath(f))
    b = sum(os.path.getsize(f) for f in files)
    lines = sum(open(f, "rb").read().count(b"\n") for f in files)
    return len(files), b, lines


EDIT = "fn floor_edit() -> u64 {"


def edit(main_rs, k):
    s = open(main_rs).read()
    lines = [l for l in s.split("\n") if not l.startswith("#[allow(dead_code)] " + EDIT)]
    while lines and lines[-1] == "":
        lines.pop()
    lines.append("#[allow(dead_code)] %s %d }" % (EDIT, k))
    open(main_rs, "w").write("\n".join(lines) + "\n")


def last_running(stderr, prog):
    """Cargo's `Running` line of the program's own invocation (the binary crate)."""
    cmd = None
    for line in stderr.splitlines():
        m = re.match(r"^\s*Running `(.*)`$", line)
        if m and ("--crate-name %s " % prog) in m.group(1) and "--crate-type bin" in m.group(1):
            cmd = m.group(1)
    return cmd


def program(out, prog, runs, edits, nexec, trip):
    w = os.path.join(out, prog)
    shutil.rmtree(w, ignore_errors=True)
    shutil.copytree(os.path.join(CORPUS, prog), os.path.join(w, "src_pkg"), ignore=shutil.ignore_patterns("target"))
    pkg = os.path.join(w, "src_pkg")
    main_rs = os.path.join(pkg, "src", "main.rs")
    edit(main_rs, 0)
    ct, rt = os.path.join(w, "concorde"), os.path.join(w, "rustc")
    ctr, rtr = os.path.join(w, "concorde-rel"), os.path.join(w, "rustc-rel")
    res = {"prog": prog}
    # 1. Concorde's clean build, verbose, then its program invocation again with --timings.
    tr = os.path.join(w, "trace.tsv")
    rc, so, se, ms = run([CARGO, "build", "-v", "--offline", "--locked"], env=cargo_env(ct, True, tr), cwd=pkg)
    if rc != 0:
        res["error"] = "concorde build failed: " + (se.strip().splitlines() or ["?"])[-1][:200]
        return res
    res["concorde_clean"] = ms
    res["concorde_clean_lock"] = lock_wait(tr)
    res["files"], res["src_bytes"], res["src_lines"] = source_bytes(ct, prog)
    cmd = last_running(se, prog)
    sts = []
    if cmd:
        for _ in range(runs):
            if os.path.exists(trip):
                sys.exit("TRIPWIRE SET: stopping")
            rc, so2, se2, ms2 = run(cmd + " --timings", cwd=pkg, shell=True)
            st = timings(so2 + se2)
            st["wall"] = ms2
            sts.append(st)
    res["stages"] = {k: med([s[k] for s in sts if k in s]) for k in (sts[0] if sts else {})}
    # 2. The edit loop (dev profile; rustc's incremental cache is Cargo's default for the package).
    rc, so, se, ms = run([CARGO, "build", "--offline", "--locked"], env=cargo_env(rt, False), cwd=pkg)
    if rc != 0:
        res["error"] = "rustc build failed: " + (se.strip().splitlines() or ["?"])[-1][:200]
        return res
    res["rustc_clean"] = ms
    er, ec, el = [], [], []
    for k in range(1, edits + 1):
        if os.path.exists(trip):
            sys.exit("TRIPWIRE SET: stopping")
        edit(main_rs, k)
        rc, _, se, ms = run([CARGO, "build", "--offline", "--locked"], env=cargo_env(rt, False), cwd=pkg)
        er.append(ms if rc == 0 else float("nan"))
        rc, _, se, ms = run([CARGO, "build", "--offline", "--locked"], env=cargo_env(ct, True, tr), cwd=pkg)
        lw = lock_wait(tr)
        ec.append(ms if rc == 0 else float("nan"))
        el.append(lw)
    res["edit_rustc"] = er
    res["edit_concorde"] = ec
    res["edit_concorde_lock"] = el
    # 3. Release builds and the programs' run time.
    rc, _, se, ms = run([CARGO, "build", "--release", "--offline", "--locked"], env=cargo_env(rtr, False), cwd=pkg)
    res["rustc_release"] = ms if rc == 0 else float("nan")
    rc2, _, se2, ms2 = run([CARGO, "build", "--release", "--offline", "--locked"], env=cargo_env(ctr, True, tr), cwd=pkg)
    res["concorde_release"] = ms2 if rc2 == 0 else float("nan")
    res["concorde_release_lock"] = lock_wait(tr)
    for name, t, prof in (("rustc", rt, "debug"), ("concorde", ct, "debug"), ("rustc", rtr, "release"), ("concorde", ctr, "release")):
        exe = os.path.join(t, prof, prog)
        v = []
        outs = set()
        for _ in range(nexec):
            if not os.path.exists(exe):
                break
            rc, so, _, ms = run([exe], cwd=pkg, timeout=120)
            v.append(ms)
            outs.add((rc, so))
        res["run_%s_%s" % (name, prof)] = med(v)
        res["out_%s_%s" % (name, prof)] = len(outs)
    shutil.rmtree(w, ignore_errors=True)
    return res


def prepare(out, prog):
    """Copies the program, builds it with Concorde (manifests for the libraries) and returns (package dir, the
    program's own invocation)."""
    w = os.path.join(out, prog)
    shutil.rmtree(w, ignore_errors=True)
    shutil.copytree(os.path.join(CORPUS, prog), os.path.join(w, "src_pkg"), ignore=shutil.ignore_patterns("target"))
    pkg = os.path.join(w, "src_pkg")
    rc, so, se, ms = run([CARGO, "build", "-v", "--offline", "--locked"], env=cargo_env(os.path.join(w, "concorde"), True), cwd=pkg)
    return pkg, (last_running(se, prog) if rc == 0 else None)


def interleave(out, names, rounds, hello, trace, trip):
    cmds = [("hello", ROOT, "%s build %s -o %s" % (CONCORDE, hello, os.path.join(out, "hello")))]
    for p in names:
        pkg, cmd = prepare(out, p)
        if cmd:
            cmds.append((p, pkg, cmd))
        else:
            print("%s: the Concorde build failed" % p, file=sys.stderr)
    runs = {n: [] for n, _, _ in cmds}
    for i in range(rounds):
        for n, cwd, cmd in (cmds if i % 2 == 0 else list(reversed(cmds))):
            if os.path.exists(trip):
                sys.exit("TRIPWIRE SET: stopping")
            env = dict(os.environ)
            if trace and i == 0:
                env["CONCORDE_TRACE"] = os.path.join(out, n + ".trace.tsv")
            p = subprocess.run(cmd + " --timings", shell=True, cwd=cwd, env=env, capture_output=True, close_fds=False)
            st = timings(p.stdout.decode(errors="replace") + p.stderr.decode(errors="replace"))
            st["load"] = os.getloadavg()[0]
            runs[n].append(st)
            print("%2d %-20s total-ctx %7.1f load %5.1f" % (i, n, st.get("total-ctx", 0), st["load"]), file=sys.stderr, flush=True)
    json.dump(runs, open(os.path.join(out, "interleave.json"), "w"), indent=1)
    keys = ["total-ctx", "f.load", "f.expand", "f.bodies", "f.host", "f.splice", "f.resolve", "f.header paths", "f.collect",
            "tables", "type check", "lower", "codegen + link + sign", "bodies", "functions", "ops"]
    loads = [s["load"] for v in runs.values() for s in v]
    print("medians of %d interleaved runs, load %.1f-%.1f (the GPU lock's wait taken out)" % (rounds, min(loads), max(loads)))
    print("%-20s " % "program" + " ".join("%9s" % k[-9:] for k in keys))
    for n, v in runs.items():
        print("%-20s " % n + " ".join("%9.1f" % med([s.get(k, float("nan")) for s in v]) for k in keys))


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    out = os.path.abspath(args.pop(0))
    runs, edits, nexec = 3, 5, 9
    hello = os.path.join(ROOT, "examples", "hello_m3.rs")
    names = []
    inter, trace = 0, False
    while args:
        a = args.pop(0)
        if a == "--interleave":
            inter = int(args.pop(0))
        elif a == "--trace":
            trace = True
        elif a == "--runs":
            runs = int(args.pop(0))
        elif a == "--edits":
            edits = int(args.pop(0))
        elif a == "--exec":
            nexec = int(args.pop(0))
        elif a == "--hello":
            hello = args.pop(0)
        else:
            names.append(a)
    os.makedirs(out, exist_ok=True)
    trip = os.path.join(os.environ.get("TMPDIR", "/tmp/"), "concorde-gpu.tripped")
    if os.path.exists(trip):
        sys.exit("TRIPWIRE SET: not starting")
    if inter:
        interleave(out, names or PROGS, inter, hello, trace, trip)
        return
    hs = []
    for _ in range(runs):
        rc, so, se, ms = run([CONCORDE, "build", hello, "-o", os.path.join(out, "hello"), "--timings"])
        st = timings(so + se)
        st["wall"] = ms
        hs.append(st)
    hello_st = {k: med([s[k] for s in hs if k in s]) for k in hs[0]}
    results = {"hello": hello_st, "load": os.getloadavg()[0], "programs": []}
    for p in names or PROGS:
        print("%s ..." % p, file=sys.stderr, flush=True)
        r = program(out, p, runs, edits, nexec, trip)
        r["load"] = os.getloadavg()[0]
        results["programs"].append(r)
        json.dump(results, open(os.path.join(out, "floor_cargo.json"), "w"), indent=1)
    h = hello_st
    print("std hello: total-ctx %.1f ms, bodies %s, functions %s, ops %s" % (h["total-ctx"], h.get("bodies"), h.get("functions"), h.get("ops")))
    keys = ["total-ctx", "f.load", "f.expand", "f.bodies", "f.host", "f.splice", "f.resolve", "f.header paths", "f.collect",
            "tables", "type check", "lower", "codegen + link + sign"]
    print("%-20s %7s %8s %8s %7s %7s | %s" % ("program", "files", "src KB", "bodies+", "fns+", "ops+K", " ".join("%8s" % k[-8:] for k in keys)))
    for r in results["programs"]:
        if "error" in r:
            print("%-20s %s" % (r["prog"], r["error"]))
            continue
        s = r["stages"]
        print("%-20s %7d %8.0f %8d %7d %7.0f | %s" % (
            r["prog"], r["files"], r["src_bytes"] / 1e3, s.get("bodies", 0) - h.get("bodies", 0),
            s.get("functions", 0) - h.get("functions", 0), (s.get("ops", 0) - h.get("ops", 0)) / 1e3,
            " ".join("%8.1f" % (s.get(k, float("nan")) - h.get(k, float("nan"))) for k in keys)))
    print("\nedit loop (ms, medians; concorde with the GPU lock's wait taken out), release builds and run times")
    print("%-20s %9s %9s %9s | %9s %9s %9s | %8s %8s %8s %8s" % (
        "program", "rustc", "concorde", "conc-lock", "rustc -O", "conc -O", "c-O-lock", "run r", "run c", "run r-O", "run c-O"))
    for r in results["programs"]:
        if "error" in r:
            continue
        ec = [a - b for a, b in zip(r["edit_concorde"], r["edit_concorde_lock"])]
        print("%-20s %9.0f %9.0f %9.0f | %9.0f %9.0f %9.0f | %8.1f %8.1f %8.1f %8.1f" % (
            r["prog"], med(r["edit_rustc"]), med(r["edit_concorde"]), med(ec), r["rustc_release"], r["concorde_release"],
            r["concorde_release"] - r["concorde_release_lock"], r["run_rustc_debug"], r["run_concorde_debug"],
            r["run_rustc_release"], r["run_concorde_release"]))


if __name__ == "__main__":
    main()
