#!/usr/bin/env python3
"""Determinism stress: many builds of the same programs by the same compiler must be byte-identical.

usage: determinism.py [--runs N] [--jobs P] [--threads 1,2,4,16,0] [--qos default,utility,background] [--load K]
                      [--exec R] [--out DIR] [--keep] [--crash-trace] [--set m4 [--pick N] [--only a,b]] [--launches N]
                      [PROGRAM.rs ...]

Each program is built `--runs` times (default 8), `--jobs` builds at a time (default 4), build i on
`CONCORDE_THREADS=threads[i % len]` (0: the default, unset), every build with `CONCORDE_BODY_HASH=1` so that it prints
the hashes of its stages' outputs (`[hash] front: digest ..`, `parsed`, `expanded`, `type check`, `signature consts`,
`lower`). The executables are compared byte for byte; when two differ, the first stage whose hash differs names where
the builds parted. `--qos` clamps the builds' QoS in turn (`taskpolicy -c`: `utility` and `background` slow the CPU
side down against the GPU's, `background` to the efficiency cores), and `--load K` keeps K busy-looping processes
running meanwhile: other timings of the threads. `--exec R` runs each distinct executable R times and compares stdout and exit status (a program that
behaves differently from one run to the next). `--set m4 [--pick N]` takes the programs of a regression set
(`tests/<set>/*.rs`, every Nth with `--pick`, those whose names hold one of `--only`'s words), built as `run_m1.py` builds them (from `tests/`, by relative path, with
their `//@ edition` and `//@ compile-flags`, m11's with `--test`, and their auxiliary crates' manifests made once by
`run_m1.py`'s `build_aux`). `--crash-trace` builds with
`CONCORDE_CRASH_TRACE=1`, so that a compiler crash, even one before `main`, leaves a report in the kept stderr.
`--launches N` first launches the build path N times, `--jobs` at a time, each ending at `main` (a missing file), and
counts the processes that died of a signal (a race of the boot constructor's threads with dyld showed as 1 in 9,000).

Every build is a fresh `concorde` process, and every one takes the GPU lock for its whole life
(`concorde_gpu::guard`), so builds of one machine run their GPU parts one at a time: `--jobs` overlaps their CPU parts
(and the waits) only. Executables are deleted once hashed, but one per distinct result (in `OUT/<program>/distinct-K/`
with the build's stderr), unless `--keep`. Exit status 1 if any program had more than one distinct result.
"""
import collections, concurrent.futures, hashlib, os, re, shlex, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TESTS = os.path.join(ROOT, "crates", "concorde-driver", "tests")
CONCORDE = os.path.abspath(os.environ.get("CONCORDE_BIN") or os.path.join(ROOT, "target", "release", "concorde"))
TRIP = os.path.join(os.environ.get("TMPDIR", "/tmp/"), "concorde-gpu.tripped")
# `--crash-trace`: builds run with `CONCORDE_CRASH_TRACE=1` (a crash report from before `main` on, frames named).
CRASH_TRACE = False


def run(cmd, timeout, env=None, cwd=None):
    # `close_fds=False`: posix_spawn, not fork + exec (a forked child can be hit by an injected thread at exec).
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout, close_fds=False, env=env, cwd=cwd)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return "timeout", b"", b""


def headers(path):
    """(edition, extra flags, whether it needs auxiliary crates) from a program's `//@ edition`, `//@ compile-flags` and
    `//@ aux-build`, `aux-crate`, `proc-macro`."""
    text = open(path, errors="replace").read()
    aux = bool(re.search(r"^//@ (aux-build|aux-crate|proc-macro):", text, re.M))
    m = re.search(r"^//@ edition: (\d+)", text, re.M)
    edition = m.group(1) if m else "2021"
    flags = []
    for f in re.findall(r"^//@ compile-flags: (.*)$", text, re.M):
        flags += shlex.split(f)
    if os.path.basename(os.path.dirname(path)) == "m11":
        flags = ["--test"] + flags
    return edition, flags, aux


def aux_args(pset, src, out_dir):
    """The library crates of a regression program (`tests/<pset>/auxiliary`), built once by `run_m1.py`'s `build_aux`
    (manifests: they compile nothing; the program's builds compile them): the program's extra arguments, or an error."""
    path = os.path.join(TESTS, "run_m1.py")
    code = open(path).read().rsplit("\nmain()", 1)[0]
    m1 = {"__file__": path, "__name__": "run_m1"}
    exec(compile(code, path, "exec"), m1)
    m1["CONCORDE"] = CONCORDE
    return m1["build_aux"](pset, src, out_dir, True)


def stage_hashes(err):
    """The `[hash] <stage>: ...` lines of a build's stderr, as (label, value) in order; a label met again (a stage of
    the macro host's build and of the program's) is numbered."""
    out, seen = [], collections.Counter()
    for line in err.splitlines():
        m = re.match(r"\[hash\] ([^:]+): (.*)$", line)
        if not m:
            continue
        label, value = m.group(1), m.group(2)
        # The front's digest lines share a label: their first words name them.
        if label == "front":
            words = value.split()
            label = "front " + " ".join(w for w in words[1:3] if not re.match(r"^[\[\d(]", w))
        seen[label] += 1
        if seen[label] > 1:
            label += " #%d" % seen[label]
        out.append((label, value))
    return out


def build(prog, i, threads, qos, out_dir, keep):
    """One build of `prog` ((cwd, src, edition, flags, name)) into `out_dir/<i>/<stem>`, on `threads` threads (0: the
    default) with its QoS clamped to `qos` (`taskpolicy -c`; "default": not clamped)."""
    cwd, src, edition, flags, name = prog
    d = os.path.join(out_dir, str(i))
    os.makedirs(d, exist_ok=True)
    exe = os.path.join(d, os.path.splitext(os.path.basename(src))[0])
    env = dict(os.environ, CONCORDE_BODY_HASH="1")
    if CRASH_TRACE:
        env["CONCORDE_CRASH_TRACE"] = "1"
    if threads:
        env["CONCORDE_THREADS"] = str(threads)
    t = time.time()
    clamp = [] if qos == "default" else ["taskpolicy", "-c", qos]
    # A build killed with nothing on stderr but the OS's launch noise died before `main` (with `--crash-trace`, before
    # the boot constructor installed its report): this machine's launch failures under load (`run_m1.py`'s
    # `launch_noise`), retried and counted apart.
    launch_fails = 0
    for _ in range(3):
        rc, _, err = run(clamp + [CONCORDE, "build", src, "-o", exe, "--edition", edition] + flags, 600, env, cwd)
        err = err.decode(errors="replace")
        noise = all("task_restartable_ranges_register" in l for l in err.strip().splitlines())
        if not (isinstance(rc, int) and rc < 0 and noise):
            break
        launch_fails += 1
    wall = time.time() - t
    if rc == 0 and os.path.exists(exe):
        key = hashlib.sha256(open(exe, "rb").read()).hexdigest()[:16]
    else:
        # A failed build: its status and the last line that names an error (or the end of stderr) are its result.
        lines = [l for l in err.splitlines() if "error" in l.lower() and not l.startswith("[hash]")]
        key = "FAIL(%s) %s" % (rc, (lines[0] if lines else err.strip()[-120:])[:160])
    return key, stage_hashes(err), err, exe, "%s/%s" % (threads, qos), wall, launch_fails


def launch_stress(n, jobs):
    """`n` launches of the build path that end at `main` (a missing source file: the boot constructor's threads are
    made, and dyld finishes starting the process), `jobs` at a time: how many died of a signal. A crash before `main`
    (the boot threads racing dyld's initializers, `concorde-gpu/src/boot/threads.rs`) shows here in a few seconds as a
    rare signal instead of a build lost now and then."""
    def one(_):
        rc, _, err = run([CONCORDE, "build", "/nonexistent/concorde-launch.rs", "-o", "/nonexistent/out"], 60)
        return rc, err
    t = time.time()
    counts, example = collections.Counter(), {}
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for rc, err in pool.map(one, range(n)):
            counts[rc] += 1
            example.setdefault(rc, err)
    signals = sum(c for rc, c in counts.items() if isinstance(rc, int) and rc < 0)
    print("launches: %d in %.1f s, exit statuses %s, %d died of a signal" % (n, time.time() - t, dict(counts), signals),
          flush=True)
    for rc, err in example.items():
        if isinstance(rc, int) and rc < 0:
            print("  signal %d: stderr %r" % (-rc, err[-300:]))
    return signals


def first_difference(a, b):
    """The first stage whose hash differs between two builds' stage lists, or None."""
    db = dict(b)
    for label, value in a:
        if label in db and db[label] != value:
            return label
    la, lb = [x[0] for x in a], [x[0] for x in b]
    if la != lb:
        return "stages printed differ: %s vs %s" % (la, lb)
    return None


def main():
    args = sys.argv[1:]

    def opt(name, default):
        if name in args:
            i = args.index(name)
            v = args[i + 1]
            del args[i:i + 2]
            return v
        return default

    runs = int(opt("--runs", "8"))
    jobs = int(opt("--jobs", "4"))
    threads = [int(x) for x in opt("--threads", "1,2,4,16,0").split(",")]
    qos = opt("--qos", "default").split(",")
    load = int(opt("--load", "0"))
    exec_n = int(opt("--exec", "0"))
    out = opt("--out", None) or tempfile.mkdtemp(prefix="concorde_det_")
    pset = opt("--set", None)
    pick = int(opt("--pick", "1"))
    only = opt("--only", None)
    n_launch = int(opt("--launches", "0"))
    keep = "--keep" in args
    global CRASH_TRACE
    CRASH_TRACE = "--crash-trace" in args
    args = [a for a in args if a not in ("--keep", "--crash-trace")]
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)

    progs = []
    if pset:
        files = sorted(f for f in os.listdir(os.path.join(TESTS, pset)) if f.endswith(".rs"))[::pick]
        files = [f for f in files if not only or any(o in f for o in only.split(","))]
        for f in files:
            edition, flags, aux = headers(os.path.join(TESTS, pset, f))
            name = "%s_%s" % (pset, f[:-3])
            if aux:
                extra = aux_args(pset, os.path.join(pset, f), os.path.join(out, name, "aux"))
                if isinstance(extra, str):
                    print("skipped %s: %s" % (name, extra))
                    continue
                flags = flags + extra
            progs.append((TESTS, os.path.join(pset, f), edition, flags, name))
    for a in args:
        p = os.path.abspath(a)
        edition, flags, aux = headers(p)
        if aux:
            print("skipped %s: it needs auxiliary crates (use --set)" % a)
            continue
        progs.append((os.path.dirname(p), os.path.basename(p), edition, flags, os.path.basename(p)[:-3]))
    if n_launch:
        bad_launches = launch_stress(n_launch, jobs)
        if not progs:
            return 1 if bad_launches else 0
    if not progs:
        print(__doc__)
        return 2
    if os.path.exists(TRIP):
        print("determinism: GPU tripwire set (%s): no builds" % TRIP)
        return 3

    burners = [subprocess.Popen([sys.executable, "-c", "while True: pass"], close_fds=False) for _ in range(load)]
    bad = 0
    try:
        for prog in progs:
            name = prog[4]
            pdir = os.path.join(out, name)
            os.makedirs(pdir, exist_ok=True)
            t0 = time.time()
            results = []
            with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
                futs = [
                    pool.submit(build, prog, i, threads[i % len(threads)], qos[(i // len(threads)) % len(qos)], pdir, keep)
                    for i in range(runs)
                ]
                for f in futs:
                    results.append(f.result())
            if os.path.exists(TRIP):
                print("determinism: GPU tripwire set after %s: stopping" % name)
                return 3
            groups = collections.OrderedDict()
            for r in results:
                groups.setdefault(r[0], []).append(r)
            # One executable and stderr per distinct result; the others deleted. The stderr of every build whose stage
            # hashes are new is kept too (`stages-K.txt`): stages may differ where the executables do not.
            for k, (key, rs) in enumerate(groups.items()):
                key0, stages, err, exe = rs[0][:4]
                ddir = os.path.join(pdir, "distinct-%d" % k)
                os.makedirs(ddir, exist_ok=True)
                open(os.path.join(ddir, "stderr.txt"), "w").write(err)
                if os.path.exists(exe):
                    os.replace(exe, os.path.join(ddir, os.path.basename(exe)))
            vectors = []
            for r in results:
                if r[1] not in vectors:
                    vectors.append(r[1])
                    if len(vectors) > 1:
                        open(os.path.join(pdir, "stages-%d.txt" % (len(vectors) - 1)), "w").write(r[2])
            if not keep:
                for r in results:
                    if os.path.exists(r[3]):
                        os.remove(r[3])
                    try:
                        os.rmdir(os.path.dirname(r[3]))
                    except OSError:
                        pass
            # Stages: how many distinct values each printed over all builds (also when the executables agree).
            per_stage = collections.OrderedDict()
            for r in results:
                for label, value in r[1]:
                    per_stage.setdefault(label, set()).add(value)
            split = [l for l, vs in per_stage.items() if len(vs) > 1]
            walls = sorted(r[5] for r in results)
            launches = sum(r[6] for r in results)
            status = "identical" if len(groups) == 1 and not split else "DIFFERENT"
            print("%-40s %3d builds: %d distinct result(s), %d stage(s) printed, %s (median build %.1f s, %.0f s in all%s)"
                  % (name, len(results), len(groups), len(per_stage), status, walls[len(walls) // 2], time.time() - t0,
                     ", %d launch failure(s) retried" % launches if launches else ""), flush=True)
            if status != "identical":
                bad += 1
                for k, (key, rs) in enumerate(groups.items()):
                    ths = collections.Counter(r[4] for r in rs)
                    print("  distinct-%d: %d build(s) (threads/qos %s): %s" % (k, len(rs), dict(ths), key))
                ref = list(groups.values())[0][0][1]
                for k, (key, rs) in enumerate(list(groups.items())[1:], 1):
                    print("  distinct-%d parts from distinct-0 at: %s" % (k, first_difference(ref, rs[0][1])))
                for l in split:
                    print("  stage %-30s %d values" % (l, len(per_stage[l])))
                    for v in sorted(per_stage[l]):
                        print("    %s" % v[:220])
                print("  kept in %s" % pdir)
            if exec_n:
                for k, (key, rs) in enumerate(groups.items()):
                    ddir = os.path.join(pdir, "distinct-%d" % k)
                    exe = os.path.join(ddir, os.path.basename(rs[0][3]))
                    if not os.path.exists(exe):
                        continue
                    outs = collections.Counter()
                    test = "--test" in prog[3]
                    for _ in range(exec_n):
                        rc, o, e = run([exe] + (["--test-threads=1"] if test else []), 60, cwd=prog[0])
                        # (libtest prints its run time.)
                        o = re.sub(rb"finished in \d+\.\d+s", b"", o)
                        outs[(rc, hashlib.sha256(o).hexdigest()[:12])] += 1
                    note = "" if len(outs) == 1 else "  RUNS DIFFER"
                    print("  distinct-%d ran %d times: %s%s" % (k, exec_n, dict(outs), note), flush=True)
                    if len(outs) > 1:
                        bad += 1
            if status == "identical" and not keep and not exec_n:
                for k in range(len(groups)):
                    ddir = os.path.join(pdir, "distinct-%d" % k)
                    for f in os.listdir(ddir):
                        if f != "stderr.txt":
                            os.remove(os.path.join(ddir, f))
    finally:
        for b in burners:
            b.kill()
    print("determinism: %d of %d program(s) differ (out: %s)" % (bad, len(progs), out), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
