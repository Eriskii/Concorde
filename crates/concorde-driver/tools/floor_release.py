#!/usr/bin/env python3
"""Release builds against rustc's (docs/FLOOR.md): each program of `tools/floor_bench/` built with `rustc -O` and
`concorde build -O`, and without `-O` by both, `--runs` times each (compile wall; Concorde's `--timings` total with the
GPU lock's wait taken out too), then every executable run `--exec` times (median wall) and the outputs compared.

usage: floor_release.py OUT [--runs N] [--exec N] [program.rs ...]
"""
import os, re, shutil, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CONCORDE = os.path.join(ROOT, "target", "release", "concorde")
BENCH = os.path.join(HERE, "floor_bench")


def rustc_path():
    p = subprocess.run(["rustup", "which", "rustc"], capture_output=True, text=True, close_fds=False).stdout.strip()
    return p or "rustc"


def run(cmd, timeout=600):
    t = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, timeout=timeout, close_fds=False)
    return p.returncode, p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace"), (time.perf_counter() - t) * 1e3


def med(v):
    return statistics.median(v) if v else float("nan")


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    out = os.path.abspath(args.pop(0))
    runs, nexec, progs = 3, 5, []
    while args:
        a = args.pop(0)
        if a == "--runs":
            runs = int(args.pop(0))
        elif a == "--exec":
            nexec = int(args.pop(0))
        else:
            progs.append(os.path.abspath(a))
    progs = progs or sorted(os.path.join(BENCH, f) for f in os.listdir(BENCH) if f.endswith(".rs"))
    os.makedirs(out, exist_ok=True)
    rustc = rustc_path()
    trip = os.path.join(os.environ.get("TMPDIR", "/tmp/"), "concorde-gpu.tripped")
    print("%-14s %-6s | %9s %9s %9s | %9s %9s | %s" % ("program", "opt", "rustc ms", "conc ms", "conc-lock", "run rustc", "run conc", "same output"))
    for p in progs:
        name = os.path.splitext(os.path.basename(p))[0]
        for opt in ("-O", "debug"):
            flags = ["-O"] if opt == "-O" else []
            re_, ce, cn = [], [], []
            er, ec = os.path.join(out, name + "-r" + opt), os.path.join(out, name + "-c" + opt)
            for _ in range(runs):
                if os.path.exists(trip):
                    sys.exit("TRIPWIRE SET: stopping")
                rc, _, err, ms = run([rustc, "--edition", "2021"] + flags + [p, "-o", er])
                re_.append(ms if rc == 0 else float("nan"))
                rc, so, err, ms = run([CONCORDE, "build", p, "-o", ec, "--timings"] + flags)
                m = re.search(r"\| ctx ([\d.]+)", so + err)
                ce.append(ms if rc == 0 else float("nan"))
                cn.append(ms - (float(m.group(1)) if m else 0.0) if rc == 0 else float("nan"))
                if rc != 0:
                    print("  concorde failed on %s %s: %s" % (name, opt, (err.strip().splitlines() or ["?"])[-1][:200]))
                    break
            rr, rcn, outs = [], [], set()
            for _ in range(nexec):
                for exe, v in ((er, rr), (ec, rcn)):
                    if os.path.exists(exe):
                        rc, so, _, ms = run([exe])
                        v.append(ms)
                        outs.add((exe == er, rc, so))
            same = len({(rc, so) for _, rc, so in outs}) == 1
            print("%-14s %-6s | %9.0f %9.0f %9.0f | %9.1f %9.1f | %s" % (
                name, opt, med(re_), med(ce), med(cn), med(rr), med(rcn), "yes" if same else "NO"), flush=True)


if __name__ == "__main__":
    main()
