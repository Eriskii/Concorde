#!/usr/bin/env python3
"""Summarizes a `CONCORDE_TRACE=<file>` timeline (`concorde_cpu::trace`, docs/SPEED.md): the driver thread's stages with
cores used (process CPU over wall), system time, page faults and GPU busy time inside each; a 5 ms binned timeline; span
groups (count, summed wall, longest, user and system time); GPU command buffers by the span that committed them.

usage: timeline.py <trace file>
"""
import sys
from collections import defaultdict

CORES = 18


def load(path):
    spans, gpu, commits, cpu, marks = [], [], [], [], []
    global SYS, FLT, SPANCPU
    SYS, FLT, SPANCPU = [], [], {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        k, tid, th, name, a, b = f[:6]
        a, b = int(a), int(b)
        if k == "span":
            spans.append((int(tid), th, name, a, b))
            if len(f) >= 8:
                SPANCPU[(int(tid), name, a)] = (int(f[6]), int(f[7]))
        elif k == "gpu":
            gpu.append((name, a, b))
        elif k == "commit":
            commits.append((name, a, b))
        elif k == "cpu":
            cpu.append((a, b))
        elif k == "sys":
            SYS.append((a, b))
        elif k == "flt":
            FLT.append((a, b))
        elif k == "mark":
            marks.append((th, name, a))
    cpu.sort()
    SYS.sort()
    FLT.sort()
    return spans, gpu, commits, cpu, marks


def cpu_at(cpu, t):
    """Cumulative CPU us at time t (linear interpolation between samples)."""
    if not cpu:
        return 0
    if t <= cpu[0][0]:
        return cpu[0][1] * t / max(cpu[0][0], 1)
    for (t0, c0), (t1, c1) in zip(cpu, cpu[1:]):
        if t0 <= t <= t1:
            return c0 + (c1 - c0) * (t - t0) / max(t1 - t0, 1)
    return cpu[-1][1]


def union_len(ivs, lo, hi):
    ivs = sorted((max(a, lo), min(b, hi)) for a, b in ivs if b > lo and a < hi)
    tot, cur_a, cur_b = 0, None, None
    for a, b in ivs:
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                tot += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        tot += cur_b - cur_a
    return tot


def busy_threads(spans, lo, hi, skip_pool=False):
    """Sum over threads of the union of their spans inside [lo, hi] (us)."""
    by = defaultdict(list)
    for tid, th, name, a, b in spans:
        if skip_pool and name.startswith("pool job"):
            continue
        by[tid].append((a, b))
    return sum(union_len(v, lo, hi) for v in by.values())


def main():
    path = sys.argv[1]
    spans, gpu, commits, cpu, marks = load(path)
    end = max([b for *_, b in spans] + [m[2] for m in marks])
    main_tid = None
    for tid, th, name, a, b in spans:
        if name == "front":
            main_tid = tid
    top = [s for s in spans if s[0] == main_tid and not s[2].startswith(("front:", "bodies:", "late", "wait", "assemble", "early", "codegen:", "lower:", "check:", "gpu:", "pool job"))]
    top.sort(key=lambda s: s[3])
    exit_t = next((m[2] for m in marks if m[1] == "exit"), end)
    main_t = next((m[2] for m in marks if m[1] == "main"), 0)
    total_cpu = cpu[-1][1] if cpu else 0
    print(f"wall from exec to exit: {exit_t/1e3:.1f} ms; main() at {main_t/1e3:.1f} ms; process CPU {total_cpu/1e3:.0f} ms "
          f"= {total_cpu/max(exit_t,1):.2f} cores average of {CORES}")
    gpu_busy = union_len([(a, b) for _, a, b in gpu], 0, exit_t)
    pump = union_len([(a, b) for n, a, b in gpu if n == "pump"], 0, exit_t)
    print(f"GPU busy {gpu_busy/1e3:.1f} ms of {exit_t/1e3:.1f} ({100*gpu_busy/exit_t:.1f}%), of which pump {pump/1e3:.1f} ms; "
          f"{len(gpu)} command buffers")
    print()
    print(f"system time {SYS[-1][1]/1e3:.0f} ms, page reclaims {FLT[-1][1]}" if SYS else "")
    print("stage (driver thread)                         start    end   wall | cores(cpu) (sys) thr-busy |  faults | GPU busy  queued")
    rows = []

    def row(name, a, b, indent=""):
        w = b - a
        c = (cpu_at(cpu, b) - cpu_at(cpu, a)) / max(w, 1)
        tb = busy_threads(spans, a, b, skip_pool=False) / max(w, 1)
        g = union_len([(x, y) for n, x, y in gpu if n != "pump"], a, b)
        q = union_len([(x, y) for _, x, y in commits], a, b)
        sy = (cpu_at(SYS, b) - cpu_at(SYS, a)) / max(w, 1)
        fl = cpu_at(FLT, b) - cpu_at(FLT, a)
        print(f"{indent+name:44.44s} {a/1e3:7.1f} {b/1e3:6.1f} {w/1e3:6.1f} | {c:6.2f} ({sy:5.2f}) {tb:6.2f}  | {fl:7.0f} | {g/1e3:6.1f}  {q/1e3:6.1f}")
        rows.append((name, a, b))

    row("(exec .. main)", 0, main_t)
    for tid, th, name, a, b in top:
        row(name, a, b)
        if name == "front":
            subs = sorted([s for s in spans if s[0] == main_tid and s[2].startswith("front:") and a <= s[3] <= b], key=lambda s: s[3])
            last = a
            for _, _, n2, a2, b2 in subs:
                if a2 - last > 300:
                    row("(untraced)", last, a2, "  ")
                row(n2[7:], a2, b2, "  ")
                last = b2
    print()
    # Binned timeline.
    BIN = 5000
    print(f"timeline, {BIN//1000} ms bins: cores busy (CPU time / wall), GPU busy % (excl pump), pump %, driver stage")
    t = 0
    while t < exit_t:
        a, b = t, min(t + BIN, exit_t)
        c = (cpu_at(cpu, b) - cpu_at(cpu, a)) / max(b - a, 1)
        g = union_len([(x, y) for n, x, y in gpu if n != "pump"], a, b) / (b - a)
        p = union_len([(x, y) for n, x, y in gpu if n == "pump"], a, b) / (b - a)
        st = [s[2] for s in spans if s[0] == main_tid and s[3] <= (a + b) / 2 <= s[4] and not s[2].startswith("pool job")]
        st = sorted(st, key=len)
        label = " / ".join(st[-2:]) if st else ""
        wk = busy_threads([s for s in spans if s[0] != main_tid or not s[2].startswith("pool job")], a, b) / (b - a)
        pj = busy_threads([s for s in spans if s[2].startswith("pool job")], a, b) / (b - a)
        bar = "#" * int(round(c)) + "." * max(0, CORES - int(round(c)))
        print(f"{a/1e3:6.0f} {bar} {c:5.1f} spans {wk:4.1f} pool {pj:4.1f}  gpu {100*g:4.0f}% pump {100*p:4.0f}%  {label}")
        t += BIN
    print()
    # Parallel sections: per-name groups of worker spans.
    groups = defaultdict(list)
    for tid, th, name, a, b in spans:
        key = name
        for pre in ("lower: shard",):
            if name.startswith(pre):
                key = "lower: shard * " + name.split()[-1]
        groups[key].append((tid, a, b, name))
    print("span groups (count, summed wall ms, max ms, first start, last end, user ms, sys ms)")
    for key, v in sorted(groups.items(), key=lambda kv: -sum(b - a for _, a, b, _ in kv[1])):
        tot = sum(b - a for _, a, b, _ in v)
        if tot < 500:
            continue
        mx = max(b - a for _, a, b, _ in v)
        us = sum(SPANCPU.get((t, n, a), (0, 0))[0] for t, a, b, n in v)
        sy = sum(SPANCPU.get((t, n, a), (0, 0))[1] for t, a, b, n in v)
        print(f"  {key[:60]:60s} {len(v):5d} {tot/1e3:8.1f} {mx/1e3:7.1f} {min(a for _, a, *_ in v)/1e3:7.1f} {max(b for _, _, b, _ in v)/1e3:7.1f} {us/1e3:7.1f} {sy/1e3:7.1f}")
    print()
    print("GPU command buffers by committing span (count, GPU ms, queued ms, first start, last end)")
    gg = defaultdict(list)
    for n, a, b in gpu:
        gg[n].append((a, b))
    qq = defaultdict(float)
    for n, a, b in commits:
        qq[n] += b - a
    for n, v in sorted(gg.items(), key=lambda kv: kv[1][0][0]):
        tot = sum(b - a for a, b in v)
        print(f"  {n[:50]:50s} {len(v):5d} {tot/1e3:7.1f} {qq[n]/1e3:7.1f} {min(a for a, _ in v)/1e3:7.1f} {max(b for _, b in v)/1e3:7.1f}")


main()
