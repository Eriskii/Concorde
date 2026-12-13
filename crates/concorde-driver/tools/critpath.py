#!/usr/bin/env python3
"""The critical path after the front of traced builds (`CONCORDE_TRACE`, docs/SPEED.md "Speed round five"):
critpath.py TRACE... prints the medians (minimums, maximums) over the traces of the windows from the end of collect to
the end of code generation (ms), and the process's cores busy in each (CPU time over wall, from the 500 us samples)."""
import statistics, sys


def load(path):
    spans, cpu = [], []
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if f[0] == "span" and len(f) >= 8:
            spans.append((f[3], int(f[4]) / 1000, int(f[5]) / 1000, f[2], (int(f[6]) + int(f[7])) / 1000))
        elif f[0] == "cpu":
            cpu.append((int(f[4]) / 1000, int(f[5]) / 1000))
    return spans, cpu


def first(spans, name, thread=None):
    for s in spans:
        if s[0] == name and (thread is None or s[3] == thread):
            return s
    return None


def cores(cpu, a, b):
    """Process CPU time over wall between a and b (from the 500 us samples)."""
    pts = [(t, c) for t, c in cpu if a - 0.6 <= t <= b + 0.6]
    if len(pts) < 2:
        return float("nan")
    lo = min(pts, key=lambda p: abs(p[0] - a))
    hi = min(pts, key=lambda p: abs(p[0] - b))
    if hi[0] <= lo[0]:
        return float("nan")
    return (hi[1] - lo[1]) / (hi[0] - lo[0])


def windows(path):
    spans, cpu = load(path)
    drv = first(spans, "front")[3]
    w = {}
    col = first(spans, "front: collect")
    tab = first(spans, "tables", drv)
    prep = first(spans, "bodies prep", drv)
    chk = first(spans, "type check", drv)
    low = first(spans, "lower", drv)
    cg = first(spans, "codegen", drv)
    chunks = [s for s in spans if s[0] == "check chunk"]
    shards = [s for s in spans if s[0].startswith("lower: shard ") and s[0].endswith(" work")]
    last_chunk = max(s[2] for s in chunks)
    sh0 = min(s[1] for s in shards)
    sh1 = max(s[2] for s in shards)
    end = cg[2]
    def put(k, a, b):
        w[k] = (b - a, cores(cpu, a, b))
    put("chain (front: commit body count .. collect end)", first(spans, "front: chain: commit body count")[1], col[2])
    put("collect end .. tables end", col[2], tab[2])
    st = first(spans, "prepare_world: serial tail")
    if st:
        put("  tables: serial tail", st[1], st[2])
        sp = first(spans, "prepare_world tail: synth_params")
        if sp:
            put("    synth_params (+async, splat)", sp[1], sp[2])
    bp = first(spans, "prepare_world: body paths on this thread")
    if bp:
        put("  tables: body paths fetch (driver)", bp[1], bp[2])
    put("bodies prep", prep[1], prep[2])
    put("check (stage)", chk[1], chk[2])
    put("last chunk .. shards start", last_chunk, sh0)
    ls = first(spans, "lower: start (layout tables, main, entry)")
    if ls:
        put("  lower start span", ls[1], ls[2])
    tl = first(spans, "lower start: thread locals")
    if tl:
        put("    thread locals", tl[1], tl[2])
    put("shards (first start .. last end)", sh0, sh1)
    put("shards end .. lower end", sh1, low[2])
    put("codegen", cg[1], cg[2])
    put("collect end .. codegen end", col[2], end)
    return w


def main():
    all_w = [windows(p) for p in sys.argv[1:]]
    keys = list(all_w[0].keys())
    for k in keys:
        vals = [w[k][0] for w in all_w if k in w]
        cs = [w[k][1] for w in all_w if k in w and w[k][1] == w[k][1]]
        print(f"{k:52} {statistics.median(vals):7.2f} (min {min(vals):6.2f}, max {max(vals):6.2f})  cores "
              f"{statistics.median(cs) if cs else float('nan'):5.1f}")


if __name__ == "__main__":
    main()
