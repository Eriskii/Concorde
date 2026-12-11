#!/usr/bin/env python3
"""Where the memory of one build goes, from a `CONCORDE_MEM=1 CONCORDE_TRACE=<file>` timeline (`concorde_cpu::mem`,
docs/SPEED.md "Memory"): per driver stage the page faults, system time, the change of resident memory by kind (malloc's
small and large regions, Metal buffers, `PageBuf` mappings, untagged), of the live heap, and the bytes allocated inside
spans; then the large allocations (>= CONCORDE_MEM_BIG, default 1 MiB) grouped by the code that made them.

usage: memory.py <trace file> [--sites N] [--stage-sites]
"""
import bisect
import re
import subprocess
import sys
from collections import defaultdict

PAGE = 16384
TAGS = {0: "untagged", 1: "malloc", 2: "m.small", 3: "m.large", 7: "m.tiny", 11: "m.nano", 12: "m.medium",
        30: "stack", 100: "metal", 240: "pagebuf", 241: "big", 242: "small"}
KINDS = ["m.small", "m.large", "small", "big", "metal", "pagebuf", "untagged", "other"]


def tag_kind(tag):
    t = tag % 1000
    name = TAGS.get(t, "other")
    return name if name in KINDS else "other"


def load(path):
    d = {"spans": [], "idle": [], "flt": [], "sys": [], "fp": [], "live": [], "vm": defaultdict(dict), "big": [],
         "meta": {}}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        k = f[0]
        if k == "span":
            alloc = tuple(int(x) for x in f[8:11]) if len(f) >= 11 else (0, 0, 0)
            d["spans"].append((int(f[1]), f[2], f[3], int(f[4]), int(f[5]), int(f[7]) if len(f) > 7 else 0, alloc))
        elif k == "idle":
            d["idle"].append((int(f[1]), int(f[4]), int(f[5]), int(f[7])))
        elif k in ("flt", "sys"):
            d[k].append((int(f[4]), int(f[5])))
        elif k in ("fp", "live"):
            d[k].append((int(f[4]), int(f[5])))
        elif k == "vm":
            d["vm"][int(f[4])][int(f[3])] = int(f[5])
        elif k == "big":
            frames = [int(x, 16) for x in f[8].split(",")] if len(f) > 8 and f[8] else []
            addr = (int(f[9], 16), int(f[10], 16)) if len(f) > 10 else (0, 0)
            d["big"].append((int(f[1]), f[2], f[3], int(f[4]), int(f[5]), f[6], int(f[7]), frames, addr))
        elif k == "meta":
            d["meta"][f[3]] = f[6]
    for k in ("flt", "sys", "fp", "live"):
        d[k].sort()
    return d


def at(series, t):
    """Linear interpolation of a cumulative or sampled series at time t."""
    if not series:
        return 0
    i = bisect.bisect_left(series, (t, -1))
    if i == 0:
        return series[0][1]
    if i >= len(series):
        return series[-1][1]
    (t0, v0), (t1, v1) = series[i - 1], series[i]
    return v0 + (v1 - v0) * (t - t0) / max(t1 - t0, 1)


def vm_at(vm, times, t):
    """Resident bytes by kind at the vm sample nearest to t."""
    if not times:
        return {}
    i = min(range(len(times)), key=lambda j: abs(times[j] - t))
    out = defaultdict(int)
    for tag, b in vm[times[i]].items():
        out[tag_kind(tag)] += b
    return out


def outermost(spans):
    """Spans not inside another span of the same thread."""
    by = defaultdict(list)
    for s in spans:
        by[s[0]].append(s)
    out = []
    for v in by.values():
        v.sort(key=lambda s: (s[3], -s[4]))
        end = -1
        for s in v:
            if s[3] >= end:
                out.append(s)
                end = s[4]
    return out


class Symbols:
    def __init__(self, exe, slide):
        self.addrs, self.names = [], []
        try:
            out = subprocess.run(["nm", "-n", exe], capture_output=True, text=True).stdout
        except OSError:
            out = ""
        for line in out.splitlines():
            p = line.split()
            if len(p) == 3 and p[1].lower() == "t":
                self.addrs.append(int(p[0], 16))
                self.names.append(p[2])
        self.slide = slide
        self.cache = {}

    def name(self, addr):
        if addr in self.cache:
            return self.cache[addr]
        a = addr - self.slide - 1
        i = bisect.bisect_right(self.addrs, a) - 1
        n = demangle(self.names[i]) if i >= 0 else hex(addr)
        self.cache[addr] = n
        return n


def demangle(s):
    s = s.lstrip("_")
    if s.startswith("R"):
        try:
            return V0(s[1:]).symbol()
        except (IndexError, ValueError, RecursionError, AttributeError):
            return s
    if not s.startswith("ZN"):
        return s
    s, parts = s[2:], []
    while s and s[0].isdigit():
        m = re.match(r"(\d+)", s)
        n = int(m.group(1))
        s = s[len(m.group(1)):]
        parts.append(s[:n])
        s = s[n:]
    if parts and re.fullmatch(r"h[0-9a-f]{16}", parts[-1]):
        parts.pop()
    out = "::".join(parts)
    for a, b in (("$LT$", "<"), ("$GT$", ">"), ("$u20$", " "), ("$C$", ","), ("$RF$", "&"), ("$BP$", "*"),
                 ("$u7b$", "{"), ("$u7d$", "}"), ("$u5b$", "["), ("$u5d$", "]"), ("$u27$", "'"), ("$LP$", "("),
                 ("$RP$", ")"), ("..", "::")):
        out = out.replace(a, b)
    return out.replace("_$", "$")


BASIC = dict(a="i8", b="bool", c="char", d="f64", e="str", f="f32", h="u8", i="isize", j="usize", l="i32", m="u32",
             n="i128", o="u128", s="i16", t="u16", u="()", v="...", x="i64", y="u64", z="!", p="_")


class V0:
    """Rust's v0 symbol mangling (RFC 2603), enough to print paths; generic arguments are printed shortly."""

    def __init__(self, s):
        self.s, self.i, self.depth = s, 0, 0

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else ""

    def take(self):
        c = self.s[self.i]
        self.i += 1
        return c

    def b62(self):
        if self.peek() == "_":
            self.i += 1
            return 0
        n = 0
        while self.peek() != "_":
            c = self.take()
            n = n * 62 + ("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ".index(c))
        self.i += 1
        return n + 1

    def ident(self):
        if self.peek() == "s":
            self.i += 1
            self.b62()
        if self.peek() == "u":
            self.i += 1
        m = re.match(r"\d+", self.s[self.i:])
        n = int(m.group(0))
        self.i += len(m.group(0))
        if self.peek() == "_":
            self.i += 1
        out = self.s[self.i:self.i + n]
        self.i += n
        return out

    def backref(self, f):
        at = self.b62()
        if self.depth > 40:
            return "?"
        save = self.i
        self.i, self.depth = at, self.depth + 1
        out = f()
        self.i, self.depth = save, self.depth - 1
        return out

    def symbol(self):
        if self.peek().isdigit():
            self.i += 1
        return self.path()

    def path(self):
        c = self.take()
        if c == "C":
            return self.ident()
        if c == "M":
            self.impl_path()
            return "<" + self.type() + ">"
        if c == "X":
            self.impl_path()
            t = self.type()
            return "<" + t + " as " + self.path() + ">"
        if c == "Y":
            t = self.type()
            return "<" + t + " as " + self.path() + ">"
        if c == "N":
            ns = self.take()
            p = self.path()
            name = self.ident()
            if ns == "C":
                return p + "::{closure}"
            if ns.isupper():
                return p + "::{" + ns + (":" + name if name else "") + "}"
            return p + "::" + name if name else p
        if c == "I":
            p = self.path()
            args = []
            while self.peek() != "E":
                args.append(self.generic_arg())
            self.i += 1
            return p + "<" + ", ".join(a for a in args if a) + ">"
        if c == "B":
            return self.backref(self.path)
        raise ValueError(c)

    def impl_path(self):
        if self.peek() == "s":
            self.i += 1
            self.b62()
        return self.path()

    def generic_arg(self):
        if self.peek() == "L":
            self.i += 1
            self.b62()
            return ""
        if self.peek() == "K":
            self.i += 1
            return self.const()
        return self.type()

    def const(self):
        if self.peek() == "p":
            self.i += 1
            return "_"
        if self.peek() == "B":
            self.i += 1
            return self.backref(self.const)
        self.type()
        if self.peek() == "n":
            self.i += 1
        j = self.s.index("_", self.i)
        v = self.s[self.i:j]
        self.i = j + 1
        return str(int(v, 16)) if v else "0"

    def type(self):
        c = self.peek()
        if c in BASIC:
            self.i += 1
            return BASIC[c]
        self.i += 1
        if c in "RQ":
            if self.peek() == "L":
                self.i += 1
                self.b62()
            return ("&" if c == "R" else "&mut ") + self.type()
        if c in "PO":
            return ("*const " if c == "P" else "*mut ") + self.type()
        if c == "A":
            t = self.type()
            return "[" + t + "; " + self.const() + "]"
        if c == "S":
            return "[" + self.type() + "]"
        if c == "T":
            ts = []
            while self.peek() != "E":
                ts.append(self.type())
            self.i += 1
            return "(" + ", ".join(ts) + ")"
        if c == "F":
            if self.peek() == "G":
                self.i += 1
                self.b62()
            if self.peek() == "U":
                self.i += 1
            if self.peek() == "K":
                self.i += 1
                if self.peek() == "C":
                    self.i += 1
                else:
                    self.ident()
            while self.peek() != "E":
                self.type()
            self.i += 1
            self.type()
            return "fn(..)"
        if c == "D":
            if self.peek() == "G":
                self.i += 1
                self.b62()
            ts = []
            while self.peek() != "E":
                ts.append(self.path())
                while self.peek() == "p":
                    self.i += 1
                    self.ident()
                    self.type()
            self.i += 1
            self.take()
            self.b62() if self.s[self.i - 1] == "L" else None
            return "dyn " + " + ".join(ts)
        if c == "B":
            return self.backref(self.type)
        self.i -= 1
        return self.path()


GENERIC = ("alloc::", "core::", "std::", "hashbrown::", "concorde_cpu::mem", "__rust", "<alloc::", "<core::",
           "<std::", "<hashbrown::", "_rust", "rust_", "<T as alloc", "<[T]", "<I as ", "<F as ", "<&", "<<")


def site(sym, frames, depth=2):
    """The first `depth` frames outside the standard library and the allocator."""
    names = [sym.name(f) for f in frames]
    ours = [n for n in names if not n.startswith(GENERIC) and n != "-"]
    if not ours:
        return " < ".join(names[:3]) or "?"
    return " < ".join(short(n) for n in ours[:depth])


def short(n):
    n = re.sub(r"\{\{closure\}\}", "{closure}", n)
    return n if len(n) < 90 else n[:87] + "..."


def stages_of(d):
    """The driver thread's stages: the top two levels of its spans (repeated second-level spans as one, from the
    first start to the last end)."""
    spans = d["spans"]
    front = [s for s in spans if s[2] == "front" and s[1] != "-"]
    if not front:
        return []
    drv = front[0][0]
    mine = sorted([s for s in spans if s[0] == drv], key=lambda s: (s[3], -s[4]))
    top, out = [], []
    for s in mine:
        while top and s[3] >= top[-1][4]:
            top.pop()
        depth = len(top)
        top.append(s)
        if depth == 0:
            out.append((depth, s))
        elif depth == 1:
            prev = [i for i, (dd, o) in enumerate(out) if dd == 1 and o[2] == s[2] and o[3] >= out_top(out)[3]]
            if prev:
                o = out[prev[0]][1]
                out[prev[0]] = (1, (o[0], o[1], o[2], o[3], s[4], o[5], o[6]))
            else:
                out.append((depth, s))
    return out


def out_top(out):
    return next(o for dd, o in reversed(out) if dd == 0)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    path = sys.argv[1]
    nsites = int(sys.argv[sys.argv.index("--sites") + 1]) if "--sites" in sys.argv else 40
    d = load(path)
    times = sorted(d["vm"])
    meta = d["meta"]
    sym = Symbols(meta.get("exe", ""), int(meta.get("slide", "0"), 16))
    end = max(s[4] for s in d["spans"])
    print(f"wall {end / 1e3:.1f} ms; page reclaims {d['flt'][-1][1] if d['flt'] else 0} "
          f"({d['flt'][-1][1] * PAGE / 2**30 if d['flt'] else 0:.2f} GiB); system time {d['sys'][-1][1] / 1e3:.0f} ms; "
          f"peak footprint {max(v for _, v in d['fp']) / 2**30:.2f} GiB; live heap at the end "
          f"{d['live'][-1][1] / 2**30:.2f} GiB, peak {max(v for _, v in d['live']) / 2**30:.2f} GiB")
    last = vm_at(d["vm"], times, end)
    print("resident at the end: " + ", ".join(f"{k} {last.get(k, 0) / 2**20:.0f} MB" for k in KINDS)
          + (f"; {meta['vm-regions']} VM regions" if "vm-regions" in meta else ""))
    outer = outermost(d["spans"])
    tot_alloc = sum(s[6][1] for s in outer)
    tot_moved = sum(s[6][2] for s in outer)
    tot_calls = sum(s[6][0] for s in outer)
    print(f"allocated inside spans (outermost per thread): {tot_alloc / 2**30:.2f} GiB in {tot_calls / 1e6:.2f}M calls, "
          f"of which realloc moved {tot_moved / 2**30:.2f} GiB")
    print()
    span_sys = sum(o[5] for o in outer) / 1e3
    idle_sys = sum(i[3] for i in d["idle"]) / 1e3
    bw = d["meta"].get("barrier-wait-cpu", "0 0").split()
    bar_sys = int(bw[1]) / 1e3
    smp = int(d["meta"].get("sampler-cpu", "0 0").split()[1]) / 1e3
    print(f"system time {d['sys'][-1][1] / 1e3:.0f} ms: inside spans {span_sys:.0f} (of which waiting at barriers "
          f"{bar_sys:.0f}), idle pool workers (spinning, yielding, parked) {idle_sys:.0f}, the trace sampler {smp:.0f}, "
          f"the rest (untraced threads: copy helpers, Metal's) {d['sys'][-1][1] / 1e3 - span_sys - idle_sys - smp:.0f}")
    hdr = f"{'stage':44s} {'wall':>6s} {'faults':>7s} {'MB':>6s} {'sys ms':>7s} {'(work)':>6s} {'(idle)':>6s} | " + " ".join(
        f"{k:>8s}" for k in KINDS) + f" | {'live':>6s} {'alloc':>7s} {'moved':>6s}"
    print("per stage: page faults (and MB of 16 KiB pages), system time (all of it, inside spans, of idle pool workers),")
    print("change of")
    print("resident MB by kind, of the live heap MB, MB allocated inside spans that overlap the stage (outermost spans of")
    print("all threads, by overlap)")
    print(hdr)
    for depth, s in stages_of(d):
        a, b = s[3], s[4]
        fl = at(d["flt"], b) - at(d["flt"], a)
        sy = (at(d["sys"], b) - at(d["sys"], a)) / 1e3
        r0, r1 = vm_at(d["vm"], times, a), vm_at(d["vm"], times, b)
        live = (at(d["live"], b) - at(d["live"], a)) / 2**20
        al = mv = ws = 0.0
        for o in outer:
            ov = min(o[4], b) - max(o[3], a)
            if ov > 0 and o[4] > o[3]:
                frac = ov / (o[4] - o[3])
                al += o[6][1] * frac
                mv += o[6][2] * frac
                ws += o[5] * frac / 1e3
        ids = 0.0
        for (_, ia, ib, isys) in d["idle"]:
            ov = min(ib, b) - max(ia, a)
            if ov > 0 and ib > ia:
                ids += isys * ov / (ib - ia) / 1e3
        name = ("  " * depth + s[2].replace("front: ", ""))[:44]
        cols = " ".join(f"{(r1.get(k, 0) - r0.get(k, 0)) / 2**20:8.0f}" for k in KINDS)
        print(f"{name:44s} {b / 1e3 - a / 1e3:6.1f} {fl:7.0f} {fl * PAGE / 2**20:6.0f} {sy:7.0f} {ws:6.0f} {ids:6.0f} | {cols} | "
              f"{live:6.0f} {al / 2**20:7.0f} {mv / 2**20:6.0f}")
    print()
    # Large allocations by site.
    agg = defaultdict(lambda: [0, 0, 0, 0, set(), defaultdict(int)])
    for tid, th, span, t, nbytes, kind, old, frames, _ in d["big"]:
        k = (kind if kind in ("map", "metal") else "heap", site(sym, frames))
        e = agg[k]
        if kind == "free":
            e[3] += nbytes
            continue
        e[0] += 1
        e[1] += nbytes
        e[2] += old if kind.startswith("grow") else 0
        e[4].add(span.replace("front: ", "")[:28])
        e[5][kind] += 1
    rows = sorted(agg.items(), key=lambda kv: -kv[1][1])
    print(f"large allocations by site (top {nsites}): count, MB requested (grows: the new size), MB of it that a grow")
    print("had before, MB freed again, kinds, spans")
    for (kind, st), (n, b, old, freed, spans, kinds) in rows[:nsites]:
        ks = ",".join(f"{k}:{v}" for k, v in sorted(kinds.items()))
        sp = ",".join(sorted(spans))[:70]
        print(f"  {b / 2**20:7.0f} MB {n:5d}x  grown-from {old / 2**20:6.0f}  freed {freed / 2**20:6.0f}  [{kind}] {st}")
        print(f"            {ks}  in {sp}")
    tot = defaultdict(float)
    for (kind, _), e in agg.items():
        tot[kind] += e[1]
    print("  totals: " + ", ".join(f"{k} {v / 2**20:.0f} MB" for k, v in tot.items()))
    # Large heap blocks still live at the end (matched by address: what exit tears down), by the site that made or last
    # grew them.
    if not any(b[8][0] for b in d["big"]):
        return
    live = {}
    for tid, th, span, t, nbytes, kind, old, frames, (addr, old_addr) in sorted(d["big"], key=lambda b: b[3]):
        if kind == "free":
            live.pop(addr, None)
        elif kind in ("alloc", "grow", "grow-move"):
            if kind == "grow-move":
                live.pop(old_addr, None)
            prev = live.get(addr)
            first = prev[2] if prev else span
            live[addr] = (nbytes, site(sym, frames) if prev is None else prev[1], first)
    by = defaultdict(lambda: [0, 0, set()])
    for nbytes, st, span in live.values():
        e = by[st]
        e[0] += 1
        e[1] += nbytes
        e[2].add(span.replace("front: ", "")[:28])
    print()
    print(f"large heap blocks live at the end: {len(live)} blocks, {sum(v[0] for v in live.values()) / 2**20:.0f} MB "
          "(by the site that allocated them)")
    for st, (n, b, spans) in sorted(by.items(), key=lambda kv: -kv[1][1])[:nsites]:
        print(f"  {b / 2**20:7.0f} MB {n:5d}x  {st}")
        print(f"            in {','.join(sorted(spans))[:90]}")


if __name__ == "__main__":
    main()
