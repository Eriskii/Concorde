#!/usr/bin/env python3
"""fuzz.py: differential fuzzing of Concorde against rustc 1.99.1 with the programs of `gen.py`.

usage: fuzz.py [--seeds A:B] [--jobs N] [--out DIR] [--profile all|safe] [--reduce] [--keep] [--quiet]
       fuzz.py --reduce-file F.rs [--out DIR]       (reduce one saved program, keeping its mismatch)
       fuzz.py --check F.rs                         (build and compare one program, print the verdict)

For each seed: `gen.py` writes `s<seed>.rs`; rustc builds it (a program rustc rejects, or whose build runs over its time
limit, is discarded: the generator is not perfect), then `concorde build`; both programs run, and their stdout, exit
status and stderr (thread ids taken out of panic lines) are compared. Verdicts: `ok`, `rejected` (rustc), `build-fail`
(Concorde reports an error), `build-crash` (Concorde dies), `build-timeout`, `crash` (the Concorde-built program dies by
a signal), `timeout` (it runs past the limit), `exit` (another exit status), `stdout`, `stderr`. A mismatch is saved
under OUT/cases/<verdict>-<seed>/ with the program, both outputs, and with `--reduce` a reduced program
(`reduced.rs`): statements, blocks and items are removed while rustc still accepts the program and Concorde's result
keeps the same verdict (and, for a build failure, the same first error line).

Builds run in their own directory per program, both compilers given the same relative file name, so panic locations
agree. `--jobs` programs are tested at once (default 4: each Concorde build compiles the whole std graph, ~1.5 GB).
Binaries are deleted as soon as they ran. Results go to OUT/results.txt (one line per seed) and a summary is printed.
"""
import os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CONCORDE = os.environ.get("CONCORDE_BIN") or os.path.join(ROOT, "target", "release", "concorde")
GEN = os.path.join(HERE, "gen.py")
RUSTC = shutil.which("rustc") or "rustc"
BUILD_TIMEOUT = 180
RUN_TIMEOUT = 10


def run(cmd, timeout, cwd=None, env=None):
    # posix_spawn (`close_fds=False`): forked children can crash at launch on this machine (docs/AGENTS.md)
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout, close_fds=False, cwd=cwd, env=env)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return "timeout", b"", b""


def norm_err(b):
    s = re.sub(r"(thread '[^']*') \(\d+\)", r"\1", b.decode(errors="replace"))
    return "\n".join(l for l in s.split("\n") if not re.match(r"^\s+(\d+:\s+0x|at )", l))


def launch_noise(err):
    err = err.decode(errors="replace") if isinstance(err, bytes) else err
    return all("task_restartable_ranges_register" in l for l in err.strip().splitlines())


def edition_of(src):
    m = re.search(r"edition (\d{4})", src[:200])
    return m.group(1) if m else "2021"


def first_error(err):
    lines = err.decode(errors="replace").splitlines()
    errs = [l for l in lines if re.search(r"\berror(\[E\d+\])?:", l)] or [l for l in lines if "error" in l.lower()]
    return (errs[0] if errs else (lines[-1] if lines else "")).strip()[:300]


def check(src, work, name="p.rs"):
    """Builds and runs `src` with both compilers in `work`; returns (verdict, detail dict)."""
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, name)
    with open(path, "w") as f:
        f.write(src)
    ed = edition_of(src)
    ref, mine = os.path.join(work, "ref"), os.path.join(work, "mine")
    detail = {}
    try:
        for _ in range(3):
            rc, _, err = run([RUSTC, "--edition", ed, name, "-o", ref], BUILD_TIMEOUT, cwd=work)
            if rc == 0 or err.strip():
                break
        if rc != 0:
            detail["rustc"] = first_error(err)
            return "rejected", detail
        rrc, rout, rerr = run([ref], RUN_TIMEOUT, cwd=work)
        if rrc == "timeout":
            return "rejected", {"rustc": "reference timed out"}
        detail.update(rrc=rrc, rout=rout, rerr=rerr)
        # (A build killed by a signal with nothing on stderr died at launch, as `run_m1.py` says: retried.)
        for attempt in range(5):
            t = time.time()
            crc, _, cerr = run([CONCORDE, "build", name, "-o", mine, "--edition", ed, "--timings"], BUILD_TIMEOUT,
                               cwd=work)
            detail["build_ms"] = (time.time() - t) * 1e3
            if not (isinstance(crc, int) and crc != 0 and launch_noise(cerr)):
                break
            time.sleep(0.5 * (attempt + 1))
        if crc == "timeout":
            return "build-timeout", detail
        if crc != 0 or not os.path.exists(mine):
            detail["cerr"] = cerr
            detail["first"] = first_error(cerr)
            if isinstance(crc, int) and crc < 0:
                return "build-crash", detail
            return "build-fail", detail
        # functions that failed to compile are stubs that trap when called (`--timings` names those main reaches)
        stubs = re.findall(r"reachable stub: (.*)", cerr.decode(errors="replace"))
        detail["stubs"] = [re.sub(r" \[in \S+ at byte \[\d+, \d+\]\]", "", x) for x in stubs]
        for _ in range(3):
            mrc, mout, merr = run([mine], RUN_TIMEOUT, cwd=work)
            # (a crash with no output at all is a launch crash too)
            if not (isinstance(mrc, int) and mrc < 0 and not mout and launch_noise(merr)):
                break
        detail.update(mrc=mrc, mout=mout, merr=merr)
        same = mout == rout and mrc == rrc and norm_err(merr) == norm_err(rerr)
        if stubs and not same:
            detail["first"] = detail["stubs"][0]
            return "stub", detail
        if mrc == "timeout":
            return "timeout", detail
        if isinstance(mrc, int) and mrc < 0 and mrc != rrc:
            return "crash", detail
        if mout != rout:
            return "stdout", detail
        if mrc != rrc:
            return "exit", detail
        if norm_err(merr) != norm_err(rerr):
            return "stderr", detail
        return "ok", detail
    finally:
        for b in (ref, mine):
            if os.path.exists(b):
                os.remove(b)


def first_diff(a, b):
    a = a.decode(errors="replace").splitlines() if isinstance(a, bytes) else a.splitlines()
    b = b.decode(errors="replace").splitlines() if isinstance(b, bytes) else b.splitlines()
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else "<none>"
        y = b[i] if i < len(b) else "<none>"
        if x != y:
            return "line %d: concorde %r, rustc %r" % (i + 1, x[:160], y[:160])
    return "same"


def describe(verdict, d):
    if verdict == "rejected":
        return d.get("rustc", "")
    if verdict in ("build-fail", "build-crash", "stub"):
        return d.get("first", "")
    if verdict == "stdout":
        return first_diff(d["mout"], d["rout"])
    if verdict in ("exit", "crash"):
        return "exit %s vs %s; %s" % (d.get("mrc"), d.get("rrc"), first_diff(d.get("mout", b""), d.get("rout", b"")))
    if verdict == "stderr":
        return first_diff(norm_err(d["merr"]), norm_err(d["rerr"]))
    return ""


def gen(seed, profile):
    rc, out, err = run([sys.executable, GEN, str(seed), "--profile", profile], 60)
    if rc != 0:
        raise RuntimeError("gen.py %d failed: %s" % (seed, err.decode()[-500:]))
    return out.decode()


def save_case(out, verdict, seed, src, d):
    case = os.path.join(out, "cases", "%s-%s" % (verdict, seed))
    os.makedirs(case, exist_ok=True)
    with open(os.path.join(case, "orig.rs"), "w") as f:
        f.write(src)
    with open(os.path.join(case, "info.txt"), "w") as f:
        f.write("seed %s\nverdict %s\n%s\n" % (seed, verdict, describe(verdict, d)))
    for k in ("rout", "mout", "rerr", "merr", "cerr"):
        if k in d and isinstance(d[k], bytes):
            with open(os.path.join(case, k + ".txt"), "wb") as f:
                f.write(d[k])
    return case


# ---------------------------------------------------------------- reduction
def units(lines):
    """Removable units: (start, end) line ranges, a line plus, when it opens a block, the lines to its close. Lines
    that only close a block are not units of their own."""
    depth_close = []
    out = []
    for i, l in enumerate(lines):
        s = l.strip()
        if not s or s.startswith("}") or s.startswith("//") or s.startswith("#!"):
            continue
        net = l.count("{") - l.count("}")
        if net <= 0:
            out.append((i, i))
            continue
        d = 0
        j = i
        while j < len(lines):
            d += lines[j].count("{") - lines[j].count("}")
            if d <= 0:
                break
            j += 1
        out.append((i, min(j, len(lines) - 1)))
    return out


def same_mismatch(verdict, d, want_verdict, want):
    if verdict != want_verdict:
        return False
    if verdict in ("build-fail", "build-crash", "stub"):
        # the first error line without numbers (spans, ids) must stay
        k = lambda s: re.sub(r"\d+", "N", s)
        return k(d.get("first", "")) == k(want.get("first", ""))
    return True


def skip_lit(s, i):
    """The index after the string or char literal at `s[i]` (or `i + 1` for a label's quote)."""
    if s[i] == '"':
        j = i + 1
        while j < len(s) and s[j] != '"':
            j += 2 if s[j] == "\\" else 1
        return j + 1
    if s[i] == "'":
        if i + 2 < len(s) and s[i + 1] == "\\":
            j = s.find("'", i + 2)
            return j + 1 if j > 0 else i + 1
        if i + 2 < len(s) and s[i + 2] == "'":
            return i + 3
    return i + 1


def close_of(s, i):
    """The index of the bracket closing the one at `s[i]`, skipping literals; -1 if none."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    j = i
    while j < len(s):
        c = s[j]
        if c in "\"'":
            j = skip_lit(s, j)
            continue
        if c in pairs:
            stack.append(pairs[c])
        elif c in ")]}":
            if not stack or stack.pop() != c:
                return -1
            if not stack:
                return j
        j += 1
    return -1


def split_top(s):
    """`s` split at its top-level commas."""
    out, depth, cur, j = [], 0, 0, 0
    while j < len(s):
        c = s[j]
        if c in "\"'":
            j = skip_lit(s, j)
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            out.append(s[cur:j])
            cur = j + 1
        j += 1
    out.append(s[cur:])
    return [x.strip() for x in out]


# Identity-like wrappers of gen.py: (prefix, how the inside maps to replacements)
WRAPPERS = ["gid(", "std::convert::identity(", "*gbox(", "Some(", "[", "vec![", "(|| ", "loop { break (",
            "gapply(", "gpick(", "Into::<", "match ", "gunbox(Box::new("]


def simplifications(line):
    """Candidate rewrites of one line that keep its type in most cases: a wrapper around a value replaced by the
    value, one element of a list or one arm of a `match` / `gpick` kept."""
    out = []
    i = 0
    while i < len(line):
        c = line[i]
        if c in "\"'":
            i = skip_lit(line, i)
            continue
        for w in WRAPPERS:
            if not line.startswith(w, i):
                continue
            o = i + len(w) - 1  # the opening bracket (or the space of `match ` / `(|| `)
            if w == "match ":
                b = line.find("{", i)
                e = close_of(line, b) if b > 0 else -1
                if e < 0:
                    break
                for arm in split_top(line[b + 1:e]):
                    if "=>" in arm:
                        out.append(line[:i] + "(" + arm.split("=>", 1)[1].strip() + ")" + line[e + 1:])
                break
            if w == "(|| ":
                e = close_of(line, i)
                if e > 0 and line.startswith("()", e + 1):
                    out.append(line[:i] + "(" + line[i + 4:e] + ")" + line[e + 3:])
                break
            if w == "Into::<":
                b = line.find(">::into(", i)
                if b < 0:
                    break
                o = b + len(">::into(") - 1
            e = close_of(line, o)
            if e < 0:
                break
            inner = line[o + 1:e]
            if w in ("gid(", "std::convert::identity(", "*gbox(", "Into::<"):
                out.append(line[:i] + "(" + inner + ")" + line[e + 1:])
            elif w == "gunbox(Box::new(":
                out.append(line[:i] + "(" + inner[:-1] + ")" + line[e + 1:])
            elif w == "loop { break (":
                e2 = line.find("}", e)
                if e2 > 0:
                    out.append(line[:i] + "(" + inner + ")" + line[e2 + 1:])
            elif w == "Some(" and line.startswith(".unwrap()", e + 1):
                out.append(line[:i] + "(" + inner + ")" + line[e + 10:])
            elif w in ("[", "vec!["):
                parts = split_top(inner)
                if len(parts) > 1 and not any(";" in x for x in parts):
                    for k in range(len(parts)):
                        out.append(line[:o + 1] + ", ".join(parts[:k] + parts[k + 1:]) + line[e:])
                if w == "[" and line.startswith(".into_iter().next().unwrap()", e + 1) and len(parts) == 1:
                    out.append(line[:i] + "(" + inner + ")" + line[e + 1 + len(".into_iter().next().unwrap()"):])
            elif w == "gapply(":
                parts = split_top(inner)
                if len(parts) == 2 and parts[1] == "|v| v":
                    out.append(line[:i] + "(" + parts[0] + ")" + line[e + 1:])
            elif w == "gpick(":
                parts = split_top(inner)
                if len(parts) == 3:
                    out.append(line[:i] + "(" + parts[1] + ")" + line[e + 1:])
                    out.append(line[:i] + "(" + parts[2] + ")" + line[e + 1:])
            break
        i += 1
    return out


def reduce_prog(src, verdict, detail, work, jobs=4, log=None, budget=1500):
    """Greedy removal of units (largest first, then single ones), keeping rustc's acceptance and the mismatch."""
    lines = src.split("\n")
    checks = [0]

    def ok(cand_lines, k):
        checks[0] += 1
        v, d = check("\n".join(cand_lines), os.path.join(work, "r%d" % k))
        return same_mismatch(v, d, verdict, detail)

    def without(ls, rng):
        a, b = rng
        return ls[:a] + ls[b + 1:]

    changed = True
    rounds = 0
    while changed and checks[0] < budget:
        changed = False
        rounds += 1
        us = units(lines)
        # bigger units first (whole functions and blocks), then the rest, from the end of the program
        us.sort(key=lambda u: (-(u[1] - u[0]), -u[0]))
        i = 0
        while i < len(us) and checks[0] < budget:
            batch = us[i:i + jobs]
            cands = [without(lines, u) for u in batch]
            with ThreadPoolExecutor(len(cands)) as ex:
                res = list(ex.map(lambda kc: ok(kc[1], kc[0]), enumerate(cands)))
            hit = next((k for k, r in enumerate(res) if r), None)
            if hit is not None:
                # go on from the same place in the (shorter) list
                lines = cands[hit]
                changed = True
                if log:
                    log("  reduce: %d lines (%d checks)" % (len(lines), checks[0]))
                us = units(lines)
                us.sort(key=lambda u: (-(u[1] - u[0]), -u[0]))
                i += hit
                continue
            i += len(batch)
    # then expressions inside the lines that are left, longest lines first
    changed = True
    while changed and checks[0] < budget:
        changed = False
        order = sorted(range(len(lines)), key=lambda k: -len(lines[k]))
        for li in order:
            if checks[0] >= budget:
                break
            cands = simplifications(lines[li])
            k = 0
            while k < len(cands) and checks[0] < budget:
                batch = cands[k:k + jobs]
                trials = [lines[:li] + [c] + lines[li + 1:] for c in batch]
                with ThreadPoolExecutor(len(trials)) as ex:
                    res = list(ex.map(lambda kc: ok(kc[1], kc[0]), enumerate(trials)))
                hit = next((x for x, r in enumerate(res) if r), None)
                if hit is not None:
                    lines = trials[hit]
                    changed = True
                    if log:
                        log("  simplify: line %d now %d chars (%d checks)" % (li + 1, len(lines[li]), checks[0]))
                    cands = simplifications(lines[li])
                    k = 0
                    continue
                k += len(batch)
    # drop blank lines left over
    out = "\n".join(l for l in lines if l.strip() or False) + "\n"
    shutil.rmtree(work, ignore_errors=True)
    return out, checks[0]


# ---------------------------------------------------------------- driver
def main():
    args = sys.argv[1:]

    def opt(name, default=None):
        if name in args:
            i = args.index(name)
            v = args[i + 1]
            del args[i:i + 2]
            return v
        return default

    def flag(name):
        if name in args:
            args.remove(name)
            return True
        return False

    seeds = opt("--seeds", "0:20")
    jobs = int(opt("--jobs", "4"))
    out = os.path.abspath(opt("--out", os.path.join(ROOT, "target", "fuzz")))
    profile = opt("--profile", "safe")
    reduce_file = opt("--reduce-file")
    check_file = opt("--check")
    do_reduce = flag("--reduce")
    quiet = flag("--quiet")
    os.makedirs(out, exist_ok=True)

    if check_file:
        src = open(check_file).read()
        v, d = check(src, os.path.join(out, "work", "check"))
        print(v, describe(v, d))
        shutil.rmtree(os.path.join(out, "work", "check"), ignore_errors=True)
        return 0 if v in ("ok", "rejected") else 1

    if reduce_file:
        src = open(reduce_file).read()
        v, d = check(src, os.path.join(out, "work", "orig"))
        print("verdict:", v, describe(v, d))
        if v in ("ok", "rejected"):
            return 1
        red, n = reduce_prog(src, v, d, os.path.join(out, "work", "reduce"), jobs, log=print)
        dst = os.path.splitext(reduce_file)[0] + ".reduced.rs"
        with open(dst, "w") as f:
            f.write(red)
        print("reduced to %d lines in %d checks: %s" % (red.count("\n"), n, dst))
        return 0

    a, b = (int(x) for x in seeds.split(":"))
    t0 = time.time()
    results = []

    def one(seed):
        src = gen(seed, profile)
        work = os.path.join(out, "work", str(seed))
        v, d = check(src, work, "s%d.rs" % seed)
        shutil.rmtree(work, ignore_errors=True)
        line = "%d %s %s" % (seed, v, describe(v, d))
        case = None
        if v not in ("ok", "rejected"):
            case = save_case(out, v, seed, src, d)
        if not quiet or v not in ("ok", "rejected"):
            print(line, flush=True)
        return seed, v, d, src, case, line

    with ThreadPoolExecutor(jobs) as ex:
        for r in ex.map(one, range(a, b)):
            results.append(r)
    with open(os.path.join(out, "results.txt"), "a") as f:
        for r in results:
            f.write(r[5] + "\n")
    counts = {}
    for r in results:
        counts[r[1]] = counts.get(r[1], 0) + 1
    tested = len(results) - counts.get("rejected", 0)
    print("fuzz: seeds %d:%d (%s), %d tested, %d ok, %s; %.0f s" % (
        a, b, profile, tested, counts.get("ok", 0),
        ", ".join("%s %d" % (k, n) for k, n in sorted(counts.items()) if k != "ok") or "no mismatches",
        time.time() - t0))
    if do_reduce:
        for seed, v, d, src, case, line in results:
            if case is None:
                continue
            print("reducing %s-%d" % (v, seed), flush=True)
            red, n = reduce_prog(src, v, d, os.path.join(out, "work", "reduce-%d" % seed), jobs,
                                 log=None if quiet else print)
            with open(os.path.join(case, "reduced.rs"), "w") as f:
                f.write(red)
            print("  %s: %d lines after %d checks" % (case, red.count("\n"), n), flush=True)
    bad = sum(n for k, n in counts.items() if k not in ("ok", "rejected"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
