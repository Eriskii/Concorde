#!/usr/bin/env python3
"""The borrow checker against rustc's verdicts on tests/ui (docs/BORROWCK.md, "Agreement").

Builds every selected case with `concorde build` (one at a time: each build holds the GPU) and compares the borrow
check errors it reports in the case's own file with the errors rustc 1.99.1 reports there (the case's `.stderr`:
`error[E....]` and its primary `--> $DIR/file.rs:LINE:COL`).

    ui_sweep.py CONCORDE OUT_DIR [--dirs borrowck,nll] [--limit N] [--jobs 1]

Per case: `fail` cases (check-fail / build-fail whose rustc errors are all borrow check codes) agree when Concorde
reports at least one borrow check error and disagree when it builds; `pass` cases (check-pass / build-pass /
run-pass) agree when Concorde reports none. Cases whose build stops before the borrow check (a type error, an
unsupported construct) are counted apart. Exact agreement compares the sets of (code, line).
"""
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = "/Users/eris/Documents/Programming/Projects/Concorde"
BORROWCK_CODES = {"E0381", "E0382", "E0384", "E0499", "E0502", "E0503", "E0505", "E0506", "E0507", "E0508",
                  "E0509", "E0515", "E0594", "E0596", "E0597", "E0712", "E0713", "E0716", "E0373", "E0521",
                  "E0626", "E0510", "E0500", "E0501", "E0524"}


def expected(case, path):
    """rustc's errors in the case's own file: [(code, line)], or None without a .stderr."""
    base = path[:-3]
    rev = case.get("revision")
    cands = ([f"{base}.{rev}.stderr"] if rev else []) + [f"{base}.stderr"]
    for c in cands:
        if os.path.exists(c):
            txt = open(c, encoding="utf-8", errors="replace").read()
            break
    else:
        return None
    name = os.path.basename(path)
    out = []
    lines = txt.split("\n")
    for i, l in enumerate(lines):
        m = re.match(r"^error\[(E\d{4})\]", l)
        if not m:
            continue
        for j in range(i + 1, min(i + 4, len(lines))):
            mm = re.match(r"^\s*--> \$DIR/(.+?):(\d+):(\d+)", lines[j])
            if mm:
                if mm.group(1) == name:
                    out.append((m.group(1), int(mm.group(2))))
                break
    return out


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        print(__doc__)
        sys.exit(2)
    concorde, out_dir = args[0], args[1]
    dirs = ["borrowck", "nll"]
    limit = None
    i = 2
    while i < len(args):
        if args[i] == "--dirs":
            dirs = args[i + 1].split(",")
            i += 2
        elif args[i] == "--limit":
            limit = int(args[i + 1])
            i += 2
        else:
            i += 1
    os.makedirs(out_dir, exist_ok=True)
    cases = []
    for line in open(f"{ROOT}/corpus/index.jsonl"):
        c = json.loads(line)
        p = c["path"]
        if not any(p.startswith(f"tests/ui/{d}/") for d in dirs):
            continue
        if c.get("skip") or c.get("known_bug") or c.get("aux_build") or c.get("aux_crate") or c.get("proc_macro"):
            continue
        flags = [f for f in c.get("compile_flags", []) if not f.startswith("--edition")]
        if flags:
            continue
        if c["mode"] not in ("check-fail", "build-fail", "check-pass", "build-pass", "run-pass"):
            continue
        cases.append(c)
    if limit:
        cases = cases[:limit]
    tally = {}
    rows = []
    tripwire = os.path.join(os.environ.get("TMPDIR", "/tmp/"), "concorde-gpu.tripped")
    for n, c in enumerate(cases):
        if os.path.exists(tripwire):
            print("GPU tripwire present: stopping")
            break
        path = f"{ROOT}/corpus/rust-tests/{c['path']}"
        exp = expected(c, path)
        fail_mode = c["mode"] in ("check-fail", "build-fail")
        if fail_mode and exp is None:
            continue
        exp = exp or []
        exp_b = sorted({e for e in exp if e[0] in BORROWCK_CODES})
        if fail_mode and (not exp_b or len(exp_b) != len(set(exp))):
            kind = "fail-mixed"  # rustc reports other errors too
        else:
            kind = "fail" if fail_mode else "pass"
        if kind == "fail-mixed":
            continue
        ed = c.get("edition") or "2015"
        cmd = [concorde, "build", path, "-o", os.path.join(out_dir, "case"), "--edition", str(ed)]
        if c.get("revision"):
            cmd += ["--cfg", c["revision"]]
        lst = os.path.join(out_dir, "list.txt")
        if os.path.exists(lst):
            os.remove(lst)
        env = dict(os.environ, CONCORDE_BORROWCK="on", CONCORDE_BORROWCK_LIST=lst)
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180, close_fds=False)
            err = r.stderr
            code = r.returncode
        except subprocess.TimeoutExpired:
            err, code = "timeout", -1
        got = []
        if os.path.exists(lst):
            for l in open(lst):
                f = l.rstrip("\n").split("\t")
                if len(f) < 4:
                    continue
                mm = re.match(r"(.+):(\d+):(\d+)$", f[3])
                if mm and os.path.basename(mm.group(1)) == os.path.basename(path):
                    got.append((f"E{int(f[1]):04d}", int(mm.group(2))))
        got = sorted(set(got))
        stopped = code != 0 and not got and "borrow check error" not in err
        if kind == "fail":
            if stopped:
                verdict = "fail: build stopped before borrowck"
            elif got:
                verdict = "fail: agree" + (" (exact)" if got == exp_b else "")
            else:
                verdict = "fail: missed"
        else:
            if got:
                verdict = "pass: FALSE ERROR"
            elif code != 0:
                verdict = "pass: build failed (other)"
            else:
                verdict = "pass: agree"
        tally[verdict] = tally.get(verdict, 0) + 1
        rows.append({"id": c["path"] + (f"#{c['revision']}" if c.get("revision") else ""), "verdict": verdict,
                     "expected": exp_b, "got": got, "stderr": err[-400:] if verdict.endswith("(other)") or "stopped" in verdict else ""})
        print(f"[{n + 1}/{len(cases)}] {verdict:40} {rows[-1]['id']}", flush=True)
    with open(os.path.join(out_dir, "results.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("\n".join(f"{v:45} {k}" for k, v in sorted(((v, k) for k, v in tally.items()), reverse=True)))
    fails = sum(v for k, v in tally.items() if k.startswith("fail") and "stopped" not in k)
    agree = sum(v for k, v in tally.items() if k.startswith("fail: agree"))
    exact = tally.get("fail: agree (exact)", 0)
    passes = sum(v for k, v in tally.items() if k.startswith("pass") and "other" not in k)
    false_err = tally.get("pass: FALSE ERROR", 0)
    print(f"rustc rejects (borrowck errors only), reached the borrow check: {fails}; Concorde rejects {agree} "
          f"({100 * agree / max(fails, 1):.1f}%), exact codes and lines {exact} ({100 * exact / max(fails, 1):.1f}%)")
    print(f"rustc accepts, Concorde built: {passes}; false errors {false_err}")


if __name__ == "__main__":
    main()
