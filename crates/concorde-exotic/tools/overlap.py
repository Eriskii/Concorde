#!/usr/bin/env python3
"""Does a unit busy beside a std build move the build's lowering? (docs/EXOTIC.md, "Beside lowering")

Builds std hello with `--timings` under each condition, interleaved, and prints the medians of the `lower` and `type
check` stages (CPU-only stages: the GPU lock's waits do not enter them):

- none: nothing beside;
- ane: the Neural Engine running the liveness pipeline in a loop (`exotic_ane loop`), its feeding thread included;
- cpu1: one CPU thread solving the same liveness in a loop (`exotic_flow cpuloop`), a control.

usage: overlap.py CONCORDE HELLO.rs MODULE.dump ROUNDS SCRATCH
"""
import re
import statistics
import subprocess
import sys
import time

concorde, hello, module, rounds, scratch = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
ex = "target/release/examples/"
loads = {
    "none": None,
    "ane": [ex + "exotic_ane", "loop", "600", "64", "8", "256", module],
    "cpu1": [ex + "exotic_flow", module, "cpuloop", "600"],
}
res = {k: {"lower": [], "check": []} for k in loads}


def build():
    out = subprocess.run([concorde, "build", hello, "-o", scratch + "/hello-overlap", "--timings"],
                         capture_output=True, text=True, close_fds=False).stderr
    out += subprocess.run(["true"], capture_output=True, text=True, close_fds=False).stdout
    low = re.search(r"^  lower \(all roots \+ instances\).*?([\d.]+) ms", out, re.M)
    chk = re.search(r"^  type check \(T4\).*?([\d.]+) ms", out, re.M)
    return float(low.group(1)), float(chk.group(1))


for r in range(rounds):
    for name, cmd in loads.items():
        p = None
        if cmd:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, close_fds=False)
            while True:
                line = p.stdout.readline()
                if not line or line.strip() == "ready":
                    break
            time.sleep(0.5)
        try:
            low, chk = build()
        finally:
            if p:
                p.terminate()
                p.wait()
        res[name]["lower"].append(low)
        res[name]["check"].append(chk)
        print(f"round {r} {name}: lower {low:.1f} ms, check {chk:.1f} ms", flush=True)

for name in loads:
    lo, ch = res[name]["lower"], res[name]["check"]
    print(f"{name:>5}: lower median {statistics.median(lo):.1f} ms (min {min(lo):.1f}), check median "
          f"{statistics.median(ch):.1f} ms (min {min(ch):.1f}), {len(lo)} builds")
