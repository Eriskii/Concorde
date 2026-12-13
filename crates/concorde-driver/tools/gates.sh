#!/usr/bin/env bash
# gates.sh: the checks every change must pass before it merges (docs/AGENTS.md, "Quality bar"), on known inputs only.
#
#   crates/concorde-driver/tools/gates.sh [OUT]    OUT: scratch directory (default target/gates)
#
# Builds the driver, check and front examples, then runs M1-M8, M10 (several crates), M11 (test programs built with
# `--test`), the fuzzer's fixed seeds and the Cargo corpus's gate set (real crates, `cargo build` with Concorde as `$RUSTC`), the std hello (two builds byte-identical, the program's output), the oracle check and the front digest. Stops before anything touches the GPU if the tripwire is
# set, and after any step that sets it. Prints one summary line per gate; the full logs stay in OUT.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${1:-$ROOT/target/gates}"
TRIP="${TMPDIR:-/tmp/}concorde-gpu.tripped"
ORACLE="${CONCORDE_GATES_ORACLE:-/Users/eris/Documents/Programming/Projects/Concorde/target/oracle}"
mkdir -p "$OUT"
cd "$ROOT"
if ! command -v cargo >/dev/null 2>&1; then
    PATH="$(dirname "$(rustup which cargo)"):$PATH"
    export PATH
fi

tripped() {
    if [ -e "$TRIP" ]; then
        echo "gates: GPU tripwire set ($TRIP): stopping, no GPU work" >&2
        exit 3
    fi
}

echo "gates: building" >&2
CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo build --release -q -p concorde-driver --bins &&
    CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo build --release -q -p concorde-check --example check &&
    CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo build --release -q -p concorde-front --example front_timing ||
    { echo "gates: build failed" >&2; exit 1; }

fail=0
for set in m1 m2 m3 m4 m5 m6 m7 m8 m10 m11 m12; do
    tripped
    python3 crates/concorde-driver/tests/run_m1.py --set "$set" --out "$OUT/$set" >"$OUT/$set.log" 2>&1
    line=$(grep -E '^passed [0-9]+ / [0-9]+' "$OUT/$set.log" | tail -1)
    # Builds retried after dying at launch (`run_m1.py`): rare since the boot race was fixed (race, 2026-12-13), so
    # shown: a retried crash could hide a real one.
    retried=$(grep -c 'died at launch' "$OUT/$set.log")
    echo "$set: ${line:-no summary line (see $OUT/$set.log)} $(grep -E '^  FAIL' "$OUT/$set.log" | awk '{print $2}' | tr '\n' ' ')$([ "$retried" -gt 0 ] && echo "($retried launch retries)")"
    echo "$line" | awk '{exit !($1 == "passed" && $2 == $4)}' || fail=1
done

tripped
# Real crates through Cargo, Concorde as `$RUSTC`, against rustc's builds of the same programs (`tools/cargo_corpus.py`;
# the `gate` set, its target directories removed after each program).
python3 crates/concorde-driver/tools/cargo_corpus.py --set gate --out "$OUT/cargo" >"$OUT/cargo.log" 2>&1
line=$(grep -E '^passed [0-9]+ / [0-9]+' "$OUT/cargo.log" | tail -1)
echo "cargo: ${line:-no summary line (see $OUT/cargo.log)} $(grep -E '^  FAIL' "$OUT/cargo.log" | awk '{print $2}' | tr '\n' ' ')"
echo "$line" | awk '{exit !($1 == "passed" && $2 == $4)}' || fail=1

tripped
# Differential fuzzing (`tools/fuzz`, docs/LOWER.md "Differential fuzzing"): generated programs of fixed seeds (moves,
# drops, coercions, inference, closures, patterns, panics) built by rustc and Concorde, stdout, exit status and stderr
# compared. A changed `gen.py` changes the programs: check the seeds again then.
rm -rf "$OUT/fuzz"
fz=$(python3 crates/concorde-driver/tools/fuzz/fuzz.py --seeds 5024:5048 --jobs 4 --quiet --out "$OUT/fuzz" 2>&1 | tail -1)
echo "${fz:-fuzz: no summary line (see $OUT/fuzz)}"
case "$fz" in *"no mismatches"*) ;; *) fail=1 ;; esac

tripped
hello="$ROOT/examples/hello_m3.rs"
# Same file name in two directories: the name is part of the signature.
mkdir -p "$OUT/a" "$OUT/b"
a="$OUT/a/hello" b="$OUT/b/hello"
hfail=0
target/release/concorde build "$hello" -o "$a" --timings >"$OUT/hello.log" 2>&1 &&
    target/release/concorde build "$hello" -o "$b" >>"$OUT/hello.log" 2>&1 || hfail=1
# A third build on 4 threads (the same path: the root file's name is part of the panic locations, as in rustc).
mkdir -p "$OUT/t4"
CONCORDE_THREADS=4 target/release/concorde build "$hello" -o "$OUT/t4/hello" >>"$OUT/hello.log" 2>&1 || hfail=1
# (`hfail`: only the hello builds; an earlier gate's failure must not read as different builds.)
if [ "$hfail" = 0 ] && cmp -s "$a" "$b" && cmp -s "$a" "$OUT/t4/hello"; then same="identical (also on 4 threads)"; else same=DIFFERENT; fail=1; fi
printf 'hello: builds %s, runs: %s, %s\n' "$same" "$(python3 -c "import subprocess,sys;p=subprocess.run([sys.argv[1]],capture_output=True,close_fds=False);print(repr(p.stdout.decode()), 'exit', p.returncode)" "$a")" \
    "$(grep -E '^total|total ' "$OUT/hello.log" | head -1)"

# Stage times of the first build (noisy under load; for spotting a stage that jumps, as tables did 8 -> 27 ms once).
stages=$(awk '/^  front \(/{f=$(NF-1)} /^  tables /{t=$(NF-1)} /^  bodies: /{b=$(NF-1)} /^  type check/{c=$(NF-1)} /^  lower \(/{l=$(NF-1)} /^  codegen/{g=$(NF-1)} END{printf "front %s | tables %s | bodies %s | check %s | lower %s | codegen %s", f, t, b, c, l, g}' "$OUT/hello.log" | sed 's/ms//g')
echo "stages (ms): $stages$(grep -q 'holds the GPU lock' "$OUT/hello.log" && echo ' (waited for the GPU lock: the front includes the wait)')"

tripped
# Determinism beyond the hello builds (`tools/determinism.py`): two programs that once built differently, four builds
# each on 16, 4, 1 and the default threads, executables and stage hashes (`CONCORDE_BODY_HASH`) compared; std hello's
# check (the env table handed over at different moments) and lowering (16 and 4 shards) repeated in one process with
# random pauses where threads hand work over (`CONCORDE_CHAOS`); the front repeated in one process. One result each.
dt=$(python3 crates/concorde-driver/tools/determinism.py --set m4 --only f12_lub,f34_discr --runs 4 --jobs 2 \
    --threads 16,4,1,0 --out "$OUT/det" 2>&1 | tail -1 | sed -E 's/^determinism: //; s/ \(out: .*//')
mkdir -p "$OUT/rep"
rep=$(CONCORDE_CHAOS=200 CONCORDE_CHECK_REPEAT=3,16,3 CONCORDE_LOWER_REPEAT=2,16,4 target/release/concorde build \
    "$hello" -o "$OUT/rep/hello" 2>&1 | grep -E 'distinct hashes' | sed -E 's/^\[lower repeat\] .*runs, /lower: /; s/^\[repeat beside\] /check: /' |
    tr '\n' ' ')
frep=$(target/release/examples/front_timing --bodies --defer --repeat 6 2>&1 | grep -E '^repeat:')
echo "determinism: builds: ${dt:-no summary line (see $OUT/det)} | repeats: ${rep:-none} | front ${frep:-none}"
case "$dt" in "0 of "*) ;; *) fail=1 ;; esac
case "$rep" in *"check: 1 distinct"*"lower: 1 distinct"*) ;; *) fail=1 ;; esac
case "$frep" in *" 1 distinct"*) ;; *) fail=1 ;; esac

tripped
# The flat lowering path (off by default) against the lowerer, function by function: it must stay equal.
flat=$(CONCORDE_FLAT=check target/release/concorde build "$hello" -o "$OUT/flat-hello" 2>&1 | grep -E '^flat check:')
echo "flat: ${flat:-no flat check line}"

tripped
target/release/examples/check --max-nodes 400 --limit 100000 --threads 8 --oracle "core=$ORACLE/check-core" \
    --oracle "alloc=$ORACLE/check-alloc" --oracle "std=$ORACLE/check-std" >"$OUT/check.log" 2>&1
printf 'oracle: %s | %s | semantic %s\n' "$(grep -E '^bodies:' "$OUT/check.log")" \
    "$(grep -E '^  TOTAL' "$OUT/check.log" | awk '{print $(NF-3), $(NF-2)}')" \
    "$(grep SEMANTIC "$OUT/check.log" | awk -F: '{s+=$NF} END {print s+0}')"

tripped
# GPU kernels: no out-of-line call writes through a thread reference (a platform fault, docs/GPU-SAFETY.md), and the
# resolver gives the same results over 60 std runs.
gpu_tests=$(CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo test --release -q -p concorde-gpu --test call_conv -- --test-threads=1 2>&1 |
    grep -E '^test result' | tr '\n' ' ')
det=$(CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo test --release -q -p concorde-resolve --test determinism -- --test-threads=1 2>&1 |
    grep -E '^test result' | tr '\n' ' ')
# The codegen kernels against their CPU twin (rule 0), random IR and the unwind tables included.
cg=$(CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo test --release -q -p concorde-codegen --test cpu_twin --test unwind -- --test-threads=1 2>&1 |
    grep -E '^test result' | tr '\n' ' ')
# The parser kernels against their CPU ports (std's files, bodies, errors), and the reminder that a changed shader is
# ported (`cpu_sync`: the shaders' hashes; three agents changed shaders and ported them, but nobody ran these).
syn=$(CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo test --release -q -p concorde-syntax --test cpu_sync --test cpu_exact \
    --test cpu_bodies --test cpu_errors -- --test-threads=1 2>&1 | grep -E '^test result' | tr '\n' ' ')
# The type stage's binder kernel against its CPU twin on the std graph, the bare trait objects' header lowering, and the
# shorthand paths' trait refs against their CPU twin (a 20-argument crate).
ty=$(CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" cargo test --release -q -p concorde-ty --test binder --test bare_dyn --test shorthand \
    -- --test-threads=1 2>&1 | grep -E '^test result' | tr '\n' ' ')
echo "kernels: call_conv ${gpu_tests:-FAILED TO RUN} | resolver determinism ${det:-FAILED TO RUN} | codegen twin ${cg:-FAILED TO RUN} | parser twin ${syn:-FAILED TO RUN} | binder twin ${ty:-FAILED TO RUN}"
case "$gpu_tests$det$cg$syn$ty" in *FAILED*|*" 0 passed"*|"") fail=1 ;; esac

tripped
target/release/examples/front_timing --bodies --digest >"$OUT/digest.log" 2>&1
echo "digest: $(grep -E '^digest' "$OUT/digest.log" | shasum | cut -c1-16) (front_timing --digest lines hashed; see $OUT/digest.log)"
# Every program built by both compilers is 1-2 GB a run (gate runs filled the disk once): when every gate passed, only
# the logs stay, unless CONCORDE_GATES_KEEP is set.
if [ "$fail" = 0 ] && [ -z "${CONCORDE_GATES_KEEP:-}" ]; then
    for set in m1 m2 m3 m4 m5 m6 m7 m8 m10 m11 m12 cargo fuzz; do rm -rf "$OUT/$set"; done
    rm -rf "$OUT/a" "$OUT/b" "$OUT/t4" "$OUT/flat-hello" "$OUT/det" "$OUT/rep"
fi
tripped
exit "$fail"
