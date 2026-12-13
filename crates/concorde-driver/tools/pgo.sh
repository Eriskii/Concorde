#!/usr/bin/env bash
# pgo.sh: builds `concorde` with profile-guided optimization (docs/SPEED.md, "Speed round four").
#
#   crates/concorde-driver/tools/pgo.sh [OUT]    OUT: the optimized binary (default target/pgo/concorde)
#
# 1. builds an instrumented compiler (`-Cprofile-generate`) in target/pgo/gen;
# 2. trains it on known inputs: std hello twice, a `--test` build (M11) and an M4 program, each a whole std graph
#    (`CONCORDE_EXIT_RELEASE=0`: the process returns from `main`, so the profile runtime writes its counts at exit);
# 3. merges the counts with rustup's `llvm-profdata` (component llvm-tools) into target/pgo/concorde.profdata;
# 4. builds the compiler with `-Cprofile-use` in target/pgo/use and copies it to OUT.
#
# The optimized compiler gives the same output as the plain one (byte-identical std hello); only its speed differs. The
# plain `cargo build --release` (target/release/concorde, what gates.sh builds) is not touched. A profile goes stale as
# the code changes (functions whose control flow changed get no profile and are optimized as without it): rerun this
# after large merges. Stops before any GPU work if the tripwire is set.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PGO="$ROOT/target/pgo"
OUT="${1:-$PGO/concorde}"
TRIP="${TMPDIR:-/tmp/}concorde-gpu.tripped"
cd "$ROOT"
if ! command -v cargo >/dev/null 2>&1; then
    PATH="$(dirname "$(rustup which cargo)")":$PATH
    export PATH
fi
PROFDATA="$(dirname "$(rustup which rustc)")/../lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/llvm-profdata"
if [ ! -x "$PROFDATA" ]; then
    echo "pgo: llvm-profdata not found (rustup component add llvm-tools)" >&2
    exit 1
fi
tripped() {
    if [ -e "$TRIP" ]; then
        echo "pgo: GPU tripwire set ($TRIP): stopping, no GPU work" >&2
        exit 3
    fi
}

mkdir -p "$PGO"
rm -rf "$PGO/raw"
echo "pgo: instrumented build" >&2
CARGO_TARGET_DIR="$PGO/gen" RUSTFLAGS="-Cprofile-generate=$PGO/raw" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" \
    cargo build --release -q -p concorde-driver --bins

echo "pgo: training" >&2
gen="$PGO/gen/release/concorde"
tests="$ROOT/crates/concorde-driver/tests"
train() {
    tripped
    CONCORDE_EXIT_RELEASE=0 "$gen" build "$@" -o "$PGO/train-out" >/dev/null 2>&1 || {
        echo "pgo: training build failed: $*" >&2
        exit 1
    }
}
train "$ROOT/examples/hello_m3.rs"
train "$ROOT/examples/hello_m3.rs"
train "$tests/m11/t01_basic.rs" --test
train "$tests/m4/f03_dst_tail.rs"
tripped

echo "pgo: merging" >&2
"$PROFDATA" merge -o "$PGO/concorde.profdata" "$PGO/raw"

echo "pgo: optimized build" >&2
rm -f "$PGO/use/release/concorde"
CARGO_TARGET_DIR="$PGO/use" RUSTFLAGS="-Cprofile-use=$PGO/concorde.profdata" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" \
    cargo build --release -q -p concorde-driver --bins 2>&1 | grep -v 'partially ignored' >&2 || true
mkdir -p "$(dirname "$OUT")"
cp "$PGO/use/release/concorde" "$OUT"
echo "pgo: $OUT" >&2
