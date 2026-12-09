#!/usr/bin/env bash
# instances.sh: rustc's own trait-method resolution (`concorde-oracle --instances`) for the repo's example programs and
# for core, alloc and std. See "instances" in FORMAT.md.
#
#   crates/concorde-oracle/instances.sh                  everything below
#   crates/concorde-oracle/instances.sh --skip-std       hello + examples only (no core/alloc/std dumps)
#   crates/concorde-oracle/instances.sh --skip-examples  only core/alloc/std
#   crates/concorde-oracle/instances.sh --force          rebuild target/oracle/std-wp first
#
# 1. A WHOLE-PROGRAM std deps directory, target/oracle/std-wp (override CONCORDE_STD_WP): one `cargo build -v
#    -Zbuild-std=std,panic_unwind --target aarch64-apple-darwin` (debug profile, opt-level 0) of a hello world with
#    RUSTFLAGS="-Zcross-crate-inline-threshold=always -Zshare-generics=no", so every upstream fn has MIR and nothing is
#    exported (FORMAT.md, "Whole-program mono"). The oracle is run on a binary with the flags cargo printed for the
#    hello crate. Independent of target/oracle/std-deps (mkstd.sh), which is not touched; idempotent.
# 2. `--instances --items --oracle-line-col --oracle-walk=mono` on hello and on every single-file
#    examples/*.rs (not multi_crate) -> target/oracle/inst/<stem>/{instances,items}.txt.
# 3. `--instances --items --oracle-line-col --oracle-walk=bodies` on core, alloc, std with the flags the existing
#    recipes use (oracle_dir in concorde-expand/tests/oracle_expansions.rs, mkstd.sh dump_std; needs mkstd.sh's
#    target/oracle/std-deps, built here when missing) -> target/oracle/inst/{core,alloc,std}/{instances,items}.txt.
#
# Programs the oracle cannot compile are reported and skipped. target/oracle/inst/summary.txt has the record counts
# (calls, sels, projs and closures per corpus).
# The oracle is $CONCORDE_ORACLE (default target/release/concorde-oracle).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
ORACLE="${CONCORDE_ORACLE:-$ROOT/target/release/concorde-oracle}"
WP="${CONCORDE_STD_WP:-$ROOT/target/oracle/std-wp}"
OUT="${CONCORDE_INST_OUT:-$ROOT/target/oracle/inst}"
STD_DEPS="${CONCORDE_STD_DEPS:-$ROOT/target/oracle/std-deps}"
TARGET=aarch64-apple-darwin
DEPS="$WP/$TARGET/debug/deps"
STAMP="$WP/.instances-stamp"
BUILD_STD="std,panic_unwind"
WP_RUSTFLAGS="-Zcross-crate-inline-threshold=always -Zshare-generics=no"
# Every crate of the std dependency graph: exactly one rlib and one rmeta of each must exist.
CRATES="core alloc std compiler_builtins cfg_if hashbrown libc miniz_oxide object addr2line rustc_demangle std_detect
panic_abort panic_unwind unwind adler2 gimli memchr rustc_std_workspace_core rustc_std_workspace_alloc proc_macro
rustc_literal_escaper"

force=0 examples=1 std=1
for a in "$@"; do
    case "$a" in
        --force) force=1 ;;
        --skip-std) std=0 ;;
        --skip-examples) examples=0 ;;
        -h | --help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "instances.sh: unknown argument $a" >&2; exit 2 ;;
    esac
done

if ! command -v cargo >/dev/null 2>&1; then
    PATH="$(dirname "$(rustup which cargo)"):$PATH"
    export PATH
fi
[ -x "$ORACLE" ] || { echo "instances.sh: $ORACLE missing: RUSTC_BOOTSTRAP=1 cargo build --release -p concorde-oracle --features rustc" >&2; exit 1; }
SYSROOT="$(rustc --print sysroot)"
LIB="$SYSROOT/lib/rustlib/src/rust/library"
[ -f "$LIB/std/src/lib.rs" ] || { echo "instances.sh: no rust-src at $LIB (rustup component add rust-src)" >&2; exit 1; }

stamp_text() { printf '%s\nbuild-std=%s\n%s\n%s\n' "$(rustc -vV | grep -E '^(commit-hash|release)')" "$BUILD_STD" "$TARGET" "$WP_RUSTFLAGS"; }

complete() {
    [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$(stamp_text)" ] && [ -f "$WP/build.log" ] || return 1
    local c n ext
    for c in $CRATES; do
        for ext in rlib rmeta; do
            n=$(find "$DEPS" -maxdepth 1 -name "lib$c-*.$ext" 2>/dev/null | wc -l | tr -d ' ')
            [ "$n" = 1 ] || return 1
        done
    done
}

build_wp() {
    rm -rf "$WP"
    mkdir -p "$WP/hello/src"
    printf '[package]\nname = "hello"\nversion = "0.1.0"\nedition = "2024"\n[workspace]\n' >"$WP/hello/Cargo.toml"
    printf 'fn main() { println!("hello"); }\n' >"$WP/hello/src/main.rs"
    echo "instances.sh: building whole-program std ($BUILD_STD, $TARGET, debug) into $WP" >&2
    (
        cd "$WP/hello"
        env -u CARGO_ENCODED_RUSTFLAGS -u CARGO_BUILD_RUSTFLAGS RUSTC_BOOTSTRAP=1 RUSTFLAGS="$WP_RUSTFLAGS" \
            CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}" \
            cargo build "-Zbuild-std=$BUILD_STD" -v --target "$TARGET" --target-dir "$WP" >"$WP/build.log" 2>&1
    ) || { tail -20 "$WP/build.log" >&2; echo "instances.sh: the std build failed" >&2; exit 1; }
    stamp_text >"$STAMP"
    complete || { echo "instances.sh: the build left an incomplete or duplicated deps directory: $DEPS" >&2; exit 1; }
}

if [ "$force" = 1 ] || ! complete; then build_wp; else echo "instances.sh: $WP is complete (--force rebuilds)" >&2; fi

# The `rustc` line cargo printed for the hello BINARY; its `--extern` flags (noprelude,nounused:std=...rlib, ...)
# are reused as printed, the rest is written out below (what cargo adds that matters for the oracle).
BIN_LINE="$(grep -F -- '--crate-name hello ' "$WP/build.log" | grep -F -- '--crate-type bin' | tail -1)"
[ -n "$BIN_LINE" ] || { echo "instances.sh: no hello binary line in $WP/build.log" >&2; exit 1; }
for want in "$WP_RUSTFLAGS" 'noprelude,nounused:std='; do
    case "$BIN_LINE" in *"$want"*) ;; *) echo "instances.sh: cargo's hello line lacks '$want'" >&2; exit 1 ;; esac
done
WP_ARGS=(--target "$TARGET" -C embed-bitcode=no -C debuginfo=2 -C split-debuginfo=unpacked
    --check-cfg 'cfg(docsrs,test)' --check-cfg 'cfg(feature, values())' -L "dependency=$DEPS")
while IFS= read -r e; do
    if [ -n "$e" ]; then WP_ARGS+=(--extern "$e"); fi
done < <(printf '%s\n' "$BIN_LINE" | grep -o -- "--extern '[^']*'" | sed "s/^--extern '//; s/'\$//")
WP_ARGS+=(-Z unstable-options -Zcross-crate-inline-threshold=always -Zshare-generics=no)

mkdir -p "$OUT"
FAILED=()

# run_oracle NAME CWD [VAR=value...] -- ORACLE-AND-RUSTC-ARGS...: dumps into $OUT/NAME (cwd CWD), or reports the
# failure and skips. Of the oracle's stderr only the `concorde-oracle:` lines (timings, counts) are kept, as oracle.log.
run_oracle() {
    local name="$1" cwd="$2"
    shift 2
    local envs=()
    while [ "$1" != -- ]; do envs+=("$1"); shift; done
    shift
    local final="$OUT/$name" tmp="$OUT/$name.tmp.$$"
    rm -rf "$tmp"
    mkdir -p "$tmp"
    if (cd "$cwd" && env RUSTC_BOOTSTRAP=1 ${envs[@]+"${envs[@]}"} "$ORACLE" --oracle-out "$tmp" "$@") >"$tmp/stdout" 2>"$tmp/stderr"; then
        grep '^concorde-oracle:' "$tmp/stderr" >"$tmp/oracle.log" || true
        rm -f "$tmp/stdout" "$tmp/stderr"
        rm -rf "$final"
        mv "$tmp" "$final"
    else
        echo "instances.sh: SKIPPED $name: $(grep -m1 -E '^error' "$tmp/stderr" || tail -1 "$tmp/stderr")" >&2
        FAILED+=("$name")
        rm -rf "$tmp"
    fi
}

DUMPS=(--instances --items --oracle-line-col)

if [ "$examples" = 1 ]; then
    echo "instances.sh: hello + examples (--oracle-walk=mono)" >&2
    run_oracle hello "$WP/hello" -- "${DUMPS[@]}" --oracle-walk=mono \
        --crate-name hello --edition=2024 --crate-type=bin src/main.rs "${WP_ARGS[@]}"
    for f in "$ROOT"/examples/*.rs; do
        stem="$(basename "$f" .rs)"
        run_oracle "$stem" "$ROOT" -- "${DUMPS[@]}" --oracle-walk=mono \
            --crate-name "$stem" --edition=2024 --crate-type=bin "examples/$stem.rs" "${WP_ARGS[@]}"
    done
fi

if [ "$std" = 1 ]; then
    echo "instances.sh: core, alloc, std (--oracle-walk=bodies)" >&2
    "$HERE/mkstd.sh" >/dev/null
    SD="$STD_DEPS/$TARGET/release/deps"
    # The rmeta of a std crate in the mkstd.sh deps directory, as an absolute path.
    ext() { local f; f=$(find "$SD" -maxdepth 1 -name "lib$1-*.rmeta"); echo "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")"; }
    COMMON=(--crate-type lib -C embed-bitcode=no --check-cfg 'cfg(docsrs,test)' --target "$TARGET" -C strip=debuginfo
        -Z force-unstable-if-unmarked --cap-lints allow --check-cfg 'cfg(feature, values(any()))'
        --check-cfg 'cfg(no_global_oom_handling, no_rc, no_sync, backtrace_in_libstd)')
    BODIES=("${DUMPS[@]}" --oracle-walk=bodies)
    run_oracle core "$ROOT" -- "${BODIES[@]}" --crate-name core --edition=2024 "$LIB/core/src/lib.rs" "${COMMON[@]}"
    run_oracle alloc "$ROOT" -- "${BODIES[@]}" --crate-name alloc --edition=2024 "$LIB/alloc/src/lib.rs" "${COMMON[@]}" \
        --extern "priv:compiler_builtins=$(ext compiler_builtins)" --extern "core=$(ext core)" -Z unstable-options
    STD_ARGS=()
    for f in addr2line backtrace miniz_oxide object panic-unwind; do STD_ARGS+=(--cfg "feature=\"$f\""); done
    STD_ARGS+=(--cfg backtrace_in_libstd --extern "priv:compiler_builtins=$(ext compiler_builtins)")
    for n in addr2line alloc cfg_if core hashbrown libc miniz_oxide object panic_abort panic_unwind rustc_demangle \
        std_detect unwind; do
        STD_ARGS+=(--extern "$n=$(ext "$n")")
    done
    run_oracle std "$ROOT" STD_ENV_ARCH=aarch64 -- "${BODIES[@]}" --crate-name std --edition=2024 "$LIB/std/src/lib.rs" \
        "${COMMON[@]}" "${STD_ARGS[@]}" -Z unstable-options
fi

# Record counts per corpus.
{
    printf '%-44s %7s %7s %7s %8s %6s %6s %8s\n' corpus calls sels projs closures none error 'inst=-'
    for d in "$OUT"/*/; do
        [ -f "$d/instances.txt" ] || continue
        awk -F'\t' -v n="$(basename "$d")" '
            $1 == "call" { c++; if ($4 == "kind=none") no++; if ($4 == "kind=error") er++; if ($3 == "inst=-") nd++ }
            $1 == "sel" { s++ } $1 == "proj" { p++ } $1 == "closure" { cl++ }
            END { printf "%-44s %7d %7d %7d %8d %6d %6d %8d\n", n, c, s, p, cl, no, er, nd }' "$d/instances.txt"
    done
} >"$OUT/summary.txt"
cat "$OUT/summary.txt"
if [ "${#FAILED[@]}" -gt 0 ]; then echo "instances.sh: skipped (oracle failed): ${FAILED[*]}" >&2; fi
echo "output: $OUT"
