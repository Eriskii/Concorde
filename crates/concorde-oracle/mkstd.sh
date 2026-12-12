#!/usr/bin/env bash
# mkstd.sh: build the std dependency graph that `concorde-oracle` needs to dump `std`, and (optionally) the dump itself.
#
#   crates/concorde-oracle/mkstd.sh           build target/oracle/std-deps unless it is already complete (idempotent)
#   crates/concorde-oracle/mkstd.sh --force   delete target/oracle/std-deps and rebuild it
#   crates/concorde-oracle/mkstd.sh --dump    ... then run concorde-oracle on std into target/oracle/std
#                                         (the same command `oracle_dir("std")` in concorde-expand's
#                                         tests/oracle_expansions.rs builds; flags can be combined)
#   crates/concorde-oracle/mkstd.sh --check   ... then dump items + typeck of core, alloc and std into
#                                         target/oracle/check-{core,alloc,std} (what concorde-check's
#                                         `check` example compares against; CPU only, a few minutes)
#
# The deps directory is `$CONCORDE_STD_DEPS` (default target/oracle/std-deps) and is a cargo target directory of ONE
# `-Zbuild-std=std,panic_unwind` build of a hello world, so its `aarch64-apple-darwin/release/deps` holds exactly one
# `.rlib`/`.rmeta` per std crate, all from the same build (consistent crate hashes). Nothing else may write there.
# Its rmetas are what `concorde-oracle --extern name=...rmeta` is pointed at. See "std recipe" in FORMAT.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${CONCORDE_STD_DEPS:-$ROOT/target/oracle/std-deps}"
TARGET=aarch64-apple-darwin
DEPS="$OUT/$TARGET/release/deps"
STAMP="$OUT/.mkstd-stamp"
BUILD_STD="std,panic_unwind"
ORACLE="$ROOT/target/release/concorde-oracle"

force=0
dump=0
check=0
for a in "$@"; do
    case "$a" in
        --force) force=1 ;;
        --dump) dump=1 ;;
        --check) check=1 ;;
        -h | --help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "mkstd.sh: unknown argument $a" >&2; exit 2 ;;
    esac
done

if ! command -v cargo >/dev/null 2>&1; then
    PATH="$(dirname "$(rustup which cargo)"):$PATH"
    export PATH
fi
SYSROOT="$(rustc --print sysroot)"
LIB="$SYSROOT/lib/rustlib/src/rust/library"
[ -f "$LIB/std/src/lib.rs" ] || { echo "mkstd.sh: no rust-src at $LIB (rustup component add rust-src)" >&2; exit 1; }

# Every crate concorde-oracle's std invocation names with --extern, plus what those crates depend on in turn (rustc looks
# those up by hash in the -L search paths, see FORMAT.md).
CRATES="core alloc std compiler_builtins cfg_if hashbrown libc miniz_oxide object addr2line rustc_demangle std_detect
panic_abort panic_unwind unwind adler2 gimli memchr rustc_std_workspace_core rustc_std_workspace_alloc"

# What the build depends on: the compiler and the crate set. A different toolchain rebuilds.
stamp_text() { printf '%s\nbuild-std=%s\n%s\n' "$(rustc -vV | grep -E '^(commit-hash|release)')" "$BUILD_STD" "$TARGET"; }

# Exactly one rlib and one rmeta of every crate (complete, no stale duplicates).
complete() {
    [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$(stamp_text)" ] || return 1
    local c n
    for c in $CRATES; do
        for ext in rlib rmeta; do
            n=$(find "$DEPS" -maxdepth 1 -name "lib$c-*.$ext" 2>/dev/null | wc -l | tr -d ' ')
            [ "$n" = 1 ] || return 1
        done
    done
}

build() {
    rm -rf "$OUT"
    mkdir -p "$OUT/hello/src"
    printf '[package]\nname = "hello"\nversion = "0.1.0"\nedition = "2024"\n[workspace]\n' >"$OUT/hello/Cargo.toml"
    printf 'fn main() { println!("hello"); }\n' >"$OUT/hello/src/main.rs"
    echo "mkstd.sh: building std ($BUILD_STD, $TARGET, release) into $OUT" >&2
    (
        cd "$OUT/hello"
        # No RUSTFLAGS: the graph must be the plain one (the oracle documents the whole-program variant separately).
        env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS -u CARGO_BUILD_RUSTFLAGS RUSTC_BOOTSTRAP=1 \
            CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}" \
            cargo build --release "-Zbuild-std=$BUILD_STD" --target "$TARGET" --target-dir "$OUT" -q
    )
    stamp_text >"$STAMP"
    complete || { echo "mkstd.sh: the build left an incomplete or duplicated deps directory: $DEPS" >&2; exit 1; }
}

if [ "$force" = 1 ] || ! complete; then
    build
else
    echo "mkstd.sh: $OUT is complete (use --force to rebuild)" >&2
fi
echo "deps: $DEPS"

# The rmeta of a crate, as an absolute path.
ext() { local f; f=$(find "$DEPS" -maxdepth 1 -name "lib$1-*.rmeta"); cd "$(dirname "$f")" && echo "$PWD/$(basename "$f")"; }

# dump NAME OUTDIR ORACLE-FLAGS...: run concorde-oracle on library crate NAME (core, alloc or std) the way
# `-Zbuild-std` drives rustc, into OUTDIR (written to a temporary directory first, so a failure leaves no partial dump).
dump() {
    [ -x "$ORACLE" ] || { echo "mkstd.sh: $ORACLE missing: RUSTC_BOOTSTRAP=1 cargo build --release -p concorde-oracle --features rustc" >&2; exit 1; }
    local name="$1" final="$2" tmp n
    shift 2
    tmp="$final.tmp.$$"
    rm -rf "$tmp"
    mkdir -p "$tmp"
    local args=("$@" --oracle-out "$tmp"
        --crate-name "$name" --edition=2024 "$LIB/$name/src/lib.rs"
        --crate-type lib -C embed-bitcode=no --check-cfg 'cfg(docsrs,test)'
        --target "$TARGET" -C strip=debuginfo -Z force-unstable-if-unmarked --cap-lints allow
        --check-cfg 'cfg(feature, values(any()))'
        --check-cfg 'cfg(no_global_oom_handling, no_rc, no_sync, backtrace_in_libstd)')
    case "$name" in
        core) ;;
        alloc)
            args+=(--extern "priv:compiler_builtins=$(ext compiler_builtins)" --extern "core=$(ext core)" -Z unstable-options)
            ;;
        std)
            for f in addr2line backtrace miniz_oxide object panic-unwind; do args+=(--cfg "feature=\"$f\""); done
            args+=(--cfg backtrace_in_libstd --extern "priv:compiler_builtins=$(ext compiler_builtins)")
            for n in addr2line alloc cfg_if core hashbrown libc miniz_oxide object panic_abort panic_unwind \
                rustc_demangle std_detect unwind; do
                args+=(--extern "$n=$(ext "$n")")
            done
            args+=(-Z unstable-options)
            ;;
    esac
    if ! (cd "$ROOT" && STD_ENV_ARCH=aarch64 RUSTC_BOOTSTRAP=1 "$ORACLE" "${args[@]}"); then
        rm -rf "$tmp"
        echo "mkstd.sh: concorde-oracle failed on $name" >&2
        exit 1
    fi
    rm -rf "$final"
    mv "$tmp" "$final"
    wc -l "$final"/*.txt
}

if [ "$dump" = 1 ]; then dump std "$ROOT/target/oracle/std" --items --expansions --oracle-expand all; fi
if [ "$check" = 1 ]; then
    for c in core alloc std; do dump "$c" "$ROOT/target/oracle/check-$c" --items --typeck; done
fi
