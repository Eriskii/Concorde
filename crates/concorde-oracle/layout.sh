#!/usr/bin/env bash
# layout.sh: rustc's own layouts (`concorde-oracle --layout`) for hello, every examples/*.rs (whole-program std, as
# instances.sh) and for core, alloc, std (their param-free ADTs, and with --oracle-layout-instantiate every generic ADT
# instantiated with a fixed set of types). See "layout" in FORMAT.md.
#
#   crates/concorde-oracle/layout.sh [--skip-std] [--skip-examples]
#
# Output: target/oracle/layout/<name>/layout.txt. Needs the whole-program std deps and, for core/alloc/std, mkstd.sh's
# deps: both are built by instances.sh / mkstd.sh when missing (instances.sh does the former with both skips).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
ORACLE="${CONCORDE_ORACLE:-$ROOT/target/release/concorde-oracle}"
WP="${CONCORDE_STD_WP:-$ROOT/target/oracle/std-wp}"
OUT="${CONCORDE_LAYOUT_OUT:-$ROOT/target/oracle/layout}"
STD_DEPS="${CONCORDE_STD_DEPS:-$ROOT/target/oracle/std-deps}"
TARGET=aarch64-apple-darwin
DEPS="$WP/$TARGET/debug/deps"
examples=1 std=1
for a in "$@"; do
    case "$a" in
        --skip-std) std=0 ;;
        --skip-examples) examples=0 ;;
        *) echo "layout.sh: unknown argument $a" >&2; exit 2 ;;
    esac
done
if ! command -v cargo >/dev/null 2>&1; then PATH="$(dirname "$(rustup which cargo)"):$PATH"; export PATH; fi
[ -x "$ORACLE" ] || { echo "layout.sh: $ORACLE missing" >&2; exit 1; }
[ -f "$WP/build.log" ] || "$HERE/instances.sh" --skip-std --skip-examples >/dev/null
SYSROOT="$(rustc --print sysroot)"
LIB="$SYSROOT/lib/rustlib/src/rust/library"
BIN_LINE="$(grep -F -- '--crate-name hello ' "$WP/build.log" | grep -F -- '--crate-type bin' | tail -1)"
WP_ARGS=(--target "$TARGET" -C embed-bitcode=no -C debuginfo=2 -C split-debuginfo=unpacked
    --check-cfg 'cfg(docsrs,test)' --check-cfg 'cfg(feature, values())' -L "dependency=$DEPS")
while IFS= read -r e; do
    if [ -n "$e" ]; then WP_ARGS+=(--extern "$e"); fi
done < <(printf '%s\n' "$BIN_LINE" | grep -o -- "--extern '[^']*'" | sed "s/^--extern '//; s/'\$//")
WP_ARGS+=(-Z unstable-options -Zcross-crate-inline-threshold=always -Zshare-generics=no)
mkdir -p "$OUT"
run_oracle() {
    local name="$1" cwd="$2"
    shift 2
    local envs=()
    while [ "$1" != -- ]; do envs+=("$1"); shift; done
    shift
    local tmp="$OUT/$name.tmp.$$"
    rm -rf "$tmp"; mkdir -p "$tmp"
    if (cd "$cwd" && env RUSTC_BOOTSTRAP=1 ${envs[@]+"${envs[@]}"} "$ORACLE" --layout --oracle-out "$tmp" "$@") >"$tmp/stdout" 2>"$tmp/stderr"; then
        grep '^concorde-oracle:' "$tmp/stderr" >"$tmp/oracle.log" || true
        rm -f "$tmp/stdout" "$tmp/stderr"; rm -rf "${OUT:?}/$name"; mv "$tmp" "$OUT/$name"
    else
        echo "layout.sh: SKIPPED $name: $(grep -m1 -E '^error' "$tmp/stderr" || tail -1 "$tmp/stderr")" >&2
        rm -rf "$tmp"
    fi
}
if [ "$examples" = 1 ]; then
    run_oracle hello "$WP/hello" -- --crate-name hello --edition=2024 --crate-type=bin src/main.rs "${WP_ARGS[@]}"
    for f in ${LAYOUT_ONLY:-"$ROOT"/examples/*.rs}; do
        stem="$(basename "$f" .rs)"
        run_oracle "$stem" "$ROOT" -- --crate-name "$stem" --edition=2024 --crate-type=bin "examples/$stem.rs" "${WP_ARGS[@]}"
    done
fi
if [ "$std" = 1 ]; then
    "$HERE/mkstd.sh" >/dev/null
    SD="$STD_DEPS/$TARGET/release/deps"
    ext() { local f; f=$(find "$SD" -maxdepth 1 -name "lib$1-*.rmeta"); echo "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")"; }
    COMMON=(--crate-type lib -C embed-bitcode=no --check-cfg 'cfg(docsrs,test)' --target "$TARGET" -C strip=debuginfo
        -Z force-unstable-if-unmarked --cap-lints allow --check-cfg 'cfg(feature, values(any()))'
        --check-cfg 'cfg(no_global_oom_handling, no_rc, no_sync, backtrace_in_libstd)')
    run_oracle core "$ROOT" -- --oracle-layout-instantiate --crate-name core --edition=2024 "$LIB/core/src/lib.rs" "${COMMON[@]}"
    run_oracle alloc "$ROOT" -- --oracle-layout-instantiate --crate-name alloc --edition=2024 "$LIB/alloc/src/lib.rs" "${COMMON[@]}" \
        --extern "priv:compiler_builtins=$(ext compiler_builtins)" --extern "core=$(ext core)" -Z unstable-options
    STD_ARGS=()
    for f in addr2line backtrace miniz_oxide object panic-unwind; do STD_ARGS+=(--cfg "feature=\"$f\""); done
    STD_ARGS+=(--cfg backtrace_in_libstd --extern "priv:compiler_builtins=$(ext compiler_builtins)")
    for n in addr2line alloc cfg_if core hashbrown libc miniz_oxide object panic_abort panic_unwind rustc_demangle \
        std_detect unwind; do
        STD_ARGS+=(--extern "$n=$(ext "$n")")
    done
    run_oracle std "$ROOT" STD_ENV_ARCH=aarch64 -- --oracle-layout-instantiate --crate-name std --edition=2024 "$LIB/std/src/lib.rs" \
        "${COMMON[@]}" "${STD_ARGS[@]}" -Z unstable-options
fi
for d in "$OUT"/*/; do [ -f "$d/layout.txt" ] && printf '%-44s %7d\n' "$(basename "$d")" "$(wc -l <"$d/layout.txt")"; done
