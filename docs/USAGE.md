# Concorde User Guide & CLI Reference

Concorde is a standalone, GPU-accelerated Rust compiler for Apple Silicon macOS (`aarch64-apple-darwin`). It compiles the entire crate graph — `core`, `alloc`, `std`, every Cargo dependency, and your crate — from source into signed native executables, shared libraries (`cdylib`), and static archives (`staticlib`) with zero external linker (`ld64`/`lld`) and zero LLVM dependency.

---

## 1. Installation & Portable Sysroot Discovery

### Prerequisites

Concorde compiles Rust's standard library from source on every build. You need:

- **Apple Silicon Mac** running macOS 14+ (M1 / M2 / M3 / M4 / M5 / M6, 8 GB RAM and up).
- **Rust standard library sources (`rust-src`)**:
  ```bash
  rustup component add rust-src
  ```
- **Cargo** (for Cargo project workflows) — installed automatically with `rustup`.

### Building from source

```bash
git clone https://github.com/Eriskii/Concorde.git
cd Concorde
cargo build --release -p concorde-driver
```

This produces `target/release/concorde` (and you can install it onto your `$PATH`, e.g. `/usr/local/bin/concorde` or `~/.cargo/bin/concorde`).

To build a standalone **self-hosted** compiler (Concorde compiling itself):

```bash
CONCORDE_UNITS=all ./target/release/concorde cargo build --release -p concorde-driver
```

### Standalone portable distribution & 5-tier sysroot discovery

Concorde locates `lib/rustlib/src/rust/library` via a **zero-spawn, pure-`stat` 5-tier discovery chain** (`< 0.01 ms`, zero subprocesses on the normal path):

1. **`--sysroot <dir>`** CLI flag (highest priority).
2. **`$CONCORDE_SYSROOT`** environment variable.
3. **Standalone release bundle** relative to the `concorde` binary:
   - `<exe_dir>/../lib/rustlib/src/rust/library` (standard `bin/concorde` + `lib/rustlib/...` tarball layout)
   - `<exe_dir>/lib/rustlib/src/rust/library`
4. **Pure-`stat` `$RUSTUP_HOME` probe** (defaults to `$HOME/.rustup`):
   - `$RUSTUP_TOOLCHAIN` under `$RUSTUP_HOME/toolchains/`
   - `default_toolchain = "..."` parsed directly from `$RUSTUP_HOME/settings.toml`
   - Fallback scan of `$RUSTUP_HOME/toolchains/*` (preferring `stable*`) if the default toolchain lacks `rust-src`
5. **Cold fallback** (only if all `stat` probes miss): compile-time `CONCORDE_SYSROOT` hint, then spawning `rustc --print sysroot`.

To ship Concorde as a **completely portable standalone tarball** that works even without `rustup` installed:

```text
concorde-1.0/
├── bin/
│   └── concorde
└── lib/
    └── rustlib/
        └── src/
            └── rust/
                └── library/   # copied from $(rustc --print sysroot)/lib/rustlib/src/rust/library
```

Run `concorde --print sysroot` to verify which sysroot Concorde resolved.

---

## 2. Everyday Cargo Workflows

### Using `concorde cargo` (recommended)

`concorde cargo <args...>` sets `RUSTC` to the running `concorde` binary and `exec`s `cargo` in place with zero wrapper overhead:

```bash
concorde cargo build                      # debug build (with Concorde's aggressive -O0 defaults)
concorde cargo build --release            # release build (-O3)
concorde cargo check                      # fast front + typeck + NLL borrowck (skips lowering & codegen)
concorde cargo test --lib --tests --bins  # compile and run #[test] suites (skips rustdoc doctests)
concorde cargo run -- arg1 arg2           # build and execute your binary
```

### Using `RUSTC` directly

Concorde is a drop-in `rustc` frontend (`rustc 1.99.1` compatible CLI):

```bash
RUSTC=/path/to/concorde cargo build
RUSTC=/path/to/concorde cargo check
RUSTC=/path/to/concorde cargo test --lib --tests --bins
RUSTC=/path/to/concorde cargo run
```

### How Cargo builds work under Concorde

- **Library dependencies (`rlib` / `lib`) are manifest-only for maximum multi-crate speed**: Each dependency crate — and `cargo build --lib` on a library crate — writes a lightweight `concorde-lib 1` manifest + `.d` dep-info in ~5 ms with **no GPU boot** and does not type-check or compile the library on its own. Cargo pipelines dependent crates immediately via `--json=artifacts`. To type-check and borrow-check library code directly, run **`concorde cargo check --lib`** or build a binary / `--test` target that links it.
- **Doctests (`cargo test`)**: Plain `cargo test` also invokes `rustdoc --test`, which tries to parse Concorde's text `concorde-lib 1` `.rlib` manifests as binary LLVM/rustc metadata and fails. Pass **`cargo test --lib --tests --bins`** (or `--test <name>`) to run unit, integration, and binary test harnesses cleanly.
- **Whole-world final build**: The final binary, test harness, `cdylib`, or `staticlib` compiles the entire linked crate graph (`std` + all dependencies + your crate) together in unified CPU+GPU memory.
- **Fast `cargo check`**: When Cargo passes `--emit=metadata` without `link`, Concorde runs the full front end, type checker, and default-ON NLL borrow checker (emitting rich source-span caret or JSON diagnostics) and stops before lowering and codegen — skipping GPU codegen shader boot completely.
- **Build scripts (`build.rs`)**: Automatically detected (`--crate-name build_script_build` under Cargo), built with `opt_mode::FAST` + stripped symbols and adaptive thread caps (`4..=8` threads) so concurrent build scripts saturate the chip without thread thrashing. Override with explicit `-C opt-level=...` or `-C strip=none`.
- **Proc macros (`#[derive(...)]`, attributes, function-like macros)**: Automatically compiled in a **shared-world** macro host (`std` loaded, parsed, checked, and lowered once for both host and program) and executed in parallel across `CONCORDE_PM_HOSTS` worker processes (default: `clamp(cpu_threads, 1, 16)`) with deterministic output ordering.

---

## 3. Direct CLI Commands & Flag Reference

### Subcommands

| Command | Description |
| --- | --- |
| `concorde --help` / `-h` / `help` | Print CLI usage immediately with **zero GPU boot** (also works on subcommands, e.g. `concorde build --help`). |
| `concorde build <file.rs> [flags]` | Compile a Rust file into a native executable (`bin`), shared library (`cdylib`), static library (`staticlib`), or library manifest (`rlib`/`lib`). NLL borrow checking is **enabled by default** (`CONCORDE_BORROWCK=on`). |
| `concorde check <file.rs> [flags]` | Run full front end + type checking + NLL borrow checking with zero lowering or codegen. |
| `concorde cargo <cargo-args...>` | Set `RUSTC=<this concorde>` and `exec` `cargo` with all forwarded arguments. |
| `concorde --chip-test [file.rs] [-o report.txt \| --out report.txt] [--no-cross]` | Hardware & fastpath diagnostic harness (aliases `concorde chip-test`, `--chip-test=report.txt`): probes CPU/Metal/SIMD micro-parity and runs an isolated 14-probe fastpath & cross-target matrix, writing a self-contained debug report file. |
| `concorde scoreboard [file.rs] [-o out]` | Diagnostic benchmark mode (`--timings`, keeps going past errors; builds a `std` hello world if `file.rs` is omitted). |
| `concorde [rustc] <rustc-args...>` | Full `rustc`-compatible invocation mode (automatically selected whenever the first argument is not one of the subcommands above). |

### Common CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `-o <path>` | `a.out` / `lib<name>.{dylib,so,a}` | Output file path. |
| `--out-dir <dir>` | *(current dir)* | Output directory for `rustc`/Cargo mode. |
| `--target <triple>` | `aarch64-apple-darwin` | Target triple (see [Section 5](#5-cross-compilation-all-7-targets) for all 7 supported triples). |
| `--sysroot <dir>` | auto-discovered | Override sysroot directory containing `lib/rustlib/src/rust/library`. |
| `--edition <year>` | `2021` (`build`) / `2015` (`rustc`) | Rust edition (`2015`, `2018`, `2021`, `2024`). |
| `--crate-name <name>` | file stem | Set the crate name. |
| `--crate-type <type>` | `bin` | `bin`, `rlib`, `lib`, `proc-macro`, `cdylib`, `staticlib`. |
| `--cfg <spec>` | — | Enable a `#[cfg(...)]` flag (`foo` or `feature="serde"`). Repeatable. |
| `--extern <name>[=<path>]` | — | Link an external crate manifest (`libfoo.rlib`). Repeatable. |
| `-L [kind=]<dir>` | — | Add library search path (`native=`, `dependency=`, `framework=`, or plain dir). |
| `-l [kind=]<name>` | — | Link a native library (`dylib=z`, `static=foo`, `framework=Metal`). |
| `--test` | off | Compile the crate as a `libtest` harness executable. |
| `--timings` | off | Print per-stage wall-clock timing breakdown (front, tables, check, borrowck, lower, codegen). |
| `--error-format=<fmt>` | `human` | Diagnostic format: `human` (caret source spans) or `json` (rustc/Cargo JSON diagnostics). |
| `--units <spec>` | auto-detected | Pin hardware capabilities (CPU/GPU/NEON/CRC/AES/threads; see [Section 4](#4-hardware-capabilities--units)). |
| `--fast` | off | Raw iteration floor (`-C opt-level=fast`): full typeck + NLL borrowck, skips optional passes, auto-strips local symbols. |
| `--no-borrowck` | off | Opt out of default-ON NLL borrow checking (`CONCORDE_BORROWCK=off`) for unchecked rapid prototyping (independent of `--fast`). |
| `--dump-ir` | off | Dump lowered codegen IR before machine-code emission. |
| `--remap-path-prefix <from>=<to>` | — | Remap source file paths in diagnostics and `#[track_caller]` locations. |

### Optimization & Codegen (`-O` / `-C`) Flags

| Flag | `debug_assertions` / `overflow_checks` | Local Symbols | Behavior |
| --- | --- | --- | --- |
| `--fast` / `-C opt-level=fast` | ON | Stripped* | Fastest raw iteration floor; full typeck + NLL borrowck; skips peephole/ICF/VFE/inlining. |
| *(default)* / `-O0` / `-C opt-level=0` | ON | Kept | **Aggressive Default**: register-cached direct stencils, safe IR ICF, VFE, `nounwind` LSDA pruning, frameless leaves (`<= 0 ms` compile tax). |
| `-O1` / `-C opt-level=1` | OFF | Kept | Default passes + Tier-2 `#[inline]` + small cross-crate auto-inlining. |
| `-O2` / `-C opt-level=2` | OFF | Kept | Default passes + Tier-3 multi-level `#[inline]` + cross-crate auto-inlining. |
| `-O` / `-O3` / `-C opt-level=3` | OFF | Kept | Full release optimization + closed-world devirtualization/specialization. |
| `-Os` / `-C opt-level=s` | OFF | Kept | Size-capped inlining + VFE + ICF + frameless leaves. |
| `-Oz` / `-C opt-level=z` | OFF | Stripped* | Size-capped passes + automatic local symbol-table stripping (`-24%` to `-41%` binary size). |
| `-O4..250` / `-C opt-level=max` | OFF | Kept | Intense/search-budget tier (maps cleanly to `-O3` policy today; see [OUTPUT-OPTS.md](OUTPUT-OPTS.md)). |

The optimizer (`concorde-opt`) runs from `-O1` up on every ARM64 and x86-64 target, for programs, `--test`, `cdylib` and
Mach-O `staticlib` output. Two cases still get unoptimized machine code: ELF static libraries (`.a`), and functions of an
ELF shared library (`.so`) that use thread-locals. Proc macros and build scripts skip the optimizer on purpose.

\* Override symbol stripping in any mode with `-C strip=symbols` (force strip) or `-C strip=none` (keep symbols).

Other supported `-C` options:
- `-C panic=unwind` | `-C panic=abort` (default: `unwind` on Darwin/Linux, `abort` on `aarch64-unknown-none`)
- `-C debug-assertions=y|n`, `-C overflow-checks=y|n`
- `-C strip=symbols|true|none|false|debuginfo`
- `-C target-feature=+crt-static` (emit zero-`PT_INTERP` static ELF / static-PIE for `#![no_std]` / zero-import Linux binaries; `std` `*-unknown-linux-musl` targets emit dynamically linked binaries in v1.0)
- `-C metadata=<hash>`, `-C extra-filename=<suffix>`

---

## 4. Hardware Capabilities & `--units`

At startup, Concorde probes your Apple Silicon chip via `concorde_cpu::Capabilities::discover()` (core count, Metal GPU availability, NEON, ARMv8 CRC32, AES/SHA hardware instructions) and scales worker pools and Metal dispatches automatically from an **8 GB M1 MacBook Air** up to an **M-Max / M-Ultra** workstation.

Override or pin hardware units with `--units <spec>` or the `CONCORDE_UNITS=<spec>` environment variable (comma-separated tokens, parsed left-to-right):

| Token | Effect |
| --- | --- |
| `all` | Enable all auto-detected CPU cores, SIMD/crypto extensions, and Metal GPU. |
| `cpu` | **CPU-only back-end/check mode**: disables optional GPU stages (body-parse, co-lexing, `co_check`, lower merge, codegen, and boot-time shader prewarm; borrowck is already CPU-only). **v1.0 note:** a Metal GPU is still required for front-end name resolution and type collection (`concorde-resolve` / `concorde-ty`). |
| `cpu:<N>` | Same as `cpu`, pinned to `<N>` worker threads (e.g. `--units cpu:8`). |
| `gpu` / `metal` | Enable Metal GPU acceleration across all GPU-capable stages. |
| `no-gpu` / `no-metal` | Same optional-GPU disable as `cpu` while keeping all other auto-detected CPU SIMD/crypto features (front-end resolve/type collection still uses Metal in v1.0). |
| `neon` / `no-neon` | Enable / disable ARM64 NEON SIMD fast paths (lexer, newline scan). |
| `crc` / `crc32` / `no-crc` | Enable / disable hardware CRC32 hashing fast paths. |
| `aes` / `no-aes` | Enable / disable hardware AES/SHA acceleration. |
| `threads=<N>` / `threads:<N>` | Pin worker thread count to `<N>` (keeps GPU enabled unless `cpu`/`no-gpu` is also set). |

### Examples

```bash
# Run codegen, type checking, body-parse, and borrowck CPU-only (front-end resolve/type lowering still uses Metal)
concorde build main.rs --units cpu -o app
concorde build main.rs --units no-gpu -o app

# Cap CPU threads to 6 while keeping Metal GPU active (great on 8 GB / thermally constrained laptops)
CONCORDE_UNITS=gpu,threads=6 concorde cargo build --release

# Deterministic single-threaded CPU-only back-end/check build
concorde build main.rs --units cpu:1 -o app
```

When `--units` / `CONCORDE_UNITS` pins a thread count, Concorde uses that exact count; otherwise it defaults to `clamp(cpu_threads - 2, 1, 16)` (leaving two cores for the driver and ADT table threads). Output binaries are **byte-identical** regardless of thread count or CPU vs. GPU execution.

---

## 5. Cross-Compilation (All 7 Targets)

Every Concorde binary on Apple Silicon ships with **all 7 Concorde 1.0 target backends built in** — no extra `rustup target add` downloads, no cross-linkers (`ld.lld` / `aarch64-linux-gnu-gcc`), and no Docker required to emit target executables or libraries.

### Supported Target Triples

| Target Triple | Arch | Format | Default Panic | Default Output |
| --- | --- | --- | --- | --- |
| `aarch64-apple-darwin` *(host)* | ARM64 | Mach-O 64 (ad-hoc signed) | `unwind` | Native Apple Silicon binary / `.dylib` / `.a` |
| `x86_64-apple-darwin` | x86-64 | Mach-O 64 (ad-hoc signed) | `unwind` | Intel Mac / Rosetta 2 binary / `.dylib` / `.a` |
| `aarch64-unknown-linux-gnu` | ARM64 | ELF64 (`ld-linux-aarch64.so.1`) | `unwind` | Linux ARM64 glibc binary / `.so` / `.a` |
| `aarch64-unknown-linux-musl` | ARM64 | ELF64 (`ld-musl-aarch64.so.1`) | aborts (see below) | Linux ARM64 musl binary / `.so` / `.a` |
| `aarch64-unknown-none` | ARM64 | ELF64 (`ET_EXEC`, `no_std`) | `abort` | Bare-metal ARM64 ELF kernel / firmware |
| `x86_64-unknown-linux-gnu` | x86-64 | ELF64 (`ld-linux-x86-64.so.2`) | `unwind` | Linux x86-64 glibc binary / `.so` / `.a` |
| `x86_64-unknown-linux-musl` | x86-64 | ELF64 (`ld-musl-x86_64.so.1`) | aborts (see below) | Linux x86-64 musl binary / `.so` / `.a` |

List all targets at any time with:

```bash
concorde --print target-list
```

### Cross-compiling executables

```bash
# Intel macOS (runs directly on Apple Silicon under Rosetta 2!)
concorde build main.rs --target x86_64-apple-darwin -o app-x86_64-macos
./app-x86_64-macos

# Linux ARM64 & x86-64 (glibc or musl)
concorde build main.rs --target aarch64-unknown-linux-gnu -o app-linux-arm64
concorde build main.rs --target x86_64-unknown-linux-gnu -o app-linux-x86_64
concorde build main.rs --target x86_64-unknown-linux-musl -o app-linux-musl

# Bare-metal ARM64 (#![no_std] #![no_main])
concorde build kernel.rs --target aarch64-unknown-none -o kernel.elf
```

### Static Linux binaries (`+crt-static`) & `musl` behavior in v1.0

- **`#![no_std]` / zero-import static Linux binaries**: Passing `-C target-feature=+crt-static` on a `#![no_std]` Linux target (or any binary with zero dynamic imports) emits a self-contained **zero-`PT_INTERP` static-PIE** ELF64 executable (and `--target aarch64-unknown-none` emits a static bare-metal `ET_EXEC` ELF with no `PT_INTERP`/`PT_DYNAMIC`).
- **`std` `*-unknown-linux-musl` targets**: Because Concorde does not bundle a static `libc.a` archive in v1.0, `std` binaries built for `aarch64-unknown-linux-musl` and `x86_64-unknown-linux-musl` emit dynamically linked ELF64 PIE executables referencing `/lib/ld-musl-aarch64.so.1` or `/lib/ld-musl-x86_64.so.1` (linking system `libc.so` on Alpine/musl systems).
- **Panics on musl abort the program.** Concorde has no unwinder for musl yet. A panic prints its message, then the program stops with `fatal runtime error: failed to initiate panic, error 5, aborting`. `catch_unwind` does not catch it, a panicking thread takes the whole program with it, and no destructors run. The glibc and macOS targets unwind as usual.

```bash
# #![no_std] zero-PT_INTERP static-PIE Linux binary
concorde build nostd_app.rs \
  --target x86_64-unknown-linux-musl \
  -C target-feature=+crt-static \
  -o app-static
```

### Linking native C static archives (`.a`)

Concorde includes an in-memory static archive linker (`Mach-O` and `ELF64` ARM64/x86-64 `.a` / `.o` object extraction and relocation resolution). Compile your C code into a `.a` archive and link it directly with `-L` and `-l static=...`:

```bash
# Build a C static archive for your target
clang -c helper.c -o helper.o
ar rcs libhelper.a helper.o

# Link it into a Rust binary (macOS or cross-compiled Linux)
concorde build main.rs -L native=. -l static=helper -o app
```

### Linking shared libraries (`.so`) for Linux

A program for Linux that uses a library besides glibc's own (`#[link(name = "z")]`, `-l z`, or the same in a dependency) needs a copy of that library at build time, as with a cross linker. Copy it from a system of the target's kind (on Debian and Ubuntu: `/usr/lib/aarch64-linux-gnu/libz.so.1` or `/usr/lib/x86_64-linux-gnu/libz.so.1`), name it `lib<name>.so`, and give its folder with `-L`:

```bash
mkdir -p linux-libs && cp libz.so.1 linux-libs/libz.so
concorde build main.rs --target aarch64-unknown-linux-gnu -L linux-libs -o app
```

Concorde reads from the file which name the program must load it by (`libz.so.1`) and which symbols it has. The folders are searched in order, and in one folder the `.so` is taken before the `.a`; `static=` takes only the `.a`. A library that the program names but does not use is left out. If a library is not found, the build fails and names it, and so it does for a symbol that neither the program nor any of its libraries defines (`*-linux-gnu` programs; Concorde knows what glibc 2.41 has. For symbols of a newer one, put its `libc.so.6` in a `-L` folder as `libc.so` and add `-l c`). Without a file you can link glibc's own libraries, `resolv`, `anl` and `stdc++`.

---

## 6. FFI Recipes: `cdylib` & `staticlib`

Concorde emits standalone C-ABI shared libraries (`--crate-type cdylib`: `.dylib` on macOS, `.so` on Linux) and C-linkable static archives (`--crate-type staticlib`: `.a` with BSD `__.SYMDEF SORTED` on macOS or GNU `/` symbol index on Linux), complete with full `std` support (`Vec`, `String`, allocation, thread-locals, and exported `#[no_mangle]` functions & statics).

### Recipe A: Shared library (`cdylib`) called from Python (`ctypes`) or C (`dlopen`)

Create `mathlib.rs`:

```rust
#[unsafe(no_mangle)]
pub static MAGIC_VERSION: u32 = 42;

#[unsafe(no_mangle)]
pub extern "C" fn add_and_scale(a: i64, b: i64) -> i64 {
    let mut vals = vec![a, b];
    vals.push(a + b);
    vals.iter().sum()
}
```

Compile to a signed macOS `.dylib` (or cross-compile a Linux `.so` with `--target x86_64-unknown-linux-gnu`):

```bash
concorde build mathlib.rs --crate-type cdylib -o libmathlib.dylib
```

Call from Python `ctypes`:

```bash
python3 -c '
import ctypes
lib = ctypes.CDLL("./libmathlib.dylib")
lib.add_and_scale.argtypes = [ctypes.c_int64, ctypes.c_int64]
lib.add_and_scale.restype = ctypes.c_int64
ver = ctypes.c_uint32.in_dll(lib, "MAGIC_VERSION").value
print("version =", ver, "result =", lib.add_and_scale(10, 20))
'
# Output: version = 42 result = 60
```

Or call from C via `dlopen`:

```c
// call_dlopen.c
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
    void *h = dlopen("./libmathlib.dylib", RTLD_NOW);
    int64_t (*fn)(int64_t, int64_t) = dlsym(h, "add_and_scale");
    uint32_t *ver = dlsym(h, "MAGIC_VERSION");
    printf("version=%u result=%lld\n", *ver, (long long)fn(10, 20));
    dlclose(h);
    return 0;
}
```

```bash
clang call_dlopen.c -o call_dlopen && ./call_dlopen
```

### Recipe B: Static library (`staticlib`) linked with `clang` / `gcc`

Compile the same `mathlib.rs` into a static archive `.a`:

```bash
concorde build mathlib.rs --crate-type staticlib -o libmathlib.a
```

Create `main.c`:

```c
#include <stdint.h>
#include <stdio.h>

extern uint32_t MAGIC_VERSION;
extern int64_t add_and_scale(int64_t a, int64_t b);

int main(void) {
    printf("version=%u result=%lld\n", MAGIC_VERSION, (long long)add_and_scale(10, 20));
    return 0;
}
```

Link and run with `clang`:

```bash
clang main.c libmathlib.a -o c_app && ./c_app
# Output: version=42 result=60
```

*(On Linux ELF targets, compile with `--target aarch64-unknown-linux-gnu` or `x86_64-unknown-linux-gnu` and link on Linux with `gcc main.c libmathlib.a -lpthread -ldl -lm -o c_app`.)*

---

## 7. Environment Variables & Troubleshooting

### Environment Variable Reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `CONCORDE_SYSROOT` | *(auto)* | Override Rust sysroot path (Tier 2 of sysroot discovery). |
| `CONCORDE_UNITS` | *(auto)* | Hardware capability spec (`all`, `cpu`, `cpu:8`, `no-gpu`, `threads=6`, etc.). |
| `CONCORDE_BORROWCK` | `on` | NLL borrow checker mode: `on`/`1` (default, fails build on user-crate errors, incl. closure & `async`/`gen` bodies and `std::thread::spawn` `'static` captures), `report` (warns without failing), `silent` (stats only), `off`/`0` (skip; same as `--no-borrowck`). |
| `CONCORDE_THREADS` | `clamp(cores-2, 1, 16)` | Override worker thread count for type checking, lowering shards, and CPU stages. |
| `CONCORDE_STRIP_SYMS` | `0` (`1` in `--fast`/`-Oz`) | Set `1` to strip local `LC_SYMTAB` symbols (`-C strip=none` still overrides). |
| `CONCORDE_CG` | `gpu` (when GPU enabled) | Set `cpu` to force CPU codegen instead of compacted dead-stripped GPU codegen. |
| `CONCORDE_TRACE` | *(off)* | Write a whole-process CPU+GPU timeline trace to `<file>` (inspect with `crates/concorde-driver/tools/timeline.py`). |
| `CONCORDE_PM_HOSTS` | `clamp(cpu_threads, 1, 16)` | Max parallel proc-macro host processes; set `1` for macros that rely on shared in-process state across invocations. |
| `CONCORDE_PROC_MACRO_TIMEOUT` | `120` | Seconds before an unresponsive proc-macro host is terminated. |
| `CONCORDE_GPU_MAX_MS` | `1000` | Per-command-buffer Metal GPU execution limit (ms); safety guard. |
| `CONCORDE_GPU_ABORT_MS` | `60000` | Maximum GPU wait before aborting and writing a watchdog tripwire. |
| `CONCORDE_MAX_RSS_MB` | `10240` | Driver RSS safety cap in MiB. |
| `CONCORDE_PROGRESS` | *(off)* | Set `1` to log each pipeline stage + peak RSS as it completes. |
| `CONCORDE_PM_LOG` | *(off)* | Set `1` to trace every proc-macro invocation, host, and latency. |
| `RUSTC_BOOTSTRAP` | *(unset)* | Set `1` (or crate list) to allow nightly `#![feature(...)]` attributes (matches `rustc` E0554 gating). |
| `RUST_BACKTRACE` | *(unset)* | Standard Rust runtime backtrace control (`1` or `full`) for binaries built by Concorde (symbolized via `LC_SYMTAB` unless stripped). |

### Troubleshooting

**`Rust standard library sources (rust-src) not found`**
- Install `rust-src` for your active toolchain:
  ```bash
  rustup component add rust-src
  ```
- Or point Concorde explicitly at a sysroot directory containing `lib/rustlib/src/rust/library`:
  ```bash
  concorde build main.rs --sysroot "$(rustc --print sysroot)"
  ```

**`cargo test` fails in doctests (`rustdoc --test` error reading `.rlib`)**
- Concorde writes text `concorde-lib 1` manifests for `.rlib` crates; `rustdoc --test` expects binary LLVM/rustc metadata. Run unit, integration, and binary tests directly with:
  ```bash
  concorde cargo test --lib --tests --bins
  ```

**`cargo build --lib` finishes in ~5 ms without reporting type errors**
- By design, `cargo build --lib` writes a manifest only (skipping compilation until a final binary/test/`cdylib`/`staticlib` links it). Run `concorde cargo check --lib` to type-check and borrow-check library crates directly.

**Metal GPU watchdog tripwire refuses to start**
- If a Metal command buffer ever exceeds its safety timeout, `concorde_gpu::guard` writes a tripwire file and blocks subsequent GPU launches to protect macOS stability (see [GPU-SAFETY.md](GPU-SAFETY.md)).
- Run `concorde --chip-test` once the tripwire is cleared to generate a full hardware/fastpath diagnostic report. Note that `--units cpu` moves codegen, type checking, body-parse, and borrowck to CPU-only, while front-end resolve/type collection still uses Metal in v1.0.

**Proc macro depends on global static state across invocations**
- Concorde executes independent derives across `CONCORDE_PM_HOSTS` parallel host processes by default. If a third-party macro assumes a single process shares `static` state across invocations, run with:
  ```bash
  CONCORDE_PM_HOSTS=1 concorde cargo build
  ```

**Nightly `#![feature(...)]` rejected with `E0554`**
- Concorde enforces the same stable feature gate as `rustc`. Enable unstable features for crates that expect nightly via:
  ```bash
  RUSTC_BOOTSTRAP=1 concorde cargo build
  ```

**Cross-compiled Linux binary needs glibc vs. musl vs. zero-`PT_INTERP` static**
- Use `*-unknown-linux-gnu` for standard glibc distributions (Debian/Ubuntu/Fedora), `*-unknown-linux-musl` for Alpine/musl systems (`/lib/ld-musl-aarch64.so.1` / `/lib/ld-musl-x86_64.so.1` for `std` binaries in v1.0), or `#![no_std]` with `-C target-feature=+crt-static` (or `aarch64-unknown-none`) for a zero-`PT_INTERP` static ELF binary.
