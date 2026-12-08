# ErisRustCompiler

A cold-start, data-parallel Rust compiler written in Rust and running on Apple Metal compute shaders.

No incremental caching crutches, no LLVM, no external linker—blasts multi-file UTF-8 Rust crates straight through
whole-program flat-array GPU passes into dense 64-bit MIR, GPU-optimized register bytecode, and runnable
**Native Apple Silicon ARM64 machine code** (`MAP_JIT` and standalone ad-hoc SHA-256 signed macOS Mach-O binaries).

## Performance (Apple M5 Pro, Cold Start)

### Compile Throughput (GPU Cold Start)

Measured on valid Rust codebases (verified bit-for-bit against `rustc`, VM, and Native ARM64):

| Pipeline / Corpus | `rustc -O0` (CPU) | GPU Time | Wall Time | GPU Throughput | Native Code Output |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **95K LOC** (5,002 fns) → Native ARM64 | 1,137.8 ms | **1.01 ms** (`0.93ms` MIR + `0.08ms` ARM64) | — | **94.1M LOC/s** | Verified `VM == ARM64 == rustc` |
| **950K LOC** (50,002 fns, 17.9 MB) → Native ARM64 (fast scalar) | — | **8.41 ms** | **28.78 ms** | **113.0M LOC/s** (`2.13 GB/s`) | **8.41M AArch64 insns (32.07 MB)** in `0.75 ms` GPU |
| **950K LOC** (50,002 fns, 17.9 MB) → Native ARM64 (full extensible frontend) | — | **16.69 ms** | **61.37 ms** | **56.9M LOC/s** (`1.07 GB/s`) | **8.41M AArch64 insns (32.07 MB)** |
| **950K LOC** GPU Lexer alone (256B SWAR/LUT) | — | **3.61 ms** | — | **263.0M LOC/s** (`5.19 GB/s`) | 6,578,649 tokens (all 29 Rust keywords, 54 kinds) |

### Compiled Native ARM64 Runtime Speed (`examples/bench_compute.rs`)

Workload: recursive `fib(35)` + `500× Sieve(4096)` + `200× Quicksort(256)` + `2000× SHA-256` (output bit-for-bit identical to `rustc`):

| Build | MIR Insns | ARM64 Size | Standalone Mach-O | vs `rustc -O0` | vs `rustc -O2` | `fib(35)` | `sieve(500)` | `qsort(200)` | `sha256(2000)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 Baseline (stack vregs) | 789 | 2,542 words (9.9 KB) | 98.13 ms | 0.69× | 4.64× slower | 59.78 ms | 17.42 ms | 5.38 ms | 16.65 ms |
| M5 (MIR Opt v1 + HW RegAlloc + Leaf12 + Shrink-Wrap) | 508 | 1,229 words (4.8 KB) | 29.61 ms | 1.84× faster | 1.86× of -O2 | 18.74 ms | 2.71 ms | 1.39 ms | 3.15 ms |
| M8 (GPU Inline + TRE + ROR/IDX8 + Leaf20 + Scratch4) | 478 | 916 words (3.6 KB) | 20.06 ms | 2.74× faster | 1.18× of -O2 | 13.19 ms | 2.06 ms | 1.26 ms | 1.54 ms |
| M10 (Load/Store Fwd + Dyn BCE + FCMP_JZ + GPR FNEG/FABS + CBZ) | 468 | 881 words (3.4 KB) | 18.47 ms | 2.83× faster | 1.14× of -O2 | 12.34 ms | 1.97 ms | 1.16 ms | 1.42 ms |
| M13 (Multi-Ret Inline + Hoist Alloca + If-Conv + Sym CSE + Freq RegAlloc + Scratch-X0 + FP `d`-Regs) | 409 | 755 words (2.9 KB) | 17.52 ms | 3.09× faster | 1.04× of -O2 | 13.15 ms | 1.44 ms | 1.17 ms | 0.48 ms |
| M16 (IEEE-754 `FMADD` + Auto `MADD`/`MSUB` + 15-GPR `LEAF_FAST` + 23-GPR `LEAF_23` + 7-Scratch `SCRATCH7` + Non-Leaf FP `d`-Regs) | 409 | 699 words (2.7 KB) | 16.30 ms | 3.26× faster | 1.01× of -O2 | 12.43 ms | 1.33 ms | 0.99 ms | 0.45 ms |
| M27 (Opt v6: Magic `UMULH` Div/Mod, `TBZ`/`TBNZ`, Dominator CSE, Entry/Transitive/Loop BCE, Const-Idx Folding, Slice-Header Promo & Backedge Inversion) | 379 | 681 words (2.7 KB) | 16.21 ms | 3.28× faster | 0.97× of -O2 | 12.34 ms | 1.32 ms | 0.97 ms | 0.45 ms |
| M29 (Opt v7 + Codegen v7: 1-insn `FMOV Dd, #imm8`/`XZR` & 64-bit `LOAD_IMM+HI32` Fusion, 4-Hop Redundant `AND_MASK` Elim, Clobbered-Temp `ADD_IMM+LOAD_IDX` CSE, Straight-Line `ALLOCA` Hoisting) | 361 | 654 words (2.6 KB) | 16.63 ms | 3.26× faster | 1.02× of -O2 | 12.58 ms | 1.32 ms | 0.95 ms | 0.39 ms |
| M31 (Opt v8 + Codegen v8: 1-insn `BIC` & `ADD/SUB ..., LSL #s` Shifted-Reg Fusion + `*3/*5/*9/*17/*33/*65` Strength Reduction, 64-bit `LOAD_IMM+HI32+MOV` Pair Folding, Inner-Loop Multi-Word Constant LICM) | 358 | 651 words (2.5 KB) | 16.71 ms | 3.27× faster | 1.02× of -O2 | 13.24 ms | 1.44 ms | 1.02 ms | 0.39 ms |
| M33 (Opt v9 + Codegen v9: 1-insn 32-bit `W`-Reg ALU + `AND_MASK #32` Fusion, `LDP`/`STP` GPR & FP `d`-Reg Pair Load/Store Fusion, `SCRATCH_X0` Tail-Return Coalescing) | 340 | 632 words (2.5 KB) | 17.40 ms | 3.12× faster | 1.04× of -O2 | 13.18 ms | 1.41 ms | 1.01 ms | 0.33 ms |
| M35 (Opt v10 + Codegen v10: 1-insn Shifted-Reg `EOR` (`LSL`/`LSR`/`ASR`/`ROR` 32/64-bit), 2-insn `CMP+CSINC` (`OP_CINC`), Contiguous Multi-Arg Call Copy-Run Coalescing, Loop-Preheader `LOAD_IMM` → `CMP_JZ` Imm Fold) | 325 | 610 words (2.4 KB) | 16.31 ms | 3.33× faster | 0.95× of -O2 | 12.45 ms | 1.37 ms | 1.00 ms | 0.31 ms |
| M37 (Opt v11 + Codegen v11: 1-insn `LDUR`/`STUR` Signed/Unaligned Mem Ops, `LEAF_25` & `CALLEE_10` (`x19..x28`), 64-Reg Interference-Graph Coloring (SHA-256 `32→24` Zero-Spill!), IV Range-Offset & Monotonic Sub-IV BCE, Indexed-Offset `ADD_SHL+LDUR` Base-Ptr Strength Reduction) | 314 | 532 words (2.1 KB) | 16.80 ms | 3.22× faster | 1.00× (ties LLVM -O2!) | 12.95 ms | 1.38 ms | 0.98 ms | 0.30 ms |
| M39 (Opt v12 + Codegen v12: `XZR`/`WZR` Zero-Store `STORE8`/`STORE_IDX64`, Generalized Void Shrink-Wrap w/ Internal Loop Targets (`quicksort`!), Bitwise Distributive Factoring `(a&b)^(a&c)`, `MUL`-Guarded Loop BCE/CSE/2-Insn Inversion (`sieve`!), & Post-Inversion Const Entry-Branch + Sequential IV Exit Folding) | 298 | 503 words (2.0 KB) | 16.94 ms | 3.27× faster | 0.99× (beats LLVM -O2!) | 12.86 ms | 1.41 ms | 1.05 ms | 0.30 ms |
| M41 (Opt v13 + Codegen v13: 2-Round GPU/CPU Leaf Inlining (`partition`→`quicksort`, `Vec3`→`raytracer`!), Self-Recursive Base-Case Guard + Direct-to-Prologue `BL` (`fib` `12.4→9.0 ms`!), Non-Escaping Small-`ALLOCA` SROA (`&str`/`Option`/`Vec3`!), `LEAF_25` Non-Imm8 LICM, & 1-Insn `FCMP Dn, #0.0`) | 300 | 501 words (2.0 KB) | 13.05 ms | 4.18× faster | 0.78× (28% faster than LLVM -O2!) | 9.03 ms | 1.34 ms | 0.89 ms | 0.28 ms |
| **M43 (Opt v14: Slice-Header Entry Hoist + Outer-Loop IV BCE, `MADD` Base-Ptr CSE (`step_nbody` `103→67`, `nbody_energy` `69→46`), `FNEG`/`FABS` Const Fold, Branch-Over-`JMP` Inversion + Multi-Branch LICM (`run_mandelbrot` 11-insn loop!), Zero-Init & Read-Only Box `ALLOCA` SROA (`intersect_sphere` `59→45`), Post-LICM Const-Branch + Redundant Guard + Post-Loop Sub-IV BCE & Tail-Loop `LDP64`+`BCE` Hoist (`quicksort` `31→29`!))** | **297** | **496 words (1.9 KB)** | **13.12 ms** | **4.17× faster** | **0.75–0.80× (20–25% faster than LLVM -O2!)** | **9.03 ms** | **1.34 ms** | **0.93 ms** | **0.28 ms** |
| `rustc -O0` (LLVM) | — | — | 54.74 ms | 1.00× | — | — | — | — | — |
| `rustc -O2` (LLVM) | — | — | 16.49–17.45 ms | — | 1.00× | — | — | — | — |

Floating-point showcase (`examples/raytracer_mandelbrot.rs` — 3D sphere raytracer + Mandelbrot + N-Body, **42 promoted hardware `d`-registers**, **3,285 MIR insns / 6,486 ARM64 words (25.3 KB)** — down `-90` MIR insns / `-181` ARM64 words / `+7` FP `d`-regs from M41!):
- **Eris Standalone Mach-O:** **1.02–1.11 ms** (**1.27–1.61× faster** than `rustc -O0` 1.31–1.79 ms, **0.82–0.89× / 11–18% faster than `rustc -O2`** 1.16–1.35 ms!).

## Modular Multi-Stage GPU Architecture

Every stage operates over flat Struct-of-Arrays (SoA) unified-memory GPU buffers (`StorageModeShared`)
compiled as independent Metal shader libraries inside one shared `MetalContext`, each backed by a
bit-for-bit CPU reference mirror and verbatim shader parity tests:

1. **Crate Loader, Modules, Macros & Lazy Prelude ([src/modules.rs](src/modules.rs), [src/shaders/modules.metal](src/shaders/modules.metal))**:
   - Multi-file Rust 2018+ module resolution (`mod foo;`, `foo.rs`, `foo/mod.rs`), `use` path/group/glob imports,
     `macro_rules!` expansion with repetitions, built-in stdlib macros (`println!`, `print!`, `format!`, `assert_eq!`, `vec!`, `dbg!`, `panic!`, `matches!`), modern Rust `let pat = expr else { diverge };` (RFC 3137),
     lazy prelude (`Option<T>`, `Result<T, E>`, `std::cmp::Ordering`, `Vec<T>`, `Box<T>`, `String`, `std::collections::{HashMap<K, V>, HashSet<K>, BTreeMap<K, V>, BTreeSet<K>, VecDeque<T>, BinaryHeap<T>}`, `impl char`/`impl u8` classification & radix digits, incl. `Default` + `HashMap`/`BTreeMap::clone`, plus pure-Rust Dragon4 IEEE-754 `f64` formatting, exact BigInt `str::parse::<f64>()`, & pure-Rust IEEE-754 transcendental `f64` math `< 1 ULP` with zero `libm`: `sin`, `cos`, `tan`, `exp`, `exp2`, `ln`, `log2`, `log10`, `powf`, `atan`, `atan2`, `asin`, `acos`, `hypot`, `cbrt`, `sinh`, `cosh`, `tanh`), `std::f64::consts::*` (all 19 IEEE-754 constants) & IEEE-754 `f64` classification/ops (`is_nan`, `is_infinite`, `is_finite`, `is_sign_positive`, `is_sign_negative`, `signum`, `fract`, `recip`, `copysign`, `to_degrees`, `to_radians`, `powi`, `total_cmp`), `std::mem::{swap, replace, take, drop}` / prelude `drop`, `std::cmp::{min_by, max_by, min_by_key, max_by_key}`, `std::num::{ParseIntError, ParseFloatError}`, `std::iter::{once, repeat, repeat_n, empty, successors, from_fn}`, `let`-annotation generic turbofish inference + turbofish-free generic free-function call-site type inference (`id(42)`, `swap_pair((a, b))`, `first_elem(&arr)`), `#[derive(Copy)]` metadata preservation for borrowck, `#[derive(Default)]`, `#[derive(Clone)]`, & `#[derive(PartialOrd, Ord)]` impl synthesis (named, tuple & unit structs + enums with explicit non-monotonic discriminants & payloads + `f64` NaN `PartialOrd` + `Vec::sort()` on derived `Ord` types + `.lt/.le/.gt/.ge`), raw byte strings (`br"..."`, `br#"..."#`), zero-overhead `HashMap`/`BTreeMap` `.entry(k)` API (`.and_modify()`, `.or_insert()`, `.or_insert_with()`, `.or_insert_with_key()`, `.or_default()`), `Ord::cmp` / `PartialOrd::partial_cmp` / `Ordering::{reverse, then, then_with, is_lt..is_ge}` + stable in-place `Vec`/`slice` `.sort_by()` & `.sort_by_key()`, `slice::{get(idx|range), get_mut, split_at_checked, is_sorted_by, is_sorted_by_key, binary_search_by, binary_search_by_key, starts_with, ends_with, strip_prefix, strip_suffix, join, concat, copy_from_slice, clone_from_slice, partition_point, first, last, first_mut, last_mut, split_first, split_last, split_first_mut, split_last_mut}`, `Vec::{pop_if, drain(range), resize_with, dedup_by, dedup_by_key, retain_mut}`, `String::{drain(range), replace_range(range, rep)}`, `str::{replacen, find(|c| ...), rfind(|c| ...), is_char_boundary, strip_prefix(char), strip_suffix(char), split_terminator, rsplit_terminator, split_inclusive, split_ascii_whitespace}`, `HashSet`/`BTreeSet` set predicates (`is_subset`, `is_superset`, `is_disjoint`), `VecDeque::{contains, rotate_left, rotate_right, iter, retain}` & `BinaryHeap::into_sorted_vec`, zero-overhead functional iterator pipeline desugaring (`.copied()`/`.cloned()`/`.enumerate()`/`.skip()`/`.take()`/`.take_while()`/`.skip_while()`/`.inspect()`/`.scan()`/`.step_by()`/`.filter()`/`.map()`/`.filter_map()`/`.map_while()`/`.cycle()`/`.flat_map()`/`.flatten()`/`.zip()`/`.chain()`/`.windows()`/`.chunks_exact()`/`.rchunks()`/`.rchunks_exact()`/`slice::{split, rsplit, split_inclusive}(|&x| ...)`/`Vec::drain(range)`/`String::drain(range)`/`str::{char_indices, rsplit, splitn, rsplitn, split_terminator, rsplit_terminator, split_inclusive, split_ascii_whitespace, match_indices}`/`std::iter::{once, repeat, repeat_n, empty, successors, from_fn}`/`VecDeque::iter`/`HashMap::{iter, keys, values, into_keys, into_values}`/`BTreeMap::{iter, keys, values, into_keys, into_values}`/`HashSet::iter`/`HashSet` & sorted `BTreeSet` `{union, intersection, difference, symmetric_difference}` + `.sum()`/`.product()`/`.count()`/`.any()`/`.all()`/`.position()`/`.rposition()`/`.find()`/`.rfind()`/`.find_map()`/tuple-SROA `.fold()`/`.try_fold()`/`.try_for_each()`/`.reduce()`/`.partition()`/`.unzip()`/`.for_each()`/`.collect::<Vec<T>|String|HashSet<T>|BTreeSet<T>|HashMap<K, V>|BTreeMap<K, V>|VecDeque<T>|BinaryHeap<T>>()`/`.min()`/`.max()`/`.min_by()`/`.max_by()`/`.min_by_key()`/`.max_by_key()`/`.nth()`/`.last()` + in-place `Vec`/`String`/`VecDeque`/`HashMap`/`BTreeMap`/`HashSet`/`BTreeSet` `.retain()`), zero-overhead `Option`/`Result` combinator desugaring (`.map()`/`.map_err()`/`.and_then()`/`.filter()`/`.inspect()`/`.inspect_err()`/`.xor()`/`.copied()`/`.cloned()`/`.unwrap_or_else()`/`.unwrap_or_default()`/`.map_or()`/`.map_or_else()`/`.or()`/`.and()`/`.or_else()`/`.ok_or()`/`.ok_or_else()`/`.as_ref()`/`.as_mut()`/`.zip()`/`.flatten()`/`.transpose()`/`.clone()`/`.is_some_and()`/`.is_ok_and()`/`.is_err_and()` + `Option::{take, replace, get_or_insert, get_or_insert_with}`), `str::trim_matches`/`trim_start_matches`/`trim_end_matches` (`char`/`&str`/closures), and complex generic type-arg hoisting (incl. nested `Option<Option<T>>`, `Option<Result<T, E>>`, `Result<Option<T>, E>`, `Result<T, &str>`, `Option<(&T, &[T])>`, `Option<(&mut T, &mut [T])>`, `Option<(&[T], &[T])>`, `Option<()>` / `Result<(), E>`, & `Option<&T>` / `Option<&mut T>`).
2. **Prefix Scan Primitives ([src/shaders/scan.metal](src/shaders/scan.metal), [src/scan.rs](src/scan.rs))**:
   - 3-level hardware-SIMD (`simd_prefix_exclusive_sum`) `u32` exclusive scan (1,024 elements/TG, up to 1B elements).
   - 3-level associative 16-state DFA transition prefix scan packed in a single `u64`.
3. **SWAR/LUT Parallel GPU Lexer ([src/shaders/lexer.metal](src/shaders/lexer.metal), [src/lexer_fast.rs](src/lexer_fast.rs))**:
   - 16-state DFA handling `//`, nested `/* /* /* */ */ */`, escaped strings (`\xHH`, `\u{...}`), 64-bit hex/bin/oct/dec + typed
     integer suffixes (`u8`/`u32`/`u64`/`usize`/`i32`), pure-integer 128-bit exact IEEE-754 `f64` literal parsing
     (zero `double` in MSL!), all 29 Rust keywords via packed register comparisons, full UTF-8 & escaped char (`'é'`, `'€'`, `'🦀'`, `'\x7f'`, `'\u{...}'`)
     & `u8`-typed byte char (`b'x'`, `b'\xHH'`) & byte string (`b"..."`) literals vs lifetimes (`'a`), `..`, `..=`, `::`, `=>`, `_`, and strictly
     forward-striding chunk-boundary synchronization.
4. **GPU Generics & Prefix-Sum/Gather Monomorphizer ([src/shaders/generics.metal](src/shaders/generics.metal), [src/generics.rs](src/generics.rs))**:
   - Detects generic `fn`, `struct`, `enum`, inherent `impl<T> Type<T>`, and generic trait `impl<T> Trait for Type<T>` + trait bounds & `where` clauses; discovers turbofish and type-context
     instantiations (including nested `Boxed<Boxed<i64>>` with `>>` splitting); deduplicates in a lock-free GPU
     hash table; runs iterative GPU fixpoint prefix-sum + gather expansion with zero-overhead non-generic fast path.
5. **GPU-Parallel Polonius Datalog Borrow Checker ([src/shaders/borrowck.metal](src/shaders/borrowck.metal), [src/borrowck.rs](src/borrowck.rs))**:
   - 1 GPU thread per function extracting CFG facts and running a bitset-vectorized Polonius fixed-point NLL analysis
     (use-after-move, mutable/shared borrow conflicts, dangling borrows, assign-while-borrowed).
6. **Extensible Flat-IR GPU Frontend ([src/shaders/frontend.metal](src/shaders/frontend.metal), [src/ir.rs](src/ir.rs), [src/frontend.rs](src/frontend.rs))**:
   - Parallel discovery & layout of named/tuple/unit `struct`s (forward-declared, nested inline layouts, `.0`/`.1`, `Self(...)`, struct update syntax `S { x: 1, ..base }`, `sret`),
     `enum` with payloads & explicit/negative discriminants (`Enum as i64`/`u8`), `trait` & `impl Trait for Type` (including default methods),
     top-level `const` & `static` scalars, fixed-size arrays (`[T; N]` list/repeat in `.rodata`), `&str`/`&'static str`, & `&[u8]`/`b"..."`, `type Alias = ...`,
     exhaustive `match` (enum/tuple/named-struct/tuple-struct destructuring, `&str`/`&[u8]` string & byte-string patterns, `@` subpattern bindings, `..`, OR-patterns `|`, inclusive/exclusive/const ranges `..=`/`..`,
     and `if` guards with exhaustiveness safety), `let` struct/tuple-struct/tuple destructuring, `if let`/`while let`,
     control-flow reassignment (`x = if/match/loop/{...}`), inline `{ let ...; expr }` blocks & multi-statement inline `if`/`else` expressions,
     labeled loops (`'lbl: loop`/`while`/`for`, `break 'lbl [val]`, `continue 'lbl`), `?` try operator, native IEEE-754 `f64` (`.sqrt()`, `.abs()`, `.floor()`, `.ceil()`, `.round()`, `.trunc()`, `.mul_add()`, `.min()`, `.max()`, `.clamp()`, `.to_bits()`, `f64::from_bits`, `as` casts),
     true unsigned 64/32-bit arithmetic (`UDIV`/`UMOD`/`LSHR`/`ULT..UGE`, `.wrapping_add/sub/mul`, `.saturating_add/sub`, `.rotate_left/right`, `.pow()`, `.min()`/`.max()`/`.clamp()`, `std::cmp::{min, max}`, signed `.abs()`, hardware-backed `.count_ones()`, `.leading_zeros()`, `.trailing_zeros()`, `.swap_bytes()`, primitive `::MIN`/`::MAX`/`::BITS`/`f64::{INFINITY, NEG_INFINITY, NAN}`, width-exact compound shifts/ops),
     `u8`/`char` classification & radix methods (`is_ascii`, `is_ascii_digit/alphabetic/alphanumeric/whitespace/hexdigit/lowercase/uppercase/control/graphic/punctuation`, `to_ascii_lowercase/uppercase`, `is_alphabetic/alphanumeric/numeric/whitespace/lowercase/uppercase`, `is_digit`/`to_digit`, `len_utf8`, `char::{from_u32, from_digit, MAX, REPLACEMENT_CHARACTER}`, `eq_ignore_ascii_case` on `char`/`u8`/`&str`/`String`) + full UTF-8 `char` & exact Dragon4 IEEE-754 `f64` formatting in `println!`/`format!`/`.to_string()`,
     deep iterative structural `==`/`!=` on tuples, structs, payload enums (`Option`, `Result`, user enums), and `Vec<T>`, plus lexicographical `<`/`<=`/`>`/`>=` on `&str`, `String`, slices, arrays, `Vec<T>`, and tuples,
     tuples, fixed arrays `[T; N]`, slices `&[T]`/`&mut [T]` (in-place `.swap()`, `.reverse()`, `.fill()`, `.rotate_left()`, `.rotate_right()`, O(n log n) heapsort `.sort()`, `.is_sorted()`, `.contains(&elem)`, branchless `.binary_search(&x) -> Result<usize, usize>`, `.split_at()`, `.split_at_mut()`, `.as_slice()`, `.as_mut_slice()`), strings `&str` & `String` + `.rodata` (`==`/`!=`, `.trim()`, `.trim_start()`, `.trim_end()`, `.is_ascii()`, `.as_str()`, `.split_at()`, `&string[a..b]`, `.starts_with()`, `.ends_with()`, `.contains()`, `.find()`, `.rfind()`, `.strip_prefix()`, `.strip_suffix()`, `.split_once()`, `.rsplit_once()`, `.to_lowercase()`, `.to_uppercase()`, `.repeat(n)`, `.replace(from, to)`, `String::{push_str, insert_str, insert, remove, pop, split_off, retain, reserve, clone, truncate}`, `.parse::<i64|i32|isize|u64|u32|usize|u8|f64>()` with exact overflow & IEEE-754 BigInt rounding, `.to_string()`),
     `Vec<T>` indexing & sub-slicing (scalars AND packed aggregate structs/tuples: `let v: Vec<T> = vec![...]`, `v[i]`, `v[i] = x`, `v[i] += y`, `&v[a..b]`, `&mut v[a..b]`, `.as_slice()`, `.as_mut_slice()`, `.split_at()`, `.split_at_mut()`, `.swap()`, `.reverse()`, `.sort()`, `.is_sorted()`, `.contains(&elem)`, `.binary_search(&x)`, `.extend_from_slice()`, `.append(&mut other)`, `.split_off(at)`, `.retain()`, `.insert()`, `.remove()`, `.swap_remove()`, `.dedup()`, `.clone()`, `.reserve()`, `.resize()`, `.truncate()`),
     `Option<&T>`/`Option<&mut T>` (`Some(&v)` destructuring in `if let`/`while let`/`match`, `.copied()`/`.cloned()`, polymorphic `== None`), `Option`/`Result` `.expect()` & `Result::{ok, err}`, `HashMap<K, V>`, `HashSet<K>`, `VecDeque<T>`, & `BinaryHeap<T>` (open-addressing hash tables, ring buffer deque, max-heap priority queue), `std::mem::swap`/`replace`,
     closures, `&`/`&mut` references with auto-deref (including `core::ops` `&Primitive` binary auto-deref),
     `for` over ranges (`a..b`/`a..=b`), collections, and iterator adapters (`.iter()`, `.iter_mut()`, `.bytes()`, `.chars()`, `.rev()`, `.lines()`, `.split_whitespace()`, `.split(pat)`, `.windows(k)`, `.chunks(k)`, `.chunks_mut(k)`, `.enumerate()`), `as` casts, 1-insn fused `OP_BOUNDS_CHK`,
     and Union-Find typing.
7. **GPU-Parallel MIR Optimizer v14 ([src/shaders/opt/](src/shaders/opt/), [src/opt/](src/opt/))**:
   - 5-pass parallel optimizer (`opt_measure_inline` → `encode_scan_u32` → `opt_expand_inline` → `opt_optimize_functions` → `encode_scan_u32` → `opt_pack_and_patch_calls`), automatically running a 2nd GPU/CPU inline+optimize round when Round 1 turns a callee into an inlineable leaf (`partition` → `quicksort`, `Vec3::*` → `raytracer`):
     multi-return leaf function inlining (`<= 32` insns) with read-only parameter substitution, dominator-safe forward copy/constant propagation & redundant `OP_LOAD_IMM` elimination across `CMP_JZ` fallthroughs, IEEE-754 bit-exact `OP_FNEG`/`OP_FABS` 64-bit constant folding,
     fat-pointer slice-header promotion + entry-block hoist-insert (`&[T]`/`&mut [T]` `[ptr+0]/[ptr+8]` hoisted once per function & fused into `OP_LDP64`), basic-block `LOAD_IMM + MADD` base-pointer CSE (unlocking `LDP64`/`STP64` on strided struct slices), adjacent `LOAD64`/`STORE64` pair fusion into 1-insn `OP_LDP64`/`OP_STP64` (forward & reverse order, GPR & FP `d`-reg pairs), non-escaping zero-initialized single-block small-`ALLOCA` SROA (`<= 64B` with `RODATA_ADDR`/`LOAD_IMM`/`STP64`/reg forwarding) + read-only 1-qword box `OP_ALLOCA` SROA (eliminating `&self`/`Option::None`/`&str`/`Vec3` stack slots), constant-index `LOAD_IDX64`/`STORE_IDX64`/`LOAD_IDX8`/`STORE_IDX8` → `LOAD64`/`STORE64`/`LOAD8`/`STORE8` folding,
     redundant `OP_LOAD64`/`OP_LOAD8` & store-to-load forwarding, symbolic + clobbered-temp `OP_ADD_IMM`+`OP_LOAD_IDX64`/`OP_LOAD_IDX8`/`OP_BOUNDS_CHK` CSE,
     chained `OP_ADD_IMM` collapsing & offset folding into loads/stores, power-of-2 & non-negative signed strength reduction (`SHL_IMM`/`LSHR_IMM`/`AND_MASK`) + `*3/*5/*9/*17/*33/*65` & `SHL_IMM+ADD/SUB` → 1-insn `OP_ADD_SHL` fusion + `SHL/LSHR/SHR/ROR_IMM+BIT_XOR` → 1-insn `OP_XOR_SHIFT` (32/64-bit) fusion + `BIT_NOT+BIT_AND` → 1-insn `OP_BIT_BIC` fusion + bitwise distributive factoring `(a & b) ^ (a & c) → a & (b ^ c)` / `(a & b) | (a & c) → a & (b | c)` + 32-bit `ADD/SUB/MUL/BIT_AND/OR/XOR/BIC + AND_MASK #32` → 1-insn `W`-register ALU fusion + 63-bit magic-multiplier unsigned/non-neg constant division & modulo (`OP_UDIV_IMM`/`OP_UMOD_IMM`),
     `zero_hi` bit-width tracking + 4-hop consumer-side redundant `OP_AND_MASK` elimination (collapsing chained 32-bit `ADD`/`MUL`/`BIT_NOT`/`BIT_AND`/`BIT_BIC`/`ADD_SHL`/`XOR_SHIFT` masks & unlocking `MADD` fusion), 32/64-bit `OP_ROR_IMM` fusion (with `AND_MASK 32` bypass), bit-test branch fusion (`AND_MASK`/`BIT_AND` + branch → `OP_TBZ`/`TBNZ`),
     `OP_LOAD_IDX8`/`OP_STORE_IDX8`/`OP_STORE8`/`OP_STORE_IDX64` (`WZR`/`XZR` zero-store incl. `[0; N]` fill loops) fusion, automatic integer `OP_MUL` + `OP_ADD`/`OP_SUB` → `OP_MADD`/`OP_MSUB` fusion,
     dominating constant (`#0..255`, `<256 -> <=255`, `CMP_FLAG_IMM_SH12` `b<<12`), dynamic-register (`idx <u len`), entry-block global + transitive (`j <u hi <u len`), guarded do-while loop-header BCE, outer-loop IV BCE across nested inner loops, induction-variable range-offset BCE (`iv + delta <u N` across direct & sequential loops), in-loop & post-loop monotonic sub-IV BCE (`i <= j < hi <u len` for Lomuto partition/retain/dedup), `MUL`-guarded loop square-bound BCE + duplicate `MUL` CSE + dominating inner-guard elim + 2-insn `MUL + CMP_JZ` backedge inversion (`i * i <= K`), and indexed-offset base-pointer strength reduction (`ADD_SHL ptr = base + iv << 3` + 1-word `LDUR` `[ptr + delta*8]`),
     branch-over-`OP_JMP` inversion (NaN-exact via `CMP_FLAG_JNZ`), loop-backedge inversion + loop-preheader `LOAD_IMM` folding into header & backedge `OP_CMP_JZ` + post-inversion & post-LICM constant entry-branch, dominating incoming-edge redundant `CMP_JZ`, & sequential counted-loop IV exit folding + tail-recursion loop invariant `LDP64`+`BOUNDS_CHK` backedge retargeting (eliminating dead entry guards, loop-invariant slice reloads, & unconditional backedge `OP_JMP` on integer & NaN-exact float loops),
     void early-exit guard normalization (`0: CMP_JZ -> +2; 1: RET_VOID` unlocking shrink-wrapping on recursive void loops like `quicksort`) + self-recursive early-exit base-case guard specialization (eliminating base-case `BL`+`RET` calls and pairing with ARM64 direct-to-prologue `BL`!),
     integer & IEEE-754 float `OP_CMP_JZ` fusion (NaN-exact, incl. `±0.0` LHS/RHS folding into 1-insn `FCMP Dn, #0.0`), branchless if-conversion (`JZ`/`JNZ` 2-arm diamond, 1-arm guarded-MOV, & tail-return `if/else` → `OP_SELECT`, auto-fused with integer/float comparisons into 2-insn `OP_CMP_SELECT`, plus `CMP_JZ; ADD_IMM +1` & `BOOL_NORM`/`NOT` + `ADD` → 2-insn `OP_CINC`),
     loop-invariant `OP_ALLOCA` hoisting to function entry when overwritten by `[val; N]` (`STORE_IDX64`/`STORE_IDX8`) OR straight-line full-qword `STORE64`s (including temp-register reallocation for loop-inside fat-pointer headers), inner-loop non-imm8 & multi-word `OP_LOAD_IMM`/`OP_LOAD_HI32` LICM (`LEAF_25`-aware zero-extra-reg & fresh-HW-reg multi-branch single-entry single-exit region hoisting), 64-bit `LOAD_IMM+LOAD_HI32+MOV` pair folding, direct & associative-accumulator tail-recursion elimination,
     single-arg `OP_CALL` dst/arg coalescing + contiguous multi-arg `MOV` copy-run call coalescing + `SCRATCH_X0` tail-return destination coalescing, NOP-skipping CFG-worklist DCE, and exact 64-reg liveness + interference-graph coloring (reusing disjoint live ranges while preserving pinned call args, cross-call callee-saved partition, & pure-FP `d`-regs).
8. **Native Apple Silicon ARM64 GPU Backend v13 + `MAP_JIT` ([src/shaders/arm64/](src/shaders/arm64/), [src/arm64/](src/arm64/))**:
   - 3-pass 100% GPU-parallel AArch64 emitter (`arm64_measure_insns` → `encode_scan_u32` → `arm64_emit_code`)
     covering all 96 MIR opcodes (1-insn `FCMP Dn, #0.0` NaN-exact float zero-compare for `OP_CMP_JZ` & `OP_CMP_SELECT`, direct-to-prologue `BL` fast path on guarded self-recursive calls into shrink-wrapped functions, 1-insn `LDUR`/`STUR`/`LDURB`/`STURB` signed/unaligned `[-256, +255]` GPR/FP/byte loads & stores, 1-insn shifted-register 32/64-bit `EOR Xd/Wd, Xn/Wn, Xm/Wm, LSL|LSR|ASR|ROR #k`, 2-insn `CMP+CSINC` branchless conditional increment `OP_CINC`, 1-insn 32-bit `W`-register zero-extending `ADD`/`SUB`/`MUL`/`AND`/`ORR`/`EOR`/`BIC`, 1-insn `LDP`/`STP` GPR & FP `d`-register pair loads/stores with automatic mixed-reg fallback, 1-insn `BIC Xd, Xn, Xm` bit-clear & 1-insn `ADD/SUB Xd, Xn, Xm, LSL #sh` shifted-register arithmetic, adjacent `OP_LOAD_IMM`+`OP_LOAD_HI32` fusion into 1-word `FMOV Dd, #imm8` / `FMOV Dd, XZR` for all 256 IEEE-754 AArch64 FP immediates & `+0.0`, and minimal `MOVZ`+`MOVK` on GPRs, magic `UMULH`+`LSR`+`MSUB` constant div/mod eliminating hardware `UDIV`/`SDIV`, 1-insn `TBZ`/`TBNZ` bit-test branches with automatic ±32 KB short-function guard & 2-insn fallback,
     hardware FP `d2..d7, d16..d29` register promotion for pure-FP leaf AND non-leaf `SCRATCH7` values with direct `LDR/STR d`, `FMOV d, d`, single-rounding `FMADD`, 1-insn `FRINTM`/`FRINTP`/`FRINTA`/`FRINTZ` rounding, and 2-insn fused `FCMP+FCSEL`,
     2-insn fused `CMP+CSEL`, 1-insn integer `MADD`/`MSUB`, 1-insn hardware bit intrinsics `CLZ`/`RBIT+CLZ`/`REV` + SIMD `CNT+ADDV+UMOV` popcount, 1-cycle GPR `EOR`/`AND` `FNEG`/`FABS` + NaN-exact `FCMP`+`B.cond`, `CMP #b, LSL #12`, unsigned `UDIV`/`LSRV`,
     1-insn `CBZ`/`CBNZ` zero-compare branches, unrolled branchless 16B/32B `OP_ALLOCA`,
     1-insn immediate shifts/masks/`EXTR` 32&64-bit `ROR`, register-indexed `LDRB`/`STRB`/`STR` with `WZR`/`XZR` zero-stores),
     15-reg zero-prologue `LEAF_FAST` (`x0..x8`, `x12..x17`), 25-reg zero-spill `LEAF_25` (`x0..x8`, `x12..x17`, `x20..x28`, `x19` — falling back to 24 HW regs + `STP x19, x28` when spilling),
     exact liveness-driven 10-callee + 7-scratch `CALLEE_10`+`SCRATCH7` (`x20..x28, x19` + `x12..x17, x8` or `x0, x12..x17`) + `A64_FN_SCRATCH_X0` (zero-`MOV` single-arg `BL` directly in `x0`),
     fixed-SP frame elision, generalized early-exit shrink-wrapping (allowing internal branches targeting `f.pc + 2` to skip the prologue!), and `MAP_JIT` execution.
9. **Zero-Linker Standalone Mach-O Emitter ([src/macho.rs](src/macho.rs))**:
   - Emits standalone, ad-hoc FIPS 180-4 SHA-256 signed (`LC_CODE_SIGNATURE`, verified by `/usr/bin/codesign`)
     macOS ARM64 Mach-O executables with a pure-AArch64 `SVC #0x80` Darwin runtime (9 builtins incl. signed &
     unsigned 64-bit decimal formatting, zero `ld`, zero `clang`, zero `libc` link).
10. **Register VM & Disassembler ([src/vm/](src/vm/))**:
    - 64-bit sliding-window register VM with linear stack & heap memory for differential verification against native ARM64.

## Real-Rust Differential Gauntlet (`tests/real_rust_gauntlet/`)

37 real-world standard Rust programs in `examples/` (`hello_m3`, `quicksort`, `sieve`, `sha256`, `brainfuck`,
`multi_crate`, `expr_eval`, `generics_collections`, `json_scanner`, `crc32_base64`, `raytracer_mandelbrot`,
`prng_siphash`, `state_machine_and_iters`, `patterns_tables_strings`, `mini_lisp_eval`, `dijkstra_and_lz77`, `http_regex_parser`, `hashmap_wordcount`, `matrix_fma_linalg`, `config_geometry_engine`, `text_analytics_csel`, `bfs_priority_format_parse`, `sort_search_utf8_split_bits`, `rev_iter_strings_cmp_select`, `functional_iter_pipelines`, `float_fmt_combinators_generics`, `zip_chain_and_opt_v5`, `btree_flatmap_strings`, `aggregate_vec_and_slices`, `char_strings_and_combinators`, `entry_scan_windows_and_str`, `sort_by_ordering_option_mut`, `try_fold_drain_zip_search`, `sets_retain_slice_match`, `let_else_generators_slices_deque`, `derive_clone_float_transpose_slices`, `derive_ord_math_inspect_slices`) verified **bit-for-bit**:
`official rustc` == `Unopt VM` == `Opt VM` == `Native ARM64 MAP_JIT` == `Standalone Zero-Linker Mach-O`,
plus verbatim `clang++` parity assertions on `frontend.metal`, `opt.metal`, `arm64.metal`, and `borrowck.metal`.

## Usage

```sh
cargo build --release

# Run full test suite + 37-program real-Rust differential gauntlet (100% offline)
cargo test --offline

# Run native ARM64 compute benchmark vs rustc -O0 and rustc -O2
cargo test --offline --test real_rust_gauntlet bench_native_runtime_vs_rustc -- --ignored --nocapture

# Run full GPU selftest on Apple Silicon Metal
target/release/erisrustcompiler selftest

# Emit a standalone zero-linker macOS ARM64 executable
target/release/erisrustcompiler build examples/sha256.rs -o /tmp/sha256 && /tmp/sha256

# Compile & run any Rust file natively on Apple Silicon ARM64 (or omit --native for VM; add --no-opt to skip MIR opt)
target/release/erisrustcompiler run examples/quicksort.rs main --native

# Disassemble MIR bytecode or native AArch64 hex
target/release/erisrustcompiler disasm examples/sieve.rs --arm64
```
