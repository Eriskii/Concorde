//! Cold-start benchmark generator and full Milestone 2 GPU self-test suite across all 4 tracks:
//!   - Track 4: 64B SWAR GPU Lexer differential boundary test + 17.9 MB speedup vs legacy 256B lexer
//!   - Track 1: Extensible GPU Frontend (`struct`, `enum`, `match`, arrays, refs, `impl`, `for`, `const`, Union-Find)
//!   - Track 2: GPU Generics & Prefix-Sum/Gather Monomorphizer (all 9 GPU suites)
//!   - Track 3: Native Apple Silicon ARM64 GPU Backend + `MAP_JIT` Execution (VM vs Native parity & speedup)
//!   - Unified End-to-End Integration: Generic Rust + Structs/Enums/Match/Arrays/Refs -> GPU -> Native ARM64!

use std::fmt::Write as _;
use std::time::Instant;

use crate::arm64::Arm64Backend;
use crate::bytecode::*;
use crate::compiler::GpuCompiler;
use crate::frontend::{self, GpuFrontend};
use crate::generics::{self, GpuMonomorphizer};
use crate::{lexer_fast, vm};

/// Generate a valid, non-trivial synthetic Rust codebase of approximately `target_loc` lines.
///
/// Every generated function is valid Rust (also accepted by `rustc`) with local bindings,
/// loops, branches, bitwise/arithmetic expressions, comments, and inter-function calls.
pub fn generate_synthetic_rust(target_loc: usize) -> (String, usize) {
    let lines_per_fn = 20usize;
    let num_fns = (target_loc / lines_per_fn).max(2);
    let mut out = String::with_capacity(target_loc * 38);
    let mut lines = 0usize;

    let prelude = r#"// Generated ErisRustCompiler cold-start benchmark corpus
fn mix64(a: i64, b: i64) -> i64 {
    let mut x: i64 = a ^ (b << 3);
    x = (x + 0x9e37_79b9) ^ (x >> 7);
    if (x & 1) == 0 {
        x + b
    } else {
        x - a
    }
}

"#;
    out.push_str(prelude);
    lines += prelude.bytes().filter(|&b| b == b'\n').count();

    for i in 0..num_fns {
        let prev = if i == 0 { "mix64(x, y)".to_string() } else { format!("work_{}(x - 1, y + 1)", i - 1) };
        let call_prev = if i > 0 && (i % 7 == 0) {
            format!("    acc ^= {};\n", prev)
        } else {
            "    acc ^= mix64(acc, i);\n".to_string()
        };

        let c1 = ((i as i64 * 17 + 3) & 0xFF) + 1;
        let c2 = ((i as i64 * 31 + 7) & 0x7F) + 2;
        let _ = write!(
            out,
            "/* block comment /* nested {i} */ end */\n\
             fn work_{i}(x: i64, y: i64) -> i64 {{\n\
                 let mut acc: i64 = x * {c1} + y * {c2};\n\
                 let mut i: i64 = 0;\n\
                 while i < 4 {{\n\
                     if (acc & 3) == 0 {{\n\
                         acc += (i + 1) * {c1};\n\
                     }} else if (acc & 3) == 1 {{\n\
                         acc -= (i << 2) ^ {c2};\n\
                     }} else {{\n\
                         acc = (acc >> 1) + y;\n\
                     }}\n\
                     i += 1;\n\
                 }}\n\
             {call_prev}\
                 let res = if acc > 0 {{ acc + {c1} }} else {{ -acc + {c2} }};\n\
                 res\n\
             }}\n\n",
            i = i,
            c1 = c1,
            c2 = c2,
            call_prev = call_prev,
        );
        lines += 19;
    }

    let last = num_fns - 1;
    let _ = write!(out, "fn bench_entry(seed: i64) -> i64 {{\n    work_{last}(seed, seed + 13)\n}}\n", last = last);
    lines += 3;

    (out, lines)
}

pub fn run_benchmark(
    compiler: &GpuCompiler,
    target_loc: usize,
    iters: usize,
    emit_arm64: bool,
    use_frontend: bool,
) -> Result<(), String> {
    println!(
        "Device: {} (unified memory: {}, max buffer: {} MB)",
        compiler.device_name(),
        compiler.has_unified_memory(),
        compiler.max_buffer_mb()
    );
    let mode = match (use_frontend, emit_arm64) {
        (true, true) => "Full Extensible Frontend + Native ARM64 GPU Backend",
        (true, false) => "Full Extensible Frontend -> 64-bit MIR",
        (false, true) => "64B SWAR Lexer + Fast Scalar -> Native ARM64 GPU Machine Code",
        (false, false) => "64B SWAR Lexer + Fast Scalar -> 64-bit MIR",
    };
    println!("Mode: {}", mode);
    println!("Generating ~{} LOC synthetic Rust codebase...", target_loc);
    let (src, actual_loc) = generate_synthetic_rust(target_loc);
    let src_bytes = src.as_bytes();
    let mb = src_bytes.len() as f64 / (1024.0 * 1024.0);
    println!(
        "Generated {} lines ({:.2} MB, {} bytes). Running {} cold-start GPU compiles (zero caching)...\n",
        actual_loc,
        mb,
        src_bytes.len(),
        iters
    );

    let mut best_gpu_ms = f64::MAX;
    let mut best_wall_ms = f64::MAX;

    for iter in 0..iters {
        if use_frontend {
            let fe = compiler
                .compile_frontend_only(src_bytes)
                .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;
            let t = &fe.timings;
            let (arm_gpu_ms, arm_wall_ms, arm_words) = if emit_arm64 {
                let prog = fe.clone().into_compiled_program();
                let arm = Arm64Backend::compile_on_ctx(compiler.ctx(), &prog)?;
                (arm.gpu_ms, arm.wall_ms, arm.words.len())
            } else {
                (0.0, 0.0, 0)
            };
            let tot_gpu = t.total_gpu_ms + arm_gpu_ms;
            let tot_wall = t.total_wall_ms + arm_wall_ms;
            best_gpu_ms = best_gpu_ms.min(tot_gpu);
            best_wall_ms = best_wall_ms.min(tot_wall);
            println!(
                "iter {}: wall={:6.2} ms ({:7.2}M LOC/s) | gpu={:6.2} ms ({:7.2}M LOC/s, {:6.1} MB/s)\n  \
                 [lex={:.2}ms | idx={:.2}ms | layout={:.2}ms | codegen={:.2}ms | pack={:.2}ms | arm64={:.2}ms]\n  \
                 tokens={}  fns={}  mir_insns={}  arm64_words={}",
                iter + 1,
                tot_wall,
                (actual_loc as f64) / (tot_wall / 1000.0) / 1e6,
                tot_gpu,
                (actual_loc as f64) / (tot_gpu / 1000.0) / 1e6,
                mb / (tot_gpu / 1000.0),
                t.lex_gpu_ms,
                t.index_gpu_ms,
                t.layout_gpu_ms,
                t.codegen_gpu_ms,
                t.pack_gpu_ms,
                arm_gpu_ms,
                t.num_tokens,
                t.num_fns,
                t.total_insns,
                arm_words,
            );
        } else if emit_arm64 {
            let (prog, arm) = compiler
                .compile_scalar_arm64(src_bytes)
                .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;
            let t = &prog.timings;
            let tot_gpu = t.total_gpu_ms + arm.gpu_ms;
            let tot_wall = t.total_wall_ms + arm.wall_ms;
            best_gpu_ms = best_gpu_ms.min(tot_gpu);
            best_wall_ms = best_wall_ms.min(tot_wall);
            println!(
                "iter {}: wall={:6.2} ms ({:7.2}M LOC/s) | gpu={:6.2} ms ({:7.2}M LOC/s, {:6.1} MB/s)\n  \
                 [upload={:.2}ms | lex_gpu={:.2}ms | idx_gpu={:.2}ms | codegen_gpu={:.2}ms | pack_gpu={:.2}ms | arm64_gpu={:.2}ms]\n  \
                 tokens={}  fns={}  mir_insns={}  arm64_words={} ({:.2} MB native code)",
                iter + 1,
                tot_wall,
                (actual_loc as f64) / (tot_wall / 1000.0) / 1e6,
                tot_gpu,
                (actual_loc as f64) / (tot_gpu / 1000.0) / 1e6,
                mb / (tot_gpu / 1000.0),
                t.upload_ms,
                t.lex_gpu_ms,
                t.index_gpu_ms,
                t.codegen_gpu_ms,
                t.pack_gpu_ms,
                arm.gpu_ms,
                t.num_tokens,
                t.num_fns,
                t.total_insns,
                arm.words.len(),
                (arm.words.len() * 4) as f64 / (1024.0 * 1024.0),
            );
        } else {
            let prog = compiler
                .compile_fast_bench(src_bytes)
                .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;
            let t = &prog.timings;
            best_gpu_ms = best_gpu_ms.min(t.total_gpu_ms);
            best_wall_ms = best_wall_ms.min(t.total_wall_ms);

            let gpu_loc_s = (actual_loc as f64) / (t.total_gpu_ms / 1000.0);
            let wall_loc_s = (actual_loc as f64) / (t.total_wall_ms / 1000.0);
            let gpu_mb_s = mb / (t.total_gpu_ms / 1000.0);

            println!(
                "iter {}: wall={:6.2} ms ({:7.2}M LOC/s) | gpu={:6.2} ms ({:7.2}M LOC/s, {:6.1} MB/s)\n  \
                 [upload={:.2}ms | lex_gpu={:.2}ms | idx_gpu={:.2}ms | codegen_gpu={:.2}ms | pack_gpu={:.2}ms]\n  \
                 tokens={}  fns={}  insns={}",
                iter + 1,
                t.total_wall_ms,
                wall_loc_s / 1e6,
                t.total_gpu_ms,
                gpu_loc_s / 1e6,
                gpu_mb_s,
                t.upload_ms,
                t.lex_gpu_ms,
                t.index_gpu_ms,
                t.codegen_gpu_ms,
                t.pack_gpu_ms,
                t.num_tokens,
                t.num_fns,
                t.total_insns,
            );
        }
    }

    // Verify compiled bytecode (and native ARM64 JIT when enabled!) executes cleanly.
    let prog_full = compiler
        .compile(src_bytes)
        .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;
    let vm_val = vm::execute(&prog_full, "bench_entry", &[42])?;

    if emit_arm64 {
        let arm_bin = Arm64Backend::compile_on_ctx(compiler.ctx(), &prog_full)?;
        let jit = arm_bin.into_jit()?;
        let native_val = jit.call("bench_entry", &[42])?;
        if native_val != vm_val {
            return Err(format!("Native ARM64 mismatch: VM={}, ARM64={}", vm_val, native_val));
        }
        println!("\nNative ARM64 MAP_JIT verification: bench_entry(42) = {} (matches VM bit-for-bit!)", native_val);
    } else {
        println!("\nVM verification: bench_entry(42) = {}", vm_val);
    }

    println!(
        "Best cold compile: wall={:.2} ms ({:.2}M LOC/s) | GPU={:.2} ms ({:.2}M LOC/s)",
        best_wall_ms,
        (actual_loc as f64) / (best_wall_ms / 1000.0) / 1e6,
        best_gpu_ms,
        (actual_loc as f64) / (best_gpu_ms / 1000.0) / 1e6
    );
    Ok(())
}

/// Comprehensive end-to-end Milestone 2 GPU self-test suite across all 4 parallel tracks!
pub fn run_selftest(compiler: &GpuCompiler) -> Result<(), String> {
    println!("=== ErisRustCompiler Milestone 2 Full GPU Self-Test on {} ===\n", compiler.device_name());

    // -------------------------------------------------------------------------
    // Track 4: Ultra-Fast 64B SWAR GPU Lexer verification & speedup benchmark
    // -------------------------------------------------------------------------
    println!("--- [Track 4] 64B SWAR Vectorized GPU Lexer Verification ---");
    lexer_fast::run_lexer_verification(compiler.ctx())?;
    println!("  [PASS] Track 4: 64B SWAR GPU Lexer differential + 17.9 MB benchmark\n");

    // -------------------------------------------------------------------------
    // Track 1: Extensible Flat-IR + Structs, Enums, Match, Arrays, Refs, Impl
    // -------------------------------------------------------------------------
    println!("--- [Track 1] Extensible GPU Frontend (Structs/Enums/Match/Arrays/Refs/Impl) ---");
    let fe = GpuFrontend::new()?;
    frontend::run_frontend_tests(&fe)?;
    println!("  [PASS] Track 1: Extensible GPU Frontend test suite\n");

    // -------------------------------------------------------------------------
    // Track 2: GPU Generics & Prefix-Sum/Gather Monomorphization
    // -------------------------------------------------------------------------
    println!("--- [Track 2] GPU Generics & Prefix-Sum/Gather Monomorphization ---");
    let mono = GpuMonomorphizer::new()?;
    generics::run_generics_tests(&mono)?;
    println!("  [PASS] Track 2: GPU Generics & Monomorphizer (9 suites)\n");

    // -------------------------------------------------------------------------
    // Track 3: Native Apple Silicon ARM64 GPU Backend + MAP_JIT Execution
    // -------------------------------------------------------------------------
    println!("--- [Track 3] Native Apple Silicon ARM64 GPU Backend + MAP_JIT ---");
    test_native_arm64_gpu(compiler)?;
    println!("  [PASS] Track 3: GPU-emitted AArch64 machine code executed natively via MAP_JIT\n");

    // -------------------------------------------------------------------------
    // Grand Finale: Full End-to-End Integration
    // Modules/Macros/Prelude -> 256B SWAR Lexer -> GPU Monomorphizer ->
    // GPU Polonius Borrowck -> GPU Frontend -> GPU ARM64 -> MAP_JIT + Mach-O!
    // -------------------------------------------------------------------------
    println!(
        "--- [Integration] Full Milestone 3 Pipeline: Modules + Macros + Generics + Traits + Borrowck -> Native ARM64 & Mach-O ---"
    );
    test_full_pipeline_end_to_end(compiler)?;
    test_milestone3_gpu_end_to_end(compiler)?;
    println!("  [PASS] Full Milestone 3 End-to-End Pipeline (VM == Native ARM64 == Standalone Mach-O bit-for-bit)\n");

    // -------------------------------------------------------------------------
    // 100K LOC Stress Test (VM == Native ARM64)
    // -------------------------------------------------------------------------
    println!("--- [Stress] 100K LOC Cold Compile -> Native ARM64 MAP_JIT ---");
    let (big_src, big_loc) = generate_synthetic_rust(100_000);
    let (big_prog, big_arm64) = compiler
        .compile_scalar_arm64(big_src.as_bytes())
        .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;
    let vm_res = vm::execute(&big_prog, "bench_entry", &[7])?;
    let big_arm_gpu_ms = big_arm64.gpu_ms;
    let jit = big_arm64.into_jit()?;
    let arm_res = jit.call("bench_entry", &[7])?;
    if vm_res != arm_res || vm_res != 2654437212 {
        return Err(format!("100K LOC parity mismatch: expected 2654437212, VM={}, ARM64={}", vm_res, arm_res));
    }
    println!(
        "  [PASS] 100K LOC ({} lines, {} fns): MIR={:.2}ms + ARM64={:.2}ms GPU | VM==ARM64==rustc ({})",
        big_loc, big_prog.timings.num_fns, big_prog.timings.total_gpu_ms, big_arm_gpu_ms, arm_res
    );

    println!("\n=== ALL MILESTONE 2 GPU SELF-TESTS PASSED ===");
    Ok(())
}

fn test_native_arm64_gpu(compiler: &GpuCompiler) -> Result<(), String> {
    let src_core = r#"
        fn fib(n: i64) -> i64 {
            if n <= 1 {
                n
            } else {
                fib(n - 1) + fib(n - 2)
            }
        }

        fn gcd(mut a: i64, mut b: i64) -> i64 {
            while b != 0 {
                let t = b;
                b = a % b;
                a = t;
            }
            a
        }

        fn is_prime(n: i64) -> i64 {
            if n < 2 {
                return 0;
            }
            let mut d: i64 = 2;
            while d * d <= n {
                if n % d == 0 {
                    return 0;
                }
                d += 1;
            }
            1
        }

        fn count_primes(limit: i64) -> i64 {
            let mut n = 2;
            let mut count = 0;
            loop {
                if n > limit {
                    break;
                }
                if is_prime(n) == 0 {
                    n += 1;
                    continue;
                }
                count += 1;
                n += 1;
            }
            count
        }

        fn precedence_and_bitwise(x: i64) -> i64 {
            let a = 2 + 3 * 4 - 10 / 2;
            let b = (1 << 5) | (0b1010 & 0xFF) ^ 3;
            let c = -a + -(-5);
            let big: i64 = 0x1_0000_0005;
            let d = (big >> 32) + (big & 0xF);
            a + b + c + d + x
        }

        fn short_circuit(x: i64) -> i64 {
            let a = if false && (10 / x == 1) { 100 } else { 1 };
            let b = if true || (10 / x == 1) { 10 } else { 200 };
            let c = if (x != 0) && (10 / x == 2) { 1000 } else { 0 };
            a + b + c
        }

        fn shadowing_and_if_expr(x: i64) -> i64 {
            let a = x + 1;
            let mut acc = 0;
            {
                let a = a * 10;
                acc += a;
            }
            let pick = if x < 0 {
                -x
            } else if x == 0 {
                99
            } else {
                if x > 10 { x * 2 } else { x + 5 }
            };
            acc + a + pick
        }

        fn add3(a: i64, b: i64, c: i64) -> i64 {
            a + b + c
        }

        fn nested_calls(n: i64) -> i64 {
            add3(fib(n), gcd(48, 18), add3(1, 2, fib(n - 1)))
        }
    "#;

    let (prog, arm_bin) = compiler
        .compile_scalar_arm64(src_core.as_bytes())
        .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;

    // Verify GPU-emitted ARM64 words match the CPU reference bit-for-bit!
    let cpu_ref = Arm64Backend::compile_cpu_reference(&prog)?;
    if arm_bin.words != cpu_ref.words {
        return Err(format!(
            "GPU ARM64 output ({} words) differs from CPU reference ({} words)!",
            arm_bin.words.len(),
            cpu_ref.words.len()
        ));
    }
    println!(
        "  [PASS] GPU ARM64 machine code ({} AArch64 words, {:.2} ms GPU) matches reference bit-for-bit",
        arm_bin.words.len(),
        arm_bin.gpu_ms
    );

    let jit = arm_bin.into_jit()?;

    let checks: &[(&str, &[i64], i64)] = &[
        ("fib", &[0], 0),
        ("fib", &[1], 1),
        ("fib", &[10], 55),
        ("fib", &[20], 6765),
        ("fib", &[25], 75025),
        ("gcd", &[1071, 462], 21),
        ("count_primes", &[100], 25),
        ("precedence_and_bitwise", &[100], 152),
        ("short_circuit", &[0], 11),
        ("short_circuit", &[5], 1011),
        ("shadowing_and_if_expr", &[5], 76),
        ("shadowing_and_if_expr", &[0], 110),
        ("shadowing_and_if_expr", &[20], 271),
        ("nested_calls", &[7], 30),
    ];

    for &(name, args, expected) in checks {
        let vm_val = vm::execute(&prog, name, args)?;
        let arm_val = jit.call(name, args)?;
        if vm_val != expected || arm_val != expected {
            return Err(format!(
                "Mismatch for `{}`({:?}): expected {}, VM={}, ARM64={}",
                name, args, expected, vm_val, arm_val
            ));
        }
    }

    // Measure native ARM64 vs VM speedup on recursive fib(28)!
    let t_vm = Instant::now();
    let vm_f28 = vm::execute(&prog, "fib", &[28])?;
    let vm_ms = t_vm.elapsed().as_secs_f64() * 1000.0;

    let t_arm = Instant::now();
    let arm_f28 = jit.call("fib", &[28])?;
    let arm_ms = t_arm.elapsed().as_secs_f64() * 1000.0;

    if vm_f28 != 317811 || arm_f28 != 317811 {
        return Err(format!("fib(28) mismatch: VM={}, ARM64={}", vm_f28, arm_f28));
    }
    println!(
        "  [PASS] fib(28) = {} | VM={:.2} ms vs Native ARM64={:.2} ms ({:.1}x faster native!)",
        arm_f28,
        vm_ms,
        arm_ms,
        vm_ms / arm_ms.max(0.001)
    );

    // Check GPU diagnostics still catch invalid code
    let bad_immut = "fn bad(x: i64) -> i64 { x = 5; x }";
    match compiler.compile(bad_immut.as_bytes()) {
        Err(errs) if errs[0].code == ERR_IMMUTABLE_ASSIGN => {}
        other => return Err(format!("Expected ERR_IMMUTABLE_ASSIGN, got {:?}", other.err())),
    }
    let bad_arity = "fn f(a: i64) -> i64 { a } fn g() -> i64 { f(1, 2) }";
    match compiler.compile(bad_arity.as_bytes()) {
        Err(errs) if errs[0].code == ERR_ARITY_MISMATCH => {}
        other => return Err(format!("Expected ERR_ARITY_MISMATCH, got {:?}", other.err())),
    }
    let bad_var = "fn f() -> i64 { missing_var + 1 }";
    match compiler.compile(bad_var.as_bytes()) {
        Err(errs) if errs[0].code == ERR_UNKNOWN_VAR => {}
        other => return Err(format!("Expected ERR_UNKNOWN_VAR, got {:?}", other.err())),
    }
    Ok(())
}

/// Exercises EVERY Milestone 2 feature together in a single program compiled on the GPU
/// all the way to native Apple Silicon ARM64 machine code and executed via `MAP_JIT`!
fn test_full_pipeline_end_to_end(compiler: &GpuCompiler) -> Result<(), String> {
    let src = r#"
        const BONUS: i64 = 7;

        fn identity<T>(x: T) -> T {
            x
        }

        fn select_first<A, B>(a: A, _b: B) -> A {
            identity::<A>(a)
        }

        struct Pair<T> {
            first: T,
            second: T,
        }

        impl<T> Pair<T> {
            fn make(a: T, b: T) -> Self {
                Self { first: a, second: b }
            }
        }

        enum Action {
            Add(i64),
            Scale(i64, i64),
            Reset,
        }

        fn apply_action(acc: &mut i64, act: Action) -> i64 {
            match act {
                Action::Add(delta) => {
                    *acc += delta;
                    *acc
                }
                Action::Scale(mul, add) => {
                    *acc = *acc * mul + add;
                    *acc
                }
                Action::Reset => {
                    *acc = 0;
                    0
                }
            }
        }

        fn full_pipeline_test(seed: i64) -> i64 {
            // 1. Generic struct + impl<T> + generic fn chain
            let p: Pair<i64> = Pair::<i64>::make(seed, seed + 10);
            let chosen = select_first::<i64, bool>(p.first + p.second, true);

            // 2. Fixed array + for inclusive range + mutation
            let mut arr: [i64; 4] = [1, 2, 3, 4];
            let mut arr_sum = 0;
            for i in 0..4 {
                arr[i] += chosen;
                arr_sum += arr[i];
            }

            // 3. Mutable reference + enum payload + match destructuring
            let mut total = arr_sum;
            apply_action(&mut total, Action::Add(BONUS));
            apply_action(&mut total, Action::Scale(2, 3));

            // 4. For inclusive range `1..=5` = 15
            let mut range_sum = 0;
            for k in 1..=5 {
                range_sum += k;
            }

            total + range_sum
        }
    "#;

    let (prog, arm_bin) = compiler
        .compile_native_arm64(src.as_bytes())
        .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;

    let arm_gpu_ms = arm_bin.gpu_ms;
    let jit = arm_bin.into_jit()?;

    // Hand verification for seed = 5:
    // p = Pair { first: 5, second: 15 } -> chosen = 20
    // arr starts [1,2,3,4], add 20 each -> [21,22,23,24] -> arr_sum = 90
    // apply Add(7) -> total = 97
    // apply Scale(2, 3) -> total = 97 * 2 + 3 = 197
    // range_sum (1..=5) = 15
    // final = 197 + 15 = 212!
    let expected = 212i64;
    let vm_val = vm::execute(&prog, "full_pipeline_test", &[5])?;
    let arm_val = jit.call("full_pipeline_test", &[5])?;

    if vm_val != expected || arm_val != expected {
        return Err(format!(
            "Full pipeline mismatch: expected {}, VM={}, ARM64={}\nDisassembly:\n{}",
            expected,
            vm_val,
            arm_val,
            vm::disassemble(&prog)
        ));
    }

    println!(
        "  [PASS] full_pipeline_test(5) = {} (MIR: {:.2}ms GPU | ARM64: {} words, {:.2}ms GPU)",
        arm_val,
        prog.timings.total_gpu_ms,
        jit.code_bytes() / 4,
        arm_gpu_ms
    );
    Ok(())
}

/// Exercises Milestone 3 end-to-end on GPU: `mod`/`use`, `macro_rules!`, `println!`, `assert_eq!`,
/// `trait` + default methods, tuples, slices, `&str` + `.rodata`, `if let`, `?`, closures,
/// `VecI64` heap allocation, GPU Polonius borrow checker rejection, AND standalone Mach-O execution!
fn test_milestone3_gpu_end_to_end(compiler: &GpuCompiler) -> Result<(), String> {
    let src = r#"
        #![allow(unused)]

        macro_rules! double_add {
            ($a:expr, $b:expr) => { (($a) + ($b)) * 2 };
        }

        mod geom {
            pub trait Measurable {
                fn area(&self) -> i64;
                fn twice_area(&self) -> i64 {
                    self.area() * 2
                }
            }

            #[derive(Copy, Clone)]
            pub struct Box2D {
                pub w: i64,
                pub h: i64,
            }

            impl Measurable for Box2D {
                fn area(&self) -> i64 {
                    self.w * self.h
                }
            }
        }

        use geom::Box2D;

        enum MyRes {
            Ok(i64),
            Err(i64),
        }

        fn checked_div(a: i64, b: i64) -> MyRes {
            if b == 0 {
                MyRes::Err(-1)
            } else {
                MyRes::Ok(a / b)
            }
        }

        fn try_chain(x: i64) -> MyRes {
            let a = checked_div(x, 2)?;
            let b = checked_div(a + 6, 3)?;
            MyRes::Ok(b)
        }

        fn sum_slice(s: &[i64]) -> i64 {
            let mut acc = 0;
            for i in 0..s.len() {
                acc += s[i];
            }
            acc
        }

        fn make_pair(a: i64, b: i64) -> (i64, i64) {
            (a + 1, b * 2)
        }

        fn main() -> i64 {
            let b = Box2D { w: 4, h: 5 };
            let twice = b.twice_area(); // 40

            let (p0, p1) = make_pair(10, 7); // (11, 14)
            let m = double_add!(p0, p1); // 50

            let arr: [i64; 4] = [3, 6, 9, 12];
            let sl = sum_slice(&arr[1..4]); // 6 + 9 + 12 = 27

            let scale = 3;
            let f = |v: i64| v * scale;
            let cl = f(4); // 12

            let mut tr = 0;
            if let MyRes::Ok(v) = try_chain(18) {
                tr = v; // (18/2 + 6)/3 = 5
            }

            let mut v = VecI64::new();
            v.push(100);
            v.push(200);
            let hv = v.get(0) + v.get(1); // 300

            let total = twice + m + sl + cl + tr + hv; // 40+50+27+12+5+300 = 434
            assert_eq!(total, 434);
            println!("ErisM3 total = {}", total);
            0
        }
    "#;

    let (prog, arm_bin) = compiler
        .compile_native_arm64(src.as_bytes())
        .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;

    let (vm_ret, vm_out) = vm::execute_with_io(&prog, "main", &[])?;
    let expected_out = "ErisM3 total = 434\n";
    if vm_ret != 0 || vm_out != expected_out {
        return Err(format!("M3 VM mismatch: ret={}, out={:?}", vm_ret, vm_out));
    }

    // Emit and execute standalone zero-linker Mach-O binary!
    let macho_path = std::env::temp_dir().join("eris_m3_selftest_bin");
    let stats = crate::macho::emit_macho_executable(&arm_bin, "main", &macho_path)?;
    let cmd_out = std::process::Command::new(&macho_path)
        .output()
        .map_err(|e| format!("failed to run emitted Mach-O binary: {}", e))?;
    let _ = std::fs::remove_file(&macho_path);
    let macho_stdout = String::from_utf8_lossy(&cmd_out.stdout);
    if !cmd_out.status.success() || macho_stdout != expected_out {
        return Err(format!("M3 Mach-O mismatch: status={:?}, stdout={:?}", cmd_out.status, macho_stdout));
    }

    let jit = arm_bin.into_jit()?;
    let (jit_ret, jit_out) = jit.call_with_io("main", &[])?;
    if jit_ret != 0 || jit_out != expected_out {
        return Err(format!("M3 MAP_JIT mismatch: ret={}, out={:?}", jit_ret, jit_out));
    }

    // Verify GPU Polonius Borrow Checker catches conflicts & use-after-move cleanly!
    let bad_borrow = "fn bad() -> i64 { let mut x = 1; let r = &x; x = 2; *r }";
    match compiler.compile_rust(bad_borrow.as_bytes()) {
        Err(errs) if errs.iter().any(|e| e.code == ERR_BORROW_CONFLICT) => {}
        other => return Err(format!("Expected GPU ERR_BORROW_CONFLICT, got {:?}", other.err())),
    }
    let bad_move =
        "struct S { a: i64 } fn take(s: S) -> i64 { s.a } fn bad() -> i64 { let s = S { a: 1 }; take(s); s.a }";
    match compiler.compile_rust(bad_move.as_bytes()) {
        Err(errs) if errs.iter().any(|e| e.code == ERR_USE_AFTER_MOVE) => {}
        other => return Err(format!("Expected GPU ERR_USE_AFTER_MOVE, got {:?}", other.err())),
    }

    println!(
        "  [PASS] M3 full stack (mod/macro/trait/tuple/slice/closure/?/VecI64/println!/Mach-O {}B + GPU borrowck)",
        stats.total_bytes
    );
    Ok(())
}
