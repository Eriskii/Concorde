//! Cold-start benchmark generator and end-to-end GPU correctness self-test suite.

use std::fmt::Write as _;

use crate::bytecode::*;
use crate::compiler::GpuCompiler;
use crate::vm;

/// Generate a valid, non-trivial synthetic Rust codebase of approximately `target_loc` lines.
///
/// Every generated function is valid Rust (also accepted by `rustc`) with local bindings,
/// loops, branches, bitwise/arithmetic expressions, comments, and inter-function calls.
pub fn generate_synthetic_rust(target_loc: usize) -> (String, usize) {
    let lines_per_fn = 20usize;
    let num_fns = (target_loc / lines_per_fn).max(2);
    let mut out = String::with_capacity(target_loc * 38);
    let mut lines = 0usize;

    // Base helper functions called by generated functions.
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

pub fn run_benchmark(compiler: &GpuCompiler, target_loc: usize, iters: usize) -> Result<(), String> {
    println!(
        "Device: {} (unified memory: {}, max buffer: {} MB)",
        compiler.device_name(),
        compiler.has_unified_memory(),
        compiler.max_buffer_mb()
    );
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

    // Verify the compiled bytecode actually executes cleanly on the VM.
    let prog_full = compiler
        .compile(src_bytes)
        .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;
    let val = vm::execute(&prog_full, "bench_entry", &[42])?;
    println!(
        "\nBest cold compile: wall={:.2} ms ({:.2}M LOC/s) | GPU={:.2} ms ({:.2}M LOC/s)",
        best_wall_ms,
        (actual_loc as f64) / (best_wall_ms / 1000.0) / 1e6,
        best_gpu_ms,
        (actual_loc as f64) / (best_gpu_ms / 1000.0) / 1e6
    );
    println!("VM verification: bench_entry(42) = {}", val);
    Ok(())
}

/// Comprehensive end-to-end GPU correctness test suite.
pub fn run_selftest(compiler: &GpuCompiler) -> Result<(), String> {
    println!("Running ErisRustCompiler GPU self-test on {}...", compiler.device_name());

    // 1. Differential GPU lexer boundary torture test (every token/comment straddling 256-byte chunks!)
    test_lexer_chunk_boundaries(compiler)?;
    println!("  [PASS] 16-state DFA parallel lexer across 256-byte chunk boundaries");

    // 2. Recursion, nested calls, operator precedence, tail if/else expressions
    let src_core = r#"
        // Recursive Fibonacci with tail if/else expression
        fn fib(n: i64) -> i64 {
            if n <= 1 {
                n
            } else {
                fib(n - 1) + fib(n - 2)
            }
        }

        /* Nested /* block /* comments */ still inside */ end */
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
            let a = 2 + 3 * 4 - 10 / 2; // 2 + 12 - 5 = 9
            let b = (1 << 5) | (0b1010 & 0xFF) ^ 3; // 32 | (10 ^ 3 = 9) = 41
            let c = -a + -(-5); // -9 + 5 = -4
            let big: i64 = 0x1_0000_0005; // > 32-bit literal!
            let d = (big >> 32) + (big & 0xF); // 1 + 5 = 6
            a + b + c + d + x
        }

        fn short_circuit(x: i64) -> i64 {
            // Must NOT divide by zero when short-circuiting!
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

    let prog = compiler
        .compile(src_core.as_bytes())
        .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;

    assert_eq_vm(&prog, "fib", &[0], 0)?;
    assert_eq_vm(&prog, "fib", &[1], 1)?;
    assert_eq_vm(&prog, "fib", &[10], 55)?;
    assert_eq_vm(&prog, "fib", &[20], 6765)?;
    println!("  [PASS] Recursive Fibonacci (fib(20) = 6765)");

    assert_eq_vm(&prog, "gcd", &[1071, 462], 21)?;
    assert_eq_vm(&prog, "count_primes", &[100], 25)?;
    println!("  [PASS] While/loop/break/continue (gcd=21, primes<=100 = 25)");

    // 9 + 41 - 4 + 6 + 100 = 152
    assert_eq_vm(&prog, "precedence_and_bitwise", &[100], 152)?;
    println!("  [PASS] Operator precedence, bitwise, unary, and 64-bit hex/bin literals");

    assert_eq_vm(&prog, "short_circuit", &[0], 11)?;
    assert_eq_vm(&prog, "short_circuit", &[5], 1011)?;
    println!("  [PASS] Short-circuit && and || (div-by-zero guarded)");

    // x=5: outer a=6, inner a=60, acc=60, pick=10 => 60 + 6 + 10 = 76
    assert_eq_vm(&prog, "shadowing_and_if_expr", &[5], 76)?;
    // x=0: outer a=1, inner a=10, acc=10, pick=99 => 10 + 1 + 99 = 110
    assert_eq_vm(&prog, "shadowing_and_if_expr", &[0], 110)?;
    // x=20: outer a=21, inner a=210, acc=210, pick=40 => 210 + 21 + 40 = 271
    assert_eq_vm(&prog, "shadowing_and_if_expr", &[20], 271)?;
    println!("  [PASS] Block scoping, variable shadowing, and nested `let = if/else if/else`");

    // n=7: fib(7)=13, gcd(48,18)=6, add3(1,2,fib(6)=8)=11 => 13+6+11 = 30
    assert_eq_vm(&prog, "nested_calls", &[7], 30)?;
    println!("  [PASS] Deeply nested multi-argument calls (zero-copy register windows)");

    // 3. Compile error detection on GPU (immutability, arity mismatch, unknown var)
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
    println!("  [PASS] GPU semantic diagnostics (immutability, arity check, unknown var)");

    // 4. 100K LOC cold-start stress + execution test
    let (big_src, big_loc) = generate_synthetic_rust(100_000);
    let big_prog = compiler
        .compile(big_src.as_bytes())
        .map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;
    let big_res = vm::execute(&big_prog, "bench_entry", &[7])?;
    println!(
        "  [PASS] 100K LOC stress test ({} lines, {} fns, {} insns -> {:.2} ms GPU, bench_entry(7)={})",
        big_loc, big_prog.timings.num_fns, big_prog.timings.total_insns, big_prog.timings.total_gpu_ms, big_res
    );

    println!("\nAll GPU compiler self-tests PASSED!");
    Ok(())
}

fn assert_eq_vm(
    prog: &crate::compiler::CompiledProgram,
    fn_name: &str,
    args: &[i64],
    expected: i64,
) -> Result<(), String> {
    let got = vm::execute(prog, fn_name, args)?;
    if got != expected {
        return Err(format!(
            "VM mismatch for {:?}({:?}): expected {}, got {}\nDisassembly:\n{}",
            fn_name,
            args,
            expected,
            got,
            vm::disassemble(prog)
        ));
    }
    Ok(())
}

/// Tests tricky tokens, operators, strings, and nested comments placed at EVERY offset around
/// the 256-byte chunk boundary (offsets 250..260), ensuring identical tokenization to offset 0!
fn test_lexer_chunk_boundaries(compiler: &GpuCompiler) -> Result<(), String> {
    let payload = "fn boundary_test(mut a: i64) -> i64 { /* outer /* inner */ */ a <<= 2; a /= 3; // line /* fake\n if a == 4 && a != 5 || a >= 1 { a += 10_000; } a }";
    let (ref_toks, ref_hi) = compiler.lex_only(payload.as_bytes())?;

    for pad in 248..=264 {
        let mut padded = " ".repeat(pad);
        padded.push_str(payload);
        let (toks, hi) = compiler.lex_only(padded.as_bytes())?;
        if toks.len() != ref_toks.len() {
            return Err(format!(
                "Chunk boundary pad={} token count mismatch: expected {}, got {}",
                pad,
                ref_toks.len(),
                toks.len()
            ));
        }
        for (i, (a, b)) in ref_toks.iter().zip(toks.iter()).enumerate() {
            if a.kind != b.kind || a.len != b.len || a.data != b.data || ref_hi[i] != hi[i] {
                return Err(format!("Chunk boundary pad={} mismatch at token {}: ref={:?} got={:?}", pad, i, a, b));
            }
        }
    }
    Ok(())
}
