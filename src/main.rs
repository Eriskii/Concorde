use std::env;
use std::fs;
use std::process;

use erisrustcompiler::compiler::GpuCompiler;
use erisrustcompiler::{bench, vm};

fn print_usage() {
    eprintln!(
        "ErisRustCompiler — Cold-start Metal GPU-parallel Rust compiler\n\n\
         Usage:\n  \
           erisrustcompiler selftest\n  \
           erisrustcompiler bench [--loc <N>] [--iters <K>] [--arm64] [--frontend]\n  \
           erisrustcompiler gen <loc> <out.rs>\n  \
           erisrustcompiler run <file.rs> [fn_name] [i64_args...] [--native]\n  \
           erisrustcompiler disasm <file.rs> [--arm64]"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    if args[1] == "gen" {
        if args.len() < 4 {
            print_usage();
            process::exit(1);
        }
        let loc: usize = args[2].parse().unwrap_or(100_000);
        let (src, actual_loc) = bench::generate_synthetic_rust(loc);
        if let Err(e) = fs::write(&args[3], &src) {
            eprintln!("Failed to write '{}': {}", args[3], e);
            process::exit(1);
        }
        eprintln!("Wrote {} lines ({} bytes) to {}", actual_loc, src.len(), args[3]);
        return;
    }

    let compiler = match GpuCompiler::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Fatal: {}", e);
            process::exit(1);
        }
    };

    match args[1].as_str() {
        "selftest" => {
            if let Err(e) = bench::run_selftest(&compiler) {
                eprintln!("SELFTEST FAILED: {}", e);
                process::exit(1);
            }
        }
        "bench" => {
            let mut loc = 1_000_000usize;
            let mut iters = 5usize;
            let mut emit_arm64 = false;
            let mut use_frontend = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--loc" if i + 1 < args.len() => {
                        loc = args[i + 1].parse().unwrap_or(1_000_000);
                        i += 2;
                    }
                    "--iters" if i + 1 < args.len() => {
                        iters = args[i + 1].parse().unwrap_or(5);
                        i += 2;
                    }
                    "--arm64" => {
                        emit_arm64 = true;
                        i += 1;
                    }
                    "--frontend" => {
                        use_frontend = true;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            if let Err(e) = bench::run_benchmark(&compiler, loc, iters, emit_arm64, use_frontend) {
                eprintln!("BENCH FAILED: {}", e);
                process::exit(1);
            }
        }
        "run" => {
            if args.len() < 3 {
                print_usage();
                process::exit(1);
            }
            let src = fs::read(&args[2]).unwrap_or_else(|e| {
                eprintln!("Failed to read '{}': {}", args[2], e);
                process::exit(1);
            });
            let mut native = false;
            let mut positional: Vec<&str> = Vec::new();
            for a in &args[3..] {
                if a == "--native" || a == "--arm64" {
                    native = true;
                } else {
                    positional.push(a.as_str());
                }
            }
            let fn_name = positional.first().copied().unwrap_or("main");
            let fn_args: Vec<i64> = positional
                .iter()
                .skip(1)
                .map(|s| {
                    s.parse::<i64>().unwrap_or_else(|_| {
                        eprintln!("Invalid i64 argument: '{}'", s);
                        process::exit(1);
                    })
                })
                .collect();

            if native {
                let (prog, arm) = match compiler.compile_native_arm64(&src) {
                    Ok(v) => v,
                    Err(errs) => {
                        for e in errs {
                            eprintln!("{}", e);
                        }
                        process::exit(1);
                    }
                };
                let t = &prog.timings;
                eprintln!(
                    "[gpu->arm64] compiled {} bytes ({} tokens, {} fns, {} MIR -> {} AArch64 words) in {:.2} ms GPU ({:.2} ms MIR + {:.2} ms ARM64)",
                    t.src_bytes,
                    t.num_tokens,
                    t.num_fns,
                    t.total_insns,
                    arm.words.len(),
                    t.total_gpu_ms + arm.gpu_ms,
                    t.total_gpu_ms,
                    arm.gpu_ms
                );
                let jit = arm.into_jit().unwrap_or_else(|e| {
                    eprintln!("ARM64 JIT error: {}", e);
                    process::exit(1);
                });
                match jit.call(fn_name, &fn_args) {
                    Ok(val) => println!("{}", val),
                    Err(e) => {
                        eprintln!("Native ARM64 error: {}", e);
                        process::exit(1);
                    }
                }
            } else {
                let prog = match compiler.compile_rust(&src) {
                    Ok(p) => p,
                    Err(errs) => {
                        for e in errs {
                            eprintln!("{}", e);
                        }
                        process::exit(1);
                    }
                };
                let t = &prog.timings;
                eprintln!(
                    "[gpu] compiled {} bytes ({} tokens, {} fns, {} insns) in {:.2} ms GPU / {:.2} ms wall",
                    t.src_bytes, t.num_tokens, t.num_fns, t.total_insns, t.total_gpu_ms, t.total_wall_ms
                );
                match vm::execute(&prog, fn_name, &fn_args) {
                    Ok(val) => println!("{}", val),
                    Err(e) => {
                        eprintln!("VM error: {}", e);
                        process::exit(1);
                    }
                }
            }
        }
        "disasm" => {
            if args.len() < 3 {
                print_usage();
                process::exit(1);
            }
            let src = fs::read(&args[2]).unwrap_or_else(|e| {
                eprintln!("Failed to read '{}': {}", args[2], e);
                process::exit(1);
            });
            let show_arm64 = args[3..].iter().any(|a| a == "--arm64" || a == "--native");
            if show_arm64 {
                match compiler.compile_native_arm64(&src) {
                    Ok((_, arm)) => print!("{}", arm.disassemble_hex()),
                    Err(errs) => {
                        for e in errs {
                            eprintln!("{}", e);
                        }
                        process::exit(1);
                    }
                }
            } else {
                match compiler.compile_rust(&src) {
                    Ok(prog) => print!("{}", vm::disassemble(&prog)),
                    Err(errs) => {
                        for e in errs {
                            eprintln!("{}", e);
                        }
                        process::exit(1);
                    }
                }
            }
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
