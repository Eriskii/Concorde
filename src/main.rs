use std::env;
use std::fs;
use std::path::Path;
use std::process;

use erisrustcompiler::compiler::{CompileOptions, GpuCompiler};
use erisrustcompiler::{bench, vm};

fn print_usage() {
    eprintln!(
        "ErisRustCompiler — Cold-start Metal GPU-parallel Rust compiler\n\n\
         Usage:\n  \
           erisrustcompiler build <entry.rs> -o <out_bin> [--entry main] [--no-borrowck]\n  \
           erisrustcompiler run <entry.rs> [fn_name] [i64_args...] [--native] [--no-borrowck]\n  \
           erisrustcompiler check <entry.rs> [--no-borrowck]\n  \
           erisrustcompiler disasm <entry.rs> [--arm64] [--no-borrowck]\n  \
           erisrustcompiler selftest\n  \
           erisrustcompiler bench [--loc <N>] [--iters <K>] [--arm64] [--frontend]\n  \
           erisrustcompiler gen <loc> <out.rs>"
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
        "build" => {
            if args.len() < 3 {
                print_usage();
                process::exit(1);
            }
            let entry_path = Path::new(&args[2]);
            let mut out_path = entry_path.with_extension("");
            if out_path == entry_path {
                out_path = Path::new("a.out").to_path_buf();
            }
            let mut entry_fn = "main".to_string();
            let mut opts = CompileOptions::default();
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "-o" | "--out" if i + 1 < args.len() => {
                        out_path = Path::new(&args[i + 1]).to_path_buf();
                        i += 2;
                    }
                    "--entry" if i + 1 < args.len() => {
                        entry_fn = args[i + 1].clone();
                        i += 2;
                    }
                    "--no-borrowck" => {
                        opts.run_borrowck = false;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            match compiler.build_macho_from_file(entry_path, &out_path, &entry_fn, opts) {
                Ok((prog, stats)) => {
                    let t = &prog.timings;
                    eprintln!(
                        "[gpu->macho] built '{}' ({} bytes, {} AArch64 words, {}B rodata, ad-hoc signed) \
                         from {} fns in {:.2} ms GPU / {:.2} ms wall (Mach-O emit {:.2} ms)",
                        out_path.display(),
                        stats.total_bytes,
                        stats.code_words,
                        stats.rodata_bytes,
                        t.num_fns,
                        t.total_gpu_ms,
                        t.total_wall_ms,
                        stats.emit_ms,
                    );
                }
                Err(errs) => {
                    for e in errs {
                        eprintln!("{}", e);
                    }
                    process::exit(1);
                }
            }
        }
        "check" => {
            if args.len() < 3 {
                print_usage();
                process::exit(1);
            }
            let entry_path = Path::new(&args[2]);
            let opts = CompileOptions {
                run_preprocess: true,
                run_borrowck: !args[3..].iter().any(|a| a == "--no-borrowck"),
                run_opt: !args[3..].iter().any(|a| a == "--no-opt"),
            };
            match compiler.compile_crate(entry_path, opts) {
                Ok(prog) => {
                    let t = &prog.timings;
                    eprintln!(
                        "[gpu-check] OK: {} bytes ({} tokens, {} fns, {} insns) in {:.2} ms GPU / {:.2} ms wall",
                        t.src_bytes, t.num_tokens, t.num_fns, t.total_insns, t.total_gpu_ms, t.total_wall_ms
                    );
                }
                Err(errs) => {
                    for e in errs {
                        eprintln!("{}", e);
                    }
                    process::exit(1);
                }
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
            let entry_path = Path::new(&args[2]);
            let mut native = false;
            let mut opts = CompileOptions::default();
            let mut positional: Vec<&str> = Vec::new();
            for a in &args[3..] {
                if a == "--native" || a == "--arm64" {
                    native = true;
                } else if a == "--no-borrowck" {
                    opts.run_borrowck = false;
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
                let (prog, arm) = match compiler.compile_crate_arm64(entry_path, opts) {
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
                match jit.call_with_io(fn_name, &fn_args) {
                    Ok((val, stdout)) => {
                        if !stdout.is_empty() {
                            print!("{}", stdout);
                        }
                        if fn_name != "main" || stdout.is_empty() {
                            println!("{}", val);
                        }
                    }
                    Err(e) => {
                        eprintln!("Native ARM64 error: {}", e);
                        process::exit(1);
                    }
                }
            } else {
                let prog = match compiler.compile_crate(entry_path, opts) {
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
                match vm::execute_with_io(&prog, fn_name, &fn_args) {
                    Ok((val, stdout)) => {
                        if !stdout.is_empty() {
                            print!("{}", stdout);
                        }
                        if fn_name != "main" || stdout.is_empty() {
                            println!("{}", val);
                        }
                    }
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
            let entry_path = Path::new(&args[2]);
            let show_arm64 = args[3..].iter().any(|a| a == "--arm64" || a == "--native");
            let opts = CompileOptions {
                run_preprocess: true,
                run_borrowck: !args[3..].iter().any(|a| a == "--no-borrowck"),
                run_opt: !args[3..].iter().any(|a| a == "--no-opt"),
            };
            if show_arm64 {
                match compiler.compile_crate_arm64(entry_path, opts) {
                    Ok((_, arm)) => print!("{}", arm.disassemble_hex()),
                    Err(errs) => {
                        for e in errs {
                            eprintln!("{}", e);
                        }
                        process::exit(1);
                    }
                }
            } else {
                match compiler.compile_crate(entry_path, opts) {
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
