mod bench;
mod bytecode;
mod compiler;
mod metal;
mod vm;

use std::env;
use std::fs;
use std::process;

use compiler::GpuCompiler;

fn print_usage() {
    eprintln!(
        "ErisRustCompiler — Cold-start Metal GPU-parallel Rust compiler\n\n\
         Usage:\n  \
           erisrustcompiler selftest\n  \
           erisrustcompiler bench [--loc <N>] [--iters <K>]\n  \
           erisrustcompiler gen <loc> <out.rs>\n  \
           erisrustcompiler run <file.rs> [fn_name] [i64_args...]\n  \
           erisrustcompiler disasm <file.rs>"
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
                    _ => i += 1,
                }
            }
            if let Err(e) = bench::run_benchmark(&compiler, loc, iters) {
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
            let prog = match compiler.compile(&src) {
                Ok(p) => p,
                Err(errs) => {
                    for e in errs {
                        eprintln!("{}", e);
                    }
                    process::exit(1);
                }
            };
            let fn_name = if args.len() >= 4 { args[3].as_str() } else { "main" };
            let fn_args: Vec<i64> = args[4..]
                .iter()
                .map(|s| {
                    s.parse::<i64>().unwrap_or_else(|_| {
                        eprintln!("Invalid i64 argument: '{}'", s);
                        process::exit(1);
                    })
                })
                .collect();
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
        "disasm" => {
            if args.len() < 3 {
                print_usage();
                process::exit(1);
            }
            let src = fs::read(&args[2]).unwrap_or_else(|e| {
                eprintln!("Failed to read '{}': {}", args[2], e);
                process::exit(1);
            });
            match compiler.compile(&src) {
                Ok(prog) => print!("{}", vm::disassemble(&prog)),
                Err(errs) => {
                    for e in errs {
                        eprintln!("{}", e);
                    }
                    process::exit(1);
                }
            }
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
