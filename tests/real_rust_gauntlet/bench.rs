//! Native ARM64 Mach-O runtime benchmark comparing ErisRustCompiler vs `rustc -O2`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use erisrustcompiler::arm64::{Arm64Backend, build_fn_metas};
use erisrustcompiler::{macho, vm};

use crate::pipeline::compile_full_verbatim_pipeline;

#[test]
#[ignore]
fn bench_native_runtime_vs_rustc() {
    use std::time::Instant;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let full = root.join("examples/bench_compute.rs");
    let out_dir = root.join("target/debug/gauntlet_bins");
    fs::create_dir_all(&out_dir).unwrap();

    // 1. Compile with rustc -O0 and rustc -O2
    let rustc_o0 = out_dir.join("bench_compute_rustc_o0");
    let rustc_o2 = out_dir.join("bench_compute_rustc_o2");
    for (opt, bin) in [("-Copt-level=0", &rustc_o0), ("-Copt-level=2", &rustc_o2)] {
        let _ = fs::remove_file(bin);
        let st = Command::new("/opt/homebrew/opt/rustup/bin/rustc")
            .args(["-A", "warnings", "--edition", "2024", opt])
            .arg(&full)
            .arg("-o")
            .arg(bin)
            .output()
            .expect("rustc failed");
        assert!(st.status.success(), "rustc {} failed: {}", opt, String::from_utf8_lossy(&st.stderr));
    }

    // 2. Compile with ErisRustCompiler (+ MIR Optimizer) -> standalone Mach-O + MAP_JIT
    let raw_prog = compile_full_verbatim_pipeline(&full, true).expect("ErisRustCompiler failed");
    let prog = erisrustcompiler::opt::optimize_cpu_reference(&raw_prog);
    if std::env::var("ERIS_DUMP_MIR").is_ok() {
        println!("{}", vm::disassemble(&prog));
        for m in build_fn_metas(&prog).unwrap() {
            println!(
                "Arm64FnMeta pc={} len={} params={} fp_mask=0x{:x} max_regs={} flags=0x{:x}",
                m.pc,
                m.code_len,
                m.param_count & 0x1FF,
                m.param_count >> 9,
                m.max_regs & 0xFFFF,
                m.max_regs >> 16
            );
        }
    }
    let arm_bin = Arm64Backend::compile_cpu_reference(&prog).expect("ARM64 backend failed");
    let eris_words = arm_bin.words.len();
    let eris_bin = out_dir.join("bench_compute_eris");
    macho::emit_macho_executable(&arm_bin, "main", &eris_bin).expect("Mach-O emit failed");

    // 3. Time standalone executables (best of 3 runs)
    let time_bin = |bin: &Path| -> (f64, String) {
        let mut best = f64::MAX;
        let mut out_s = String::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            let res = Command::new(bin).output().expect("exec failed");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(res.status.success(), "binary {:?} failed", bin);
            if ms < best {
                best = ms;
            }
            out_s = String::from_utf8_lossy(&res.stdout).into_owned();
        }
        (best, out_s)
    };

    let (o0_ms, o0_out) = time_bin(&rustc_o0);
    let (o2_ms, o2_out) = time_bin(&rustc_o2);
    let (eris_ms, eris_out) = time_bin(&eris_bin);
    let _ = fs::remove_file(&rustc_o0);
    let _ = fs::remove_file(&rustc_o2);
    let _ = fs::remove_file(&eris_bin);
    assert_eq!(o0_out, o2_out);
    assert_eq!(eris_out, o2_out, "Eris output != rustc output!");

    // 4. Per-kernel MAP_JIT breakdown
    let jit = arm_bin.into_jit().unwrap();
    let time_fn = |name: &str, args: &[i64]| -> (f64, i64) {
        let mut best = f64::MAX;
        let mut ret = 0;
        for _ in 0..3 {
            let t0 = Instant::now();
            ret = jit.call(name, args).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ms < best {
                best = ms;
            }
        }
        (best, ret)
    };
    let (fib_ms, fib_r) = time_fn("fib", &[35]);
    let (sieve_ms, sieve_r) = time_fn("run_sieve", &[500]);
    let (qsort_ms, qsort_r) = time_fn("run_qsort", &[200]);
    let (sha_ms, sha_r) = time_fn("run_sha256_bench", &[2000]);

    println!("\n=== NATIVE ARM64 RUNTIME BENCHMARK ===");
    println!(
        "MIR insns: {} | ARM64 words: {} ({:.1} KB)",
        prog.code.len(),
        eris_words,
        (eris_words * 4) as f64 / 1024.0
    );
    println!("Output: {}", eris_out.trim());
    println!("  Standalone Mach-O (Eris): {:7.2} ms", eris_ms);
    println!("  Standalone rustc -O0:     {:7.2} ms  (Eris vs -O0: {:.2}x)", o0_ms, o0_ms / eris_ms);
    println!("  Standalone rustc -O2:     {:7.2} ms  (Eris vs -O2: {:.2}x)", o2_ms, eris_ms / o2_ms);
    println!(
        "  Per-kernel MAP_JIT: fib(35)={:.2}ms ({}) | sieve={:.2}ms ({}) | qsort={:.2}ms ({}) | sha256={:.2}ms ({})",
        fib_ms, fib_r, sieve_ms, sieve_r, qsort_ms, qsort_r, sha_ms, sha_r
    );
    println!(
        "  Unopt MIR: {} -> Opt MIR: {} ({:.1}% reduction)",
        raw_prog.code.len(),
        prog.code.len(),
        (1.0 - prog.code.len() as f64 / raw_prog.code.len() as f64) * 100.0
    );

    // 5. Floating-Point Showcase Benchmark (`examples/raytracer_mandelbrot.rs`) — Hardware FP `d`-register allocator!
    let fp_full = root.join("examples/raytracer_mandelbrot.rs");
    let fp_o0 = out_dir.join("raytracer_rustc_o0");
    let fp_o2 = out_dir.join("raytracer_rustc_o2");
    for (opt, bin) in [("-Copt-level=0", &fp_o0), ("-Copt-level=2", &fp_o2)] {
        let _ = fs::remove_file(bin);
        let st = Command::new("/opt/homebrew/opt/rustup/bin/rustc")
            .args(["-A", "warnings", "--edition", "2024", opt])
            .arg(&fp_full)
            .arg("-o")
            .arg(bin)
            .output()
            .expect("rustc fp failed");
        assert!(st.status.success(), "rustc {} fp failed: {}", opt, String::from_utf8_lossy(&st.stderr));
    }
    let fp_raw = compile_full_verbatim_pipeline(&fp_full, true).expect("Eris fp failed");
    let fp_prog = erisrustcompiler::opt::optimize_cpu_reference(&fp_raw);
    let fp_metas = build_fn_metas(&fp_prog).unwrap();
    if std::env::var("ERIS_DUMP_FP_MIR").is_ok() {
        for (idx, m) in fp_metas.iter().enumerate() {
            println!(
                "FP fn#{} pc={} len={} params={} fp_mask=0x{:x} max_regs={} flags=0x{:x}",
                idx,
                m.pc,
                m.code_len,
                m.param_count & 0x1FF,
                m.param_count >> 9,
                m.max_regs & 0xFFFF,
                m.max_regs >> 16
            );
        }
        println!("{}", vm::disassemble(&fp_prog));
    }
    let fp_dregs: u32 = fp_metas.iter().map(|m| (m.param_count >> 9).count_ones()).sum();
    let fp_arm = Arm64Backend::compile_cpu_reference(&fp_prog).expect("ARM64 fp failed");
    let fp_words = fp_arm.words.len();
    let fp_eris = out_dir.join("raytracer_eris");
    macho::emit_macho_executable(&fp_arm, "main", &fp_eris).expect("Mach-O fp emit failed");
    let (fp_o0_ms, fp_o0_out) = time_bin(&fp_o0);
    let (fp_o2_ms, fp_o2_out) = time_bin(&fp_o2);
    let (fp_eris_ms, fp_eris_out) = time_bin(&fp_eris);
    let _ = fs::remove_file(&fp_o0);
    let _ = fs::remove_file(&fp_o2);
    let _ = fs::remove_file(&fp_eris);
    assert_eq!(fp_o0_out, fp_o2_out);
    assert_eq!(fp_eris_out, fp_o2_out, "Eris FP output != rustc output!");
    println!("\n=== FLOATING-POINT BENCHMARK (raytracer_mandelbrot.rs) ===");
    println!(
        "MIR insns: {} -> {} | ARM64 words: {} ({:.1} KB) | Promoted FP d-regs: {}",
        fp_raw.code.len(),
        fp_prog.code.len(),
        fp_words,
        (fp_words * 4) as f64 / 1024.0,
        fp_dregs
    );
    println!("  Standalone Mach-O (Eris): {:7.2} ms", fp_eris_ms);
    println!("  Standalone rustc -O0:     {:7.2} ms  (Eris vs -O0: {:.2}x)", fp_o0_ms, fp_o0_ms / fp_eris_ms);
    println!("  Standalone rustc -O2:     {:7.2} ms  (Eris vs -O2: {:.2}x)", fp_o2_ms, fp_eris_ms / fp_o2_ms);
}
