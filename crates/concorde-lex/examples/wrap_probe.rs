//! What the GPU pays to read the CPU lexer's output wrapped without a copy, against ordinary Metal buffers.
//!
//! `cargo run --release -p concorde-lex --example wrap_probe -- [--runs 10]`
//!
//! Each variant runs in a fresh process: lex core + alloc + std on the CPU, make the token arrays Metal buffers
//! (`copy`: fresh `newBufferWithLength` buffers filled by memcpy, the way the GPU lexer's output buffers are
//! allocated; `wrap`: `newBufferWithBytesNoCopy` on the CPU lexer's own memory), then time the first and second
//! command buffer that reads every array once with a trivial kernel.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::NonNull;
use std::time::Instant;

use concorde_lex::cpu::CpuLexer;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

const KERNEL: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
kernel void probe(device const uint* a [[buffer(0)]], device const uint* b [[buffer(1)]], device const uint* c [[buffer(2)]],\n\
                  device const uchar* d [[buffer(3)]], device const uchar* e [[buffer(4)]], device atomic_uint* out [[buffer(5)]],\n\
                  constant uint& n [[buffer(6)]], uint gid [[thread_position_in_grid]]) {\n\
    if (gid < n) { uint x = a[gid] ^ b[gid] ^ c[gid] ^ uint(d[gid]) ^ uint(e[gid]); if (x == 0xDEADBEEFu) atomic_fetch_add_explicit(out, 1u, memory_order_relaxed); }\n}\n";

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        let md = std::fs::symlink_metadata(&p).unwrap();
        if md.is_dir() {
            collect(&p, out);
        } else if md.is_file() && p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn child(mode: &str) {
    let sysroot =
        String::from_utf8(Command::new("rustc").args(["--print", "sysroot"]).output().unwrap().stdout).unwrap();
    let lib = PathBuf::from(sysroot.trim()).join("lib/rustlib/src/rust/library");
    let mut paths = Vec::new();
    for c in ["core", "alloc", "std"] {
        collect(&lib.join(c), &mut paths);
    }
    let lexer = CpuLexer::new(0);
    let loaded = lexer.lex_paths(&paths).unwrap();
    let out = &loaded.lex;
    let n = out.token_count();

    let device = MTLCreateSystemDefaultDevice().unwrap();
    let queue = device.newCommandQueue().unwrap();
    let library = device.newLibraryWithSource_options_error(&NSString::from_str(KERNEL), None).unwrap();
    let f = library.newFunctionWithName(&NSString::from_str("probe")).unwrap();
    let pso = device.newComputePipelineStateWithFunction_error(&f).unwrap();
    let dst = device.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).unwrap();

    let t = Instant::now();
    let bufs: Vec<_> = if mode == "wrap" {
        let m = out.wrap_no_copy(&device).unwrap();
        vec![m.lo, m.hi, m.aux, m.kind, m.flags]
    } else {
        let make = |src: *const u8, bytes: usize| {
            let b = device.newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(src, b.contents().as_ptr().cast::<u8>(), bytes) };
            b
        };
        vec![
            make(out.lo().as_ptr().cast(), n * 4),
            make(out.hi().as_ptr().cast(), n * 4),
            make(out.aux().as_ptr().cast(), n * 4),
            make(out.kind().as_ptr(), n),
            make(out.flags().as_ptr(), n),
        ]
    };
    let make_ms = ms(t);

    let mut times = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        let cmd = queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pso);
        for (i, b) in bufs.iter().enumerate() {
            unsafe { enc.setBuffer_offset_atIndex(Some(b), 0, i) };
        }
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&dst), 0, 5);
            let nn = n as u32;
            enc.setBytes_length_atIndex(NonNull::from(&nn).cast(), 4, 6);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: n, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        let wall = ms(t);
        let gpu = (cmd.GPUEndTime() - cmd.GPUStartTime()) * 1e3;
        times.push((wall, gpu));
    }
    let _: &ProtocolObject<dyn MTLBuffer> = &dst;
    println!(
        "RESULT make={make_ms:.3} first_wall={:.3} first_gpu={:.3} second_wall={:.3} second_gpu={:.3} third_wall={:.3}",
        times[0].0, times[0].1, times[1].0, times[1].1, times[2].0
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("child") {
        return child(&args[1]);
    }
    let runs: usize = args.iter().position(|a| a == "--runs").and_then(|i| args[i + 1].parse().ok()).unwrap_or(10);
    let exe = std::env::current_exe().unwrap();
    for mode in ["copy", "wrap", "copy", "wrap"] {
        let mut cols: Vec<Vec<f64>> = vec![Vec::new(); 6];
        for _ in 0..runs {
            let out = Command::new(&exe).args(["child", mode]).output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            let text = String::from_utf8(out.stdout).unwrap();
            let line = text.lines().find(|l| l.starts_with("RESULT")).unwrap();
            for (i, kv) in line.split_whitespace().skip(1).enumerate() {
                cols[i].push(kv.split_once('=').unwrap().1.parse().unwrap());
            }
        }
        let names = ["make", "first_wall", "first_gpu", "second_wall", "second_gpu", "third_wall"];
        print!("{mode:5}");
        for (name, mut v) in names.iter().zip(cols) {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            print!("  {name} {:.3}", v[v.len() / 2]);
        }
        println!("   (median of {runs}, ms)");
    }
}
