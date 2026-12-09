//! Compile the demo programs, run them, check their output, `codesign -v` them, and print timings.

use std::process::Command;
use std::time::Instant;

use concorde_codegen::compile::Backend;
use concorde_codegen::demos;
use concorde_codegen::ir::ModuleBuf;
use concorde_gpu::MetalContext;

fn run_check(name: &str, path: &str, expect: &str) -> bool {
    let out = Command::new(path).output().expect("spawn");
    let got = String::from_utf8_lossy(&out.stdout).to_string();
    let ok = out.status.success() && got == expect;
    let cs = Command::new("codesign").args(["-v", "--verbose=2", path]).output().unwrap();
    println!(
        "  run: status={:?} stdout_ok={} codesign -v: {} ({})",
        out.status.code(),
        got == expect,
        if cs.status.success() { "ok" } else { "FAILED" },
        String::from_utf8_lossy(&cs.stderr).lines().next().unwrap_or("")
    );
    if !ok {
        println!(
            "  expected {:?}\n  got      {:?}\n  signal {:?} stderr {}",
            expect,
            got,
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = name;
    ok && cs.status.success()
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| std::env::temp_dir().to_string_lossy().to_string());
    let salt = std::env::var("CONCORDE_SALT").ok();
    let t0 = Instant::now();
    let mut ctx = MetalContext::empty().unwrap();
    let t_dev = t0.elapsed().as_secs_f64() * 1e3;
    let (be, setup) = Backend::new(&mut ctx, salt.as_deref()).unwrap();
    println!(
        "device+queue {t_dev:.2} ms; shaders+pipelines {:.2} ms; stencil upload {:.3} ms",
        setup.shaders_ms, setup.stencil_upload_ms
    );
    let mut all_ok = true;
    type Mk = Box<dyn Fn(&MetalContext) -> Result<ModuleBuf, String>>;
    let progs: Vec<(&str, Mk, String)> = vec![
        ("hello", Box::new(demos::hello), "Hello, world!\n".to_string()),
        ("fib_sum", Box::new(demos::fib_sum), demos::fib_expected()),
        ("tree300", Box::new(|g| demos::tree(g, 300)), demos::tree_expected(300)),
        ("tree50k", Box::new(|g| demos::tree(g, 50_000)), demos::tree_expected(50_000)),
    ];
    for (name, mk, expect) in progs {
        let t = Instant::now();
        let m = mk(&ctx).unwrap();
        let build_ms = t.elapsed().as_secs_f64() * 1e3;
        let path = format!("{dir}/{name}");
        match be.compile(&ctx, &m, &path, true) {
            Ok(tm) => {
                println!("{name}: {} ops, build IR {build_ms:.2} ms; {tm:?}", m.n_ops);
                all_ok &= run_check(name, &path, &expect);
            }
            Err(e) => {
                println!("{name}: COMPILE ERROR {e}");
                all_ok = false;
            }
        }
    }
    println!("{}", if all_ok { "ALL OK" } else { "FAILURES" });
}
