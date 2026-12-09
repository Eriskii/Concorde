//! End to end: GPU codegen -> runnable signed executables. Needs a Metal device.

use std::process::Command;
use std::time::Instant;

use concorde_codegen::compile::Backend;
use concorde_codegen::{demos, opcheck};
use concorde_gpu::MetalContext;

fn out_dir() -> String {
    let d = format!("{}/concorde-codegen-e2e", env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(path: &str) -> (bool, String) {
    let out = Command::new(path).output().expect("spawn generated executable");
    (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string())
}

fn codesign_ok(path: &str) -> bool {
    Command::new("codesign").args(["-v", "--strict", path]).output().unwrap().status.success()
}

#[test]
fn demos_run_and_verify() {
    let dir = out_dir();
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    type Mk = Box<dyn Fn(&MetalContext) -> Result<concorde_codegen::ir::ModuleBuf, String>>;
    let progs: Vec<(&str, Mk, String)> = vec![
        ("hello", Box::new(demos::hello), "Hello, world!\n".into()),
        ("fib_sum", Box::new(demos::fib_sum), demos::fib_expected()),
        ("tree300", Box::new(|g| demos::tree(g, 300)), demos::tree_expected(300)),
        ("tree50k", Box::new(|g| demos::tree(g, 50_000)), demos::tree_expected(50_000)),
    ];
    for (name, mk, expect) in progs {
        let m = mk(&ctx).unwrap();
        let path = format!("{dir}/{name}");
        be.compile(&ctx, &m, &path, true).unwrap();
        assert!(codesign_ok(&path), "{name}: codesign -v failed");
        let (ok, stdout) = run(&path);
        assert!(ok, "{name}: exit status");
        assert_eq!(stdout, expect, "{name}: output");
    }
}

/// Every stencil family executes and matches an expected value computed in Rust (23k checks).
#[test]
fn opcheck_program_reports_zero_failures() {
    let dir = out_dir();
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let (m, names) = opcheck::build(&ctx).unwrap();
    assert!(names.len() > 20_000);
    let path = format!("{dir}/opcheck");
    be.compile(&ctx, &m, &path, true).unwrap();
    assert!(codesign_ok(&path));
    let (ok, stdout) = run(&path);
    let fails: Vec<String> =
        stdout.lines().filter_map(|l| l.parse::<usize>().ok().and_then(|i| names.get(i)).cloned()).take(10).collect();
    assert!(ok, "exit status");
    assert_eq!(stdout, "0\n", "failing checks (first ones): {fails:?}");
}

/// Codegen errors are reported, not silently dropped: a slot that cannot be addressed names the op.
#[test]
fn unaddressable_slot_is_an_error() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, ModuleBuf};
    use concorde_codegen::opcodes::*;
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 1 }).unwrap();
    let f = m.declare_func();
    m.entry_func = f.0;
    let mut b = FuncBuilder::new(&mut m, f, 0);
    b.op(OP_CONST, TY_I8, 0, 5000, 1, 0); // byte slot beyond the 4 KiB reach
    b.ret();
    b.finish();
    let path = format!("{}/bad", out_dir());
    let err = be.compile(&ctx, &m, &path, false).unwrap_err();
    assert!(err.contains("does not fit"), "{err}");
    assert!(!std::path::Path::new(&path).exists(), "failed compile must not leave a binary");
}

/// Architecture rule 8: every library compiles in under a second, cold (kernel names salted to defeat the cache).
#[test]
fn libraries_compile_cold_in_under_a_second() {
    let mut ctx = MetalContext::empty().unwrap();
    let salt = format!("t{}", std::process::id());
    let t = Instant::now();
    let (_, setup) = Backend::new(&mut ctx, Some(&salt)).unwrap();
    assert!(setup.shaders_ms < 1000.0, "setup took {:.0} ms", setup.shaders_ms);
    for lib in ctx.libraries() {
        let ms = lib.compile_ms + lib.pipelines_ms();
        assert!(ms < 1000.0, "library {} took {ms:.0} ms", lib.label);
    }
    eprintln!("cold shader setup {:.0} ms (test total {:.0} ms)", setup.shaders_ms, t.elapsed().as_secs_f64() * 1e3);
}

/// Same IR in, byte-identical executable out (architecture principle 7).
#[test]
fn output_is_deterministic() {
    let dir = out_dir();
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let mut bytes = Vec::new();
    for i in 0..3 {
        let m = demos::tree(&ctx, 2000).unwrap();
        // The code signature embeds the file name as identifier, so compile to the same path each time.
        let path = format!("{dir}/det");
        let _ = i;
        be.compile(&ctx, &m, &path, true).unwrap();
        bytes.push(std::fs::read(&path).unwrap());
    }
    assert!(bytes[0] == bytes[1] && bytes[1] == bytes[2], "executables differ between runs");
}
