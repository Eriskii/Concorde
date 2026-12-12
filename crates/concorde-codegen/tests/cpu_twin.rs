//! The CPU twin must produce byte-identical executables to the GPU path. Run with `--test-threads=1` (GPU safety).

use std::process::Command;

use concorde_codegen::compile::Backend;
use concorde_codegen::cpu::CpuBackend;
use concorde_codegen::ir::ModuleBuf;
use concorde_codegen::randir::{Params, random_module};
use concorde_codegen::{demos, opcheck};
use concorde_gpu::MetalContext;

fn dirs() -> (String, String) {
    let base = format!("{}/concorde-codegen-twin", env!("CARGO_TARGET_TMPDIR"));
    let (g, c) = (format!("{base}/gpu"), format!("{base}/cpu"));
    std::fs::create_dir_all(&g).unwrap();
    std::fs::create_dir_all(&c).unwrap();
    (g, c)
}

fn codesign_ok(path: &str) -> bool {
    Command::new("codesign").args(["-v", "--strict", path]).output().unwrap().status.success()
}

/// Compile with both back ends under the same file name; assert identical bytes (or identical errors).
fn both(ctx: &MetalContext, be: &Backend, cpu: &CpuBackend, m: &ModuleBuf, name: &str) -> Option<(String, Vec<u8>)> {
    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/{name}"), format!("{c}/{name}"));
    let rg = be.compile(ctx, m, &gp, true);
    let rc = cpu.compile(m, &cp);
    match (rg, rc) {
        (Ok(_), Ok(_)) => {
            let (a, b) = (std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap());
            assert_eq!(a.len(), b.len(), "{name}: file sizes differ");
            if let Some(i) = a.iter().zip(&b).position(|(x, y)| x != y) {
                panic!("{name}: first differing byte at {i:#x} of {:#x}", a.len());
            }
            Some((cp, b))
        }
        (Err(a), Err(b)) => {
            assert_eq!(a, b, "{name}: error messages differ");
            None
        }
        (a, b) => panic!("{name}: GPU ok={} CPU ok={}", a.is_ok(), b.is_ok()),
    }
}

fn run(path: &str) -> (bool, String) {
    let out = Command::new(path).output().unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string())
}

#[test]
fn demos_and_opcheck_identical_and_run() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    type Mk = Box<dyn Fn(&MetalContext) -> Result<ModuleBuf, String>>;
    let progs: Vec<(&str, Mk, String)> = vec![
        ("hello", Box::new(demos::hello), "Hello, world!\n".into()),
        ("fib_sum", Box::new(demos::fib_sum), demos::fib_expected()),
        ("tree300", Box::new(|g| demos::tree(g, 300)), demos::tree_expected(300)),
        ("tree50k", Box::new(|g| demos::tree(g, 50_000)), demos::tree_expected(50_000)),
        ("opcheck", Box::new(|g| opcheck::build(g).map(|r| r.0)), "0\n".into()),
    ];
    for (name, mk, expect) in progs {
        let m = mk(&ctx).unwrap();
        let (path, _) = both(&ctx, &be, &cpu, &m, name).expect("compiles");
        assert!(codesign_ok(&path), "{name}: codesign");
        let (ok, out) = run(&path);
        assert!(ok, "{name}: exit");
        assert_eq!(out, expect, "{name}: output");
    }
}

#[test]
fn random_ir_identical() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let mut compiled = 0;
    for seed in 0..24u64 {
        let p = Params {
            funcs: 3 + (seed as usize % 7) * 20,
            ops_per_func: 40 + (seed as usize % 5) * 120,
            blocks_per_func: 6,
            wild_one_in: 0,
        };
        let m = random_module(&ctx, seed, &p).unwrap();
        assert!(both(&ctx, &be, &cpu, &m, &format!("rand{seed}")).is_some(), "seed {seed} should compile");
        compiled += 1;
    }
    // Wild fields: both must fail identically (same op index), or both succeed.
    let mut errors = 0;
    for seed in 100..160u64 {
        let p = Params { funcs: 6, ops_per_func: 200, blocks_per_func: 4, wild_one_in: 1500 };
        let m = random_module(&ctx, seed, &p).unwrap();
        if both(&ctx, &be, &cpu, &m, &format!("wild{seed}")).is_none() {
            errors += 1;
        }
    }
    eprintln!("random IR: {compiled} identical executables, {errors} identical errors");
    assert!(errors > 0, "wild mode should provoke some errors");
}

/// The unwind tables (`cg_unwind`): the landing-pad demo, then random modules given a personality and landing pads on
/// their calls (cleanup, catching or none).
#[test]
fn unwind_tables_identical() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let m = demos::landing_pads(&ctx).unwrap();
    assert!(both(&ctx, &be, &cpu, &m, "landing_pads").is_some());
    for seed in 0..12u64 {
        let p = Params {
            funcs: 3 + (seed as usize % 5) * 12,
            ops_per_func: 60 + (seed as usize % 4) * 90,
            blocks_per_func: 6,
            wild_one_in: 0,
        };
        let mut m = random_module(&ctx, seed, &p).unwrap();
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let n_blocks = m.n_blocks as u64;
        for op in &mut m.ops.as_mut_slice()[..m.n_ops] {
            use concorde_codegen::opcodes::{OP_CALL, OP_CALLEXT, OP_CALLIND};
            if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                op.b = match x % 4 {
                    0 | 1 => 0,
                    2 => (x >> 8) as u32 % n_blocks as u32 + 1,
                    _ => ((x >> 8) as u32 % n_blocks as u32 + 1) | concorde_codegen::ir::LPAD_CATCH,
                };
            }
        }
        m.set_personality(concorde_codegen::ir::FuncId(0));
        assert!(both(&ctx, &be, &cpu, &m, &format!("unwind{seed}")).is_some(), "seed {seed} should compile");
    }
}

#[test]
fn cpu_output_is_independent_of_thread_count() {
    let ctx = MetalContext::empty().unwrap();
    let m = demos::tree(&ctx, 20_000).unwrap();
    let one = Box::leak(Box::new(concorde_cpu::Pool::new(1)));
    let many = Box::leak(Box::new(concorde_cpu::Pool::new(7)));
    let a = CpuBackend::with_pool(one).compile_bytes(&m, "t").unwrap().0;
    let b = CpuBackend::with_pool(many).compile_bytes(&m, "t").unwrap().0;
    assert!(a.bytes() == b.bytes());
}

/// CPU path alone (no GPU kernels run): the self-checking op program must report zero failures.
#[test]
fn opcheck_runs_on_cpu_path() {
    let ctx = MetalContext::empty().unwrap();
    let (m, names) = opcheck::build(&ctx).unwrap();
    let (_, c) = dirs();
    let path = format!("{c}/opcheck_cpu_only");
    CpuBackend::new().compile(&m, &path).unwrap();
    eprintln!("opcheck: {} tests, {} ops", names.len(), m.n_ops);
    assert!(names.iter().any(|n| n.starts_with("cas ty4")) && names.iter().any(|n| n.starts_with("nand ty4")));
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    let fails: Vec<String> =
        out.lines().filter_map(|l| l.parse::<usize>().ok().and_then(|i| names.get(i)).cloned()).take(10).collect();
    assert!(ok, "exit status");
    assert_eq!(out, "0\n", "{} tests; failing: {fails:?}", names.len());
}

/// Atomics across four real threads, compiled by the CPU path.
#[test]
fn atomics_across_threads_cpu() {
    let ctx = MetalContext::empty().unwrap();
    let m = concorde_codegen::demos_mt::atomics(&ctx).unwrap();
    let (_, c) = dirs();
    let path = format!("{c}/atomics_mt");
    CpuBackend::new().compile(&m, &path).unwrap();
    assert!(codesign_ok(&path));
    for _ in 0..5 {
        let (ok, out) = run(&path);
        assert!(ok);
        assert_eq!(out, concorde_codegen::demos_mt::atomics_expected());
    }
}

/// Statics holding pointers (rebase fixups across three data pages) run under dyld with ASLR; thread-locals
/// give two threads separate values. CPU path only (no GPU kernels).
#[test]
fn statics_and_tls_cpu() {
    use concorde_codegen::demos_dyn::*;
    let ctx = MetalContext::empty().unwrap();
    let (_, c) = dirs();
    let cpu = CpuBackend::new();
    let path = format!("{c}/statics");
    cpu.compile(&statics(&ctx).unwrap(), &path).unwrap();
    assert!(codesign_ok(&path));
    let mut addrs = std::collections::HashSet::new();
    for _ in 0..8 {
        let (ok, out) = run(&path);
        assert!(ok, "statics exit");
        let (head, last) = out.rsplit_once("\n").map(|_| out.trim_end().rsplit_once('\n').unwrap()).unwrap();
        assert_eq!(format!("{head}\n"), statics_expected());
        addrs.insert(last.to_string());
    }
    assert!(addrs.len() > 1, "ASLR should move the image between runs: {addrs:?}");
    let path = format!("{c}/tls");
    cpu.compile(&tls(&ctx).unwrap(), &path).unwrap();
    assert!(codesign_ok(&path));
    for _ in 0..5 {
        let (ok, out) = run(&path);
        assert!(ok, "tls exit");
        assert_eq!(out, tls_expected());
    }
}

/// First GPU run after the `cg_reloc` / `S_TVAR_A` kernel edits: tiny programs only. Run it alone with
/// `CONCORDE_GPU_MAX_MS=100`, then the rest. GPU output must equal the CPU twin's byte for byte, and run.
#[test]
fn tiny_gpu_smoke_dyn_features() {
    use concorde_codegen::demos_dyn::*;
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let m = statics(&ctx).unwrap();
    let (path, _) = both(&ctx, &be, &cpu, &m, "statics").unwrap();
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    assert!(ok && out.starts_with(&statics_expected()), "{out}");
    let m = tls(&ctx).unwrap();
    let (path, _) = both(&ctx, &be, &cpu, &m, "tls").unwrap();
    assert!(codesign_ok(&path));
    assert_eq!(run(&path).1, tls_expected());
    let m = concorde_codegen::demos_mt::atomics(&ctx).unwrap();
    let (path, _) = both(&ctx, &be, &cpu, &m, "atomics_mt").unwrap();
    assert!(codesign_ok(&path));
    assert_eq!(run(&path).1, concorde_codegen::demos_mt::atomics_expected());
    let m = concorde_codegen::demos_call::program(&ctx).unwrap();
    let (path, _) = both(&ctx, &be, &cpu, &m, "calls").unwrap();
    assert_eq!(run(&path).1, concorde_codegen::demos_call::expected());
}

/// C variadics (stack words) and a 12-argument internal call (I128 on the stack), CPU path.
#[test]
fn variadic_and_stack_args_cpu() {
    let ctx = MetalContext::empty().unwrap();
    let (_, c) = dirs();
    let path = format!("{c}/calls");
    CpuBackend::new().compile(&concorde_codegen::demos_call::program(&ctx).unwrap(), &path).unwrap();
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    assert!(ok);
    assert_eq!(out, concorde_codegen::demos_call::expected());
}

/// `imports_count` of the chained-fixups header in a Mach-O file.
fn chained_imports_count(file: &[u8]) -> u32 {
    let rd = |o: usize| u32::from_le_bytes(file[o..o + 4].try_into().unwrap());
    let mut off = 32;
    for _ in 0..rd(16) {
        if rd(off) == 0x8000_0034 {
            return rd(rd(off + 8) as usize + 16);
        }
        off += rd(off + 4) as usize;
    }
    panic!("no LC_DYLD_CHAINED_FIXUPS");
}

/// Imports renamed after the fact to the same symbol (the driver binds every symbol libSystem lacks to `_abort`)
/// share one import-table entry: dyld looks up each entry at launch, so thousands of copies cost milliseconds of
/// startup. The GOT keeps one slot per import (two pages here) and the call through a renamed slot still works.
#[test]
fn duplicate_import_names_bound_once() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let mut m = demos::hello(&ctx).unwrap();
    assert_eq!(m.imports, ["_write"]);
    m.imports[0] = "_abort".into();
    for i in 0..3000 {
        m.imports.push(if i == 2500 { "_write".into() } else { "_abort".into() });
    }
    // The call goes through slot 2501, the second name of the table.
    let call = m.ops().iter().position(|op| op.code == concorde_codegen::opcodes::OP_CALLEXT).unwrap();
    m.ops.as_mut_slice()[call].a = 2501;
    let (path, bytes) = both(&ctx, &be, &cpu, &m, "dup_imports").expect("compiles");
    assert_eq!(chained_imports_count(&bytes), 2);
    assert!(codesign_ok(&path));
    let (ok, out) = run(&path);
    assert!(ok, "dup_imports: exit");
    assert_eq!(out, "Hello, world!\n");
}
