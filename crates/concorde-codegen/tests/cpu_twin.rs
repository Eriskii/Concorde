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

/// The symbol table (`LC_SYMTAB`, `cg_unwind`'s symbol records): random modules with names on some of their functions,
/// with and without a personality; the symbols must be what `nm` lists, in code order, one per named function.
#[test]
fn symbol_table_identical() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    for seed in 0..6u64 {
        let p = Params { funcs: 5 + seed as usize * 9, ops_per_func: 80, blocks_per_func: 4, wild_one_in: 0 };
        let mut m = random_module(&ctx, seed, &p).unwrap();
        m.names = (0..m.n_funcs).map(|f| if f % 3 == 1 { "".into() } else { format!("_f{f}_{seed}").into() }).collect();
        if seed % 2 == 1 {
            // No landing pads (random `b` fields are not block ids).
            for op in &mut m.ops.as_mut_slice()[..m.n_ops] {
                use concorde_codegen::opcodes::{OP_CALL, OP_CALLEXT, OP_CALLIND};
                if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                    op.b = 0;
                }
            }
            m.set_personality(concorde_codegen::ir::FuncId(0));
        }
        let (path, _) = both(&ctx, &be, &cpu, &m, &format!("syms{seed}")).expect("compiles");
        assert!(codesign_ok(&path), "syms{seed}: signature");
        let out = Command::new("nm").args(["-n", &path]).output().unwrap();
        let listed: Vec<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| l.split_whitespace().nth(2).map(str::to_string))
            .collect();
        let want: Vec<String> = m.names.iter().filter(|n| !n.is_empty()).map(|n| n.to_string()).collect();
        assert_eq!(listed, want, "syms{seed}: nm's symbols in address order");
    }
}

/// Ids past their tables (a function or block an op names, the entry function, a static's function, a landing pad):
/// both back ends fail with the same message, and neither reads past a table (the CPU twin would panic).
#[test]
fn bad_ids_fail_cleanly() {
    use concorde_codegen::ir::{FuncId, RelocTarget};
    use concorde_codegen::opcodes::{OP_BR, OP_CALL};
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let strip = CpuBackend::new().dead_strip(true);
    let p = Params { funcs: 6, ops_per_func: 200, blocks_per_func: 4, wild_one_in: 0 };
    type Break = Box<dyn Fn(&mut ModuleBuf)>;
    let first_op = |m: &mut ModuleBuf, code: u8| -> Option<usize> { m.ops().iter().position(|o| o.code == code) };
    let cases: Vec<(&str, Break)> = vec![
        (
            "call",
            Box::new(move |m| {
                let i = first_op(m, OP_CALL).unwrap();
                m.ops.as_mut_slice()[i].a = m.n_funcs as u32 + 7;
            }),
        ),
        (
            "br",
            Box::new(move |m| {
                let i = first_op(m, OP_BR).unwrap();
                m.ops.as_mut_slice()[i].a = m.n_blocks as u32 + 3;
            }),
        ),
        ("entry", Box::new(|m| m.entry_func = m.n_funcs as u32 + 1)),
        // (`add_reloc` refuses it; a frontend that writes the table itself might not.)
        (
            "reloc",
            Box::new(|m| {
                let target = RelocTarget::Func(FuncId(m.n_funcs as u32 + 2));
                m.relocs.push(concorde_codegen::ir::Reloc { at: 64, target, addend: 0 })
            }),
        ),
        (
            "pad",
            Box::new(move |m| {
                for op in &mut m.ops.as_mut_slice()[..m.n_ops] {
                    use concorde_codegen::opcodes::{OP_CALLEXT, OP_CALLIND};
                    if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                        op.b = 0;
                    }
                }
                let i = first_op(m, OP_CALL).unwrap();
                m.ops.as_mut_slice()[i].b = m.n_blocks as u32 + 5;
                m.set_personality(FuncId(0));
            }),
        ),
    ];
    for (name, brk) in cases {
        // A module that has the ops the case breaks (a call, a branch).
        let mut m = (7..64u64)
            .map(|seed| random_module(&ctx, seed, &p).unwrap())
            .find(|m| [OP_CALL, OP_BR].iter().all(|&c| m.ops().iter().any(|o| o.code == c)))
            .unwrap();
        brk(&mut m);
        assert!(both(&ctx, &be, &cpu, &m, &format!("bad_{name}")).is_none(), "bad_{name} should fail on both paths");
        // The stripping twin fails too, or leaves the bad op out with its function (a landing pad of dead code).
        let (_, c) = dirs();
        let r = strip.compile(&m, &format!("{c}/bad_{name}_stripped"));
        assert!(r.is_err() || name == "pad", "bad_{name}: the stripping twin fails");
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

/// GPU dead-stripping (`Backend::compile_stripped`) must produce byte-identical executables to
/// `CpuBackend::new().dead_strip(true)` (including unwind tables, symbols, dead data relocs, and ignored bad ops in
/// unreachable functions).
#[test]
fn dead_strip_gpu_matches_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, RelocTarget};
    use concorde_codegen::opcodes::*;
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new().dead_strip(true);
    let (g, c) = dirs();
    let check_eq = |m: &ModuleBuf, name: &str, expect_out: Option<&str>| {
        let (gp, cp) = (format!("{g}/strip_{name}"), format!("{c}/strip_{name}"));
        be.compile_stripped(&ctx, m, &gp, true).unwrap_or_else(|e| panic!("{name}: GPU stripped failed: {e}"));
        cpu.compile_collect(m, &cp).unwrap_or_else(|e| panic!("{name}: CPU stripped failed: {e:?}"));
        let (a, b) = (std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap());
        assert_eq!(a.len(), b.len(), "strip_{name}: file sizes differ");
        if let Some(i) = a.iter().zip(&b).position(|(x, y)| x != y) {
            panic!("strip_{name}: first differing byte at {i:#x} of {:#x}", a.len());
        }
        assert!(codesign_ok(&gp), "strip_{name}: codesign");
        if let Some(want) = expect_out {
            let (ok, out) = run(&gp);
            assert!(ok, "strip_{name}: exit");
            assert_eq!(out, want, "strip_{name}: output");
        }
    };
    type Mk = Box<dyn Fn(&MetalContext) -> Result<ModuleBuf, String>>;
    let progs: Vec<(&str, Mk, Option<&str>)> = vec![
        ("hello", Box::new(demos::hello), Some("Hello, world!\n")),
        ("tree300", Box::new(|g| demos::tree(g, 300)), None),
        ("landing_pads", Box::new(demos::landing_pads), None),
        ("statics", Box::new(concorde_codegen::demos_dyn::statics), None),
        ("tls", Box::new(concorde_codegen::demos_dyn::tls), None),
        ("calls", Box::new(concorde_codegen::demos_call::program), None),
    ];
    for (name, mk, want) in progs {
        let m = mk(&ctx).unwrap();
        check_eq(&m, name, want);
    }
    // Random modules with names (mix of live and dead functions; clear random call `b` fields so they aren't bogus
    // cross-function landing pad block ids).
    for seed in 0..8u64 {
        let p = Params { funcs: 12 + seed as usize * 6, ops_per_func: 80, blocks_per_func: 4, wild_one_in: 0 };
        let mut m = random_module(&ctx, seed, &p).unwrap();
        for op in &mut m.ops.as_mut_slice()[..m.n_ops] {
            if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                op.b = 0;
            }
        }
        m.names = (0..m.n_funcs).map(|f| if f % 2 == 0 { format!("_sf{f}_{seed}").into() } else { "".into() }).collect();
        check_eq(&m, &format!("rand{seed}"), None);
    }
    // Dead data item pointing to a dead function + unemittable op in an unreachable function: GPU skips dead ops cleanly
    // and matches `CpuBackend::dead_strip(true).compile_collect` byte-for-byte.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let (main, dead_via_y, dead_bad) = (m.declare_func(), m.declare_func(), m.declare_func());
    m.entry_func = main.0;
    let y = m.add_data(&[0; 16], 8);
    m.add_reloc(y + 8, RelocTarget::Func(dead_via_y), 0);
    m.data_items = vec![(y, 16)];
    let mut b = FuncBuilder::new(&mut m, dead_via_y, 0);
    b.ret();
    b.finish();
    let mut b = FuncBuilder::new(&mut m, dead_bad, 0);
    let (p, v) = (b.slot(TY_PTR), b.slot(TY_I64));
    b.load(TY_I64, v, p, 5); // unaligned offset: rejected if emitted, ignored because dead
    b.ret();
    b.finish();
    let mut b = FuncBuilder::new(&mut m, main, 0);
    let fd = b.konst_new(TY_I32, 1);
    let ptr = b.slot(TY_PTR);
    b.global_addr(ptr, true, msg);
    let n = b.konst_new(TY_I64, 3);
    b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    check_eq(&m, "dead_bad", Some("ok\n"));

    // Sparse (< 50% live -> live-op compaction fast-path) with dead functions BEFORE and AFTER live functions, dead
    // data relocs pointing to both leading and trailing dead functions (`op_off[live_ops] == total[0]` in `cg_reloc`),
    // unwind tables + landing pads (`unwind_recs` remapping), branch blocks (`c_block_first`), and symbol names.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 2048, funcs: 32, blocks: 64 }).unwrap();
    let write = m.import("_write");
    let resume = m.import("__Unwind_Resume");
    let msg = m.add_rodata(b"compact\n", 1);
    let pers = m.declare_func();
    let dead_lead: Vec<_> = (0..8).map(|_| m.declare_func()).collect();
    let live_leaf = m.declare_func();
    let main = m.declare_func();
    let dead_tail: Vec<_> = (0..8).map(|_| m.declare_func()).collect();
    m.entry_func = main.0;
    let y = m.add_data(&[0; 24], 8);
    m.add_reloc(y, RelocTarget::Func(dead_lead[0]), 0);
    m.add_reloc(y + 8, RelocTarget::Func(dead_tail[7]), 0);
    m.data_items = vec![(y, 24)];
    let mut b = FuncBuilder::new(&mut m, pers, 0);
    b.ret();
    b.finish();
    for &df in &dead_lead {
        let mut b = FuncBuilder::new(&mut m, df, 0);
        for _ in 0..24 {
            let _ = b.konst_new(TY_I64, 0x1234_5678);
        }
        b.ret();
        b.finish();
    }
    let mut b = FuncBuilder::new(&mut m, live_leaf, 0);
    let (mid, done) = (b.new_block(), b.new_block());
    let cond = b.konst_new(TY_I8, 1);
    b.jmp_nz(cond, mid);
    b.trap();
    b.place(mid);
    let (x, yv) = (b.konst_new(TY_I32, 7), b.konst_new(TY_I32, 7));
    b.jmp_cmp(OP_JMP_EQ, TY_I32, x, yv, done);
    b.trap();
    b.place(done);
    b.ret();
    b.finish();
    let mut b = FuncBuilder::new(&mut m, main, 0);
    let (cleanup, skip) = (b.new_block(), b.new_block());
    b.unwind = cleanup.0 + 1;
    b.call(live_leaf, &[], None);
    b.unwind = 0;
    b.br(skip);
    b.place(cleanup);
    let exc = b.slot(TY_PTR);
    b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
    b.call_ext(resume, &[(TY_PTR, exc)], None);
    b.trap();
    b.place(skip);
    let fd = b.konst_new(TY_I32, 1);
    let ptr = b.slot(TY_PTR);
    b.global_addr(ptr, true, msg);
    let n = b.konst_new(TY_I64, 8);
    b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    for &df in &dead_tail {
        let mut b = FuncBuilder::new(&mut m, df, 0);
        for _ in 0..24 {
            let _ = b.konst_new(TY_I64, 0xdead_beef);
        }
        b.ret();
        b.finish();
    }
    m.set_personality(pers);
    m.names = (0..m.n_funcs).map(|f| format!("_cf{f}").into()).collect();
    check_eq(&m, "sparse_compact", Some("compact\n"));
    // Repeat on the same `Backend` (alternating unstripped and stripped) to verify persistent `Scratch` reuse & zeroing.
    let (gp, cp) = (format!("{g}/sparse_full"), format!("{c}/sparse_full"));
    be.compile(&ctx, &m, &gp, true).unwrap();
    CpuBackend::new().compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap());
    check_eq(&m, "sparse_compact_reuse", Some("compact\n"));
}

/// `LC_DYLD_EXPORTS_TRIE` (`R_EXPORT`): shared-prefix exported functions rooted against dead-stripping, byte-identical
/// between GPU and CPU (unstripped and sparse compacted stripped), verified by `dyld_info -exports` and a live C dylib
/// linked with `-Wl,-undefined,dynamic_lookup` calling back into uncalled exported Concorde functions.
#[test]
fn export_trie_and_dylib_callback() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let (g, c) = dirs();
    let base = format!("{}/concorde-codegen-twin", env!("CARGO_TARGET_TMPDIR"));
    let c_src = format!("{base}/cb_test.c");
    let dylib = format!("{base}/libcb_test.dylib");
    std::fs::write(
        &c_src,
        "#include <stdint.h>\n\
         extern int64_t rust_cb(int64_t a, int64_t b);\n\
         extern int64_t rust_cb_extra(int64_t x);\n\
         int64_t call_back(int64_t a, int64_t b) {\n\
             return rust_cb(a, b) + rust_cb_extra(a);\n\
         }\n",
    )
    .unwrap();
    let cc = Command::new("/usr/bin/clang")
        .args([
            "-dynamiclib",
            "-arch",
            "arm64",
            "-Wl,-undefined,dynamic_lookup",
            "-install_name",
            &dylib,
            "-o",
            &dylib,
            &c_src,
        ])
        .output()
        .unwrap();
    assert!(cc.status.success(), "clang dylib failed: {}", String::from_utf8_lossy(&cc.stderr));

    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 2048, funcs: 32, blocks: 32 }).unwrap();
    m.dylibs.push(dylib);
    m.import_lib.insert("_call_back".into(), 2);
    let call_back = m.import("_call_back");
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);

    let dead_lead: Vec<_> = (0..8).map(|_| m.declare_func()).collect();
    let cb = m.declare_func();
    let cb_extra = m.declare_func();
    let other_exp = m.declare_func();
    let main = m.declare_func();
    let dead_tail: Vec<_> = (0..8).map(|_| m.declare_func()).collect();
    m.entry_func = main.0;

    for &df in &dead_lead {
        let mut b = FuncBuilder::new(&mut m, df, 0);
        for _ in 0..24 {
            let _ = b.konst_new(TY_I64, 0x1111_2222);
        }
        b.ret();
        b.finish();
    }
    // `rust_cb(a, b) = a + b` (uncalled from Rust; kept alive solely by `m.exports`).
    {
        let mut b = FuncBuilder::new(&mut m, cb, 0);
        let a = b.param(TY_I64, 0);
        let bv = b.param(TY_I64, 1);
        let sum = b.bin_new(OP_ADD, TY_I64, a, bv);
        b.ret_val(TY_I64, sum);
        b.finish();
    }
    // `rust_cb_extra(x) = x + x + 5` (shares prefix `_rust_cb` with `_rust_cb`).
    {
        let mut b = FuncBuilder::new(&mut m, cb_extra, 0);
        let x = b.param(TY_I64, 0);
        let dbl = b.bin_new(OP_ADD, TY_I64, x, x);
        let five = b.konst_new(TY_I64, 5);
        let res = b.bin_new(OP_ADD, TY_I64, dbl, five);
        b.ret_val(TY_I64, res);
        b.finish();
    }
    // Unrelated prefix export to exercise multiple root edges.
    {
        let mut b = FuncBuilder::new(&mut m, other_exp, 0);
        let z = b.konst_new(TY_I64, 99);
        b.ret_val(TY_I64, z);
        b.finish();
    }
    // `main`: calls C `_call_back(10, 7)` -> expects `17 + 25 = 42`, prints `"ok\n"`, returns 0.
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let a = b.konst_new(TY_I64, 10);
        let bv = b.konst_new(TY_I64, 7);
        let got = b.call_ext(call_back, &[(TY_I64, a), (TY_I64, bv)], Some(TY_I64)).unwrap();
        let want = b.konst_new(TY_I64, 42);
        let ok_blk = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, got, want, ok_blk);
        b.trap();
        b.place(ok_blk);
        let fd = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.finish();
    }
    for &df in &dead_tail {
        let mut b = FuncBuilder::new(&mut m, df, 0);
        for _ in 0..24 {
            let _ = b.konst_new(TY_I64, 0x3333_4444);
        }
        b.ret();
        b.finish();
    }
    m.add_export("_rust_cb", cb);
    m.add_export("_rust_cb_extra", cb_extra);
    m.add_export("_other_exp", other_exp);
    m.names = (0..m.n_funcs).map(|f| format!("_ef{f}").into()).collect();

    // Unstripped: GPU == CPU byte-identical, valid signature, dyld_info lists all exports, callback runs.
    let (path_full, _) = both(&ctx, &be, &cpu, &m, "exports_full").expect("unstripped compiles");
    assert!(codesign_ok(&path_full), "exports_full: codesign");
    let (ok, out) = run(&path_full);
    assert!(ok && out == "ok\n", "exports_full: ok={ok} out={out:?}");

    // Stripped (sparse < 50% live -> GPU compaction): GPU == CPU byte-identical, uncalled exports kept alive.
    let (gp, cp) = (format!("{g}/exports_stripped"), format!("{c}/exports_stripped"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "exports_stripped: GPU != CPU");
    assert!(codesign_ok(&cp), "exports_stripped: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "exports_stripped: ok={ok} out={out:?}");

    // Apple's `dyld_info -exports` must parse our trie and report every exported symbol.
    let info = Command::new("/usr/bin/dyld_info").args(["-exports", &cp]).output().unwrap();
    assert!(info.status.success(), "dyld_info failed: {}", String::from_utf8_lossy(&info.stderr));
    let txt = String::from_utf8_lossy(&info.stdout);
    for sym in ["_rust_cb", "_rust_cb_extra", "_other_exp"] {
        assert!(txt.contains(sym), "dyld_info missing {sym}:\n{txt}");
    }
}

/// Apple Darwin ARM64 packed C-ABI stack arguments (`OP_ARGSTK`/`OP_PARAMSTK` `flags = 1`) and direct `x8` indirect
/// return (`OP_ARGS` `TY_PTR`, `flags = 0`) with >= 8 GP registers simultaneously in use, verified live against Apple
/// clang and byte-identical between GPU and CPU back ends.
#[test]
fn apple_arm64_packed_c_stack_args() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let base = format!("{}/concorde-codegen-twin", env!("CARGO_TARGET_TMPDIR"));
    let _ = dirs();
    let c_src = format!("{base}/packed_cabi.c");
    let dylib = format!("{base}/libpacked_cabi.dylib");
    std::fs::write(
        &c_src,
        "#include <stdint.h>\n\
         struct Big { uint64_t a, b, c; };\n\
         extern uint64_t rust_packed_cb(\n\
             uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3,\n\
             uint64_t r4, uint64_t r5, uint64_t r6, uint64_t r7,\n\
             uint8_t s0, uint16_t s1, uint32_t s2, uint64_t s3);\n\
         uint64_t c_packed_args(\n\
             uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3,\n\
             uint64_t r4, uint64_t r5, uint64_t r6, uint64_t r7,\n\
             uint8_t s0, int16_t s1, uint32_t s2, uint64_t s3) {\n\
             uint64_t sum = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;\n\
             uint64_t cb = rust_packed_cb(r0, r1, r2, r3, r4, r5, r6, r7, s0, (uint16_t)s1, s2, s3);\n\
             return sum + (uint64_t)s0 * 10 + (uint64_t)(int64_t)s1 * 100 + (uint64_t)s2 * 1000 + s3 * 10000 + cb;\n\
         }\n\
         struct Big c_packed_sret(\n\
             uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3,\n\
             uint64_t r4, uint64_t r5, uint64_t r6, uint64_t r7,\n\
             uint8_t s0) {\n\
             struct Big out = { r0 + r7, r1 + r6, (uint64_t)s0 + r2 + r3 + r4 + r5 };\n\
             return out;\n\
         }\n",
    )
    .unwrap();
    let cc = Command::new("/usr/bin/clang")
        .args([
            "-dynamiclib",
            "-arch",
            "arm64",
            "-Wl,-undefined,dynamic_lookup",
            "-install_name",
            &dylib,
            "-o",
            &dylib,
            &c_src,
        ])
        .output()
        .unwrap();
    assert!(cc.status.success(), "clang dylib failed: {}", String::from_utf8_lossy(&cc.stderr));

    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 8, blocks: 16 }).unwrap();
    m.dylibs.push(dylib);
    m.import_lib.insert("_c_packed_args".into(), 2);
    m.import_lib.insert("_c_packed_sret".into(), 2);
    let c_packed_args = m.import("_c_packed_args");
    let c_packed_sret = m.import("_c_packed_sret");
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);

    let cb = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    // Exported C callback receiving packed Apple ARM64 stack args via `OP_PARAMSTK` `flags = 1`.
    {
        let mut b = FuncBuilder::new(&mut m, cb, 0);
        let r0 = b.param(TY_I64, 0);
        let r7 = b.param(TY_I64, 7);
        let (s0, s1, s2, s3) = (b.slot(TY_I8), b.slot(TY_I16), b.slot(TY_I32), b.slot(TY_I64));
        b.op(OP_PARAMSTK, TY_I8, 1, s0, 16, 0);
        b.op(OP_PARAMSTK, TY_I16, 1, s1, 18, 0);
        b.op(OP_PARAMSTK, TY_I32, 1, s2, 20, 0);
        b.op(OP_PARAMSTK, TY_I64, 1, s3, 24, 0);
        let (z0, z1, z2) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, z0, s0, 0);
        b.op(OP_ZEXT, TY_I64, TY_I16 as u16, z1, s1, 0);
        b.op(OP_ZEXT, TY_I64, TY_I32 as u16, z2, s2, 0);
        let acc = b.bin_new(OP_ADD, TY_I64, r0, r7);
        let acc = b.bin_new(OP_ADD, TY_I64, acc, z0);
        let acc = b.bin_new(OP_ADD, TY_I64, acc, z1);
        let acc = b.bin_new(OP_ADD, TY_I64, acc, z2);
        let acc = b.bin_new(OP_ADD, TY_I64, acc, s3);
        b.ret_val(TY_I64, acc);
        b.finish();
    }

    // `main`: calls `c_packed_args` (12 args) and `c_packed_sret` (9 args + `x8` indirect return).
    {
        let mut b = FuncBuilder::new(&mut m, main, 32);
        let regs: Vec<_> = (1..=8u64).map(|v| b.konst_new(TY_I64, v)).collect();
        let s0 = b.konst_new(TY_I8, 0xAB);
        let s1 = b.konst_new(TY_I16, (-3i16) as u16 as u64);
        let s2 = b.konst_new(TY_I32, 0x0001_0002);
        let s3 = b.konst_new(TY_I64, 7);
        for (k, &r) in regs.iter().enumerate() {
            b.op(OP_ARG, TY_I64, k as u16, 0, r, 0);
        }
        b.op(OP_ARGSTK, TY_I8, 1, 0, s0, 0);
        b.op(OP_ARGSTK, TY_I16, 1, 0, s1, 2);
        b.op(OP_ARGSTK, TY_I32, 1, 0, s2, 4);
        b.op(OP_ARGSTK, TY_I64, 1, 0, s3, 8);
        b.op(OP_CALLEXT, TY_I64, 0, 0, c_packed_args.0, 0);
        let got1 = b.slot(TY_I64);
        b.op(OP_RETVAL, TY_I64, 0, got1, 0, 0);
        let want1 = b.konst_new(TY_I64, 65_740_704);
        let ok1 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, got1, want1, ok1);
        b.trap();
        b.place(ok1);

        let big = b.slot_bytes(24, 8);
        let big_p = b.slot(TY_PTR);
        b.frame_addr(big_p, big);
        let s99 = b.konst_new(TY_I8, 99);
        for (k, &r) in regs.iter().enumerate() {
            b.op(OP_ARG, TY_I64, k as u16, 0, r, 0);
        }
        b.op(OP_ARGSTK, TY_I8, 1, 0, s99, 0);
        b.op(OP_ARGS, TY_PTR, 0, 0, big_p, 0);
        b.op(OP_CALLEXT, TY_I64, 0, 0, c_packed_sret.0, 0);
        let (f0, f1, f2) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
        b.load(TY_I64, f0, big_p, 0);
        b.load(TY_I64, f1, big_p, 8);
        b.load(TY_I64, f2, big_p, 16);
        let sum = b.bin_new(OP_ADD, TY_I64, f0, f1);
        let sum = b.bin_new(OP_ADD, TY_I64, sum, f2);
        let want2 = b.konst_new(TY_I64, 135);
        let ok2 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, sum, want2, ok2);
        b.trap();
        b.place(ok2);

        let fd = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.finish();
    }
    m.add_export("_rust_packed_cb", cb);

    let (path, _) = both(&ctx, &be, &cpu, &m, "packed_cabi").expect("packed_cabi compiles");
    assert!(codesign_ok(&path), "packed_cabi: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "packed_cabi: ok={ok} out={out:?}");
}

/// Far direct call/tailcall stencils (`sub = 1`: `adrp`/`add x16` + `blr`/`br x16`, +-4 GiB) and automatic
/// `far_call_threshold` promotion must execute accurately and stay byte-identical between GPU and CPU (both whole and
/// dead-stripped, and with unwind LSDAs).
#[test]
fn far_calls_and_threshold_promotion_identical_and_run() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::{OP_ADD, OP_ARG, OP_CALL, OP_JMP_EQ, OP_RETVAL, OP_TAILCALL, TY_I32, TY_I64, TY_PTR};

    let mut ctx = MetalContext::empty().unwrap();
    let (be_near, _) = Backend::new(&mut ctx, None).unwrap();
    let (be_far, _) = Backend::new(&mut ctx, None).unwrap();
    let be_far = be_far.far_call_threshold(10);
    let cpu_near = CpuBackend::new();
    let cpu_far = CpuBackend::new().far_call_threshold(10);
    let cpu_far_strip = CpuBackend::new().dead_strip(true).far_call_threshold(10);

    let build_mod = |explicit_far: bool| -> ModuleBuf {
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();
        let write = m.import("_write");
        let msg = m.add_rodata(b"ok\n", 1);
        let leaf = m.declare_func();
        let tramp = m.declare_func();
        let dead = m.declare_func();
        let main = m.declare_func();
        m.entry_func = main.0;
        let call_flag = u16::from(explicit_far);

        {
            let mut b = FuncBuilder::new(&mut m, leaf, 0);
            let a = b.param(TY_I64, 0);
            let c = b.param(TY_I64, 1);
            let sum = b.bin_new(OP_ADD, TY_I64, a, c);
            b.ret_val(TY_I64, sum);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, tramp, 0);
            let a = b.param(TY_I64, 0);
            let c = b.param(TY_I64, 1);
            b.op(OP_ARG, TY_I64, 0, 0, a, 0);
            b.op(OP_ARG, TY_I64, 1, 0, c, 0);
            b.op(OP_TAILCALL, TY_I64, call_flag, 0, leaf.0, 0);
            b.finish();
        }
        // Unreachable dead function calling `leaf` to exercise stripped + far promotion together.
        {
            let mut b = FuncBuilder::new(&mut m, dead, 0);
            let x = b.konst_new(TY_I64, 1);
            b.op(OP_ARG, TY_I64, 0, 0, x, 0);
            b.op(OP_ARG, TY_I64, 1, 0, x, 0);
            b.op(OP_CALL, TY_I64, call_flag, 0, leaf.0, 0);
            let r = b.slot(TY_I64);
            b.op(OP_RETVAL, TY_I64, 0, r, 0, 0);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, main, 0);
            let x = b.konst_new(TY_I64, 19);
            let y = b.konst_new(TY_I64, 23);
            b.op(OP_ARG, TY_I64, 0, 0, x, 0);
            b.op(OP_ARG, TY_I64, 1, 0, y, 0);
            b.op(OP_CALL, TY_I64, call_flag, 0, tramp.0, 0);
            let got = b.slot(TY_I64);
            b.op(OP_RETVAL, TY_I64, 0, got, 0, 0);
            let want = b.konst_new(TY_I64, 42);
            let ok = b.new_block();
            b.jmp_cmp(OP_JMP_EQ, TY_I64, got, want, ok);
            b.trap();
            b.place(ok);
            let fd = b.konst_new(TY_I32, 1);
            let ptr = b.slot(TY_PTR);
            b.global_addr(ptr, true, msg);
            let n = b.konst_new(TY_I64, 3);
            b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
            let rc = b.konst_new(TY_I32, 0);
            b.ret_val(TY_I32, rc);
            b.finish();
        }
        m
    };

    // 1. Explicit `sub = 1` far call + far tailcall.
    let m_explicit = build_mod(true);
    let (path, _) = both(&ctx, &be_near, &cpu_near, &m_explicit, "far_explicit").expect("far_explicit compiles");
    assert!(codesign_ok(&path), "far_explicit: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "far_explicit: ok={ok} out={out:?}");

    // 2. Automatic promotion of near `OP_CALL`/`OP_TAILCALL` when `total >= far_call_threshold` (whole + stripped).
    let m_near = build_mod(false);
    let (g, c) = dirs();
    let near_tm = cpu_near.compile(&m_near, &format!("{c}/far_auto_near_ref")).unwrap();
    let far_tm = cpu_far.compile(&m_near, &format!("{c}/far_auto_far_ref")).unwrap();
    // 3 near direct calls (tramp tailcall, dead call, main call), each expands by +2 words (+8 bytes).
    assert_eq!(far_tm.text_bytes, near_tm.text_bytes + 3 * 8, "far promotion should widen all 3 direct calls");
    let (path, _) = both(&ctx, &be_far, &cpu_far, &m_near, "far_auto_whole").expect("far_auto_whole compiles");
    assert!(codesign_ok(&path), "far_auto_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "far_auto_whole: ok={ok} out={out:?}");

    let (gp, cp) = (format!("{g}/far_auto_strip"), format!("{c}/far_auto_strip"));
    let gtm = be_far.compile_stripped(&ctx, &m_near, &gp, true).unwrap();
    let ctm = cpu_far_strip.compile(&m_near, &cp).unwrap();
    assert_eq!(gtm.text_bytes, ctm.text_bytes, "far_auto_strip: text_bytes differ");
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "far_auto_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "far_auto_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "far_auto_strip: ok={ok} out={out:?}");

    // 3. Pre-measured non-promoted path: `bound_words >= threshold > actual_words` (no promotion, GPU == CPU).
    let fib = demos::fib_sum(&ctx).unwrap();
    let fib_near = cpu_near.compile(&fib, &format!("{c}/far_fib_near")).unwrap();
    let actual_words = (fib_near.text_bytes / 4) as u32;
    assert!(fib.bound_words > actual_words as u64, "fib_sum should have bound_words > actual_words");
    let (be_mid, _) = Backend::new(&mut ctx, None).unwrap();
    let be_mid = be_mid.far_call_threshold(actual_words + 1);
    let cpu_mid = CpuBackend::new().far_call_threshold(actual_words + 1);
    let (path, _) = both(&ctx, &be_mid, &cpu_mid, &fib, "far_fib_mid").expect("far_fib_mid compiles");
    assert!(codesign_ok(&path), "far_fib_mid: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == demos::fib_expected(), "far_fib_mid: ok={ok} out={out:?}");
    let mid_tm = cpu_mid.compile(&fib, &format!("{c}/far_fib_mid_ref")).unwrap();
    assert_eq!(mid_tm.text_bytes, fib_near.text_bytes, "below threshold must stay near");

    // 4. Far-call promotion on a module with unwind LSDAs (`demos::landing_pads`), both whole and stripped.
    let lp = demos::landing_pads(&ctx).unwrap();
    assert!(both(&ctx, &be_far, &cpu_far, &lp, "far_lpad_whole").is_some(), "far_lpad_whole compiles");
    let (gp, cp) = (format!("{g}/far_lpad_strip"), format!("{c}/far_lpad_strip"));
    be_far.compile_stripped(&ctx, &lp, &gp, true).unwrap();
    cpu_far_strip.compile(&lp, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "far_lpad_strip: GPU vs CPU differ");
}

/// Store-to-load register forwarding (`str x0/w0, [sp, #S]` -> `ldr x0/w0, [sp, #S]`): must elide redundant loads
/// across chained ops (including `OP_CONST`, `OP_COPY`, `OP_ADDI`, `OP_ARG`, `OP_JMP_EQ`, and 32-bit `OP_NOT`
/// non-forwarding guard), suppress forwarding at block heads, shrink `.text` strictly below raw stencil sums, and
/// stay byte-identical between GPU and CPU (whole and stripped).
#[test]
fn store_to_load_forwarding_shrinks_text_and_matches_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::cpu::StencilCheck;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::{
        OP_ADD, OP_ADDI, OP_ARG, OP_CALL, OP_COPY, OP_JMP_EQ, OP_NOT, OP_RETVAL, OP_ZEXT, TY_I32, TY_I64, TY_PTR,
    };

    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let helper = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    // `helper(x: i64) -> i64`: `((x + 5) + (x + 5))` via chained `OP_ADDI -> OP_COPY -> OP_ADD -> OP_RETI`.
    {
        let mut b = FuncBuilder::new(&mut m, helper, 0);
        let x = b.param(TY_I64, 0); // str x0, [sp, #x]
        let y = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, y, x, 5); // skips ldr x0, [sp, #x]
        let z = b.slot(TY_I64);
        b.op(OP_COPY, TY_I64, 0, z, y, 0); // skips ldr x0, [sp, #y]
        let sum = b.bin_new(OP_ADD, TY_I64, z, y); // skips ldr x0, [sp, #z], keeps ldr x1, [sp, #y]
        b.ret_val(TY_I64, sum); // skips ldr x0, [sp, #sum]
        b.finish();
    }
    // `main`: exercises chained 64-bit forwarding (`CONST -> COPY -> ARG`), block-head suppression (branch jumping to
    // a consumer whose preceding op writes the same slot with a DIFFERENT value), and 32-bit `OP_NOT -> OP_ZEXT`
    // (must NOT forward `orn x0, xzr, x0`'s high 32 ones into `u64`!).
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let c16 = b.konst_new(TY_I64, 16);
        let c16_copy = b.slot(TY_I64);
        b.op(OP_COPY, TY_I64, 0, c16_copy, c16, 0);
        b.op(OP_ARG, TY_I64, 0, 0, c16_copy, 0); // 0 words!
        b.op(OP_CALL, TY_I64, 0, 0, helper.0, 0);
        let got = b.slot(TY_I64);
        b.op(OP_RETVAL, TY_I64, 0, got, 0, 0);
        let want42 = b.konst_new(TY_I64, 42);
        let ok1 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, got, want42, ok1);
        b.trap();
        b.place(ok1);

        // Block-head guard: jump around a dead write to `slot_v` that sets `x0 = 999`; at `target`, `slot_v` holds 7!
        let slot_v = b.konst_new(TY_I64, 7);
        let target = b.new_block();
        b.br(target);
        let _clobber = b.konst_new(TY_I64, 999);
        // Overwrite `slot_v` on the unexecuted path so `prev.d == slot_v` right before `target`:
        b.op(OP_ADDI, TY_I64, 0, slot_v, _clobber, 0);
        b.place(target);
        let read_v = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, read_v, slot_v, 0); // MUST NOT forward (block head!)
        let want7 = b.konst_new(TY_I64, 7);
        let ok2 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, read_v, want7, ok2);
        b.trap();
        b.place(ok2);

        // 32-bit `OP_NOT` (`orn x0, xzr, x0`) -> `OP_ZEXT` to `u64`: upper 32 bits must be 0, NOT 0xFFFF_FFFF!
        let z32 = b.konst_new(TY_I32, 0);
        let n32 = b.slot(TY_I32);
        b.op(OP_NOT, TY_I32, 0, n32, z32, 0);
        let z64 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I32 as u16, z64, n32, 0);
        let want_u32_max = b.konst_new(TY_I64, u32::MAX as u64);
        let ok3 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, z64, want_u32_max, ok3);
        b.trap();
        b.place(ok3);

        let fd = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.finish();
    }

    let raw_words: u32 = {
        let sc = StencilCheck::new();
        m.ops().iter().map(|op| sc.op_words(op)).sum()
    };
    let (g, c) = dirs();
    let tm = cpu.compile(&m, &format!("{c}/fwd_ref")).unwrap();
    let actual_words = (tm.text_bytes / 4) as u32;
    assert!(
        actual_words + 6 <= raw_words,
        "expected >= 6 forwarded loads elided, got raw={raw_words} actual={actual_words}"
    );
    let (path, _) = both(&ctx, &be, &cpu, &m, "fwd_whole").expect("fwd_whole compiles");
    assert!(codesign_ok(&path), "fwd_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "fwd_whole: ok={ok} out={out:?}");

    let (gp, cp) = (format!("{g}/fwd_strip"), format!("{c}/fwd_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "fwd_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "fwd_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "fwd_strip: ok={ok} out={out:?}");
}

/// Extended store-to-load forwarding (`TY_I8`/`TY_I16`/`TY_F32`/`TY_F64`, `OP_ICMP_*`/`OP_FCMP_*` -> `OP_JMPZ`/`OP_JMPNZ`,
/// `OP_CONST` producers, narrow overflow non-clean guards) and zero-word-delta `S_B` forwarding (`mov w1, w0`,
/// `mov x1, x0`, `fmov s1, s0`, `fmov d1, d0` on `OP_SUB`/`OP_PTRIDX`/`OP_FSUB`) must shrink `.text`, emit all 4
/// register-forwarding moves, stay byte-identical between GPU and CPU (whole & stripped), and execute accurately.
#[test]
fn extended_forwarding_and_sb_mov_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::cpu::StencilCheck;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::{
        OP_ADD, OP_FADD, OP_FCMP_LT, OP_FMUL, OP_FPTOSI, OP_FSUB, OP_ICMP_SLT, OP_JMP_EQ, OP_PTRIDX, OP_SUB, OP_ZEXT,
        TY_F32, TY_F64, TY_I8, TY_I16, TY_I32, TY_I64, TY_PTR,
    };

    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 4, blocks: 32 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let dead = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let mut b = FuncBuilder::new(&mut m, dead, 0);
        let x = b.konst_new(TY_I64, 1);
        b.ret_val(TY_I64, x);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        // 1. `OP_ICMP_SLT` (`cset w0; strb w0`) -> `OP_JMPZ` / `OP_JMPNZ` (`ldrb w0` elided).
        let neg5 = b.konst_new(TY_I64, (-5i64) as u64);
        let three = b.konst_new(TY_I64, 3);
        let c_true = b.cmp_new(OP_ICMP_SLT, TY_I64, neg5, three); // S_B mov x1, x0
        b.jmp_z(c_true, trap); // S_A elides ldrb w0
        let ten = b.konst_new(TY_I64, 10);
        let c_false = b.cmp_new(OP_ICMP_SLT, TY_I64, ten, three);
        b.jmp_nz(c_false, trap); // S_A elides ldrb w0

        // 2. `TY_I8` clean forwarding (`OP_CONST -> OP_COPY -> OP_ZEXT`) + overflow non-clean guard (`0xFF + 2`).
        let b_aa = b.konst_new(TY_I8, 0xAA);
        let b_cp = b.slot(TY_I8);
        b.copy(TY_I8, b_cp, b_aa); // S_A elides ldrb w0
        let b_ext = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, b_ext, b_cp, 0); // S_A elides ldrb w0
        let want_aa = b.konst_new(TY_I64, 0xAA);
        let ok_b1 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, b_ext, want_aa, ok_b1);
        b.br(trap);
        b.place(ok_b1);

        let b_ff = b.konst_new(TY_I8, 0xFF);
        let b_two = b.konst_new(TY_I8, 2);
        let b_ovf = b.bin_new(OP_ADD, TY_I8, b_ff, b_two); // w0 = 0x101 (NOT byte-clean!)
        let b_ovf_ext = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I8 as u16, b_ovf_ext, b_ovf, 0); // MUST reload via ldrb w0 -> 1
        let want_1 = b.konst_new(TY_I64, 1);
        let ok_b2 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, b_ovf_ext, want_1, ok_b2);
        b.br(trap);
        b.place(ok_b2);

        // 3. `TY_I16` clean forwarding (`OP_CONST 0xFFFF -> OP_COPY -> OP_ZEXT`) + overflow non-clean guard.
        let h_ff = b.konst_new(TY_I16, 0xFFFF);
        let h_cp = b.slot(TY_I16);
        b.copy(TY_I16, h_cp, h_ff); // S_A elides ldrh w0
        let h_ext = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I16 as u16, h_ext, h_cp, 0); // S_A elides ldrh w0
        let want_ffff = b.konst_new(TY_I64, 0xFFFF);
        let ok_h1 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, h_ext, want_ffff, ok_h1);
        b.br(trap);
        b.place(ok_h1);

        let h_two = b.konst_new(TY_I16, 2);
        let h_ovf = b.bin_new(OP_ADD, TY_I16, h_ff, h_two); // w0 = 0x1_0001 (NOT half-clean!)
        let h_ovf_ext = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, TY_I16 as u16, h_ovf_ext, h_ovf, 0); // MUST reload via ldrh w0 -> 1
        let ok_h2 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, h_ovf_ext, want_1, ok_h2);
        b.br(trap);
        b.place(ok_h2);

        // 4. `TY_F32` S_A + S_B (`fmov s1, s0`) + `OP_FCMP_LT` -> `OP_JMPZ`.
        let fa = b.konst_new(TY_F32, 1.5f32.to_bits() as u64);
        let fb = b.konst_new(TY_F32, 2.5f32.to_bits() as u64);
        let fc = b.konst_new(TY_F32, 3.0f32.to_bits() as u64);
        let fab = b.bin_new(OP_FADD, TY_F32, fa, fb); // 4.0 in s0
        let fmul = b.bin_new(OP_FMUL, TY_F32, fab, fc); // S_A elides ldr s0 -> 12.0 in s0
        let fsub = b.bin_new(OP_FSUB, TY_F32, fc, fmul); // S_B emits fmov s1, s0 -> -9.0 in s0
        let flt = b.cmp_new(OP_FCMP_LT, TY_F32, fsub, fa); // S_A elides ldr s0 -> 1 in w0
        b.jmp_z(flt, trap); // S_A elides ldrb w0
        let fsub_i = b.slot(TY_I64);
        b.op(OP_FPTOSI, TY_I64, 0, fsub_i, fsub, 0);
        let want_m9 = b.konst_new(TY_I64, (-9i64) as u64);
        let ok_f32 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, fsub_i, want_m9, ok_f32);
        b.br(trap);
        b.place(ok_f32);

        // 5. `TY_F64` S_B (`fmov d1, d0`) + S_A (`ldr d0` elided).
        let da = b.konst_new(TY_F64, 1.5f64.to_bits());
        let db = b.konst_new(TY_F64, 2.5f64.to_bits());
        let dc = b.konst_new(TY_F64, 10.0f64.to_bits());
        let dab = b.bin_new(OP_FADD, TY_F64, da, db); // 4.0 in d0
        let dsub = b.bin_new(OP_FSUB, TY_F64, dc, dab); // S_B emits fmov d1, d0 -> 6.0 in d0
        let dmul = b.bin_new(OP_FMUL, TY_F64, dsub, da); // S_A elides ldr d0 -> 9.0 in d0
        let dmul_i = b.slot(TY_I64);
        b.op(OP_FPTOSI, TY_I64, 1, dmul_i, dmul, 0); // S_A elides ldr d0
        let want_9 = b.konst_new(TY_I64, 9);
        let ok_f64 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, dmul_i, want_9, ok_f64);
        b.br(trap);
        b.place(ok_f64);

        // 6. Integer S_B forwarding (`mov x1, x0` on `OP_SUB`/`OP_PTRIDX`, `mov w1, w0` on 32-bit `OP_SUB`) + `a == b`.
        let lhs64 = b.konst_new(TY_I64, 100);
        let rhs64 = b.konst_new(TY_I64, 58); // evaluated LAST -> x0
        let diff64 = b.bin_new(OP_SUB, TY_I64, lhs64, rhs64); // S_B mov x1, x0 -> 100 - 58 = 42
        let want_42 = b.konst_new(TY_I64, 42);
        let ok_sub64 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, diff64, want_42, ok_sub64);
        b.br(trap);
        b.place(ok_sub64);

        let lhs32 = b.konst_new(TY_I32, 50);
        let rhs32 = b.konst_new(TY_I32, 8); // evaluated LAST -> w0
        let diff32 = b.bin_new(OP_SUB, TY_I32, lhs32, rhs32); // S_B mov w1, w0 -> 50 - 8 = 42
        let want_42_32 = b.konst_new(TY_I32, 42);
        let ok_sub32 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I32, diff32, want_42_32, ok_sub32);
        b.br(trap);
        b.place(ok_sub32);

        let arr = b.slot_bytes(32, 8);
        let base_p = b.slot(TY_PTR);
        b.frame_addr(base_p, arr);
        let v777 = b.konst_new(TY_I64, 777);
        b.store(TY_I64, base_p, v777, 24);
        let idx3 = b.konst_new(TY_I64, 3); // evaluated LAST -> x0
        let elem_p = b.slot(TY_PTR);
        b.op(OP_PTRIDX, TY_I64, 3, elem_p, base_p, idx3); // S_B mov x1, x0 -> base_p + (3 << 3)
        let loaded = b.slot(TY_I64);
        b.load(TY_I64, loaded, elem_p, 0);
        let ok_ptr = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, loaded, v777, ok_ptr);
        b.br(trap);
        b.place(ok_ptr);

        // `op.a == op.b`: must take S_A elision, NOT S_B swap.
        let k21 = b.konst_new(TY_I64, 21);
        let dbl = b.bin_new(OP_ADD, TY_I64, k21, k21);
        let ok_same = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, dbl, want_42, ok_same);
        b.br(trap);
        b.place(ok_same);

        let fd = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);

        b.place(trap);
        b.trap();
        b.finish();
    }

    let raw_words: u32 = {
        let sc = StencilCheck::new();
        m.ops().iter().map(|op| sc.op_words(op)).sum()
    };
    let (g, c) = dirs();
    let tm = cpu.compile(&m, &format!("{c}/fwd_ext_ref")).unwrap();
    let actual_words = (tm.text_bytes / 4) as u32;
    assert!(
        actual_words + 12 <= raw_words,
        "expected >= 12 extended forwarded loads elided, got raw={raw_words} actual={actual_words}"
    );

    let (path, _) = both(&ctx, &be, &cpu, &m, "fwd_ext_whole").expect("fwd_ext_whole compiles");
    let bin = std::fs::read(&path).unwrap();
    let has_word = |w: u32| bin.chunks_exact(4).any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == w);
    assert!(has_word(0xAA00_03E1), "expected `mov x1, x0` (S_B 64-bit forwarding)");
    assert!(has_word(0x2A00_03E1), "expected `mov w1, w0` (S_B 32-bit forwarding)");
    assert!(has_word(0x1E20_4001), "expected `fmov s1, s0` (S_B f32 forwarding)");
    assert!(has_word(0x1E60_4001), "expected `fmov d1, d0` (S_B f64 forwarding)");
    assert!(codesign_ok(&path), "fwd_ext_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "fwd_ext_whole: ok={ok} out={out:?}");

    let (gp, cp) = (format!("{g}/fwd_ext_strip"), format!("{c}/fwd_ext_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "fwd_ext_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "fwd_ext_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "fwd_ext_strip: ok={ok} out={out:?}");
}

/// Zero-word-delta `x9` pointer forwarding (`mov x9, x0`, `0xAA00_03E9`) across `OP_PTRIDX`/`OP_FRAMEADDR`/`OP_LOAD`
/// into `OP_LOAD`/`OP_STORE`, plus automatic short `OP_PROLOGUE` selection (`0 B` -> 2 words, `< 4 KiB` -> 3 words,
/// `>= 4 KiB` -> 4 words): must emit `mov x9, x0`, match `StencilCheck::op_words`, execute accurately, and stay
/// byte-identical between GPU and CPU (whole and stripped).
#[test]
fn pointer_x9_forwarding_and_short_prologue_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::cpu::StencilCheck;
    use concorde_codegen::ir::{Caps, Op};
    use concorde_codegen::opcodes::{OP_JMP_EQ, OP_PROLOGUE, OP_PTRIDX, TY_I32, TY_I64, TY_PTR};

    let sc = StencilCheck::new();
    let pro = |a: u32| Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a, b: 0 };
    assert_eq!(sc.op_words(&pro(0)), 2, "zero-frame prologue should be 2 words");
    assert_eq!(sc.op_words(&pro(64)), 3, "< 4 KiB prologue should be 3 words");
    assert_eq!(sc.op_words(&pro(4080)), 3, "4080 B prologue should be 3 words");
    assert_eq!(sc.op_words(&pro(4096)), 4, ">= 4 KiB prologue should be 4 words");

    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 6, blocks: 16 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let zero_frame = m.declare_func();
    let big_frame = m.declare_func();
    let dead = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    // 0-byte frame (`OP_PROLOGUE` variant 3: 2 words).
    {
        let mut b = FuncBuilder::new(&mut m, zero_frame, 0);
        b.ret();
        b.finish();
    }
    // >= 4 KiB frame (`OP_PROLOGUE` variant 0: 4 words).
    {
        let mut b = FuncBuilder::new(&mut m, big_frame, 0);
        let pad = b.slot_bytes(4096, 16);
        let p = b.slot(TY_PTR);
        b.frame_addr(p, pad);
        let v = b.konst_new(TY_I64, 55);
        b.store(TY_I64, p, v, 0);
        let out = b.slot(TY_I64);
        b.load(TY_I64, out, p, 0);
        b.ret_val(TY_I64, out);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, dead, 0);
        b.ret();
        b.finish();
    }
    // `< 4 KiB` frame (`OP_PROLOGUE` variant 2: 3 words) exercising `mov x9, x0` on `OP_STORE` & `OP_LOAD`.
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        b.call(zero_frame, &[], None);
        let from_big = b.call(big_frame, &[], Some(TY_I64)).unwrap();
        let want55 = b.konst_new(TY_I64, 55);
        let ok0 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, from_big, want55, ok0);
        b.br(trap);
        b.place(ok0);

        let arr = b.slot_bytes(32, 8);
        let base_p = b.slot(TY_PTR);
        let val = b.konst_new(TY_I64, 12345);
        // 1. `OP_FRAMEADDR -> OP_STORE`: `mov x9, x0` via `S_D`.
        b.frame_addr(base_p, arr);
        b.store(TY_I64, base_p, val, 0);

        // 2. `OP_PTRIDX -> OP_STORE`: `mov x9, x0` via `S_D`.
        let idx2 = b.konst_new(TY_I64, 2);
        let elem_p = b.slot(TY_PTR);
        let val2 = b.konst_new(TY_I64, 98765);
        b.op(OP_PTRIDX, TY_I64, 3, elem_p, base_p, idx2);
        b.store(TY_I64, elem_p, val2, 0);

        // 3. `OP_PTRIDX -> OP_LOAD`: `mov x9, x0` via `S_A`.
        let elem_p2 = b.slot(TY_PTR);
        b.op(OP_PTRIDX, TY_I64, 3, elem_p2, base_p, idx2);
        let got2 = b.slot(TY_I64);
        b.load(TY_I64, got2, elem_p2, 0);
        let ok1 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, got2, val2, ok1);
        b.br(trap);
        b.place(ok1);

        // 4. Chained `OP_LOAD(TY_PTR) -> OP_LOAD(TY_I64)`: `mov x9, x0` via `S_A` on `**pp`.
        let pp_slot = b.slot(TY_PTR);
        let pp_addr = b.slot(TY_PTR);
        b.frame_addr(pp_addr, pp_slot);
        b.store(TY_PTR, pp_addr, elem_p2, 0);
        let p_deref = b.slot(TY_PTR);
        b.load(TY_PTR, p_deref, pp_addr, 0);
        let got3 = b.slot(TY_I64);
        b.load(TY_I64, got3, p_deref, 0);
        let ok2 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, got3, val2, ok2);
        b.br(trap);
        b.place(ok2);

        let fd = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);

        b.place(trap);
        b.trap();
        b.finish();
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "fwd_x9_whole").expect("fwd_x9_whole compiles");
    let bin = std::fs::read(&path).unwrap();
    let mov_x9_count = bin.chunks_exact(4).filter(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 0xAA00_03E9).count();
    assert!(mov_x9_count >= 4, "expected >= 4 `mov x9, x0` pointer forwardings, got {mov_x9_count}");
    assert!(codesign_ok(&path), "fwd_x9_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "fwd_x9_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/fwd_x9_strip"), format!("{c}/fwd_x9_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "fwd_x9_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "fwd_x9_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "fwd_x9_strip: ok={ok} out={out:?}");
}

/// Trailing dead-store elision (`skip_store`): `OP_ADD -> OP_RETI`, `OP_ADDI(x, x, 1) -> OP_ADDI(x, x, 2) -> OP_RETI`,
/// `OP_CONST -> OP_RETI`, and binary overwrite `OP_ADD(x, a, b) -> OP_ADD(x, x, y)` must elide BOTH the trailing `str`
/// and the following `ldr`, while keeping `str` intact when `next.b == curr.d` (`x = x + x`) or when `next` narrows
/// width (`OP_ICMP_EQ` 1-byte store into an 8-byte slot). Must match CPU twin byte-for-byte (whole and stripped).
#[test]
fn trailing_dead_store_elision_matches_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::cpu::StencilCheck;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::{OP_ADD, OP_ADDI, OP_ICMP_EQ, OP_JMP_EQ, TY_I32, TY_I64, TY_PTR};

    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let f_add_ret = m.declare_func();
    let f_chain = m.declare_func();
    let f_self_add = m.declare_func();
    let f_narrow_guard = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    // 1. `f_add_ret(a, b) = a + b`: `OP_ADD -> OP_RETI` elides both `str x0` and `ldr x0` (-2 words).
    {
        let mut b = FuncBuilder::new(&mut m, f_add_ret, 0);
        let a = b.param(TY_I64, 0);
        let c = b.param(TY_I64, 1);
        let s = b.bin_new(OP_ADD, TY_I64, a, c);
        b.ret_val(TY_I64, s);
        b.finish();
    }
    // 2. `f_chain(x, y)`: `x = x + 1; x = x + 2; x = x + y; return x` -> 3 dead stores + 3 dead loads elided!
    {
        let mut b = FuncBuilder::new(&mut m, f_chain, 0);
        let x = b.param(TY_I64, 0);
        let y = b.param(TY_I64, 1);
        b.imm(OP_ADDI, TY_I64, x, x, 1); // skip_store
        b.imm(OP_ADDI, TY_I64, x, x, 2); // skip_first + skip_store (1 instruction!)
        b.bin(OP_ADD, TY_I64, x, x, y); // skip_first + skip_store (`y != x`)
        b.ret_val(TY_I64, x); // skip_first
        b.finish();
    }
    // 3. `f_self_add(a, b)`: `x = a + b; x = x + x; return x` -> `next.b == curr.d` MUST NOT elide `x = a + b`'s store!
    {
        let mut b = FuncBuilder::new(&mut m, f_self_add, 0);
        let a = b.param(TY_I64, 0);
        let c = b.param(TY_I64, 1);
        let x = b.konst_new(TY_I64, 999); // stale sentinel in `[sp, #x]`
        b.bin(OP_ADD, TY_I64, x, a, c); // MUST keep `str x0, [sp, #x]`!
        b.bin(OP_ADD, TY_I64, x, x, x); // reads `[sp, #x]` via `S_B`!
        b.ret_val(TY_I64, x);
        b.finish();
    }
    // 4. Narrowing guard: `x = a + b` (8 bytes) followed by `OP_ICMP_EQ` writing 1 byte to `x` MUST NOT elide `str x0`!
    {
        let mut b = FuncBuilder::new(&mut m, f_narrow_guard, 0);
        let a = b.param(TY_I64, 0);
        let c = b.param(TY_I64, 1);
        let x = b.konst_new(TY_I64, 0);
        b.bin(OP_ADD, TY_I64, x, a, c); // writes 0x0000_0000_0000_0100 -> MUST keep 8-byte store!
        b.op(OP_ICMP_EQ, TY_I64, 0, x, x, c); // overwrites only low byte at `[sp, #x]` with 0
        b.ret_val(TY_I64, x); // high byte (0x100) must still be present!
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let a = b.konst_new(TY_I64, 10);
        let c = b.konst_new(TY_I64, 5);

        let r1 = b.call(f_add_ret, &[(TY_I64, a), (TY_I64, c)], Some(TY_I64)).unwrap();
        let w15 = b.konst_new(TY_I64, 15);
        let ok1 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, r1, w15, ok1);
        b.br(trap);
        b.place(ok1);

        let r2 = b.call(f_chain, &[(TY_I64, a), (TY_I64, c)], Some(TY_I64)).unwrap();
        let w18 = b.konst_new(TY_I64, 18);
        let ok2 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, r2, w18, ok2);
        b.br(trap);
        b.place(ok2);

        let r3 = b.call(f_self_add, &[(TY_I64, a), (TY_I64, c)], Some(TY_I64)).unwrap();
        let w30 = b.konst_new(TY_I64, 30);
        let ok3 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, r3, w30, ok3);
        b.br(trap);
        b.place(ok3);

        let k256 = b.konst_new(TY_I64, 256);
        let k0 = b.konst_new(TY_I64, 0);
        let r4 = b.call(f_narrow_guard, &[(TY_I64, k256), (TY_I64, k0)], Some(TY_I64)).unwrap();
        let ok4 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, r4, k256, ok4);
        b.br(trap);
        b.place(ok4);

        let fd = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0); // `OP_CONST -> OP_RETI`: elides both `str` and `ldr`!
        b.ret_val(TY_I32, rc);

        b.place(trap);
        b.trap();
        b.finish();
    }

    let raw_words: u32 = {
        let sc = StencilCheck::new();
        m.ops().iter().map(|op| sc.op_words(op)).sum()
    };
    let (g, c) = dirs();
    let tm = cpu.compile(&m, &format!("{c}/dead_store_ref")).unwrap();
    let actual_words = (tm.text_bytes / 4) as u32;
    // At least 14 words saved across dead stores + elided leading loads in f_add_ret/f_chain/f_self_add/main.
    assert!(
        actual_words + 14 <= raw_words,
        "expected >= 14 words elided (loads + dead stores), got raw={raw_words} actual={actual_words}"
    );

    let (path, _) = both(&ctx, &be, &cpu, &m, "dead_store_whole").expect("dead_store_whole compiles");
    assert!(codesign_ok(&path), "dead_store_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "dead_store_whole: ok={ok} out={out:?}");

    let (gp, cp) = (format!("{g}/dead_store_strip"), format!("{c}/dead_store_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "dead_store_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "dead_store_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "dead_store_strip: ok={ok} out={out:?}");
}

/// Multi-command-buffer chunked GPU codegen (`chunk_budget_ms`): forces `cg_measure`, `cg_image_copy`, `cg_emit`, and
/// `cg_sha_pages` across multiple pipelined command buffers (both whole and stripped, plus unwind LSDAs and far-call
/// promotion) and verifies byte-for-byte identity with `CpuBackend` and live execution.
#[test]
fn multi_command_buffer_chunked_gpu_matches_cpu_twin() {
    let mut ctx = MetalContext::empty().unwrap();
    let (be_single, _) = Backend::new(&mut ctx, None).unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let be = be.chunk_budget_ms(1.5);
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);
    let (g, c) = dirs();

    // 1. `tree50k` (~850k ops, whole & stripped) chunked across multiple command buffers.
    let tree = demos::tree(&ctx, 50_000).unwrap();
    let single_tm = be_single.compile(&ctx, &tree, &format!("{g}/chunk_tree_single"), true).unwrap();
    assert!(single_tm.worst_ms > 3.5, "tree50k single-CB worst_ms should exceed 3.5 ms: {}", single_tm.worst_ms);
    let (gp, cp) = (format!("{g}/chunk_tree_whole"), format!("{c}/chunk_tree_whole"));
    let gtm = be.compile(&ctx, &tree, &gp, true).unwrap();
    cpu.compile(&tree, &cp).unwrap();
    assert!(
        gtm.worst_ms <= 1.51 && gtm.worst_ms < single_tm.worst_ms / 2.0,
        "expected chunked CB worst_ms <= 1.51 and < half of single {}, got {}",
        single_tm.worst_ms,
        gtm.worst_ms
    );
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "chunk_tree_whole: GPU != CPU");
    assert!(codesign_ok(&gp), "chunk_tree_whole: codesign");
    let (ok, out) = run(&gp);
    assert!(ok && out == demos::tree_expected(50_000), "chunk_tree_whole: ok={ok} out={out:?}");

    let (gp, cp) = (format!("{g}/chunk_tree_strip"), format!("{c}/chunk_tree_strip"));
    let gtm = be.compile_stripped(&ctx, &tree, &gp, true).unwrap();
    cpu_strip.compile(&tree, &cp).unwrap();
    assert!(
        gtm.worst_ms <= 1.51 && gtm.worst_ms < single_tm.worst_ms / 2.0,
        "expected chunked stripped CB worst_ms <= 1.51 and < half of single {}, got {}",
        single_tm.worst_ms,
        gtm.worst_ms
    );
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "chunk_tree_strip: GPU != CPU");
    assert!(codesign_ok(&gp), "chunk_tree_strip: codesign");
    let (ok, out) = run(&gp);
    assert!(ok && out == demos::tree_expected(50_000), "chunk_tree_strip: ok={ok} out={out:?}");

    // 2. Ultra-tight budget (0.25 ms < cg_scan 0.67 ms) forcing chunked page-aligned GPU scan + `cg_add_u32`!
    let (be_scan, _) = Backend::new(&mut ctx, None).unwrap();
    let be_scan = be_scan.chunk_budget_ms(0.25);
    let (gp, cp) = (format!("{g}/chunk_tree_scan"), format!("{c}/chunk_tree_scan"));
    let gtm = be_scan.compile(&ctx, &tree, &gp, true).unwrap();
    cpu.compile(&tree, &cp).unwrap();
    assert!(gtm.worst_ms <= 0.26, "expected chunked-scan CB worst_ms <= 0.26, got {}", gtm.worst_ms);
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "chunk_tree_scan: GPU != CPU");
    assert!(codesign_ok(&gp), "chunk_tree_scan: codesign");
    let (ok, out) = run(&gp);
    assert!(ok && out == demos::tree_expected(50_000), "chunk_tree_scan: ok={ok} out={out:?}");

    // 3. Unwind LSDAs + far-call pre-measure probe under tight chunk budget (also exercises chunked `cg_unwind`).
    let (be_far, _) = Backend::new(&mut ctx, None).unwrap();
    let be_far = be_far.far_call_threshold(10).chunk_budget_ms(0.25);
    let cpu_far = CpuBackend::new().far_call_threshold(10);
    let lp = demos::landing_pads(&ctx).unwrap();
    let (gp, cp) = (format!("{g}/chunk_lp_far"), format!("{c}/chunk_lp_far"));
    be_far.compile(&ctx, &lp, &gp, true).unwrap();
    cpu_far.compile(&lp, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "chunk_lp_far: GPU != CPU");
}

/// `FLAG_DEAD_D = 0x8000` single-use dead-store elision across `S_A` (`OP_ICMP_ULT -> OP_JMPZ`), `S_B`
/// (`OP_CONST -> OP_ADD`), and `x9` (`OP_PTRIDX -> OP_LOAD`/`OP_STORE`, chained `OP_PTRIDX -> OP_LOAD -> OP_ADDI ->
/// OP_RETI`), plus defensive alias guards (`OP_ADD(x, x)` and `OP_STORE(d=p, a=p)`): must shrink `.text`, stay
/// byte-identical between GPU and CPU (whole and stripped), and execute accurately.
#[test]
fn flag_dead_d_elides_stores_across_sa_sb_x9_and_matches_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::cpu::StencilCheck;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::{
        FLAG_DEAD_D, OP_ADD, OP_ADDI, OP_CONST, OP_FRAMEADDR, OP_ICMP_ULT, OP_JMP_EQ, OP_LOAD, OP_PTRIDX, TY_I8,
        TY_I32, TY_I64, TY_PTR,
    };

    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let f_load_inc = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    // `f_load_inc(base: *const u64, idx: u64) -> u64`: `*(base + idx * 8) + 1` with `FLAG_DEAD_D` on every temp ->
    // 0 intermediate stack stores, 0 intermediate stack loads!
    {
        let mut b = FuncBuilder::new(&mut m, f_load_inc, 0);
        let base = b.param(TY_PTR, 0);
        let idx = b.param(TY_I64, 1);
        let p = b.slot(TY_PTR);
        b.op(OP_PTRIDX, TY_I64, 3 | FLAG_DEAD_D, p, base, idx); // skip_store (-1)
        let v = b.slot(TY_I64);
        b.op(OP_LOAD, TY_I64, FLAG_DEAD_D, v, p, 0); // mov x9, x0 + skip_store (-1)
        let out = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, FLAG_DEAD_D, out, v, 1); // skip_first (-1) + skip_store (-1)
        b.ret_val(TY_I64, out); // skip_first (-1)
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        // 1. `OP_ICMP_ULT (FLAG_DEAD_D) -> OP_JMPZ`: elides BOTH `strb w0` (-1) and `ldrb w0` (-1)!
        let a = b.konst_new(TY_I64, 7);
        let c = b.konst_new(TY_I64, 20);
        let cmp_s = b.slot(TY_I8);
        b.op(OP_ICMP_ULT, TY_I64, FLAG_DEAD_D, cmp_s, a, c);
        b.jmp_z(cmp_s, trap);

        // 2. `OP_CONST (FLAG_DEAD_D) -> OP_ADD` (`S_B` forwarding): elides `OP_CONST`'s `str x0` (-1) + `mov x1, x0`!
        let k35 = b.slot(TY_I64);
        b.op(OP_CONST, TY_I64, FLAG_DEAD_D, k35, 35, 0);
        let sum = b.bin_new(OP_ADD, TY_I64, a, k35); // 7 + 35 = 42
        let want42 = b.konst_new(TY_I64, 42);
        let ok1 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, sum, want42, ok1);
        b.br(trap);
        b.place(ok1);

        // 3. `OP_PTRIDX (FLAG_DEAD_D) -> OP_STORE` (`mov x9, x0`, skip_store -1), then call `f_load_inc` -> 43!
        let arr = b.slot_bytes(32, 8);
        let base_p = b.slot(TY_PTR);
        b.frame_addr(base_p, arr);
        let idx2 = b.konst_new(TY_I64, 2);
        let elem_p = b.slot(TY_PTR);
        b.op(OP_PTRIDX, TY_I64, 3 | FLAG_DEAD_D, elem_p, base_p, idx2);
        b.store(TY_I64, elem_p, sum, 0); // `sum != elem_p` -> skips `OP_PTRIDX`'s store!
        let got43 = b.call(f_load_inc, &[(TY_PTR, base_p), (TY_I64, idx2)], Some(TY_I64)).unwrap();
        let want43 = b.konst_new(TY_I64, 43);
        let ok2 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, got43, want43, ok2);
        b.br(trap);
        b.place(ok2);

        // 4. Negative guard: `FLAG_DEAD_D` on `OP_ADD -> OP_ADD(x, x)` must NOT drop `str x0` (read twice!).
        let x = b.konst_new(TY_I64, 999);
        b.op(OP_ADD, TY_I64, FLAG_DEAD_D, x, a, c); // 27; MUST keep `str x0, [sp, #x]`!
        let x2 = b.bin_new(OP_ADD, TY_I64, x, x); // 54
        let want54 = b.konst_new(TY_I64, 54);
        let ok3 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, x2, want54, ok3);
        b.br(trap);
        b.place(ok3);

        // 5. Negative guard: `FLAG_DEAD_D` on `OP_FRAMEADDR -> OP_STORE(d=p, a=p)` must NOT drop `str x0`!
        let self_slot = b.slot(TY_PTR);
        let self_p = b.konst_new(TY_PTR, 0);
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, self_p, self_slot, 0); // MUST keep `str x0, [sp, #self_p]`!
        b.store(TY_PTR, self_p, self_p, 0); // stores `&self_slot` into `self_slot`
        let loaded_p = b.slot(TY_PTR);
        b.load(TY_PTR, loaded_p, self_p, 0);
        let ok4 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, loaded_p, self_p, ok4);
        b.br(trap);
        b.place(ok4);

        let fd = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);

        b.place(trap);
        b.trap();
        b.finish();
    }

    let raw_words: u32 = {
        let sc = StencilCheck::new();
        m.ops().iter().map(|op| sc.op_words(op)).sum()
    };
    let (g, c) = dirs();
    let tm = cpu.compile(&m, &format!("{c}/dead_d_ref")).unwrap();
    let actual_words = (tm.text_bytes / 4) as u32;
    // f_load_inc (-5) + icmp->jmpz (-2) + const->add (-1) + ptridx->store (-1) + x->x2 (-1) + rc->ret (-2) = -12
    assert!(
        actual_words + 12 <= raw_words,
        "expected >= 12 words elided via FLAG_DEAD_D + forwarding, got raw={raw_words} actual={actual_words}"
    );

    let (path, _) = both(&ctx, &be, &cpu, &m, "dead_d_whole").expect("dead_d_whole compiles");
    assert!(codesign_ok(&path), "dead_d_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "dead_d_whole: ok={ok} out={out:?}");

    let (gp, cp) = (format!("{g}/dead_d_strip"), format!("{c}/dead_d_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "dead_d_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "dead_d_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "dead_d_strip: ok={ok} out={out:?}");
}

/// Rule-0 test for the `x12..x15` 4-register basic-block cache (`FLAG_CA_SHIFT`, `FLAG_CB_SHIFT`, `FLAG_FD_SHIFT`,
/// `FLAG_REG_ONLY_D`): exercises `OP_CONST` (reg-only & write-through), `S_A`/`S_B` binary ops, `skip` + `CB`,
/// `mov_b` + `CA`, `OP_STORE` with `CB`+`CA` and `fwd_x9`+`CA`, `OP_LOAD` with `CA`, `OP_ARG` (`k=0..=2`) with `CA`,
/// and narrow `TY_I8`/`TY_I16`/`TY_I32` `w12..w15` caching — verifying execution and GPU == CPU byte-identity.
#[test]
fn reg_cache_x12_x15_executes_and_matches_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let ca = |k: u16| k << FLAG_CA_SHIFT;
    let cb = |k: u16| k << FLAG_CB_SHIFT;
    let fd = |k: u16| k << FLAG_FD_SHIFT;

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 4, blocks: 32 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let f_sum3 = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let mut b = FuncBuilder::new(&mut m, f_sum3, 0);
        let p0 = b.param(TY_I64, 0);
        let p1 = b.param(TY_I64, 1);
        let p2 = b.param(TY_I64, 2);
        let s01 = b.bin_new(OP_ADD, TY_I64, p0, p1);
        let s012 = b.bin_new(OP_ADD, TY_I64, s01, p2);
        b.ret_val(TY_I64, s012);
        b.finish();
    }
    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        assert_eq!(b.first_block(), 0);
        assert!(!b.needs_far());
        let trap = b.new_block();

        // 1. `OP_CONST` reg-only (`x12 = 10`, stack slot poisoned with 999 to prove store was skipped!) and
        //    write-through (`x13 = 32` AND stack slot = 32).
        let s10 = b.konst_new(TY_I64, 999);
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s10, 10, 0);
        let s32 = b.konst_new(TY_I64, 777);
        b.op(OP_CONST, TY_I64, fd(2), s32, 32, 0);

        // 2. Binary op reading `CA=1` (`x12=10`) & `CB=2` (`x13=32`), writing `FD=3 | FLAG_REG_ONLY_D` (`x14=42`)
        //    via direct-reg `add x14, x12, x13` (does NOT write `x0` or `[sp, #s42]`).
        let s42 = b.konst_new(TY_I64, 555);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, s42, s10, s32);

        // 3. `skip == 1` (`can_forward` `S_A` from `r0 = 42` via write-through `OP_ADD`) COMBINED with `CB=1` (`S_B` from `x12 = 10`) -> 52.
        let s42_wt = b.slot(TY_I64);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2), s42_wt, s10, s32);
        let s52 = b.slot(TY_I64);
        b.op(OP_ADD, TY_I64, cb(1), s52, s42_wt, s10);

        // 4. `mov_b != 0` (`S_B` from `r0 = 52`) COMBINED with `CA=3` (`S_A` from `x14 = 42`) -> `42 + 52 = 94`.
        let s94 = b.slot(TY_I64);
        b.op(OP_ADD, TY_I64, ca(3), s94, s42, s52);
        let want94 = b.konst_new(TY_I64, 94);
        let ok1 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, s94, want94, ok1);
        b.br(trap);
        b.place(ok1);

        // Re-populate `x12..x15` in this new basic block (`ok1`), test `OP_STORE` (`CB`+`CA` and `fwd_x9`+`CA`),
        // `OP_LOAD` (`CA`), and `OP_ARG` (`k=0..=2`, `CA=1..=3`).
        let arr = b.slot_bytes(16, 8);
        let p_arr = b.slot(TY_PTR);
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s10, 10, 0);
        b.op(OP_CONST, TY_I64, fd(2), s32, 32, 0);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, s42, s10, s32);
        b.op(OP_FRAMEADDR, TY_PTR, fd(4) | FLAG_REG_ONLY_D, p_arr, arr, 0);
        // `OP_STORE` with `CB=4` (`x9 = x15`) and `CA=3` (`x0 = x14 = 42`) at offset 0:
        b.op(OP_STORE, TY_I64, cb(4) | ca(3), p_arr, s42, 0);
        // `OP_FRAMEADDR` -> `OP_STORE` (`fwd_x9` on word 0) COMBINED with `CA=1` (`x0 = x12 = 10`) at offset 8:
        let p_arr2 = b.slot(TY_PTR);
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, p_arr2, arr, 0);
        b.op(OP_STORE, TY_I64, ca(1), p_arr2, s10, 8);
        // `OP_LOAD` with `CA=4` (`x9 = x15`) at offsets 0 and 8:
        let l0 = b.slot(TY_I64);
        let l8 = b.slot(TY_I64);
        b.op(OP_LOAD, TY_I64, ca(4), l0, p_arr, 0);
        b.op(OP_LOAD, TY_I64, ca(4), l8, p_arr, 8);
        // `OP_ARG` (`k=0, 1, 2`) reading `CA=1, 2, 3` (`x12=10, x13=32, x14=42`) -> `f_sum3(10, 32, 42) = 84`.
        b.op(OP_ARG, TY_I64, ca(1), 0, s10, 0);
        b.op(OP_ARG, TY_I64, 1 | ca(2), 0, s32, 0);
        b.op(OP_ARG, TY_I64, 2 | ca(3), 0, s42, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_sum3.0, 0);
        let sum3 = b.slot(TY_I64);
        b.op(OP_RETVAL, TY_I64, 0, sum3, 0, 0);

        // Check `l0 + l8 + sum3 + s32(from stack!) == 42 + 10 + 84 + 32 = 168`.
        let t1 = b.bin_new(OP_ADD, TY_I64, l0, l8);
        let t2 = b.bin_new(OP_ADD, TY_I64, t1, sum3);
        let t3 = b.bin_new(OP_ADD, TY_I64, t2, s32);
        let want168 = b.konst_new(TY_I64, 168);
        let ok2 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, t3, want168, ok2);
        b.br(trap);
        b.place(ok2);

        // 5. Narrow `TY_I8` / `TY_I16` / `TY_I32` `w12..w14` cache roundtrip: `3 + 5 = 8`, `100 + 200 = 300`, `1000 + 2000 = 3000`.
        let b3 = b.slot(TY_I8);
        let b5 = b.slot(TY_I8);
        let b8 = b.slot(TY_I8);
        b.op(OP_CONST, TY_I8, fd(1) | FLAG_REG_ONLY_D, b3, 3, 0);
        b.op(OP_CONST, TY_I8, fd(2) | FLAG_REG_ONLY_D, b5, 5, 0);
        b.op(OP_ADD, TY_I8, ca(1) | cb(2), b8, b3, b5);
        let want8 = b.konst_new(TY_I8, 8);
        let ok3 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I8, b8, want8, ok3);
        b.br(trap);
        b.place(ok3);

        let h1 = b.slot(TY_I16);
        let h2 = b.slot(TY_I16);
        let h3 = b.slot(TY_I16);
        b.op(OP_CONST, TY_I16, fd(3) | FLAG_REG_ONLY_D, h1, 100, 0);
        b.op(OP_CONST, TY_I16, fd(4) | FLAG_REG_ONLY_D, h2, 200, 0);
        b.op(OP_ADD, TY_I16, ca(3) | cb(4), h3, h1, h2);
        let want300 = b.konst_new(TY_I16, 300);
        let ok4 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I16, h3, want300, ok4);
        b.br(trap);
        b.place(ok4);

        let w1 = b.slot(TY_I32);
        let w2 = b.slot(TY_I32);
        let w3 = b.slot(TY_I32);
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, w1, 1000, 0);
        b.op(OP_CONST, TY_I32, fd(2) | FLAG_REG_ONLY_D, w2, 2000, 0);
        b.op(OP_ADD, TY_I32, ca(1) | cb(2), w3, w1, w2);
        let want3000 = b.konst_new(TY_I32, 3000);
        let ok5 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I32, w3, want3000, ok5);
        b.br(trap);
        b.place(ok5);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 2, 0, rc, 0);

        b.place(trap);
        b.trap();
        b.finish();
        // `main` uses `k = 4` (`x19`, callee-saved), so save/restore `x19, x20` via `OP_PROLOGUE` variant 5.
        m.ops.as_mut_slice()[main_start].flags = 5;
        m.ops.as_mut_slice()[main_start].a += 16;
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "reg_cache_whole").expect("reg_cache_whole compiles");
    assert!(codesign_ok(&path), "reg_cache_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "reg_cache_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/reg_cache_strip"), format!("{c}/reg_cache_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "reg_cache_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "reg_cache_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "reg_cache_strip: ok={ok} out={out:?}");
}

/// Fuzz all `CA`/`CB`/`FD`/`REG_ONLY_D`/`DEAD_D` flag combinations (including out-of-range 5..=7 values) across every
/// opcode in `opcheck`: GPU and CPU twin must produce 100% byte-identical Mach-O executables (both whole and stripped).
#[test]
fn reg_cache_random_flags_gpu_matches_cpu_twin() {
    use concorde_codegen::ir::op_bound;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let (mut m, _) = opcheck::build(&ctx).expect("opcheck build");
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let n_ops = m.n_ops;
    for op in &mut m.ops.as_mut_slice()[..n_ops] {
        let r = next_u64();
        let ca = pack_ca((r & 15) as u16);
        let cb = pack_cb(((r >> 4) & 15) as u16);
        let fd = pack_fd(((r >> 8) & 15) as u16);
        let reg_only = if (r >> 12) & 1 != 0 { FLAG_REG_ONLY_D } else { 0 };
        let dead_d = if (r >> 13) & 1 != 0 { FLAG_DEAD_D } else { 0 };
        op.flags = (op.flags & 7) | ca | cb | fd | reg_only | dead_d;
    }
    m.bound_words = m.ops().iter().map(|op| op_bound(op) as u64).sum();

    assert!(both(&ctx, &be, &cpu, &m, "reg_cache_fuzz_whole").is_some(), "reg_cache_fuzz_whole compiles");
    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/reg_cache_fuzz_strip"), format!("{c}/reg_cache_fuzz_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "reg_cache_fuzz_strip: GPU vs CPU differ");
}

/// Frameless register-only leaf stencils (`OP_PROLOGUE` variant 4 = 0 words, `OP_RET`/`OP_RETI` variant 1) +
/// `ENC_FRAMELESS` compact unwind + safe IR ICF (`strip::fold_identical`): must execute accurately, pass `codesign`,
/// emit `ENC_FRAMELESS` in `__unwind_info`, and produce 100% byte-identical GPU vs CPU twin executables.
#[test]
fn frameless_leaf_and_icf_execute_and_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::cpu::StencilCheck;
    use concorde_codegen::ir::{Caps, Op};
    use concorde_codegen::opcodes::*;
    use concorde_codegen::strip::{Funcs, fold_identical};
    use concorde_codegen::unwind::{ENC_FRAMELESS, plan as unwind_plan};

    let sc = StencilCheck::new();
    assert_eq!(sc.op_words(&Op { code: OP_PROLOGUE, ty: TY_I64, flags: 4, d: 0, a: 0, b: 0 }), 0);
    assert_eq!(sc.op_words(&Op { code: OP_RET, ty: TY_I8, flags: 1, d: 0, a: 0, b: 0 }), 1);
    assert_eq!(sc.op_words(&Op { code: OP_RETI, ty: TY_I64, flags: 1, d: 0, a: 0, b: 0 }), 2);

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let ca = |k: u16| k << FLAG_CA_SHIFT;
    let cb = |k: u16| k << FLAG_CB_SHIFT;
    let fd = |k: u16| k << FLAG_FD_SHIFT;

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 12, blocks: 32 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let pers = m.declare_func();
    let f_void = m.declare_func();
    let f_inc1 = m.declare_func();
    let f_inc2 = m.declare_func(); // identical to `f_inc1`: folded by ICF
    let f_cached = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;
    m.set_personality(pers);

    {
        let mut b = FuncBuilder::new(&mut m, pers, 0);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.finish();
    }
    // 1. Frameless void leaf (`0`-word prologue + `1`-word `ret`).
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_void, 0);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
        b.finish();
        m.ops.as_mut_slice()[start].flags = 4;
        m.ops.as_mut_slice()[start].a = 0;
    }
    // 2. Two identical frameless scalar leaves (`add x0, x0, #1; ret` = 2 words total!), folded by ICF.
    for f in [f_inc1, f_inc2] {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let p0 = b.slot(TY_I64);
        let out = b.slot(TY_I64);
        b.op(OP_PARAM, TY_I64, FLAG_DEAD_D, p0, 0, 0);
        b.op(OP_ADDI, TY_I64, FLAG_DEAD_D, out, p0, 1);
        b.op(OP_RETI, TY_I64, 1, 0, out, 0);
        b.finish();
        m.ops.as_mut_slice()[start].flags = 4;
        m.ops.as_mut_slice()[start].a = 0;
    }
    // 3. Frameless register-cached leaf (`x12 = arg0`, `x13 = 10`, `return x12 + x13`).
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_cached, 0);
        let p0 = b.slot(TY_I64);
        let k10 = b.slot(TY_I64);
        let out = b.slot(TY_I64);
        b.op(OP_PARAM, TY_I64, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, k10, 10, 0);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2) | FLAG_DEAD_D, out, p0, k10);
        b.op(OP_RETI, TY_I64, 1, 0, out, 0);
        b.finish();
        m.ops.as_mut_slice()[start].flags = 4;
        m.ops.as_mut_slice()[start].a = 0;
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        b.call(f_void, &[], None);
        let k40 = b.konst_new(TY_I64, 40);
        let v41 = b.call(f_inc1, &[(TY_I64, k40)], Some(TY_I64)).unwrap();
        let v42 = b.call(f_inc2, &[(TY_I64, v41)], Some(TY_I64)).unwrap();
        let v52 = b.call(f_cached, &[(TY_I64, v42)], Some(TY_I64)).unwrap();
        let want52 = b.konst_new(TY_I64, 52);
        let ok = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, v52, want52, ok);
        b.br(trap);
        b.place(ok);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.place(trap);
        b.trap();
        b.finish();
    }

    // Verify `ENC_FRAMELESS` appears in `__unwind_info` bytes.
    let all_fs = Funcs::all(&m);
    let up = unwind_plan(&m, 0, m.personality.unwrap().1, &all_fs);
    assert!(
        up.bytes.chunks_exact(4).any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == ENC_FRAMELESS),
        "expected ENC_FRAMELESS encoding in __unwind_info"
    );

    // Whole binary: GPU == CPU twin & executes cleanly.
    let (path, _) = both(&ctx, &be, &cpu, &m, "frameless_whole").expect("frameless_whole compiles");
    assert!(codesign_ok(&path), "frameless_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "frameless_whole: ok={ok} out={out:?}");

    // Stripped + ICF (`f_inc2` folded into `f_inc1`): GPU == CPU twin byte-for-bit & executes cleanly.
    let mut plan = Funcs::reachable(&m);
    assert_eq!(fold_identical(&mut m, &mut plan), 1, "expected f_inc2 folded into f_inc1");
    m.strip_plan = Some(Box::new(plan));
    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/frameless_icf_strip"), format!("{c}/frameless_icf_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "frameless_icf_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "frameless_icf_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "frameless_icf_strip: ok={ok} out={out:?}");
}

/// Wave 21 Rule-0 test: multi-arg `OP_PARAM 0..=7` frameless leaves (including `uxtb`/`uxth` narrow zero-extension)
/// AND whole-function callee-saved `x19..x22` (`k = 4..=7`, `OP_PROLOGUE` `sub = 5/6/7`, `OP_RET`/`OP_RETI` `sub = 2/3`)
/// surviving across loop back-edges and nested calls that also use `x19..x22`, with 100% GPU == CPU byte-identity.
#[test]
fn multi_arg_frameless_and_callee_saved_x19_x22_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let ca = |k: u16| k << FLAG_CA_SHIFT;
    let cb = |k: u16| k << FLAG_CB_SHIFT;
    let fd = |k: u16| k << FLAG_FD_SHIFT;

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 12, blocks: 64 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let f_leaf3 = m.declare_func();
    let f_narrow = m.declare_func();
    let f_inner = m.declare_func();
    let f_loop = m.declare_func();
    let f_pair1 = m.declare_func();
    let f_large = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    // 1. 3-arg frameless leaf `f_leaf3(a: i64, b: i64, c: i32) -> i64 = (a + b) + (c as u64)` (`sub = 4` / `sub = 1`).
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_leaf3, 0);
        let p0 = b.slot(TY_I64);
        let p1 = b.slot(TY_I64);
        let p2 = b.slot(TY_I32);
        let t0 = b.slot(TY_I64);
        let t1 = b.slot(TY_I64);
        let t2 = b.slot(TY_I64);
        b.op(OP_PARAM, TY_I64, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0);
        b.op(OP_PARAM, TY_I64, 1 | fd(2) | FLAG_REG_ONLY_D, p1, 0, 0);
        b.op(OP_PARAM, TY_I32, 2 | fd(3) | FLAG_REG_ONLY_D, p2, 0, 0);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2) | fd(1) | FLAG_REG_ONLY_D, t0, p0, p1);
        b.op(OP_ZEXT, TY_I64, 2 | ca(3) | FLAG_DEAD_D, t1, p2, 0);
        b.op(OP_ADD, TY_I64, cb(1) | FLAG_DEAD_D, t2, t1, t0);
        b.op(OP_RETI, TY_I64, 1, 0, t2, 0);
        b.finish();
        m.ops.as_mut_slice()[start].flags = 4;
        m.ops.as_mut_slice()[start].a = 0;
    }

    // 2. Narrow frameless leaf `f_narrow(a: u8, b: u16) -> u32 = (a as u32) + (b as u32)`: verifies `uxtb`/`uxth` on `OP_PARAM`.
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_narrow, 0);
        let p0 = b.slot(TY_I8);
        let p1 = b.slot(TY_I16);
        let z0 = b.slot(TY_I32);
        let z1 = b.slot(TY_I32);
        let out = b.slot(TY_I32);
        b.op(OP_PARAM, TY_I8, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0);
        b.op(OP_PARAM, TY_I16, 1 | fd(2) | FLAG_REG_ONLY_D, p1, 0, 0);
        b.op(OP_ZEXT, TY_I32, ca(1) | fd(1) | FLAG_REG_ONLY_D, z0, p0, 0);
        b.op(OP_ZEXT, TY_I32, 1 | ca(2) | FLAG_DEAD_D, z1, p1, 0);
        b.op(OP_ADD, TY_I32, cb(1) | FLAG_DEAD_D, out, z1, z0);
        b.op(OP_RETI, TY_I32, 1, 0, out, 0);
        b.finish();
        m.ops.as_mut_slice()[start].flags = 4;
        m.ops.as_mut_slice()[start].a = 0;
    }

    // 3. Nested callee `f_inner(v: i64) -> i64 = v + 1` using `sub = 6` / `sub = 3` and clobbering ALL of `x19..x22`.
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_inner, 0);
        let pv = b.slot(TY_I64);
        let c1 = b.slot(TY_I64);
        let c2 = b.slot(TY_I64);
        let c3 = b.slot(TY_I64);
        let out = b.slot(TY_I64);
        b.op(OP_PARAM, TY_I64, fd(4) | FLAG_REG_ONLY_D, pv, 0, 0);
        b.op(OP_CONST, TY_I64, fd(5) | FLAG_REG_ONLY_D, c1, 0xDEAD, 0);
        b.op(OP_CONST, TY_I64, fd(6) | FLAG_REG_ONLY_D, c2, 0xBEEF, 0);
        b.op(OP_CONST, TY_I64, fd(7) | FLAG_REG_ONLY_D, c3, 0xCAFE, 0);
        b.op(OP_ADDI, TY_I64, ca(4) | FLAG_DEAD_D, out, pv, 1);
        b.op(OP_RETI, TY_I64, 3, 0, out, 0);
        b.finish();
        m.ops.as_mut_slice()[start].flags = 6;
        m.ops.as_mut_slice()[start].a += 32;
    }

    // 4. Loop caller `f_loop(n: i64, step: i64) -> i64`: pins `i=x19`, `acc=x20`, `n=x21`, `step=x22` across
    //    loop back-edges AND calls to `f_inner` (`sub = 6` / `sub = 3`).
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_loop, 0);
        let s_i = b.slot(TY_I64);
        let s_acc = b.slot(TY_I64);
        let s_n = b.slot(TY_I64);
        let s_step = b.slot(TY_I64);
        let s_tmp = b.slot(TY_I64);
        let hdr = b.new_block();
        let done = b.new_block();

        b.op(OP_PARAM, TY_I64, fd(6) | FLAG_REG_ONLY_D, s_n, 0, 0);
        b.op(OP_PARAM, TY_I64, 1 | fd(7) | FLAG_REG_ONLY_D, s_step, 0, 0);
        b.op(OP_CONST, TY_I64, fd(4) | FLAG_REG_ONLY_D, s_i, 0, 0);
        b.op(OP_CONST, TY_I64, fd(5) | FLAG_REG_ONLY_D, s_acc, 0, 0);
        b.place(hdr);
        b.op(OP_JMP_ULE, TY_I64, ca(6) | cb(4), done.0, s_n, s_i); // exit if n <= i
        b.op(OP_ARG, TY_I64, ca(7), 0, s_step, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_inner.0, 0);
        b.op(OP_RETVAL, TY_I64, FLAG_DEAD_D, s_tmp, 0, 0);
        b.op(OP_ADD, TY_I64, cb(5) | fd(5) | FLAG_REG_ONLY_D, s_acc, s_tmp, s_acc);
        b.op(OP_ADDI, TY_I64, ca(4) | fd(4) | FLAG_REG_ONLY_D, s_i, s_i, 1);
        b.br(hdr);
        b.place(done);
        b.op(OP_RETI, TY_I64, 3 | ca(5), 0, s_acc, 0);
        b.finish();
        m.ops.as_mut_slice()[start].flags = 6;
        m.ops.as_mut_slice()[start].a += 32;
    }

    // 5. 1-pair callee-saved function `f_pair1(x: i64, y: i64) -> i64 = x + y` (`sub = 5` / `sub = 2`).
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_pair1, 0);
        let sx = b.slot(TY_I64);
        let sy = b.slot(TY_I64);
        let out = b.slot(TY_I64);
        b.op(OP_PARAM, TY_I64, fd(4) | FLAG_REG_ONLY_D, sx, 0, 0);
        b.op(OP_PARAM, TY_I64, 1 | fd(5) | FLAG_REG_ONLY_D, sy, 0, 0);
        let zero = b.konst_new(TY_I64, 0);
        b.call(f_inner, &[(TY_I64, zero)], Some(TY_I64));
        b.op(OP_ADD, TY_I64, ca(4) | cb(5) | FLAG_DEAD_D, out, sx, sy);
        b.op(OP_RETI, TY_I64, 2, 0, out, 0);
        b.finish();
        m.ops.as_mut_slice()[start].flags = 5;
        m.ops.as_mut_slice()[start].a += 16;
    }

    // 6. Large-frame (`>= 4096`) 2-pair callee-saved function `f_large(x: i64) -> i64 = x + f_inner(x)` (`sub = 7` / `sub = 3`).
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_large, 0);
        let _big = b.slot_bytes(4096, 16);
        let sx = b.slot(TY_I64);
        let r = b.slot(TY_I64);
        let out = b.slot(TY_I64);
        b.op(OP_PARAM, TY_I64, fd(4) | FLAG_REG_ONLY_D, sx, 0, 0);
        b.op(OP_ARG, TY_I64, ca(4), 0, sx, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_inner.0, 0);
        b.op(OP_RETVAL, TY_I64, FLAG_DEAD_D, r, 0, 0);
        b.op(OP_ADD, TY_I64, cb(4) | FLAG_DEAD_D, out, r, sx);
        b.op(OP_RETI, TY_I64, 3, 0, out, 0);
        b.finish();
        m.ops.as_mut_slice()[start].flags = 7;
        m.ops.as_mut_slice()[start].a += 32;
    }

    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        let k10 = b.konst_new(TY_I64, 10);
        let k20 = b.konst_new(TY_I64, 20);
        let k12 = b.konst_new(TY_I32, 12);
        let r_leaf3 = b.call(f_leaf3, &[(TY_I64, k10), (TY_I64, k20), (TY_I32, k12)], Some(TY_I64)).unwrap();

        // Pass dirty high bits in `x0` (`0xABCD_0005`) and `x1` (`0x1234_0010`) into `f_narrow(u8, u16)` -> `5 + 16 = 21`!
        let dirty0 = b.konst_new(TY_I64, 0xABCD_0005);
        let dirty1 = b.konst_new(TY_I64, 0x1234_0010);
        let r_narrow = b.call(f_narrow, &[(TY_I64, dirty0), (TY_I64, dirty1)], Some(TY_I32)).unwrap();
        let r_narrow64 = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, 2, r_narrow64, r_narrow, 0);

        let k5 = b.konst_new(TY_I64, 5);
        let r_loop = b.call(f_loop, &[(TY_I64, k5), (TY_I64, k10)], Some(TY_I64)).unwrap(); // 5 * 11 = 55
        let r_pair1 = b.call(f_pair1, &[(TY_I64, k10), (TY_I64, k20)], Some(TY_I64)).unwrap(); // 30
        let r_large = b.call(f_large, &[(TY_I64, k20)], Some(TY_I64)).unwrap(); // 20 + 21 = 41

        // Total: 42 + 21 + 55 + 30 + 41 = 189.
        let s1 = b.bin_new(OP_ADD, TY_I64, r_leaf3, r_narrow64);
        let s2 = b.bin_new(OP_ADD, TY_I64, r_loop, r_pair1);
        let s3 = b.bin_new(OP_ADD, TY_I64, s1, s2);
        let total = b.bin_new(OP_ADD, TY_I64, s3, r_large);
        let want189 = b.konst_new(TY_I64, 189);
        let ok = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, total, want189, ok);
        b.br(trap);
        b.place(ok);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.place(trap);
        b.trap();
        b.finish();
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "x19_x22_whole").expect("x19_x22_whole compiles");
    assert!(codesign_ok(&path), "x19_x22_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "x19_x22_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/x19_x22_strip"), format!("{c}/x19_x22_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "x19_x22_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "x19_x22_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "x19_x22_strip: ok={ok} out={out:?}");
}

/// Wave 22 Rule-0 test: immediate `#imm12` (`sub = 1`, `0..4096`) compare (`OP_ICMP_*`) and compare-and-branch
/// (`OP_JMP_*`) across all 6 conditions (`EQ/NE/ULT/ULE/SLT/SLE`), all widths (`I8/I16/I32/I64/PTR`, including signed
/// negative `i8`/`i16` values and boundary immediates `0`/`4095`), `CA` (`x12`/`x19`) register caching, `cons == 0`
/// guard on narrow signed `SLT`/`SLE`, and 100% GPU == CPU byte-identity.
#[test]
fn cmp_and_jmp_imm12_all_conds_widths_and_cache_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let ca = |k: u16| k << FLAG_CA_SHIFT;
    let fd = |k: u16| k << FLAG_FD_SHIFT;

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 4, blocks: 128 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        let assert_icmp = |b: &mut FuncBuilder, code: u8, ty: u8, flags: u16, lhs: u32, imm: u32, expect: bool| {
            let c = b.slot(TY_I8);
            b.op(code, ty, 1 | flags | FLAG_DEAD_D, c, lhs, imm);
            if expect {
                b.jmp_z(c, trap);
            } else {
                b.jmp_nz(c, trap);
            }
        };
        let assert_jmp = |b: &mut FuncBuilder, code: u8, ty: u8, flags: u16, lhs: u32, imm: u32, expect: bool| {
            let ok = b.new_block();
            if expect {
                b.op(code, ty, 1 | flags, ok.0, lhs, imm);
                b.br(trap);
            } else {
                b.op(code, ty, 1 | flags, trap.0, lhs, imm);
                b.br(ok);
            }
            b.place(ok);
        };

        // 1. `TY_I8` signed negative `-5` (`0xFB = 251u8`):
        //    - unsigned `ULT/ULE 10` are FALSE (`251 >= 10`), `EQ 251` is TRUE, `NE 0` is TRUE.
        //    - signed `SLT/SLE 10` and `SLT/SLE 0` are TRUE (`-5 < 0`), even if `CA=1` (`w12 = 251` unsigned!) is set
        //      because `sub=1` signed `TY_I8` uses `ldrsb` (`cons == 0`, must NOT substitute zero-ext `w12`)!
        let s_neg5 = b.slot(TY_I8);
        b.op(OP_CONST, TY_I8, fd(1), s_neg5, 0xFB, 0);
        assert_icmp(&mut b, OP_ICMP_EQ, TY_I8, ca(1), s_neg5, 251, true);
        assert_icmp(&mut b, OP_ICMP_NE, TY_I8, ca(1), s_neg5, 0, true);
        assert_icmp(&mut b, OP_ICMP_ULT, TY_I8, ca(1), s_neg5, 10, false);
        assert_icmp(&mut b, OP_ICMP_ULE, TY_I8, ca(1), s_neg5, 251, true);
        assert_icmp(&mut b, OP_ICMP_SLT, TY_I8, ca(1), s_neg5, 0, true);
        assert_icmp(&mut b, OP_ICMP_SLE, TY_I8, ca(1), s_neg5, 10, true);
        assert_jmp(&mut b, OP_JMP_EQ, TY_I8, ca(1), s_neg5, 251, true);
        assert_jmp(&mut b, OP_JMP_NE, TY_I8, ca(1), s_neg5, 251, false);
        assert_jmp(&mut b, OP_JMP_ULT, TY_I8, ca(1), s_neg5, 252, true);
        assert_jmp(&mut b, OP_JMP_ULE, TY_I8, ca(1), s_neg5, 250, false);
        assert_jmp(&mut b, OP_JMP_SLT, TY_I8, ca(1), s_neg5, 0, true);
        assert_jmp(&mut b, OP_JMP_SLE, TY_I8, ca(1), s_neg5, 0, true);

        // 2. `TY_I16` signed negative `-200` (`0xFF38 = 65336u16`): `SLT 0` true, `ULT 4095` false.
        let s_neg200 = b.konst_new(TY_I16, (-200i16) as u16 as u64);
        assert_icmp(&mut b, OP_ICMP_SLT, TY_I16, 0, s_neg200, 0, true);
        assert_icmp(&mut b, OP_ICMP_SLE, TY_I16, 0, s_neg200, 4095, true);
        assert_icmp(&mut b, OP_ICMP_ULT, TY_I16, 0, s_neg200, 4095, false);
        assert_jmp(&mut b, OP_JMP_SLT, TY_I16, 0, s_neg200, 1, true);
        assert_jmp(&mut b, OP_JMP_ULE, TY_I16, 0, s_neg200, 4095, false);

        // 3. `TY_I32` signed negative `-1` (`0xFFFF_FFFF`) and `4095` boundary in callee-saved `x19` (`k = 4`):
        let s_m1 = b.slot(TY_I32);
        b.op(OP_CONST, TY_I32, fd(4) | FLAG_REG_ONLY_D, s_m1, 0xFFFF_FFFF, 0);
        assert_icmp(&mut b, OP_ICMP_SLT, TY_I32, ca(4), s_m1, 0, true);
        assert_icmp(&mut b, OP_ICMP_ULT, TY_I32, ca(4), s_m1, 4095, false);
        assert_jmp(&mut b, OP_JMP_SLE, TY_I32, ca(4), s_m1, 0, true);
        let s_4095 = b.slot(TY_I32);
        b.op(OP_CONST, TY_I32, fd(4) | FLAG_REG_ONLY_D, s_4095, 4095, 0);
        assert_icmp(&mut b, OP_ICMP_EQ, TY_I32, ca(4), s_4095, 4095, true);
        assert_icmp(&mut b, OP_ICMP_ULT, TY_I32, ca(4), s_4095, 4095, false);
        assert_icmp(&mut b, OP_ICMP_ULE, TY_I32, ca(4), s_4095, 4095, true);
        assert_jmp(&mut b, OP_JMP_EQ, TY_I32, ca(4), s_4095, 4095, true);

        // 4. `TY_I64` negative `-1` and `42` in `x19` (`k = 4`):
        let s_i64_m1 = b.slot(TY_I64);
        b.op(OP_CONST, TY_I64, fd(4) | FLAG_REG_ONLY_D, s_i64_m1, 0xFFFF_FFFF, 0xFFFF_FFFF);
        assert_icmp(&mut b, OP_ICMP_SLT, TY_I64, ca(4), s_i64_m1, 0, true);
        assert_icmp(&mut b, OP_ICMP_ULT, TY_I64, ca(4), s_i64_m1, 1, false);
        assert_jmp(&mut b, OP_JMP_SLT, TY_I64, ca(4), s_i64_m1, 100, true);
        let s_i64_42 = b.slot(TY_I64);
        b.op(OP_CONST, TY_I64, fd(4) | FLAG_REG_ONLY_D, s_i64_42, 42, 0);
        assert_jmp(&mut b, OP_JMP_EQ, TY_I64, ca(4), s_i64_42, 42, true);
        assert_jmp(&mut b, OP_JMP_SLE, TY_I64, ca(4), s_i64_42, 42, true);
        assert_jmp(&mut b, OP_JMP_SLT, TY_I64, ca(4), s_i64_42, 42, false);

        // 5. `TY_PTR` (`EQ/NE/ULT/ULE` against null `0` and non-null `4095`):
        let s_null = b.slot(TY_PTR);
        b.op(OP_CONST, TY_PTR, fd(4) | FLAG_REG_ONLY_D, s_null, 0, 0);
        assert_icmp(&mut b, OP_ICMP_EQ, TY_PTR, ca(4), s_null, 0, true);
        assert_icmp(&mut b, OP_ICMP_NE, TY_PTR, ca(4), s_null, 0, false);
        assert_jmp(&mut b, OP_JMP_EQ, TY_PTR, ca(4), s_null, 0, true);
        assert_jmp(&mut b, OP_JMP_ULT, TY_PTR, ca(4), s_null, 1, true);
        assert_jmp(&mut b, OP_JMP_ULE, TY_PTR, ca(4), s_null, 0, true);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 2, 0, rc, 0);
        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[main_start].flags = 5;
        m.ops.as_mut_slice()[main_start].a += 16;
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "cmp_imm12_whole").expect("cmp_imm12_whole compiles");
    assert!(codesign_ok(&path), "cmp_imm12_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "cmp_imm12_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/cmp_imm12_strip"), format!("{c}/cmp_imm12_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "cmp_imm12_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "cmp_imm12_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "cmp_imm12_strip: ok={ok} out={out:?}");
}

/// Wave 23 Rule-0 test: scaled register-indexed load `OP_LOAD_IDX` (`d = *(ty*)(a + (b << sub))`) across all 7
/// non-128 types (`I8/I16/I32/I64/F32/F64/PTR`), all scales `sub in 0..=4` (4w single-`ldr` natural/unscaled and 5w
/// mismatched-scale fallback), `CA`/`CB`/`FD`/`FLAG_REG_ONLY_D` (`x12`/`x19`), `can_forward_x9`, `forward_b_mov`,
/// `prod_kind` forwarding into `OP_ADDI`, execution (`"ok\n"`), and 100% GPU == CPU byte-identity.
#[test]
fn load_idx_all_types_scales_forwarding_and_cache_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::cpu::StencilCheck;
    use concorde_codegen::ir::{Caps, Op};
    use concorde_codegen::opcodes::*;

    let sc = StencilCheck::new();
    let w = |ty, sub| sc.op_words(&Op { code: OP_LOAD_IDX, ty, flags: sub, d: 0, a: 0, b: 0 });
    assert_eq!((w(TY_I8, 0), w(TY_I8, 1), w(TY_I8, 3)), (4, 5, 5));
    assert_eq!((w(TY_I16, 0), w(TY_I16, 1), w(TY_I16, 2)), (4, 4, 5));
    assert_eq!((w(TY_I32, 0), w(TY_I32, 2), w(TY_I32, 3)), (4, 4, 5));
    assert_eq!((w(TY_F32, 0), w(TY_F32, 2), w(TY_F32, 4)), (4, 4, 5));
    assert_eq!((w(TY_I64, 0), w(TY_I64, 3), w(TY_I64, 4)), (4, 4, 5));
    assert_eq!((w(TY_F64, 0), w(TY_F64, 3), w(TY_F64, 4)), (4, 4, 5));
    assert_eq!((w(TY_PTR, 0), w(TY_PTR, 3), w(TY_PTR, 4)), (4, 4, 5));

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let ca = |k: u16| k << FLAG_CA_SHIFT;
    let cb = |k: u16| k << FLAG_CB_SHIFT;
    let fd = |k: u16| k << FLAG_FD_SHIFT;

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 4, blocks: 64 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        let arr = b.slot_bytes(64, 16);
        let base = b.slot(TY_PTR);
        b.op(OP_FRAMEADDR, TY_PTR, fd(4), base, arr, 0); // `x19 = &arr` (write-through)

        // Populate `arr`:
        // [3] = 0x5Au8, [10] = 0x1234u16, [16] = 0x1122_3344u32, [24] = 3.5f32, [32] = 0xAA00_0000_0000_0007u64,
        // [40] = 6.25f64, [48] = &arr (ptr).
        let v_u8 = b.konst_new(TY_I8, 0x5A);
        b.store(TY_I8, base, v_u8, 3);
        let v_u16 = b.konst_new(TY_I16, 0x1234);
        b.store(TY_I16, base, v_u16, 10);
        let v_u32 = b.konst_new(TY_I32, 0x1122_3344);
        b.store(TY_I32, base, v_u32, 16);
        let f32_bits = 3.5f32.to_bits() as u64;
        let v_f32 = b.konst_new(TY_F32, f32_bits);
        b.store(TY_F32, base, v_f32, 24);
        let v_u64 = b.konst_new(TY_I64, 0xAA00_0000_0000_0007);
        b.store(TY_I64, base, v_u64, 32);
        let f64_bits = 6.25f64.to_bits();
        let v_f64 = b.konst_new(TY_F64, f64_bits);
        b.store(TY_F64, base, v_f64, 40);
        b.store(TY_PTR, base, base, 48);

        // 1. `TY_I8` `sub = 0` with `CA=4` (`x19`) + `CB=1` (`x12 = 3`) + `FD=2 | REG_ONLY_D` (`w13 = 0x5A`):
        let idx = b.slot(TY_I64);
        let r_u8 = b.slot(TY_I8);
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, idx, 3, 0);
        b.op(OP_LOAD_IDX, TY_I8, ca(4) | cb(1) | fd(2) | FLAG_REG_ONLY_D, r_u8, base, idx);
        let ok1 = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1 | ca(2), ok1.0, r_u8, 0x5A);
        b.br(trap);
        b.place(ok1);

        // 2. `TY_I16` `sub = 1` (natural 4w `ldrh w0, [x9, x1, lsl #1]`) with `forward_b_mov` (`OP_CONST 5 | DEAD_D`):
        let idx5 = b.slot(TY_I64);
        let r_u16 = b.slot(TY_I16);
        b.op(OP_CONST, TY_I64, FLAG_DEAD_D, idx5, 5, 0);
        b.op(OP_LOAD_IDX, TY_I16, 1 | ca(4), r_u16, base, idx5);
        let ok2 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I16, r_u16, v_u16, ok2);
        b.br(trap);
        b.place(ok2);

        // 3. `TY_I32` `sub = 2` (natural 4w `ldr w0, [x9, x1, lsl #2]`, idx = 4 -> off 16) + `prod` forward to `OP_ADDI`:
        let idx4 = b.konst_new(TY_I64, 4);
        let r_u32 = b.slot(TY_I32);
        let r_u32_p1 = b.slot(TY_I32);
        b.op(OP_LOAD_IDX, TY_I32, 2 | ca(4) | FLAG_DEAD_D, r_u32, base, idx4);
        b.op(OP_ADDI, TY_I32, 0, r_u32_p1, r_u32, 1);
        let want_u32 = b.konst_new(TY_I32, 0x1122_3345);
        let ok3 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I32, r_u32_p1, want_u32, ok3);
        b.br(trap);
        b.place(ok3);

        // 4. `TY_F32` `sub = 3` (mismatched 5w `add x9, x9, x1, lsl #3; ldr w0, [x9]`, idx = 3 -> off 24):
        let idx3 = b.konst_new(TY_I64, 3);
        let r_f32 = b.slot(TY_F32);
        b.op(OP_LOAD_IDX, TY_F32, 3 | ca(4), r_f32, base, idx3);
        let c_f32 = b.slot(TY_I8);
        b.op(OP_FCMP_EQ, TY_F32, FLAG_DEAD_D, c_f32, r_f32, v_f32);
        b.jmp_z(c_f32, trap);

        // 5. `TY_I64` `sub = 4` (mismatched 5w `lsl #4`, idx = 2 -> off 32) with `can_forward_x9` (`OP_FRAMEADDR | DEAD_D`):
        let idx2 = b.slot(TY_I64);
        let tmp_p = b.slot(TY_PTR);
        let r_u64 = b.slot(TY_I64);
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, idx2, 2, 0);
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, tmp_p, arr, 0);
        b.op(OP_LOAD_IDX, TY_I64, 4 | cb(1), r_u64, tmp_p, idx2);
        let ok5 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, r_u64, v_u64, ok5);
        b.br(trap);
        b.place(ok5);

        // 6. `TY_F64` `sub = 3` (natural 4w `ldr x0, [x9, x1, lsl #3]`, idx = 5 -> off 40):
        let idx5_f64 = b.konst_new(TY_I64, 5);
        let r_f64 = b.slot(TY_F64);
        b.op(OP_LOAD_IDX, TY_F64, 3 | ca(4), r_f64, base, idx5_f64);
        let c_f64 = b.slot(TY_I8);
        b.op(OP_FCMP_EQ, TY_F64, FLAG_DEAD_D, c_f64, r_f64, v_f64);
        b.jmp_z(c_f64, trap);

        // 7. `TY_PTR` `sub = 3` (natural 4w, idx = 6 -> off 48, equals `base`):
        let idx6 = b.konst_new(TY_I64, 6);
        let r_ptr = b.slot(TY_PTR);
        b.op(OP_LOAD_IDX, TY_PTR, 3 | ca(4), r_ptr, base, idx6);
        let ok7 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, r_ptr, base, ok7);
        b.br(trap);
        b.place(ok7);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 2, 0, rc, 0);
        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[main_start].flags = 5;
        m.ops.as_mut_slice()[main_start].a += 16;
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "load_idx_whole").expect("load_idx_whole compiles");
    assert!(codesign_ok(&path), "load_idx_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "load_idx_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/load_idx_strip"), format!("{c}/load_idx_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "load_idx_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "load_idx_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "load_idx_strip: ok={ok} out={out:?}");
}

/// Wave 24 Rule-0 test: scaled register-indexed store `OP_STORE_IDX` (`*(ty*)(d + (b << sub)) = a`) across all 7
/// non-128 types (`I8/I16/I32/I64/F32/F64/PTR`), all scales `sub in 0..=4` (4w single-`str` natural/unscaled and 5w
/// mismatched-scale fallback), `CA` (`a` value) + `CB` (`d` base ptr in `x19`), `can_forward_x9` + `CA`, negative
/// alias guard on `OP_STORE_IDX(d=p, a=v, b=p)`, execution (`"ok\n"`), and 100% GPU == CPU byte-identity.
#[test]
fn store_idx_all_types_scales_forwarding_and_cache_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::cpu::StencilCheck;
    use concorde_codegen::ir::{Caps, Op};
    use concorde_codegen::opcodes::*;

    let sc = StencilCheck::new();
    let w = |ty, sub| sc.op_words(&Op { code: OP_STORE_IDX, ty, flags: sub, d: 0, a: 0, b: 0 });
    assert_eq!((w(TY_I8, 0), w(TY_I8, 1), w(TY_I8, 3)), (4, 5, 5));
    assert_eq!((w(TY_I16, 0), w(TY_I16, 1), w(TY_I16, 2)), (4, 4, 5));
    assert_eq!((w(TY_I32, 0), w(TY_I32, 2), w(TY_I32, 3)), (4, 4, 5));
    assert_eq!((w(TY_F32, 0), w(TY_F32, 2), w(TY_F32, 4)), (4, 4, 5));
    assert_eq!((w(TY_I64, 0), w(TY_I64, 3), w(TY_I64, 4)), (4, 4, 5));
    assert_eq!((w(TY_F64, 0), w(TY_F64, 3), w(TY_F64, 4)), (4, 4, 5));
    assert_eq!((w(TY_PTR, 0), w(TY_PTR, 3), w(TY_PTR, 4)), (4, 4, 5));

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let ca = |k: u16| k << FLAG_CA_SHIFT;
    let cb = |k: u16| k << FLAG_CB_SHIFT;
    let fd = |k: u16| k << FLAG_FD_SHIFT;

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 4, blocks: 64 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        let arr = b.slot_bytes(64, 16);
        let base = b.slot(TY_PTR);
        b.op(OP_FRAMEADDR, TY_PTR, fd(4), base, arr, 0); // `x19 = &arr`

        // 1. `TY_I8` `sub = 0` with `CB=4` (`x19` base) + `CA=1` (`w12 = 0x5A` val), idx = 3 -> `arr[3] = 0x5A`.
        let v_u8 = b.slot(TY_I8);
        let idx3 = b.konst_new(TY_I64, 3);
        b.op(OP_CONST, TY_I8, fd(1) | FLAG_REG_ONLY_D, v_u8, 0x5A, 0);
        b.op(OP_STORE_IDX, TY_I8, cb(4) | ca(1), base, v_u8, idx3);

        // 2. `TY_I16` `sub = 1` (4w natural `strh w0, [x9, x16, lsl #1]`) with `CB=4` + `CA=1`, idx = 5 -> `arr[10]`.
        let v_u16 = b.slot(TY_I16);
        let idx5 = b.konst_new(TY_I64, 5);
        b.op(OP_CONST, TY_I16, fd(1), v_u16, 0x1234, 0);
        b.op(OP_STORE_IDX, TY_I16, 1 | cb(4) | ca(1), base, v_u16, idx5);

        // 3. `TY_I32` `sub = 2` (4w natural `str w0, [x9, x16, lsl #2]`) with `can_forward_x9` (`OP_FRAMEADDR | DEAD_D`)
        //    + `CA=1` (`w12 = 0x1122_3344`), idx = 4 -> `arr[16]`.
        let v_u32 = b.slot(TY_I32);
        let idx4 = b.konst_new(TY_I64, 4);
        let tmp_p = b.slot(TY_PTR);
        b.op(OP_CONST, TY_I32, fd(1), v_u32, 0x1122_3344, 0);
        b.op(OP_FRAMEADDR, TY_PTR, FLAG_DEAD_D, tmp_p, arr, 0);
        b.op(OP_STORE_IDX, TY_I32, 2 | ca(1), tmp_p, v_u32, idx4);

        // 4. `TY_F32` `sub = 3` (5w mismatched `lsl #3`), idx = 3 -> `arr[24]`.
        let f32_bits = 3.5f32.to_bits() as u64;
        let v_f32 = b.konst_new(TY_F32, f32_bits);
        b.op(OP_STORE_IDX, TY_F32, 3 | cb(4), base, v_f32, idx3);

        // 5. `TY_I64` `sub = 4` (5w mismatched `lsl #4`), idx = 2 -> `arr[32]`, `CB=4` + `CA=1`.
        let v_u64 = b.slot(TY_I64);
        let idx2 = b.konst_new(TY_I64, 2);
        b.op(OP_CONST, TY_I64, fd(1), v_u64, 0x0000_0007, 0xAA00_0000);
        b.op(OP_STORE_IDX, TY_I64, 4 | cb(4) | ca(1), base, v_u64, idx2);

        // 6. `TY_F64` `sub = 3` (4w natural `str x0, [x9, x16, lsl #3]`), idx = 5 -> `arr[40]`.
        let f64_bits = 6.25f64.to_bits();
        let v_f64 = b.konst_new(TY_F64, f64_bits);
        b.op(OP_STORE_IDX, TY_F64, 3 | cb(4), base, v_f64, idx5);

        // 7. `TY_PTR` `sub = 3` (4w natural), idx = 6 -> `arr[48] = base`, `CB=4` + `CA=4`.
        let idx6 = b.konst_new(TY_I64, 6);
        b.op(OP_STORE_IDX, TY_PTR, 3 | cb(4) | ca(4), base, base, idx6);

        // Read back every stored element with plain `OP_LOAD` and verify!
        let r_u8 = b.slot(TY_I8);
        b.load(TY_I8, r_u8, base, 3);
        let ok1 = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1, ok1.0, r_u8, 0x5A);
        b.br(trap);
        b.place(ok1);

        let r_u16 = b.slot(TY_I16);
        b.load(TY_I16, r_u16, base, 10);
        let ok2 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I16, r_u16, v_u16, ok2);
        b.br(trap);
        b.place(ok2);

        let r_u32 = b.slot(TY_I32);
        b.load(TY_I32, r_u32, base, 16);
        let ok3 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I32, r_u32, v_u32, ok3);
        b.br(trap);
        b.place(ok3);

        let r_f32 = b.slot(TY_F32);
        b.load(TY_F32, r_f32, base, 24);
        let c_f32 = b.slot(TY_I8);
        b.op(OP_FCMP_EQ, TY_F32, FLAG_DEAD_D, c_f32, r_f32, v_f32);
        b.jmp_z(c_f32, trap);

        let r_u64 = b.slot(TY_I64);
        b.load(TY_I64, r_u64, base, 32);
        let ok5 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, r_u64, v_u64, ok5);
        b.br(trap);
        b.place(ok5);

        let r_f64 = b.slot(TY_F64);
        b.load(TY_F64, r_f64, base, 40);
        let c_f64 = b.slot(TY_I8);
        b.op(OP_FCMP_EQ, TY_F64, FLAG_DEAD_D, c_f64, r_f64, v_f64);
        b.jmp_z(c_f64, trap);

        let r_ptr = b.slot(TY_PTR);
        b.load(TY_PTR, r_ptr, base, 48);
        let ok7 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, r_ptr, base, ok7);
        b.br(trap);
        b.place(ok7);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 2, 0, rc, 0);
        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[main_start].flags = 5;
        m.ops.as_mut_slice()[main_start].a += 16;
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "store_idx_whole").expect("store_idx_whole compiles");
    assert!(codesign_ok(&path), "store_idx_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "store_idx_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/store_idx_strip"), format!("{c}/store_idx_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "store_idx_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "store_idx_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "store_idx_strip: ok={ok} out={out:?}");
}

/// Wave 25 Rule-0 test: direct 0w/1w/3w ARM64 register-patched instruction synthesis across `OP_COPY` (0w self-copy &
/// 1w reg-reg), binary ALU (`ADD`/`SUB`/`MUL`/`AND`/`OR`/`XOR`/`SHL`/`LSHR`/`ASHR`, 32b & 64b), immediate ALU/shifts
/// (`ADDI`/`SUBI`/`SHLI`/`LSHRI`/`ASHRI`, incl. shift `#0` and `#31`/`#63`), `OP_LOAD`/`OP_STORE` (`I8..=I64`, `PTR`),
/// `OP_LOAD_IDX`, `OP_PTRIDX`, and 3w `OP_JMP_EQ..=OP_JMP_SLE` (`sub=0` reg-reg & `sub=1` `#imm12`, signed & unsigned).
/// Also verifies `op_prod_kind == 0` (no stale `x0` forwarding after direct-reg), `can_skip_store == false` before
/// direct-reg, exact `.text` word-count compression, execution (`"ok\n"`), `codesign`, and GPU == CPU byte-identity.
#[test]
fn direct_reg_1w_ops_shrink_text_execute_and_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let ca = |k: u16| k << FLAG_CA_SHIFT;
    let cb = |k: u16| k << FLAG_CB_SHIFT;
    let fd = |k: u16| k << FLAG_FD_SHIFT;

    // 1. Standalone 1-function module to assert EXACT `.text` word count (8 words = 32 bytes!) of a direct-reg leaf.
    {
        let mut ms = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
        let f = ms.declare_func();
        ms.entry_func = f.0;
        let start = ms.n_ops;
        let mut b = FuncBuilder::new(&mut ms, f, 0);
        let p0 = b.slot(TY_I64);
        let p1 = b.slot(TY_I64);
        let t = b.slot(TY_I64);
        b.op(OP_PARAM, TY_I64, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0); // 1w: mov x12, x0
        b.op(OP_PARAM, TY_I64, 1 | fd(2) | FLAG_REG_ONLY_D, p1, 0, 0); // 1w: mov x13, x1
        b.op(OP_COPY, TY_I64, ca(1) | fd(1) | FLAG_REG_ONLY_D, p0, p0, 0); // 0w!
        b.op(OP_COPY, TY_I64, ca(1) | fd(3) | FLAG_REG_ONLY_D, t, p0, 0); // 1w: mov x14, x12
        b.op(OP_ADD, TY_I64, ca(3) | cb(2) | fd(3) | FLAG_REG_ONLY_D, t, t, p1); // 1w: add x14, x14, x13
        b.op(OP_ADDI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, t, t, 5); // 1w: add x14, x14, #5
        b.op(OP_SHLI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, t, t, 1); // 1w: lsl x14, x14, #1
        b.op(OP_RETI, TY_I64, 1 | ca(3), 0, t, 0); // 2w: mov x0, x14; ret
        b.finish();
        ms.ops.as_mut_slice()[start].flags = 4;
        ms.ops.as_mut_slice()[start].a = 0;

        let (_, c) = dirs();
        let tm = cpu.compile(&ms, &format!("{c}/direct_leaf_size")).unwrap();
        assert_eq!(tm.text_bytes, 8 * 4, "direct-reg leaf should be exactly 8 words (32 bytes)");
        assert!(both(&ctx, &be, &cpu, &ms, "direct_leaf_exact").is_some(), "direct_leaf_exact compiles");
    }

    // 2. Full end-to-end execution + GPU == CPU twin module exercising every direct-reg opcode family & guard.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 8, blocks: 96 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let f_leaf = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    // `f_leaf(a: i64, b: i64) -> i64 = ((a + b) + 5) << 1` (exact 8-word frameless direct-reg leaf).
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_leaf, 0);
        let p0 = b.slot(TY_I64);
        let p1 = b.slot(TY_I64);
        let t = b.slot(TY_I64);
        b.op(OP_PARAM, TY_I64, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0);
        b.op(OP_PARAM, TY_I64, 1 | fd(2) | FLAG_REG_ONLY_D, p1, 0, 0);
        b.op(OP_COPY, TY_I64, ca(1) | fd(1) | FLAG_REG_ONLY_D, p0, p0, 0);
        b.op(OP_COPY, TY_I64, ca(1) | fd(3) | FLAG_REG_ONLY_D, t, p0, 0);
        b.op(OP_ADD, TY_I64, ca(3) | cb(2) | fd(3) | FLAG_REG_ONLY_D, t, t, p1);
        b.op(OP_ADDI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, t, t, 5);
        b.op(OP_SHLI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, t, t, 1);
        b.op(OP_RETI, TY_I64, 1 | ca(3), 0, t, 0);
        b.finish();
        m.ops.as_mut_slice()[start].flags = 4;
        m.ops.as_mut_slice()[start].a = 0;
    }

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        // A. Call `f_leaf(10, 6)` -> `((10 + 6) + 5) << 1 = 42`.
        let k10 = b.konst_new(TY_I64, 10);
        let k6 = b.konst_new(TY_I64, 6);
        let got42 = b.call(f_leaf, &[(TY_I64, k10), (TY_I64, k6)], Some(TY_I64)).unwrap();
        let ok_leaf = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok_leaf.0, got42, 42);
        b.br(trap);
        b.place(ok_leaf);

        // B. 64-bit binary ALU (`ADD`/`SUB`/`MUL`/`AND`/`OR`/`XOR`/`SHL`/`LSHR`/`ASHR`) + immediate ALU/shifts
        //    (`ADDI`/`SUBI`/`SHLI #0,#3,#63`/`LSHRI #0,#2,#63`/`ASHRI #0,#2,#63`) using `x12..x14` + `x19..x22`.
        let r1 = b.slot(TY_I64);
        let r2 = b.slot(TY_I64);
        let r3 = b.slot(TY_I64);
        let r4 = b.slot(TY_I64);
        let r5 = b.slot(TY_I64);
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, r1, 100, 0); // x12 = 100
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, r2, 37, 0); // x13 = 37
        b.op(OP_SUB, TY_I64, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, r3, r1, r2); // x14 = 63
        b.op(OP_MUL, TY_I64, ca(3) | cb(2) | fd(4) | FLAG_REG_ONLY_D, r4, r3, r2); // x19 = 63 * 37 = 2331
        b.op(OP_AND, TY_I64, ca(4) | cb(3) | fd(5) | FLAG_REG_ONLY_D, r5, r4, r3); // x20 = 2331 & 63 = 27
        b.op(OP_OR, TY_I64, ca(5) | cb(2) | fd(5) | FLAG_REG_ONLY_D, r5, r5, r2); // x20 = 27 | 37 = 63
        b.op(OP_XOR, TY_I64, ca(5) | cb(1) | fd(5) | FLAG_REG_ONLY_D, r5, r5, r1); // x20 = 63 ^ 100 = 91
        b.op(OP_SUBI, TY_I64, ca(5) | fd(5) | FLAG_REG_ONLY_D, r5, r5, 11); // x20 = 80
        b.op(OP_ADDI, TY_I64, ca(5) | fd(5) | FLAG_REG_ONLY_D, r5, r5, 16); // x20 = 96
        // Shifts: `96 << 2 = 384`, `384 >> 3 = 48`, `48 << 0 = 48`, `48 >> 0 = 48`, `-16 >>a 2 = -4`, `-4 >>a 63 = -1`.
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, r1, 2, 0); // x12 = 2
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, r2, 3, 0); // x13 = 3
        b.op(OP_SHL, TY_I64, ca(5) | cb(1) | fd(5) | FLAG_REG_ONLY_D, r5, r5, r1); // x20 = 384
        b.op(OP_LSHR, TY_I64, ca(5) | cb(2) | fd(5) | FLAG_REG_ONLY_D, r5, r5, r2); // x20 = 48
        b.op(OP_SHLI, TY_I64, ca(5) | fd(5) | FLAG_REG_ONLY_D, r5, r5, 0); // x20 = 48 (shift #0)
        b.op(OP_LSHRI, TY_I64, ca(5) | fd(5) | FLAG_REG_ONLY_D, r5, r5, 0); // x20 = 48 (shift #0)
        b.op(OP_ASHRI, TY_I64, ca(5) | fd(5) | FLAG_REG_ONLY_D, r5, r5, 0); // x20 = 48 (shift #0)
        let ok_alu64 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(5), ok_alu64.0, r5, 48); // 3w direct-reg imm12!
        b.br(trap);
        b.place(ok_alu64);

        // Negative 64-bit `ASHR`, `ASHRI`, `SHLI #63`, `LSHRI #63`, and direct-reg signed `OP_JMP_SLT`/`OP_JMP_SLE`:
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, r1, (-16i64) as u32, ((-16i64) >> 32) as u32); // x12 = -16
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, r2, 2, 0); // x13 = 2
        b.op(OP_ASHR, TY_I64, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, r3, r1, r2); // x14 = -4
        let ok_slt64 = b.new_block();
        b.op(OP_JMP_SLT, TY_I64, 1 | ca(3), ok_slt64.0, r3, 0); // -4 < 0 (3w direct-reg!)
        b.br(trap);
        b.place(ok_slt64);
        b.op(OP_ASHRI, TY_I64, ca(3) | fd(4) | FLAG_REG_ONLY_D, r4, r3, 63); // x19 = -1
        b.op(OP_SHLI, TY_I64, ca(4) | fd(5) | FLAG_REG_ONLY_D, r5, r4, 63); // x20 = 1 << 63 (i64::MIN)
        b.op(OP_LSHRI, TY_I64, ca(5) | fd(5) | FLAG_REG_ONLY_D, r5, r5, 63); // x20 = 1
        let ok_sh63 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(5), ok_sh63.0, r5, 1);
        b.br(trap);
        b.place(ok_sh63);
        let ok_sle64 = b.new_block();
        b.op(OP_JMP_SLE, TY_I64, ca(4) | cb(5), ok_sle64.0, r4, r5); // -1 <= 1 (3w direct-reg reg-reg!)
        b.br(trap);
        b.place(ok_sle64);

        // C. 32-bit `TY_I32` binary ALU + immediate ALU/shifts (`SHLI #31`, `LSHRI #31`, `ASHRI #2/#31`) + `OP_COPY` + `OP_JMP_*`:
        let w1 = b.slot(TY_I32);
        let w2 = b.slot(TY_I32);
        let w3 = b.slot(TY_I32);
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, w1, (-32i32) as u32, 0); // w12 = -32
        b.op(OP_CONST, TY_I32, fd(2) | FLAG_REG_ONLY_D, w2, 3, 0); // w13 = 3
        b.op(OP_ASHR, TY_I32, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, w3, w1, w2); // w14 = -4
        b.op(OP_COPY, TY_I32, ca(3) | fd(3) | FLAG_REG_ONLY_D, w3, w3, 0); // 0w self-copy
        b.op(OP_COPY, TY_I32, ca(3) | fd(4) | FLAG_REG_ONLY_D, w1, w3, 0); // 1w mov w19, w14 (-4)
        let ok_slt32 = b.new_block();
        b.op(OP_JMP_SLT, TY_I32, ca(4) | cb(2), ok_slt32.0, w1, w2); // -4i32 < 3i32
        b.br(trap);
        b.place(ok_slt32);
        b.op(OP_ASHRI, TY_I32, ca(4) | fd(4) | FLAG_REG_ONLY_D, w1, w1, 31); // w19 = -1i32 (0xFFFF_FFFF)
        b.op(OP_SHLI, TY_I32, ca(4) | fd(5) | FLAG_REG_ONLY_D, w2, w1, 31); // w20 = 0x8000_0000
        b.op(OP_LSHRI, TY_I32, ca(5) | fd(5) | FLAG_REG_ONLY_D, w2, w2, 31); // w20 = 1
        b.op(OP_ADDI, TY_I32, ca(5) | fd(5) | FLAG_REG_ONLY_D, w2, w2, 41); // w20 = 42
        b.op(OP_SUBI, TY_I32, ca(5) | fd(5) | FLAG_REG_ONLY_D, w2, w2, 2); // w20 = 40
        let ok_w40 = b.new_block();
        b.op(OP_JMP_EQ, TY_I32, 1 | ca(5), ok_w40.0, w2, 40);
        b.br(trap);
        b.place(ok_w40);

        // D. `OP_LOAD`, `OP_STORE`, `OP_LOAD_IDX`, `OP_PTRIDX` direct 1-word ops across `I8/I16/I32/I64/PTR`
        //    + `OP_JMP_NE`/`OP_JMP_ULT`/`OP_JMP_ULE` on narrow `I8`/`I16` and `TY_PTR`!
        let buf = b.slot_bytes(64, 16);
        let p_buf = b.slot(TY_PTR);
        let p_off = b.slot(TY_PTR);
        let idx = b.slot(TY_I64);
        b.op(OP_FRAMEADDR, TY_PTR, fd(4) | FLAG_REG_ONLY_D, p_buf, buf, 0); // x19 = &buf[0]
        // Store via direct-reg `OP_STORE` (`cb(4)` base ptr, `ca(1)` value) at non-zero aligned offsets:
        let s_u8 = b.slot(TY_I8);
        let s_u16 = b.slot(TY_I16);
        let s_u32 = b.slot(TY_I32);
        let s_u64 = b.slot(TY_I64);
        b.op(OP_CONST, TY_I8, fd(1) | FLAG_REG_ONLY_D, s_u8, 0xAB, 0);
        b.op(OP_STORE, TY_I8, cb(4) | ca(1), p_buf, s_u8, 3); // 1w: strb w12, [x19, #3]
        b.op(OP_CONST, TY_I16, fd(1) | FLAG_REG_ONLY_D, s_u16, 0xBEEF, 0);
        b.op(OP_STORE, TY_I16, cb(4) | ca(1), p_buf, s_u16, 6); // 1w: strh w12, [x19, #6]
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s_u32, 0x1234_5678, 0);
        b.op(OP_STORE, TY_I32, cb(4) | ca(1), p_buf, s_u32, 12); // 1w: str w12, [x19, #12]
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s_u64, 0xCAFE_BABE, 0x0000_0007);
        b.op(OP_STORE, TY_I64, cb(4) | ca(1), p_buf, s_u64, 24); // 1w: str x12, [x19, #24]
        b.op(OP_STORE, TY_PTR, cb(4) | ca(4), p_buf, p_buf, 32); // 1w: str x19, [x19, #32]

        // Load back via 1w direct-reg `OP_LOAD` + `OP_LOAD_IDX` + `OP_PTRIDX`:
        let l_u8 = b.slot(TY_I8);
        let l_u16 = b.slot(TY_I16);
        let l_u32 = b.slot(TY_I32);
        let l_u64 = b.slot(TY_I64);
        let l_ptr = b.slot(TY_PTR);
        b.op(OP_LOAD, TY_I8, ca(4) | fd(1) | FLAG_REG_ONLY_D, l_u8, p_buf, 3); // 1w: ldrb w12, [x19, #3]
        let ok_u8 = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1 | ca(1), ok_u8.0, l_u8, 0xAB); // 3w direct-reg!
        b.br(trap);
        b.place(ok_u8);
        // `OP_LOAD_IDX` scaled `TY_I16` (`idx = 3`, `lsl #1` -> offset 6) + `OP_JMP_ULT` / `OP_JMP_ULE`:
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, idx, 3, 0);
        b.op(OP_LOAD_IDX, TY_I16, 1 | ca(4) | cb(2) | fd(1) | FLAG_REG_ONLY_D, l_u16, p_buf, idx); // 1w: ldrh w12, [x19, x13, lsl #1]
        b.op(OP_CONST, TY_I16, fd(3) | FLAG_REG_ONLY_D, s_u16, 0xBEEF, 0);
        let ok_u16 = b.new_block();
        b.op(OP_JMP_EQ, TY_I16, ca(1) | cb(3), ok_u16.0, l_u16, s_u16);
        b.br(trap);
        b.place(ok_u16);
        // `OP_LOAD_IDX` scaled `TY_I32` (`idx = 3`, `lsl #2` -> offset 12):
        b.op(OP_LOAD_IDX, TY_I32, 2 | ca(4) | cb(2) | fd(1) | FLAG_REG_ONLY_D, l_u32, p_buf, idx); // 1w: ldr w12, [x19, x13, lsl #2]
        b.op(OP_CONST, TY_I32, fd(3) | FLAG_REG_ONLY_D, s_u32, 0x1234_5678, 0);
        let ok_u32 = b.new_block();
        b.op(OP_JMP_EQ, TY_I32, ca(1) | cb(3), ok_u32.0, l_u32, s_u32);
        b.br(trap);
        b.place(ok_u32);
        // `OP_PTRIDX` (`sub = 3`, `idx = 3` -> `&buf[24]`) + 1w `OP_LOAD` `TY_I64`:
        b.op(OP_PTRIDX, TY_I64, 3 | ca(4) | cb(2) | fd(5) | FLAG_REG_ONLY_D, p_off, p_buf, idx); // 1w: add x20, x19, x13, lsl #3
        b.op(OP_LOAD, TY_I64, ca(5) | fd(1) | FLAG_REG_ONLY_D, l_u64, p_off, 0); // 1w: ldr x12, [x20, #0]
        b.op(OP_CONST, TY_I64, fd(3) | FLAG_REG_ONLY_D, s_u64, 0xCAFE_BABE, 0x0000_0007);
        let ok_u64 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, ca(1) | cb(3), ok_u64.0, l_u64, s_u64);
        b.br(trap);
        b.place(ok_u64);
        // `OP_LOAD_IDX` unscaled `TY_PTR` (`idx = 32`, `sub = 0`) + `OP_JMP_NE` (`sub = 1`, `TY_PTR`, `!= 0`):
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, idx, 32, 0);
        b.op(OP_LOAD_IDX, TY_PTR, ca(4) | cb(2) | fd(1) | FLAG_REG_ONLY_D, l_ptr, p_buf, idx); // 1w: ldr x12, [x19, x13]
        let ok_ptr_nz = b.new_block();
        b.op(OP_JMP_NE, TY_PTR, 1 | ca(1), ok_ptr_nz.0, l_ptr, 0);
        b.br(trap);
        b.place(ok_ptr_nz);
        let ok_ptr_eq = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, ca(1) | cb(4), ok_ptr_eq.0, l_ptr, p_buf);
        b.br(trap);
        b.place(ok_ptr_eq);

        // E. Guard 1 (`op_prod_kind == 0` for direct-reg): poison `x0` with `999`, run direct-reg `OP_ADD` into `x12`,
        //    then run non-direct-reg `OP_ADDI` reading `[sp, #g_slot]` (which holds `77`, NOT `999` or `x12`!):
        let g_slot = b.konst_new(TY_I64, 77); // stack slot = 77
        let _poison_x0 = b.konst_new(TY_I64, 999); // x0 = 999
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, r1, 10, 0);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, r2, 20, 0);
        b.op(OP_ADD, TY_I64, ca(1) | cb(2) | fd(3) | FLAG_REG_ONLY_D, g_slot, r1, r2); // 1w direct-reg (`x14=30`, stack `g_slot` still 77!)
        let g_read = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, g_read, g_slot, 1); // MUST reload `[sp, #g_slot]` = 77 -> 78 (NOT forward stale `x0`!)
        let ok_g1 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok_g1.0, g_read, 78);
        b.br(trap);
        b.place(ok_g1);

        // F. Guard 2 (`can_skip_store == false` before direct-reg): `OP_CONST | FLAG_DEAD_D` writes `[sp, #g2]` = 123,
        //    immediately followed by direct-reg `OP_STORE` (`cb(4) | ca(1)`). Since `OP_STORE` is direct-reg and does
        //    not consume `x0`, `OP_CONST` MUST keep its `str x0, [sp, #g2]`!
        let g2 = b.konst_new(TY_I64, 555);
        b.op(OP_CONST, TY_I64, FLAG_DEAD_D, g2, 123, 0);
        b.op(OP_STORE, TY_I64, cb(4) | ca(1), p_buf, g2, 40); // direct-reg `str x12, [x19, #40]` (reads x12, NOT x0!)
        let g2_read = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, g2_read, g2, 0); // reads `[sp, #g2]` -> must be 123 (NOT 555!)
        let ok_g2 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok_g2.0, g2_read, 123);
        b.br(trap);
        b.place(ok_g2);

        // G. Guard 3 (narrow signed `OP_JMP_SLT` on `TY_I8` must NOT take direct-reg; `0xFF` = `-1i8 < 0`!).
        let neg_i8 = b.konst_new(TY_I8, 0xFF);
        let ok_i8s = b.new_block();
        b.op(OP_JMP_SLT, TY_I8, 1 | ca(1), ok_i8s.0, neg_i8, 0); // stays on stencil (`ldrsb w0, [sp, #neg_i8]` -> -1 < 0)
        b.br(trap);
        b.place(ok_i8s);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 2, 0, rc, 0);
        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[main_start].flags = 5;
        m.ops.as_mut_slice()[main_start].a += 16;
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "direct_reg_whole").expect("direct_reg_whole compiles");
    assert!(codesign_ok(&path), "direct_reg_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "direct_reg_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/direct_reg_strip"), format!("{c}/direct_reg_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "direct_reg_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "direct_reg_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "direct_reg_strip: ok={ok} out={out:?}");
}

/// Wave 26 Rule-0 test: direct 0w/1w/2w/4w ARM64 register-patched instruction synthesis for casts (`OP_ZEXT`,
/// `OP_SEXT`, `OP_TRUNC`), unary (`OP_NEG`, `OP_NOT`), bitmask immediates (`OP_ANDI`/`OP_ORI`), 2w `OP_ICMP_EQ..=SLE`
/// (`sub=0` & `sub=1`), and 4w checked-overflow `OP_ADDOVF_U`/`OP_SUBOVF_U`/`OP_ADDOVF_S`/`OP_SUBOVF_S` (`TY_I32` &
/// `TY_I64`, both overflow and non-overflow). Verifies exact `.text` word count, `op_prod_kind == 0`, `can_skip_store`
/// guard, execution (`"ok\n"`), `codesign`, and 100% GPU == CPU byte-identity (whole & stripped).
#[test]
fn direct_reg_casts_unary_icmp_ovf_execute_and_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let ca = |k: u16| k << FLAG_CA_SHIFT;
    let cb = |k: u16| k << FLAG_CB_SHIFT;
    let fd = |k: u16| k << FLAG_FD_SHIFT;

    // 1. Standalone module asserting exact `.text` word count (16 words = 64 bytes) across 0w/1w/2w/4w Wave 26 ops.
    {
        let mut ms = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 4 }).unwrap();
        let f = ms.declare_func();
        ms.entry_func = f.0;
        let start = ms.n_ops;
        let mut b = FuncBuilder::new(&mut ms, f, 0);
        let p0 = b.slot(TY_I8);
        let s2 = b.slot(TY_I64);
        let s3 = b.slot(TY_I64);
        let s1 = b.slot(TY_I8);
        let ovf = b.slot_bytes(16, 8);
        b.op(OP_PARAM, TY_I8, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0); // 1w
        b.op(OP_ZEXT, TY_I64, ca(1) | fd(2) | FLAG_REG_ONLY_D, s2, p0, 0); // 1w: uxtb w13, w12
        b.op(OP_SEXT, TY_I64, ca(1) | fd(3) | FLAG_REG_ONLY_D, s3, p0, 0); // 1w: sxtb x14, w12
        b.op(OP_TRUNC, TY_I16, 3 | ca(2) | fd(2) | FLAG_REG_ONLY_D, s2, s2, 0); // 1w: uxth w13, w13
        b.op(OP_TRUNC, TY_I64, 3 | ca(3) | fd(3) | FLAG_REG_ONLY_D, s3, s3, 0); // 0w!
        b.op(OP_NEG, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, s3, s3, 0); // 1w: neg x14, x14
        b.op(OP_NOT, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, s3, s3, 0); // 1w: mvn x14, x14
        b.op(OP_ANDI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, s3, s3, 0xFF); // 1w: and x14, x14, #0xff
        b.op(OP_ORI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, s3, s3, 0x8000); // 1w: orr x14, x14, #0x8000
        b.op(OP_ORI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, s3, s3, 0); // 0w!
        b.op(OP_ICMP_EQ, TY_I64, 1 | ca(3) | fd(1) | FLAG_REG_ONLY_D, s1, s3, 0); // 2w: cmp + cset
        b.op(OP_ADDOVF_U, TY_I64, ca(2) | cb(3), ovf, s2, s3); // 4w: adds + cset + str + strb
        b.op(OP_RETI, TY_I8, 1 | ca(1), 0, s1, 0); // 2w: mov w0, w12; ret
        b.finish();
        ms.ops.as_mut_slice()[start].flags = 4;
        ms.ops.as_mut_slice()[start].a = 0;

        let (_, c) = dirs();
        let tm = cpu.compile(&ms, &format!("{c}/direct_w26_size")).unwrap();
        assert_eq!(tm.text_bytes, 16 * 4, "Wave 26 direct-reg sequence should be exactly 16 words (64 bytes)");
        assert!(both(&ctx, &be, &cpu, &ms, "direct_w26_exact").is_some(), "direct_w26_exact compiles");
    }

    // 2. Full execution + GPU == CPU twin module exercising every Wave 26 direct-reg op, edge case, and guard.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 4, blocks: 128 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        let s8 = b.slot(TY_I8);
        let s16 = b.slot(TY_I16);
        let s32 = b.slot(TY_I32);
        let s64 = b.slot(TY_I64);
        let s64_b = b.slot(TY_I64);
        let s32_b = b.slot(TY_I32);
        let sb = b.slot(TY_I8);

        // A. Casts: `OP_ZEXT` (`I8->I16/I32/I64`, `I16->I32/I64`, `I32->I64`), `OP_SEXT` (`I8/I16->I32`, `I8/I16/I32->I64`),
        //    and `OP_TRUNC` (`I64->I8/I16/I32/I64` including 0w self-trunc).
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s64, 0x1234_FE80, 0xABCD_0000);
        b.op(OP_TRUNC, TY_I8, 3 | ca(1) | fd(2) | FLAG_REG_ONLY_D, s8, s64, 0); // w13 = 0x80 (-128i8)
        let ok1 = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1 | ca(2), ok1.0, s8, 0x80);
        b.br(trap);
        b.place(ok1);
        b.op(OP_ZEXT, TY_I64, ca(2) | fd(3) | FLAG_REG_ONLY_D, s64_b, s8, 0); // x14 = 128
        let ok2 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(3), ok2.0, s64_b, 128);
        b.br(trap);
        b.place(ok2);
        b.op(OP_SEXT, TY_I32, ca(2) | fd(3) | FLAG_REG_ONLY_D, s32, s8, 0); // w14 = -128i32
        b.op(OP_ADDI, TY_I32, ca(3) | fd(3) | FLAG_REG_ONLY_D, s32, s32, 128); // w14 = 0
        let ok3 = b.new_block();
        b.op(OP_JMP_EQ, TY_I32, 1 | ca(3), ok3.0, s32, 0);
        b.br(trap);
        b.place(ok3);
        b.op(OP_SEXT, TY_I64, ca(2) | fd(3) | FLAG_REG_ONLY_D, s64_b, s8, 0); // x14 = -128i64
        b.op(OP_ADDI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, s64_b, s64_b, 128); // x14 = 0
        let ok4 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(3), ok4.0, s64_b, 0);
        b.br(trap);
        b.place(ok4);
        b.op(OP_TRUNC, TY_I16, 3 | ca(1) | fd(2) | FLAG_REG_ONLY_D, s16, s64, 0); // w13 = 0xFE80 (-384i16)
        b.op(OP_ZEXT, TY_I32, 1 | ca(2) | fd(3) | FLAG_REG_ONLY_D, s32, s16, 0); // w14 = 0xFE80
        b.op(OP_SEXT, TY_I64, 1 | ca(2) | fd(4) | FLAG_REG_ONLY_D, s64_b, s16, 0); // x19 = -384i64
        b.op(OP_ADDI, TY_I64, ca(4) | fd(4) | FLAG_REG_ONLY_D, s64_b, s64_b, 384); // x19 = 0
        let ok5 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(4), ok5.0, s64_b, 0);
        b.br(trap);
        b.place(ok5);
        b.op(OP_TRUNC, TY_I32, 3 | ca(1) | fd(2) | FLAG_REG_ONLY_D, s32, s64, 0); // w13 = 0x1234_FE80
        b.op(OP_ZEXT, TY_I64, 2 | ca(2) | fd(3) | FLAG_REG_ONLY_D, s64_b, s32, 0); // x14 = 0x0000_0000_1234_FE80
        b.op(OP_LSHRI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, s64_b, s64_b, 32); // x14 = 0 (upper 32 bits zero!)
        let ok6 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(3), ok6.0, s64_b, 0);
        b.br(trap);
        b.place(ok6);
        b.op(OP_CONST, TY_I32, fd(2) | FLAG_REG_ONLY_D, s32, (-7i32) as u32, 0);
        b.op(OP_SEXT, TY_I64, 2 | ca(2) | fd(3) | FLAG_REG_ONLY_D, s64_b, s32, 0); // x14 = -7i64
        b.op(OP_TRUNC, TY_I64, 3 | ca(3) | fd(3) | FLAG_REG_ONLY_D, s64_b, s64_b, 0); // 0w self-trunc
        b.op(OP_ADDI, TY_I64, ca(3) | fd(3) | FLAG_REG_ONLY_D, s64_b, s64_b, 7);
        let ok7 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(3), ok7.0, s64_b, 0);
        b.br(trap);
        b.place(ok7);

        // B. Unary `OP_NEG` / `OP_NOT` + `OP_ANDI` / `OP_ORI` (32-bit & 64-bit, `#0`, low-run, single-bit, & `#5` fallback).
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s32, 42, 0);
        b.op(OP_NEG, TY_I32, ca(1) | fd(2) | FLAG_REG_ONLY_D, s32_b, s32, 0); // w13 = -42i32
        b.op(OP_NOT, TY_I32, ca(2) | fd(2) | FLAG_REG_ONLY_D, s32_b, s32_b, 0); // w13 = ~(-42) = 41
        b.op(OP_ORI, TY_I32, ca(2) | fd(2) | FLAG_REG_ONLY_D, s32_b, s32_b, 0x8000); // w13 = 0x8029
        b.op(OP_ANDI, TY_I32, ca(2) | fd(3) | FLAG_REG_ONLY_D, s32, s32_b, 0x8000); // w14 = 0x8000
        b.op(OP_LSHRI, TY_I32, ca(3) | fd(3) | FLAG_REG_ONLY_D, s32, s32, 15); // w14 = 1
        let ok8 = b.new_block();
        b.op(OP_JMP_EQ, TY_I32, 1 | ca(3), ok8.0, s32, 1);
        b.br(trap);
        b.place(ok8);
        b.op(OP_ANDI, TY_I32, ca(2) | fd(3) | FLAG_REG_ONLY_D, s32, s32_b, 0xFF); // w14 = 0x29 = 41
        b.op(OP_ORI, TY_I32, ca(3) | fd(3) | FLAG_REG_ONLY_D, s32, s32, 0); // 0w no-op
        b.op(OP_ANDI, TY_I32, ca(3) | fd(4) | FLAG_REG_ONLY_D, s32_b, s32, 5); // non-bitmask #5 -> stencil! 41 & 5 = 1
        let ok9 = b.new_block();
        b.op(OP_JMP_EQ, TY_I32, 1 | ca(4), ok9.0, s32_b, 1);
        b.br(trap);
        b.place(ok9);
        b.op(OP_ANDI, TY_I32, ca(3) | fd(3) | FLAG_REG_ONLY_D, s32, s32, 0); // mov w14, wzr -> 0
        let ok10 = b.new_block();
        b.op(OP_JMP_EQ, TY_I32, 1 | ca(3), ok10.0, s32, 0);
        b.br(trap);
        b.place(ok10);

        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s64, 100, 0);
        b.op(OP_NEG, TY_I64, ca(1) | fd(2) | FLAG_REG_ONLY_D, s64_b, s64, 0); // x13 = -100
        b.op(OP_NOT, TY_I64, ca(2) | fd(2) | FLAG_REG_ONLY_D, s64_b, s64_b, 0); // x13 = 99
        b.op(OP_ORI, TY_I64, ca(2) | fd(2) | FLAG_REG_ONLY_D, s64_b, s64_b, 0x8000); // 0x8063
        b.op(OP_ANDI, TY_I64, ca(2) | fd(2) | FLAG_REG_ONLY_D, s64_b, s64_b, 0x7F); // 99
        let ok11 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(2), ok11.0, s64_b, 99);
        b.br(trap);
        b.place(ok11);

        // C. 2-word direct-reg `OP_ICMP_EQ..=OP_ICMP_SLE` (`sub=0` reg-reg & `sub=1` `#imm12`, signed & unsigned, T & F).
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s64, (-5i64) as u32, ((-5i64) >> 32) as u32); // x12 = -5
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, s64_b, 3, 0); // x13 = 3
        let check_icmp = |b: &mut FuncBuilder<'_>, code: u8, ty: u8, flags: u16, a: u32, rhs: u32, want: u32| {
            b.op(code, ty, flags | fd(4) | FLAG_REG_ONLY_D, sb, a, rhs);
            let ok = b.new_block();
            b.op(OP_JMP_EQ, TY_I8, 1 | ca(4), ok.0, sb, want);
            b.br(trap);
            b.place(ok);
        };
        check_icmp(&mut b, OP_ICMP_EQ, TY_I64, ca(1) | cb(2), s64, s64_b, 0);
        check_icmp(&mut b, OP_ICMP_NE, TY_I64, ca(1) | cb(2), s64, s64_b, 1);
        check_icmp(&mut b, OP_ICMP_ULT, TY_I64, ca(1) | cb(2), s64, s64_b, 0);
        check_icmp(&mut b, OP_ICMP_ULE, TY_I64, ca(2) | cb(2), s64_b, s64_b, 1);
        check_icmp(&mut b, OP_ICMP_SLT, TY_I64, ca(1) | cb(2), s64, s64_b, 1);
        check_icmp(&mut b, OP_ICMP_SLE, TY_I64, ca(1) | cb(2), s64, s64_b, 1);
        check_icmp(&mut b, OP_ICMP_SLT, TY_I64, 1 | ca(1), s64, 0, 1);
        check_icmp(&mut b, OP_ICMP_EQ, TY_I64, 1 | ca(2), s64_b, 3, 1);
        check_icmp(&mut b, OP_ICMP_ULT, TY_I64, 1 | ca(2), s64_b, 4, 1);
        check_icmp(&mut b, OP_ICMP_ULE, TY_I64, 1 | ca(2), s64_b, 2, 0);
        check_icmp(&mut b, OP_ICMP_SLE, TY_I64, 1 | ca(2), s64_b, 3, 1);

        // D. 4-word direct-reg checked overflow `OP_ADDOVF_U`/`OP_SUBOVF_U`/`OP_ADDOVF_S`/`OP_SUBOVF_S` (`I32` & `I64`),
        //    both non-overflow (`flag == 0`) AND overflow (`flag == 1`).
        let ovf32 = b.slot_bytes(8, 4);
        let ovf64 = b.slot_bytes(16, 8);
        let p_ovf32 = b.slot(TY_PTR);
        let p_ovf64 = b.slot(TY_PTR);
        b.op(OP_FRAMEADDR, TY_PTR, fd(4) | FLAG_REG_ONLY_D, p_ovf32, ovf32, 0); // x19 = &ovf32
        b.op(OP_FRAMEADDR, TY_PTR, fd(5) | FLAG_REG_ONLY_D, p_ovf64, ovf64, 0); // x20 = &ovf64

        // D1. 32-bit `OP_ADDOVF_U`: `u32::MAX - 1 + 1 = u32::MAX (ovf=0)`, `u32::MAX + 1 = 0 (ovf=1)`.
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s32, u32::MAX - 1, 0);
        b.op(OP_CONST, TY_I32, fd(2) | FLAG_REG_ONLY_D, s32_b, 1, 0);
        b.op(OP_ADDOVF_U, TY_I32, ca(1) | cb(2), ovf32, s32, s32_b);
        b.op(OP_LOAD, TY_I32, ca(4) | fd(3) | FLAG_REG_ONLY_D, s32, p_ovf32, 0);
        b.op(OP_LOAD, TY_I8, ca(4) | fd(1) | FLAG_REG_ONLY_D, sb, p_ovf32, 4);
        let ok_au32_0 = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1 | ca(1), ok_au32_0.0, sb, 0);
        b.br(trap);
        b.place(ok_au32_0);
        // Now `w14 = u32::MAX`, `w13 = 1` -> `u32::MAX + 1` wraps to `0`, `ovf = 1`!
        b.op(OP_ADDOVF_U, TY_I32, ca(3) | cb(2), ovf32, s32, s32_b);
        b.op(OP_LOAD, TY_I32, ca(4) | fd(3) | FLAG_REG_ONLY_D, s32, p_ovf32, 0);
        b.op(OP_LOAD, TY_I8, ca(4) | fd(1) | FLAG_REG_ONLY_D, sb, p_ovf32, 4);
        let ok_au32_1a = b.new_block();
        b.op(OP_JMP_EQ, TY_I32, 1 | ca(3), ok_au32_1a.0, s32, 0);
        b.br(trap);
        b.place(ok_au32_1a);
        let ok_au32_1b = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1 | ca(1), ok_au32_1b.0, sb, 1);
        b.br(trap);
        b.place(ok_au32_1b);

        // D2. 32-bit `OP_SUBOVF_U`: `5 - 3 = 2 (ovf=0)`, `3 - 5 = -2u32 (ovf=1)`.
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s32, 5, 0);
        b.op(OP_CONST, TY_I32, fd(2) | FLAG_REG_ONLY_D, s32_b, 3, 0);
        b.op(OP_SUBOVF_U, TY_I32, ca(1) | cb(2), ovf32, s32, s32_b);
        b.op(OP_LOAD, TY_I32, ca(4) | fd(3) | FLAG_REG_ONLY_D, s32, p_ovf32, 0);
        b.op(OP_LOAD, TY_I8, ca(4) | fd(1) | FLAG_REG_ONLY_D, sb, p_ovf32, 4);
        let ok_su32_0 = b.new_block();
        b.op(OP_JMP_EQ, TY_I32, 1 | ca(3), ok_su32_0.0, s32, 2);
        b.br(trap);
        b.place(ok_su32_0);
        let ok_su32_0f = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1 | ca(1), ok_su32_0f.0, sb, 0);
        b.br(trap);
        b.place(ok_su32_0f);
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s32, 3, 0);
        b.op(OP_CONST, TY_I32, fd(2) | FLAG_REG_ONLY_D, s32_b, 5, 0);
        b.op(OP_SUBOVF_U, TY_I32, ca(1) | cb(2), ovf32, s32, s32_b);
        b.op(OP_LOAD, TY_I8, ca(4) | fd(1) | FLAG_REG_ONLY_D, sb, p_ovf32, 4);
        let ok_su32_1 = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1 | ca(1), ok_su32_1.0, sb, 1);
        b.br(trap);
        b.place(ok_su32_1);

        // D3. 64-bit `OP_ADDOVF_S` & `OP_SUBOVF_S`: `i64::MAX + 1 (ovf=1)`, `i64::MIN - 1 (ovf=1)`, `10 + (-3) = 7 (ovf=0)`.
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s64, i64::MAX as u32, (i64::MAX >> 32) as u32);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, s64_b, 1, 0);
        b.op(OP_ADDOVF_S, TY_I64, ca(1) | cb(2), ovf64, s64, s64_b);
        b.op(OP_LOAD, TY_I8, ca(5) | fd(3) | FLAG_REG_ONLY_D, sb, p_ovf64, 8);
        let ok_as64_1 = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1 | ca(3), ok_as64_1.0, sb, 1);
        b.br(trap);
        b.place(ok_as64_1);
        b.op(OP_LOAD, TY_I64, ca(5) | fd(1) | FLAG_REG_ONLY_D, s64, p_ovf64, 0); // x12 = i64::MIN
        b.op(OP_SUBOVF_S, TY_I64, ca(1) | cb(2), ovf64, s64, s64_b); // i64::MIN - 1 -> ovf=1
        b.op(OP_LOAD, TY_I8, ca(5) | fd(3) | FLAG_REG_ONLY_D, sb, p_ovf64, 8);
        let ok_ss64_1 = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1 | ca(3), ok_ss64_1.0, sb, 1);
        b.br(trap);
        b.place(ok_ss64_1);
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s64, 10, 0);
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, s64_b, (-3i64) as u32, ((-3i64) >> 32) as u32);
        b.op(OP_ADDOVF_S, TY_I64, ca(1) | cb(2), ovf64, s64, s64_b); // 7, ovf=0
        b.op(OP_LOAD, TY_I64, ca(5) | fd(3) | FLAG_REG_ONLY_D, s64, p_ovf64, 0);
        b.op(OP_LOAD, TY_I8, ca(5) | fd(1) | FLAG_REG_ONLY_D, sb, p_ovf64, 8);
        let ok_as64_0a = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(3), ok_as64_0a.0, s64, 7);
        b.br(trap);
        b.place(ok_as64_0a);
        let ok_as64_0b = b.new_block();
        b.op(OP_JMP_EQ, TY_I8, 1 | ca(1), ok_as64_0b.0, sb, 0);
        b.br(trap);
        b.place(ok_as64_0b);

        // E. Guard: `OP_CONST | FLAG_DEAD_D` immediately before direct-reg `OP_ADDOVF_U` MUST keep its store!
        let g_keep = b.konst_new(TY_I64, 999);
        b.op(OP_CONST, TY_I64, FLAG_DEAD_D, g_keep, 55, 0);
        b.op(OP_ADDOVF_U, TY_I64, ca(3) | cb(2), ovf64, g_keep, s64_b);
        let g_rd = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, g_rd, g_keep, 0);
        let ok_gk = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok_gk.0, g_rd, 55);
        b.br(trap);
        b.place(ok_gk);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 2, 0, rc, 0);
        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[main_start].flags = 5;
        m.ops.as_mut_slice()[main_start].a += 16;
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "direct_w26_whole").expect("direct_w26_whole compiles");
    assert!(codesign_ok(&path), "direct_w26_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "direct_w26_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/direct_w26_strip"), format!("{c}/direct_w26_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "direct_w26_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "direct_w26_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "direct_w26_strip: ok={ok} out={out:?}");
}

/// Wave 27 Rule-0 test: scalar-dest flag-setting `OP_ADDOVF_{U,S}` / `OP_SUBOVF_{U,S}` (`sub = 2` reg-reg, `sub = 3`
/// `#imm12` `0..4096`) + hardware-`NZCV` `OP_BR_OVF = 117` (`sub = 0` unsigned add, `sub = 1` unsigned sub, `sub = 2`
/// signed add/sub) across BOTH 1-word direct-reg (`adds/subs rd, ra, rb/#imm12`) and stencil (`str`/`mov` preserving
/// `NZCV`) modes. Verifies exact 7-word leaf size (3w for checked `+ #1` + `OP_BR_OVF`), all 8 overflow boundary cases
/// (`u32`/`i32`/`u64`/`i64` add/sub) both taken and not-taken, execution (`"ok\n"`), `codesign`, and GPU == CPU twin.
#[test]
fn br_ovf_scalar_adds_subs_execute_and_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    let ca = |k: u16| k << FLAG_CA_SHIFT;
    let cb = |k: u16| k << FLAG_CB_SHIFT;
    let fd = |k: u16| k << FLAG_FD_SHIFT;

    // 1. Standalone leaf asserting EXACT 7-word (28-byte) `.text`: `1w param + 1w adds #1 + 2w br_ovf + 2w reti + 1w trap`.
    {
        let mut ms = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 2, blocks: 4 }).unwrap();
        let f = ms.declare_func();
        ms.entry_func = f.0;
        let start = ms.n_ops;
        let mut b = FuncBuilder::new(&mut ms, f, 0);
        let p0 = b.slot(TY_I64);
        let ovf_blk = b.new_block();
        b.op(OP_PARAM, TY_I64, fd(1) | FLAG_REG_ONLY_D, p0, 0, 0); // 1w: mov x12, x0
        b.op(OP_ADDOVF_U, TY_I64, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, p0, p0, 1); // 1w: adds x12, x12, #1
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, ovf_blk.0); // 2w: b.lo .+8; b ovf_blk
        b.op(OP_RETI, TY_I64, 1 | ca(1), 0, p0, 0); // 2w: mov x0, x12; ret
        b.place(ovf_blk);
        b.trap(); // 1w: brk #1
        b.finish();
        ms.ops.as_mut_slice()[start].flags = 4;
        ms.ops.as_mut_slice()[start].a = 0;

        let (_, c) = dirs();
        let tm = cpu.compile(&ms, &format!("{c}/br_ovf_leaf_size")).unwrap();
        assert_eq!(tm.text_bytes, 7 * 4, "checked +1 frameless direct-reg leaf must be exactly 7 words (28 bytes)");
        assert!(both(&ctx, &be, &cpu, &ms, "br_ovf_leaf_exact").is_some(), "br_ovf_leaf_exact compiles");
    }

    // 2. Full end-to-end execution + GPU == CPU twin module exercising all 8 overflow boundaries + loop + stencil modes.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 4, blocks: 128 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let main_start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        let s32 = b.slot(TY_I32);
        let s32_b = b.slot(TY_I32);
        let s64 = b.slot(TY_I64);
        let s64_b = b.slot(TY_I64);
        let s_i = b.slot(TY_I64);
        let s_sum = b.slot(TY_I64);

        // A. Tight checked loop in callee-saved `x19` (`i`) & `x20` (`sum`): `sum = sum_{i=0..10} i = 45` using 1w
        //    direct-reg `OP_ADDOVF_U sub=2` (`adds x20, x20, x19`) & `sub=3` (`adds x19, x19, #1`) + `OP_BR_OVF sub=0`.
        let hdr = b.new_block();
        let done = b.new_block();
        b.op(OP_CONST, TY_I64, fd(4) | FLAG_REG_ONLY_D, s_i, 0, 0); // x19 = 0
        b.op(OP_CONST, TY_I64, fd(5) | FLAG_REG_ONLY_D, s_sum, 0, 0); // x20 = 0
        b.place(hdr);
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(4), done.0, s_i, 10);
        b.op(OP_ADDOVF_U, TY_I64, 2 | ca(5) | cb(4) | fd(5) | FLAG_REG_ONLY_D, s_sum, s_sum, s_i);
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, trap.0);
        b.op(OP_ADDOVF_U, TY_I64, 3 | ca(4) | fd(4) | FLAG_REG_ONLY_D, s_i, s_i, 1);
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, trap.0);
        b.br(hdr);
        b.place(done);
        let ok_loop = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1 | ca(5), ok_loop.0, s_sum, 45);
        b.br(trap);
        b.place(ok_loop);

        // B. Direct-reg `TY_I32` all 4 ops: NOT-overflowing boundary cases + OVERFLOWING taken branches!
        // B1. `OP_ADDOVF_U` (`sub=3`): `(u32::MAX - 1) + 1 = u32::MAX` (no ovf), then `+ 1` -> OVERFLOW taken!
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s32, u32::MAX - 1, 0);
        b.op(OP_ADDOVF_U, TY_I32, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, s32, s32, 1);
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, trap.0);
        let ok_au32 = b.new_block();
        b.op(OP_ADDOVF_U, TY_I32, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, s32, s32, 1);
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, ok_au32.0);
        b.br(trap);
        b.place(ok_au32);

        // B2. `OP_SUBOVF_U` (`sub=3` & `sub=2`): `1u32 - 1u32 = 0` (no borrow!), then `0u32 - 1u32` -> OVERFLOW taken!
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s32, 1, 0);
        b.op(OP_SUBOVF_U, TY_I32, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, s32, s32, 1);
        b.op(OP_BR_OVF, TY_I8, 1, 0, 0, trap.0);
        let ok_su32 = b.new_block();
        b.op(OP_CONST, TY_I32, fd(2) | FLAG_REG_ONLY_D, s32_b, 1, 0);
        b.op(OP_SUBOVF_U, TY_I32, 2 | ca(1) | cb(2) | fd(1) | FLAG_REG_ONLY_D, s32, s32, s32_b);
        b.op(OP_BR_OVF, TY_I8, 1, 0, 0, ok_su32.0);
        b.br(trap);
        b.place(ok_su32);

        // B3. `OP_ADDOVF_S` (`sub=3`): `(-1i32) + 1 = 0` (C=1 but V=0 -> NO signed ovf!), `i32::MAX + 1` -> OVERFLOW taken!
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s32, (-1i32) as u32, 0);
        b.op(OP_ADDOVF_S, TY_I32, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, s32, s32, 1);
        b.op(OP_BR_OVF, TY_I8, 2, 0, 0, trap.0);
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s32, i32::MAX as u32, 0);
        let ok_as32 = b.new_block();
        b.op(OP_ADDOVF_S, TY_I32, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, s32, s32, 1);
        b.op(OP_BR_OVF, TY_I8, 2, 0, 0, ok_as32.0);
        b.br(trap);
        b.place(ok_as32);

        // B4. `OP_SUBOVF_S` (`sub=3`): `0i32 - 1 = -1` (C=0 but V=0 -> NO signed ovf!), `i32::MIN - 1` -> OVERFLOW taken!
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s32, 0, 0);
        b.op(OP_SUBOVF_S, TY_I32, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, s32, s32, 1);
        b.op(OP_BR_OVF, TY_I8, 2, 0, 0, trap.0);
        b.op(OP_CONST, TY_I32, fd(1) | FLAG_REG_ONLY_D, s32, i32::MIN as u32, 0);
        let ok_ss32 = b.new_block();
        b.op(OP_SUBOVF_S, TY_I32, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, s32, s32, 1);
        b.op(OP_BR_OVF, TY_I8, 2, 0, 0, ok_ss32.0);
        b.br(trap);
        b.place(ok_ss32);

        // C. Direct-reg `TY_I64` all 4 overflow boundaries (`u64::MAX + 1`, `0u64 - 1`, `i64::MAX + 1`, `i64::MIN - 1`)!
        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s64, u32::MAX, u32::MAX);
        let ok_au64 = b.new_block();
        b.op(OP_ADDOVF_U, TY_I64, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, s64, s64, 1);
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, ok_au64.0);
        b.br(trap);
        b.place(ok_au64);

        // `s64` wrapped to `0`: `0u64 - 1u64` via `sub=2` reg-reg -> OVERFLOW taken!
        b.op(OP_CONST, TY_I64, fd(2) | FLAG_REG_ONLY_D, s64_b, 1, 0);
        let ok_su64 = b.new_block();
        b.op(OP_SUBOVF_U, TY_I64, 2 | ca(1) | cb(2) | fd(1) | FLAG_REG_ONLY_D, s64, s64, s64_b);
        b.op(OP_BR_OVF, TY_I8, 1, 0, 0, ok_su64.0);
        b.br(trap);
        b.place(ok_su64);

        b.op(OP_CONST, TY_I64, fd(1) | FLAG_REG_ONLY_D, s64, i64::MAX as u32, (i64::MAX >> 32) as u32);
        let ok_as64 = b.new_block();
        b.op(OP_ADDOVF_S, TY_I64, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, s64, s64, 1);
        b.op(OP_BR_OVF, TY_I8, 2, 0, 0, ok_as64.0);
        b.br(trap);
        b.place(ok_as64);

        // `s64` wrapped to `i64::MIN`: `i64::MIN - 1` -> OVERFLOW taken!
        let ok_ss64 = b.new_block();
        b.op(OP_SUBOVF_S, TY_I64, 3 | ca(1) | fd(1) | FLAG_REG_ONLY_D, s64, s64, 1);
        b.op(OP_BR_OVF, TY_I8, 2, 0, 0, ok_ss64.0);
        b.br(trap);
        b.place(ok_ss64);

        // D. Stencil `sub = 2` & `sub = 3` (stack slots + write-through `fd(1)` without `FLAG_REG_ONLY_D`):
        //    proves `str` and `mov` after `adds`/`subs` leave `NZCV` intact for `OP_BR_OVF`!
        let st_a = b.konst_new(TY_I64, u64::MAX - 5);
        let st_b = b.konst_new(TY_I64, 5);
        let st_d = b.slot(TY_I64);
        b.op(OP_ADDOVF_U, TY_I64, 2 | fd(1), st_d, st_a, st_b); // u64::MAX, no ovf, writes [sp, #st_d] + mov x12, x0
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, trap.0);
        let ok_st_ovf = b.new_block();
        b.op(OP_ADDOVF_U, TY_I64, 3, st_d, st_d, 1); // u64::MAX + 1 via stencil `sub=3` -> OVERFLOW taken!
        b.op(OP_BR_OVF, TY_I8, 0, 0, 0, ok_st_ovf.0);
        b.br(trap);
        b.place(ok_st_ovf);

        let st_neg = b.konst_new(TY_I64, (-5i64) as u64);
        let st_res = b.slot(TY_I64);
        b.op(OP_ADDOVF_S, TY_I64, 3, st_res, st_neg, 10); // -5 + 10 = 5 (no signed ovf)
        b.op(OP_BR_OVF, TY_I8, 2, 0, 0, trap.0);
        let ok_st_res = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok_st_res.0, st_res, 5);
        b.br(trap);
        b.place(ok_st_res);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 2, 0, rc, 0);
        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[main_start].flags = 5;
        m.ops.as_mut_slice()[main_start].a += 16;
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "br_ovf_whole").expect("br_ovf_whole compiles");
    assert!(codesign_ok(&path), "br_ovf_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "br_ovf_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/br_ovf_strip"), format!("{c}/br_ovf_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "br_ovf_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "br_ovf_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "br_ovf_strip: ok={ok} out={out:?}");
}

/// Wave 28 Rule-0 test: 12-GPR register cache (`x12..x15` via `k = 1..=3, 13` + `x19..x26` via `k = 4..=7, 9..=12`
/// using zero-size-cost high bits `FLAG_CA_HI`/`FLAG_CB_HI`/`FLAG_FD_HI` + `has_dead_d`), 3-pair & 4-pair `OP_PROLOGUE`
/// (`TY_PTR sub 3/4/5/6/7`), `OP_RET`/`OP_RETI` (`sub 4/5`), `1w` direct-reg `OP_PTRIDX`, and live `libunwind` stack
/// unwinding through 3-pair (`0x0400_0007`) and 4-pair (`0x0400_000F`) frames preserving ALL 8 callee-saved `x19..x26`.
#[test]
fn callee_saved_x19_x26_and_x15_ptridx_execute_and_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, LPAD_CATCH};
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    // 1. Standalone module asserting exact `.text` size of `TY_PTR sub=6` + `x15`/`x23`/`x26` + `1w` `OP_PTRIDX` + `RETI sub=5`.
    {
        let mut ms = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 2, blocks: 4 }).unwrap();
        let f = ms.declare_func();
        ms.entry_func = f.0;
        let start = ms.n_ops;
        let mut b = FuncBuilder::new(&mut ms, f, 0);
        let p0 = b.slot(TY_PTR);
        let p1 = b.slot(TY_I64);
        let out = b.slot(TY_PTR);
        b.op(OP_PARAM, TY_PTR, pack_fd(13) | FLAG_REG_ONLY_D, p0, 0, 0); // 1w: mov x15, x0
        b.op(OP_PARAM, TY_I64, 1 | pack_fd(9) | FLAG_REG_ONLY_D, p1, 0, 0); // 1w: mov x23, x1
        b.op(OP_PTRIDX, TY_I64, 3 | pack_ca(13) | pack_cb(9) | pack_fd(12) | FLAG_REG_ONLY_D, out, p0, p1); // 1w: add x26, x15, x23, lsl #3
        b.op(OP_RETI, TY_I64, 5 | pack_ca(12), 0, out, 0); // 8w: mov x0, x26 + 4 ldp + mov sp, x29 + ldp x29, x30 + ret
        b.finish();
        ms.ops.as_mut_slice()[start].ty = TY_PTR;
        ms.ops.as_mut_slice()[start].flags = 6; // 7w: push_frame + mov fp, sp + sub sp + 4 stp
        ms.ops.as_mut_slice()[start].a += 64;

        let (_, c) = dirs();
        let tm = cpu.compile(&ms, &format!("{c}/w28_ptridx_size")).unwrap();
        assert_eq!(tm.text_bytes, 18 * 4, "7w pro + 1w p0 + 1w p1 + 1w ptridx + 8w reti5 = 18 words (72 bytes)");
        assert!(both(&ctx, &be, &cpu, &ms, "w28_ptridx_exact").is_some(), "w28_ptridx_exact compiles");
    }

    // 2. Full end-to-end execution + live `libunwind` unwinding through 3-pair & 4-pair frames + GPU == CPU twin!
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 16, blocks: 64 }).unwrap();
    let write = m.import("_write");
    let u_raise = m.import("__Unwind_RaiseException");
    let u_get_ip = m.import("__Unwind_GetIP");
    let u_set_gr = m.import("__Unwind_SetGR");
    let u_set_ip = m.import("__Unwind_SetIP");
    let msg = m.add_rodata(b"ok\n", 1);

    let pers = m.declare_func();
    let f_clobber_4p = m.declare_func();
    let f_3p = m.declare_func();
    let f_big_1p = m.declare_func();
    let f_big_3p = m.declare_func();
    let f_big_4p = m.declare_func();
    let f_loop8 = m.declare_func();
    let f_mid4 = m.declare_func();
    let f_mid3 = m.declare_func();
    let f_catcher = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;
    m.set_personality(pers);

    // Minimal Itanium EH personality for `f_catcher`: returns `_URC_HANDLER_FOUND` (6) in search phase, and installs
    // `ip + 4` (right past the 1-word `b trap` after `bl f_mid3`) with `_URC_INSTALL_CONTEXT` (7) in cleanup phase.
    {
        let mut b = FuncBuilder::new(&mut m, pers, 0);
        let actions = b.param(TY_I32, 1);
        let exc = b.param(TY_PTR, 3);
        let uctx = b.param(TY_PTR, 4);
        let one = b.konst_new(TY_I32, 1);
        let is_search = b.bin_new(OP_AND, TY_I32, actions, one);
        let cleanup = b.new_block();
        b.jmp_z(is_search, cleanup);
        let found = b.konst_new(TY_I32, 6);
        b.ret_val(TY_I32, found);
        b.place(cleanup);
        let ip = b.call_ext(u_get_ip, &[(TY_PTR, uctx)], Some(TY_I64)).unwrap();
        let lp = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, lp, ip, 4);
        let reg0 = b.konst_new(TY_I32, 0);
        b.call_ext(u_set_gr, &[(TY_PTR, uctx), (TY_I32, reg0), (TY_PTR, exc)], None);
        b.call_ext(u_set_ip, &[(TY_PTR, uctx), (TY_I64, lp)], None);
        let install = b.konst_new(TY_I32, 7);
        b.ret_val(TY_I32, install);
        b.finish();
    }

    // `f_clobber_4p(v: i64) -> i64 = v + 1`: saves/restores ALL 4 pairs (`x19..x26`) and clobbers `x15` + `x19..x26`!
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_clobber_4p, 0);
        let pv = b.slot(TY_I64);
        let tmp = b.slot(TY_I64);
        let out = b.slot(TY_I64);
        b.op(OP_PARAM, TY_I64, pack_fd(13) | FLAG_REG_ONLY_D, pv, 0, 0); // x15 = v
        for (i, k) in [4u16, 5, 6, 7, 9, 10, 11, 12].into_iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, tmp, 0xDEAD_0000 + i as u32, 0);
        }
        b.op(OP_ADDI, TY_I64, pack_ca(13) | pack_fd(12) | FLAG_REG_ONLY_D, out, pv, 1);
        b.op(OP_RETI, TY_I64, 5 | pack_ca(12), 0, out, 0);
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 6;
        m.ops.as_mut_slice()[start].a += 64;
    }

    // `f_3p() -> i64`: uses 3 pairs (`x19..x24`, `TY_PTR sub 5` / `RETI sub 4`) across `call f_clobber_4p` -> sum `21`.
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_3p, 0);
        let s: Vec<u32> = (0..6).map(|_| b.slot(TY_I64)).collect();
        let ks = [4u16, 5, 6, 7, 9, 10];
        for (i, &k) in ks.iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, s[i], (i + 1) as u32, 0);
        }
        let arg0 = b.konst_new(TY_I64, 9);
        let r = b.call(f_clobber_4p, &[(TY_I64, arg0)], Some(TY_I64)).unwrap(); // returns 10
        let acc = b.slot(TY_I64);
        b.op(OP_ADD, TY_I64, pack_ca(4) | pack_cb(5) | pack_fd(4) | FLAG_REG_ONLY_D, s[0], s[0], s[1]);
        b.op(OP_ADD, TY_I64, pack_ca(4) | pack_cb(6) | pack_fd(4) | FLAG_REG_ONLY_D, s[0], s[0], s[2]);
        b.op(OP_ADD, TY_I64, pack_ca(4) | pack_cb(7) | pack_fd(4) | FLAG_REG_ONLY_D, s[0], s[0], s[3]);
        b.op(OP_ADD, TY_I64, pack_ca(4) | pack_cb(9) | pack_fd(4) | FLAG_REG_ONLY_D, s[0], s[0], s[4]);
        b.op(OP_ADD, TY_I64, pack_ca(4) | pack_cb(10) | pack_fd(4) | FLAG_REG_ONLY_D, s[0], s[0], s[5]);
        b.op(OP_ADD, TY_I64, pack_ca(4), acc, s[0], r); // 21 + 10 = 31
        b.op(OP_RETI, TY_I64, 4, 0, acc, 0);
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 5;
        m.ops.as_mut_slice()[start].a += 48;
    }

    // Big-frame (`>= 4 KiB`) 1-pair (`TY_PTR sub 3`), 3-pair (`TY_PTR sub 4`), and 4-pair (`TY_PTR sub 7`) checks.
    for (f, pro_sub, ret_sub, pad_b, k_hi) in [
        (f_big_1p, 3u16, 2u16, 16u32, 5u16),  // x20
        (f_big_3p, 4u16, 4u16, 48u32, 10u16), // x24
        (f_big_4p, 7u16, 5u16, 64u32, 12u16), // x26
    ] {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let s = b.slot(TY_I64);
        let _big = b.slot_bytes(4096, 16);
        b.op(OP_CONST, TY_I64, pack_fd(k_hi) | FLAG_REG_ONLY_D, s, 40, 0);
        let arg = b.konst_new(TY_I64, 1);
        let r = b.call(f_clobber_4p, &[(TY_I64, arg)], Some(TY_I64)).unwrap(); // 2
        let out = b.slot(TY_I64);
        b.op(OP_ADD, TY_I64, pack_ca(k_hi), out, s, r); // 40 + 2 = 42
        b.op(OP_RETI, TY_I64, ret_sub, 0, out, 0);
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = pro_sub;
        m.ops.as_mut_slice()[start].a += pad_b;
    }

    // `f_loop8(n: i64) -> i64`: pins ALL 8 callee-saved regs `x19..x26` (`k = 4..=7, 9..=12`) across loop iterations
    // AND `call f_clobber_4p`, plus uses `x15` (`k = 13`) + `1w` direct-reg `OP_PTRIDX` to read a stack array!
    // Array `arr = [10, 20, 30, 40]`, `n = 4`: each iter adds `arr[i] + c1(1) + c2(2) + c3(3) + c4(4) + c5(5) = arr[i] + 15`.
    // Total for `n = 4`: `(10+20+30+40) + 4 * 15 = 100 + 60 = 160`!
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_loop8, 0);
        let arr = b.slot_bytes(32, 8);
        let s_base = b.slot(TY_PTR); // k=4 (x19)
        let s_i = b.slot(TY_I64);    // k=5 (x20)
        let s_n = b.slot(TY_I64);    // k=6 (x21)
        let s_acc = b.slot(TY_I64);  // k=7 (x22)
        let s_c1 = b.slot(TY_I64);   // k=9 (x23)
        let s_c2 = b.slot(TY_I64);   // k=10 (x24)
        let s_c3 = b.slot(TY_I64);   // k=11 (x25)
        let s_c4 = b.slot(TY_I64);   // k=12 (x26)
        let s_elem_p = b.slot(TY_PTR); // k=13 (x15)
        let s_val = b.slot(TY_I64);  // k=1 (x12)
        let hdr = b.new_block();
        let done = b.new_block();

        b.op(OP_PARAM, TY_I64, pack_fd(6) | FLAG_REG_ONLY_D, s_n, 0, 0);
        b.op(OP_FRAMEADDR, TY_PTR, pack_fd(4) | FLAG_REG_ONLY_D, s_base, arr, 0);
        for (idx, val) in [10u32, 20, 30, 40].into_iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(1) | FLAG_REG_ONLY_D, s_val, val, 0);
            b.op(OP_STORE, TY_I64, pack_cb(4) | pack_ca(1), s_base, s_val, (idx * 8) as u32);
        }
        b.op(OP_CONST, TY_I64, pack_fd(5) | FLAG_REG_ONLY_D, s_i, 0, 0);
        b.op(OP_CONST, TY_I64, pack_fd(7) | FLAG_REG_ONLY_D, s_acc, 0, 0);
        b.op(OP_CONST, TY_I64, pack_fd(9) | FLAG_REG_ONLY_D, s_c1, 1, 0);
        b.op(OP_CONST, TY_I64, pack_fd(10) | FLAG_REG_ONLY_D, s_c2, 2, 0);
        b.op(OP_CONST, TY_I64, pack_fd(11) | FLAG_REG_ONLY_D, s_c3, 3, 0);
        b.op(OP_CONST, TY_I64, pack_fd(12) | FLAG_REG_ONLY_D, s_c4, 9, 0); // 1+2+3+9 = 15

        b.place(hdr);
        b.op(OP_JMP_ULE, TY_I64, pack_ca(6) | pack_cb(5), done.0, s_n, s_i);
        // 1w `OP_PTRIDX`: `x15 = x19 + (x20 << 3)` then 1w `OP_LOAD`: `x12 = *x15`!
        b.op(OP_PTRIDX, TY_I64, 3 | pack_ca(4) | pack_cb(5) | pack_fd(13) | FLAG_REG_ONLY_D, s_elem_p, s_base, s_i);
        b.op(OP_LOAD, TY_I64, pack_ca(13) | pack_fd(1) | FLAG_REG_ONLY_D, s_val, s_elem_p, 0);
        b.op(OP_ADD, TY_I64, pack_ca(7) | pack_cb(1) | pack_fd(7) | FLAG_REG_ONLY_D, s_acc, s_acc, s_val);
        b.op(OP_ADD, TY_I64, pack_ca(7) | pack_cb(9) | pack_fd(7) | FLAG_REG_ONLY_D, s_acc, s_acc, s_c1);
        b.op(OP_ADD, TY_I64, pack_ca(7) | pack_cb(10) | pack_fd(7) | FLAG_REG_ONLY_D, s_acc, s_acc, s_c2);
        b.op(OP_ADD, TY_I64, pack_ca(7) | pack_cb(11) | pack_fd(7) | FLAG_REG_ONLY_D, s_acc, s_acc, s_c3);
        b.op(OP_ADD, TY_I64, pack_ca(7) | pack_cb(12) | pack_fd(7) | FLAG_REG_ONLY_D, s_acc, s_acc, s_c4);
        // Call `f_clobber_4p(i)` -> returns `i + 1` while clobbering all of `x19..x26`!
        b.op(OP_ARG, TY_I64, pack_ca(5), 0, s_i, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_clobber_4p.0, 0);
        b.op(OP_RETVAL, TY_I64, pack_fd(5) | FLAG_REG_ONLY_D, s_i, 0, 0);
        b.br(hdr);

        b.place(done);
        b.op(OP_RETI, TY_I64, 5 | pack_ca(7), 0, s_acc, 0);
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 6;
        m.ops.as_mut_slice()[start].a += 64;
    }

    // Live `libunwind` stack-unwind chain: `f_catcher (4p + LSDA) -> f_mid3 (3p) -> f_mid4 (4p) -> _Unwind_RaiseException`.
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_mid4, 0);
        let p_exc = b.param(TY_PTR, 0);
        let tmp = b.slot(TY_I64);
        for (i, k) in [4u16, 5, 6, 7, 9, 10, 11, 12].into_iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, tmp, 0xAAAA_0000 + i as u32, 0);
        }
        b.call_ext(u_raise, &[(TY_PTR, p_exc)], None);
        b.op(OP_RET, TY_I8, 5, 0, 0, 0);
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 6;
        m.ops.as_mut_slice()[start].a += 64;
    }
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_mid3, 0);
        let p_exc = b.param(TY_PTR, 0);
        let tmp = b.slot(TY_I64);
        for (i, k) in [4u16, 5, 6, 7, 9, 10].into_iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, tmp, 0xBBBB_0000 + i as u32, 0);
        }
        b.call(f_mid4, &[(TY_PTR, p_exc)], None);
        b.op(OP_RET, TY_I8, 4, 0, 0, 0);
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 5;
        m.ops.as_mut_slice()[start].a += 48;
    }
    // `f_catcher() -> i64`: populates ALL 8 `x19..x26` with `[11, 22, 33, 44, 55, 66, 77, 88]` (sum = 396), invokes
    // `f_mid3(&exc)` with a catching landing pad, and sums all 8 registers AFTER `libunwind` restores them!
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_catcher, 0);
        let exc = b.slot_bytes(32, 8);
        let p_exc = b.slot(TY_PTR);
        b.frame_addr(p_exc, exc);
        let cls = b.konst_new(TY_I64, 0x5255_5354_0000_0001);
        let zero = b.konst_new(TY_I64, 0);
        b.store(TY_I64, p_exc, cls, 0);
        b.store(TY_I64, p_exc, zero, 8);
        b.store(TY_I64, p_exc, zero, 16);
        b.store(TY_I64, p_exc, zero, 24);
        let regs: Vec<u32> = (0..8).map(|_| b.slot(TY_I64)).collect();
        let ks = [4u16, 5, 6, 7, 9, 10, 11, 12];
        for (i, &k) in ks.iter().enumerate() {
            b.op(OP_CONST, TY_I64, pack_fd(k) | FLAG_REG_ONLY_D, regs[i], ((i + 1) * 11) as u32, 0);
        }
        let pad = b.new_block();
        let trap = b.new_block();
        b.op(OP_ARG, TY_PTR, 0, 0, p_exc, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_mid3.0, (pad.0 + 1) | LPAD_CATCH);
        b.br(trap); // 4 bytes: `_Unwind_GetIP(ctx) + 4` jumps directly to `pad`!
        b.place(pad);
        for i in 1..8 {
            b.op(
                OP_ADD,
                TY_I64,
                pack_ca(4) | pack_cb(ks[i]) | pack_fd(4) | FLAG_REG_ONLY_D,
                regs[0],
                regs[0],
                regs[i],
            );
        }
        b.op(OP_RETI, TY_I64, 5 | pack_ca(4), 0, regs[0], 0);
        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 6;
        m.ops.as_mut_slice()[start].a += 64;
    }

    // `main`: calls all test functions + checks `has_dead_d` guard on `pack_fd(9)` (bit 15 = 1, `fd_lo = 1`, write-through!).
    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        let r_3p = b.call(f_3p, &[], Some(TY_I64)).unwrap();
        let ok1 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok1.0, r_3p, 31);
        b.br(trap);
        b.place(ok1);

        for f in [f_big_1p, f_big_3p, f_big_4p] {
            let r = b.call(f, &[], Some(TY_I64)).unwrap();
            let ok = b.new_block();
            b.op(OP_JMP_EQ, TY_I64, 1, ok.0, r, 42);
            b.br(trap);
            b.place(ok);
        }

        let n4 = b.konst_new(TY_I64, 4);
        let r_l8 = b.call(f_loop8, &[(TY_I64, n4)], Some(TY_I64)).unwrap();
        let ok_l8 = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok_l8.0, r_l8, 160);
        b.br(trap);
        b.place(ok_l8);

        let r_uw = b.call(f_catcher, &[], Some(TY_I64)).unwrap();
        let ok_uw = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok_uw.0, r_uw, 396);
        b.br(trap);
        b.place(ok_uw);

        // `has_dead_d` guard: `pack_fd(9)` has bit 15 (`0x8000`) SET (`FLAG_FD_HI`), WITHOUT `FLAG_REG_ONLY_D`.
        // Following `OP_ADDI` reads `[sp, #wt]` (forwarding `x0`) and writes a DIFFERENT slot `wt2`, so `can_skip_store`
        // MUST see `has_dead_d == false` and KEEP `OP_CONST`'s store to `[sp, #wt]`!
        let wt = b.konst_new(TY_I64, 999);
        b.op(OP_CONST, TY_I64, pack_fd(9), wt, 77, 0); // bit 15 = FLAG_FD_HI (NOT FLAG_DEAD_D!)
        let wt2 = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, wt2, wt, 1); // forwards `x0`, writes `wt2 != wt`
        let _clobber_x0 = b.konst_new(TY_I64, 555);
        let wt_reload = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, 0, wt_reload, wt, 0); // reloads `[sp, #wt]` -> must be 77 (NOT 999!)
        let ok_wt = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok_wt.0, wt_reload, 77);
        b.br(trap);
        b.place(ok_wt);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 4, 0, rc, 0);
        b.place(trap);
        b.trap();
        b.finish();
        // `main` touches `k = 9` (`x23`) in the `has_dead_d` guard, so use 3-pair `TY_PTR sub 5` / `RETI sub 4`!
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 5;
        m.ops.as_mut_slice()[start].a += 48;
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "w28_x19_x26_whole").expect("w28_x19_x26_whole compiles");
    assert!(codesign_ok(&path), "w28_x19_x26_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "w28_x19_x26_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/w28_x19_x26_strip"), format!("{c}/w28_x19_x26_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "w28_x19_x26_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "w28_x19_x26_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "w28_x19_x26_strip: ok={ok} out={out:?}");
}

/// Wave 29 Rule-0 test: 2-word direct-register `OP_JMPZ` (`cbnz w{ra}, #8; b target`) and `OP_JMPNZ`
/// (`cbz w{ra}, #8; b target`) across low (`x12`, `x19`) and high 4-bit (`x15`, `x25`) register-cache tags,
/// taken & not-taken paths, exact `.text` word count, `can_skip_store` negative guard, and GPU == CPU identity.
#[test]
fn direct_reg_jmpz_jmpnz_execute_and_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    // 1. Standalone leaf module asserting exact 2-word emission for `OP_JMPZ` and `OP_JMPNZ` (`cbnz`/`cbz` + `b`).
    {
        let mut ms = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 2, blocks: 8 }).unwrap();
        let f = ms.declare_func();
        ms.entry_func = f.0;
        let start = ms.n_ops;
        let mut b = FuncBuilder::new(&mut ms, f, 0);
        let p = b.slot(TY_I8);
        let b_z = b.new_block();
        let b_nz = b.new_block();
        b.op(OP_PARAM, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, p, 0, 0); // 1w: uxtb w12, w0
        b.op(OP_JMPZ, TY_I8, pack_ca(1), 0, p, b_z.0); // 2w: cbnz w12, #8; b b_z
        b.op(OP_JMPNZ, TY_I8, pack_ca(1), 0, p, b_nz.0); // 2w: cbz w12, #8; b b_nz
        b.place(b_z);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0); // 1w: ret
        b.place(b_nz);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0); // 1w: ret
        b.finish();
        ms.ops.as_mut_slice()[start].flags = 4; // frameless 0w prologue

        let (_, c) = dirs();
        let tm = cpu.compile(&ms, &format!("{c}/w29_jmpz_size")).unwrap();
        assert_eq!(tm.text_bytes, 7 * 4, "0w pro + 1w param + 2w jmpz + 2w jmpnz + 2*1w ret = 7 words (28 bytes)");
        assert!(both(&ctx, &be, &cpu, &ms, "w29_jmpz_exact").is_some(), "w29_jmpz_exact compiles");
    }

    // 2. End-to-end execution covering taken & not-taken `OP_JMPZ`/`OP_JMPNZ` on low (`k=1,4`) and high (`k=11,13`) tags.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 32 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);

    let f_branch = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_branch, 0);
        let s1 = b.slot(TY_I8);
        let s4 = b.slot(TY_I8);
        let s11 = b.slot(TY_I8);
        let s13 = b.slot(TY_I8);
        let b_z1 = b.new_block();
        let b_nz1 = b.new_block();
        let ret_zero = b.new_block();
        let ret_nz = b.new_block();
        let trap = b.new_block();

        b.op(OP_PARAM, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, s1, 0, 0); // w12 = flag
        b.op(OP_COPY, TY_I8, pack_ca(1) | pack_fd(4) | FLAG_REG_ONLY_D, s4, s1, 0); // w19 = flag
        b.op(OP_COPY, TY_I8, pack_ca(1) | pack_fd(11) | FLAG_REG_ONLY_D, s11, s1, 0); // w25 = flag
        b.op(OP_COPY, TY_I8, pack_ca(1) | pack_fd(13) | FLAG_REG_ONLY_D, s13, s1, 0); // w15 = flag

        // Dispatch: `OP_JMPZ` on low `w12` (taken when 0, not-taken when nz), then `OP_JMPNZ` on high `w15`.
        b.op(OP_JMPZ, TY_I8, pack_ca(1), 0, s1, b_z1.0);
        b.op(OP_JMPNZ, TY_I8, pack_ca(13), 0, s13, b_nz1.0);
        b.br(trap);

        b.place(b_z1);
        b.op(OP_JMPNZ, TY_I8, pack_ca(4), 0, s4, trap.0); // not-taken on low callee-saved `w19`
        b.op(OP_JMPNZ, TY_I8, pack_ca(13), 0, s13, trap.0); // not-taken on high `w15`
        b.op(OP_JMPZ, TY_I8, pack_ca(11), 0, s11, ret_zero.0); // taken on high callee-saved `w25`
        b.br(trap);

        b.place(b_nz1);
        b.op(OP_JMPZ, TY_I8, pack_ca(4), 0, s4, trap.0); // not-taken on low callee-saved `w19`
        b.op(OP_JMPZ, TY_I8, pack_ca(13), 0, s13, trap.0); // not-taken on high `w15`
        b.op(OP_JMPNZ, TY_I8, pack_ca(11), 0, s11, ret_nz.0); // taken on high callee-saved `w25`
        b.br(trap);

        b.place(ret_zero);
        let v_z = b.konst_new(TY_I64, 111);
        b.op(OP_RETI, TY_I64, 5, 0, v_z, 0);

        b.place(ret_nz);
        let v_nz = b.konst_new(TY_I64, 222);
        b.op(OP_RETI, TY_I64, 5, 0, v_nz, 0);

        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 6; // 4-pair frame (`x19..x26`) for `w19`/`w25`
        m.ops.as_mut_slice()[start].a += 64;
    }

    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        for (arg, expect) in [(0u64, 111u32), (1, 222), (0x80, 222)] {
            let a = b.konst_new(TY_I8, arg);
            let r = b.call(f_branch, &[(TY_I8, a)], Some(TY_I64)).unwrap();
            let ok = b.new_block();
            b.op(OP_JMP_EQ, TY_I64, 1, ok.0, r, expect);
            b.br(trap);
            b.place(ok);
        }

        // Negative `can_skip_store` guard: `OP_CONST` with `FLAG_DEAD_D` followed immediately by a direct-reg
        // `OP_JMPZ` MUST keep its store to `[sp, #guard]` because `direct_reg_words(next) == 2 != NO_DIRECT`.
        let guard = b.konst_new(TY_I8, 99);
        let zreg = b.slot(TY_I8);
        b.op(OP_CONST, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, zreg, 0, 0);
        let after_g = b.new_block();
        b.op(OP_CONST, TY_I8, FLAG_DEAD_D, guard, 0, 0);
        b.op(OP_JMPZ, TY_I8, pack_ca(1), 0, guard, after_g.0);
        b.br(trap);
        b.place(after_g);
        let _clobber_w0 = b.konst_new(TY_I8, 55);
        let reloaded = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, 0, reloaded, guard, 0);
        let ok_g = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok_g.0, reloaded, 0);
        b.br(trap);
        b.place(ok_g);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.place(trap);
        b.trap();
        b.finish();
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "w29_jmpz_whole").expect("w29_jmpz_whole compiles");
    assert!(codesign_ok(&path), "w29_jmpz_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "w29_jmpz_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/w29_jmpz_strip"), format!("{c}/w29_jmpz_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "w29_jmpz_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "w29_jmpz_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "w29_jmpz_strip: ok={ok} out={out:?}");
}

/// Wave 30 Rule-0 test: 1-word direct-register `OP_STORE_IDX` (`str{b,h,,} w/x{ra}, [x{rb}, x{ri}{, lsl #s}]`,
/// with `CA` = value `op.a`, `CB` = base ptr `op.d`, `FD` = index `op.b`) across `TY_I8`, `TY_I16`, `TY_I32`,
/// `TY_I64`, `TY_PTR` (scaled & unscaled, low & high 4-bit register tags), PLUS stencil-fallback `rep_w2`
/// (`mov x16, x{ri}`) with poisoned stack index slots proving `[sp, #b]` is never read when `FD != 0`, and 100%
/// GPU == CPU byte-identity (whole & stripped).
#[test]
fn direct_reg_store_idx_and_cached_index_fallback_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    // 1. Standalone leaf module asserting exact 1-word emission for all 9 direct-reg `OP_STORE_IDX` shapes.
    {
        let mut ms = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 2, blocks: 4 }).unwrap();
        let f = ms.declare_func();
        ms.entry_func = f.0;
        let start = ms.n_ops;
        let mut b = FuncBuilder::new(&mut ms, f, 0);
        let p_base = b.slot(TY_PTR);
        let p_idx = b.slot(TY_I64);
        let p_val = b.slot(TY_I64);
        b.op(OP_PARAM, TY_PTR, pack_fd(1) | FLAG_REG_ONLY_D, p_base, 0, 0); // 1w: mov x12, x0
        b.op(OP_PARAM, TY_I64, 1 | pack_fd(2) | FLAG_REG_ONLY_D, p_idx, 0, 0); // 1w: mov x13, x1
        b.op(OP_PARAM, TY_I64, 2 | pack_fd(13) | FLAG_REG_ONLY_D, p_val, 0, 0); // 1w: mov x15, x2
        let regs = pack_ca(13) | pack_cb(1) | pack_fd(2);
        for (ty, sub) in [
            (TY_I8, 0u16),
            (TY_I16, 0),
            (TY_I16, 1),
            (TY_I32, 0),
            (TY_I32, 2),
            (TY_I64, 0),
            (TY_I64, 3),
            (TY_PTR, 0),
            (TY_PTR, 3),
        ] {
            b.op(OP_STORE_IDX, ty, sub | regs, p_base, p_val, p_idx); // 1w each
        }
        b.op(OP_RET, TY_I8, 1, 0, 0, 0); // 1w: ret
        b.finish();
        ms.ops.as_mut_slice()[start].flags = 4; // frameless 0w prologue

        let (_, c) = dirs();
        let tm = cpu.compile(&ms, &format!("{c}/w30_store_idx_size")).unwrap();
        assert_eq!(tm.text_bytes, 13 * 4, "0w pro + 3w params + 9*1w direct OP_STORE_IDX + 1w ret = 13 words");
        assert!(both(&ctx, &be, &cpu, &ms, "w30_store_idx_exact").is_some(), "w30_store_idx_exact compiles");
    }

    // 2. End-to-end execution: direct-reg `1w` `OP_STORE_IDX` + poisoned-stack `rep_w2` fallback + GPU == CPU twin.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 32 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);

    let f_test = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_test, 0);
        let trap = b.new_block();
        let buf = b.slot_bytes(64, 8);
        let base_s = b.slot(TY_PTR);
        b.frame_addr(base_s, buf);
        // Zero all 64 bytes of `buf` via 8 stores.
        let z64 = b.konst_new(TY_I64, 0);
        for off in (0..64u32).step_by(8) {
            b.store(TY_I64, base_s, z64, off);
        }

        // Cache `base` in both low `k=1` (`x12`) and high 4-bit callee-saved `k=11` (`x25`).
        let base_1 = b.slot(TY_PTR);
        let base_11 = b.slot(TY_PTR);
        b.op(OP_COPY, TY_PTR, pack_fd(1) | FLAG_REG_ONLY_D, base_1, base_s, 0);
        b.op(OP_COPY, TY_PTR, pack_fd(11) | FLAG_REG_ONLY_D, base_11, base_s, 0);

        let v_reg = b.slot(TY_I64);
        let i_reg = b.slot(TY_I64);

        // A1. `TY_I8`, `sub=0`, `ca=13(x15)`, `cb=11(x25)`, `fd=2(x13)` -> `buf[3] = 0x5A`
        b.op(OP_CONST, TY_I8, pack_fd(13) | FLAG_REG_ONLY_D, v_reg, 0x5A, 0);
        b.op(OP_CONST, TY_I64, pack_fd(2) | FLAG_REG_ONLY_D, i_reg, 3, 0);
        b.op(OP_STORE_IDX, TY_I8, pack_ca(13) | pack_cb(11) | pack_fd(2), base_11, v_reg, i_reg);

        // A2. `TY_I16`, `sub=0` (unscaled byte 4), `ca=4(x19)`, `cb=1(x12)`, `fd=12(x26)` -> `0x1234`
        b.op(OP_CONST, TY_I16, pack_fd(4) | FLAG_REG_ONLY_D, v_reg, 0x1234, 0);
        b.op(OP_CONST, TY_I64, pack_fd(12) | FLAG_REG_ONLY_D, i_reg, 4, 0);
        b.op(OP_STORE_IDX, TY_I16, pack_ca(4) | pack_cb(1) | pack_fd(12), base_1, v_reg, i_reg);

        // A3. `TY_I16`, `sub=1` (scaled idx 3 -> byte 6), `ca=13(x15)`, `cb=11(x25)`, `fd=4(x19)` -> `0x5678`
        b.op(OP_CONST, TY_I16, pack_fd(13) | FLAG_REG_ONLY_D, v_reg, 0x5678, 0);
        b.op(OP_CONST, TY_I64, pack_fd(4) | FLAG_REG_ONLY_D, i_reg, 3, 0);
        b.op(OP_STORE_IDX, TY_I16, 1 | pack_ca(13) | pack_cb(11) | pack_fd(4), base_11, v_reg, i_reg);

        // A4. `TY_I32`, `sub=0` (unscaled byte 8), `ca=2(x13)`, `cb=11(x25)`, `fd=13(x15)` -> `0x1122_3344`
        b.op(OP_CONST, TY_I32, pack_fd(2) | FLAG_REG_ONLY_D, v_reg, 0x1122_3344, 0);
        b.op(OP_CONST, TY_I64, pack_fd(13) | FLAG_REG_ONLY_D, i_reg, 8, 0);
        b.op(OP_STORE_IDX, TY_I32, pack_ca(2) | pack_cb(11) | pack_fd(13), base_11, v_reg, i_reg);

        // A5. `TY_I32`, `sub=2` (scaled idx 3 -> byte 12), `ca=12(x26)`, `cb=1(x12)`, `fd=3(x14)` -> `0x5566_7788`
        b.op(OP_CONST, TY_I32, pack_fd(12) | FLAG_REG_ONLY_D, v_reg, 0x5566_7788, 0);
        b.op(OP_CONST, TY_I64, pack_fd(3) | FLAG_REG_ONLY_D, i_reg, 3, 0);
        b.op(OP_STORE_IDX, TY_I32, 2 | pack_ca(12) | pack_cb(1) | pack_fd(3), base_1, v_reg, i_reg);

        // A6. `TY_I64`, `sub=0` (unscaled byte 16), `ca=4(x19)`, `cb=11(x25)`, `fd=13(x15)` -> `0x1122_3344_5566_7788`
        b.op(OP_CONST, TY_I64, pack_fd(4) | FLAG_REG_ONLY_D, v_reg, 0x5566_7788, 0x1122_3344);
        b.op(OP_CONST, TY_I64, pack_fd(13) | FLAG_REG_ONLY_D, i_reg, 16, 0);
        b.op(OP_STORE_IDX, TY_I64, pack_ca(4) | pack_cb(11) | pack_fd(13), base_11, v_reg, i_reg);

        // A7. `TY_I64`, `sub=3` (scaled idx 3 -> byte 24), `ca=13(x15)`, `cb=1(x12)`, `fd=12(x26)` -> `0x0102_0304_0506_0708`
        b.op(OP_CONST, TY_I64, pack_fd(13) | FLAG_REG_ONLY_D, v_reg, 0x0506_0708, 0x0102_0304);
        b.op(OP_CONST, TY_I64, pack_fd(12) | FLAG_REG_ONLY_D, i_reg, 3, 0);
        b.op(OP_STORE_IDX, TY_I64, 3 | pack_ca(13) | pack_cb(1) | pack_fd(12), base_1, v_reg, i_reg);

        // A8. `TY_PTR`, `sub=3` (scaled idx 4 -> byte 32) and `sub=0` (unscaled byte 40) -> store `base`
        b.op(OP_CONST, TY_I64, pack_fd(4) | FLAG_REG_ONLY_D, i_reg, 4, 0);
        b.op(OP_STORE_IDX, TY_PTR, 3 | pack_ca(11) | pack_cb(1) | pack_fd(4), base_1, base_11, i_reg);
        b.op(OP_CONST, TY_I64, pack_fd(2) | FLAG_REG_ONLY_D, i_reg, 40, 0);
        b.op(OP_STORE_IDX, TY_PTR, pack_ca(1) | pack_cb(11) | pack_fd(2), base_11, base_1, i_reg);

        // B. Stencil-fallback `rep_w2` (`mov x16, x{ri}`) tests with POISONED `[sp, #poison_idx] = 0x7FFF_0000`!
        //    If `ldr x16, [sp, #poison_idx]` were NOT replaced by `mov x16, x{ri}`, storing to `[base + 0x7FFF_0000*s]`
        //    would immediately SIGSEGV.
        let poison_idx = b.konst_new(TY_I64, 0x7FFF_0000);

        // B1. ONLY `FD` (`k=12 -> x26`) cached (`CA=0`, `CB=0`, `TY_I32 sub=2`, idx 12 -> byte 48): `0xABCD_1234`
        let v_b1 = b.konst_new(TY_I32, 0xABCD_1234);
        b.op(OP_CONST, TY_I64, pack_fd(12) | FLAG_REG_ONLY_D, poison_idx, 12, 0);
        b.op(OP_STORE_IDX, TY_I32, 2 | pack_fd(12), base_s, v_b1, poison_idx);

        // B2. `fwd_x9` (`OP_COPY` producing `base_tmp` immediately before `OP_STORE_IDX`) + `FD` (`k=13 -> x15`) cached
        //     (`CA=0`, `CB=0`, `TY_I32 sub=2`, idx 13 -> byte 52): `0xDEAD_BEEF`
        let v_b2 = b.konst_new(TY_I32, 0xDEAD_BEEF);
        b.op(OP_CONST, TY_I64, pack_fd(13) | FLAG_REG_ONLY_D, poison_idx, 13, 0);
        let base_fwd = b.slot(TY_PTR);
        b.op(OP_COPY, TY_PTR, 0, base_fwd, base_s, 0);
        b.op(OP_STORE_IDX, TY_I32, 2 | pack_fd(13), base_fwd, v_b2, poison_idx);

        // B3. 5-word mismatched-scale stencil (`TY_I8 sub=3` -> `lsl #3`, idx 7 -> byte 56) with `CA` + `CB` + `FD` ALL
        //     cached (`direct_reg_words == NO_DIRECT`, all three `rep_w0`/`rep_w1`/`rep_w2` fire + `fill_d_mov == 0`!):
        b.op(OP_CONST, TY_I8, pack_fd(2) | FLAG_REG_ONLY_D, v_reg, 0x77, 0);
        b.op(OP_CONST, TY_I64, pack_fd(3) | FLAG_REG_ONLY_D, poison_idx, 7, 0);
        b.op(OP_STORE_IDX, TY_I8, 3 | pack_ca(2) | pack_cb(11) | pack_fd(3), base_11, v_reg, poison_idx);

        // B4. `CB` + `FD` cached (`CA=0`, `TY_I16 sub=1`, idx 29 -> byte 58): `0xBEEF`
        let v_b4 = b.konst_new(TY_I16, 0xBEEF);
        b.op(OP_CONST, TY_I64, pack_fd(4) | FLAG_REG_ONLY_D, poison_idx, 29, 0);
        b.op(OP_STORE_IDX, TY_I16, 1 | pack_cb(11) | pack_fd(4), base_11, v_b4, poison_idx);

        // B5. `TY_F32 sub=2` (`CA=0`, `CB=0`, `FD=12 -> x26`, idx 15 -> byte 60): `0x3F80_0000` (`1.0f32`)
        let v_b5 = b.konst_new(TY_F32, 0x3F80_0000);
        b.op(OP_CONST, TY_I64, pack_fd(12) | FLAG_REG_ONLY_D, poison_idx, 15, 0);
        b.op(OP_STORE_IDX, TY_F32, 2 | pack_fd(12), base_s, v_b5, poison_idx);

        // Verify every written value in `buf[0..64]`.
        let check_u64 = |b: &mut FuncBuilder, base_s: u32, off: u32, expect: u64| {
            let got = b.slot(TY_I64);
            b.load(TY_I64, got, base_s, off);
            let exp = b.konst_new(TY_I64, expect);
            let ok = b.new_block();
            b.op(OP_JMP_EQ, TY_I64, 0, ok.0, got, exp);
            b.br(trap);
            b.place(ok);
        };
        let check_u32 = |b: &mut FuncBuilder, base_s: u32, off: u32, expect: u32| {
            let got = b.slot(TY_I32);
            b.load(TY_I32, got, base_s, off);
            let exp = b.konst_new(TY_I32, expect as u64);
            let ok = b.new_block();
            b.op(OP_JMP_EQ, TY_I32, 0, ok.0, got, exp);
            b.br(trap);
            b.place(ok);
        };
        // Byte 0..8: [0, 0, 0, 0x5A, 0x34, 0x12, 0x78, 0x56] = 0x5678_1234_5A00_0000
        check_u64(&mut b, base_s, 0, 0x5678_1234_5A00_0000);
        check_u32(&mut b, base_s, 8, 0x1122_3344);
        check_u32(&mut b, base_s, 12, 0x5566_7788);
        check_u64(&mut b, base_s, 16, 0x1122_3344_5566_7788);
        check_u64(&mut b, base_s, 24, 0x0102_0304_0506_0708);
        for off in [32u32, 40] {
            let got = b.slot(TY_PTR);
            b.load(TY_PTR, got, base_s, off);
            let ok = b.new_block();
            b.op(OP_JMP_EQ, TY_I64, 0, ok.0, got, base_s);
            b.br(trap);
            b.place(ok);
        }
        check_u32(&mut b, base_s, 48, 0xABCD_1234);
        check_u32(&mut b, base_s, 52, 0xDEAD_BEEF);
        // Byte 56..64: [0x77, 0x00, 0xEF, 0xBE, 0x00, 0x00, 0x80, 0x3F] = 0x3F80_0000_BEEF_0077
        check_u64(&mut b, base_s, 56, 0x3F80_0000_BEEF_0077);

        let ok_ret = b.konst_new(TY_I64, 0);
        b.op(OP_RETI, TY_I64, 5, 0, ok_ret, 0);
        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 6; // 4-pair frame (`x19..x26`) for `x19`/`x25`/`x26`
        m.ops.as_mut_slice()[start].a += 64;
    }

    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let r = b.call(f_test, &[], Some(TY_I64)).unwrap();
        let ok = b.new_block();
        b.op(OP_JMP_EQ, TY_I64, 1, ok.0, r, 0);
        b.br(trap);
        b.place(ok);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.place(trap);
        b.trap();
        b.finish();
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "w30_store_idx_whole").expect("w30_store_idx_whole compiles");
    assert!(codesign_ok(&path), "w30_store_idx_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "w30_store_idx_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/w30_store_idx_strip"), format!("{c}/w30_store_idx_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "w30_store_idx_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "w30_store_idx_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "w30_store_idx_strip: ok={ok} out={out:?}");
}

/// Wave 31 Rule-0 test: `(OP_RETVAL, TY_I64, sub = 1)` high return word `x1`, 1-word register-only `OP_RETVAL`
/// (`sub = 0` for `TY_I8..=TY_I64|TY_PTR` with `uxtb`/`uxth`/`mov`, `sub = 1` for `TY_I64` `mov x{rd}, x1`),
/// `op_prod_kind == 0` guard on `sub = 1`, and split `TY_I128` 8-byte `param`/`params`/`args`/`result_slot`
/// roundtrips (`u128` arithmetic + stack-passed `u128` + `&[u8]` fat-pointer slice), 100% GPU == CPU identical.
#[test]
fn retval_sub01_and_i128_pair_abi_match_cpu_twin() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    // 1. Standalone module asserting exact 1-word `FLAG_REG_ONLY_D` emission for `OP_RETVAL` `sub = 0` & `sub = 1`.
    {
        let mut ms = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 4, blocks: 4 }).unwrap();
        let f_noop = ms.declare_func();
        let f_caller = ms.declare_func();
        ms.entry_func = f_caller.0;
        {
            let start = ms.n_ops;
            let mut b = FuncBuilder::new(&mut ms, f_noop, 0);
            b.op(OP_RET, TY_I8, 1, 0, 0, 0); // 1w
            b.finish();
            ms.ops.as_mut_slice()[start].flags = 4; // 0w
        }
        {
            let start = ms.n_ops;
            let mut b = FuncBuilder::new(&mut ms, f_caller, 0);
            let s = b.slot(TY_I64);
            b.op(OP_CALL, TY_I64, 0, 0, f_noop.0, 0); // 1w
            b.op(OP_RETVAL, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, s, 0, 0); // 1w: uxtb w12, w0
            b.op(OP_RETVAL, TY_I16, pack_fd(2) | FLAG_REG_ONLY_D, s, 0, 0); // 1w: uxth w13, w0
            b.op(OP_RETVAL, TY_I32, pack_fd(13) | FLAG_REG_ONLY_D, s, 0, 0); // 1w: mov w15, w0
            b.op(OP_RETVAL, TY_I64, pack_fd(1) | FLAG_REG_ONLY_D, s, 0, 0); // 1w: mov x12, x0
            b.op(OP_RETVAL, TY_PTR, pack_fd(2) | FLAG_REG_ONLY_D, s, 0, 0); // 1w: mov x13, x0
            b.op(OP_RETVAL, TY_I64, 1 | pack_fd(13) | FLAG_REG_ONLY_D, s, 0, 0); // 1w: mov x15, x1
            b.op(OP_RET, TY_I8, 1, 0, 0, 0); // 1w
            b.finish();
            ms.ops.as_mut_slice()[start].flags = 4; // 0w
        }
        let (_, c) = dirs();
        let tm = cpu.compile(&ms, &format!("{c}/w31_retval_size")).unwrap();
        assert_eq!(tm.text_bytes, 9 * 4, "1w noop + (1w call + 6*1w reg-only OP_RETVAL + 1w ret) = 9 words");
        assert!(both(&ctx, &be, &cpu, &ms, "w31_retval_exact").is_some(), "w31_retval_exact compiles");
    }

    // 2. End-to-end execution: `u128` reg + stack ABI, `&[u8]` fat-pointer slice, direct-reg `OP_RETVAL` `sub=0/1`,
    //    and `op_prod_kind == 0` guard on `OP_RETVAL sub = 1`.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 16, blocks: 32 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let data_bytes = m.add_rodata(&[10u8, 20, 30, 40, 50], 1); // sum = 150

    let f_add128 = m.declare_func();
    let f_stk128 = m.declare_func();
    let f_make_slice = m.declare_func();
    let f_sum_slice = m.declare_func();
    let f_dirty = m.declare_func();
    let main = m.declare_func();
    m.entry_func = main.0;

    // `f_add128(a: u128, b: u128) -> u128 = a + b` (tests split `params(&[TY_I128, TY_I128])` + `TY_I128` add carry).
    {
        let mut b = FuncBuilder::new(&mut m, f_add128, 0);
        let ps = b.params(&[TY_I128, TY_I128]);
        let sum = b.bin_new(OP_ADD, TY_I128, ps[0], ps[1]);
        b.ret_val(TY_I128, sum);
        b.finish();
    }

    // `f_stk128(p0..p6: i64, s: u128) -> u128`: `s` spills to `Place::Stack(0)` (split `OP_ARGSTK`/`OP_PARAMSTK`).
    {
        let mut b = FuncBuilder::new(&mut m, f_stk128, 0);
        let ps = b.params(&[TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I64, TY_I128]);
        b.ret_val(TY_I128, ps[7]);
        b.finish();
    }

    // `f_make_slice(base: ptr, len: i64) -> (ptr, len)` (packed in `TY_I128` return `x0:x1`).
    {
        let mut b = FuncBuilder::new(&mut m, f_make_slice, 0);
        let ps = b.params(&[TY_PTR, TY_I64]);
        let pair = b.slot(TY_I128);
        b.copy(TY_PTR, pair, ps[0]);
        b.copy(TY_I64, pair + 8, ps[1]);
        b.ret_val(TY_I128, pair);
        b.finish();
    }

    // `f_sum_slice(slice: (ptr, len)) -> i64`: receives via `b.param(TY_I128, 0)` (split `OP_PARAM`), sums `buf[0..len]`.
    {
        let mut b = FuncBuilder::new(&mut m, f_sum_slice, 0);
        let sl = b.param(TY_I128, 0);
        let ptr = sl;
        let len = sl + 8;
        let acc = b.konst_new(TY_I64, 0);
        let idx = b.konst_new(TY_I64, 0);
        let hdr = b.new_block();
        let body = b.new_block();
        let done = b.new_block();
        b.br(hdr);
        b.place(hdr);
        b.op(OP_JMP_ULT, TY_I64, 0, body.0, idx, len);
        b.br(done);
        b.place(body);
        let byte = b.slot(TY_I8);
        b.op(OP_LOAD_IDX, TY_I8, 0, byte, ptr, idx);
        let ext = b.slot(TY_I64);
        b.op(OP_ZEXT, TY_I64, 0, ext, byte, 0);
        b.bin(OP_ADD, TY_I64, acc, acc, ext);
        b.op(OP_ADDI, TY_I64, 0, idx, idx, 1);
        b.br(hdr);
        b.place(done);
        b.ret_val(TY_I64, acc);
        b.finish();
    }

    // `f_dirty() -> i64`: returns `0xDEAD_BEEF_1234_5678` in `x0` to test narrow `OP_RETVAL` zero-extension.
    {
        let mut b = FuncBuilder::new(&mut m, f_dirty, 0);
        let v = b.konst_new(TY_I64, 0xDEAD_BEEF_1234_5678);
        b.ret_val(TY_I64, v);
        b.finish();
    }

    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 32); // 16 B outgoing stack arg for `f_stk128`
        let trap = b.new_block();

        let check_eq64 = |b: &mut FuncBuilder, got: u32, expect: u64| {
            let exp = b.konst_new(TY_I64, expect);
            let ok = b.new_block();
            b.op(OP_JMP_EQ, TY_I64, 0, ok.0, got, exp);
            b.br(trap);
            b.place(ok);
        };

        // A1. `u128` reg ABI roundtrip with carry: `(u64::MAX, 1) + (2, 3) == (1, 5)`.
        let a128 = b.slot(TY_I128);
        let b128 = b.slot(TY_I128);
        b.konst(TY_I64, a128, u64::MAX);
        b.konst(TY_I64, a128 + 8, 1);
        b.konst(TY_I64, b128, 2);
        b.konst(TY_I64, b128 + 8, 3);
        let r128 = b.call(f_add128, &[(TY_I128, a128), (TY_I128, b128)], Some(TY_I128)).unwrap();
        check_eq64(&mut b, r128, 1);
        check_eq64(&mut b, r128 + 8, 5);

        // A2. Stack-passed `u128` (`Place::Stack(0)` -> split `OP_ARGSTK`/`OP_PARAMSTK`).
        let z = b.konst_new(TY_I64, 0);
        let s128 = b.slot(TY_I128);
        b.konst(TY_I64, s128, 0x1111_2222_3333_4444);
        b.konst(TY_I64, s128 + 8, 0x5555_6666_7777_8888);
        let rs128 = b
            .call(
                f_stk128,
                &[
                    (TY_I64, z),
                    (TY_I64, z),
                    (TY_I64, z),
                    (TY_I64, z),
                    (TY_I64, z),
                    (TY_I64, z),
                    (TY_I64, z),
                    (TY_I128, s128),
                ],
                Some(TY_I128),
            )
            .unwrap();
        check_eq64(&mut b, rs128, 0x1111_2222_3333_4444);
        check_eq64(&mut b, rs128 + 8, 0x5555_6666_7777_8888);

        // B. `&[u8]` fat-pointer slice returned and passed as `TY_I128`.
        let dp = b.slot(TY_PTR);
        b.global_addr(dp, true, data_bytes);
        let dlen = b.konst_new(TY_I64, 5);
        let sl = b.call(f_make_slice, &[(TY_PTR, dp), (TY_I64, dlen)], Some(TY_I128)).unwrap();
        let sum = b.call(f_sum_slice, &[(TY_I128, sl)], Some(TY_I64)).unwrap();
        check_eq64(&mut b, sum, 150);

        // C1. Register-only narrow `OP_RETVAL` (`TY_I8`, `TY_I16`, `TY_I32`) zero-extending dirty `x0`.
        let r8 = b.slot(TY_I64);
        b.op(OP_CALL, TY_I64, 0, 0, f_dirty.0, 0);
        b.op(OP_RETVAL, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, r8, 0, 0); // uxtb w12, w0 -> 0x78
        let r8_out = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, pack_ca(1), r8_out, r8, 0);
        check_eq64(&mut b, r8_out, 0x78);

        let r16 = b.slot(TY_I64);
        b.op(OP_CALL, TY_I64, 0, 0, f_dirty.0, 0);
        b.op(OP_RETVAL, TY_I16, pack_fd(13) | FLAG_REG_ONLY_D, r16, 0, 0); // uxth w15, w0 -> 0x5678
        let r16_out = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, pack_ca(13), r16_out, r16, 0);
        check_eq64(&mut b, r16_out, 0x5678);

        let r32 = b.slot(TY_I64);
        b.op(OP_CALL, TY_I64, 0, 0, f_dirty.0, 0);
        b.op(OP_RETVAL, TY_I32, pack_fd(4) | FLAG_REG_ONLY_D, r32, 0, 0); // mov w19, w0 -> 0x1234_5678
        let r32_out = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, pack_ca(4), r32_out, r32, 0);
        check_eq64(&mut b, r32_out, 0x1234_5678);

        // C2. Paired register-only `OP_RETVAL` `sub = 0` (`x19`) + `sub = 1` (`x25`, high 4-bit tag!).
        let p_lo = b.slot(TY_I64);
        let p_hi = b.slot(TY_I64);
        b.op(OP_ARG, TY_I64, 0, 0, a128, 0);
        b.op(OP_ARG, TY_I64, 1, 0, a128 + 8, 0);
        b.op(OP_ARG, TY_I64, 2, 0, b128, 0);
        b.op(OP_ARG, TY_I64, 3, 0, b128 + 8, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_add128.0, 0);
        b.op(OP_RETVAL, TY_I64, pack_fd(4) | FLAG_REG_ONLY_D, p_lo, 0, 0); // mov x19, x0 -> 1
        b.op(OP_RETVAL, TY_I64, 1 | pack_fd(11) | FLAG_REG_ONLY_D, p_hi, 0, 0); // mov x25, x1 -> 5
        let lo_chk = b.slot(TY_I64);
        let hi_chk = b.slot(TY_I64);
        b.op(OP_ADDI, TY_I64, pack_ca(4), lo_chk, p_lo, 0);
        b.op(OP_ADDI, TY_I64, pack_ca(11), hi_chk, p_hi, 0);
        check_eq64(&mut b, lo_chk, 1);
        check_eq64(&mut b, hi_chk, 5);

        // C3. Negative `op_prod_kind == 0` guard on `OP_RETVAL sub = 1`: adjacent `OP_ADDI` MUST reload `[sp, #hi_s]`
        //     (`x1 = 5`, result `15`), NEVER forward `x0 = 1` (which would give `11`)!
        let hi_s = b.slot(TY_I64);
        let hi_plus10 = b.slot(TY_I64);
        b.op(OP_ARG, TY_I64, 0, 0, a128, 0);
        b.op(OP_ARG, TY_I64, 1, 0, a128 + 8, 0);
        b.op(OP_ARG, TY_I64, 2, 0, b128, 0);
        b.op(OP_ARG, TY_I64, 3, 0, b128 + 8, 0);
        b.op(OP_CALL, TY_I64, 0, 0, f_add128.0, 0);
        b.op(OP_RETVAL, TY_I64, 1, hi_s, 0, 0);
        b.op(OP_ADDI, TY_I64, 0, hi_plus10, hi_s, 10);
        check_eq64(&mut b, hi_plus10, 15);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 5, 0, rc, 0);
        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 6; // 4-pair frame (`x19..x26`) for `x19`/`x25`
        m.ops.as_mut_slice()[start].a += 64;
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "w31_retval_whole").expect("w31_retval_whole compiles");
    assert!(codesign_ok(&path), "w31_retval_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "w31_retval_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/w31_retval_strip"), format!("{c}/w31_retval_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "w31_retval_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "w31_retval_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "w31_retval_strip: ok={ok} out={out:?}");
}

/// Wave 37: direct-reg `movz/movn/movk rd, #imm` `OP_CONST` (`2w -> 1w`, `op_prod_kind == 0` guard), `1w` direct-reg
/// `TY_I8`/`TY_I16` `OP_AND`/`OP_OR`/`OP_XOR`/`OP_ANDI`/`OP_ORI`/`OP_LSHRI`, and `OP_XORI` (`!bool` `4w -> 1w` /
/// `0w` `^ 0` / fallback stencil for non-bitmask immediates) — exact word count, execution, and GPU == CPU bit-identity.
#[test]
fn direct_reg_const_and_narrow_bitwise_xori_twin_and_execute() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;

    let mut ctx = MetalContext::empty().expect("Metal");
    let (be, _) = Backend::new(&mut ctx, None).expect("build shaders");
    let cpu = CpuBackend::new();
    let cpu_strip = CpuBackend::new().dead_strip(true);

    // 1. Exact instruction word count verification (100% direct-reg hits, zero redundant `mov rd, r0` or stack stores).
    {
        let mut ms = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 8 }).unwrap();
        let f = ms.declare_func();
        ms.entry_func = f.0;
        let start = ms.n_ops;
        let mut b = FuncBuilder::new(&mut ms, f, 0);
        let s = b.slot(TY_I64);
        // Direct-reg `OP_CONST` (`count` words only: 1 + 1 + 1 + 1 + 2 + 4 = 10 words).
        b.op(OP_CONST, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, s, 0x55, 0); // 1w
        b.op(OP_CONST, TY_I16, pack_fd(2) | FLAG_REG_ONLY_D, s, 0xBEEF, 0); // 1w
        b.op(OP_CONST, TY_I32, pack_fd(13) | FLAG_REG_ONLY_D, s, 0, 0); // 1w
        b.op(OP_CONST, TY_I32, pack_fd(4) | FLAG_REG_ONLY_D, s, 0xFFFF_FFFF, 0); // 1w (movn)
        b.op(OP_CONST, TY_I32, pack_fd(5) | FLAG_REG_ONLY_D, s, 0x1234_5678, 0); // 2w (movz + movk)
        b.op(OP_CONST, TY_I64, pack_fd(11) | FLAG_REG_ONLY_D, s, 0x89AB_CDEF, 0x0123_4567); // 4w
        // `TY_I8` & `TY_I16` `1w` direct-reg `OP_AND`/`OP_OR`/`OP_XOR` (6 words).
        let rf = pack_ca(1) | pack_cb(2) | pack_fd(3) | FLAG_REG_ONLY_D;
        for ty in [TY_I8, TY_I16] {
            b.op(OP_AND, ty, rf, s, s, s); // 1w
            b.op(OP_OR, ty, rf, s, s, s); // 1w
            b.op(OP_XOR, ty, rf, s, s, s); // 1w
        }
        // `OP_ANDI`/`OP_ORI`/`OP_XORI` across `TY_I8`..`TY_I64` (8 words; `b == 0 && ra == rd` is 0w).
        b.op(OP_ANDI, TY_I8, pack_ca(1) | pack_fd(3) | FLAG_REG_ONLY_D, s, s, 0x0F); // 1w
        b.op(OP_ORI, TY_I8, pack_ca(1) | pack_fd(3) | FLAG_REG_ONLY_D, s, s, 0x80); // 1w
        b.op(OP_XORI, TY_I8, pack_ca(1) | pack_fd(1) | FLAG_REG_ONLY_D, s, s, 1); // 1w (!bool)
        b.op(OP_XORI, TY_I8, pack_ca(1) | pack_fd(1) | FLAG_REG_ONLY_D, s, s, 0); // 0w
        b.op(OP_XORI, TY_I8, pack_ca(1) | pack_fd(3) | FLAG_REG_ONLY_D, s, s, 0); // 1w (mov)
        b.op(OP_ANDI, TY_I16, pack_ca(2) | pack_fd(3) | FLAG_REG_ONLY_D, s, s, 0); // 1w (mov wzr)
        b.op(OP_ORI, TY_I16, pack_ca(2) | pack_fd(2) | FLAG_REG_ONLY_D, s, s, 0); // 0w
        b.op(OP_XORI, TY_I16, pack_ca(2) | pack_fd(3) | FLAG_REG_ONLY_D, s, s, 0x8000); // 1w
        b.op(OP_XORI, TY_I32, pack_ca(4) | pack_fd(5) | FLAG_REG_ONLY_D, s, s, 0xFF); // 1w
        b.op(OP_XORI, TY_I64, pack_ca(11) | pack_fd(11) | FLAG_REG_ONLY_D, s, s, 0xFFFF); // 1w
        // `TY_I8` & `TY_I16` `1w` direct-reg `OP_LSHRI` (3 words).
        b.op(OP_LSHRI, TY_I8, pack_ca(1) | pack_fd(3) | FLAG_REG_ONLY_D, s, s, 3); // 1w
        b.op(OP_LSHRI, TY_I8, pack_ca(1) | pack_fd(3) | FLAG_REG_ONLY_D, s, s, 7); // 1w
        b.op(OP_LSHRI, TY_I16, pack_ca(2) | pack_fd(3) | FLAG_REG_ONLY_D, s, s, 15); // 1w
        b.op(OP_RET, TY_I8, 1, 0, 0, 0); // 1w
        b.finish();
        ms.ops.as_mut_slice()[start].flags = 4; // 0w prologue
        let (_, c) = dirs();
        let tm = cpu.compile(&ms, &format!("{c}/w37_size")).unwrap();
        assert_eq!(tm.text_bytes, 28 * 4, "expected exact 28 words for direct-reg OP_CONST + narrow bitwise + OP_XORI");
        assert!(both(&ctx, &be, &cpu, &ms, "w37_exact").is_some(), "w37_exact compiles");
    }

    // 2. End-to-end execution + `op_prod_kind == 0` guard + fallback stencil cases + GPU == CPU bit-identity.
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 4, blocks: 64 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let main = m.declare_func();
    m.entry_func = main.0;

    {
        let start = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();

        let check_eq64 = |b: &mut FuncBuilder, got: u32, expect: u64| {
            let exp = b.konst_new(TY_I64, expect);
            let ok = b.new_block();
            b.op(OP_JMP_EQ, TY_I64, 0, ok.0, got, exp);
            b.br(trap);
            b.place(ok);
        };
        let check_reg = |b: &mut FuncBuilder, k: u16, expect: u64| {
            let tmp = b.slot(TY_I64);
            let dummy = b.slot(TY_I64);
            b.op(OP_ADDI, TY_I64, pack_ca(k), tmp, dummy, 0);
            check_eq64(b, tmp, expect);
        };

        let s = b.slot(TY_I64);
        // A. Direct-reg `OP_CONST` across all integer/ptr types and widths (`1w`/`2w`/`4w`, `movz`/`movn`/`movk`).
        b.op(OP_CONST, TY_I8, pack_fd(1) | FLAG_REG_ONLY_D, s, 0xFFFF_FFAB, 0);
        check_reg(&mut b, 1, 0xAB);
        b.op(OP_CONST, TY_I16, pack_fd(2) | FLAG_REG_ONLY_D, s, 0xDEAD_BEEF, 0);
        check_reg(&mut b, 2, 0xBEEF);
        b.op(OP_CONST, TY_I32, pack_fd(13) | FLAG_REG_ONLY_D, s, 0, 0);
        check_reg(&mut b, 13, 0);
        b.op(OP_CONST, TY_I32, pack_fd(4) | FLAG_REG_ONLY_D, s, 0xFFFF_FFFF, 0);
        check_reg(&mut b, 4, 0xFFFF_FFFF);
        b.op(OP_CONST, TY_I32, pack_fd(5) | FLAG_REG_ONLY_D, s, 0x1234_5678, 0);
        check_reg(&mut b, 5, 0x1234_5678);
        b.op(OP_CONST, TY_I64, pack_fd(11) | FLAG_REG_ONLY_D, s, 0xFFFF_FFFF, 0xFFFF_FFFF);
        check_reg(&mut b, 11, u64::MAX);
        b.op(OP_CONST, TY_I64, pack_fd(11) | FLAG_REG_ONLY_D, s, 0x89AB_CDEF, 0x0123_4567);
        check_reg(&mut b, 11, 0x0123_4567_89AB_CDEF);
        b.op(OP_CONST, TY_PTR, pack_fd(12) | FLAG_REG_ONLY_D, s, 0x5566_7788, 0x1122_3344);
        check_reg(&mut b, 12, 0x1122_3344_5566_7788);

        // B. Negative `op_prod_kind == 0` guard on direct-reg `OP_CONST`:
        //    `[sp, #s_mem]` = `0x1111_2222`, `x0` = `0x9999`, direct-reg `OP_CONST` writes `x19 = 0xDEAD_BEEF` with
        //    `d = s_mem`; immediately following stencil `OP_ADDI` (`a = s_mem`) MUST reload `[sp, #s_mem]` (not `x0`!).
        let s_mem = b.slot(TY_I64);
        let s_other = b.slot(TY_I64);
        let s_res = b.slot(TY_I64);
        b.konst(TY_I64, s_mem, 0x1111_2222);
        b.konst(TY_I64, s_other, 0x9999);
        b.op(OP_CONST, TY_I64, pack_fd(4) | FLAG_REG_ONLY_D, s_mem, 0xDEAD_BEEF, 0);
        b.op(OP_ADDI, TY_I64, 0, s_res, s_mem, 1);
        check_eq64(&mut b, s_res, 0x1111_2223);
        check_reg(&mut b, 4, 0xDEAD_BEEF);

        // C. `TY_I8` `1w` direct-reg `OP_AND`/`OP_OR`/`OP_XOR`/`OP_ANDI`/`OP_ORI`/`OP_XORI`/`OP_LSHRI` (clean zero-ext).
        b.op(OP_CONST, TY_I8, pack_fd(4) | FLAG_REG_ONLY_D, s, 0xA5, 0);
        b.op(OP_CONST, TY_I8, pack_fd(5) | FLAG_REG_ONLY_D, s, 0x3C, 0);
        b.op(OP_AND, TY_I8, pack_ca(4) | pack_cb(5) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, s);
        check_reg(&mut b, 6, 0xA5 & 0x3C);
        b.op(OP_OR, TY_I8, pack_ca(4) | pack_cb(5) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, s);
        check_reg(&mut b, 6, 0xA5 | 0x3C);
        b.op(OP_XOR, TY_I8, pack_ca(4) | pack_cb(5) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, s);
        check_reg(&mut b, 6, 0xA5 ^ 0x3C);
        b.op(OP_ANDI, TY_I8, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0x0F);
        check_reg(&mut b, 6, 0x05);
        b.op(OP_ANDI, TY_I8, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0);
        check_reg(&mut b, 6, 0);
        b.op(OP_ORI, TY_I8, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0x10);
        check_reg(&mut b, 6, 0xB5);
        b.op(OP_XORI, TY_I8, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0x80);
        check_reg(&mut b, 6, 0x25);
        b.op(OP_XORI, TY_I8, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0xFF);
        check_reg(&mut b, 6, 0x5A);
        b.op(OP_XORI, TY_I8, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0);
        check_reg(&mut b, 6, 0xA5);
        // `!bool` (`x ^ 1`) in `1w` direct-reg `OP_XORI`: `0 -> 1 -> 0`.
        b.op(OP_CONST, TY_I8, pack_fd(6) | FLAG_REG_ONLY_D, s, 0, 0);
        b.op(OP_XORI, TY_I8, pack_ca(6) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 1);
        check_reg(&mut b, 6, 1);
        b.op(OP_XORI, TY_I8, pack_ca(6) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 1);
        check_reg(&mut b, 6, 0);
        // `TY_I8` `OP_LSHRI` (`b = 0, 3, 7`).
        b.op(OP_LSHRI, TY_I8, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0);
        check_reg(&mut b, 6, 0xA5);
        b.op(OP_LSHRI, TY_I8, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 3);
        check_reg(&mut b, 6, 0xA5 >> 3);
        b.op(OP_LSHRI, TY_I8, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 7);
        check_reg(&mut b, 6, 1);

        // D. `TY_I16` `1w` direct-reg bitwise + `OP_XORI` + `OP_LSHRI`.
        b.op(OP_CONST, TY_I16, pack_fd(4) | FLAG_REG_ONLY_D, s, 0xBEEF, 0);
        b.op(OP_CONST, TY_I16, pack_fd(5) | FLAG_REG_ONLY_D, s, 0x0F0F, 0);
        b.op(OP_AND, TY_I16, pack_ca(4) | pack_cb(5) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, s);
        check_reg(&mut b, 6, 0xBEEF & 0x0F0F);
        b.op(OP_OR, TY_I16, pack_ca(4) | pack_cb(5) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, s);
        check_reg(&mut b, 6, 0xBEEF | 0x0F0F);
        b.op(OP_XOR, TY_I16, pack_ca(4) | pack_cb(5) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, s);
        check_reg(&mut b, 6, 0xBEEF ^ 0x0F0F);
        b.op(OP_XORI, TY_I16, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0x8000);
        check_reg(&mut b, 6, 0x3EEF);
        b.op(OP_XORI, TY_I16, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0xFFFF);
        check_reg(&mut b, 6, 0x4110);
        b.op(OP_LSHRI, TY_I16, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 15);
        check_reg(&mut b, 6, 1);

        // E. `TY_I32`/`TY_I64` direct-reg `OP_XORI` + non-bitmask fallback stencils (`b = 0x5555`, `TY_I8 b = 0x105`).
        b.op(OP_CONST, TY_I32, pack_fd(4) | FLAG_REG_ONLY_D, s, 0x1234_5678, 0);
        b.op(OP_XORI, TY_I32, pack_ca(4) | pack_fd(6) | FLAG_REG_ONLY_D, s, s, 0xFF);
        check_reg(&mut b, 6, 0x1234_5687);
        b.op(OP_XORI, TY_I32, pack_ca(4) | pack_fd(4) | FLAG_REG_ONLY_D, s, s, 0); // 0w
        check_reg(&mut b, 4, 0x1234_5678);

        b.op(OP_CONST, TY_I64, pack_fd(11) | FLAG_REG_ONLY_D, s, 0x89AB_CDEF, 0x0123_4567);
        b.op(OP_XORI, TY_I64, pack_ca(11) | pack_fd(12) | FLAG_REG_ONLY_D, s, s, 0x8000);
        check_reg(&mut b, 12, 0x0123_4567_89AB_CDEF ^ 0x8000);
        b.op(OP_XORI, TY_I64, pack_ca(11) | pack_fd(12) | FLAG_REG_ONLY_D, s, s, 0xFFFF);
        check_reg(&mut b, 12, 0x0123_4567_89AB_CDEF ^ 0xFFFF);

        // Non-bitmask `OP_XORI` (`b = 0x5555`) + `TY_I8` `b = 0x105` (>= 256) fall back cleanly to stencils.
        let s_fb = b.konst_new(TY_I64, 0x0123_4567_89AB_CDEF);
        let s_fb_out = b.slot(TY_I64);
        b.op(OP_XORI, TY_I64, 0, s_fb_out, s_fb, 0x5555);
        check_eq64(&mut b, s_fb_out, 0x0123_4567_89AB_CDEF ^ 0x5555);

        let s_b8 = b.konst_new(TY_I8, 0xA5);
        let s_b8_out = b.slot(TY_I8);
        let s_b8_ext = b.slot(TY_I64);
        b.op(OP_XORI, TY_I8, 0, s_b8_out, s_b8, 0x105);
        b.op(OP_ZEXT, TY_I64, 0, s_b8_ext, s_b8_out, 0);
        check_eq64(&mut b, s_b8_ext, (0xA5 ^ 0x05) as u64);

        let fd_out = b.konst_new(TY_I32, 1);
        let ptr = b.slot(TY_PTR);
        b.global_addr(ptr, true, msg);
        let n = b.konst_new(TY_I64, 3);
        b.call_ext(write, &[(TY_I32, fd_out), (TY_PTR, ptr), (TY_I64, n)], None);
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 5, 0, rc, 0);
        b.place(trap);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[start].ty = TY_PTR;
        m.ops.as_mut_slice()[start].flags = 6; // 4-pair frame (`x19..x26`)
        m.ops.as_mut_slice()[start].a += 64;
    }

    let (path, _) = both(&ctx, &be, &cpu, &m, "w37_const_xori_whole").expect("w37_const_xori_whole compiles");
    assert!(codesign_ok(&path), "w37_const_xori_whole: codesign");
    let (ok, out) = run(&path);
    assert!(ok && out == "ok\n", "w37_const_xori_whole: ok={ok} out={out:?}");

    let (g, c) = dirs();
    let (gp, cp) = (format!("{g}/w37_const_xori_strip"), format!("{c}/w37_const_xori_strip"));
    be.compile_stripped(&ctx, &m, &gp, true).unwrap();
    cpu_strip.compile(&m, &cp).unwrap();
    assert_eq!(std::fs::read(&gp).unwrap(), std::fs::read(&cp).unwrap(), "w37_const_xori_strip: GPU vs CPU differ");
    assert!(codesign_ok(&cp), "w37_const_xori_strip: codesign");
    let (ok, out) = run(&cp);
    assert!(ok && out == "ok\n", "w37_const_xori_strip: ok={ok} out={out:?}");
}
