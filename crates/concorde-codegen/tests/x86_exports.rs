//! Libraries find the functions and statics an x86_64 macOS program exports: C code linked into a program becomes a
//! library of its own, and may call back.

use std::process::Command;

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::ir::{Caps, ModuleBuf, NativeFn, NativeUnwind};
use concorde_codegen::opcodes::*;
use concorde_codegen::x86::compile_macho_bytes;
use concorde_gpu::MetalContext;

#[test]
fn a_library_calls_the_program_and_reads_its_statics() {
    let rosetta = Command::new("/usr/bin/arch").args(["-x86_64", "/usr/bin/true"]).status();
    if !rosetta.is_ok_and(|s| s.success()) {
        eprintln!("skipped: no Rosetta");
        return;
    }
    let dir = std::env::temp_dir().join(format!("concorde_x86_exports_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let at = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (c, dylib) = (at("lib.c"), at("lib.dylib"));
    let src = "extern long add(long, long); extern long twice(long); extern long number;\n\
               long call_back(long a, long b) { return add(a, b) + twice(a) + number; }\n";
    std::fs::write(&c, src).unwrap();
    let cc = Command::new("/usr/bin/clang")
        .args([
            "-dynamiclib",
            "-arch",
            "x86_64",
            "-undefined",
            "dynamic_lookup",
            "-install_name",
            &dylib,
            "-o",
            &dylib,
            &c,
        ])
        .output()
        .unwrap();
    assert!(cc.status.success(), "{}", String::from_utf8_lossy(&cc.stderr));

    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 8 }).unwrap();
    m.dylibs.push(dylib);
    m.import_lib.insert("_call_back".into(), 2);
    let call_back = m.import("_call_back");
    let [unused, add, twice, main] = [(); 4].map(|_| m.declare_func());
    m.entry_func = main.0;
    for (f, same) in [(unused, false), (add, false), (twice, true)] {
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let x = b.param(TY_I64, 0);
        let y = if same { x } else { b.param(TY_I64, 1) };
        let sum = b.bin_new(OP_ADD, TY_I64, x, y);
        b.ret_val(TY_I64, sum);
        b.finish();
    }
    let mut b = FuncBuilder::new(&mut m, main, 0);
    let args = [10, 7].map(|n| (TY_I64, b.konst_new(TY_I64, n)));
    let got = b.call_ext(call_back, &args, Some(TY_I64)).unwrap();
    b.ret_val(TY_I64, got);
    b.finish();
    m.add_data(&[1; 24], 8);
    let number = m.add_data(&5u64.to_le_bytes(), 8);
    m.names = (0..m.n_funcs).map(|f| format!("_f{f}").into()).collect();

    let build = |m: &ModuleBuf, name: &str, strip: bool| {
        let (bytes, _) = compile_macho_bytes(m, name, strip, strip, None).unwrap();
        let exe = at(name);
        std::fs::write(&exe, &bytes).unwrap();
        Command::new("/bin/chmod").args(["+x", &exe]).status().unwrap();
        (exe, bytes)
    };
    // A program without exports has no table of them.
    let table = 0x8000_0033u32.to_le_bytes();
    assert!(!build(&m, "none", false).1[..4096].windows(4).any(|w| w == table));

    m.add_export("_add", add);
    m.add_export("_twice", twice);
    m.add_data_export("_number", number);
    let check = |m: &ModuleBuf, name: &str| {
        for strip in [false, true] {
            let exe = build(m, &format!("{name}{strip}"), strip).0;
            let run = Command::new(&exe).output().unwrap();
            assert_eq!(run.status.code(), Some(10 + 7 + 20 + 5), "{exe}: {}", String::from_utf8_lossy(&run.stderr));
        }
    };
    check(&m, "stencil");
    // `add` optimized: lea rax, [rdi + rsi]; ret
    let lea = NativeFn {
        bytes: vec![0x48, 0x8D, 0x04, 0x37, 0xC3],
        words: vec![],
        relocs: vec![],
        unwind: NativeUnwind { frameless: true, ..Default::default() },
        call_sites: vec![],
    };
    m.native_fns = vec![None, Some(lea), None, None];
    check(&m, "native");
    let _ = std::fs::remove_dir_all(&dir);
}
