//! Dead-stripping (`strip.rs`): a stripped executable behaves like the full one, the image keeps what its code (and the
//! data items that code addresses) refers to, and a function left out is still emitted and checked. CPU path only.

use std::process::Command;

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::cpu::CpuBackend;
use concorde_codegen::ir::{Caps, FuncId, ModuleBuf, RelocTarget};
use concorde_codegen::opcodes::*;
use concorde_codegen::{demos, demos_call, demos_dyn, demos_mt, opcheck};
use concorde_gpu::MetalContext;

fn dir() -> String {
    let d = format!("{}/concorde-codegen-strip", env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(path: &str) -> (i32, String) {
    let out = Command::new(path).output().unwrap();
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).to_string())
}

/// Every runnable demo, built whole and stripped: the same exit status and output (but for the statics demo's last line,
/// a runtime address), a valid signature, and no larger a file.
#[test]
fn stripped_programs_behave_the_same() {
    let ctx = MetalContext::empty().unwrap();
    let (full, strip) = (CpuBackend::new(), CpuBackend::new().dead_strip(true));
    type Mk = Box<dyn Fn(&MetalContext) -> Result<ModuleBuf, String>>;
    let progs: Vec<(&str, Mk)> = vec![
        ("hello", Box::new(demos::hello)),
        ("fib_sum", Box::new(demos::fib_sum)),
        ("tree300", Box::new(|g| demos::tree(g, 300))),
        ("landing_pads", Box::new(demos::landing_pads)),
        ("statics", Box::new(demos_dyn::statics)),
        ("tls", Box::new(demos_dyn::tls)),
        ("atomics", Box::new(demos_mt::atomics)),
        ("calls", Box::new(demos_call::program)),
        ("opcheck", Box::new(|g| opcheck::build(g).map(|r| r.0))),
    ];
    for (name, mk) in progs {
        let m = mk(&ctx).unwrap();
        let (a, b) = (format!("{}/{name}-full", dir()), format!("{}/{name}-strip", dir()));
        full.compile(&m, &a).unwrap();
        let tm = strip.compile(&m, &b).unwrap();
        let ok = Command::new("codesign").args(["-v", "--strict", &b]).output().unwrap().status.success();
        assert!(ok, "{name}: codesign");
        let (ra, rb) = (run(&a), run(&b));
        let cut =
            |s: &str| if name == "statics" { s.trim_end().rsplit_once('\n').unwrap().0.to_string() } else { s.into() };
        assert_eq!((ra.0, cut(&ra.1)), (rb.0, cut(&rb.1)), "{name}: behavior");
        let (la, lb) = (std::fs::metadata(&a).unwrap().len(), std::fs::metadata(&b).unwrap().len());
        assert!(lb <= la, "{name}: stripped {lb} > full {la}");
        eprintln!("{name}: {} of {} functions kept, {la} -> {lb} bytes", tm.kept_funcs, tm.funcs);
    }
}

/// Writes the single byte `c` to stdout.
fn put(b: &mut FuncBuilder, write: concorde_codegen::ir::Import, msg: u32) {
    let fd = b.konst_new(TY_I32, 1);
    let p = b.slot(TY_PTR);
    b.global_addr(p, true, msg);
    let n = b.konst_new(TY_I64, 1);
    b.call_ext(write, &[(TY_I32, fd), (TY_PTR, p), (TY_I64, n)], None);
}

/// `main` calls `a`, calls through a function pointer in data item `x` (which it addresses) and returns 0. `y` is a
/// listed data item nobody addresses, holding a pointer to `via_y`; a relocation outside every listed item points at
/// `rooted`; `orphan` is referenced by nothing and holds an op whose value does not fit its field.
fn module(ctx: &MetalContext, bad_in_main: bool) -> (ModuleBuf, [FuncId; 6], u32) {
    let mut m = ModuleBuf::new(ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();
    let write = m.import("_write");
    let msgs: Vec<u32> = [b"a", b"x", b"y", b"r", b"o"].iter().map(|s| m.add_rodata(*s, 1)).collect();
    let f: Vec<FuncId> = (0..6).map(|_| m.declare_func()).collect();
    let [main, a, via_x, via_y, rooted, orphan] = [f[0], f[1], f[2], f[3], f[4], f[5]];
    m.entry_func = main.0;
    let root = m.add_data(&[0; 8], 8);
    let x = m.add_data(&[0; 16], 8);
    let y = m.add_data(&[0; 16], 8);
    m.add_reloc(root, RelocTarget::Func(rooted), 0);
    m.add_reloc(x + 8, RelocTarget::Func(via_x), 0);
    m.add_reloc(y + 8, RelocTarget::Func(via_y), 0);
    m.data_items = vec![(x, 16), (y, 16)];
    for (g, k) in [(a, 0), (via_x, 1), (via_y, 2), (rooted, 3)] {
        let mut b = FuncBuilder::new(&mut m, g, 0);
        put(&mut b, write, msgs[k]);
        b.ret();
        b.finish();
    }
    let mut b = FuncBuilder::new(&mut m, orphan, 0);
    put(&mut b, write, msgs[4]);
    let orphan_block = b.block().0;
    let (p, v) = (b.slot(TY_PTR), b.slot(TY_I64));
    // A load at an offset that is not a multiple of its size: the back end cannot emit it.
    b.load(TY_I64, v, p, 5);
    b.ret();
    b.finish();
    let mut b = FuncBuilder::new(&mut m, main, 0);
    b.call(a, &[], None);
    let (t, fp) = (b.slot(TY_PTR), b.slot(TY_PTR));
    b.global_addr(t, false, x);
    b.load(TY_PTR, fp, t, 8);
    b.call_ind(fp, &[], None);
    if bad_in_main {
        b.load(TY_I64, fp, t, 3);
    }
    let rc = b.konst_new(TY_I32, 0);
    b.ret_val(TY_I32, rc);
    b.finish();
    (m, [main, a, via_x, via_y, rooted, orphan], orphan_block)
}

#[test]
fn keeps_what_code_and_its_data_refer_to() {
    let ctx = MetalContext::empty().unwrap();
    let (m, ..) = module(&ctx, false);
    // Which function ids the image keeps (`Funcs` lists functions in op order).
    let kept = |m: &ModuleBuf| {
        let fs = concorde_codegen::strip::Funcs::reachable(m);
        let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
        ffo.iter().map(|&o| fs.live[fs.holder(o).unwrap()]).collect::<Vec<bool>>()
    };
    // main, a, via_x (through x), rooted (a relocation outside the listed items); not via_y (y is never addressed) nor
    // orphan.
    assert_eq!(kept(&m), vec![true, true, true, false, true, false]);
    // Every relocation counts when the module lists no items.
    let mut m2 = module(&ctx, false).0;
    m2.data_items.clear();
    assert_eq!(kept(&m2), vec![true, true, true, true, true, false]);

    // The orphan's bad op is still found: `compile` fails on it, `compile_collect` writes the image and names it.
    let path = format!("{}/refs", dir());
    let strip = CpuBackend::new().dead_strip(true);
    let e = strip.compile(&m, &path).unwrap_err();
    assert!(e.contains("value does not fit its field"), "{e}");
    assert!(!std::path::Path::new(&path).exists());
    let tm = strip.compile_collect(&m, &path).unwrap();
    assert_eq!(tm.dead_rejects.len(), 1, "{:?}", tm.dead_rejects);
    let bad = tm.dead_rejects[0].0 as usize;
    assert_eq!(m.ops()[bad].code, OP_LOAD);
    assert_eq!((tm.kept_funcs, tm.funcs), (4, 6));
    assert_eq!(run(&path), (0, "ax".into()));
    // The same op in a kept function fails the run itself.
    let (m3, ..) = module(&ctx, true);
    let r = strip.compile_collect(&m3, &path);
    assert!(matches!(r, Err(concorde_codegen::cpu::CompileError::Ops(ref v)) if v.len() == 2), "{:?}", r.err());
}

/// An op that names a block of another function is rejected when stripping (lowering never makes one), whether that
/// function is kept or not.
#[test]
fn a_block_of_another_function_is_rejected() {
    let ctx = MetalContext::empty().unwrap();
    for into_kept in [false, true] {
        let (mut m, [main, a, ..], orphan_block) = module(&ctx, false);
        // A kept function's block: give `a` one.
        let target = if into_kept {
            let b = m.new_block();
            let first = m.func_first_op.as_slice()[a.0 as usize];
            m.block_first_op.as_mut_slice()[b.0 as usize] = first + 1;
            b.0
        } else {
            orphan_block
        };
        // main returns through a branch into the other function instead.
        let first = m.func_first_op.as_slice()[main.0 as usize] as usize;
        let k = (first..m.n_ops).find(|&i| m.ops()[i].code == OP_RETI).unwrap();
        m.ops.as_mut_slice()[k] = concorde_codegen::ir::Op { code: OP_BR, ty: 0, flags: 0, d: 0, a: target, b: 0 };
        let r = CpuBackend::new().dead_strip(true).compile_collect(&m, &format!("{}/branch", dir()));
        match r {
            Err(concorde_codegen::cpu::CompileError::Ops(v)) => {
                assert!(v.iter().any(|&(i, why)| i as usize == k && why.contains("another function")), "{v:?}")
            }
            r => panic!("into_kept {into_kept}: expected a rejection, got ok={}", r.is_ok()),
        }
    }
}

/// The unwind tables of a stripped image: entries only for kept functions, and a kept function's last call site ends
/// where the next kept function starts, across a function left out with landing pads of its own.
#[test]
fn unwind_tables_skip_functions_left_out() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = demos::landing_pads(&ctx).unwrap();
    // A function nothing calls, with a landing pad, placed last: left out.
    let (dead, leaf) = (m.declare_func(), FuncId(1));
    let mut b = FuncBuilder::new(&mut m, dead, 0);
    let pad = b.new_block();
    b.unwind = pad.0 + 1;
    b.call(leaf, &[], None);
    b.unwind = 0;
    b.ret();
    b.place(pad);
    b.trap();
    b.block();
    b.finish();
    let (full, _) = CpuBackend::new().compile_bytes(&m, "uw").unwrap();
    let (strip, tm) = CpuBackend::new().dead_strip(true).compile_bytes(&m, "uw").unwrap();
    // pers, leaf and main kept; plain and the new function left out.
    assert_eq!((tm.kept_funcs, tm.funcs), (3, 5));
    let lsdas = |b: &[u8]| {
        let sect = |name: &str| {
            let ncmds = u32::from_le_bytes(b[16..20].try_into().unwrap());
            let mut o = 32;
            for _ in 0..ncmds {
                let (cmd, size) = (
                    u32::from_le_bytes(b[o..o + 4].try_into().unwrap()),
                    u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap()) as usize,
                );
                if cmd == 0x19 {
                    let ns = u32::from_le_bytes(b[o + 64..o + 68].try_into().unwrap()) as usize;
                    for k in 0..ns {
                        let s = o + 72 + 80 * k;
                        let mut want = [0u8; 16];
                        want[..name.len()].copy_from_slice(name.as_bytes());
                        if b[s..s + 16] == want {
                            let size = u64::from_le_bytes(b[s + 40..s + 48].try_into().unwrap()) as usize;
                            return Some(size);
                        }
                    }
                }
                o += size;
            }
            None
        };
        (sect("__text").unwrap(), sect("__gcc_except_tab").unwrap())
    };
    let ((ft, fl), (st, sl)) = (lsdas(full.bytes()), lsdas(strip.bytes()));
    assert!(st < ft, "text {st} vs {ft}");
    // One LSDA (main's) instead of two.
    assert!(sl < fl, "LSDAs {sl} vs {fl}");
    // Both programs run alike (main's calls return normally).
    let (a, b) = (format!("{}/uw-full", dir()), format!("{}/uw-strip", dir()));
    CpuBackend::new().compile(&m, &a).unwrap();
    CpuBackend::new().dead_strip(true).compile(&m, &b).unwrap();
    assert_eq!(run(&a), run(&b));
}

/// What lowering's merge records (`ModuleBuf::measured`), worked out from the ops of a module whose functions all start
/// at a `Prologue` (the ops before `lo` are left to the back end).
fn measure(m: &ModuleBuf, lo: usize) -> concorde_codegen::ir::Measured {
    use concorde_codegen::ir::{LPAD_CATCH, MeasuredFn, REF_DATA, REF_TLV};
    let sc = concorde_codegen::cpu::StencilCheck::new();
    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let mut starts: Vec<(u32, u32)> = ffo.iter().enumerate().map(|(f, &o)| (o, f as u32)).collect();
    starts.sort_unstable();
    starts.retain(|&(o, _)| o as usize >= lo);
    let (mut funcs, mut refs) = (vec![], vec![]);
    for (k, &(first, id)) in starts.iter().enumerate() {
        let end = starts.get(k + 1).map_or(ops.len(), |x| x.0 as usize);
        let r0 = refs.len() as u32;
        let mut pads = false;
        for op in &ops[first as usize..end] {
            match op.code {
                OP_CALL | OP_TAILCALL | OP_FUNCADDR => refs.push(op.a),
                OP_GLOBALADDR if op.flags & 7 == 0 => refs.push(REF_DATA | op.a),
                OP_TLSADDR => refs.push(REF_TLV | op.a),
                _ => {}
            }
            pads |= matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && op.b & !LPAD_CATCH != 0;
        }
        let words = ops[first as usize..end].iter().map(|op| sc.op_words(op)).sum();
        funcs.push(MeasuredFn { first, id, words, pads, refs: (0, r0, refs.len() as u32) });
    }
    concorde_codegen::ir::Measured { lo: lo as u32, hi: ops.len() as u32, funcs, refs: vec![refs] }
}

/// The back end with what the frontend measured gives the bytes it gives measuring everything itself, also after a
/// function changed and was forgotten, and with ops left to it before the measured ones.
#[test]
fn measured_by_the_frontend_gives_the_same_bytes() {
    let ctx = MetalContext::empty().unwrap();
    let strip = CpuBackend::new().dead_strip(true);
    type Mk = Box<dyn Fn(&MetalContext) -> Result<ModuleBuf, String>>;
    let progs: Vec<(&str, Mk)> = vec![
        ("statics", Box::new(demos_dyn::statics)),
        ("landing_pads", Box::new(demos::landing_pads)),
        ("tree300", Box::new(|g| demos::tree(g, 300))),
        ("refs", Box::new(|g| Ok(module(g, false).0))),
    ];
    for (name, mk) in progs {
        let mut m = mk(&ctx).unwrap();
        let own = strip.compile_collect(&m, &format!("{}/own-{name}", dir())).unwrap();
        let own_bytes = strip.compile_bytes(&m, "m").map(|x| x.0.bytes().to_vec());
        for lo in [0, m.func_first_op.as_slice()[..m.n_funcs].iter().copied().min().unwrap() as usize + 1] {
            // (`lo` inside the first function: its ops are not all measured, so the back end measures it.)
            let lo =
                if lo == 0 { 0 } else { m.ops().iter().skip(lo).position(|op| op.code == OP_PROLOGUE).unwrap() + lo };
            m.measured = Some(Box::new(measure(&m, lo)));
            let by = strip.compile_bytes(&m, "m").map(|x| x.0.bytes().to_vec());
            assert_eq!(own_bytes, by, "{name}: measured from op {lo}");
        }
        // A function changed (its ops become traps but the prologue) and forgotten.
        let fs = concorde_codegen::strip::Funcs::reachable(&m);
        let i = fs.live.iter().rposition(|&l| l).unwrap();
        let (s, e) = (fs.starts[i] as usize, fs.end(i, m.n_ops) as usize);
        let trap = concorde_codegen::ir::Op { code: OP_TRAP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
        m.ops.as_mut_slice()[s + 1..e].fill(trap);
        m.measured.as_mut().unwrap().forget(s as u32);
        let by = strip.compile_bytes(&m, "m").map(|x| x.0.bytes().to_vec());
        m.measured = None;
        assert_eq!(strip.compile_bytes(&m, "m").map(|x| x.0.bytes().to_vec()), by, "{name}: forgotten");
        eprintln!("{name}: {} of {} functions kept", own.kept_funcs, own.funcs);
    }
}

/// Dead-stripping prunes unreferenced thread-local variables' `tdata_relocs` roots (and their unreachable target
/// functions), while keeping live TLVs' `tdata_relocs` roots — identically whether unmeasured or `Measured` (`REF_TLV`).
#[test]
fn dead_tlv_relocs_are_pruned_and_live_tlv_relocs_kept() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();
    let write = m.import("_write");
    let msg_live = m.add_rodata(b"t", 1);
    let msg_dead = m.add_rodata(b"d", 1);
    let main = m.declare_func();
    let via_live_tlv = m.declare_func();
    let via_dead_tlv = m.declare_func();
    m.entry_func = main.0;

    let live_tlv = m.add_tlv(Some(&[0; 8]), 8, 8);
    let dead_tlv = m.add_tlv(Some(&[0; 8]), 8, 8);
    let live_off = m.tlvs[live_tlv as usize].off;
    let dead_off = m.tlvs[dead_tlv as usize].off;
    m.add_tdata_reloc(live_off, RelocTarget::Func(via_live_tlv), 0);
    m.add_tdata_reloc(dead_off, RelocTarget::Func(via_dead_tlv), 0);

    for (f, msg) in [(via_live_tlv, msg_live), (via_dead_tlv, msg_dead)] {
        let mut b = FuncBuilder::new(&mut m, f, 0);
        put(&mut b, write, msg);
        b.ret();
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let p = b.tls_addr(live_tlv);
        let fp = b.slot(TY_PTR);
        b.load(TY_PTR, fp, p, 0);
        b.call_ind(fp, &[], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.finish();
    }

    let kept = |m: &ModuleBuf| {
        let fs = concorde_codegen::strip::Funcs::reachable(m);
        let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
        let fn_live: Vec<bool> = ffo.iter().map(|&o| fs.live[fs.holder(o).unwrap()]).collect();
        (fn_live, fs.tlv_live)
    };
    assert_eq!(kept(&m), (vec![true, true, false], vec![true, false]));

    let strip = CpuBackend::new().dead_strip(true);
    let path = format!("{}/tlv-strip", dir());
    let tm = strip.compile(&m, &path).unwrap();
    assert_eq!((tm.kept_funcs, tm.funcs), (2, 3));
    assert!(Command::new("codesign").args(["-v", "--strict", &path]).output().unwrap().status.success());
    assert_eq!(run(&path), (0, "t".into()));

    let unmeasured = strip.compile_bytes(&m, "tlv").unwrap().0.bytes().to_vec();
    m.measured = Some(Box::new(measure(&m, 0)));
    assert_eq!(kept(&m), (vec![true, true, false], vec![true, false]));
    let measured = strip.compile_bytes(&m, "tlv").unwrap().0.bytes().to_vec();
    assert_eq!(unmeasured, measured, "measured vs unmeasured dead TLV strip differ");
}

/// Safe parallel IR Identical Code Folding (`strip::fold_identical`): folds address-not-taken identical functions
/// (modulo function-local branch targets and trailing `OP_NOP`s) while preserving `OP_FUNCADDR`-pinned pointer
/// identity (`p_a != p_b`).
#[test]
fn fold_identical_dedups_monomorphs_and_preserves_funcaddr_identity() {
    use concorde_codegen::strip::{Funcs, fold_identical};

    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 16, blocks: 32 }).unwrap();
    let write = m.import("_write");
    let msg = m.add_rodata(b"ok\n", 1);
    let main = m.declare_func();
    let f_a = m.declare_func();
    let f_b = m.declare_func();
    let f_c = m.declare_func();
    let p_a = m.declare_func();
    let p_b = m.declare_func();
    let diff = m.declare_func();
    m.entry_func = main.0;

    // 3 identical branchy functions (f_c also has trailing NOPs that must trim identically).
    for (f, trailing_nops) in [(f_a, 0usize), (f_b, 0), (f_c, 2)] {
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let x = b.param(TY_I64, 0);
        let one = b.konst_new(TY_I64, 1);
        let hit = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, x, one, hit);
        let v99 = b.konst_new(TY_I64, 99);
        b.ret_val(TY_I64, v99);
        b.place(hit);
        let v42 = b.konst_new(TY_I64, 42);
        b.ret_val(TY_I64, v42);
        for _ in 0..trailing_nops {
            b.op(OP_NOP, TY_I8, 0, 0, 0, 0);
        }
        b.finish();
    }
    // 2 identical functions whose addresses ARE taken via `OP_FUNCADDR` (must NOT fold).
    for f in [p_a, p_b] {
        let mut b = FuncBuilder::new(&mut m, f, 0);
        let v11 = b.konst_new(TY_I64, 11);
        b.ret_val(TY_I64, v11);
        b.finish();
    }
    // 1 distinct function.
    {
        let mut b = FuncBuilder::new(&mut m, diff, 0);
        let v7 = b.konst_new(TY_I64, 7);
        b.ret_val(TY_I64, v7);
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let trap = b.new_block();
        let k1 = b.konst_new(TY_I64, 1);
        let k0 = b.konst_new(TY_I64, 0);
        let r1 = b.call(f_a, &[(TY_I64, k1)], Some(TY_I64)).unwrap();
        let r2 = b.call(f_b, &[(TY_I64, k1)], Some(TY_I64)).unwrap();
        let r3 = b.call(f_c, &[(TY_I64, k0)], Some(TY_I64)).unwrap();
        let r4 = b.call(diff, &[], Some(TY_I64)).unwrap();
        let s12 = b.bin_new(OP_ADD, TY_I64, r1, r2);
        let s34 = b.bin_new(OP_ADD, TY_I64, r3, r4);
        let total = b.bin_new(OP_ADD, TY_I64, s12, s34);
        let want190 = b.konst_new(TY_I64, 190);
        let ok1 = b.new_block();
        b.jmp_cmp(OP_JMP_EQ, TY_I64, total, want190, ok1);
        b.br(trap);
        b.place(ok1);

        let pa = b.slot(TY_PTR);
        let pb = b.slot(TY_PTR);
        b.func_addr(pa, p_a);
        b.func_addr(pb, p_b);
        let ok2 = b.new_block();
        b.jmp_cmp(OP_JMP_NE, TY_I64, pa, pb, ok2);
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

    let mut plan = Funcs::reachable(&m);
    let folded = fold_identical(&mut m, &mut plan);
    assert_eq!(folded, 2, "expected f_b and f_c folded into f_a, keeping p_a and p_b distinct");
    assert_eq!(m.func_first_op.as_slice()[f_b.0 as usize], m.func_first_op.as_slice()[f_a.0 as usize]);
    assert_eq!(m.func_first_op.as_slice()[f_c.0 as usize], m.func_first_op.as_slice()[f_a.0 as usize]);
    assert_ne!(m.func_first_op.as_slice()[p_a.0 as usize], m.func_first_op.as_slice()[p_b.0 as usize]);
    m.strip_plan = Some(Box::new(plan));

    let strip = CpuBackend::new().dead_strip(true);
    let path = format!("{}/icf-strip", dir());
    let tm = strip.compile(&m, &path).unwrap();
    assert_eq!((tm.kept_funcs, tm.funcs), (5, 7));
    assert!(Command::new("codesign").args(["-v", "--strict", &path]).output().unwrap().status.success());
    assert_eq!(run(&path), (0, "ok\n".into()));
}

/// Whole-program Virtual Function Elimination (VFE) + `unwind::measure_fn_words_and_pads`:
/// uncalled `tk::DYN` vtable method slots (`>= 3`) are skipped in `strip::Funcs::reachable` and pruned from
/// `macho_fixups` (leaving their 8-byte slot zeroed), while drop glue (slot 0) and live virtual methods remain intact.
#[test]
fn vfe_strips_uncalled_vtable_methods_and_keeps_live_and_drop() {
    use concorde_codegen::ir::LPAD_CATCH;
    use concorde_codegen::strip::Funcs;
    use concorde_codegen::unwind::measure_fn_words_and_pads;

    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();
    let write = m.import("_write");
    let msg_drop = m.add_rodata(b"d", 1);
    let msg_live = m.add_rodata(b"l", 1);
    let msg_dead = m.add_rodata(b"x", 1);
    let main = m.declare_func();
    let drop_fn = m.declare_func();
    let live_meth = m.declare_func();
    let dead_meth = m.declare_func();
    m.entry_func = main.0;

    // 5-slot vtable: [slot 0 = drop_fn, slot 1 = size, slot 2 = align, slot 3 = live_meth, slot 4 = dead_meth].
    let vtable = m.add_data(&[0u8; 40], 8);
    m.add_reloc(vtable, RelocTarget::Func(drop_fn), 0);
    m.add_reloc(vtable + 24, RelocTarget::Func(live_meth), 0);
    m.add_reloc(vtable + 32, RelocTarget::Func(dead_meth), 0);
    m.data_items = vec![(vtable, 40)];
    m.vtable_method_relocs = vec![(vtable + 24, 0), (vtable + 32, 1)];

    for (f, msg) in [(drop_fn, msg_drop), (live_meth, msg_live), (dead_meth, msg_dead)] {
        let mut b = FuncBuilder::new(&mut m, f, 0);
        put(&mut b, write, msg);
        b.ret();
        b.finish();
    }
    let main_start = m.n_ops;
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let vt = b.slot(TY_PTR);
        let fp = b.slot(TY_PTR);
        b.global_addr(vt, false, vtable);
        b.load(TY_PTR, fp, vt, 0);
        b.call_ind(fp, &[], None);
        b.load(TY_PTR, fp, vt, 24);
        b.call_ind(fp, &[], None);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.finish();
    }
    let main_end = m.n_ops;

    // `measure_fn_words_and_pads` checks both non-pad and pad ops in one pass.
    let (w, pads) = measure_fn_words_and_pads(&m.ops()[main_start..main_end]);
    assert!(w > 0 && !pads, "expected positive word bound and no pads, got ({w}, {pads})");
    let pad_op = concorde_codegen::ir::Op { code: OP_CALL, ty: TY_I64, flags: 0, d: 0, a: 0, b: 1 | LPAD_CATCH };
    assert!(measure_fn_words_and_pads(&[pad_op]).1);

    let kept = |m: &ModuleBuf| {
        let fs = Funcs::reachable(m);
        let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
        ffo.iter().map(|&o| fs.live[fs.holder(o).unwrap()]).collect::<Vec<bool>>()
    };
    // VFE inactive (`virt_called` empty): all 4 functions kept.
    assert_eq!(kept(&m), vec![true, true, true, true]);

    // VFE active: method 0 (`live_meth`) called, method 1 (`dead_meth`) never called -> `dead_meth` stripped!
    m.virt_called = vec![true, false];
    assert_eq!(kept(&m), vec![true, true, true, false]);

    let strip = CpuBackend::new().dead_strip(true);
    let path = format!("{}/vfe-strip", dir());
    let tm = strip.compile(&m, &path).unwrap();
    assert_eq!((tm.kept_funcs, tm.funcs), (3, 4));
    assert!(Command::new("codesign").args(["-v", "--strict", &path]).output().unwrap().status.success());
    assert_eq!(run(&path), (0, "dl".into()));
}

/// Verifies `strip::walk`'s linear `item_rels` sweep handles non-item root relocations before, between, and after
/// `data_items`, reloc-free items, and chained item -> item -> func references identically.
#[test]
fn data_items_with_root_gaps_empty_items_and_chains_preserve_exact_reachability() {
    use concorde_codegen::strip::Funcs;

    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 16, blocks: 16 }).unwrap();
    let main = m.declare_func();
    let root_before_fn = m.declare_func();
    let root_gap_fn = m.declare_func();
    let root_after_fn = m.declare_func();
    let chained_live_fn = m.declare_func();
    let dead_item_fn = m.declare_func();
    m.entry_func = main.0;

    // Layout in `m.data`:
    //   [root_before: 8B] -> root_before_fn (outside `data_items`: always rooted)
    //   [item_empty:  8B] (no relocs)
    //   [item_live_a: 8B] -> item_live_b (reached from `main`)
    //   [root_gap:    8B] -> root_gap_fn (outside `data_items`: always rooted)
    //   [item_dead:   8B] -> dead_item_fn (unreachable!)
    //   [item_live_b: 8B] -> chained_live_fn (reached via item_live_a)
    //   [root_after:  8B] -> root_after_fn (outside `data_items`: always rooted)
    let root_before = m.add_data(&[0u8; 8], 8);
    let item_empty = m.add_data(&[0u8; 8], 8);
    let item_live_a = m.add_data(&[0u8; 8], 8);
    let root_gap = m.add_data(&[0u8; 8], 8);
    let item_dead = m.add_data(&[0u8; 8], 8);
    let item_live_b = m.add_data(&[0u8; 8], 8);
    let root_after = m.add_data(&[0u8; 8], 8);

    // Add relocations deliberately out of order to exercise sorting + two-pointer item sweep.
    m.add_reloc(root_after, RelocTarget::Func(root_after_fn), 0);
    m.add_reloc(item_dead, RelocTarget::Func(dead_item_fn), 0);
    m.add_reloc(item_live_b, RelocTarget::Func(chained_live_fn), 0);
    m.add_reloc(root_gap, RelocTarget::Func(root_gap_fn), 0);
    m.add_reloc(item_live_a, RelocTarget::Data(item_live_b), 0);
    m.add_reloc(root_before, RelocTarget::Func(root_before_fn), 0);

    m.data_items = vec![(item_empty, 8), (item_live_a, 8), (item_dead, 8), (item_live_b, 8)];

    for f in [root_before_fn, root_gap_fn, root_after_fn, chained_live_fn, dead_item_fn] {
        let mut b = FuncBuilder::new(&mut m, f, 0);
        b.ret();
        b.finish();
    }
    {
        let mut b = FuncBuilder::new(&mut m, main, 0);
        let p = b.slot(TY_PTR);
        b.global_addr(p, false, item_live_a);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.finish();
    }

    let fs = Funcs::reachable(&m);
    let is_live = |f: FuncId| fs.live[fs.of_id[f.0 as usize] as usize];
    assert!(is_live(main));
    assert!(is_live(root_before_fn));
    assert!(is_live(root_gap_fn));
    assert!(is_live(root_after_fn));
    assert!(is_live(chained_live_fn));
    assert!(!is_live(dead_item_fn));
    assert_eq!(fs.item_live, vec![false, true, false, true]);
}
