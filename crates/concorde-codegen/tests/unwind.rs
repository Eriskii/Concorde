//! Unwind tables (`IR.md`, "Unwinding") read back the way libunwind and std's personality read them: the compact
//! entry of each function, the LSDA of the one with landing pads, and its call sites. CPU back end only.

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::cpu::CpuBackend;
use concorde_codegen::ir::{Caps, LPAD_CATCH, ModuleBuf};
use concorde_codegen::opcodes::*;
use concorde_gpu::MetalContext;

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

/// `(file offset, size)` of section `name` of `__TEXT`.
fn section(b: &[u8], name: &str) -> Option<(usize, usize)> {
    let ncmds = u32_at(b, 16) as usize;
    let mut lc = 32;
    for _ in 0..ncmds {
        let (cmd, size) = (u32_at(b, lc), u32_at(b, lc + 4) as usize);
        if cmd == 0x19 {
            let nsects = u32_at(b, lc + 64) as usize;
            for s in 0..nsects {
                let h = lc + 72 + 80 * s;
                let sect = std::str::from_utf8(&b[h..h + 16]).unwrap().trim_end_matches('\0');
                if sect == name {
                    let size = u64::from_le_bytes(b[h + 40..h + 48].try_into().unwrap()) as usize;
                    return Some((u32_at(b, h + 48) as usize, size));
                }
            }
        }
        lc += size;
    }
    None
}

fn uleb(b: &[u8], p: &mut usize) -> u64 {
    let (mut v, mut s) = (0u64, 0);
    loop {
        let x = b[*p];
        *p += 1;
        v |= ((x & 0x7F) as u64) << s;
        s += 7;
        if x & 0x80 == 0 {
            return v;
        }
    }
}

/// The second-level entries `(function offset, encoding)` and the LSDA index `(function offset, LSDA offset)`.
fn entries(b: &[u8]) -> (Vec<(u32, u32)>, Vec<(u32, u32)>) {
    let (ui, _) = section(b, "__unwind_info").expect("no __unwind_info");
    let (idx, n) = (u32_at(b, ui + 20) as usize, u32_at(b, ui + 24) as usize);
    let (mut ents, mut lsda) = (vec![], vec![]);
    for i in 0..n - 1 {
        let e = ui + idx + 12 * i;
        let page = ui + u32_at(b, e + 4) as usize;
        let (l0, l1) = (u32_at(b, e + 8) as usize, u32_at(b, e + 20) as usize);
        assert_eq!(u32_at(b, page), 2, "regular second-level page");
        let cnt = u16::from_le_bytes([b[page + 6], b[page + 7]]) as usize;
        for k in 0..cnt {
            ents.push((u32_at(b, page + 8 + 8 * k), u32_at(b, page + 12 + 8 * k)));
        }
        for o in (l0..l1).step_by(8) {
            lsda.push((u32_at(b, ui + o), u32_at(b, ui + o + 4)));
        }
    }
    (ents, lsda)
}

/// The call sites of the LSDA at file offset `p`: `(start, len, landing pad, action)`, offsets from the function.
fn call_sites(b: &[u8], mut p: usize) -> Vec<(u64, u64, u64, u64)> {
    assert_eq!(&b[p..p + 3], &[0xFF, 0xFF, 0x01], "lpstart omitted, no type table, uleb128 call sites");
    p += 3;
    let len = uleb(b, &mut p) as usize;
    let end = p + len;
    let mut v = vec![];
    while p < end {
        let (s, l, pad) = (uleb(b, &mut p), uleb(b, &mut p), uleb(b, &mut p));
        v.push((s, l, pad, uleb(b, &mut p)));
    }
    v
}

#[test]
fn landing_pads_in_the_tables() {
    let ctx = MetalContext::empty().unwrap();
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 16, blocks: 64 }).unwrap();
    let (pers, leaf, main, plain) = (m.declare_func(), m.declare_func(), m.declare_func(), m.declare_func());
    let resume = m.import("__Unwind_Resume");
    let empty = |m: &mut ModuleBuf, f| {
        let mut b = FuncBuilder::new(m, f, 0);
        b.ret();
        b.block();
        b.finish();
    };
    empty(&mut m, pers);
    empty(&mut m, leaf);
    // main: a call with a cleanup pad, one with a catching pad, one with none; the pads save x0 and resume.
    let mut b = FuncBuilder::new(&mut m, main, 0);
    let (cleanup, catch) = (b.new_block(), b.new_block());
    b.unwind = cleanup.0 + 1;
    b.call(leaf, &[], None);
    b.unwind = (catch.0 + 1) | LPAD_CATCH;
    b.call(leaf, &[], None);
    b.unwind = 0;
    b.call(leaf, &[], None);
    b.ret();
    for pad in [cleanup, catch] {
        b.place(pad);
        let exc = b.slot(TY_PTR);
        b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
        b.call_ext(resume, &[(TY_PTR, exc)], None);
        b.trap();
    }
    b.block();
    b.finish();
    empty(&mut m, plain);
    m.entry_func = main.0;
    m.set_personality(pers);

    let (img, _) = CpuBackend::new().compile_bytes(&m, "unwind").unwrap();
    let b = img.bytes();
    let (text, text_len) = section(b, "__text").unwrap();
    let (ents, lsda) = entries(b);
    // `pers` and `leaf` share an entry, `main` has its own with the LSDA flag and personality 1, `plain` follows.
    assert_eq!(ents.len(), 3, "{ents:x?}");
    assert_eq!(ents[0], (text as u32, 0x0400_0000));
    assert_eq!(ents[1].1, 0x5400_0000);
    assert_eq!(ents[2].1, 0x0400_0000);
    assert_eq!(lsda.len(), 1);
    assert_eq!(lsda[0].0, ents[1].0);
    let (f0, f1) = (ents[1].0 as usize, ents[2].0 as usize);
    assert!(f0 > text && f1 < text + text_len);
    // The `bl`s of main, and what the call-site table says about each return address - 1.
    let bls: Vec<usize> = (f0..f1).step_by(4).filter(|&o| u32_at(b, o) & 0xFC00_0000 == 0x9400_0000).collect();
    assert_eq!(bls.len(), 3);
    let sites = call_sites(b, lsda[0].1 as usize);
    let find = |o: usize| {
        let ip = (o + 4 - 1 - f0) as u64;
        sites.iter().find(|s| s.0 <= ip && ip < s.0 + s.1).copied().expect("call not covered")
    };
    let (a, c, n) = (find(bls[0]), find(bls[1]), find(bls[2]));
    assert!(a.2 != 0 && a.3 == 0, "cleanup pad: {a:?}");
    assert!(c.2 != 0 && c.3 == 1, "catching pad: {c:?}");
    assert!(n.2 == 0, "no pad: {n:?}");
    // Each pad starts by storing x0 (`str x0, [sp, #imm]`).
    for pad in [a.2, c.2] {
        assert_eq!(u32_at(b, f0 + pad as usize) & 0xFFC0_03FF, 0xF900_03E0, "pad at {pad:#x}");
    }
    // The `blr` of `_Unwind_Resume` is covered too, without a pad (the personality continues unwinding).
    let blrs: Vec<usize> = (f0..f1).step_by(4).filter(|&o| u32_at(b, o) & 0xFFFF_FC1F == 0xD63F_0000).collect();
    assert!(!blrs.is_empty());
    for o in blrs {
        assert_eq!(find(o).2, 0);
    }
}
