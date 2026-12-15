//! Unwind tables (`IR.md`, "Unwinding") read back the way libunwind and std's personality read them: the compact
//! entry of each function, the LSDA of the one with landing pads, and its call sites. CPU back end only.

use concorde_codegen::cpu::CpuBackend;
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

/// Pairs of `u32`s of a table.
type Pairs = Vec<(u32, u32)>;

/// The second-level entries `(function offset, encoding)` and the LSDA index `(function offset, LSDA offset)`.
fn entries(b: &[u8]) -> (Pairs, Pairs) {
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
    let m = concorde_codegen::demos::landing_pads(&ctx).unwrap();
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

#[test]
fn callee_saved_x19_x22_compact_unwind_encodings() {
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::*;
    use concorde_codegen::unwind::{
        ENC_FRAME, ENC_FRAME_X19_X20, ENC_FRAME_X21_X22, ENC_FRAME_X23_X24, ENC_FRAME_X25_X26, ENC_FRAMELESS,
        ENC_LSDA, ENC_PERSONALITY1,
    };

    let ctx = MetalContext::empty().unwrap();
    let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 16, blocks: 32 }).unwrap();
    let pers = m.declare_func();
    let f_frameless = m.declare_func();
    let f_p1 = m.declare_func();
    let f_p1_big = m.declare_func();
    let f_p2_small = m.declare_func();
    let f_p2_big = m.declare_func();
    let f_p3_small = m.declare_func();
    let f_p3_big = m.declare_func();
    let f_p4_small = m.declare_func();
    let f_p4_big = m.declare_func();
    let f_p4_lsda = m.declare_func();
    m.entry_func = f_p4_lsda.0;
    m.set_personality(pers);

    // pers: normal ENC_FRAME
    {
        let mut b = FuncBuilder::new(&mut m, pers, 0);
        let rc = b.konst_new(TY_I32, 0);
        b.ret_val(TY_I32, rc);
        b.finish();
    }
    // f_frameless: sub = 4 -> ENC_FRAMELESS
    {
        let s = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_frameless, 0);
        b.op(OP_RET, TY_I8, 1, 0, 0, 0);
        b.finish();
        m.ops.as_mut_slice()[s].flags = 4;
        m.ops.as_mut_slice()[s].a = 0;
    }
    // f_p1 (TY_I64 sub 5) + f_p1_big (TY_PTR sub 3): coalesce into ONE ENC_FRAME | X19_X20 entry!
    for (f, ty, sub, extra) in [(f_p1, TY_I64, 5u16, 0u32), (f_p1_big, TY_PTR, 3u16, 4096u32)] {
        let s = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f, 0);
        if extra > 0 {
            let _ = b.slot_bytes(extra, 16);
        }
        b.op(OP_RET, TY_I8, 2, 0, 0, 0);
        b.finish();
        m.ops.as_mut_slice()[s].ty = ty;
        m.ops.as_mut_slice()[s].flags = sub;
        m.ops.as_mut_slice()[s].a += 16;
    }
    // f_p2_small (TY_I64 sub 6) + f_p2_big (TY_I64 sub 7): coalesce into ONE ENC_FRAME | X19_X20 | X21_X22 entry!
    for (f, sub, extra) in [(f_p2_small, 6u16, 0u32), (f_p2_big, 7u16, 4096u32)] {
        let s = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f, 0);
        if extra > 0 {
            let _ = b.slot_bytes(extra, 16);
        }
        b.op(OP_RET, TY_I8, 3, 0, 0, 0);
        b.finish();
        m.ops.as_mut_slice()[s].flags = sub;
        m.ops.as_mut_slice()[s].a += 32;
    }
    // f_p3_small (TY_PTR sub 5) + f_p3_big (TY_PTR sub 4): coalesce into ONE 3-pair X19..X24 entry!
    for (f, sub, extra) in [(f_p3_small, 5u16, 0u32), (f_p3_big, 4u16, 4096u32)] {
        let s = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f, 0);
        if extra > 0 {
            let _ = b.slot_bytes(extra, 16);
        }
        b.op(OP_RET, TY_I8, 4, 0, 0, 0);
        b.finish();
        m.ops.as_mut_slice()[s].ty = TY_PTR;
        m.ops.as_mut_slice()[s].flags = sub;
        m.ops.as_mut_slice()[s].a += 48;
    }
    // f_p4_small (TY_PTR sub 6) + f_p4_big (TY_PTR sub 7): coalesce into ONE 4-pair X19..X26 entry!
    for (f, sub, extra) in [(f_p4_small, 6u16, 0u32), (f_p4_big, 7u16, 4096u32)] {
        let s = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f, 0);
        if extra > 0 {
            let _ = b.slot_bytes(extra, 16);
        }
        b.op(OP_RET, TY_I8, 5, 0, 0, 0);
        b.finish();
        m.ops.as_mut_slice()[s].ty = TY_PTR;
        m.ops.as_mut_slice()[s].flags = sub;
        m.ops.as_mut_slice()[s].a += 64;
    }
    // f_p4_lsda: TY_PTR sub 6 + landing pad -> ENC_FRAME | X19..X26 | ENC_LSDA | ENC_PERSONALITY1
    {
        let s = m.n_ops;
        let mut b = FuncBuilder::new(&mut m, f_p4_lsda, 0);
        let pad = b.new_block();
        b.unwind = pad.0 + 1;
        b.call(f_p1, &[], None);
        b.unwind = 0;
        let rc = b.konst_new(TY_I32, 0);
        b.op(OP_RETI, TY_I32, 5, 0, rc, 0);
        b.place(pad);
        b.trap();
        b.finish();
        m.ops.as_mut_slice()[s].ty = TY_PTR;
        m.ops.as_mut_slice()[s].flags = 6;
        m.ops.as_mut_slice()[s].a += 64;
    }

    let (img, _) = CpuBackend::new().compile_bytes(&m, "unwind_x19").unwrap();
    let (ents, lsda) = entries(img.bytes());
    let encs: Vec<u32> = ents.iter().map(|e| e.1).collect();
    let p1 = ENC_FRAME | ENC_FRAME_X19_X20;
    let p2 = p1 | ENC_FRAME_X21_X22;
    let p3 = p2 | ENC_FRAME_X23_X24;
    let p4 = p3 | ENC_FRAME_X25_X26;
    assert_eq!(
        encs,
        vec![ENC_FRAME, ENC_FRAMELESS, p1, p2, p3, p4, p4 | ENC_LSDA | ENC_PERSONALITY1],
        "unexpected compact unwind encodings: {encs:x?}"
    );
    assert_eq!(lsda.len(), 1);
}
