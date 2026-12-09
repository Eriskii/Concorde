//! Atomic ops executed single-threaded: every (op, type, ordering) against a Rust model of the same operation.
//! (Cross-thread behavior is tested by `demos_mt`.) Memory cell role: a 16-aligned frame object reached by pointer.

use super::*;

const NARROW: [u8; 4] = [TY_I8, TY_I16, TY_I32, TY_I64];
const ORDS: [u16; 4] = [0, 1, 2, 3];

fn model(code: u8, ty: u8, old: u128, x: u128) -> u128 {
    let m = mask(ty);
    let r = match code {
        OP_ATOMIC_XCHG => x,
        OP_FETCH_ADD => old.wrapping_add(x),
        OP_FETCH_SUB => old.wrapping_sub(x),
        OP_FETCH_AND => old & x,
        OP_FETCH_OR => old | x,
        OP_FETCH_XOR => old ^ x,
        OP_FETCH_NAND => !(old & x),
        OP_FETCH_SMAX => {
            if sx(old, ty) >= sx(x, ty) {
                old
            } else {
                x
            }
        }
        OP_FETCH_SMIN => {
            if sx(old, ty) >= sx(x, ty) {
                x
            } else {
                old
            }
        }
        OP_FETCH_UMAX => old.max(x),
        OP_FETCH_UMIN => old.min(x),
        _ => unreachable!(),
    };
    r & m
}

const RMW: [(u8, &str); 11] = [
    (OP_ATOMIC_XCHG, "xchg"),
    (OP_FETCH_ADD, "add"),
    (OP_FETCH_SUB, "sub"),
    (OP_FETCH_AND, "and"),
    (OP_FETCH_OR, "or"),
    (OP_FETCH_XOR, "xor"),
    (OP_FETCH_NAND, "nand"),
    (OP_FETCH_SMAX, "smax"),
    (OP_FETCH_SMIN, "smin"),
    (OP_FETCH_UMAX, "umax"),
    (OP_FETCH_UMIN, "umin"),
];

struct Cell {
    p: Slot,
    rb: [Slot; 8],
    pair_in: Slot,
}

fn put_at(c: &mut Ck, ty: u8, slot: Slot, v: u128) {
    if ty == TY_I128 {
        c.b.konst(TY_I64, slot, v as u64);
        c.b.konst(TY_I64, slot + 8, (v >> 64) as u64);
    } else {
        c.b.konst(ty, slot, v as u64);
    }
}

fn set_cell(c: &mut Ck, cell: &Cell, ty: u8, v: u128) {
    let s = c.put(ty, 0, v);
    c.b.store(ty, cell.p, s, 0);
}

fn check_cell(c: &mut Ck, cell: &Cell, ty: u8, name: String, expect: u128) {
    let rb = cell.rb[ty as usize];
    c.b.load(ty, rb, cell.p, 0);
    c.check(name, ty, rb, expect & mask(ty));
}

fn rmw_tests(c: &mut Ck, cell: &Cell) {
    for ty in [TY_I8, TY_I16, TY_I32, TY_I64, TY_I128] {
        let vs = vals(ty);
        for (code, name) in RMW {
            for sub in ORDS {
                // Full cross product for seq_cst; a few pairs for the other orderings.
                let pairs: Vec<(u128, u128)> = if sub == 3 {
                    vs.iter().flat_map(|&a| vs.iter().map(move |&b| (a, b))).collect()
                } else {
                    (0..4).map(|i| (vs[(i * 3) % vs.len()], vs[(i * 5 + 1) % vs.len()])).collect()
                };
                for (init, x) in pairs {
                    set_cell(c, cell, ty, init);
                    let sx_ = c.put(ty, 1, x);
                    let d = c.s(ty, 2);
                    c.b.op(code, ty, sub, d, cell.p, sx_);
                    let tag = format!("{name} ty{ty} ord{sub} {init:#x} {x:#x}");
                    c.check(format!("{tag} old"), ty, d, init);
                    check_cell(c, cell, ty, format!("{tag} new"), model(code, ty, init, x));
                }
            }
        }
    }
}

fn cas_tests(c: &mut Ck, cell: &Cell) {
    for ty in [TY_I8, TY_I16, TY_I32, TY_I64, TY_I128] {
        let size = 1u32 << TY_LOG2[ty as usize];
        let vs = vals(ty);
        for sub in ORDS {
            for (i, &init) in vs.iter().enumerate() {
                for (j, &new) in vs.iter().enumerate() {
                    if sub != 3 && (i + j) % 4 != 0 {
                        continue;
                    }
                    for hit in [true, false] {
                        let exp = if hit { init } else { init ^ 1 } & mask(ty);
                        set_cell(c, cell, ty, init);
                        put_at(c, ty, cell.pair_in, exp);
                        put_at(c, ty, cell.pair_in + size, new);
                        let res = c.pair(ty);
                        c.b.op(OP_ATOMIC_CAS, ty, sub, res, cell.p, cell.pair_in);
                        let tag = format!("cas ty{ty} ord{sub} {init:#x} exp {exp:#x} new {new:#x}");
                        let old = c.s(ty, 2);
                        c.b.copy(ty, old, res);
                        c.check(format!("{tag} old"), ty, old, init);
                        let flag = c.s(TY_I8, 2);
                        c.b.op(OP_COPY, TY_I8, 0, flag, res + size, 0);
                        c.check(format!("{tag} flag"), TY_I8, flag, hit as u128);
                        check_cell(c, cell, ty, format!("{tag} mem"), if hit { new } else { init });
                    }
                }
            }
        }
    }
}

fn ldst_tests(c: &mut Ck, cell: &Cell) {
    for ty in [TY_I8, TY_I16, TY_I32, TY_I64, TY_PTR, TY_I128] {
        let ity = if ty == TY_PTR { TY_I64 } else { ty };
        for &v in &vals(ity) {
            for (ld, st) in [(0u16, 0u16), (1, 2), (3, 3), (0, 3), (1, 0)] {
                let s = c.put(ity, 1, v);
                c.b.op(OP_ATOMIC_STORE, ty, st, cell.p, s, 0);
                let d = c.s(ity, 2);
                c.b.op(OP_ATOMIC_LOAD, ty, ld, d, cell.p, 0);
                c.check(format!("atomic st{st}/ld{ld} ty{ty} {v:#x}"), ity, d, v);
                check_cell(c, cell, ity, format!("plain readback after atomic store ty{ty}"), v);
            }
        }
    }
    // fences: execution continues and memory is intact.
    set_cell(c, cell, TY_I64, 0x1234_5678_9ABC_DEF0);
    for sub in ORDS {
        c.b.op(OP_FENCE, TY_I8, sub, 0, 0, 0);
    }
    check_cell(c, cell, TY_I64, "after fences".into(), 0x1234_5678_9ABC_DEF0);
}

pub(super) fn atomic_group(c: &mut Ck, part: usize) {
    let buf = c.b.slot_bytes(32, 16);
    let pair_in = c.b.slot_bytes(48, 16);
    let p = c.b.slot(TY_PTR);
    c.b.frame_addr(p, buf);
    let mut rb = [0u32; 8];
    for ty in NARROW.into_iter().chain([TY_I128]) {
        rb[ty as usize] = c.b.slot(ty);
    }
    let cell = Cell { p, rb, pair_in };
    match part {
        0 => ldst_tests(c, &cell),
        1 => rmw_tests(c, &cell),
        _ => cas_tests(c, &cell),
    }
}
