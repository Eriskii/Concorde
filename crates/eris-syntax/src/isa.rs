//! Instruction set of the parser machine, shared by the grammar assembler (`grammar`) and the shader (`parse.metal`).
//!
//! An instruction is two `u32` words:
//! `w0 = op | a << 8 | b << 20` (`a`, `b`: 12 bits each), `w1 = t | c << 20` (`t`: 20 bits, `c`: 12 bits).
//! Sets are 128-bit class bitmaps stored 4 words each; set 0 means "no check", set 1 is the set of all classes.

pub const OP_JMP: u8 = 1;
pub const OP_CALL: u8 = 2;
pub const OP_RET: u8 = 3;
/// `IF a [b [c]] -> t`: jump if class(pos) in set a, and (if b) class(next) in set b, and (if c) the one after in c.
pub const OP_IF: u8 = 4;
/// Same with the condition inverted.
pub const OP_IFN: u8 = 5;
/// Require class(pos) in set a and advance one terminal; otherwise a parse error at pos.
pub const OP_EXP: u8 = 6;
pub const OP_ADV: u8 = 7;
/// Open node of kind `a` at pos (push a frame).
pub const OP_OPEN: u8 = 8;
pub const OP_CLOSE: u8 = 9;
/// Leaf node of kind `a` over one terminal, payload = aux of the terminal's first token.
pub const OP_LEAF: u8 = 10;
/// Replace the kind of the innermost open node.
pub const OP_SETK: u8 = 11;
/// OR `t` into the flags (upper 16 bits of the head word) of the innermost open node.
pub const OP_FLAG: u8 = 12;
pub const OP_PAYTOK: u8 = 13;
pub const OP_PAYIMM: u8 = 14;
/// Payload = token index of the current terminal.
pub const OP_PAYPOS: u8 = 15;
/// Increment / publish a counter kept in the innermost node frame.
pub const OP_CNTINC: u8 = 16;
pub const OP_PAYCNT: u8 = 17;
/// Skip a whole delimited group starting at pos.
pub const OP_SKIPG: u8 = 18;
/// Skip an opaque expression: stops before a depth-0 token in set `a`, a closing delimiter or the end. `b & 1`:
/// track turbofish angle brackets so commas inside `::<A, B>` do not terminate.
pub const OP_SKIPX: u8 = 19;
/// Enter the delimited group at pos: the group's close becomes the end of input until `EXIT`.
pub const OP_ENTER: u8 = 20;
pub const OP_EXIT: u8 = 21;
pub const OP_TOEND: u8 = 22;
/// At `{`: if the group has at least `split_min` tokens, queue its contents as a new unit, skip it and jump to `t`.
pub const OP_SPAWN: u8 = 23;
pub const OP_ERR: u8 = 24;
/// Lookahead predicates: sub-operation in `a`, set in `b`, target `t`, bit 0 of `c` inverts.
pub const OP_IFX: u8 = 25;
/// Jump to `jt[a * 128 + class(pos)]`.
pub const OP_SWITCH: u8 = 26;
/// Fused attribute: `#[..]` or `#![..]` at pos becomes one leaf node of kind `a`; payload = symbol of the first
/// token inside the brackets; bit 0 of the flags marks an inner attribute.
pub const OP_ATTR: u8 = 27;
/// At the start of an item list: if it has at least `split_big` tokens, cut it at item boundaries (a depth-0 `;` or
/// `{..}` group followed by an item-start token) into chunks of about `chunk` tokens, queue each chunk as a unit,
/// consume the whole list and jump to `t`. Falls through when the list is small or has no boundary.
pub const OP_SPLITIF: u8 = 28;

pub const X_AFTER_PATH: u8 = 1;
pub const X_RANGE: u8 = 2;
pub const X_PIPE: u8 = 3;
pub const X_ASSOC: u8 = 4;
pub const X_SELF_PARAM: u8 = 5;
pub const X_VIS_PAREN: u8 = 6;
pub const X_AFTER_FOR: u8 = 7;

/// Well-known set ids the shader relies on.
pub const SET_NONE: u16 = 0;
pub const SET_ANY: u16 = 1;
pub const SET_PATHSEG: u16 = 2;
pub const SET_RANGE_OPS: u16 = 3;
/// Classes that can begin an item (used to pick chunk boundaries).
pub const SET_ITEM_START: u16 = 4;
pub const FIRST_USER_SET: u16 = 5;

/// Entry points of a unit.
pub const ENTRY_FILE: u32 = 0;
pub const ENTRY_ITEMS: u32 = 1;
/// Body units (phase 2): entry `ENTRY_BODY_BASE + (kind - FN_BODY)` for the opaque node kinds `FN_BODY..=CONST_ARG`.
/// Their start rules do not exist yet; the table of descriptors is already produced (`bodies`).
pub const ENTRY_BODY_BASE: u32 = 2;
pub const N_ENTRIES: usize = 8;

/// Error codes written instead of a pc.
pub const ERR_STACK: u32 = 0xFFFF_FF01;
pub const ERR_POOL: u32 = 0xFFFF_FF02;
pub const ERR_QUEUE: u32 = 0xFFFF_FF03;
pub const ERR_J: u32 = 0xFFFF_FF04;
pub const ERR_EMPTY_NODE: u32 = 0xFFFF_FF05;
pub const ERR_EOF_NODE: u32 = 0xFFFF_FF06;
pub const ERR_SKIPG: u32 = 0xFFFF_FF07;
pub const ERR_ENTER: u32 = 0xFFFF_FF08;
pub const ERR_EXIT: u32 = 0xFFFF_FF09;
pub const ERR_SKIPX: u32 = 0xFFFF_FF0A;
/// Instruction budget exhausted (a grammar bug): `ERR_FUEL | pc`.
pub const ERR_FUEL: u32 = 0xFFF0_0000;
pub const ERR_USER: u32 = 0xFFFF_0000;

/// Maximum number of nodes that may start at one token.
pub const MAX_J: u32 = 8;
/// Records per pool chunk.
pub const CHUNK: u32 = 16;

pub fn msl_defs() -> String {
    let mut s = String::new();
    let ops = [
        ("JMP", OP_JMP),
        ("CALL", OP_CALL),
        ("RET", OP_RET),
        ("IF", OP_IF),
        ("IFN", OP_IFN),
        ("EXP", OP_EXP),
        ("ADV", OP_ADV),
        ("OPEN", OP_OPEN),
        ("CLOSE", OP_CLOSE),
        ("LEAF", OP_LEAF),
        ("SETK", OP_SETK),
        ("FLAG", OP_FLAG),
        ("PAYTOK", OP_PAYTOK),
        ("PAYIMM", OP_PAYIMM),
        ("PAYPOS", OP_PAYPOS),
        ("CNTINC", OP_CNTINC),
        ("PAYCNT", OP_PAYCNT),
        ("SKIPG", OP_SKIPG),
        ("SKIPX", OP_SKIPX),
        ("ENTER", OP_ENTER),
        ("EXIT", OP_EXIT),
        ("TOEND", OP_TOEND),
        ("SPAWN", OP_SPAWN),
        ("ERR", OP_ERR),
        ("IFX", OP_IFX),
        ("SWITCH", OP_SWITCH),
        ("ATTR", OP_ATTR),
        ("SPLITIF", OP_SPLITIF),
    ];
    for (n, v) in ops {
        s.push_str(&format!("#define OP_{n} {v}u\n"));
    }
    let xs = [
        ("AFTER_PATH", X_AFTER_PATH),
        ("RANGE", X_RANGE),
        ("PIPE", X_PIPE),
        ("ASSOC", X_ASSOC),
        ("SELF_PARAM", X_SELF_PARAM),
        ("VIS_PAREN", X_VIS_PAREN),
        ("AFTER_FOR", X_AFTER_FOR),
    ];
    for (n, v) in xs {
        s.push_str(&format!("#define X_{n} {v}u\n"));
    }
    let errs = [
        ("STACK", ERR_STACK),
        ("POOL", ERR_POOL),
        ("QUEUE", ERR_QUEUE),
        ("J", ERR_J),
        ("EMPTY_NODE", ERR_EMPTY_NODE),
        ("EOF_NODE", ERR_EOF_NODE),
        ("SKIPG", ERR_SKIPG),
        ("ENTER", ERR_ENTER),
        ("EXIT", ERR_EXIT),
        ("SKIPX", ERR_SKIPX),
        ("FUEL", ERR_FUEL),
    ];
    for (n, v) in errs {
        s.push_str(&format!("#define ERR_{n} {v}u\n"));
    }
    s.push_str(&format!("#define SETID_PATHSEG {SET_PATHSEG}u\n#define SETID_RANGE_OPS {SET_RANGE_OPS}u\n#define SETID_ITEM_START {SET_ITEM_START}u\n"));
    s.push_str(&format!("#define ENTRY_FILE {ENTRY_FILE}u\n#define ENTRY_ITEMS {ENTRY_ITEMS}u\n"));
    s.push_str(&format!("#define MAX_J {MAX_J}u\n#define CHUNK {CHUNK}u\n"));
    s.push_str(&format!(
        "#define BODY_KIND_FIRST {}u\n#define BODY_KIND_LAST {}u\n#define ENTRY_BODY_BASE {ENTRY_BODY_BASE}u\n",
        crate::ast::FN_BODY,
        crate::ast::CONST_ARG
    ));
    s.push_str("#define CTL_QTAIL 0\n#define CTL_CHUNK 1\n#define CTL_OVERFLOW 2\n");
    s
}

pub fn enc(op: u8, a: u16, b: u16, t: u32, c: u16) -> [u32; 2] {
    debug_assert!(a < 4096 && b < 4096 && c < 4096 && t < (1 << 20));
    [op as u32 | (a as u32) << 8 | (b as u32) << 20, t | (c as u32) << 20]
}
