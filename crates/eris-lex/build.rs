//! Generates the Unicode class table used by the lexer shaders.
//!
//! Layout of `unicode_class.bin`: `u16 index[0x110000 >> 6]` (little endian), then 16-byte blocks of 64 two-bit
//! cells... see `shaders/lex_util.metal` for the lookup. Bit 0 of a cell is XID_Start, bit 1 is XID_Continue,
//! and the emoji property is stored in a second plane of the same shape appended after the first.

use std::collections::HashMap;
use std::path::PathBuf;

const CODE_POINTS: u32 = 0x110000;
const BLOCK: u32 = 64;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Cell value: bit 0 XID_Start, bit 1 XID_Continue, bit 2 emoji (for rustc_lexer's `is_emoji`).
    let cell = |cp: u32| -> u8 {
        let Some(c) = char::from_u32(cp) else { return 0 };
        let mut v = 0u8;
        if unicode_ident::is_xid_start(c) {
            v |= 1;
        }
        if unicode_ident::is_xid_continue(c) {
            v |= 2;
        }
        if !c.is_ascii() && unicode_properties::UnicodeEmoji::is_emoji_char(c) {
            v |= 4;
        }
        v
    };
    let mut blocks: Vec<[u8; BLOCK as usize]> = Vec::new();
    let mut seen: HashMap<[u8; BLOCK as usize], u16> = HashMap::new();
    let mut index: Vec<u16> = Vec::new();
    for b in 0..CODE_POINTS / BLOCK {
        let mut blk = [0u8; BLOCK as usize];
        for (i, slot) in blk.iter_mut().enumerate() {
            *slot = cell(b * BLOCK + i as u32);
        }
        let id = *seen.entry(blk).or_insert_with(|| {
            blocks.push(blk);
            (blocks.len() - 1) as u16
        });
        index.push(id);
    }
    // One byte per code point inside a block: simple and fast to look up; the unique blocks are few.
    let mut out = Vec::new();
    for i in &index {
        out.extend_from_slice(&i.to_le_bytes());
    }
    for blk in &blocks {
        out.extend_from_slice(blk);
    }
    let path = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("unicode_class.bin");
    std::fs::write(path, out).unwrap();
}
