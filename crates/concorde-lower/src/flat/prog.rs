//! The flat program: what the CPU resolve walk (`build`) hands to emission (`twin`, `gpu`) for one function.
//!
//! A function is a run of instructions in `u32` words. Each instruction is one call of the lowerer's frame and value
//! helpers (`Fx::obj`, `ld`, `load_v`, `store_v`, `emit_call`, `emit_return`, ...), in the order the lowerer makes
//! them, with the types already resolved to what those helpers read of a layout (size, alignment, scalar class).
//! Operands name earlier instructions of the same function by index; every instruction has an entry in the function's
//! value table (`Desc`), empty when it makes no value. Emission allocates the slots and blocks, decides between the
//! helpers' alternatives on the actual operand descriptors (a frame slot, a far object, a pointer) and writes the ops.
//!
//! Encoding: a header word `opcode | len << 8` (`len` counts the header), then the operand words listed per opcode
//! below. `NONE` marks an absent operand.

pub const NONE: u32 = u32::MAX;
/// No scalar class (an aggregate).
pub const NO_SC: u32 = 0xFF;

/// Opcodes and their operand words.
pub mod op {
    /// `n, sret, irty[n]`: `FuncBuilder::params` of the IR types (`sret`: the first is the sret pointer).
    pub const PARAMS: u32 = 1;
    /// `k, abi`: the place of parameter slot `k` for `incoming` (`abi`: 0 zero-sized, 1/2 in registers, 3 by
    /// pointer).
    pub const PARAM_PL: u32 = 2;
    /// `begin_body`: jump to the init block, the body block starts.
    pub const BEGIN: u32 = 3;
    /// `size, align` -> place (`Fx::obj`).
    pub const OBJ: u32 = 4;
    /// `ty, lo, hi` -> scalar (`Fx::konst`, not 128-bit).
    pub const CONST: u32 = 5;
    /// `p, size, sc` -> value (`Fx::load_v`).
    pub const LOAD_V: u32 = 6;
    /// `dst, v, size` (`Fx::store_v`).
    pub const STORE_V: u32 = 7;
    /// `v, size, align` -> place (`Fx::v_place`).
    pub const V_PLACE: u32 = 8;
    /// `p` -> value: the address of the place, a fat pointer value with its metadata (`Adj::Borrow`).
    pub const BORROW: u32 = 9;
    /// `v, fat` -> place: the place a pointer value points to (`Fx::ptr_parts`).
    pub const DEREF: u32 = 10;
    /// `size, align, sc` -> value (`Fx::undef`).
    pub const UNDEF: u32 = 11;
    /// `fid, rsize, ralign, rsc, never, nargs, (v, size, align)[nargs]` -> value (`Fx::emit_call`, direct).
    pub const CALL: u32 = 12;
    /// `v (or NONE), rsize, ralign` (`Fx::emit_return` without drops).
    pub const RET: u32 = 13;
    /// -> the zero-sized value.
    pub const ZST: u32 = 14;
    /// A block allocated and never placed (an unlabeled block expression's end).
    pub const NEW_BLOCK: u32 = 15;
    /// `Fx::finish` up to the panic blocks: `Trap`, then a fresh block.
    pub const FIN_TRAP: u32 = 16;
    /// The rest of `Fx::finish`: the init block (zeroing drop flags), the far area, the frame size.
    pub const FIN_END: u32 = 17;
    // Micro-instructions: one `FuncBuilder` call each (`twin/micro.rs`).
    /// `code, ty, flags, d, a, b, mask`: one op; operand `d`/`a`/`b` names an instruction (its slot, or a block's id)
    /// when bit 0/1/2 of `mask` is set, else is the literal word.
    pub const OP: u32 = 18;
    /// `ty` -> scalar: a fresh slot (`FuncBuilder::slot`).
    pub const TMP: u32 = 19;
    /// `v, ty` -> scalar (`Fx::sc`).
    pub const SC: u32 = 20;
    /// `p, ty` -> scalar (`Fx::ld`).
    pub const LD: u32 = 21;
    /// `p, ty, v` (`Fx::st`).
    pub const ST: u32 = 22;
    /// -> a block, allocated (`new_block`).
    pub const BLK: u32 = 23;
    /// `b`: the block starts here (`place`).
    pub const PLACE: u32 = 24;
    /// -> a block, allocated and started here (`FuncBuilder::block`).
    pub const BLOCK: u32 = 25;
    /// `b`: `Br b`, then a fresh block (`Fx::goto`).
    pub const GOTO: u32 = 26;
    /// `b`: `Br b`, then `b` starts (`Fx::enter`).
    pub const ENTER: u32 = 27;
    /// `ty` -> scalar: an overflow pair's slot (`FuncBuilder::pair_slot`); its flag is `FLAG` of it.
    pub const PAIR: u32 = 28;
    /// `pair, ty` -> the pair's flag (`I8` at the slot plus the size of `ty`).
    pub const FLAG: u32 = 29;
    /// `v, from, to, signed` -> scalar (`Fx::int_conv` of `v`'s slot).
    pub const INT_CONV: u32 = 30;
    /// `off, rodata` -> scalar: a pointer to the data (or rodata) offset (`global_addr` into a fresh slot).
    pub const GADDR: u32 = 31;
    /// `p, off, keep_meta` -> place: `p.at(off)`, keeping the metadata when `keep_meta`.
    pub const FIELD: u32 = 32;
    /// `a, m` -> value: the fat pointer of address `a` and metadata `m` (`Fx::fat_v`).
    pub const FAT: u32 = 33;
    /// `p` -> scalar: the metadata slot of place `p` (a length or a vtable).
    pub const META: u32 = 34;
    /// `CALL`'s operands, the first naming the instruction that holds the function pointer (`Target::Indirect`).
    pub const CALL_IND: u32 = 35;
    pub const N: u32 = 36;
}

/// A value table entry: what `V`, `St` and `Pl` hold in the lowerer, with actual slots.
///
/// `w[0]`: tag (bits 0..2: `ZST`, `SC`, `PL`), scalar type (bits 4..8), base kind of a place (bits 8..10: `FR`,
/// `FAR`, `PTR`), whether it has metadata (bit 12). `w[1]`: the scalar's slot, or the place's base (frame offset,
/// far-area offset, pointer slot). `w[2]`: the place's offset. `w[3]`: its metadata slot.
pub type Desc = [u32; 4];

pub mod desc {
    /// No value, or a block (its id in `w[1]`).
    pub const EMPTY: u32 = 0;
    pub const ZST: u32 = 1;
    pub const SC: u32 = 2;
    pub const PL: u32 = 3;
    pub const FR: u32 = 0;
    pub const FAR: u32 = 1;
    pub const PTR: u32 = 2;
    pub const META: u32 = 1 << 12;
}

/// One function of a batch: where its program is, and its id in the shard's module.
#[derive(Clone, Copy, Debug, Default)]
pub struct FnIn {
    /// Words `lo..hi` of the batch's program.
    pub lo: u32,
    pub hi: u32,
    /// Instructions (the value table's length).
    pub n_instr: u32,
    /// The function's first value table entry in the batch's (the instructions of the functions before it).
    pub vals_lo: u32,
}

/// What emission makes of one function: its ops and blocks in the batch's output (`lo..lo + n` each), the code-size
/// bound of its ops, and a status (0 = fine).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FnOut {
    pub op_lo: u32,
    pub n_ops: u32,
    pub blk_lo: u32,
    pub n_blocks: u32,
    pub bound: u32,
    pub status: u32,
}

/// Status codes of emission (a non-zero status is a bug of the flat path: the build fails).
pub mod status {
    pub const OK: u32 = 0;
    pub const BAD_OPCODE: u32 = 1;
    pub const BAD_OPERAND: u32 = 2;
    pub const OUT_OF_REACH: u32 = 3;
    pub const OUT_ARGS: u32 = 4;
    pub const MISALIGNED_ARG: u32 = 5;
    pub const NO_SRET: u32 = 6;
    pub const COUNT_MISMATCH: u32 = 7;
    pub const FUEL: u32 = 8;
    pub const N: u32 = 9;
}

/// A batch of flat programs (one shard's, so far), as the walk appends them.
#[derive(Default)]
pub struct Prog {
    pub words: Vec<u32>,
    pub fns: Vec<FnIn>,
    /// The function being built: its first word and instruction count.
    cur_lo: u32,
    cur_n: u32,
}

impl Prog {
    pub fn begin(&mut self) {
        self.cur_lo = self.words.len() as u32;
        self.cur_n = 0;
    }

    /// Drops the function being built (the walk fell back to the lowerer).
    pub fn abandon(&mut self) {
        self.words.truncate(self.cur_lo as usize);
        self.cur_n = 0;
    }

    /// Ends the function being built; returns its index in the batch.
    pub fn end(&mut self) -> u32 {
        let vals_lo = self.fns.last().map_or(0, |f| f.vals_lo + f.n_instr);
        self.fns.push(FnIn { lo: self.cur_lo, hi: self.words.len() as u32, n_instr: self.cur_n, vals_lo });
        self.fns.len() as u32 - 1
    }

    /// Words of the function being built so far.
    pub fn cur_words(&self) -> u32 {
        self.words.len() as u32 - self.cur_lo
    }

    /// Value table entries of the batch (every function's instructions).
    pub fn n_vals(&self) -> u32 {
        self.fns.last().map_or(0, |f| f.vals_lo + f.n_instr)
    }

    /// Appends an instruction; returns its index (its value table entry).
    #[inline]
    pub fn ins(&mut self, opc: u32, operands: &[u32]) -> u32 {
        self.words.push(opc | ((operands.len() as u32 + 1) << 8));
        self.words.extend_from_slice(operands);
        self.cur_n += 1;
        self.cur_n - 1
    }

    /// Appends an instruction whose operands are a fixed part and a list.
    #[inline]
    pub fn ins2(&mut self, opc: u32, a: &[u32], b: &[u32]) -> u32 {
        self.words.push(opc | ((a.len() as u32 + b.len() as u32 + 1) << 8));
        self.words.extend_from_slice(a);
        self.words.extend_from_slice(b);
        self.cur_n += 1;
        self.cur_n - 1
    }

    pub fn n_instr(&self) -> u32 {
        self.cur_n
    }

    pub fn clear(&mut self) {
        self.words.clear();
        self.fns.clear();
        self.cur_lo = 0;
        self.cur_n = 0;
    }
}

/// A function's program, one instruction per line (`index: opcode operands`), for diagnostics.
pub fn show(words: &[u32]) -> String {
    let mut out = String::new();
    let (mut pc, mut i) = (0usize, 0);
    while pc < words.len() {
        let len = (words[pc] >> 8).max(1) as usize;
        let end = (pc + len).min(words.len());
        out.push_str(&format!("\n  {i}: op{} {:?}", words[pc] & 0xFF, &words[pc + 1..end]));
        pc = end;
        i += 1;
    }
    out
}
