//! Runs `SsaFn`s on made-up inputs, to find the pass that changes what a function does: [`differs`] runs the function
//! before and after a pass on the same inputs and compares what the outside can see. `CONCORDE_OPT_RUN=1` does that
//! after every pass on every function (`check.rs`); tests call it directly.
//!
//! The machine: every bit is defined or not (memory nobody wrote, the upper bits of a narrow argument). Stack slots
//! and heap blocks have bounds. All other memory is there as soon as the function reads it, with contents made from
//! the seed. Direct calls run the callee as it was lifted. What cannot be run (system calls, functions that were not
//! lifted) is an event: its name, its arguments and all memory written so far; it returns made-up values, may unwind,
//! and overwrites a byte behind each pointer it gets.
//!
//! The inputs: parameters the function reads or writes through are pointers, to objects of their own, to the same
//! object, equal, overlapping or null; the others are lengths from 0 to 67, the edges of every width, the end of
//! another parameter's object, or noise. Whatever a pass may take for granted beyond that has to be made true in
//! `Run::param` (today: nobody else has a pointer to the return buffer).
//!
//! An input on which the function has undefined behavior before the pass says nothing and is skipped. Otherwise the
//! function must do the same after the pass, and every bit that was defined must be defined and equal. It may not
//! write bytes it did not write before, nor touch memory outside the objects: an object is as large as what the
//! function before the pass touches of it, with these arguments and whatever contents of memory. What vector code may
//! do: read whole vectors around an object, up to the next multiple of 128 bytes; and write a byte's old
//! value back when the function reads that byte and really writes one on the same page of 4 KiB (other pages may be
//! read-only, so a quarter of the objects lie across the border of two).

use concorde_codegen::ir::{ModuleBuf, NativeFn, RelocTarget};
use concorde_cpu::FxMap;
use std::ops::Range;

use crate::ir::*;

mod a64;
pub use a64::unknown_words;

/// What passes may take for granted about a parameter because of its Rust type.
#[derive(Clone, Copy, Default)]
pub struct Known {
    /// Nobody else has a pointer to what it points to.
    pub own: bool,
    pub nonnull: bool,
    /// Nothing is written through it.
    pub readonly: bool,
    /// So many bytes behind it can be read at any time.
    pub deref: u32,
}

/// What callers of a function count on beyond the calling convention.
#[derive(Clone, Copy)]
pub struct Kept {
    /// Registers it leaves alone although it may overwrite them: bit `r` is `x{r}`.
    pub gpr: u32,
    /// The same for `v{r}`. (Of `v8` to `v15` the low half is always kept, the high half never.)
    pub fpr: u32,
    /// How many low bits of each integer result register can be set; the others are 0.
    pub results: [u8; 8],
}

impl Default for Kept {
    fn default() -> Self {
        Kept { gpr: 0, fpr: 0, results: [64; 8] }
    }
}

/// What machine code counts on: of the functions it calls directly, and what its own callers count on.
pub struct Promises<'a> {
    pub of: &'a dyn Fn(u32) -> Kept,
    pub own: Kept,
}

impl Promises<'_> {
    /// The calling convention.
    pub fn none() -> Promises<'static> {
        Promises { of: &|_| Kept::default(), own: Kept::default() }
    }
}

/// What the functions of a module refer to, as it was before the first pass.
#[derive(Default)]
pub struct World {
    pub fns: Vec<Option<SsaFn>>,
    pub imports: Vec<String>,
    pub rodata: Vec<u8>,
    pub data: Vec<u8>,
    /// Offset in `data` -> address.
    pub relocs: FxMap<u32, u64>,
    pub names: Vec<Box<str>>,
    /// Per function and register. Whoever gives passes such facts fills it in here, or true facts look like bugs.
    pub known: FxMap<(u32, u8), Known>,
}

impl World {
    pub fn new(m: &ModuleBuf, fns: Vec<Option<SsaFn>>) -> World {
        let relocs = m.relocs.iter().map(|r| {
            let to = match r.target {
                RelocTarget::Func(f) => FUNC + f.0 as u64 * 16,
                RelocTarget::Rodata(o) => RODATA + o as u64,
                RelocTarget::Data(o) => DATA + o as u64,
            };
            (r.at, to + r.addend as u64)
        });
        World {
            fns,
            imports: m.imports.clone(),
            rodata: m.rodata.clone(),
            data: m.data.clone(),
            relocs: relocs.collect(),
            names: m.names.clone(),
            known: FxMap::default(),
        }
    }
}

// The address space: bits 40.. say what an address is.
const RODATA: u64 = 1 << 40;
const DATA: u64 = 2 << 40;
const FUNC: u64 = 3 << 40;
/// Thread-local and imported statics, 64 KiB apart.
const STATICS: u64 = 4 << 40;
/// Heap blocks, 1 MiB apart.
const HEAP: u64 = 5 << 40;
/// Made-up memory.
const WILD: u64 = 6 << 40;
/// Stack arguments, 1 MiB per call.
const ARGS: u64 = 7 << 40;
/// Slots: 64 GiB per frame, 1 MiB per slot, the slot in the middle of it.
const STACK: u64 = 1 << 46;
const STACK_END: u64 = STACK << 1;
const SLOT_AT: u64 = 1 << 18;
/// Other places for all slots: in their mebibyte, with other numbers, in other frames. (Inlining changes all of these.)
/// Almost every bit that is 0 in one is 1 in the other, so that a mask does not leave both as they are.
const MOVED: [u64; 2] = [0x15 << 36 | 0x1555 << 20 | 0x5A5A0, 0x2A << 36 | 0x2AAA << 20 | 0x25A50];
const EXCEPTION: u64 = WILD + (1 << 39);
/// The return buffer of the function under test.
const RESULT: u64 = WILD + (1000 << 20) + (1 << 19);

/// Up to 128 bits, and which of them are not defined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct V {
    v: u128,
    u: u128,
}

fn mask(bits: u32) -> u128 {
    if bits >= 128 { !0 } else { (1 << bits) - 1 }
}

impl V {
    fn new(v: u128, bits: u32) -> V {
        V { v: v & mask(bits), u: 0 }
    }
    fn undef(bits: u32) -> V {
        V { v: 0, u: mask(bits) }
    }
    fn cut(self, bits: u32) -> V {
        V { v: self.v & mask(bits), u: self.u & mask(bits) }
    }
    fn sext(self, from: u32, to: u32) -> V {
        let s = |x: u128| ((x << (128 - from)) as i128 >> (128 - from)) as u128 & mask(to);
        V { v: s(self.v), u: s(self.u) }
    }
}

/// `memcpy` may copy a place onto itself, but not onto a part of itself.
fn apart(dst: u64, src: u64, len: u64) -> Res<()> {
    if dst != src && dst.abs_diff(src) < len { ub("memcpy of overlapping memory") } else { Ok(()) }
}

/// A 64-bit result: what is in the next register is not specified.
fn in_register(v: u64) -> V {
    V { v: v as u128, u: !mask(64) }
}

/// C functions count on narrow integers extended to 32 bits: with zeros, or their sign (`GprSext`).
fn extended(reg: AbiReg, ty: Ty, v: V, who: &str) -> Res<()> {
    let bits = ty.bits();
    if ty.is_float() || bits >= 32 {
        return Ok(());
    }
    let want = if matches!(reg, AbiReg::GprSext(_)) { v.cut(bits).sext(bits, 32) } else { v.cut(bits) };
    // (Undefined bits of the value itself are compared elsewhere.)
    if v.cut(bits).u == 0 && v.cut(32) != want {
        return ub(format!("{who} {ty:?} {:x?} in {reg:?} with something else than its extension above it", v.cut(32)));
    }
    Ok(())
}

fn is_stack(a: u64) -> bool {
    (STACK..STACK_END).contains(&a) || a >> 40 == ARGS >> 40
}

/// Whether `a` may stand where `b` stood: equal where `b` is defined. Which slot an address on the stack names is the
/// passes' business.
fn may_replace(b: V, a: V) -> bool {
    ((b.v ^ a.v) | a.u) & !b.u == 0 || (b.u | a.u == 0 && is_stack(b.v as u64) && is_stack(a.v as u64))
}

#[derive(Debug)]
enum Stop {
    /// Undefined behavior.
    Ub(String),
    /// Too long or too large.
    Fuel,
    /// Something this machine does not know.
    Unknown,
}

type Res<T> = Result<T, Stop>;

fn ub<T>(what: impl Into<String>) -> Res<T> {
    Err(Stop::Ub(what.into()))
}

#[derive(Debug)]
enum End {
    Return(Vec<(AbiReg, V)>),
    Unwind,
    /// `abort`, `exit`, a trap.
    Abort,
}

#[derive(Debug)]
struct Event {
    what: String,
    vals: Vec<V>,
    /// Per value: what lies in the slot it points to.
    slots: Vec<Option<Seen>>,
    /// Where the callee gets `vals`.
    regs: Vec<(AbiReg, Ty)>,
    /// All memory outside the stack that was written so far.
    mem: Vec<(u64, u64, u64)>,
}

/// Memory from an address to the end of its slot, and the same for every word of it.
#[derive(Debug)]
struct Seen {
    words: Vec<V>,
    behind: Vec<Option<Seen>>,
}

struct Frame {
    /// Where each slot's bytes start, in order.
    at: Vec<u32>,
    size: Vec<u32>,
    bytes: Vec<u8>,
    undef: Vec<u8>,
}

struct HeapBlock {
    size: u64,
    zeroed: bool,
    freed: bool,
}

/// The arguments of the function under test.
#[derive(Clone, Copy)]
enum Given {
    /// Bit `r`: register `r` is a pointer. The others are 1. (To find out which are.)
    Probe(u32),
    /// The same, with values from the seed.
    Seed(u32),
}

/// What memory was touched per object: from, to.
type Touched = FxMap<u64, (u64, u64)>;

/// A search may read whole vectors around an object, up to the next multiple of this (`vectorize/emit/search.rs`): such
/// a block lies in one page with a byte of the object, so the read cannot fail.
const BLOCK: u64 = 128;

struct Machine<'w> {
    world: &'w World,
    seed: u64,
    given: Given,
    /// Numbers the function compares with ([`words_of`]).
    words: &'w [u64],
    /// What made-up memory holds everywhere, instead of contents from the seed.
    fill: Option<u64>,
    /// Other contents of memory with the same arguments.
    other: u64,
    /// How far the slots are from where they usually are.
    moved: u64,
    touched: Touched,
    /// The same for vectors read from multiples of 16 (see [`BLOCK`]).
    vectors: Touched,
    /// The blocks of the function under test that ran.
    reached: Vec<bool>,
    fuel: u64,
    /// Written memory outside the stack, by address / 8: value, undefined bits, a bit for each byte written.
    mem: FxMap<u64, (u64, u64, u8)>,
    /// The slots of the running calls.
    frames: Vec<Frame>,
    heap: Vec<HeapBlock>,
    calls: u64,
    opaque: u64,
    events: Vec<Event>,
    /// Atomics are plain accesses: machine code does not say which were meant to be atomic.
    plain: bool,
    /// While machine code calls: its stack pointer.
    code_sp: Option<u64>,
    /// For machine code, which does not say what it passes either: `Event::regs` of the `SsaFn`.
    shapes: Vec<Vec<(AbiReg, Ty)>>,
}

fn hash(a: u64, b: u64) -> u64 {
    let mut x = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Object `k` of the made-up memory. Pointers go to its middle.
fn object(k: u64) -> u64 {
    WILD + (k << 20) + (1 << 19) - front(0, k)
}

/// The object of parameter `r`.
fn own(seed: u64, r: u64) -> u64 {
    WILD + ((PARAMS + r) << 20) + (1 << 19) - front(seed, PARAMS + r)
}

/// How many bytes of made-up object `k` lie in front of a page border, for a quarter of them. Behind it such an object
/// holds the same everywhere, so that a loop often finds something to change in front of the border only.
fn front(seed: u64, k: u64) -> u64 {
    let k = if k < PARAMS { k } else { hash(seed ^ 7, k) >> 8 };
    if k % 4 == 1 { [8, 24, 40, 56, 104, 200][(k / 4) as usize % 6] } else { 0 }
}

/// Objects behind the parameters that are pointers, from this one on; one more that several of them share.
const PARAMS: u64 = 300;
const SHARED: u64 = 320;

/// Element sizes.
const STEPS: [u64; 6] = [1, 2, 4, 8, 16, 24];

#[rustfmt::skip]
const EDGES: [u64; 20] = [
    0, 1, !0, !1, 63, 64, 127, 128, 255, 256, 0x7FFF, 0x8000, 0xFFFF, i32::MAX as u64, 1 << 31, u32::MAX as u64,
    1 << 32, i64::MAX as u64, 1 << 63, 0x8080_8080_8080_8080,
];

#[rustfmt::skip]
const FLOATS: [f64; 16] = [
    0.0, -0.0, 1.0, -1.0, -1.5, 0.1, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e300, 5e-324, 1e-40, 3e9,
    -2147483648.0, 9.3e18, 16777217.0,
];

/// A number: a length, an edge, noise.
fn number(h: u64) -> u64 {
    let r = h >> 8;
    match h % 16 {
        0..3 => r % 4,
        3..7 => r % 68,
        7..13 => EDGES[r as usize % EDGES.len()],
        13 => r % 1000,
        14 => 0u64.wrapping_sub(r % 68),
        _ => hash(h, 1),
    }
}

/// A word of made-up memory: small numbers, pointers to other objects, edges, floats, noise.
fn wild(h: u64) -> u64 {
    let r = h >> 8;
    let float = |k: u64| FLOATS[k as usize % FLOATS.len()];
    match h % 100 {
        0..40 => r % 9,
        40..68 => object(r % 256) + ((r >> 9) % 4) * 16,
        68..76 => number(r),
        76..80 => float(r).to_bits(),
        80..84 => (float(r) as f32).to_bits() as u64 | ((float(r >> 9) as f32).to_bits() as u64) << 32,
        84..92 => r & 0x0303_0303_0303_0303,
        92..95 => 0x0101_0101_0101_0101 * (r % 3),
        _ => hash(h, 1),
    }
}

impl<'w> Machine<'w> {
    fn new(world: &'w World, seed: u64, given: Given, words: &'w [u64], fuel: u64) -> Self {
        Machine {
            world,
            seed,
            given,
            words,
            fill: None,
            other: 0,
            moved: 0,
            touched: Touched::default(),
            vectors: Touched::default(),
            reached: vec![],
            fuel,
            mem: FxMap::default(),
            frames: vec![],
            heap: vec![],
            calls: 0,
            opaque: 0,
            events: vec![],
            plain: false,
            code_sp: None,
            shapes: vec![],
        }
    }

    /// What memory outside the stack holds at `addr / 8` before anyone writes it.
    fn first(&self, word: u64) -> (u64, u64) {
        let addr = word * 8;
        let image = |img: &[u8], base: u64| {
            let at = (addr - base) as usize;
            u64::from_le_bytes(std::array::from_fn(|k| img.get(at + k).copied().unwrap_or(0)))
        };
        match addr >> 40 {
            1 => (image(&self.world.rodata, RODATA), 0),
            2 => match self.world.relocs.get(&((addr - DATA) as u32)) {
                Some(&to) => (to, 0),
                None => (image(&self.world.data, DATA), 0),
            },
            5 if !self.heap.get((addr - HEAP) as usize >> 20).is_some_and(|b| b.zeroed) => (0, !0),
            7 if addr < ARGS + (1 << 20) => (self.stack_word((addr - ARGS) / 8), 0),
            7 => (0, !0),
            5 => (0, 0),
            4 => (self.wild(hash(self.seed, word)), 0),
            _ => (self.fill.unwrap_or_else(|| self.contents(word)), 0),
        }
    }

    /// Word `k` of the stack arguments of the function under test.
    fn stack_word(&self, k: u64) -> u64 {
        match hash(self.seed, 3 << 32 | k) {
            h if h.is_multiple_of(3) => self.number(h >> 2),
            h => self.wild(h),
        }
    }

    /// The contents of made-up memory. Some objects hold the same kind of thing everywhere.
    fn contents(&self, word: u64) -> u64 {
        let k = (word * 8 - WILD) >> 20;
        if front(self.seed, k) != 0 && word * 8 & 0xF_FFFF >= 1 << 19 {
            return if hash(self.seed ^ 6, k) % 4 == 0 { 0x4040_4040_4040_4040 } else { 0 };
        }
        let seed = self.seed ^ self.other << 40;
        let h = hash(seed, word);
        let before = wild(hash(seed, word.wrapping_sub(1)));
        match hash(seed ^ 5, word >> 17) % 16 {
            0 => 0,
            1 => h,
            2 | 3 => h % 9,
            4 => object((h >> 8) % 256),
            // Both ends of the address space.
            5 => (h >> 8) % 65 * STEPS[(h >> 20) as usize % 6] % 65,
            6 => (((h >> 8) % 4 + 1) * STEPS[(h >> 20) as usize % 6] % 65).wrapping_neg(),
            // The end of what the word before points to: slices as two pointers.
            _ if h % 16 == 9 && before >> 40 == WILD >> 40 => before + ((h >> 8) % 68) * STEPS[(h >> 20) as usize % 6],
            _ => self.wild(h),
        }
    }

    /// Now and then a number from the function: enum tags, limits, the impossible values that stand for `None`.
    fn own_word(&self, h: u64) -> Option<u64> {
        let r = hash(h, 11);
        if self.words.is_empty() || !r.is_multiple_of(4) {
            return None;
        }
        let w = self.words[(r >> 8) as usize % self.words.len()];
        Some(match (r >> 40) % 8 {
            0 => w.wrapping_sub(1),
            1 => w.wrapping_add(1),
            // A small one can be a field in the middle of a word.
            2 if w < 256 => w << 8,
            3 if w < 256 => w << 32,
            _ => w,
        })
    }

    fn wild(&self, h: u64) -> u64 {
        self.own_word(h).unwrap_or_else(|| wild(h))
    }

    fn number(&self, h: u64) -> u64 {
        self.own_word(h).unwrap_or_else(|| number(h))
    }

    /// The 16 bytes at `addr`.
    fn read_vec(&mut self, addr: u64) -> Res<V> {
        if !addr.is_multiple_of(16) {
            return self.read(addr, 16);
        }
        // (A multiple of 16 lies in one object, and so does the vector.)
        let before = self.touched.get(&(addr >> 20)).copied();
        let v = self.read(addr, 16)?;
        if addr >> 40 == WILD >> 40 {
            match before {
                Some(t) => self.touched.insert(addr >> 20, t),
                None => self.touched.remove(&(addr >> 20)),
            };
            let t = self.vectors.entry(addr >> 20).or_insert((addr, addr + 16));
            *t = (t.0.min(addr), t.1.max(addr + 16));
        }
        Ok(v)
    }

    /// All memory that was touched.
    fn everything(&mut self) -> Touched {
        let mut all = std::mem::take(&mut self.touched);
        for (o, (lo, hi)) in std::mem::take(&mut self.vectors) {
            let t = all.entry(o).or_insert((lo, hi));
            *t = (t.0.min(lo), t.1.max(hi));
        }
        all
    }

    fn touch(&mut self, addr: u64, len: u32) {
        let (mut from, end) = (addr, addr + len as u64);
        while from < end && from >> 40 == WILD >> 40 {
            // (An access may lie across two objects; a pass may split it there.)
            let to = end.min(((from >> 20) + 1) << 20);
            let t = self.touched.entry(from >> 20).or_insert((from, to));
            *t = (t.0.min(from), t.1.max(to));
            from = to;
        }
    }

    /// What memory outside the stack holds now at `addr / 8`.
    fn word(&self, word: u64) -> (u64, u64) {
        self.mem.get(&word).map_or_else(|| self.first(word), |w| (w.0, w.1))
    }

    fn slot(&self, addr: u64, len: u32) -> Res<(usize, usize)> {
        let at = addr.wrapping_sub(STACK + SLOT_AT + self.moved);
        let (frame, slot, off) = ((at >> 36) as usize, ((at >> 20) & 0xFFFF) as usize, at & 0xF_FFFF);
        let Some(f) = self.frames.get(frame) else { return ub("access to a frame that is gone") };
        match f.size.get(slot) {
            Some(&size) if off + len as u64 <= size as u64 => Ok((frame, f.at[slot] as usize + off as usize)),
            _ => ub("access outside a stack slot"),
        }
    }

    /// What someone outside can read through `p`, if that points to a slot; `deep` more pointers may be followed.
    fn seen(&self, p: V, deep: u32) -> Option<Seen> {
        if p.u & mask(64) != 0 || !(STACK..STACK_END).contains(&(p.v as u64)) {
            return None;
        }
        let (frame, at) = self.slot(p.v as u64, 0).ok()?;
        let f = &self.frames[frame];
        let next = f.at.iter().map(|&start| start as usize).find(|&start| start > at);
        let end = next.unwrap_or(f.bytes.len()).min(at + 512);
        let words: Vec<V> = (at..end)
            .step_by(8)
            .map(|w| {
                (0..8).fold(V::default(), |all, k| {
                    let (v, u) = if w + k < end { (f.bytes[w + k], f.undef[w + k]) } else { (0, 0xFF) };
                    V { v: all.v | (v as u128) << (8 * k), u: all.u | (u as u128) << (8 * k) }
                })
            })
            .collect();
        let behind = words.iter().map(|&w| if deep == 0 { None } else { self.seen(w, deep - 1) }).collect();
        Some(Seen { words, behind })
    }

    fn check(&self, addr: u64, len: u32, write: bool) -> Res<()> {
        let end = addr.wrapping_add(len as u64);
        let ok = match addr >> 40 {
            1 => !write && end <= RODATA + self.world.rodata.len() as u64,
            2 => end <= DATA + self.world.data.len() as u64,
            5 => {
                let at = addr - HEAP;
                self.heap.get(at as usize >> 20).is_some_and(|b| !b.freed && (at & 0xF_FFFF) + len as u64 <= b.size)
            }
            4 | 6 | 7 => true,
            _ => false,
        };
        if ok { Ok(()) } else { ub(format!("{} of {len} bytes at {addr:#x}", if write { "write" } else { "read" })) }
    }

    fn read(&mut self, addr: u64, len: u32) -> Res<V> {
        let mut out = V::default();
        if (STACK..STACK_END).contains(&addr) {
            let (f, at) = self.slot(addr, len)?;
            let f = &self.frames[f];
            for k in 0..len as usize {
                out.v |= (f.bytes[at + k] as u128) << (8 * k);
                out.u |= (f.undef[at + k] as u128) << (8 * k);
            }
            return Ok(out);
        }
        self.check(addr, len, false)?;
        self.touch(addr, len);
        let mut done = 0;
        while done < len {
            let a = addr + done as u64;
            let (v, u) = self.word(a >> 3);
            let (skip, n) = ((a & 7) as u32, (8 - (a & 7) as u32).min(len - done));
            out.v |= ((v >> (8 * skip)) as u128 & mask(8 * n)) << (8 * done);
            out.u |= ((u >> (8 * skip)) as u128 & mask(8 * n)) << (8 * done);
            done += n;
        }
        Ok(out)
    }

    fn write(&mut self, addr: u64, len: u32, val: V) -> Res<()> {
        if (STACK..STACK_END).contains(&addr) {
            let (f, at) = self.slot(addr, len)?;
            let f = &mut self.frames[f];
            for k in 0..len as usize {
                f.bytes[at + k] = (val.v >> (8 * k)) as u8;
                f.undef[at + k] = (val.u >> (8 * k)) as u8;
            }
            return Ok(());
        }
        self.check(addr, len, true)?;
        self.touch(addr, len);
        let mut done = 0;
        while done < len {
            let a = addr + done as u64;
            let old = self.word(a >> 3);
            let (skip, n) = ((a & 7) as u32, (8 - (a & 7) as u32).min(len - done));
            let m = (mask(8 * n) as u64) << (8 * skip);
            let put = |old: u64, new: u128| (old & !m) | (((new >> (8 * done)) as u64) << (8 * skip) & m);
            let bytes = self.mem.get(&(a >> 3)).map_or(0, |w| w.2) | (mask(n) as u8) << skip;
            self.mem.insert(a >> 3, (put(old.0, val.v), put(old.1, val.u), bytes));
            done += n;
        }
        Ok(())
    }

    fn copy(&mut self, dst: u64, src: u64, len: u64) -> Res<()> {
        if len > 1 << 14 {
            return Err(Stop::Fuel);
        }
        self.fuel = self.fuel.saturating_sub(len / 16);
        let mut all = vec![];
        for k in 0..len.div_ceil(16) {
            all.push(self.read(src.wrapping_add(16 * k), (len - 16 * k).min(16) as u32)?);
        }
        for (k, v) in all.into_iter().enumerate() {
            let k = k as u64;
            self.write(dst.wrapping_add(16 * k), (len - 16 * k).min(16) as u32, v)?;
        }
        Ok(())
    }

    fn event(&mut self, what: String, vals: Vec<V>, everything: bool) -> Res<()> {
        if self.events.len() >= 40 {
            return Err(Stop::Fuel);
        }
        let mut mem = vec![];
        if everything {
            mem = self
                .mem
                .iter()
                .map(|(&a, &(v, u, _))| (a, v, u))
                .filter(|x| shared(x.0) && x.0 >> 17 != RESULT >> 20)
                .collect();
            mem.sort_unstable();
        }
        let slots = vals.iter().map(|&v| if everything { self.seen(v, 2) } else { None }).collect();
        self.events.push(Event { what, vals, slots, regs: vec![], mem });
        Ok(())
    }

    /// Something outside runs: an import, a function that was not lifted (`callee`).
    fn outside(
        &mut self,
        what: String,
        args: &[(AbiReg, Ty, V)],
        unwinds: Option<bool>,
        callee: Option<u32>,
    ) -> Res<End> {
        let n = self.opaque;
        self.opaque += 1;
        let h = hash(self.seed ^ 77, n);
        let shaped;
        let args = match self.code_sp {
            Some(sp) => {
                shaped = self.shaped(&what, args, sp, callee.is_some())?;
                &shaped[..]
            }
            None => args,
        };
        self.event(what, args.iter().map(|&(.., v)| v).collect(), true)?;
        if let Some(e) = self.events.last_mut() {
            e.regs = args.iter().map(|&(reg, ty, _)| (reg, ty)).collect();
        }
        for (k, &(reg, ty, v)) in args.iter().enumerate() {
            let a = v.v as u64;
            if let (Some(f), AbiReg::Gpr(r)) = (callee, reg)
                && self.world.known.get(&(f, r)).is_some_and(|k| k.readonly)
            {
                continue;
            }
            if ty.is_64() && v.u == 0 && (is_stack(a) || matches!(a >> 40, 5 | 6)) && self.read(a, 1).is_ok() {
                self.write(a, 1, V::new(hash(h, k as u64) as u128, 8))?;
            }
        }
        if unwinds.unwrap_or(h.is_multiple_of(4)) {
            return Ok(End::Unwind);
        }
        let gpr = [0, 1].map(|r| (AbiReg::Gpr(r), in_register(self.wild(hash(h, 100 + r as u64)))));
        let reg = |r: u8| wild(hash(h, 100 + r as u64)) as u128;
        Ok(End::Return(gpr.into_iter().chain((0..4).map(|r| (AbiReg::Fpr(r), V::new(reg(r), 64)))).collect()))
    }

    /// The registers of a call by machine code, as the same call of the `SsaFn` gave its arguments.
    fn shaped(&mut self, what: &str, args: &[(AbiReg, Ty, V)], sp: u64, ours: bool) -> Res<Vec<(AbiReg, Ty, V)>> {
        let Some(shape) = self.shapes.get(self.events.len()).cloned() else { return Ok(args.to_vec()) };
        let find = |r: AbiReg| args.iter().find(|a| a.0 == r).map_or(V::undef(128), |a| a.2);
        let mut out = vec![];
        for (reg, ty) in shape {
            let v = match reg {
                AbiReg::Gpr(r) | AbiReg::GprSext(r) => {
                    let (lo, hi) = (find(AbiReg::Gpr(r)).cut(64), find(AbiReg::Gpr(r + 1)).cut(64));
                    let v = V { v: lo.v | hi.v << 64, u: lo.u | hi.u << 64 };
                    // (Functions of the program ignore what is above.)
                    if !ours {
                        extended(reg, ty, v, &format!("`{what}` gets"))?;
                    }
                    v
                }
                AbiReg::Fpr(_) => find(reg),
                AbiReg::Stack { off, .. } => self.read(sp + off as u64, ty.bytes())?,
            };
            out.push((reg, ty, v.cut(ty.bits())));
        }
        Ok(out)
    }

    /// A call through a pointer.
    fn pointer(&mut self, to: V, args: Vec<(AbiReg, Ty, V)>) -> Res<End> {
        let a = to.v as u64;
        if to.u & mask(64) != 0 || a < 4096 {
            return ub("call of an undefined or null function");
        }
        match a >> 40 {
            3 if a & 15 == 0 && ((a - FUNC) >> 4) < self.world.fns.len() as u64 => {
                self.call(((a - FUNC) >> 4) as u32, args)
            }
            6 => {
                // (So that `pointers` finds the parameters that are only called.)
                self.touch(a, 1);
                self.outside(format!("a function pointer {a:#x}"), &args, None, None)
            }
            _ => ub("call of something that is no function"),
        }
    }

    /// A call of an imported function.
    fn import(&mut self, id: u32, args: &[(AbiReg, Ty, V)]) -> Res<End> {
        let name = self.world.imports.get(id as usize).map_or("?", |s| s.as_str());
        let arg = |r: u8| -> Res<u64> {
            match args.iter().find(|a| matches!(a.0, AbiReg::Gpr(q) | AbiReg::GprSext(q) if q == r)) {
                Some(&(.., v)) if v.u == 0 => Ok(v.v as u64),
                _ => ub(format!("argument {r} of {name} is not defined")),
            }
        };
        let byte = || match args.iter().find(|a| matches!(a.0, AbiReg::Gpr(1) | AbiReg::GprSext(1))) {
            Some(&(.., v)) if v.cut(8).u == 0 => Ok(v.v as u8),
            _ => ub("the byte of memset is not defined"),
        };
        let ret = |v: u64| Ok(End::Return(vec![(AbiReg::Gpr(0), in_register(v))]));
        match name.trim_start_matches('_') {
            "memcpy" | "memmove" => {
                if name.ends_with("memcpy") {
                    apart(arg(0)?, arg(1)?, arg(2)?)?;
                }
                self.copy(arg(0)?, arg(1)?, arg(2)?)?;
                ret(arg(0)?)
            }
            "memset" | "bzero" => {
                let (byte, len) = if name.ends_with("memset") { (byte()?, arg(2)?) } else { (0, arg(1)?) };
                if len > 1 << 14 {
                    return Err(Stop::Fuel);
                }
                for k in 0..len {
                    self.write(arg(0)?.wrapping_add(k), 1, V::new(byte as u128, 8))?;
                }
                ret(arg(0)?)
            }
            "memcmp" | "bcmp" => {
                let mut r = 0i32;
                for k in 0..arg(2)? {
                    self.burn(1)?;
                    let (a, b) = (self.read(arg(0)?.wrapping_add(k), 1)?, self.read(arg(1)?.wrapping_add(k), 1)?);
                    if a.u | b.u != 0 {
                        return ub("memcmp of undefined bytes");
                    }
                    if a.v != b.v {
                        r = if a.v < b.v { -1 } else { 1 };
                        break;
                    }
                }
                ret(r as u32 as u64)
            }
            "strlen" => {
                for k in 0.. {
                    self.burn(1)?;
                    let c = self.read(arg(0)?.wrapping_add(k), 1)?;
                    if c.u != 0 {
                        return ub("strlen of undefined bytes");
                    }
                    if c.v == 0 {
                        return ret(k);
                    }
                }
                unreachable!()
            }
            "malloc" => ret(self.alloc(arg(0)?, false)?),
            "calloc" => ret(self.alloc(arg(0)?.saturating_mul(arg(1)?), true)?),
            "posix_memalign" => {
                let p = self.alloc(arg(2)?, false)?;
                self.write(arg(0)?, 8, V::new(p as u128, 64))?;
                ret(0)
            }
            "realloc" => {
                let (old, size) = (arg(0)?, arg(1)?);
                let new = self.alloc(size, false)?;
                if new != 0 && old != 0 {
                    let had = self.block(old)?.size;
                    self.copy(new, old, had.min(size))?;
                    self.block(old)?.freed = true;
                }
                ret(new)
            }
            "free" => {
                let p = arg(0)?;
                if p != 0 {
                    self.block(p)?.freed = true;
                }
                ret(0)
            }
            "abort" | "exit" => {
                self.event(name.into(), vec![], true)?;
                Ok(End::Abort)
            }
            "Unwind_Resume" => Ok(End::Unwind),
            "Unwind_RaiseException" => self.outside(name.into(), &[], Some(true), None),
            _ => {
                let quiet = crate::attrs::classify_ext_import(name).is_nounwind();
                self.outside(name.into(), args, quiet.then_some(false), None)
            }
        }
    }

    /// The live heap block that starts at `p`.
    fn block(&mut self, p: u64) -> Res<&mut HeapBlock> {
        match self.heap.get_mut(p.wrapping_sub(HEAP) as usize >> 20) {
            Some(b) if p & 0xF_FFFF == 0 && !b.freed => Ok(b),
            _ => ub("free of something that is no heap block"),
        }
    }

    fn alloc(&mut self, size: u64, zeroed: bool) -> Res<u64> {
        if size > 1 << 19 {
            return Ok(0);
        }
        if self.heap.len() > 1000 {
            return Err(Stop::Fuel);
        }
        self.heap.push(HeapBlock { size, zeroed, freed: false });
        Ok(HEAP + ((self.heap.len() as u64 - 1) << 20))
    }

    fn burn(&mut self, n: u64) -> Res<()> {
        if self.fuel < n {
            return Err(Stop::Fuel);
        }
        self.fuel -= n;
        Ok(())
    }

    fn call(&mut self, target: u32, args: Vec<(AbiReg, Ty, V)>) -> Res<End> {
        let world = self.world;
        let name = world.names.get(target as usize).map_or("", |s| &**s);
        // Every panic ends in one of these; the machinery behind them is long and prints.
        if name.contains("9panic_fmt") || name.contains("rust_panic_with_hook") {
            return self.outside("panic".into(), &[], Some(true), None);
        }
        if name.contains("panic_nounwind") || name.contains("panic_cannot_unwind") || name.contains("panic_in_cleanup")
        {
            self.event("abort".into(), vec![], true)?;
            return Ok(End::Abort);
        }
        if name.ends_with("21unreachable_unchecked") {
            return ub("unreachable_unchecked");
        }
        match world.fns.get(target as usize) {
            Some(Some(f)) => self.run(f, Some(args)),
            _ => self.outside(format!("fn {target}"), &args, None, Some(target)),
        }
    }

    /// Runs `f`; without `args`, on made-up ones.
    fn run(&mut self, f: &SsaFn, args: Option<Vec<(AbiReg, Ty, V)>>) -> Res<End> {
        self.code_sp = None;
        let depth = self.frames.len();
        if depth >= 24 || f.slots.len() > 0xFFFF {
            return Err(Stop::Fuel);
        }
        let mut frame = Frame { at: vec![], size: vec![], bytes: vec![], undef: vec![] };
        let mut n = 0u32;
        for s in &f.slots {
            let size = if s.dead { 0 } else { s.size };
            if size > 1 << 18 || n > 1 << 20 {
                return Err(Stop::Fuel);
            }
            frame.at.push(n);
            frame.size.push(size);
            n += size;
        }
        frame.bytes = vec![0xAA; n as usize];
        frame.undef = vec![0xFF; n as usize];
        let stack_args = ARGS + (self.calls << 20);
        self.calls += 1;
        self.frames.push(frame);
        if let Some(args) = &args {
            for &(reg, ty, v) in args {
                if let AbiReg::Stack { off, .. } = reg {
                    self.write(stack_args + off as u64, ty.bytes(), v)?;
                }
            }
        }
        let end =
            Run { m: self, f, args, stack_args, frame: STACK + ((depth as u64) << 36), block: BlockId::ENTRY }.go();
        self.frames.pop();
        end
    }
}

struct Run<'a, 'w> {
    m: &'a mut Machine<'w>,
    f: &'a SsaFn,
    args: Option<Vec<(AbiReg, Ty, V)>>,
    stack_args: u64,
    frame: u64,
    /// The block that runs.
    block: BlockId,
}

/// What a call hands back to its block.
enum Then {
    Go,
    To(BlockId),
    End(End),
}

impl Run<'_, '_> {
    fn go(mut self) -> Res<End> {
        let f = self.f;
        // (A value nobody has computed is undefined, not 0: that is what a use its definition does not reach gets.)
        let mut vals = vec![V::undef(128); f.val_ty.len()];
        let any_nonnull = !f.nonnull.is_empty();
        let (mut at, mut from) = (BlockId::ENTRY, BlockId::INVALID);
        let mut moves = vec![];
        'blocks: loop {
            let b = &f.blocks[at.index()];
            self.block = at;
            self.m.burn(1)?;
            if self.args.is_none() {
                self.m.reached.resize(f.blocks.len(), false);
                self.m.reached[at.index()] = true;
            }
            moves.clear();
            for p in &b.phis {
                match p.args.iter().find(|a| a.0 == from) {
                    Some(&(_, v)) => moves.push((p.dst, vals[v.index()])),
                    None => return ub(format!("a phi of bb{} has no argument for bb{}", at.0, from.0)),
                }
            }
            for &(d, v) in &moves {
                vals[d.index()] = v;
            }
            for inst in &b.insts {
                self.m.burn(1)?;
                match self.step(inst, &mut vals)? {
                    Then::Go if !any_nonnull => {}
                    Then::Go => {
                        let mut zero = None;
                        inst.for_each_def(|v| {
                            if f.nonnull.contains(v) && vals[v.index()].v == 0 {
                                zero = Some(v);
                            }
                        });
                        if let Some(v) = zero {
                            return ub(format!("v{} is 0, which its Rust type does not allow", v.0));
                        }
                    }
                    Then::To(pad) => {
                        (from, at) = (at, pad);
                        continue 'blocks;
                    }
                    Then::End(e) => return Ok(e),
                }
            }
            let test = |c: V, a: BlockId, b: BlockId| match (c.v != 0, c.u != 0) {
                (_, true) if a != b => ub("branch on an undefined value"),
                (t, _) => Ok(if t { a } else { b }),
            };
            from = at;
            at = match &b.term {
                Terminator::Jump(b) => *b,
                Terminator::BrIf { cond, then_bb, else_bb } => {
                    let bits = f.val_ty(*cond).bits();
                    test(icmp(ICmpOp::Ne, bits, vals[cond.index()], V::default()), *then_bb, *else_bb)?
                }
                Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                    test(icmp(*op, ty.bits(), vals[lhs.index()], vals[rhs.index()]), *then_bb, *else_bb)?
                }
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                    test(icmp(*op, ty.bits(), vals[lhs.index()], imm_of(*ty, *imm)), *then_bb, *else_bb)?
                }
                Terminator::Switch { val, ty, default, cases } => {
                    let v = vals[val.index()].cut(ty.bits());
                    if v.u != 0 {
                        return ub("switch on an undefined value");
                    }
                    cases.iter().find(|c| V::new(c.0 as u128, ty.bits().min(64)).v == v.v).map_or(*default, |c| c.1)
                }
                Terminator::Ret(vs) => {
                    // (The rest of the register is not specified.)
                    let of = |ty: Ty, v: V| V { v: v.cut(ty.bits()).v, u: v.u | !mask(ty.bits()) };
                    return Ok(End::Return(vs.iter().map(|&(r, ty, v)| (r, of(ty, vals[v.index()]))).collect()));
                }
                Terminator::TailCall { target, args } => {
                    return self.target(*target, args, &vals);
                }
                Terminator::Trap => return Ok(End::Abort),
                Terminator::Unreachable => return ub("the end of the unreachable"),
            };
        }
    }

    fn target(&mut self, target: CallTarget, args: &[(AbiReg, Ty, Val)], vals: &[V]) -> Res<End> {
        let args: Vec<_> = args.iter().map(|&(r, ty, v)| (r, ty, vals[v.index()].cut(ty.bits()))).collect();
        match target {
            CallTarget::Direct(id) => self.m.call(id, args),
            CallTarget::Ext(id) => self.m.import(id, &args),
            CallTarget::Indirect(v) => self.m.pointer(vals[v.index()], args),
        }
    }

    /// The value of a register at the entry of the function.
    fn param(&mut self, reg: AbiReg, ty: Ty) -> Res<V> {
        let bits = ty.bits();
        let Some(args) = &self.args else {
            let v = match reg {
                // The return buffer is the caller's, and nobody else has it.
                AbiReg::Gpr(_)
                    if self.f.has_sret && ty.is_64() && self.f.params.first().is_some_and(|p| p.0 == reg) =>
                {
                    RESULT as u128
                }
                AbiReg::Gpr(r) | AbiReg::GprSext(r) => self.gpr(r) as u128,
                AbiReg::Fpr(r) => {
                    let x = FLOATS[hash(self.m.seed, 2 << 32 | r as u64) as usize % FLOATS.len()];
                    if ty == Ty::F32 { (x as f32).to_bits() as u128 } else { x.to_bits() as u128 }
                }
                AbiReg::Stack { off, .. } => {
                    let word = |k: u64| self.m.stack_word(off as u64 / 8 + k) as u128;
                    (word(0) | word(1) << 64) >> (8 * (off % 8))
                }
            };
            return Ok(V::new(v, bits));
        };
        let find = |want: AbiReg| {
            args.iter().find_map(|&(r, t, v)| match (want, r) {
                (AbiReg::Gpr(a) | AbiReg::GprSext(a), AbiReg::Gpr(b)) if a == b => {
                    Some(V { v: v.v, u: v.u | !mask(t.bits()) })
                }
                (AbiReg::Gpr(a) | AbiReg::GprSext(a), AbiReg::GprSext(b)) if a == b => {
                    let v = v.sext(t.bits(), t.bits().max(32));
                    Some(V { v: v.v, u: v.u | !mask(t.bits().max(32)) })
                }
                (AbiReg::Fpr(a), AbiReg::Fpr(b)) if a == b => Some(V { v: v.v, u: v.u | !mask(t.bits()) }),
                _ => None,
            })
        };
        if let AbiReg::Stack { off, .. } = reg {
            return self.m.read(self.stack_args + off as u64, ty.bytes());
        }
        let mut v = find(reg).unwrap_or(V::undef(128)).cut(bits);
        if let (Ty::I128, AbiReg::Gpr(r)) = (ty, reg) {
            let hi = find(AbiReg::Gpr(r + 1)).unwrap_or(V::undef(128)).cut(64);
            v = V { v: v.v & mask(64) | hi.v << 64, u: v.u & mask(64) | hi.u << 64 };
        }
        Ok(v)
    }

    /// Register `r` of the function under test.
    fn gpr(&self, r: u8) -> u64 {
        let own = own(self.m.seed, r as u64);
        let pointers = match self.m.given {
            Given::Probe(p) => return if p >> r & 1 != 0 { own } else { 1 },
            Given::Seed(p) => p,
        };
        let h = hash(self.m.seed, 1 << 32 | r as u64);
        let k = h >> 8;
        let known = |r: u8| self.m.world.known.get(&(self.f.func_id, r)).copied().unwrap_or_default();
        if pointers >> r & 1 != 0 {
            let step = [0, 1, 4, 8, 16, 64, 160][k as usize % 7];
            return match h % 32 {
                _ if known(r).own => own,
                0 if !known(r).nonnull => 0,
                _ if hash(self.m.seed, 9).is_multiple_of(4) => object(SHARED) + step,
                1 => own + step,
                _ => own,
            };
        }
        if h.is_multiple_of(8) && pointers != 0 {
            // The end of what a pointer points to.
            let of = (0..9).filter(|q| pointers >> q & 1 != 0).nth(k as usize % pointers.count_ones() as usize);
            if let Some(of) = of
                && !known(of).own
            {
                return self.gpr(of) + ((k >> 8) % 68) * STEPS[(k >> 20) as usize % 6];
            }
        }
        self.m.number(k)
    }

    fn addr(&self, v: V, off: i64) -> Res<u64> {
        if v.u & mask(64) != 0 {
            ub("access through an undefined pointer")
        } else {
            Ok((v.v as u64).wrapping_add(off as u64))
        }
    }

    fn in_slot(&self, s: SlotId, off: i64) -> u64 {
        (self.frame + ((s.0 as u64) << 20) + SLOT_AT + self.m.moved).wrapping_add(off as u64)
    }

    fn step(&mut self, inst: &Inst, vals: &mut [V]) -> Res<Then> {
        let from = inst.address_step().map(|s| vals[s.1.index()].v);
        let get = |v: Val| vals[v.index()];
        let (dst, v) = match *inst {
            Inst::Const { dst, ty, val } => (dst, imm_of(ty, val)),
            Inst::Const128 { dst, lo, hi } => (dst, V::new(lo as u128 | (hi as u128) << 64, 128)),
            Inst::Copy { dst, ty, src } => (dst, get(src).cut(ty.bits())),
            Inst::Param { dst, ty, reg } if self.block == BlockId::ENTRY => (dst, self.param(reg, ty)?),
            // A landing pad: the exception.
            Inst::Param { dst, ty, .. } => (dst, V::new(EXCEPTION as u128, ty.bits())),
            Inst::StackAddr { dst, slot, off } => (dst, V::new(self.in_slot(slot, off as i64) as u128, 64)),
            Inst::GlobalAddr { dst, kind } => {
                let a = match kind {
                    GlobalKind::Data(o) => DATA + o as u64,
                    GlobalKind::Rodata(o) => RODATA + o as u64,
                    GlobalKind::Func(id) => FUNC + id as u64 * 16,
                    GlobalKind::ExtDataGot(id) => STATICS + (1 << 38) + ((id as u64) << 16),
                    GlobalKind::Tls(id) => STATICS + ((id as u64) << 16),
                };
                (dst, V::new(a as u128, 64))
            }
            Inst::ParamAddr { dst, off } => (dst, V::new((self.stack_args + off as u64) as u128, 64)),
            Inst::IntBin { dst, ty, op, lhs, rhs } => (dst, int_bin(op, ty.bits(), get(lhs), get(rhs))?),
            Inst::IntBinImm { dst, ty, op, lhs, imm } => (dst, int_bin(op, ty.bits(), get(lhs), imm_of(ty, imm))?),
            Inst::IntUn { dst, ty, op, src } => (dst, int_un(op, ty.bits(), get(src))),
            Inst::FltBin { dst, ty, op, lhs, rhs } => {
                let r = float(
                    ty,
                    [get(lhs), get(rhs), V::default()],
                    |[a, b, _]| flt_bin(op, a, b),
                    |[a, b, _]| flt_bin(op, a, b),
                );
                (dst, r?)
            }
            Inst::FltUn { dst, ty, op: FltUnOp::FNeg, src } => {
                let v = get(src);
                (dst, V { v: v.v ^ 1 << (ty.bits() - 1), u: v.u })
            }
            Inst::FltUn { dst, ty, op: FltUnOp::FSqrt, src } => {
                (dst, float(ty, [get(src), V::default(), V::default()], |[a, ..]| a.sqrt(), |[a, ..]| a.sqrt())?)
            }
            Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } if ty.is_float() => {
                let all = [get(lhs), get(rhs), get(acc)];
                let r = float(
                    ty,
                    all,
                    |[a, b, c]| if is_sub { (-a).mul_add(b, c) } else { a.mul_add(b, c) },
                    |[a, b, c]| if is_sub { (-a).mul_add(b, c) } else { a.mul_add(b, c) },
                );
                (dst, r?)
            }
            Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
                let p = int_bin(IntBinOp::Mul, ty.bits(), get(lhs), get(rhs))?;
                (dst, int_bin(if is_sub { IntBinOp::Sub } else { IntBinOp::Add }, ty.bits(), get(acc), p)?)
            }
            Inst::ICmp { dst, ty, op, lhs, rhs } => (dst, icmp(op, ty.bits(), get(lhs), get(rhs))),
            Inst::ICmpImm { dst, ty, op, lhs, imm } => (dst, icmp(op, ty.bits(), get(lhs), imm_of(ty, imm))),
            Inst::FCmp { dst, ty, op, lhs, rhs } => {
                let (a, b) = (get(lhs), get(rhs));
                let r = if ty == Ty::F32 {
                    fcmp(op, f32::from_bits(a.v as u32) as f64, f32::from_bits(b.v as u32) as f64)
                } else {
                    fcmp(op, f64::from_bits(a.v as u64), f64::from_bits(b.v as u64))
                };
                (dst, if a.u | b.u != 0 { V::undef(1) } else { V::new(r as u128, 8) })
            }
            Inst::Select { dst, ty, cond, tval, fval } => {
                let c = icmp(ICmpOp::Ne, self.f.val_ty(cond).bits(), get(cond), V::default());
                let (t, f) = (get(tval).cut(ty.bits()), get(fval).cut(ty.bits()));
                (
                    dst,
                    if c.u != 0 {
                        V { v: t.v, u: t.u | f.u | (t.v ^ f.v) }
                    } else if c.v != 0 {
                        t
                    } else {
                        f
                    },
                )
            }
            Inst::ZExt { dst, src_ty, src, .. } => (dst, get(src).cut(src_ty.bits())),
            Inst::SExt { dst, dst_ty, src_ty, src } => (dst, get(src).sext(src_ty.bits(), dst_ty.bits())),
            Inst::Trunc { dst, dst_ty, src, .. } => (dst, get(src).cut(dst_ty.bits())),
            Inst::Bitcast { dst, dst_ty, src } => (dst, get(src).cut(dst_ty.bits())),
            Inst::IntToFlt { dst, dst_ty, src_ty, signed, src } => {
                let v = get(src).cut(src_ty.bits());
                let s = v.sext(src_ty.bits(), 128).v as i128;
                let r = match (dst_ty, signed) {
                    (Ty::F32, true) => (s as f32).to_bits() as u128,
                    (Ty::F32, false) => (v.v as f32).to_bits() as u128,
                    (_, true) => (s as f64).to_bits() as u128,
                    (_, false) => (v.v as f64).to_bits() as u128,
                };
                (dst, if v.u != 0 { V::undef(dst_ty.bits()) } else { V::new(r, dst_ty.bits()) })
            }
            Inst::FltToInt { dst, dst_ty, src_ty, signed, src } => {
                let v = get(src);
                let x = if src_ty == Ty::F32 { f32::from_bits(v.v as u32) as f64 } else { f64::from_bits(v.v as u64) };
                // (The instruction converts to 32 or 64 bits.)
                let r = match (dst_ty.is_64(), signed) {
                    (true, true) => x as i64 as u128,
                    (true, false) => x as u64 as u128,
                    (false, true) => x as i32 as u128,
                    (false, false) => x as u32 as u128,
                };
                (dst, if v.u != 0 { V::undef(dst_ty.bits()) } else { V::new(r, dst_ty.bits()) })
            }
            Inst::FpExt { dst, src } => {
                let v = get(src);
                let x = f32::from_bits(v.v as u32) as f64;
                (dst, if v.u != 0 { V::undef(64) } else { V::new(nan64(x), 64) })
            }
            Inst::FpTrunc { dst, src } => {
                let v = get(src);
                let x = f64::from_bits(v.v as u64) as f32;
                (dst, if v.u != 0 { V::undef(32) } else { V::new(nan32(x), 32) })
            }
            Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                let (v, o) = int_ovf(op, ty.bits(), get(lhs), get(rhs))?;
                vals[dst_val.index()] = v;
                (dst_ovf, o)
            }
            Inst::PtrIdx { dst, base, idx, scale } => (dst, self.index(get(base), get(idx), scale)?),
            Inst::Load { dst, ty, ptr, off } => {
                let a = self.addr(get(ptr), off as i64)?;
                (dst, self.m.read(a, ty.bytes())?)
            }
            Inst::LoadIdx { dst, ty, base, idx, scale } => {
                let a = self.addr(self.index(get(base), get(idx), scale)?, 0)?;
                (dst, self.m.read(a, ty.bytes())?)
            }
            Inst::Store { ty, ptr, off, val } => {
                let a = self.addr(get(ptr), off as i64)?;
                self.m.write(a, ty.bytes(), get(val))?;
                return Ok(Then::Go);
            }
            Inst::StoreIdx { ty, base, idx, scale, val } => {
                let a = self.addr(self.index(get(base), get(idx), scale)?, 0)?;
                self.m.write(a, ty.bytes(), get(val))?;
                return Ok(Then::Go);
            }
            Inst::SlotLoad { dst, ty, slot, off } => (dst, self.m.read(self.in_slot(slot, off as i64), ty.bytes())?),
            Inst::SlotStore { ty, slot, off, val } => {
                self.m.write(self.in_slot(slot, off as i64), ty.bytes(), get(val))?;
                return Ok(Then::Go);
            }
            Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                let (d, s) = (self.in_slot(dst_slot, dst_off as i64), self.in_slot(src_slot, src_off as i64));
                self.m.copy(d, s, len as u64)?;
                return Ok(Then::Go);
            }
            Inst::MemCpy { dst, src, len } => {
                if len > 0 {
                    let (d, s) = (self.addr(get(dst), 0)?, self.addr(get(src), 0)?);
                    apart(d, s, len as u64)?;
                    self.m.copy(d, s, len as u64)?;
                }
                return Ok(Then::Go);
            }
            Inst::Call(ref ci) => {
                return Ok(match self.target(ci.target, &ci.args, vals)? {
                    End::Return(regs) => {
                        for &(reg, ty, v) in &ci.rets {
                            let bits = ty.bits();
                            let find = |r: AbiReg| regs.iter().find(|x| x.0 == r).map(|x| x.1);
                            let mut got = find(reg).unwrap_or(V::undef(bits)).cut(bits);
                            if let (Ty::I128, AbiReg::Gpr(r)) = (ty, reg)
                                && let Some(hi) = find(AbiReg::Gpr(r + 1))
                            {
                                got = V { v: got.v & mask(64) | hi.v << 64, u: got.u & mask(64) | hi.u << 64 };
                            }
                            vals[v.index()] = got;
                        }
                        Then::Go
                    }
                    End::Unwind => ci.lpad.map_or(Then::End(End::Unwind), Then::To),
                    End::Abort => Then::End(End::Abort),
                });
            }
            Inst::AtomicLoad { dst, ty, ptr, .. } => {
                let a = self.addr(get(ptr), 0)?;
                let v = self.m.read(a, ty.bytes())?;
                self.atomic("atomic load", a, v)?;
                (dst, v)
            }
            Inst::AtomicStore { ty, ptr, val, .. } => {
                let a = self.addr(get(ptr), 0)?;
                let v = get(val).cut(ty.bits());
                self.m.write(a, ty.bytes(), v)?;
                self.atomic("atomic store", a, v)?;
                return Ok(Then::Go);
            }
            Inst::AtomicRmw { dst, ty, op, ptr, val, .. } => {
                let a = self.addr(get(ptr), 0)?;
                let (bits, old, v) = (ty.bits(), self.m.read(a, ty.bytes())?, get(val).cut(ty.bits()));
                let pick = |op| {
                    let c = icmp(op, bits, old, v);
                    if c.u != 0 {
                        V::undef(bits)
                    } else if c.v != 0 {
                        old
                    } else {
                        v
                    }
                };
                let new = match op {
                    AtomicRmwOp::Xchg => v,
                    AtomicRmwOp::Add => int_bin(IntBinOp::Add, bits, old, v)?,
                    AtomicRmwOp::Sub => int_bin(IntBinOp::Sub, bits, old, v)?,
                    AtomicRmwOp::And => int_bin(IntBinOp::And, bits, old, v)?,
                    AtomicRmwOp::Or => int_bin(IntBinOp::Or, bits, old, v)?,
                    AtomicRmwOp::Xor => int_bin(IntBinOp::Xor, bits, old, v)?,
                    AtomicRmwOp::Nand => int_un(IntUnOp::Not, bits, int_bin(IntBinOp::And, bits, old, v)?),
                    AtomicRmwOp::SMax => pick(ICmpOp::SGt),
                    AtomicRmwOp::SMin => pick(ICmpOp::SLt),
                    AtomicRmwOp::UMax => pick(ICmpOp::UGt),
                    AtomicRmwOp::UMin => pick(ICmpOp::ULt),
                };
                self.m.write(a, ty.bytes(), new)?;
                self.atomic("atomic update", a, new)?;
                (dst, old)
            }
            Inst::AtomicCas { dst_old, dst_ok, ty, ptr, expected, desired, .. } => {
                let a = self.addr(get(ptr), 0)?;
                let old = self.m.read(a, ty.bytes())?;
                let ok = icmp(ICmpOp::Eq, ty.bits(), old, get(expected));
                if ok.u != 0 {
                    return ub("atomic compare of undefined values");
                }
                if ok.v != 0 {
                    self.m.write(a, ty.bytes(), get(desired))?;
                }
                self.atomic("atomic exchange", a, get(desired).cut(ty.bits()))?;
                vals[dst_old.index()] = old;
                (dst_ok, ok)
            }
            Inst::Fence { .. } | Inst::Prefetch { .. } => return Ok(Then::Go),
            Inst::VecSplat { dst, elem, src } => {
                let v = get(src);
                (dst, lanes(elem, |_| v))
            }
            Inst::VecLoad { dst, ptr, off } => {
                let a = self.addr(get(ptr), off as i64)?;
                (dst, self.m.read_vec(a)?)
            }
            Inst::VecStore { ptr, off, val } => {
                let a = self.addr(get(ptr), off as i64)?;
                self.m.write(a, 16, get(val))?;
                return Ok(Then::Go);
            }
            Inst::VecConst { dst, lo, hi } => (dst, V::new(lo as u128 | (hi as u128) << 64, 128)),
            Inst::VecBin { dst, elem, op, lhs, rhs } => (dst, vec_bin(elem, op, get(lhs), get(rhs))?),
            Inst::VecUn { dst, elem, op, src } => (dst, vec_un(elem, op, get(src))?),
            Inst::VecBsl { dst, mask, tval, fval } => {
                let (m, t, f) = (get(mask), get(tval), get(fval));
                let u = m.u & (t.u | f.u | (t.v ^ f.v)) | !m.u & (m.v & t.u | !m.v & f.u);
                (dst, V { v: m.v & t.v | !m.v & f.v, u })
            }
            Inst::VecExtract { dst, dst_ty, elem, vec, lane: k } => {
                (dst, lane(elem, get(vec), k as u32).cut(dst_ty.bits()))
            }
            Inst::VecLow { dst, elem, val } => {
                let (v, bits) = (get(val), elem.bits());
                (dst, V { v: v.v, u: v.u | !mask(bits) })
            }
            Inst::VecInsert { dst, elem, vec, lane: k, val } => {
                let (v, x) = (get(vec), get(val));
                (dst, lanes(elem, |i| if i == k as u32 { x } else { lane(elem, v, i) }))
            }
            Inst::VecReduceAdd { dst, dst_ty, elem, vec } => {
                // (Pairwise. The order only matters to floating-point lanes.)
                let (mut n, mut sums) = (elem.lanes() as u32, get(vec));
                while n > 1 {
                    n /= 2;
                    sums = try_lanes(elem, |k| {
                        lane_add(elem, lane(elem, sums, 2 * k % 16), lane(elem, sums, 2 * k % 16 + 1))
                    })?;
                }
                (dst, lane(elem, sums, 0).cut(dst_ty.bits()))
            }
            Inst::VecReduce { dst, elem, op, vec } => {
                let (v, bits) = (get(vec), elem.bits());
                let better = match op {
                    VecRedOp::MinS => ICmpOp::SLt,
                    VecRedOp::MaxS => ICmpOp::SGt,
                    VecRedOp::MinU => ICmpOp::ULt,
                    VecRedOp::MaxU => ICmpOp::UGt,
                };
                let one = |a, b| pick(icmp(better, bits, a, b), bits, a, b);
                (dst, (1..elem.lanes() as u32).fold(lane(elem, v, 0), |r, k| one(r, lane(elem, v, k))))
            }
            Inst::VecAnyTrue { dst, vec } => {
                let v = get(vec);
                (
                    dst,
                    if v.v & !v.u != 0 {
                        // (Which number is up to the target.)
                        V::new((v.v >> 64 | v.v) & mask(64) | 1 << 33, 64)
                    } else if v.u != 0 {
                        V::undef(64)
                    } else {
                        V::default()
                    },
                )
            }
            Inst::VecFirstTrue { dst, elem, mask: m } => {
                let (v, all) = (get(m), mask(elem.bits()));
                let mut first = V::new(elem.lanes() as u128, 64);
                for k in (0..elem.lanes() as u32).rev() {
                    let l = lane(elem, v, k);
                    if l.u != 0 || l.v != 0 && l.v != all {
                        first = V::undef(64);
                    } else if l.v == all {
                        first = V::new(k as u128, 64);
                    }
                }
                (dst, first)
            }
            Inst::VecExt { dst, lo, hi, amt } => {
                let at = |a: u128, b: u128| if amt == 0 { a } else { a >> (8 * amt) | b << (128 - 8 * amt as u32) };
                let (a, b) = (get(lo), get(hi));
                (dst, V { v: at(a.v, b.v), u: at(a.u, b.u) })
            }
            Inst::VecTbl { dst, table, idx } => {
                let (t, i) = (get(table), get(idx));
                (
                    dst,
                    lanes(VecElem::I8, |k| match lane(VecElem::I8, i, k) {
                        k if k.u != 0 => V::undef(8),
                        k if k.v >= 16 => V::default(),
                        k => lane(VecElem::I8, t, k.v as u32),
                    }),
                )
            }
        };
        // No object ends at address 0: a step that does has no value (`Inst::address_step`).
        let nowhere = from.is_some_and(|p| p != 0) && v.u == 0 && v.v == 0;
        vals[dst.index()] = if nowhere { V::undef(64) } else { v };
        Ok(Then::Go)
    }

    fn atomic(&mut self, what: &str, a: u64, v: V) -> Res<()> {
        if self.m.plain {
            return Ok(());
        }
        self.m.event(what.into(), vec![V::new(a as u128, 64), v], false)
    }

    fn index(&self, base: V, idx: V, scale: u8) -> Res<V> {
        let by = int_bin(IntBinOp::Shl, 64, idx, V::new(scale as u128, 64))?;
        int_bin(IntBinOp::Add, 64, base, by)
    }
}

fn imm_of(ty: Ty, imm: u64) -> V {
    V::new(imm as u128, ty.bits())
}

fn nan64(x: f64) -> u128 {
    if x.is_nan() { 0x7FF8 << 48 } else { x.to_bits() as u128 }
}

fn nan32(x: f32) -> u128 {
    if x.is_nan() { 0x7FC0_0000 } else { x.to_bits() as u128 }
}

/// Which NaN an operation gives is not specified: here always the same.
fn float(ty: Ty, a: [V; 3], f: impl Fn([f32; 3]) -> f32, d: impl Fn([f64; 3]) -> f64) -> Res<V> {
    let undef = a.iter().any(|v| v.u != 0);
    Ok(match ty {
        Ty::F32 | Ty::F64 if undef => V::undef(ty.bits()),
        Ty::F32 => V::new(nan32(f(a.map(|v| f32::from_bits(v.v as u32)))), 32),
        Ty::F64 => V::new(nan64(d(a.map(|v| f64::from_bits(v.v as u64)))), 64),
        _ => return Err(Stop::Unknown),
    })
}

fn flt_bin<T>(op: FltBinOp, a: T, b: T) -> T
where
    T: std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T> + std::ops::Div<Output = T>,
{
    match op {
        FltBinOp::FAdd => a + b,
        FltBinOp::FSub => a - b,
        FltBinOp::FMul => a * b,
        FltBinOp::FDiv => a / b,
    }
}

fn fcmp(op: FCmpOp, a: f64, b: f64) -> bool {
    match op {
        FCmpOp::Eq => a == b,
        FCmpOp::Ne => a != b,
        FCmpOp::Lt => a < b,
        FCmpOp::Le => a <= b,
        FCmpOp::Gt => a > b,
        FCmpOp::Ge => a >= b,
    }
}

fn int_bin(op: IntBinOp, bits: u32, a: V, b: V) -> Res<V> {
    let (a, b) = (
        a.cut(bits),
        b.cut(bits.max(if matches!(op, IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr) { 8 } else { 0 })),
    );
    let all = V::undef(bits);
    let s = |x: V| x.sext(bits, 128).v as i128;
    Ok(match op {
        IntBinOp::And => V { v: a.v & b.v, u: a.u & (b.v | b.u) | b.u & (a.v | a.u) },
        IntBinOp::Or => V { v: a.v | b.v, u: a.u & (!b.v | b.u) | b.u & (!a.v | a.u) },
        IntBinOp::Xor => V { v: a.v ^ b.v, u: a.u | b.u },
        IntBinOp::Add | IntBinOp::Sub | IntBinOp::Mul => {
            let r = match op {
                IntBinOp::Add => a.v.wrapping_add(b.v),
                IntBinOp::Sub => a.v.wrapping_sub(b.v),
                _ => a.v.wrapping_mul(b.v),
            };
            // Undefined from the lowest undefined bit on.
            let low = (a.u | b.u).trailing_zeros();
            if low == 128 { V::new(r, bits) } else { V { v: r, u: !mask(low) }.cut(bits) }
        }
        IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem => {
            let signed = matches!(op, IntBinOp::SDiv | IntBinOp::SRem);
            if b.u != 0 || b.v == 0 {
                return ub("division by zero or by an undefined value");
            }
            if a.u != 0 {
                return Ok(all);
            }
            if signed && b.v == mask(bits) && a.v == 1 << (bits - 1) {
                return ub("division overflow");
            }
            let r = match op {
                IntBinOp::UDiv => a.v / b.v,
                IntBinOp::URem => a.v % b.v,
                IntBinOp::SDiv => (s(a) / s(b)) as u128,
                _ => (s(a) % s(b)) as u128,
            };
            V::new(r, bits)
        }
        IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr | IntBinOp::Ror => {
            if b.u & (bits as u128 - 1) != 0 {
                return Ok(all);
            }
            if bits < 32 && b.v & 31 >= bits as u128 {
                // (The targets differ here. A pass may compute it early and leave the result unused.)
                return Ok(all);
            }
            let n = (b.v & (bits as u128 - 1)) as u32;
            let shift = |x: u128| match op {
                IntBinOp::Shl => x << n,
                IntBinOp::LShr => x >> n,
                IntBinOp::AShr => (V { v: x, u: 0 }.sext(bits, 128).v as i128 >> n) as u128,
                _ if n == 0 => x,
                _ => x >> n | x << (bits - n),
            };
            V { v: shift(a.v), u: shift(a.u) }.cut(bits)
        }
        IntBinOp::MulHU | IntBinOp::MulHS => {
            if bits > 64 {
                return Err(Stop::Unknown);
            }
            if a.u | b.u != 0 {
                return Ok(all);
            }
            let r = if op == IntBinOp::MulHU { a.v * b.v } else { (s(a) * s(b)) as u128 };
            V::new(r >> bits, bits)
        }
    })
}

fn int_un(op: IntUnOp, bits: u32, a: V) -> V {
    let a = a.cut(bits);
    let up = 128 - bits;
    match op {
        IntUnOp::Not => V { v: !a.v, u: a.u }.cut(bits),
        IntUnOp::Neg => int_bin(IntBinOp::Sub, bits, V::default(), a).unwrap_or_default(),
        IntUnOp::Clz if a.u != 0 => V::undef(bits),
        IntUnOp::Clz => V::new((a.v.leading_zeros() - up) as u128, bits),
        IntUnOp::Rbit => V { v: a.v.reverse_bits() >> up, u: a.u.reverse_bits() >> up },
        IntUnOp::Bswap => V { v: a.v.swap_bytes() >> up, u: a.u.swap_bytes() >> up },
        IntUnOp::Popcnt if a.u != 0 => V::undef(bits),
        IntUnOp::Popcnt => V::new(a.v.count_ones() as u128, bits),
    }
}

/// `c ? t : f`, defined where both agree if `c` is not.
fn choose(c: V, t: V, f: V) -> V {
    if c.u & 1 != 0 {
        V { v: t.v, u: t.u | f.u | (t.v ^ f.v) }
    } else if c.v & 1 != 0 {
        t
    } else {
        f
    }
}

fn abs(bits: u32, x: V) -> V {
    let sign = V { v: x.v >> (bits - 1), u: x.u >> (bits - 1) };
    choose(sign, int_un(IntUnOp::Neg, bits, x), x)
}

fn icmp(op: ICmpOp, bits: u32, a: V, b: V) -> V {
    let (a, b) = (a.cut(bits), b.cut(bits));
    let u = a.u | b.u;
    let r = match op {
        // One defined bit can tell.
        ICmpOp::Eq | ICmpOp::Ne if (a.v ^ b.v) & !u != 0 => op == ICmpOp::Ne,
        _ if u != 0 => return V::undef(1),
        ICmpOp::Eq => a.v == b.v,
        ICmpOp::Ne => a.v != b.v,
        ICmpOp::ULt => a.v < b.v,
        ICmpOp::ULe => a.v <= b.v,
        ICmpOp::UGt => a.v > b.v,
        ICmpOp::UGe => a.v >= b.v,
        _ => {
            let (a, b) = (a.sext(bits, 128).v as i128, b.sext(bits, 128).v as i128);
            match op {
                ICmpOp::SLt => a < b,
                ICmpOp::SLe => a <= b,
                ICmpOp::SGt => a > b,
                _ => a >= b,
            }
        }
    };
    V::new(r as u128, 8)
}

fn int_ovf(op: OvfOp, bits: u32, a: V, b: V) -> Res<(V, V)> {
    let (a, b) = (a.cut(bits), b.cut(bits));
    let plain = match op {
        OvfOp::AddU | OvfOp::AddS => IntBinOp::Add,
        OvfOp::SubU | OvfOp::SubS => IntBinOp::Sub,
        OvfOp::MulU | OvfOp::MulS => IntBinOp::Mul,
    };
    let r = int_bin(plain, bits, a, b)?;
    if a.u | b.u != 0 {
        return Ok((r, V::undef(1)));
    }
    let (sa, sb) = (a.sext(bits, 128).v as i128, b.sext(bits, 128).v as i128);
    let fits_u = |x: Option<u128>| x.is_some_and(|x| x <= mask(bits));
    let fits_s = |x: Option<i128>| x.is_some_and(|x| V::new(x as u128, bits).sext(bits, 128).v as i128 == x);
    let ok = match op {
        OvfOp::AddU => fits_u(a.v.checked_add(b.v)),
        OvfOp::SubU => a.v >= b.v,
        OvfOp::MulU => fits_u(a.v.checked_mul(b.v)),
        OvfOp::AddS => fits_s(sa.checked_add(sb)),
        OvfOp::SubS => fits_s(sa.checked_sub(sb)),
        OvfOp::MulS => fits_s(sa.checked_mul(sb)),
    };
    Ok((r, V::new(!ok as u128, 8)))
}

fn lane(elem: VecElem, v: V, k: u32) -> V {
    let bits = elem.scalar_ty().bits();
    V { v: v.v >> (bits * k), u: v.u >> (bits * k) }.cut(bits)
}

fn lanes(elem: VecElem, mut f: impl FnMut(u32) -> V) -> V {
    let bits = elem.scalar_ty().bits();
    (0..elem.lanes() as u32).fold(V::default(), |r, k| {
        let x = f(k).cut(bits);
        V { v: r.v | x.v << (bits * k), u: r.u | x.u << (bits * k) }
    })
}

fn try_lanes(elem: VecElem, mut f: impl FnMut(u32) -> Res<V>) -> Res<V> {
    let mut stop = None;
    let r = lanes(elem, |k| {
        f(k).unwrap_or_else(|e| {
            stop = Some(e);
            V::default()
        })
    });
    stop.map_or(Ok(r), Err)
}

fn pick(c: V, bits: u32, a: V, b: V) -> V {
    match (c.u != 0, c.v != 0) {
        (true, _) => V::undef(bits),
        (_, true) => a,
        _ => b,
    }
}

fn lane_add(elem: VecElem, a: V, b: V) -> Res<V> {
    if elem.is_float() {
        float(elem.scalar_ty(), [a, b, V::default()], |[a, b, _]| a + b, |[a, b, _]| a + b)
    } else {
        int_bin(IntBinOp::Add, elem.bits(), a, b)
    }
}

/// The integer lanes of twice the width.
fn wide(elem: VecElem) -> Res<VecElem> {
    elem.widen().ok_or(Stop::Unknown)
}

fn vec_bin(elem: VecElem, op: VecBinOp, a: V, b: V) -> Res<V> {
    let (n, bits) = (elem.lanes() as u32, elem.bits());
    let (la, lb) = (|k| lane(elem, a, k), |k| lane(elem, b, k));
    let both = |k| if k < n { la(k) } else { lb(k - n) };
    let product = |from: u32, signed: bool| {
        let x = |v: V| if signed { v.sext(bits, 2 * bits) } else { v };
        try_lanes(wide(elem)?, |k| int_bin(IntBinOp::Mul, 2 * bits, x(la(from + k)), x(lb(from + k))))
    };
    match op {
        VecBinOp::And => int_bin(IntBinOp::And, 128, a, b),
        VecBinOp::Or => int_bin(IntBinOp::Or, 128, a, b),
        VecBinOp::Xor => int_bin(IntBinOp::Xor, 128, a, b),
        VecBinOp::AddP => try_lanes(elem, |k| lane_add(elem, both(2 * k), both(2 * k + 1))),
        VecBinOp::MulWideLoS => product(0, true),
        VecBinOp::MulWideLoU => product(0, false),
        VecBinOp::MulWideHiS => product(n / 2, true),
        VecBinOp::MulWideHiU => product(n / 2, false),
        VecBinOp::ZipLo => Ok(lanes(elem, |k| if k % 2 == 0 { la(k / 2) } else { lb(k / 2) })),
        VecBinOp::ZipHi => Ok(lanes(elem, |k| if k % 2 == 0 { la((n + k) / 2) } else { lb((n + k) / 2) })),
        VecBinOp::UnzipEven => Ok(lanes(elem, |k| both(2 * k))),
        VecBinOp::UnzipOdd => Ok(lanes(elem, |k| both(2 * k + 1))),
        VecBinOp::FNarrow => Ok(lanes(VecElem::F32, |k| {
            let x = both(k);
            if x.u != 0 { V::undef(32) } else { V::new(nan32(f64::from_bits(x.v as u64) as f32), 32) }
        })),
        _ => try_lanes(elem, |k| lane_bin(op, elem, la(k), lb(k))),
    }
}

/// The operations of which each lane depends only on the same lanes.
fn lane_bin(op: VecBinOp, elem: VecElem, a: V, b: V) -> Res<V> {
    let (ty, bits) = (elem.scalar_ty(), elem.bits());
    let int = |op| int_bin(op, bits, a, b);
    let choose = |op| Ok(pick(icmp(op, bits, a, b), bits, a, b));
    let undef = a.u | b.u != 0;
    let cmp = |int: ICmpOp, flt: FCmpOp| {
        let c = match ty {
            _ if elem.is_float() && undef => V::undef(1),
            Ty::F32 => {
                V::new(fcmp(flt, f32::from_bits(a.v as u32) as f64, f32::from_bits(b.v as u32) as f64) as u128, 8)
            }
            Ty::F64 => V::new(fcmp(flt, f64::from_bits(a.v as u64), f64::from_bits(b.v as u64)) as u128, 8),
            _ => icmp(int, bits, a, b),
        };
        Ok(pick(c, bits, V::new(!0, bits), V::default()))
    };
    let flt = |op| float(ty, [a, b, V::default()], |[a, b, _]| flt_bin(op, a, b), |[a, b, _]| flt_bin(op, a, b));
    // (By the lane of `b` modulo the lane's bits.)
    let shift = |op| int_bin(op, bits, a, V { v: b.v & (bits as u128 - 1), u: b.u & (bits as u128 - 1) });
    // The exact result of an operation on the numbers in the lanes.
    let exact = |signed: bool, f: &dyn Fn(i128, i128) -> i128| {
        let x = |v: V| if signed { v.sext(bits, 128).v as i128 } else { v.v as i128 };
        Ok(if undef { V::undef(bits) } else { V::new(f(x(a), x(b)) as u128, bits) })
    };
    let (max_u, max_s, min_s) = (mask(bits) as i128, mask(bits - 1) as i128, -1 - mask(bits - 1) as i128);
    match op {
        VecBinOp::Add => int(IntBinOp::Add),
        VecBinOp::Sub => int(IntBinOp::Sub),
        VecBinOp::Mul => int(IntBinOp::Mul),
        VecBinOp::MinS => choose(ICmpOp::SLt),
        VecBinOp::MaxS => choose(ICmpOp::SGt),
        VecBinOp::MinU => choose(ICmpOp::ULt),
        VecBinOp::MaxU => choose(ICmpOp::UGt),
        VecBinOp::CmEq => cmp(ICmpOp::Eq, FCmpOp::Eq),
        VecBinOp::CmGtS => cmp(ICmpOp::SGt, FCmpOp::Gt),
        VecBinOp::CmLtS => cmp(ICmpOp::SLt, FCmpOp::Lt),
        VecBinOp::CmGeS => cmp(ICmpOp::SGe, FCmpOp::Ge),
        VecBinOp::CmGtU => cmp(ICmpOp::UGt, FCmpOp::Gt),
        VecBinOp::CmGeU => cmp(ICmpOp::UGe, FCmpOp::Ge),
        VecBinOp::FAdd => flt(FltBinOp::FAdd),
        VecBinOp::FSub => flt(FltBinOp::FSub),
        VecBinOp::FMul => flt(FltBinOp::FMul),
        VecBinOp::FDiv => flt(FltBinOp::FDiv),
        VecBinOp::FMin | VecBinOp::FMax => {
            let less =
                float(ty, [a, b, V::default()], |[a, b, _]| (a < b) as u8 as f32, |[a, b, _]| (a < b) as u8 as f64)?;
            let more =
                float(ty, [a, b, V::default()], |[a, b, _]| (a > b) as u8 as f32, |[a, b, _]| (a > b) as u8 as f64)?;
            Ok(match (less.u != 0, less.v != 0, more.v != 0) {
                (true, ..) => V::undef(bits),
                (_, true, _) => {
                    if op == VecBinOp::FMin {
                        a
                    } else {
                        b
                    }
                }
                (_, _, true) => {
                    if op == VecBinOp::FMin {
                        b
                    } else {
                        a
                    }
                }
                // Zeros or NaNs: one of the two.
                _ => V { v: a.v, u: a.v ^ b.v },
            })
        }
        VecBinOp::Shl => shift(IntBinOp::Shl),
        VecBinOp::LShr => shift(IntBinOp::LShr),
        VecBinOp::AShr => shift(IntBinOp::AShr),
        VecBinOp::AbsDiffU => exact(false, &|a, b| (a - b).abs()),
        VecBinOp::AbsDiffS => exact(true, &|a, b| (a - b).abs()),
        VecBinOp::AddSatU => exact(false, &|a, b| (a + b).min(max_u)),
        VecBinOp::SubSatU => exact(false, &|a, b| (a - b).max(0)),
        VecBinOp::AddSatS => exact(true, &|a, b| (a + b).clamp(min_s, max_s)),
        VecBinOp::SubSatS => exact(true, &|a, b| (a - b).clamp(min_s, max_s)),
        // Above.
        _ => Err(Stop::Unknown),
    }
}

fn vec_un(elem: VecElem, op: VecUnOp, v: V) -> Res<V> {
    let (n, bits) = (elem.lanes() as u32, elem.bits());
    let of = |k| lane(elem, v, k);
    let shift = |op, by: u8| {
        try_lanes(elem, |k| {
            if (by as u32) < bits { int_bin(op, bits, of(k), V::new(by as u128, 32)) } else { Ok(V::undef(bits)) }
        })
    };
    let ext = |x: V, signed: bool| if signed { x.sext(bits, 2 * bits) } else { x };
    let longer = |from: u32, signed| Ok(lanes(wide(elem)?, |k| ext(of(from + k), signed)));
    let pairs = |signed| {
        try_lanes(wide(elem)?, |k| int_bin(IntBinOp::Add, 2 * bits, ext(of(2 * k), signed), ext(of(2 * k + 1), signed)))
    };
    let float_ext = |from: u32| {
        Ok(lanes(VecElem::F64, |k| match of(from + k) {
            x if x.u != 0 => V::undef(64),
            x => V::new(nan64(f32::from_bits(x.v as u32) as f64), 64),
        }))
    };
    let each = |f: &dyn Fn(V) -> V| Ok(lanes(elem, |k| f(of(k))));
    // Conversions within a lane: `f` for 32 bits, `d` for 64.
    let convert = |f: &dyn Fn(u32) -> u32, d: &dyn Fn(u64) -> u64| {
        each(&|x| match bits {
            _ if x.u != 0 => V::undef(bits),
            32 => V::new(f(x.v as u32) as u128, 32),
            _ => V::new(d(x.v as u64) as u128, 64),
        })
    };
    match op {
        VecUnOp::Not => Ok(V { v: !v.v, u: v.u }),
        VecUnOp::Neg | VecUnOp::Abs if elem.is_float() => {
            let sign = 1 << (bits - 1);
            each(&|x| V { v: if op == VecUnOp::Neg { x.v ^ sign } else { x.v & !sign }, u: x.u })
        }
        VecUnOp::Neg => each(&|x| int_un(IntUnOp::Neg, bits, x)),
        VecUnOp::Abs => each(&|x| if x.v >> (bits - 1) == 0 && x.u == 0 { x } else { int_un(IntUnOp::Neg, bits, x) }),
        VecUnOp::ShlImm(n) => shift(IntBinOp::Shl, n),
        VecUnOp::SShrImm(n) => shift(IntBinOp::AShr, n),
        VecUnOp::UShrImm(n) => shift(IntBinOp::LShr, n),
        VecUnOp::ExtLoS => longer(0, true),
        VecUnOp::ExtLoU => longer(0, false),
        VecUnOp::ExtHiS => longer(n / 2, true),
        VecUnOp::ExtHiU => longer(n / 2, false),
        VecUnOp::FExtLo => float_ext(0),
        VecUnOp::FExtHi => float_ext(2),
        VecUnOp::Popcnt => each(&|x| int_un(IntUnOp::Popcnt, bits, x)),
        VecUnOp::AddPairsWideS => pairs(true),
        VecUnOp::AddPairsWideU => pairs(false),
        VecUnOp::FSqrt => {
            let ty = elem.scalar_ty();
            try_lanes(elem, |k| float(ty, [of(k), V::default(), V::default()], |[a, ..]| a.sqrt(), |[a, ..]| a.sqrt()))
        }
        VecUnOp::Reverse => Ok(lanes(elem, |k| of(n - 1 - k))),
        VecUnOp::Clz => each(&|x| int_un(IntUnOp::Clz, bits, x)),
        VecUnOp::Bswap => each(&|x| int_un(IntUnOp::Bswap, bits, x)),
        VecUnOp::IntToFltS => convert(&|x| (x as i32 as f32).to_bits(), &|x| (x as i64 as f64).to_bits()),
        VecUnOp::IntToFltU => convert(&|x| (x as f32).to_bits(), &|x| (x as f64).to_bits()),
        VecUnOp::FltToIntS => convert(&|x| f32::from_bits(x) as i32 as u32, &|x| f64::from_bits(x) as i64 as u64),
        VecUnOp::FltToIntU => convert(&|x| f32::from_bits(x) as u32, &|x| f64::from_bits(x) as u64),
    }
}

/// How long the function before a pass may run.
const FUEL: u64 = 10_000;

/// The numbers a function compares with, and those its sums turn into 0.
fn words_of(f: &SsaFn) -> Vec<u64> {
    let mut words = vec![];
    for b in &f.blocks {
        words.extend(b.insts.iter().filter_map(|i| match *i {
            Inst::ICmpImm { imm, .. } => Some(imm),
            // (Lifting has them as constants.)
            Inst::Const { val, .. } => Some(val),
            Inst::IntBinImm { ty: Ty::I64 | Ty::Ptr, op: IntBinOp::Add, imm, .. } => Some(imm.wrapping_neg()),
            Inst::PtrIdx { scale, .. } => Some((1u64 << scale).wrapping_neg()),
            _ => None,
        }));
        match &b.term {
            Terminator::BrICmpImm { imm, .. } => words.push(*imm),
            Terminator::Switch { cases, .. } => words.extend(cases.iter().map(|c| c.0)),
            _ => {}
        }
    }
    words.sort_unstable();
    words.dedup();
    // (Those come up anyway.)
    words.retain(|w| *w > 8);
    words
}

/// Which registers a function reads or writes through.
fn pointers(world: &World, f: &SsaFn) -> u32 {
    let params = f.params.iter().filter_map(|p| match p.0 {
        AbiReg::Gpr(r) if p.1.is_64() && r < 9 => Some(1u32 << r),
        _ => None,
    });
    let all = params.clone().fold(0, |a, b| a | b);
    let mut found = 0;
    for guess in std::iter::once(all).chain(params) {
        if guess & !found != 0 {
            let mut m = Machine::new(world, 0, Given::Probe(guess | found), &[], 1000);
            let _ = m.run(f, None);
            let all = m.everything();
            let used = |r: &u64| all.contains_key(&(own(0, *r) >> 20));
            found |= (0..9).filter(used).fold(0, |a, r| a | 1 << r);
        }
    }
    found & all
}

/// What the comparisons of [`differs`] covered.
#[derive(Default)]
pub struct Ran {
    /// The inputs that could be compared.
    pub inputs: u64,
    /// The blocks of the function before the pass that ran on one of them.
    pub blocks: Vec<bool>,
}

/// Runs `before` and `after` on the made-up inputs `inputs`. The first difference, if there is one.
pub fn differs(world: &World, before: &SsaFn, after: &SsaFn, inputs: Range<u64>, ran: &mut Ran) -> Option<String> {
    against(world, world, before, inputs, ran, false, |m| m.run(after, None))
}

/// The same for a step that changes many functions at once, and where they get arguments or put results: `before` calls
/// the functions of `old`, `after` those of `new`. (These two have equal [`signature`]s.)
pub fn differs_between(
    (old, before): (&World, &SsaFn),
    (new, after): (&World, &SsaFn),
    inputs: Range<u64>,
    ran: &mut Ran,
) -> Option<String> {
    against(old, new, before, inputs, ran, false, |m| m.run(after, None))
}

/// Where `f`, a function of `world`, gets its arguments and leaves its results.
pub fn signature(world: &World, f: &SsaFn) -> [Vec<(AbiReg, Ty)>; 2] {
    let params = f.blocks.iter().flat_map(|b| &b.insts).filter_map(|i| match *i {
        Inst::Param { reg, ty, .. } => Some((reg, ty)),
        _ => None,
    });
    let params = params.collect();
    let mut f = f;
    // (What a function returns that ends in a call of another one, that one knows.)
    for _ in 0..8 {
        if let Some(vs) = f.blocks.iter().find_map(|b| if let Terminator::Ret(vs) = &b.term { Some(vs) } else { None })
        {
            return [params, vs.iter().map(|v| (v.0, v.1)).collect()];
        }
        let next = f.blocks.iter().find_map(|b| match b.term {
            Terminator::TailCall { target: CallTarget::Direct(g), .. } => world.fns.get(g as usize)?.as_ref(),
            _ => None,
        });
        let Some(g) = next else { break };
        f = g;
    }
    [params, vec![]]
}

/// The same with the ARM64 machine code made from `f`.
pub fn code_differs(
    world: &World,
    f: &SsaFn,
    code: &NativeFn,
    promises: &Promises,
    inputs: Range<u64>,
    ran: &mut Ran,
) -> Option<String> {
    against(world, world, f, inputs, ran, true, |m| m.run_a64(f, code, promises))
}

fn against(
    world: &World,
    world_after: &World,
    before: &SsaFn,
    mut inputs: Range<u64>,
    ran: &mut Ran,
    code: bool,
    after: impl Fn(&mut Machine) -> Res<End>,
) -> Option<String> {
    let given = Given::Seed(pointers(world, before));
    let words = words_of(before);
    inputs.find_map(|seed| {
        let mut a = Machine::new(world, seed, given, &words, FUEL);
        a.plain = code;
        let want = a.run(before, None).ok()?;
        let mut b = Machine::new(world_after, seed, given, &words, 8 * (FUEL - a.fuel) + 4000);
        if code {
            b.plain = true;
            b.shapes = a.events.iter().map(|e| e.regs.clone()).collect();
        }
        let why = match after(&mut b) {
            Ok(got) => compare(&a, &want, &b, &got).or_else(|| strays(before, &mut a, &b)),
            Err(Stop::Ub(what)) => Some(what),
            Err(Stop::Fuel) => Some("it runs much longer".into()),
            Err(Stop::Unknown) => return None,
        };
        if why.is_some() {
            // What the outside sees may contain numbers made from the addresses of slots, which passes may change. If
            // `before` with other addresses is another function, this input says nothing.
            for moved in MOVED {
                let mut c = Machine::new(world, seed, given, &words, FUEL + 4000);
                (c.plain, c.moved) = (code, moved);
                if c.run(before, None).map_or(true, |got| compare(&a, &want, &c, &got).is_some()) {
                    return None;
                }
            }
        }
        ran.inputs += 1;
        ran.blocks.resize(before.blocks.len(), false);
        ran.blocks.iter_mut().zip(&a.reached).for_each(|(all, &one)| *all |= one);
        why.map(|w| format!("on input {seed}: {w}"))
    })
}

/// Whether `b` touched memory outside the objects.
fn strays(before: &SsaFn, a: &mut Machine, b: &Machine) -> Option<String> {
    let outside = |objects: &Touched| {
        let strict = b.touched.iter().map(|t| (t, 1));
        let mut all: Vec<_> = strict.chain(b.vectors.iter().map(|t| (t, BLOCK))).collect();
        all.retain(|t| *t.0.0 != RESULT >> 20);
        all.sort_unstable();
        all.into_iter().find_map(|((k, &(lo, hi)), block)| match objects.get(k) {
            Some(&(from, to)) if from / block * block <= lo && hi <= to.next_multiple_of(block) => None,
            Some(&(from, to)) => Some(format!("it touches {lo:#x}..{hi:#x} of the object {from:#x}..{to:#x}")),
            None => Some(format!("it touches {lo:#x}..{hi:#x}, an object it did not touch before")),
        })
    };
    let mut objects = a.everything();
    outside(&objects)?;
    // The same arguments, other contents: a search that ends elsewhere, a branch that goes the other way.
    for (&(_, r), known) in a.world.known.iter().filter(|k| k.0.0 == before.func_id && k.1.own && k.1.deref > 0) {
        let at = own(a.seed, r as u64);
        let t = objects.entry(at >> 20).or_insert((at, at));
        *t = (t.0.min(at), t.1.max(at + known.deref as u64));
    }
    let fills = [Some(0), Some(!0), Some(1), Some(object(7)), None, None, None, None];
    for (k, fill) in fills.into_iter().enumerate() {
        let mut m = Machine::new(a.world, a.seed, a.given, a.words, FUEL);
        (m.fill, m.other) = (fill, k as u64 + 1);
        let _ = m.run(before, None);
        for (o, (lo, hi)) in m.everything() {
            let t = objects.entry(o).or_insert((lo, hi));
            *t = (t.0.min(lo), t.1.max(hi));
        }
    }
    outside(&objects)
}

/// Undefined behavior of `f` on made-up inputs: with a branch on an undefined value, lowering is to blame or the input
/// is one the program never has.
pub fn undefined(world: &World, f: &SsaFn, mut inputs: Range<u64>) -> Option<String> {
    let given = Given::Seed(pointers(world, f));
    let words = words_of(f);
    inputs.find_map(|seed| match Machine::new(world, seed, given, &words, FUEL).run(f, None) {
        Err(Stop::Ub(what)) if what.contains("undefined") => Some(format!("on input {seed}: {what}")),
        _ => None,
    })
}

/// Whether others can see what is at address `word * 8`.
fn shared(word: u64) -> bool {
    word >> 37 != ARGS >> 40
}

fn compare(a: &Machine, want: &End, b: &Machine, got: &End) -> Option<String> {
    for (k, w) in a.events.iter().enumerate() {
        let Some(g) = b.events.get(k) else { return Some(format!("`{}` is not reached", w.what)) };
        if w.what != g.what {
            return Some(format!("`{}` instead of `{}`", g.what, w.what));
        }
        if let Some(i) = (0..w.vals.len()).find(|&i| g.vals.get(i).is_none_or(|&g| !may_replace(w.vals[i], g))) {
            return Some(format!("`{}` gets {:x?} instead of {:x?} (argument {i})", w.what, g.vals.get(i), w.vals[i]));
        }
        for (i, slot) in w.slots.iter().enumerate() {
            if let Some(e) = slot.as_ref().and_then(|s| slot_differs(s, g.slots[i].as_ref())) {
                return Some(format!("`{}` finds {e} (argument {i})", w.what));
            }
        }
        let find = |m: &[(u64, u64, u64)], at: u64| m.binary_search_by_key(&at, |x| x.0).ok().map(|i| (m[i].1, m[i].2));
        for &(at, ..) in w.mem.iter().chain(&g.mem) {
            let (w_, g_) = (find(&w.mem, at), find(&g.mem, at));
            if let Some(e) = word_differs(at, w_.unwrap_or_else(|| a.first(at)), g_.unwrap_or_else(|| b.first(at))) {
                return Some(format!("when `{}` runs, {e}", w.what));
            }
        }
    }
    if let Some(g) = b.events.get(a.events.len()) {
        return Some(format!("one `{}` more", g.what));
    }
    match (want, got) {
        (End::Return(w), End::Return(g)) => {
            for &(reg, v) in w {
                let g = g.iter().find(|x| x.0 == reg).map(|x| x.1);
                if g.is_none_or(|g| !may_replace(v, g)) {
                    return Some(format!("returns {g:x?} instead of {v:x?} in {reg:?}"));
                }
            }
        }
        (End::Unwind, End::Unwind) | (End::Abort, End::Abort) => {}
        _ => return Some(format!("ends with {got:x?} instead of {want:x?}")),
    }
    let mut at: Vec<u64> = a.mem.keys().chain(b.mem.keys()).copied().filter(|&w| shared(w)).collect();
    if !matches!(want, End::Return(_)) {
        // Nobody reads the return buffer of a call that did not return.
        at.retain(|w| w >> 17 != RESULT >> 20);
    }
    at.sort_unstable();
    at.iter().find_map(|&w| {
        let bytes = |m: &Machine| m.mem.get(&w).map_or(0, |x| x.2);
        let more = bytes(b) & !bytes(a);
        // A pass may put the old value back where the function reads it anyway (so no other thread writes it) and really
        // writes something on the same page (so the memory is not read-only).
        let back = || {
            let (now, was) = (b.word(w), b.first(w));
            let read = |at: u64| {
                at >> 40 != WILD >> 40 || a.touched.get(&(at >> 20)).is_some_and(|t| (t.0..t.1).contains(&at))
            };
            let mut new = (0..8).filter(|k| more >> k & 1 != 0);
            new.all(|k| (now.0 ^ was.0) >> (8 * k) & 0xFF == 0 && read(w * 8 + k))
                && (w & !511..=w | 511).any(|near| a.mem.get(&near).is_some_and(|x| x.2 != 0))
        };
        if w >> 17 != RESULT >> 20 && w >> 37 != HEAP >> 40 && more != 0 && !back() {
            return Some(format!("it writes bytes at {:#x} that it did not write", w * 8));
        }
        let mut want = a.word(w);
        if w >> 17 == RESULT >> 20 {
            // What a function leaves out of its result has no value. (A caller that reads it anyway runs with this
            // function, before and after, when the caller is compared.)
            want.1 |= (0..8).filter(|k| bytes(a) >> k & 1 == 0).fold(0, |u, k| u | 0xFF << (8 * k));
        }
        word_differs(w, want, b.word(w)).map(|e| format!("at the end, {e}"))
    })
}

/// A word of a slot that someone outside gets a pointer to.
fn slot_differs(want: &Seen, got: Option<&Seen>) -> Option<String> {
    want.words.iter().enumerate().find_map(|(k, &w)| {
        let g = got.and_then(|g| g.words.get(k)).copied().unwrap_or(V::undef(64));
        if !may_replace(w, g) {
            return Some(format!("{g:x?} instead of {w:x?} in byte {} of a slot", 8 * k));
        }
        want.behind[k].as_ref().and_then(|w| slot_differs(w, got?.behind[k].as_ref()))
    })
}

fn word_differs(at: u64, want: (u64, u64), got: (u64, u64)) -> Option<String> {
    let v = |x: (u64, u64)| V { v: x.0 as u128, u: x.1 as u128 };
    (!may_replace(v(want), v(got))).then(|| format!("{:#x} holds {:x?} instead of {:x?}", at * 8, v(got), v(want)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unary(ty: Ty, op: IntBinOp, imm: u64) -> SsaFn {
        let mut f = SsaFn::new(0, "f".into());
        f.new_block();
        let (x, y) = (f.new_val(ty), f.new_val(ty));
        f.params.push((AbiReg::Gpr(0), ty, x));
        f.blocks[0].insts =
            vec![Inst::Param { dst: x, ty, reg: AbiReg::Gpr(0) }, Inst::IntBinImm { dst: y, ty, op, lhs: x, imm }];
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), ty, y)]);
        f
    }

    #[test]
    fn arithmetic_is_told_apart() {
        let w = World::default();
        let same = |a: &SsaFn, b: &SsaFn| differs(&w, a, b, 0..40, &mut Ran::default()).is_none();
        let (mul, shl, shr) =
            (unary(Ty::I32, IntBinOp::Mul, 8), unary(Ty::I32, IntBinOp::Shl, 3), unary(Ty::I32, IntBinOp::LShr, 3));
        assert!(same(&mul, &shl) && !same(&mul, &shr));
        let (div, sar) = (unary(Ty::I8, IntBinOp::SDiv, 2), unary(Ty::I8, IntBinOp::AShr, 1));
        assert!(!same(&div, &sar), "-1 / 2 is 0, -1 >> 1 is -1");
    }

    /// `f(p)` returns the byte at `p`; before, it loads a `ty` from `p + far` unless `far` is negative.
    fn reads(ty: Ty, far: i32) -> SsaFn {
        let mut f = SsaFn::new(0, "f".into());
        f.new_block();
        let (p, x, y) = (f.new_val(Ty::Ptr), f.new_val(Ty::I8), f.new_val(ty));
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
        let load = |dst, ty, off| match ty {
            Ty::V128 => Inst::VecLoad { dst, ptr: p, off },
            _ => Inst::Load { dst, ty, ptr: p, off },
        };
        f.blocks[0].insts = vec![Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }, load(x, Ty::I8, 0)];
        if far >= 0 {
            f.blocks[0].insts.push(load(y, ty, far));
        }
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, x)]);
        f
    }

    #[test]
    fn only_aligned_vectors_may_reach_past_an_object() {
        let w = World::default();
        let one = reads(Ty::I8, -1);
        let other = |f: &SsaFn| differs(&w, &one, f, 0..40, &mut Ran::default());
        assert!(other(&one).is_none());
        assert!(other(&reads(Ty::I64, 0)).is_some(), "8 bytes where one may be read");
        assert!(other(&reads(Ty::V128, 128)).is_some(), "another block");
        // Aligned for some inputs: those read on in the block. The others must not.
        let near = other(&reads(Ty::V128, 0));
        let aligned = |seed| {
            let f = reads(Ty::V128, 0);
            let mut m = Machine::new(&w, seed, Given::Seed(pointers(&w, &f)), &[], FUEL);
            m.run(&f, None).is_ok() && !m.vectors.is_empty()
        };
        assert!((0..40).any(aligned) && !(0..40).all(aligned), "both kinds of input");
        assert!(near.is_some(), "an unaligned vector reaches out");
        for seed in (0..40).filter(|&s| aligned(s)) {
            let f = reads(Ty::V128, 0);
            assert!(differs(&w, &one, &f, seed..seed + 1, &mut Ran::default()).is_none(), "input {seed}");
        }
    }

    /// `f(g, x)` calls `g(x + 1)`, or `g(x)`.
    #[test]
    fn a_parameter_that_is_only_called_is_a_function() {
        let calls = |more: u64| {
            let mut f = SsaFn::new(0, "f".into());
            f.new_block();
            let [g, x, y] = [Ty::Ptr, Ty::I64, Ty::I64].map(|t| f.new_val(t));
            f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, g), (AbiReg::Gpr(1), Ty::I64, x)];
            f.blocks[0].insts = vec![
                Inst::Param { dst: g, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: y, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: more },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Indirect(g),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, y)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f.blocks[0].term = Terminator::Ret(vec![]);
            f
        };
        let w = World::default();
        let differ = |more| differs(&w, &calls(1), &calls(more), 0..24, &mut Ran::default());
        assert!(differ(1).is_none() && differ(0).is_some());
    }

    /// `f(p)` writes the address of its slot to `p + off`.
    #[test]
    fn where_the_slots_are_does_not_matter() {
        let stores = |slots: usize, off: i32| {
            let mut f = SsaFn::new(0, "f".into());
            f.new_block();
            let (p, a) = (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr));
            let slot = (0..slots).map(|_| f.new_slot(8, 8, 0)).last().unwrap();
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            f.blocks[0].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::StackAddr { dst: a, slot, off: 0 },
                Inst::Store { ty: Ty::Ptr, ptr: p, off, val: a },
            ];
            f.blocks[0].term = Terminator::Ret(vec![]);
            f
        };
        let w = World::default();
        let differ = |a: &SsaFn, b: &SsaFn| differs(&w, a, b, 0..24, &mut Ran::default()).is_some();
        for off in 0..8 {
            assert!(!differ(&stores(1, off), &stores(2, off)), "offset {off}");
        }
        assert!(differ(&stores(1, 0), &stores(1, 16)));
    }

    fn call(target: CallTarget, args: &[Val], rets: &[Val]) -> Inst {
        let regs = |vs: &[Val], ty: Ty| vs.iter().enumerate().map(|(k, &v)| (AbiReg::Gpr(k as u8), ty, v)).collect();
        let (args, rets) = (regs(args, Ty::Ptr), regs(rets, Ty::I64));
        Inst::Call(Box::new(CallInfo { target, args, rets, lpad: None, lpad_catch: false }))
    }

    /// `slots[0] = 5; slots[1] = 7; let x = *(&slots[slot] & mask)`, read here, by a function of the program or by an
    /// import; with `first` slots before these.
    fn reads_a_slot(first: usize, slot: usize, mask: u64, by: Option<CallTarget>) -> SsaFn {
        let mut f = SsaFn::new(0, "f".into());
        f.new_block();
        let [a, b] = [f.new_val(Ty::Ptr), f.new_val(Ty::Ptr)];
        let [five, seven, x] = [(); 3].map(|()| f.new_val(Ty::I64));
        let slots: Vec<SlotId> = (0..first + 2).map(|_| f.new_slot(8, 8, 0)).collect();
        let slots = &slots[first..];
        f.blocks[0].insts = vec![
            Inst::Const { dst: five, ty: Ty::I64, val: 5 },
            Inst::Const { dst: seven, ty: Ty::I64, val: 7 },
            Inst::SlotStore { ty: Ty::I64, slot: slots[0], off: 0, val: five },
            Inst::SlotStore { ty: Ty::I64, slot: slots[1], off: 0, val: seven },
            Inst::StackAddr { dst: a, slot: slots[slot], off: 0 },
            Inst::IntBinImm { dst: b, ty: Ty::Ptr, op: IntBinOp::And, lhs: a, imm: mask },
            match by {
                None => Inst::Load { dst: x, ty: Ty::I64, ptr: b, off: 0 },
                Some(target) => call(target, &[b], &[x]),
            },
        ];
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x)]);
        f
    }

    /// `fn read(p) { *p }`
    fn read() -> SsaFn {
        let mut f = SsaFn::new(1, "read".into());
        f.new_block();
        let (p, v) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
        f.blocks[0].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: v, ty: Ty::I64, ptr: p, off: 0 },
        ];
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
        f
    }

    /// No program has a mask that removes some bits of an address (`-tag & address` with a tag that is not 0 or 1):
    /// what it makes of a slot depends on the slot's number, which passes may change. The wrong slot is a mistake.
    #[test]
    fn a_masked_address_says_nothing_but_a_wrong_slot_does() {
        let w = World { fns: vec![None, Some(read())], imports: vec!["write".into()], ..World::default() };
        let differ = |a: &SsaFn, b: &SsaFn| differs(&w, a, b, 0..8, &mut Ran::default()).is_some();
        for by in [None, Some(CallTarget::Direct(1)), Some(CallTarget::Ext(0))] {
            let before = reads_a_slot(0, 0, !(1 << 20), by);
            assert!(!differ(&before, &reads_a_slot(1, 0, !(1 << 20), by)), "a masked address, {by:?}");
            let before = reads_a_slot(0, 1, !0, by);
            for first in [0, 1, 6] {
                assert!(!differ(&before, &reads_a_slot(first, 1, !0, by)), "other numbers, {by:?}");
                assert!(differ(&before, &reads_a_slot(first, 0, !0, by)), "the wrong slot, {by:?}, {first}");
            }
            // Inlined, once right and once wrong.
            assert!(!differ(&before, &reads_a_slot(3, 1, !0, None)) || by == Some(CallTarget::Ext(0)));
            assert!(differ(&before, &reads_a_slot(3, 0, !0, None)));
        }
    }

    /// An import gets a pointer to a slot with a pointer to another slot in it, whose store went missing.
    #[test]
    fn what_lies_behind_a_slot_is_compared() {
        let build = |store: bool| {
            let mut f = SsaFn::new(0, "f".into());
            f.new_block();
            let [a, b] = [f.new_val(Ty::Ptr), f.new_val(Ty::Ptr)];
            let x = f.new_val(Ty::I64);
            let [inner, outer] = [f.new_slot(8, 8, 0), f.new_slot(16, 8, 0)];
            f.blocks[0].insts = vec![
                Inst::Const { dst: x, ty: Ty::I64, val: 5 },
                Inst::SlotStore { ty: Ty::I64, slot: inner, off: 0, val: x },
                Inst::StackAddr { dst: a, slot: inner, off: 0 },
                Inst::SlotStore { ty: Ty::Ptr, slot: outer, off: 8, val: a },
                Inst::StackAddr { dst: b, slot: outer, off: 0 },
                call(CallTarget::Ext(0), &[b], &[]),
            ];
            if !store {
                f.blocks[0].insts.remove(1);
            }
            f.blocks[0].term = Terminator::Ret(vec![]);
            f
        };
        let w = World { imports: vec!["write".into()], ..World::default() };
        let differ = |a: bool, b: bool| differs(&w, &build(a), &build(b), 0..4, &mut Ran::default()).is_some();
        assert!(!differ(true, true) && differ(true, false) && !differ(false, true));
    }

    /// `make` leaves the second word of its result out (the variant of an enum is smaller) and then stores something
    /// there. Only a caller that reads that word is another one now.
    #[test]
    fn what_a_result_leaves_out_has_no_value() {
        let make = |words: &[i32]| {
            let mut f = SsaFn::new(1, "make".into());
            f.new_block();
            let (p, x) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            f.has_sret = true;
            f.blocks[0].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: x, ty: Ty::I64, val: 5 },
            ];
            let stores = words.iter().map(|w| Inst::Store { ty: Ty::I64, ptr: p, off: 8 * w, val: x });
            f.blocks[0].insts.extend(stores);
            f.blocks[0].term = Terminator::Ret(vec![]);
            f
        };
        // `slot = (_, 2); make(&slot); slot.word`
        let caller = |word: u32| {
            let mut f = SsaFn::new(0, "caller".into());
            f.new_block();
            let (a, two, x) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64));
            let slot = f.new_slot(16, 8, 0);
            f.blocks[0].insts = vec![
                Inst::Const { dst: two, ty: Ty::I64, val: 2 },
                Inst::SlotStore { ty: Ty::I64, slot, off: 8, val: two },
                Inst::StackAddr { dst: a, slot, off: 0 },
                call(CallTarget::Direct(1), &[a], &[]),
                Inst::SlotLoad { dst: x, ty: Ty::I64, slot, off: 8 * word },
            ];
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x)]);
            f
        };
        let world = |words: &[i32]| World { fns: vec![None, Some(make(words))], ..World::default() };
        let (old, new, short) = (world(&[0]), world(&[0, 1]), world(&[1]));
        let differ = |f: &SsaFn, g: &SsaFn, new: &World| {
            differs_between((&old, f), (new, g), 0..4, &mut Ran::default()).is_some()
        };
        let made = |w: &World| w.fns[1].clone().unwrap();
        assert!(!differ(&made(&old), &made(&new), &new), "one word more");
        assert!(differ(&made(&old), &made(&short), &short), "a word of the result is missing");
        assert!(!differ(&caller(0), &caller(0), &new), "a caller that reads what it gets");
        assert!(differ(&caller(1), &caller(1), &new), "a caller that reads the other word, too");
    }

    #[test]
    fn undefined_bits_go_where_they_can() {
        let (a, u) = (V::new(0xF0, 8), V::undef(4));
        let bin = |op, a, b| int_bin(op, 8, a, b).unwrap();
        assert_eq!(bin(IntBinOp::And, a, u), V::default());
        assert_eq!(bin(IntBinOp::Or, a, u).u, 0x0F);
        assert_eq!(bin(IntBinOp::Add, V::new(1, 8), V { v: 0, u: 0x10 }).u, 0xF0);
        assert_eq!(icmp(ICmpOp::Eq, 8, a, u), V::default());
        assert_eq!(icmp(ICmpOp::ULt, 8, a, u).u, 1);
        assert_eq!(V { v: 0x80, u: 0 }.sext(8, 32).v, 0xFFFF_FF80);
        assert_eq!(int_ovf(OvfOp::MulS, 8, V::new(0x80, 8), V::new(0xFF, 8)).unwrap(), (V::new(0x80, 8), V::new(1, 8)));
    }

    /// `slot = x; f(&slot)`, with and without the store.
    #[test]
    fn a_missing_store_is_seen_by_the_callee() {
        let mut callee = SsaFn::new(1, "read".into());
        callee.new_block();
        let (p, v) = (callee.new_val(Ty::Ptr), callee.new_val(Ty::I64));
        callee.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
        callee.blocks[0].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: v, ty: Ty::I64, ptr: p, off: 0 },
        ];
        callee.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
        let mut f = unary(Ty::I64, IntBinOp::Add, 1);
        let slot = f.new_slot(8, 8, 0);
        let (a, r) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        f.blocks[0].insts.extend([
            Inst::SlotStore { ty: Ty::I64, slot, off: 0, val: Val(1) },
            Inst::StackAddr { dst: a, slot, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, a)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        let w = World { fns: vec![None, Some(callee)], ..World::default() };
        let mut ran = Ran::default();
        assert_eq!(differs(&w, &f, &f, 0..40, &mut ran), None);
        assert!(ran.inputs > 30);
        let mut without = f.clone();
        without.blocks[0].insts.remove(2);
        assert!(differs(&w, &f, &without, 0..40, &mut Ran::default()).is_some());
    }

    /// `let x = *p; if c != 0 { x } else { 0 }`, with the load before the branch or behind it.
    #[test]
    fn a_load_nobody_asked_for_is_seen() {
        let build = |early: bool| {
            let mut f = unary(Ty::I64, IntBinOp::Add, 0);
            let (p, x, z) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.params.push((AbiReg::Gpr(1), Ty::Ptr, p));
            let (yes, no) = (f.new_block(), f.new_block());
            f.blocks[0].insts.insert(1, Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) });
            let load = Inst::Load { dst: x, ty: Ty::I64, ptr: p, off: 0 };
            f.blocks[if early { 0 } else { yes.index() }].insts.push(load);
            f.blocks[no.index()].insts.push(Inst::Const { dst: z, ty: Ty::I64, val: 0 });
            f.blocks[0].term = Terminator::BrIf { cond: Val(0), then_bb: yes, else_bb: no };
            f.blocks[yes.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x)]);
            f.blocks[no.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
            f
        };
        let (late, early) = (build(false), build(true));
        let w = World::default();
        assert_eq!(pointers(&w, &late), 2);
        assert_eq!(differs(&w, &early, &late, 0..60, &mut Ran::default()), None);
        assert!(differs(&w, &late, &early, 0..60, &mut Ran::default()).is_some());
    }

    /// `*p = 1; *q = 2; *p`, and what a pass makes of it that takes two parameters for different objects.
    #[test]
    fn equal_pointers_are_tried() {
        let mut f = unary(Ty::I64, IntBinOp::Add, 0);
        let (q, one, two, got) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.params.push((AbiReg::Gpr(1), Ty::Ptr, q));
        f.blocks[0].insts.insert(1, Inst::Param { dst: q, ty: Ty::Ptr, reg: AbiReg::Gpr(1) });
        f.blocks[0].insts.extend([
            Inst::Const { dst: one, ty: Ty::I64, val: 1 },
            Inst::Const { dst: two, ty: Ty::I64, val: 2 },
            Inst::Store { ty: Ty::I64, ptr: Val(0), off: 0, val: one },
            Inst::Store { ty: Ty::I64, ptr: q, off: 0, val: two },
            Inst::Load { dst: got, ty: Ty::I64, ptr: Val(0), off: 0 },
        ]);
        f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, got)]);
        let mut wrong = f.clone();
        wrong.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, one)]);
        let w = World::default();
        assert_eq!(pointers(&w, &f), 3);
        assert!(differs(&w, &f, &wrong, 0..60, &mut Ran::default()).is_some());
        // Unless the types say that nobody else has the pointer (`&mut`).
        let mut w = World::default();
        w.known.insert((f.func_id, 0), Known { own: true, nonnull: true, readonly: false, deref: 8 });
        assert_eq!(differs(&w, &f, &wrong, 0..60, &mut Ran::default()), None);
    }

    /// A pass that leaves the use of a value where its definition was not run.
    #[test]
    fn a_value_nobody_computed_is_undefined() {
        let good = unary(Ty::I64, IntBinOp::Mul, 0);
        let mut wrong = good.clone();
        wrong.blocks[0].insts.pop();
        let w = World::default();
        assert_eq!(differs(&w, &good, &good, 0..4, &mut Ran::default()), None);
        assert!(differs(&w, &good, &wrong, 0..4, &mut Ran::default()).is_some());
    }

    /// `if x == 0x8000_0000_0000_0123 { 1 } else { 2 }`: nobody guesses that.
    #[test]
    fn numbers_of_the_function_are_tried() {
        let build = |yes: u64| {
            let mut f = unary(Ty::I64, IntBinOp::Add, 0);
            let (a, b) = (f.new_val(Ty::I64), f.new_val(Ty::I64));
            let (then_bb, else_bb) = (f.new_block(), f.new_block());
            let imm = 1 << 63 | 0x123;
            f.blocks[0].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: Val(0), imm, then_bb, else_bb };
            for (b, v, val) in [(then_bb, a, yes), (else_bb, b, 2)] {
                f.blocks[b.index()].insts.push(Inst::Const { dst: v, ty: Ty::I64, val });
                f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
            }
            f
        };
        let w = World::default();
        let mut ran = Ran::default();
        assert_eq!(differs(&w, &build(1), &build(1), 0..24, &mut ran), None);
        assert_eq!(ran.blocks, [true; 3]);
        assert!(differs(&w, &build(1), &build(3), 0..24, &mut Ran::default()).is_some());
    }

    /// `f(p) = (*p).wrapping_add(24).is_null()`, or as if a sum were never 0. A step inside of an object is never 0
    /// (`Inst::address_step`), so with `add` instead of `wrapping_add` the two are the same.
    #[test]
    fn sums_that_are_0_are_tried() {
        let build = |ty: Ty, never: bool| {
            let mut f = SsaFn::new(0, "f".into());
            f.new_block();
            let [p, x, q, r] = [Ty::Ptr, ty, ty, Ty::I8].map(|t| f.new_val(t));
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            f.blocks[0].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Load { dst: x, ty, ptr: p, off: 0 },
                Inst::IntBinImm { dst: q, ty, op: IntBinOp::Add, lhs: x, imm: 24 },
                match never {
                    true => Inst::Const { dst: r, ty: Ty::I8, val: 0 },
                    false => Inst::ICmpImm { dst: r, ty, op: ICmpOp::Eq, lhs: q, imm: 0 },
                },
            ];
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, r)]);
            f
        };
        let w = World::default();
        let differ = |ty| differs(&w, &build(ty, false), &build(ty, true), 0..24, &mut Ran::default());
        assert!(differ(Ty::I64).is_some());
        assert_eq!(differ(Ty::Ptr), None);
    }

    /// `f(x) = g(x) + 1`, where `g` returns `x + 5` in another register than before.
    #[test]
    fn callers_and_callees_change_together() {
        let f = |from: u8| {
            let mut f = unary(Ty::I64, IntBinOp::Add, 1);
            let (x, sum) = (f.new_val(Ty::I64), f.new_val(Ty::I64));
            let [param, _] = &f.blocks[0].insts[..] else { panic!() };
            f.blocks[0].insts = vec![
                param.clone(),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, Val(0))],
                    rets: vec![(AbiReg::Gpr(from), Ty::I64, x)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBinImm { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 1 },
            ];
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
            f
        };
        let g = |to: u8| {
            let mut g = unary(Ty::I64, IntBinOp::Add, 5);
            g.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(to), Ty::I64, Val(1))]);
            g
        };
        let world = |from: u8, to: u8| World { fns: vec![Some(f(from)), Some(g(to))], ..World::default() };
        let (old, new, forgotten) = (world(0, 0), world(3, 3), world(0, 3));
        let (a, b, c) = (f(0), f(3), f(0));
        let differs = |new, after| differs_between((&old, &a), (new, after), 0..8, &mut Ran::default());
        assert_eq!(differs(&new, &b), None);
        assert!(differs(&forgotten, &c).is_some());
        assert_eq!(signature(&old, &a), signature(&new, &b));
        assert_ne!(signature(&old, &g(0)), signature(&new, &g(3)));
    }

    /// `f(p)` sets `p[0]` to 0 and reads `p[far]`, or puts that back as well.
    #[test]
    fn old_values_go_back_on_the_same_page_only() {
        let build = |far: i32, back: bool| {
            let mut f = SsaFn::new(0, "f".into());
            f.new_block();
            let (p, zero, x) = (f.new_val(Ty::Ptr), f.new_val(Ty::I8), f.new_val(Ty::I8));
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            let store = |val: Val, off: i32| Inst::Store { ty: Ty::I8, ptr: p, off, val };
            f.blocks[0].insts = vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: zero, ty: Ty::I8, val: 0 },
                Inst::Load { dst: x, ty: Ty::I8, ptr: p, off: far },
                store(zero, 0),
            ];
            if back {
                f.blocks[0].insts.push(store(x, far));
            }
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, x)]);
            f
        };
        let w = World::default();
        let differs = |far: i32| differs(&w, &build(far, false), &build(far, true), 0..200, &mut Ran::default());
        assert_eq!(differs(1), None);
        for far in [8, 60, 500] {
            assert!(differs(far).is_some_and(|e| e.contains("did not write")), "{far} bytes away, behind the border");
        }
    }

    #[test]
    fn vector_operations() {
        let v = |x: u128| V::new(x, 128);
        let bytes = |b: [u8; 16]| V::new(u128::from_le_bytes(b), 128);
        let up: [u8; 16] = std::array::from_fn(|k| k as u8);
        let (a, b) = (bytes(up), bytes(up.map(|x| x + 100)));
        let bin = |e, op, a, b| vec_bin(e, op, a, b).unwrap();
        let un = |e, op, a| vec_un(e, op, a).unwrap();
        use VecElem::*;
        assert_eq!(
            bin(I8, VecBinOp::ZipLo, a, b),
            bytes([0, 100, 1, 101, 2, 102, 3, 103, 4, 104, 5, 105, 6, 106, 7, 107])
        );
        assert_eq!(bin(I8, VecBinOp::ZipHi, a, b).v.to_le_bytes()[..4], [8, 108, 9, 109]);
        assert_eq!(bin(I16, VecBinOp::UnzipOdd, a, b).v.to_le_bytes()[6..10], [14, 15, 102, 103]);
        assert_eq!(bin(I8, VecBinOp::AddP, a, b).v.to_le_bytes()[6..10], [25, 29, 201, 205]);
        assert_eq!(bin(I8, VecBinOp::MulWideHiU, a, b).v & 0xFFFF, 8 * 108);
        assert_eq!(bin(I8, VecBinOp::MulWideLoS, v(0xFF), v(2)), v(0xFFFE));
        assert_eq!(bin(I8, VecBinOp::AbsDiffS, v(0x80), v(0x7F)), v(0xFF));
        assert_eq!(bin(I8, VecBinOp::AddSatS, v(0x7F), v(1)), v(0x7F));
        assert_eq!(bin(I8, VecBinOp::SubSatU, v(1), v(2)), v(0));
        assert_eq!(bin(I16, VecBinOp::Shl, v(3), v(17)), v(6));
        let nan = f32::NAN.to_bits() as u128;
        assert_eq!(bin(F32, VecBinOp::CmEq, v(nan), v(nan)).v as u32, 0);
        assert_eq!(bin(I32, VecBinOp::CmEq, v(nan), v(nan)).v as u32, !0);
        assert_eq!(un(I8, VecUnOp::ExtHiS, v(0x80 << 64)), v(0xFF80));
        assert_eq!(un(I32, VecUnOp::Reverse, v(7)), v(7 << 96));
        assert_eq!(un(I8, VecUnOp::AddPairsWideU, v(0xFFFF)), v(0x1FE));
        assert_eq!(un(F32, VecUnOp::FltToIntU, v((-1.5f32).to_bits() as u128)), v(0));
        assert_eq!(un(I32, VecUnOp::IntToFltU, v(0xFFFF_FFFF)).v as u32, (u32::MAX as f32).to_bits());
        // An undefined lane stays in its place.
        let half = V { v: 0, u: 0xFF };
        assert_eq!(bin(I8, VecBinOp::Add, half, a).u, 0xFF);
        assert_eq!(bin(I8, VecBinOp::ZipLo, a, half).u, 0xFF00);
    }
}
