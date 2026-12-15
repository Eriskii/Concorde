//! The global token buffer with syntax contexts, the source text it points into, and token-level helpers.
//!
//! Tokens follow the `concorde-lex` contract (`kind`, `flags`, `lo`, `hi`, `aux`). Expansion appends tokens to the same
//! buffer, so a token index names a token for ever and a fragment is just a range. Two additions:
//!
//! * `ctx` (u32 per token): the syntax context (see `hygiene`). Lexed tokens are context 0.
//! * `F_INVIS` (flag bit 4) on a paren token: an invisible group around an interpolated `expr` or `ty` fragment.
//!   The parser treats it as an ordinary paren (so the arena gets `E_PAREN` / `TY_PAREN`), consumers treat it as
//!   transparent, and the matcher never matches it against a literal `(`.
//! * `F_ALONE` (flag bit 6): the token's spacing is rustc's `Alone` (`stringify!`), set on substituted fragments.
//!
//! Literals read their text from `src[lo..hi]`. Synthesized literals (`stringify!`, `concat!`, `${index()}`) live in
//! an extension of the source (`Source::ext`): offsets at or above `EXT_BASE` index the extension, so files can be
//! added to the base after text was synthesized.

pub use concorde_lex::token::NO_SYM;

pub mod kind {
    pub const IDENT: u8 = 0;
    pub const LIFETIME: u8 = 1;
    pub const LIT_INT: u8 = 2;
    pub const LIT_FLOAT: u8 = 3;
    pub const LIT_CHAR: u8 = 4;
    pub const LIT_BYTE: u8 = 5;
    pub const LIT_STR: u8 = 6;
    pub const LIT_BYTE_STR: u8 = 7;
    pub const LIT_C_STR: u8 = 8;
    pub const LIT_RAW_STR: u8 = 9;
    pub const LIT_RAW_BYTE_STR: u8 = 10;
    pub const LIT_RAW_C_STR: u8 = 11;
    pub const PUNCT: u8 = 12;
    pub const OPEN_PAREN: u8 = 13;
    pub const CLOSE_PAREN: u8 = 14;
    pub const OPEN_BRACKET: u8 = 15;
    pub const CLOSE_BRACKET: u8 = 16;
    pub const OPEN_BRACE: u8 = 17;
    pub const CLOSE_BRACE: u8 = 18;
    pub const DOC: u8 = 19;
    pub const ERROR: u8 = 20;

    #[inline]
    pub fn is_lit(k: u8) -> bool {
        (LIT_INT..=LIT_RAW_C_STR).contains(&k)
    }
    #[inline]
    pub fn is_open(k: u8) -> bool {
        k == OPEN_PAREN || k == OPEN_BRACKET || k == OPEN_BRACE
    }
    #[inline]
    pub fn is_close(k: u8) -> bool {
        k == CLOSE_PAREN || k == CLOSE_BRACKET || k == CLOSE_BRACE
    }
}

pub const F_JOINT: u8 = 1;
pub const F_RAW: u8 = 2;
pub const F_INVIS: u8 = 1 << 4;
/// Flag bit 6: rustc gives the token `Spacing::Alone` whatever followed it in its source (`print::tts_to_string`): an
/// identifier or lifetime substituted for `$x:ident` / `$x:lifetime` (rustc's `NtIdent` / `NtLifetime`, which the
/// identifier rules of rustc's `space_between` do not apply to), or the last token of a fragment of another kind but
/// `tt` that is not wrapped in invisible parentheses (rustc's invisible group around it is `Alone`). The transcriber
/// sets it (`plan::PF_ALONE`); the parser ignores it.
pub const F_ALONE: u8 = 1 << 6;
/// `aux` of the identifier token that `$crate` becomes. Its context says which crate's macro produced it.
pub const DOLLAR_CRATE: u32 = 0xFFFF_FFF0;
pub const NONE: u32 = u32::MAX;

/// Struct-of-arrays token buffer.
#[derive(Default, Clone)]
pub struct Toks {
    pub kind: Vec<u8>,
    pub flags: Vec<u8>,
    pub lo: Vec<u32>,
    pub hi: Vec<u32>,
    pub aux: Vec<u32>,
    pub ctx: Vec<u32>,
}

impl Toks {
    #[inline]
    pub fn len(&self) -> usize {
        self.kind.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.kind.is_empty()
    }
    pub fn reserve(&mut self, additional: usize) {
        self.kind.reserve(additional);
        self.flags.reserve(additional);
        self.lo.reserve(additional);
        self.hi.reserve(additional);
        self.aux.reserve(additional);
        self.ctx.reserve(additional);
    }
    pub fn push(&mut self, kind: u8, flags: u8, lo: u32, hi: u32, aux: u32, ctx: u32) -> u32 {
        let i = self.kind.len() as u32;
        self.kind.push(kind);
        self.flags.push(flags);
        self.lo.push(lo);
        self.hi.push(hi);
        self.aux.push(aux);
        self.ctx.push(ctx);
        i
    }
    /// Sets the length of every column.
    ///
    /// # Safety
    /// Every column has `n` initialized elements (as `Vec::set_len`).
    pub unsafe fn set_len(&mut self, n: usize) {
        // SAFETY: the caller's contract.
        unsafe {
            self.kind.set_len(n);
            self.flags.set_len(n);
            self.lo.set_len(n);
            self.hi.set_len(n);
            self.aux.set_len(n);
            self.ctx.set_len(n);
        }
    }
    /// Truncates every column to length `n`.
    pub fn truncate(&mut self, n: usize) {
        self.kind.truncate(n);
        self.flags.truncate(n);
        self.lo.truncate(n);
        self.hi.truncate(n);
        self.aux.truncate(n);
        self.ctx.truncate(n);
    }
    /// Moves the tokens from `from` on down to `to` (`to <= from`), dropping the tokens between.
    pub fn move_down(&mut self, from: usize, to: usize) {
        let n = self.len();
        self.kind.copy_within(from..n, to);
        self.flags.copy_within(from..n, to);
        self.lo.copy_within(from..n, to);
        self.hi.copy_within(from..n, to);
        self.aux.copy_within(from..n, to);
        self.ctx.copy_within(from..n, to);
        self.truncate(to + (n - from));
    }
    pub fn copy_from(&mut self, i: usize, ctx: u32) {
        self.push(self.kind[i], self.flags[i], self.lo[i], self.hi[i], self.aux[i], ctx);
    }
    /// Appends a copy of tokens `a..b` (with their contexts): `copy_from(i, ctx[i])` for each, column by column.
    pub fn copy_range(&mut self, a: usize, b: usize) {
        self.kind.extend_from_within(a..b);
        self.flags.extend_from_within(a..b);
        self.lo.extend_from_within(a..b);
        self.hi.extend_from_within(a..b);
        self.aux.extend_from_within(a..b);
        self.ctx.extend_from_within(a..b);
    }
    #[inline]
    pub fn view(&self) -> TokView<'_> {
        TokView { kind: &self.kind, flags: &self.flags, aux: &self.aux }
    }
    /// Copies the lexer's output (the first `n` tokens), all in context 0.
    pub fn from_slices(kind: &[u8], flags: &[u8], lo: &[u32], hi: &[u32], aux: &[u32]) -> Toks {
        let n = kind.len();
        Toks {
            kind: kind.to_vec(),
            flags: flags.to_vec(),
            lo: lo.to_vec(),
            hi: hi.to_vec(),
            aux: aux.to_vec(),
            ctx: vec![0; n],
        }
    }
}

/// The three arrays the matcher and the fragment recognizers read.
#[derive(Clone, Copy)]
pub struct TokView<'a> {
    pub kind: &'a [u8],
    pub flags: &'a [u8],
    pub aux: &'a [u32],
}

/// Offsets at or above this value in `lo`/`hi` index `Source::ext`.
pub const EXT_BASE: u32 = 0x8000_0000;

/// Source bytes: the loaded files plus an extension for synthesized text.
#[derive(Clone)]
pub struct Source {
    pub base: Vec<u8>,
    pub ext: Vec<u8>,
}

/// Decimal texts of 0..NUM_TEXTS at the start of the extension, so `${index()}` and `${count()}` need no new text.
pub const NUM_TEXTS: u32 = 1024;

impl Source {
    pub fn new(base: Vec<u8>) -> Source {
        static NUM_EXT: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        let ext = NUM_EXT
            .get_or_init(|| {
                let mut v = Vec::with_capacity(3072);
                for i in 0..NUM_TEXTS {
                    use std::io::Write;
                    let _ = write!(&mut v, "{i}");
                }
                v
            })
            .clone();
        Source { base, ext }
    }
    #[inline]
    pub fn text(&self, lo: u32, hi: u32) -> &[u8] {
        if lo >= EXT_BASE {
            &self.ext[(lo - EXT_BASE) as usize..(hi - EXT_BASE) as usize]
        } else {
            &self.base[lo as usize..hi as usize]
        }
    }
    /// Appends `bytes` to the extension and returns its `(lo, hi)`.
    pub fn add(&mut self, bytes: &[u8]) -> (u32, u32) {
        let lo = EXT_BASE as usize + self.ext.len();
        self.ext.extend_from_slice(bytes);
        (lo as u32, (lo + bytes.len()) as u32)
    }
    /// `(lo, hi)` of the decimal text of `n` (`n < NUM_TEXTS`).
    pub fn num_text(&self, n: u32) -> (u32, u32) {
        debug_assert!(n < NUM_TEXTS);
        let off = |k: u32| -> u32 {
            // Offsets of "0".."1023" concatenated: 10 one-digit, 90 two-digit, 900 three-digit, 24 four-digit.
            if k < 10 {
                k
            } else if k < 100 {
                10 + (k - 10) * 2
            } else if k < 1000 {
                190 + (k - 100) * 3
            } else {
                2890 + (k - 1000) * 4
            }
        };
        let lo = EXT_BASE + off(n);
        let len = if n < 10 {
            1
        } else if n < 100 {
            2
        } else if n < 1000 {
            3
        } else {
            4
        };
        (lo, lo + len)
    }
}

/// Symbol table: text of every symbol id, extended by dynamically interned names.
#[derive(Clone, Default)]
pub struct Symbols {
    pub lo: Vec<u32>,
    pub hi: Vec<u32>,
    index: Option<SymIndex>,
}

/// Text -> id: an open-addressing table of `(hash32 << 32) | id` (no key is stored; the 32-bit hash tag rejects
/// collisions without chasing `lo`/`hi`/`src.base` cache lines).
#[derive(Clone)]
struct SymIndex {
    slots: Vec<u64>,
    mask: usize,
    n: usize,
}

const EMPTY_SLOT: u64 = u64::MAX;

#[inline]
fn text_hash(b: &[u8]) -> u32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ b.len() as u64;
    let mut chunks = b.chunks_exact(8);
    for c in chunks.by_ref() {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut w = [0u8; 8];
        w[..rem.len()].copy_from_slice(rem);
        h = (h.rotate_left(5) ^ u64::from_le_bytes(w)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    (h ^ (h >> 32)) as u32
}

/// Inserts `id` into `ix` unless a symbol with the same text is there (`text` gives a symbol's text).
#[inline]
fn insert_with<'a>(text: impl Fn(u32) -> &'a [u8], ix: &mut SymIndex, id: u32) {
    let t = text(id);
    let h = text_hash(t);
    let tag = (h as u64) << 32;
    let mut i = (h as usize) & ix.mask;
    loop {
        let slot = ix.slots[i];
        if slot == EMPTY_SLOT {
            ix.slots[i] = tag | (id as u64);
            ix.n += 1;
            return;
        }
        // The first id with a text wins (`r#fn` and `fn` are one symbol, pre-seeded ones that never occur too).
        if (slot & 0xFFFF_FFFF_0000_0000) == tag && text(slot as u32) == t {
            return;
        }
        i = (i + 1) & ix.mask;
    }
}

impl Symbols {
    pub fn new(lo: Vec<u32>, hi: Vec<u32>) -> Symbols {
        Symbols { lo, hi, index: None }
    }
    /// Clones only the `(lo, hi)` tables without the interning hash index (rebuilt lazily on demand).
    pub fn clone_tables(&self) -> Symbols {
        Symbols { lo: self.lo.clone(), hi: self.hi.clone(), index: None }
    }
    pub fn len(&self) -> usize {
        self.lo.len()
    }
    pub fn is_empty(&self) -> bool {
        self.lo.is_empty()
    }
    pub fn text<'a>(&self, src: &'a Source, id: u32) -> &'a [u8] {
        let i = id as usize;
        if i >= self.lo.len() {
            return b"";
        }
        if self.lo[i] == u32::MAX {
            return concorde_lex::sym::PRESEEDED.get(i).map_or(&b""[..], |s| s.as_bytes());
        }
        src.text(self.lo[i], self.hi[i])
    }
    /// Builds the text index (needed before `peek`).
    pub fn prepare(&mut self, src: &Source) {
        self.ensure_index(src);
    }
    /// Id of the symbol with this text if the index (see `prepare`) knows it.
    pub fn peek(&self, src: &Source, text: &[u8]) -> Option<u32> {
        self.lookup(src, text, self.index.as_ref()?)
    }
    #[inline]
    fn lookup(&self, src: &Source, text: &[u8], ix: &SymIndex) -> Option<u32> {
        let h = text_hash(text);
        let tag = (h as u64) << 32;
        let mut i = (h as usize) & ix.mask;
        loop {
            let slot = ix.slots[i];
            if slot == EMPTY_SLOT {
                return None;
            }
            if (slot & 0xFFFF_FFFF_0000_0000) == tag {
                let id = slot as u32;
                if self.text(src, id) == text {
                    return Some(id);
                }
            }
            i = (i + 1) & ix.mask;
        }
    }
    fn build(&self, src: &Source) -> SymIndex {
        self.build_with(|id| self.text(src, id))
    }
    fn build_with<'a>(&self, text: impl Fn(u32) -> &'a [u8]) -> SymIndex {
        let cap = (self.lo.len() * 2 + 4096).next_power_of_two();
        let mut ix = SymIndex { slots: vec![EMPTY_SLOT; cap], mask: cap - 1, n: 0 };
        for id in 0..self.lo.len() as u32 {
            insert_with(&text, &mut ix, id);
        }
        ix
    }
    /// Builds the text index (see `prepare`) from `base`, the bytes the source's `base` holds or will hold, so it can
    /// be built before the source exists (`concorde-front` builds it while the loader's columns are copied). Every
    /// symbol's text must be in `base` or pre-seeded.
    pub fn prepare_over(&mut self, base: &[u8]) {
        let (lo, hi) = (&self.lo, &self.hi);
        self.index = Some(self.build_with(|id| {
            let i = id as usize;
            if lo[i] == u32::MAX {
                concorde_lex::sym::PRESEEDED.get(i).map_or(&b""[..], |s| s.as_bytes())
            } else {
                &base[lo[i] as usize..hi[i] as usize]
            }
        }));
    }
    pub(crate) fn ensure_index(&mut self, src: &Source) {
        if self.index.is_none() {
            self.index = Some(self.build(src));
        }
    }
    /// Id of the symbol with this text, if there is one.
    pub fn find(&mut self, src: &Source, text: &[u8]) -> Option<u32> {
        self.ensure_index(src);
        self.peek(src, text)
    }
    /// Id of the symbol with this text, creating it (text appended to the source extension) if it is new.
    pub fn intern(&mut self, src: &mut Source, text: &[u8]) -> u32 {
        self.ensure_index(src);
        let h = text_hash(text);
        let tag = (h as u64) << 32;
        let ix = self.index.as_ref().unwrap();
        let mut i = (h as usize) & ix.mask;
        loop {
            let slot = ix.slots[i];
            if slot == EMPTY_SLOT {
                break;
            }
            if (slot & 0xFFFF_FFFF_0000_0000) == tag {
                let id = slot as u32;
                if self.text(src, id) == text {
                    return id;
                }
            }
            i = (i + 1) & ix.mask;
        }
        let (lo, hi) = src.add(text);
        let id = self.lo.len() as u32;
        self.lo.push(lo);
        self.hi.push(hi);
        let need_grow = {
            let ix = self.index.as_mut().unwrap();
            if (ix.n + 1) * 2 > ix.slots.len() {
                true
            } else {
                ix.slots[i] = tag | (id as u64);
                ix.n += 1;
                false
            }
        };
        if need_grow {
            self.index = Some(self.build(src));
        }
        id
    }
}

/// Index of the delimiter closing the group opened at `pos`, or `end` if it does not close before `end`.
#[inline]
pub fn group_end(v: &TokView, pos: usize, end: usize) -> usize {
    const _: () = assert!(
        kind::OPEN_PAREN == 13
            && kind::CLOSE_PAREN == 14
            && kind::OPEN_BRACKET == 15
            && kind::CLOSE_BRACKET == 16
            && kind::OPEN_BRACE == 17
            && kind::CLOSE_BRACE == 18
    );
    let mut depth = 0i32;
    let mut i = pos;
    let kinds = v.kind;
    #[cfg(target_arch = "aarch64")]
    let (neon, neon_end) = (concorde_cpu::Capabilities::global().has_neon(), end.min(kinds.len()));
    while i < end {
        #[cfg(target_arch = "aarch64")]
        if neon && depth > 0 && i + 16 <= neon_end {
            use std::arch::aarch64::*;
            // SAFETY: `i + 16 <= neon_end <= kinds.len()` and NEON is standard on aarch64.
            unsafe {
                let lo = vdupq_n_u8(kind::OPEN_PAREN);
                let lim = vdupq_n_u8(6);
                while i + 16 <= neon_end {
                    let blk = vld1q_u8(kinds.as_ptr().add(i));
                    let mask = vcltq_u8(vsubq_u8(blk, lo), lim);
                    if vmaxvq_u8(mask) != 0 {
                        break;
                    }
                    i += 16;
                }
            }
            if i >= end {
                break;
            }
        }
        let d = kinds[i].wrapping_sub(kind::OPEN_PAREN);
        if d < 6 {
            depth += 1 - 2 * ((d & 1) as i32);
            if depth == 0 {
                return i;
            }
        }
        i += 1;
    }
    end
}

/// Number of tokens of the glued operator at `pos` (1 for anything else), by rustc's gluing rules.
#[inline]
pub fn glue_len(v: &TokView, pos: usize, end: usize) -> usize {
    if v.kind[pos] != kind::PUNCT || v.flags[pos] & F_JOINT == 0 || pos + 1 >= end || v.kind[pos + 1] != kind::PUNCT {
        return 1;
    }
    let (a, b) = (v.aux[pos] as u8, v.aux[pos + 1] as u8);
    let two = matches!(
        (a, b),
        (b'=', b'=')
            | (b'=', b'>')
            | (b'!', b'=')
            | (b'<', b'=')
            | (b'>', b'=')
            | (b'<', b'<')
            | (b'>', b'>')
            | (b'<', b'-')
            | (b'-', b'>')
            | (b'&', b'&')
            | (b'|', b'|')
            | (b'.', b'.')
            | (b':', b':')
            | (b'+' | b'-' | b'*' | b'/' | b'%' | b'^' | b'&' | b'|', b'=')
    );
    if !two {
        return 1;
    }
    if v.flags[pos + 1] & F_JOINT != 0 && pos + 2 < end && v.kind[pos + 2] == kind::PUNCT {
        let c = v.aux[pos + 2] as u8;
        if matches!((a, b, c), (b'<', b'<', b'=') | (b'>', b'>', b'=') | (b'.', b'.', b'.') | (b'.', b'.', b'=')) {
            return 3;
        }
    }
    2
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group_end_scalar(v: &TokView, pos: usize, end: usize) -> usize {
        let mut depth = 0i32;
        for i in pos..end {
            let k = v.kind[i];
            if kind::is_open(k) {
                depth += 1;
            } else if kind::is_close(k) {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
        }
        end
    }

    #[test]
    fn group_end_neon_matches_scalar() {
        let mut kinds = Vec::new();
        kinds.push(kind::OPEN_BRACE);
        for _ in 0..37 {
            kinds.push(kind::IDENT);
        }
        kinds.push(kind::OPEN_PAREN);
        for _ in 0..19 {
            kinds.push(kind::PUNCT);
        }
        kinds.push(kind::OPEN_BRACKET);
        kinds.push(kind::CLOSE_BRACKET);
        for _ in 0..16 {
            kinds.push(kind::DOC);
        }
        kinds.push(kind::CLOSE_PAREN);
        for _ in 0..53 {
            kinds.push(kind::LIT_INT);
        }
        kinds.push(kind::CLOSE_BRACE);
        kinds.push(kind::IDENT);
        let flags = vec![0u8; kinds.len()];
        let aux = vec![0u32; kinds.len()];
        let v = TokView { kind: &kinds, flags: &flags, aux: &aux };
        for pos in 0..kinds.len() {
            if kind::is_open(kinds[pos]) {
                for end in pos..=kinds.len() {
                    assert_eq!(group_end(&v, pos, end), group_end_scalar(&v, pos, end), "pos={pos} end={end}");
                }
            }
        }
    }
}
