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
pub const F_WEAK: u8 = concorde_lex::TokenFlags::WEAK;
/// Flag bit 6: rustc gives the token `Spacing::Alone` whatever followed it in its source (`print::tts_to_string`): an
/// identifier or lifetime substituted for `$x:ident` / `$x:lifetime` (rustc's `NtIdent` / `NtLifetime`, which the
/// identifier rules of rustc's `space_between` do not apply to), or the last token of a fragment of another kind but
/// `tt` that is not wrapped in invisible parentheses (rustc's invisible group around it is `Alone`). The transcriber
/// sets it (`plan::PF_ALONE`); the parser ignores it.
pub const F_ALONE: u8 = 1 << 6;
/// Interpolated `$e:expr` substitution bounds when the parser needs no invisible parens (`Wrap::None`), so forwarded
/// `$t:tt` and proc macros still see an opaque `Delimiter::None` group. No expression ends in a `DOC` token, so bit 3
/// (`TokenFlags::DOC_BLOCK`, set only on `kind::DOC`) is free on non-doc tokens.
pub(crate) const F_EXPR_OPEN: u8 = 1 << 7;
pub(crate) const F_EXPR_CLOSE: u8 = 1 << 3;
/// `aux` of the identifier token that `$crate` becomes. Its context says which crate's macro produced it.
pub const DOLLAR_CRATE: u32 = 0xFFFF_FFF0;
pub const NONE: u32 = u32::MAX;

/// Shared read-only byte backing for zero-copy `mmap`-backed snapshot prefixes (e.g., `Arc<concorde_load::MappedFile>`
/// or `Arc<Vec<u8>>`).
pub type SharedBytes = std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>;

/// Indexing helper trait for [`PrefixCol::get`], supporting `usize`, `Range<usize>`, and `RangeFrom<usize>` just like
/// `[T]::get`.
pub trait PrefixIndex<T: Copy>: private::Sealed {
    type Output: ?Sized;
    fn get_from(self, col: &PrefixCol<T>) -> Option<&Self::Output>;
}

mod private {
    pub trait Sealed {}
    impl Sealed for usize {}
    impl Sealed for std::ops::Range<usize> {}
    impl Sealed for std::ops::RangeFrom<usize> {}
}

/// Contiguous logical column of `T: Copy` backed by an optional zero-copy read-only `mmap` prefix plus an owned
/// mutable `Vec<T>` tail.
///
/// Snapshot restore (`FrontSnapshot`) mounts the immutable `std` prefix (`src.base`, `toks.lo`, `toks.hi`) directly
/// from the shared read-only `.cpack` `mmap` (0 bytes copied, 0 private dirty pages per worker), while downstream
/// crate loading and macro expansion append into `tail`.
pub struct PrefixCol<T: Copy> {
    owner: Option<SharedBytes>,
    prefix_ptr: *const T,
    prefix_len: usize,
    tail: Vec<T>,
}

// SAFETY: `owner` is `Arc<dyn AsRef<[u8]> + Send + Sync>` keeping the immutable aligned `T` array alive.
unsafe impl<T: Copy + Send + Sync> Send for PrefixCol<T> {}
unsafe impl<T: Copy + Send + Sync> Sync for PrefixCol<T> {}

impl<T: Copy> Default for PrefixCol<T> {
    #[inline]
    fn default() -> Self {
        Self {
            owner: None,
            prefix_ptr: std::ptr::NonNull::dangling().as_ptr(),
            prefix_len: 0,
            tail: Vec::new(),
        }
    }
}

impl<T: Copy> Clone for PrefixCol<T> {
    fn clone(&self) -> Self {
        Self {
            owner: self.owner.clone(),
            prefix_ptr: self.prefix_ptr,
            prefix_len: self.prefix_len,
            tail: self.tail.clone(),
        }
    }
}

impl<T: Copy> From<Vec<T>> for PrefixCol<T> {
    #[inline]
    fn from(tail: Vec<T>) -> Self {
        Self {
            owner: None,
            prefix_ptr: std::ptr::NonNull::dangling().as_ptr(),
            prefix_len: 0,
            tail,
        }
    }
}

impl<T: Copy> std::iter::FromIterator<T> for PrefixCol<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self::from(Vec::from_iter(iter))
    }
}

impl<T: Copy> PrefixCol<T> {
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self::from(Vec::with_capacity(cap))
    }

    /// Mounts a zero-copy read-only prefix of `count` elements at `byte_off` inside `owner` (verifying bounds,
    /// little-endian wire layout for multi-byte `T`, and `align_of::<T>()`), reserving `tail_cap` for future appends.
    /// Returns `None` if unaligned or incompatible so the caller can fall back to an owned copy.
    pub fn from_shared(owner: SharedBytes, byte_off: usize, count: usize, tail_cap: usize) -> Option<Self> {
        if count == 0 {
            return Some(Self::with_capacity(tail_cap));
        }
        let sz = std::mem::size_of::<T>();
        if sz > 1 && !cfg!(target_endian = "little") {
            return None;
        }
        let bytes = (*owner).as_ref();
        let byte_len = count.checked_mul(sz)?;
        let end = byte_off.checked_add(byte_len)?;
        if end > bytes.len() {
            return None;
        }
        // SAFETY: `byte_off <= bytes.len()`.
        let ptr = unsafe { bytes.as_ptr().add(byte_off) };
        if (ptr as usize) % std::mem::align_of::<T>() != 0 {
            return None;
        }
        Some(Self {
            owner: Some(owner),
            prefix_ptr: ptr.cast::<T>(),
            prefix_len: count,
            tail: Vec::with_capacity(tail_cap),
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.prefix_len + self.tail.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.prefix_len == 0 && self.tail.is_empty()
    }

    #[inline]
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    #[inline]
    pub fn prefix(&self) -> &[T] {
        if self.prefix_len == 0 {
            &[]
        } else {
            // SAFETY: bounds, alignment, and lifetime via `self.owner` were verified in `from_shared`.
            unsafe { std::slice::from_raw_parts(self.prefix_ptr, self.prefix_len) }
        }
    }

    #[inline]
    pub fn tail(&self) -> &[T] {
        &self.tail
    }

    #[inline]
    pub fn tail_mut(&mut self) -> &mut Vec<T> {
        &mut self.tail
    }

    #[inline]
    pub fn as_slices(&self) -> (&[T], &[T]) {
        (self.prefix(), &self.tail)
    }

    #[inline]
    pub fn raw_ptrs(&self) -> (*const T, *const T, usize) {
        (self.prefix_ptr, self.tail.as_ptr(), self.prefix_len)
    }

    #[inline]
    pub fn tail_end_mut_ptr(&mut self) -> *mut T {
        // SAFETY: `tail.len() <= tail.capacity()`.
        unsafe { self.tail.as_mut_ptr().add(self.tail.len()) }
    }

    #[inline]
    pub fn get<I: PrefixIndex<T>>(&self, index: I) -> Option<&I::Output> {
        index.get_from(self)
    }

    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.tail.reserve(additional);
    }

    #[inline]
    pub fn push(&mut self, value: T) {
        self.tail.push(value);
    }

    #[inline]
    pub fn extend_from_slice(&mut self, other: &[T]) {
        self.tail.extend_from_slice(other);
    }

    #[inline]
    pub fn extend_from_col(&mut self, other: &Self) {
        let (p, t) = other.as_slices();
        self.tail.reserve(p.len() + t.len());
        self.tail.extend_from_slice(p);
        self.tail.extend_from_slice(t);
    }

    #[inline]
    pub fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        self.tail.extend(iter);
    }

    #[inline]
    pub fn iter(&self) -> std::iter::Chain<std::slice::Iter<'_, T>, std::slice::Iter<'_, T>> {
        self.prefix().iter().chain(self.tail.iter())
    }

    /// Sets the logical length to `n` (`n >= prefix_len`, adjusting `tail` length).
    ///
    /// # Safety
    /// `n >= self.prefix_len` and `tail` has `n - self.prefix_len` initialized elements (as `Vec::set_len`).
    #[inline]
    pub unsafe fn set_len(&mut self, n: usize) {
        debug_assert!(n >= self.prefix_len);
        // SAFETY: caller's contract.
        unsafe { self.tail.set_len(n - self.prefix_len) };
    }

    #[inline]
    pub fn truncate(&mut self, n: usize) {
        if n >= self.prefix_len {
            self.tail.truncate(n - self.prefix_len);
        } else {
            self.tail.clear();
            self.prefix_len = n;
            if n == 0 {
                self.owner = None;
                self.prefix_ptr = std::ptr::NonNull::dangling().as_ptr();
            }
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.owner = None;
        self.prefix_ptr = std::ptr::NonNull::dangling().as_ptr();
        self.prefix_len = 0;
        self.tail.clear();
    }

    /// Materializes any shared read-only prefix into `tail` so the entire column is a single owned mutable `Vec<T>`.
    #[cold]
    pub fn materialize(&mut self) -> &mut Vec<T> {
        if self.prefix_len > 0 {
            let mut v = Vec::with_capacity(self.prefix_len + self.tail.len());
            v.extend_from_slice(self.prefix());
            v.extend_from_slice(&self.tail);
            self.owner = None;
            self.prefix_ptr = std::ptr::NonNull::dangling().as_ptr();
            self.prefix_len = 0;
            self.tail = v;
        }
        &mut self.tail
    }

    pub fn extend_from_within(&mut self, r: std::ops::Range<usize>) {
        if r.start == r.end {
            return;
        }
        if r.end <= self.prefix_len {
            // SAFETY: `r.end <= self.prefix_len`, `prefix_ptr` is disjoint from `self.tail`.
            let src = unsafe { std::slice::from_raw_parts(self.prefix_ptr.add(r.start), r.end - r.start) };
            self.tail.extend_from_slice(src);
        } else if r.start >= self.prefix_len {
            self.tail.extend_from_within(r.start - self.prefix_len..r.end - self.prefix_len);
        } else {
            self.tail.reserve(r.end - r.start);
            // SAFETY: `r.start < self.prefix_len`, `prefix_ptr` is disjoint from `self.tail`.
            let src = unsafe { std::slice::from_raw_parts(self.prefix_ptr.add(r.start), self.prefix_len - r.start) };
            self.tail.extend_from_slice(src);
            self.tail.extend_from_within(0..r.end - self.prefix_len);
        }
    }

    pub fn copy_within(&mut self, src: std::ops::Range<usize>, dst: usize) {
        if dst >= self.prefix_len && src.start >= self.prefix_len {
            self.tail.copy_within(src.start - self.prefix_len..src.end - self.prefix_len, dst - self.prefix_len);
        } else {
            self.materialize().copy_within(src, dst);
        }
    }

    pub fn to_vec(&self) -> Vec<T> {
        let mut v = Vec::with_capacity(self.len());
        v.extend_from_slice(self.prefix());
        v.extend_from_slice(&self.tail);
        v
    }
}

impl<T: Copy> PrefixIndex<T> for usize {
    type Output = T;
    #[inline]
    fn get_from(self, col: &PrefixCol<T>) -> Option<&T> {
        if self < col.prefix_len {
            // SAFETY: `self < col.prefix_len`, bounds verified in `from_shared`.
            Some(unsafe { &*col.prefix_ptr.add(self) })
        } else {
            col.tail.get(self - col.prefix_len)
        }
    }
}

impl<T: Copy> PrefixIndex<T> for std::ops::Range<usize> {
    type Output = [T];
    #[inline]
    fn get_from(self, col: &PrefixCol<T>) -> Option<&[T]> {
        if self.start > self.end || self.end > col.len() {
            return None;
        }
        if self.start == self.end {
            return Some(&[]);
        }
        if self.end <= col.prefix_len {
            col.prefix().get(self)
        } else if self.start >= col.prefix_len {
            col.tail.get(self.start - col.prefix_len..self.end - col.prefix_len)
        } else {
            None
        }
    }
}

impl<T: Copy> PrefixIndex<T> for std::ops::RangeFrom<usize> {
    type Output = [T];
    #[inline]
    fn get_from(self, col: &PrefixCol<T>) -> Option<&[T]> {
        if self.start > col.len() {
            return None;
        }
        if self.start >= col.prefix_len {
            col.tail.get(self.start - col.prefix_len..)
        } else if col.tail.is_empty() {
            col.prefix().get(self.start..)
        } else {
            None
        }
    }
}

impl<T: Copy> std::ops::Index<usize> for PrefixCol<T> {
    type Output = T;
    #[inline]
    fn index(&self, i: usize) -> &T {
        if i < self.prefix_len {
            // SAFETY: `i < self.prefix_len`, bounds verified in `from_shared`.
            unsafe { &*self.prefix_ptr.add(i) }
        } else {
            &self.tail[i - self.prefix_len]
        }
    }
}

impl<T: Copy> std::ops::Index<std::ops::Range<usize>> for PrefixCol<T> {
    type Output = [T];
    #[inline]
    fn index(&self, r: std::ops::Range<usize>) -> &[T] {
        if r.start == r.end && r.start <= self.len() {
            return &[];
        }
        if r.end <= self.prefix_len {
            &self.prefix()[r]
        } else if r.start >= self.prefix_len {
            &self.tail[r.start - self.prefix_len..r.end - self.prefix_len]
        } else {
            panic!("PrefixCol range {}..{} crosses prefix boundary {}", r.start, r.end, self.prefix_len);
        }
    }
}

impl<T: Copy> std::ops::Index<std::ops::RangeFrom<usize>> for PrefixCol<T> {
    type Output = [T];
    #[inline]
    fn index(&self, r: std::ops::RangeFrom<usize>) -> &[T] {
        if r.start >= self.prefix_len {
            &self.tail[r.start - self.prefix_len..]
        } else if self.tail.is_empty() {
            &self.prefix()[r.start..]
        } else {
            panic!("PrefixCol range {}.. crosses prefix boundary {}", r.start, self.prefix_len);
        }
    }
}

impl<T: Copy> std::ops::IndexMut<usize> for PrefixCol<T> {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut T {
        if i >= self.prefix_len {
            &mut self.tail[i - self.prefix_len]
        } else {
            &mut self.materialize()[i]
        }
    }
}

impl<T: Copy + PartialEq> PartialEq for PrefixCol<T> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if self.prefix_len == other.prefix_len {
            return self.prefix() == other.prefix() && self.tail == other.tail;
        }
        self.iter().eq(other.iter())
    }
}

impl<T: Copy + Eq> Eq for PrefixCol<T> {}

impl<T: Copy + PartialEq> PartialEq<[T]> for PrefixCol<T> {
    fn eq(&self, other: &[T]) -> bool {
        self.len() == other.len()
            && self.prefix() == &other[..self.prefix_len]
            && self.tail.as_slice() == &other[self.prefix_len..]
    }
}

impl<T: Copy + PartialEq> PartialEq<Vec<T>> for PrefixCol<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        *self == *other.as_slice()
    }
}

impl<T: Copy + std::fmt::Debug> std::fmt::Debug for PrefixCol<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T: Copy + std::hash::Hash> std::hash::Hash for PrefixCol<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        for item in self.iter() {
            item.hash(state);
        }
    }
}

/// Struct-of-arrays token buffer.
#[derive(Default, Clone)]
pub struct Toks {
    pub kind: Vec<u8>,
    pub flags: Vec<u8>,
    pub lo: PrefixCol<u32>,
    pub hi: PrefixCol<u32>,
    pub aux: Vec<u32>,
    pub ctx: Vec<u32>,
}

macro_rules! for_tok_cols {
    ($self:ident, $op:ident($($arg:expr),*)) => {
        $self.kind.$op($($arg),*);
        $self.flags.$op($($arg),*);
        $self.lo.$op($($arg),*);
        $self.hi.$op($($arg),*);
        $self.aux.$op($($arg),*);
        $self.ctx.$op($($arg),*);
    };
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
        for_tok_cols!(self, reserve(additional));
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
            for_tok_cols!(self, set_len(n));
        }
    }
    /// Truncates every column to length `n`.
    pub fn truncate(&mut self, n: usize) {
        for_tok_cols!(self, truncate(n));
    }
    /// Clears every column.
    pub fn clear(&mut self) {
        for_tok_cols!(self, clear());
    }
    /// Copies tokens `src` to `dst` within every column.
    pub fn copy_within(&mut self, src: std::ops::Range<usize>, dst: usize) {
        for_tok_cols!(self, copy_within(src.clone(), dst));
    }
    /// Moves the tokens from `from` on down to `to` (`to <= from`), dropping the tokens between.
    pub fn move_down(&mut self, from: usize, to: usize) {
        let n = self.len();
        self.copy_within(from..n, to);
        self.truncate(to + (n - from));
    }
    /// Whether token `(k, aux)` carries a symbol id in `aux`.
    #[inline]
    pub fn is_sym(k: u8, aux: u32) -> bool {
        k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && aux != NO_SYM)
    }
    pub fn copy_from(&mut self, i: usize, ctx: u32) {
        self.push(self.kind[i], self.flags[i], self.lo[i], self.hi[i], self.aux[i], ctx);
    }
    /// Appends a copy of tokens `a..b` (with their contexts): `copy_from(i, ctx[i])` for each, column by column.
    pub fn copy_range(&mut self, a: usize, b: usize) {
        for_tok_cols!(self, extend_from_within(a..b));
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
            lo: PrefixCol::from(lo.to_vec()),
            hi: PrefixCol::from(hi.to_vec()),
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
    pub base: PrefixCol<u8>,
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
        Source { base: PrefixCol::from(base), ext }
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
        // Offsets of "0".."1023" concatenated: 10 one-digit, 90 two-digit, 900 three-digit, 24 four-digit.
        let (off, len) = match n {
            0..=9 => (n, 1),
            10..=99 => (10 + (n - 10) * 2, 2),
            100..=999 => (190 + (n - 100) * 3, 3),
            _ => (2890 + (n - 1000) * 4, 4),
        };
        (EXT_BASE + off, EXT_BASE + off + len)
    }
}

/// Symbol table: text of every symbol id, extended by dynamically interned names.
#[derive(Clone, Default)]
pub struct Symbols {
    pub lo: Vec<u32>,
    pub hi: Vec<u32>,
    index: Option<SymIndex>,
}

/// Zero-copy read-only aligned `u64` slot slice backed by a shared byte buffer (e.g. an `mmap`'d `.cpack`).
#[derive(Clone)]
struct MmapU64Slice {
    _owner: SharedBytes,
    ptr: *const u64,
    len: usize,
}

// SAFETY: `_owner` is `Arc<dyn AsRef<[u8]> + Send + Sync>` keeping the immutable aligned `u64` array alive.
unsafe impl Send for MmapU64Slice {}
unsafe impl Sync for MmapU64Slice {}

impl MmapU64Slice {
    fn from_shared(owner: SharedBytes, byte_off: usize, count: usize) -> Option<Self> {
        if !cfg!(target_endian = "little") || count == 0 || !count.is_power_of_two() {
            return None;
        }
        let bytes = (*owner).as_ref();
        let end = byte_off.checked_add(count.checked_mul(8)?)?;
        if end > bytes.len() {
            return None;
        }
        // SAFETY: `byte_off <= bytes.len()`.
        let ptr = unsafe { bytes.as_ptr().add(byte_off) };
        if (ptr as usize) % std::mem::align_of::<u64>() != 0 {
            return None;
        }
        Some(Self { _owner: owner, ptr: ptr.cast::<u64>(), len: count })
    }

    #[inline]
    fn as_slice(&self) -> &[u64] {
        // SAFETY: bounds, alignment, endianness, and lifetime via `_owner` were verified in `from_shared`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// Text -> id: an open-addressing table of `(hash32 << 32) | id` (no key is stored; the 32-bit hash tag rejects
/// collisions without chasing `lo`/`hi`/`src.base` cache lines).
///
/// When restored from a `FrontSnapshot`, `prefix` mounts the immutable `std` table directly from the shared read-only
/// `mmap` (`0` bytes copied, `0` private dirty RAM), while any newly interned symbols go into the small `slots` delta.
#[derive(Clone)]
struct SymIndex {
    prefix: Option<MmapU64Slice>,
    prefix_mask: usize,
    prefix_n: usize,
    slots: Vec<u64>,
    mask: usize,
    n: usize,
}

impl SymIndex {
    fn owned(slots: Vec<u64>, n: usize) -> Self {
        let mask = slots.len().saturating_sub(1);
        Self { prefix: None, prefix_mask: 0, prefix_n: 0, slots, mask, n }
    }

    /// Doubles the mutable `slots` table (or initializes a small `4096`-slot delta table when empty) using the 32-bit
    /// hash tag already stored in each occupied slot (zero `src` reads, zero re-hashing, zero string comparisons) and
    /// inserts `new_entry` (guaranteed distinct from existing entries).
    #[cold]
    fn grow_and_insert(&mut self, new_entry: u64) {
        let new_cap = (self.slots.len() * 2).max(4096);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![EMPTY_SLOT; new_cap];
        for &slot in &self.slots {
            if slot != EMPTY_SLOT {
                let mut j = ((slot >> 32) as usize) & new_mask;
                while new_slots[j] != EMPTY_SLOT {
                    j = (j + 1) & new_mask;
                }
                new_slots[j] = slot;
            }
        }
        let mut j = ((new_entry >> 32) as usize) & new_mask;
        while new_slots[j] != EMPTY_SLOT {
            j = (j + 1) & new_mask;
        }
        new_slots[j] = new_entry;
        self.slots = new_slots;
        self.mask = new_mask;
        self.n += 1;
    }

    /// Merges an immutable `prefix` + mutable `slots` delta into a single flat owned table using the stored 32-bit
    /// hash tags (zero `src` reads, zero re-hashing).
    fn flatten(&mut self) {
        let Some(pref) = self.prefix.take() else {
            return;
        };
        let total = self.prefix_n + self.n;
        let new_cap = (total * 2 + 4096).next_power_of_two();
        let new_mask = new_cap - 1;
        let mut new_slots = vec![EMPTY_SLOT; new_cap];
        for &slot in pref.as_slice().iter().chain(self.slots.iter()) {
            if slot != EMPTY_SLOT {
                let mut j = ((slot >> 32) as usize) & new_mask;
                while new_slots[j] != EMPTY_SLOT {
                    j = (j + 1) & new_mask;
                }
                new_slots[j] = slot;
            }
        }
        self.prefix_mask = 0;
        self.prefix_n = 0;
        self.slots = new_slots;
        self.mask = new_mask;
        self.n = total;
    }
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
        let n = rem.len();
        let mut w = 0u64;
        let mut off = 0usize;
        if n >= 4 {
            w = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]) as u64;
            off = 4;
        }
        if n - off >= 2 {
            w |= (u16::from_le_bytes([rem[off], rem[off + 1]]) as u64) << (off * 8);
            off += 2;
        }
        if off < n {
            w |= (rem[off] as u64) << (off * 8);
        }
        h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    (h ^ (h >> 32)) as u32
}

/// Byte slice of symbol `id` from raw `(lo, hi, base, ext)` tables.
#[inline]
fn sym_slice<'a>(lo: &[u32], hi: &[u32], base: &'a [u8], ext: &'a [u8], id: u32) -> &'a [u8] {
    let i = id as usize;
    let l = lo[i];
    if l == u32::MAX {
        concorde_lex::sym::PRESEEDED.get(i).map_or(&b""[..], |s| s.as_bytes())
    } else if l >= EXT_BASE {
        &ext[(l - EXT_BASE) as usize..(hi[i] - EXT_BASE) as usize]
    } else {
        &base[l as usize..hi[i] as usize]
    }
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
    /// Whether `prepare` (or `intern`) has built the lookup index (required for read-only `peek` calls).
    pub fn is_prepared(&self) -> bool {
        self.index.is_some()
    }
    /// Detaches the prepared text->id open-addressing hash table (`8–16+ MiB` on large builds) so post-expand
    /// cleanup can drop it on a background thread once no further `peek`/`find`/`intern` calls will occur.
    /// Keeps `(lo, hi)` intact for `text(src, id)`; any future `find`/`intern` rebuilds lazily.
    pub fn release_index(&mut self) -> Option<Vec<u64>> {
        self.index.take().map(|ix| ix.slots)
    }
    /// Raw open-addressed hash slots and occupied-entry count of the prepared index, for zero-rebuild snapshot
    /// serialization (`FrontSnapshot`). Returns `None` if a shared `mmap` prefix also has delta entries (call
    /// [`flatten_index`](Self::flatten_index) first if re-serializing an extended snapshot).
    pub fn index_slots(&self) -> Option<(&[u64], usize)> {
        let ix = self.index.as_ref()?;
        match &ix.prefix {
            None => Some((&ix.slots, ix.n)),
            Some(pref) if ix.slots.is_empty() => Some((pref.as_slice(), ix.prefix_n)),
            Some(_) => None,
        }
    }
    /// Whether the prepared lookup index is currently backed by a zero-copy shared `mmap` prefix.
    pub fn has_shared_index(&self) -> bool {
        self.index.as_ref().is_some_and(|ix| ix.prefix.is_some())
    }
    /// Flattens a `(shared prefix + mutable delta)` lookup index into a single flat owned slot array without touching
    /// `src` (only needed when capturing a new snapshot from an already snapshot-extended `Expander`).
    pub fn flatten_index(&mut self) {
        if let Some(ix) = self.index.as_mut() {
            ix.flatten();
        }
    }
    /// Installs a pre-built open-addressed index restored from a snapshot (`slots.len()` must be a non-zero power of
    /// two strictly greater than `n` so lookups always terminate). Returns `true` if installed.
    pub fn set_index_from_slots(&mut self, slots: Vec<u64>, n: usize) -> bool {
        let cap = slots.len();
        if cap == 0 || !cap.is_power_of_two() || n >= cap {
            return false;
        }
        self.index = Some(SymIndex::owned(slots, n));
        true
    }
    /// Mounts a pre-built open-addressed index directly from a zero-copy shared byte buffer (e.g., an `mmap`'d
    /// `.cpack` file) without copying the `4–8 MiB` slot array into private heap memory. Returns `true` if mounted.
    pub fn set_index_from_shared(&mut self, owner: SharedBytes, byte_off: usize, count: usize, n: usize) -> bool {
        if n >= count {
            return false;
        }
        let Some(pref) = MmapU64Slice::from_shared(owner, byte_off, count) else {
            return false;
        };
        self.index = Some(SymIndex {
            prefix: Some(pref),
            prefix_mask: count - 1,
            prefix_n: n,
            slots: Vec::new(),
            mask: 0,
            n: 0,
        });
        true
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
    fn probe_slice(&self, src: &Source, text: &[u8], slots: &[u64], mask: usize, h: u32, tag: u64) -> Result<u32, usize> {
        let mut i = (h as usize) & mask;
        loop {
            let slot = slots[i];
            if slot == EMPTY_SLOT {
                return Err(i);
            }
            if (slot & 0xFFFF_FFFF_0000_0000) == tag {
                let id = slot as u32;
                if self.text(src, id) == text {
                    return Ok(id);
                }
            }
            i = (i + 1) & mask;
        }
    }
    #[inline]
    fn lookup(&self, src: &Source, text: &[u8], ix: &SymIndex) -> Option<u32> {
        let h = text_hash(text);
        let tag = (h as u64) << 32;
        if let Some(pref) = &ix.prefix
            && let Ok(id) = self.probe_slice(src, text, pref.as_slice(), ix.prefix_mask, h, tag)
        {
            return Some(id);
        }
        if !ix.slots.is_empty()
            && let Ok(id) = self.probe_slice(src, text, &ix.slots, ix.mask, h, tag)
        {
            return Some(id);
        }
        None
    }
    fn build(&self, src: &Source) -> SymIndex {
        self.build_with(|id| self.text(src, id))
    }
    fn build_with<'a>(&self, text: impl Fn(u32) -> &'a [u8]) -> SymIndex {
        let cap = (self.lo.len() * 2 + 4096).next_power_of_two();
        let mut ix = SymIndex::owned(vec![EMPTY_SLOT; cap], 0);
        for id in 0..self.lo.len() as u32 {
            insert_with(&text, &mut ix, id);
        }
        ix
    }
    /// Builds the text index (see `prepare`) from `base`, the bytes the source's `base` holds or will hold, so it can
    /// be built before the source exists (`concorde-front` builds it while the loader's columns are copied). Every
    /// symbol's text must be in `base` or pre-seeded.
    pub fn prepare_over(&mut self, base: &[u8]) {
        self.prepare_over_slices(base, &[]);
    }
    /// Parallel version of [`prepare_over`](Self::prepare_over) across `pool`.
    pub fn prepare_over_par(&mut self, base: &[u8], pool: &concorde_cpu::Pool) {
        self.prepare_over_slices_par(base, &[], pool);
    }
    /// Builds the text index from raw `(base, ext)` byte slices (supporting pre-seeded symbols at `u32::MAX`,
    /// synthesized symbols at `>= EXT_BASE` in `ext`, and loaded symbols in `base`), so a snapshot unpacker can build
    /// the index in parallel with copying `base`/`ext`.
    pub fn prepare_over_slices(&mut self, base: &[u8], ext: &[u8]) {
        let (lo, hi) = (&self.lo, &self.hi);
        self.index = Some(self.build_with(|id| sym_slice(lo, hi, base, ext, id)));
    }
    /// Parallel hash-partitioned version of [`prepare_over_slices`](Self::prepare_over_slices) across `pool`.
    ///
    /// Partitions the power-of-two slot array into 16 contiguous hash ranges, hashes symbols in parallel chunks in
    /// ascending `id` order, fills and inserts each partition independently on `pool` (preserving exact first-id-wins
    /// semantics since identical texts hash to the same partition), and finishes the few partition-boundary overflows
    /// serially in ascending `id` order.
    pub fn prepare_over_slices_par(&mut self, base: &[u8], ext: &[u8], pool: &concorde_cpu::Pool) {
        const PARTS: usize = 16;
        const PAR_MIN_SYMS: usize = 4096;
        let n = self.lo.len();
        if n < PAR_MIN_SYMS || pool.threads() <= 1 {
            self.prepare_over_slices(base, ext);
            return;
        }
        let (lo, hi) = (&self.lo, &self.hi);
        let cap = (n * 2 + 4096).next_power_of_two();
        debug_assert!(cap >= PARTS && cap % PARTS == 0);
        let mask = cap - 1;
        let part_size = cap / PARTS;
        let part_shift = part_size.trailing_zeros();

        // Phase 1: hash all symbols in ascending contiguous chunks across `pool` and bucket by partition.
        // One chunk per worker thread (`>= 2048` syms) halves `Vec` bucket allocations and serial drop time.
        let n_chunks = pool.threads().min(n.div_ceil(2048)).max(1);
        let chunk_len = n.div_ceil(n_chunks);
        let mut chunk_buckets: Vec<[Vec<(u32, u32)>; PARTS]> =
            (0..n_chunks).map(|_| std::array::from_fn(|_| Vec::new())).collect();
        let cb_ptr = chunk_buckets.as_mut_ptr() as usize;
        pool.for_each_claimed(n_chunks, 0, |c| {
            let a = c * chunk_len;
            let b = (a + chunk_len).min(n);
            if a >= b {
                return;
            }
            let avg = (b - a) / PARTS;
            let est = (avg + (avg >> 2) + 16).max(16);
            let mut local: [Vec<(u32, u32)>; PARTS] = std::array::from_fn(|_| Vec::with_capacity(est));
            for id in a as u32..b as u32 {
                let h = text_hash(sym_slice(lo, hi, base, ext, id));
                let p = ((h as usize) & mask) >> part_shift;
                local[p].push((id, h));
            }
            // SAFETY: chunk `c` is claimed once and exclusively owns `chunk_buckets[c]`.
            unsafe { *(cb_ptr as *mut [Vec<(u32, u32)>; PARTS]).add(c) = local };
        });

        // Phase 2: allocate uninitialized `slots`, then each partition fills its slice with `EMPTY_SLOT` and inserts
        // its entries in strictly ascending `id` order across `pool`, recording only rare boundary wraparounds.
        let mut slots: Vec<u64> = Vec::with_capacity(cap);
        let slots_raw = concorde_cpu::RawSlice::new(slots.as_mut_ptr(), cap);
        let mut part_n = [0usize; PARTS];
        let mut overflows: [Vec<(u32, u32)>; PARTS] = std::array::from_fn(|_| Vec::new());
        let pn_ptr = part_n.as_mut_ptr() as usize;
        let ov_ptr = overflows.as_mut_ptr() as usize;
        let cb_ref = &chunk_buckets;
        pool.for_each_claimed(PARTS, 0, |p| {
            let p_lo = p * part_size;
            let p_hi = p_lo + part_size;
            // SAFETY: partition `p` exclusively owns `slots[p_lo..p_hi]`, `part_n[p]`, and `overflows[p]`.
            let slice = unsafe { slots_raw.slice_mut(p_lo, p_hi) };
            slice.fill(EMPTY_SLOT);
            let mut local_n = 0usize;
            let mut ov = Vec::new();
            for chunk in cb_ref {
                for &(id, h) in &chunk[p] {
                    let tag = (h as u64) << 32;
                    let mut idx = ((h as usize) & mask) - p_lo;
                    let mut inserted_or_dup = false;
                    while idx < part_size {
                        let slot = slice[idx];
                        if slot == EMPTY_SLOT {
                            slice[idx] = tag | (id as u64);
                            local_n += 1;
                            inserted_or_dup = true;
                            break;
                        }
                        if (slot & 0xFFFF_FFFF_0000_0000) == tag
                            && sym_slice(lo, hi, base, ext, slot as u32) == sym_slice(lo, hi, base, ext, id)
                        {
                            inserted_or_dup = true;
                            break;
                        }
                        idx += 1;
                    }
                    if !inserted_or_dup {
                        ov.push((id, h));
                    }
                }
            }
            unsafe {
                *(pn_ptr as *mut usize).add(p) = local_n;
                *(ov_ptr as *mut Vec<(u32, u32)>).add(p) = ov;
            }
        });
        // SAFETY: all `PARTS` contiguous slices covering `0..cap` were initialized above.
        unsafe { slots.set_len(cap) };
        drop(chunk_buckets);
        let mut ix = SymIndex::owned(slots, part_n.iter().sum());

        // Phase 3: finish any partition-boundary wraparounds serially in ascending `id` order.
        let mut all_ov: Vec<(u32, u32)> = Vec::new();
        for ov in overflows {
            all_ov.extend(ov);
        }
        if !all_ov.is_empty() {
            all_ov.sort_unstable_by_key(|&(id, _)| id);
            for (id, h) in all_ov {
                let t = sym_slice(lo, hi, base, ext, id);
                let tag = (h as u64) << 32;
                let mut i = (h as usize) & ix.mask;
                loop {
                    let slot = ix.slots[i];
                    if slot == EMPTY_SLOT {
                        ix.slots[i] = tag | (id as u64);
                        ix.n += 1;
                        break;
                    }
                    if (slot & 0xFFFF_FFFF_0000_0000) == tag && sym_slice(lo, hi, base, ext, slot as u32) == t {
                        break;
                    }
                    i = (i + 1) & ix.mask;
                }
            }
        }
        self.index = Some(ix);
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
        if let Some(pref) = &ix.prefix
            && let Ok(id) = self.probe_slice(src, text, pref.as_slice(), ix.prefix_mask, h, tag)
        {
            return id;
        }
        let empty_slot = if !ix.slots.is_empty() {
            match self.probe_slice(src, text, &ix.slots, ix.mask, h, tag) {
                Ok(id) => return id,
                Err(slot_i) => Some(slot_i),
            }
        } else {
            None
        };
        let (lo, hi) = src.add(text);
        let id = self.lo.len() as u32;
        self.lo.push(lo);
        self.hi.push(hi);
        let ix = self.index.as_mut().unwrap();
        match empty_slot {
            Some(i) if (ix.n + 1) * 2 <= ix.slots.len() => {
                ix.slots[i] = tag | (id as u64);
                ix.n += 1;
            }
            _ => ix.grow_and_insert(tag | (id as u64)),
        }
        id
    }
    /// Id of the symbol whose text already lives immutably at `src.text(lo, hi)` (either in `src.base` or `src.ext`),
    /// creating the symbol in place with zero heap copy and zero duplicate append to `src.ext`.
    pub fn intern_at(&mut self, src: &Source, lo: u32, hi: u32) -> u32 {
        self.ensure_index(src);
        let text = src.text(lo, hi);
        let h = text_hash(text);
        let tag = (h as u64) << 32;
        let ix = self.index.as_ref().unwrap();
        if let Some(pref) = &ix.prefix
            && let Ok(id) = self.probe_slice(src, text, pref.as_slice(), ix.prefix_mask, h, tag)
        {
            return id;
        }
        let empty_slot = if !ix.slots.is_empty() {
            match self.probe_slice(src, text, &ix.slots, ix.mask, h, tag) {
                Ok(id) => return id,
                Err(slot_i) => Some(slot_i),
            }
        } else {
            None
        };
        let id = self.lo.len() as u32;
        self.lo.push(lo);
        self.hi.push(hi);
        let ix = self.index.as_mut().unwrap();
        match empty_slot {
            Some(i) if (ix.n + 1) * 2 <= ix.slots.len() => {
                ix.slots[i] = tag | (id as u64);
                ix.n += 1;
            }
            _ => ix.grow_and_insert(tag | (id as u64)),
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
    let neon_end = end.min(kinds.len());
    while i < end {
        #[cfg(target_arch = "aarch64")]
        if depth > 0 && i + 16 <= neon_end && concorde_cpu::Capabilities::global().has_neon() {
            use std::arch::aarch64::*;
            // SAFETY: `i + 16 <= neon_end <= kinds.len()` and NEON is standard on aarch64.
            unsafe {
                let lo = vdupq_n_u8(kind::OPEN_PAREN);
                let lim = vdupq_n_u8(6);
                while i + 16 <= neon_end {
                    let blk = vld1q_u8(kinds.as_ptr().add(i));
                    let mask = vcltq_u8(vsubq_u8(blk, lo), lim);
                    // Pack 16 byte-masks (0x00/0xFF) into 16 4-bit nibbles (0x0/0xF) to jump straight to the
                    // first delimiter lane without re-scanning the 16-byte window on every intervening token.
                    let bits = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(mask))));
                    if bits != 0 {
                        i += (bits.trailing_zeros() >> 2) as usize;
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
        let mut kinds = vec![kind::OPEN_BRACE];
        for (n, k) in [
            (37, kind::IDENT),
            (1, kind::OPEN_PAREN),
            (19, kind::PUNCT),
            (1, kind::OPEN_BRACKET),
            (1, kind::CLOSE_BRACKET),
            (16, kind::DOC),
            (1, kind::CLOSE_PAREN),
            (53, kind::LIT_INT),
            (1, kind::CLOSE_BRACE),
            (1, kind::IDENT),
        ] {
            kinds.extend(std::iter::repeat_n(k, n));
        }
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

    #[test]
    fn prepare_over_slices_matches_prepare() {
        let mut src = Source::new(b"alpha beta ".to_vec());
        let (ext_lo, ext_hi) = src.add(b"gamma_synth");
        let n_pre = concorde_lex::sym::PRESEEDED.len();
        let mut lo = vec![u32::MAX; n_pre];
        let mut hi = vec![u32::MAX; n_pre];
        lo.extend_from_slice(&[0, 6, ext_lo]);
        hi.extend_from_slice(&[5, 10, ext_hi]);

        let mut a = Symbols::new(lo.clone(), hi.clone());
        a.prepare(&src);
        let mut b = Symbols::new(lo, hi);
        b.prepare_over_slices(src.base.tail(), &src.ext);

        for probe in [b"fn".as_slice(), b"alpha", b"beta", b"gamma_synth", b"missing_sym"] {
            assert_eq!(b.peek(&src, probe), a.peek(&src, probe), "probe {:?}", std::str::from_utf8(probe));
        }
    }

    #[test]
    fn prepare_over_slices_par_matches_serial_with_dups() {
        let mut base = Vec::new();
        let mut lo = vec![u32::MAX; concorde_lex::sym::PRESEEDED.len()];
        let mut hi = vec![u32::MAX; concorde_lex::sym::PRESEEDED.len()];
        let mut names = Vec::new();
        for i in 0..6000u32 {
            let s = format!("sym_{i:05}");
            let a = base.len() as u32;
            base.extend_from_slice(s.as_bytes());
            lo.push(a);
            hi.push(base.len() as u32);
            names.push(s.into_bytes());
        }
        // Append duplicate copies of earlier symbols + preseeded `"fn"` to verify exact first-id-wins semantics.
        for dup in [b"fn".as_slice(), b"sym_00000", b"sym_03000", b"sym_05999"] {
            let a = base.len() as u32;
            base.extend_from_slice(dup);
            lo.push(a);
            hi.push(base.len() as u32);
        }
        let mut src = Source::new(base);
        let (ext_lo, ext_hi) = src.add(b"ext_symbol_tail");
        lo.push(ext_lo);
        hi.push(ext_hi);

        let mut serial = Symbols::new(lo.clone(), hi.clone());
        serial.prepare_over_slices(src.base.tail(), &src.ext);
        let mut par = Symbols::new(lo, hi);
        par.prepare_over_slices_par(src.base.tail(), &src.ext, concorde_cpu::shared_pool());

        assert_eq!(par.index.as_ref().unwrap().n, serial.index.as_ref().unwrap().n);
        for name in &names {
            assert_eq!(par.peek(&src, name), serial.peek(&src, name));
        }
        for probe in [b"fn".as_slice(), b"ext_symbol_tail", b"not_present"] {
            assert_eq!(par.peek(&src, probe), serial.peek(&src, probe));
        }
        let (slots, n) = serial.index_slots().expect("prepared index slots");
        let mut restored = Symbols::new(serial.lo.clone(), serial.hi.clone());
        assert!(restored.set_index_from_slots(slots.to_vec(), n));
        for probe in [b"fn".as_slice(), b"sym_00000", b"sym_03000", b"ext_symbol_tail", b"not_present"] {
            assert_eq!(restored.peek(&src, probe), serial.peek(&src, probe));
        }
        let mut src2 = src;
        let new_id = restored.intern(&mut src2, b"brand_new_after_restore");
        assert_eq!(restored.peek(&src2, b"brand_new_after_restore"), Some(new_id));
    }

    #[test]
    fn wave117_intern_grow_rehashes_from_tags_and_group_end_hits_every_neon_lane() {
        // 1. Trigger multiple `SymIndex::grow_and_insert` doublings (4096 -> 8192 -> 16384) via `intern`.
        let mut src = Source::new(Vec::new());
        let mut syms = Symbols::new(
            vec![u32::MAX; concorde_lex::sym::PRESEEDED.len()],
            vec![u32::MAX; concorde_lex::sym::PRESEEDED.len()],
        );
        syms.prepare(&src);
        let cap0 = syms.index.as_ref().unwrap().slots.len();
        let mut expected = Vec::with_capacity(5000);
        for i in 0..5000u32 {
            let name = format!("w117_sym_{i}");
            let id = syms.intern(&mut src, name.as_bytes());
            expected.push((name, id));
        }
        assert!(syms.index.as_ref().unwrap().slots.len() > cap0, "expected SymIndex to grow");
        for (name, id) in &expected {
            assert_eq!(syms.peek(&src, name.as_bytes()), Some(*id));
            assert_eq!(syms.intern(&mut src, name.as_bytes()), *id);
        }
        assert_eq!(syms.peek(&src, b"fn"), Some(concorde_lex::sym::KW_FN));
        assert_eq!(syms.peek(&src, b"never_interned_w117"), None);

        // 2. Verify `group_end` NEON nibble-movemask hits every lane 0..16, nested groups, and unclosed groups.
        for lane in 0..=34usize {
            let mut kinds = vec![kind::IDENT; 64];
            kinds[0] = kind::OPEN_BRACE;
            let close_pos = 1 + lane;
            kinds[close_pos] = kind::CLOSE_BRACE;
            let flags = vec![0u8; kinds.len()];
            let aux = vec![0u32; kinds.len()];
            let view = TokView { kind: &kinds, flags: &flags, aux: &aux };
            assert_eq!(group_end(&view, 0, kinds.len()), close_pos, "lane={lane}");

            // Nested pair inside each lane position.
            if close_pos + 3 < kinds.len() {
                kinds[close_pos] = kind::OPEN_PAREN;
                kinds[close_pos + 1] = kind::CLOSE_PAREN;
                kinds[close_pos + 2] = kind::CLOSE_BRACE;
                let view2 = TokView { kind: &kinds, flags: &flags, aux: &aux };
                assert_eq!(group_end(&view2, 0, kinds.len()), close_pos + 2, "nested lane={lane}");
            }
        }
    }

    #[test]
    fn wave129_intern_at_zero_ext_copy_and_matches_intern() {
        let mut base = Vec::new();
        let mut base_spans = Vec::new();
        for i in 0..3000u32 {
            let s = format!("w129_base_{i}");
            let lo = base.len() as u32;
            base.extend_from_slice(s.as_bytes());
            base_spans.push((lo, base.len() as u32, s));
        }
        let mut src_a = Source::new(base.clone());
        let mut src_b = Source::new(base);
        let (ext_base, _) = src_a.add(b"w129_ext_alpha w129_ext_beta fn");
        let _ = src_b.add(b"w129_ext_alpha w129_ext_beta fn");

        let n_pre = concorde_lex::sym::PRESEEDED.len();
        let mut syms_a = Symbols::new(vec![u32::MAX; n_pre], vec![u32::MAX; n_pre]);
        let mut syms_b = Symbols::new(vec![u32::MAX; n_pre], vec![u32::MAX; n_pre]);

        let ext_len_before = src_a.ext.len();
        for &(lo, hi, ref s) in &base_spans {
            let id_a = syms_a.intern_at(&src_a, lo, hi);
            let id_b = syms_b.intern(&mut src_b, s.as_bytes());
            assert_eq!(id_a, id_b);
            // Re-interning the same span returns the exact same id.
            assert_eq!(syms_a.intern_at(&src_a, lo, hi), id_a);
        }
        // `intern_at` must not duplicate any bytes into `src_a.ext`.
        assert_eq!(src_a.ext.len(), ext_len_before);
        assert!(src_b.ext.len() > ext_len_before);

        // `intern_at` on `EXT_BASE` spans + preseeded `"fn"` inside `ext`.
        for (off, len, expected) in [(0u32, 14u32, b"w129_ext_alpha".as_slice()), (15, 13, b"w129_ext_beta"), (29, 2, b"fn")] {
            let id_a = syms_a.intern_at(&src_a, ext_base + off, ext_base + off + len);
            let id_b = syms_b.intern(&mut src_b, expected);
            assert_eq!(id_a, id_b);
            assert_eq!(syms_a.text(&src_a, id_a), expected);
        }
        assert_eq!(src_a.ext.len(), ext_len_before);
    }

    #[test]
    fn wave138_text_hash_exact_parity_and_release_index() {
        let ref_hash = |b: &[u8]| -> u32 {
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
        };
        for len in 0..=67usize {
            let data: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(37).wrapping_add(11)).collect();
            assert_eq!(text_hash(&data), ref_hash(&data), "len={len}");
        }

        let mut src = Source::new(Vec::new());
        let n_pre = concorde_lex::sym::PRESEEDED.len();
        let mut syms = Symbols::new(vec![u32::MAX; n_pre], vec![u32::MAX; n_pre]);
        let id = syms.intern(&mut src, b"wave138_sym");
        assert!(syms.is_prepared());
        let freed = syms.release_index();
        assert!(freed.is_some());
        assert!(!syms.is_prepared());
        // `(lo, hi)` remain intact and `find` rebuilds lazily.
        assert_eq!(syms.text(&src, id), b"wave138_sym");
        assert_eq!(syms.find(&src, b"wave138_sym"), Some(id));
        assert!(syms.is_prepared());
    }

    #[test]
    fn wave122_zero_copy_prefix_col_and_shared_sym_index() {
        // 1. `PrefixCol<u8>` & `PrefixCol<u32>` mounted from an aligned shared backing.
        let mut backing = vec![0u8; 64];
        backing[0..10].copy_from_slice(b"hello_std!");
        let u32_off = 16usize;
        for (i, v) in [10u32, 20, 30, 40].iter().enumerate() {
            backing[u32_off + i * 4..u32_off + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let shared: SharedBytes = std::sync::Arc::new(backing);

        let mut bytes = PrefixCol::<u8>::from_shared(shared.clone(), 0, 10, 8).expect("aligned u8 prefix");
        assert_eq!(bytes.prefix_len(), 10);
        bytes.extend_from_slice(b"user_tail");
        assert_eq!(bytes.len(), 19);
        assert_eq!(&bytes[0..10], b"hello_std!");
        assert_eq!(&bytes[10..19], b"user_tail");
        assert_eq!(bytes.get(0), Some(&b'h'));
        assert_eq!(bytes.get(10), Some(&b'u'));
        assert_eq!(bytes.get(0..5), Some(&b"hello"[..]));
        assert_eq!(bytes.get(10..14), Some(&b"user"[..]));
        assert_eq!(bytes.get(8..12), None); // crosses prefix/tail boundary
        assert_eq!(&bytes[10..], b"user_tail");

        let mut cols = PrefixCol::<u32>::from_shared(shared.clone(), u32_off, 4, 4).expect("aligned u32 prefix");
        cols.extend_from_slice(&[50, 60]);
        assert_eq!(cols.to_vec(), vec![10, 20, 30, 40, 50, 60]);
        cols.extend_from_within(2..5); // crosses prefix/tail boundary!
        assert_eq!(cols.to_vec(), vec![10, 20, 30, 40, 50, 60, 30, 40, 50]);
        // Mutating inside prefix materializes transparently.
        cols[1] = 200;
        assert_eq!(cols.prefix_len(), 0);
        assert_eq!(cols.to_vec(), vec![10, 200, 30, 40, 50, 60, 30, 40, 50]);
        // Unaligned u32 offset safely returns None.
        assert!(PrefixCol::<u32>::from_shared(shared, u32_off + 1, 2, 0).is_none());

        // 2. Zero-copy shared `SymIndex` prefix + delta `intern` + `intern_at` + `flatten_index`.
        let mut src = Source::new(b"std_alpha std_beta ".to_vec());
        let n_pre = concorde_lex::sym::PRESEEDED.len();
        let mut syms = Symbols::new(vec![u32::MAX; n_pre], vec![u32::MAX; n_pre]);
        syms.lo.extend_from_slice(&[0, 10]);
        syms.hi.extend_from_slice(&[9, 18]);
        syms.prepare(&src);
        let (slots, n_entries) = syms.index_slots().expect("flat slots");
        let mut raw_bytes = Vec::with_capacity(slots.len() * 8);
        for &s in slots {
            raw_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let slot_shared: SharedBytes = std::sync::Arc::new(raw_bytes);
        let mut restored = Symbols::new(syms.lo.clone(), syms.hi.clone());
        assert!(restored.set_index_from_shared(slot_shared, 0, slots.len(), n_entries));
        assert!(restored.has_shared_index());
        assert_eq!(restored.index.as_ref().unwrap().slots.len(), 0, "delta must stay empty until new intern");
        assert_eq!(restored.peek(&src, b"std_alpha"), syms.peek(&src, b"std_alpha"));
        assert_eq!(restored.peek(&src, b"fn"), Some(concorde_lex::sym::KW_FN));
        assert_eq!(restored.peek(&src, b"user_new"), None);

        // Interning an existing prefix symbol must NOT allocate delta!
        assert_eq!(restored.intern(&mut src, b"std_beta"), syms.peek(&src, b"std_beta").unwrap());
        assert_eq!(restored.index.as_ref().unwrap().slots.len(), 0);

        // Interning new symbols populates only the small delta table.
        let id_u1 = restored.intern(&mut src, b"user_delta_one");
        let (lo_u2, hi_u2) = src.add(b"user_delta_two");
        let id_u2 = restored.intern_at(&src, lo_u2, hi_u2);
        assert_eq!(restored.peek(&src, b"user_delta_one"), Some(id_u1));
        assert_eq!(restored.peek(&src, b"user_delta_two"), Some(id_u2));
        assert_eq!(restored.intern(&mut src, b"user_delta_one"), id_u1);
        assert_eq!(restored.intern_at(&src, lo_u2, hi_u2), id_u2);
        assert!(restored.index_slots().is_none(), "prefix + non-empty delta needs flatten before re-serialize");
        restored.flatten_index();
        assert!(!restored.has_shared_index());
        assert!(restored.index_slots().is_some());
        assert_eq!(restored.peek(&src, b"std_alpha"), syms.peek(&src, b"std_alpha"));
        assert_eq!(restored.peek(&src, b"user_delta_one"), Some(id_u1));
        assert_eq!(restored.peek(&src, b"user_delta_two"), Some(id_u2));
    }
}
