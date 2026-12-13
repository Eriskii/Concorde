//! What the CPU lexer produces: the same buffers as the GPU lexer's `LexOutput`, in page-aligned memory.

use std::sync::Arc;

use super::region::{PageRegion, page_size};
use crate::sym;

/// The output arrays, each in its own page-aligned mapping so it can be wrapped as its own Metal buffer. (One
/// mapping per array also makes the first-touch page faults of the threads scale: faults in one mapping contend on
/// that mapping's lock, and measured on the M5 Pro 28 MB took 2.1 ms from 18 threads in one mapping but 0.8 ms in
/// five.)
pub struct Regions {
    pub kind: Arc<PageRegion>,
    pub flags: Arc<PageRegion>,
    pub lo: Arc<PageRegion>,
    pub hi: Arc<PageRegion>,
    pub aux: Arc<PageRegion>,
    pub sym_lo: Arc<PageRegion>,
    pub sym_hi: Arc<PageRegion>,
    /// Two pages: `n_tokens` at offset 0 and the status words at one page.
    pub head: Arc<PageRegion>,
}

impl Regions {
    /// `token_cap` token slots and `sym_cap` symbol table slots (the symbol arrays hold `FIRST_DYNAMIC + sym_cap`).
    pub fn new(token_cap: usize, sym_cap: usize) -> Result<Self, String> {
        let r = |bytes: usize| PageRegion::new(bytes).map(Arc::new);
        let syms = (sym::FIRST_DYNAMIC as usize + sym_cap) * 4;
        Ok(Self {
            kind: r(token_cap)?,
            flags: r(token_cap)?,
            lo: r(token_cap * 4)?,
            hi: r(token_cap * 4)?,
            aux: r(token_cap * 4)?,
            sym_lo: r(syms)?,
            sym_hi: r(syms)?,
            head: r(2 * page_size())?,
        })
    }

    /// The token arrays with the size of one element, for prefaulting.
    pub fn token_arrays(&self) -> [(&Arc<PageRegion>, usize); 5] {
        [(&self.lo, 4), (&self.hi, 4), (&self.aux, 4), (&self.kind, 1), (&self.flags, 1)]
    }

    pub fn n_tokens_ptr(&self) -> *mut u32 {
        self.head.as_ptr().cast()
    }

    pub fn status_ptr(&self) -> *mut u32 {
        unsafe { self.head.as_ptr().add(page_size()).cast() }
    }
}

/// Token and symbol buffers produced by the CPU lexer, with the semantics of `LexOutput`: the first
/// `token_count()` entries of the token arrays and the first `symbol_count()` of the symbol arrays are valid, and
/// `status` reports overflow of the limits (see `check`).
pub struct CpuLexOutput {
    pub(crate) regions: Regions,
    /// Capacity limits the lex ran under (they decide overflow, exactly as for the GPU lexer).
    pub token_capacity: usize,
    pub symbol_table_capacity: usize,
    /// `n_files + 1` entries: file `f`'s tokens are `file_token_start[f]..file_token_start[f + 1]`.
    pub file_token_start: Vec<u32>,
    /// Where the time went.
    pub timing: LexTiming,
}

/// Wall times in milliseconds of the phases of one lex, measured by the calling thread.
#[derive(Clone, Copy, Debug, Default)]
pub struct LexTiming {
    /// Setup: output allocation and job start (workers running).
    pub setup_ms: f64,
    /// Reading (when the lex read files), lexing and placing tokens: all workers done.
    pub lex_ms: f64,
    /// Symbol merge, ranking and rewriting of ids.
    pub symbols_ms: f64,
    pub total_ms: f64,
}

impl CpuLexOutput {
    fn arr<T: Copy>(r: &PageRegion, len: usize) -> &[T] {
        assert!(len * std::mem::size_of::<T>() <= r.len());
        // SAFETY: inside the region; workers have finished, so nothing writes any more.
        unsafe { std::slice::from_raw_parts(r.as_ptr().cast::<T>(), len) }
    }

    /// `crate::mark_edition` over tokens `lo..hi` (a file of a crate of `edition`).
    pub fn mark_edition(&mut self, lo: usize, hi: usize, edition: u16) {
        let n = self.token_count();
        assert!(lo <= hi && hi <= n && n <= self.regions.flags.len());
        // SAFETY: inside the regions (checked above); `&mut self` excludes every reader.
        let flags = unsafe { std::slice::from_raw_parts_mut(self.regions.flags.as_ptr().add(lo), hi - lo) };
        crate::mark_edition(&self.kind()[lo..hi], flags, &self.aux()[lo..hi], edition);
    }

    /// Number of tokens.
    pub fn token_count(&self) -> usize {
        Self::arr::<u32>(&self.regions.head, 1)[0] as usize
    }

    /// Number of symbols including the pre-seeded ones.
    pub fn symbol_count(&self) -> usize {
        sym::FIRST_DYNAMIC as usize + self.status()[1] as usize
    }

    /// The valid tokens' kinds.
    pub fn kind(&self) -> &[u8] {
        Self::arr(&self.regions.kind, self.token_count())
    }

    pub fn flags(&self) -> &[u8] {
        Self::arr(&self.regions.flags, self.token_count())
    }

    pub fn lo(&self) -> &[u32] {
        Self::arr(&self.regions.lo, self.token_count())
    }

    pub fn hi(&self) -> &[u32] {
        Self::arr(&self.regions.hi, self.token_count())
    }

    pub fn aux(&self) -> &[u32] {
        Self::arr(&self.regions.aux, self.token_count())
    }

    /// Source span of one occurrence of each symbol's text (`u32::MAX` for pre-seeded symbols that never occur).
    pub fn sym_lo(&self) -> &[u32] {
        Self::arr(&self.regions.sym_lo, self.symbol_count())
    }

    pub fn sym_hi(&self) -> &[u32] {
        Self::arr(&self.regions.sym_hi, self.symbol_count())
    }

    /// `[0]` bit 0: symbol table overflow, bit 1: token overflow; `[1]`: number of non-pre-seeded symbols; `[2]`:
    /// the same count (the GPU's claim counter); `[3]`: the true token count after a token overflow.
    pub fn status(&self) -> [u32; 4] {
        // SAFETY: the status words live in the second page of `head`; nothing writes any more.
        let s = unsafe { std::slice::from_raw_parts(self.regions.status_ptr(), 4) };
        [s[0], s[1], s[2], s[3]]
    }

    /// Fails, naming the limit, if the token buffer or the symbol table overflowed (same messages as
    /// `LexOutput::check`); the output is then incomplete and the lex must be rerun with larger `LexLimits`.
    pub fn check(&self) -> Result<(), String> {
        let status = self.status();
        if status[0] & 2 != 0 {
            return Err(format!(
                "token buffer overflow: {} tokens do not fit in the capacity of {}",
                status[3], self.token_capacity
            ));
        }
        if status[0] & 1 != 0 {
            return Err(format!(
                "symbol table overflow: more than {} distinct symbols (table capacity {})",
                self.symbol_table_capacity / 4 * 3,
                self.symbol_table_capacity
            ));
        }
        Ok(())
    }

    /// Whether `check` failed because of the token buffer, and the capacity that would have sufficed.
    pub fn token_overflow(&self) -> Option<usize> {
        let s = self.status();
        (s[0] & 2 != 0).then_some(s[3] as usize)
    }

    pub fn symbol_overflow(&self) -> bool {
        self.status()[0] & 1 != 0
    }

    /// Text of symbol `id` given the source bytes the lexer ran on.
    pub fn symbol_text<'a>(&self, src: &'a [u8], id: u32) -> &'a [u8] {
        let (lo, hi) = (self.sym_lo()[id as usize], self.sym_hi()[id as usize]);
        if lo == u32::MAX {
            sym::PRESEEDED.get(id as usize).map_or(&[][..], |s| s.as_bytes())
        } else {
            &src[lo as usize..hi as usize]
        }
    }

    /// The page-aligned mappings holding the arrays.
    pub fn regions(&self) -> &Regions {
        &self.regions
    }

    /// Bytes of the memory that hold data (the rest of each array is untouched, never-faulted zero pages).
    pub fn used_bytes(&self) -> usize {
        let n = self.token_count();
        n * 14 + self.symbol_count() * 8
    }

    /// Page size of the machine, for callers sizing wrapped buffers.
    pub fn page_size() -> usize {
        page_size()
    }
}
