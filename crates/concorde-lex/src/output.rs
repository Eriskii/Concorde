//! What the lexer produces. All buffers are filled by the batch that `Lexer::encode` was called with; read them
//! on the CPU only after that batch completed, or bind them in later kernels of the same batch.

use concorde_gpu::GpuBuffer;

use crate::sym;

/// Token and symbol buffers. Token buffers have `token_capacity` elements of which the first
/// `n_tokens[0]` are valid; symbol buffers hold `symbol_count()` valid entries.
pub struct LexOutput {
    pub kind: GpuBuffer<u8>,
    pub flags: GpuBuffer<u8>,
    pub lo: GpuBuffer<u32>,
    pub hi: GpuBuffer<u32>,
    /// Ident/Lifetime: symbol id. Literals: suffix symbol id or `NO_SYM`. Punct: the ASCII char. Error: code.
    pub aux: GpuBuffer<u32>,
    /// Element 0 is the number of tokens.
    pub n_tokens: GpuBuffer<u32>,
    /// Source span of one occurrence of each symbol's text. Pre-seeded symbols that never occur have
    /// `u32::MAX` in both; use `sym::PRESEEDED[id]` for their text.
    pub sym_lo: GpuBuffer<u32>,
    pub sym_hi: GpuBuffer<u32>,
    /// `[0]` bit 0: symbol table overflow, bit 1: token buffer overflow (rerun with more capacity, see
    /// `LexLimits`), bit 2: GPU per-thread bound exceeded (`fuel_exhausted`); `[1]`: number of non-pre-seeded
    /// symbols; `[3]`: the true token count after a token overflow.
    pub status: GpuBuffer<u32>,
    pub token_capacity: usize,
    pub symbol_table_capacity: usize,
    /// Intermediate buffers that must outlive the batch.
    pub(crate) keep: Vec<GpuBuffer<u32>>,
}

/// How the source was chunked and how many chunks began inside a string or comment (diagnostics for benchmarks).
#[derive(Debug, Clone, Copy, Default)]
pub struct ChunkStats {
    pub slots: usize,
    /// Chunks whose entry state was not clean, by kind: string, block comment, raw string, char literal.
    pub entered_inside: [usize; 4],
    /// Bytes of those chunks, which the chain kernel lexes a second time, serially per file.
    pub recounted_bytes: usize,
    /// The most bytes recounted in one file: the chain kernel's serial critical path.
    pub max_file_recounted_bytes: usize,
    /// Index of that file.
    pub max_file: usize,
}

impl LexOutput {
    /// Wraps token and symbol columns made elsewhere (a host-side loader plus expander) so that tools written against
    /// `LexOutput` read them. `status` is `[0, n_dynamic_symbols, 0, 0]`; `chunk_stats` is not available.
    #[allow(clippy::too_many_arguments)]
    pub fn from_columns(
        kind: GpuBuffer<u8>,
        flags: GpuBuffer<u8>,
        lo: GpuBuffer<u32>,
        hi: GpuBuffer<u32>,
        aux: GpuBuffer<u32>,
        n_tokens: GpuBuffer<u32>,
        sym_lo: GpuBuffer<u32>,
        sym_hi: GpuBuffer<u32>,
        status: GpuBuffer<u32>,
    ) -> LexOutput {
        let cap = kind.len();
        LexOutput {
            kind,
            flags,
            lo,
            hi,
            aux,
            n_tokens,
            sym_lo,
            sym_hi,
            status,
            token_capacity: cap,
            symbol_table_capacity: 0,
            keep: Vec::new(),
        }
    }

    /// Chunk statistics. Valid after the batch completed.
    pub fn chunk_stats(&self) -> ChunkStats {
        let (slot_lo, starts, ends, entry) =
            (self.keep[1].as_slice(), self.keep[3].as_slice(), self.keep[4].as_slice(), self.keep[7].as_slice());
        let mut st = ChunkStats { slots: starts.len(), ..Default::default() };
        for (file, w) in slot_lo.windows(2).enumerate() {
            let mut file_bytes = 0;
            for k in w[0] as usize..w[1] as usize {
                let cls = (entry[k * 4] & 0xFF) as usize;
                if starts[k] != u32::MAX && cls != 0 {
                    st.entered_inside[cls - 1] += 1;
                    file_bytes += (ends[k] - starts[k]) as usize;
                }
            }
            st.recounted_bytes += file_bytes;
            if file_bytes > st.max_file_recounted_bytes {
                st.max_file_recounted_bytes = file_bytes;
                st.max_file = file;
            }
        }
        st
    }

    /// Number of tokens. Valid after the batch completed.
    pub fn token_count(&self) -> usize {
        self.n_tokens.as_slice()[0] as usize
    }

    /// Number of symbols including the pre-seeded ones. Valid after the batch completed.
    pub fn symbol_count(&self) -> usize {
        sym::FIRST_DYNAMIC as usize + self.status.as_slice()[1] as usize
    }

    /// Fails, naming the limit, if a GPU bound was exceeded or the token buffer or symbol table overflowed; the output
    /// is then incomplete and the lex must be rerun with larger `LexLimits` or via `Lexer::lex_blocking`. Valid after
    /// the batch completed.
    pub fn check(&self) -> Result<(), String> {
        let status = self.status.as_slice();
        if status[0] & 4 != 0 {
            return Err("GPU lexer bound exceeded (long line, prologue, chain, or identifier)".into());
        }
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

    /// Whether `check` failed because a GPU per-thread safety bound was exceeded.
    pub fn fuel_exhausted(&self) -> bool {
        self.status.as_slice()[0] & 4 != 0
    }

    /// Whether `check` failed because of the token buffer, and the capacity that would have sufficed.
    pub fn token_overflow(&self) -> Option<usize> {
        let status = self.status.as_slice();
        (status[0] & 2 != 0).then_some(status[3] as usize)
    }

    /// Whether `check` failed because of the symbol table.
    pub fn symbol_overflow(&self) -> bool {
        self.status.as_slice()[0] & 1 != 0
    }

    /// Text of symbol `id` given the source bytes the lexer ran on.
    pub fn symbol_text<'a>(&self, src: &'a [u8], id: u32) -> &'a [u8] {
        let (lo, hi) = (self.sym_lo.as_slice()[id as usize], self.sym_hi.as_slice()[id as usize]);
        if lo == u32::MAX {
            sym::PRESEEDED.get(id as usize).map_or(&[][..], |s| s.as_bytes())
        } else {
            &src[lo as usize..hi as usize]
        }
    }
}
