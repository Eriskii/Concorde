//! Source files known to the expander: positions (`line!`, `file!`), `include!` and friends, and lexing a file that
//! was not part of the initial load.

use super::*;
use concorde_lex::cpu::CpuLexer;
use std::path::PathBuf;

/// A loaded file: its path and the offset of its first byte in `Source::base`.
#[derive(Clone, Debug)]
pub struct FileMeta {
    pub path: PathBuf,
    pub start: u32,
}

impl Expander {
    /// The file a token comes from (following proc-macro output spans recorded in `ext_pos` back to source offsets).
    pub fn file_of_tok(&self, tok: usize) -> Option<usize> {
        let lo = self.site_of(*self.toks.lo.get(tok)?);
        if lo >= EXT_BASE || self.files.is_empty() {
            return None;
        }
        Some(self.files.partition_point(|f| f.start <= lo).max(1) - 1)
    }

    /// `(file path, line, column)`, 1-based, of the first byte of token `tok`.
    pub fn locate(&self, tok: usize) -> Option<(PathBuf, u32, u32)> {
        let lo = self.site_of(*self.toks.lo.get(tok)?);
        if lo >= EXT_BASE || self.files.is_empty() {
            return None;
        }
        let f = self.files.partition_point(|f| f.start <= lo).max(1) - 1;
        let (lo, start) = ((lo as usize).min(self.src.base.len()), self.files[f].start as usize);
        let text = &self.src.base[start..lo.max(start)];
        let line = 1 + newlines(text) as u32;
        let col = 1 + text.iter().rev().take_while(|&&b| b != b'\n').count() as u32;
        Some((self.files[f].path.clone(), line, col))
    }

    /// The lexer for `bytes` bytes of text. Four threads: round 0 of the std graph lexes about 1,200 derived items at
    /// once (1 thread: 2.0 ms for its derives, 4: 1.4 ms). Small texts (`include!`d files, one item's derives, a body
    /// round's few) on the calling thread alone: a pool job of four threads cost 0.1-1 ms each under load for
    /// microseconds of lexing (seven of them took 2.8 ms of item round 0's builtins). The numbering does not depend
    /// on the thread count.
    pub(crate) fn lexer_for(&mut self, bytes: usize) -> &CpuLexer {
        const SMALL: usize = 64 << 10;
        if bytes < SMALL {
            self.lexer1.get_or_insert_with(|| CpuLexer::new(1))
        } else {
            self.lexer.get_or_insert_with(|| CpuLexer::new(6))
        }
    }

    /// Lexes `bytes` as a new file and appends its tokens (and the bytes) to the buffers. Returns the token range.
    pub fn add_source(&mut self, path: PathBuf, bytes: Vec<u8>) -> Result<(usize, usize), String> {
        let mut limits = concorde_lex::LexLimits::for_source(bytes.len());
        limits.token_capacity = (bytes.len() / 2).max(4096);
        let out = self.lexer_for(bytes.len()).lex_blocking_with(&bytes, &[0, bytes.len() as u32], limits)?;
        let base = self.src.base.len() as u32;
        // Local symbol ids (>= the pre-seeded ones) are mapped to global ones by text.
        let mut map: Vec<u32> = (0..out.symbol_count() as u32).collect();
        for id in concorde_lex::sym::FIRST_DYNAMIC as usize..out.symbol_count() {
            let text = &bytes[out.sym_lo()[id] as usize..out.sym_hi()[id] as usize];
            map[id] = self.syms.intern(&mut self.src, text);
        }
        self.src.base.extend_from_slice(&bytes);
        self.files.push(FileMeta { path, start: base });
        let n = out.token_count();
        let first = self.toks.len();
        let t = &mut self.toks;
        t.kind.extend_from_slice(out.kind());
        t.flags.extend_from_slice(out.flags());
        t.lo.extend(out.lo().iter().map(|&x| x + base));
        t.hi.extend(out.hi().iter().map(|&x| x + base));
        t.aux.extend(out.kind().iter().zip(out.aux()).map(|(&k, &a)| {
            if k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && a != NO_SYM) {
                map[a as usize]
            } else {
                a
            }
        }));
        t.ctx.resize(first + n, 0);
        Ok((first, first + n))
    }

    /// Lexes `texts` concatenated in one 1-pass lexer call (pre-sized for punctuation-dense generated code) and
    /// interns all dynamic symbols in lexer order; returns `(lex_output, source_base, sym_map)`.
    pub(crate) fn lex_synth_batch(
        &mut self,
        texts: &[&str],
    ) -> Result<(concorde_lex::cpu::CpuLexOutput, u32, Vec<u32>), String> {
        let total: usize = texts.iter().map(|t| t.len()).sum();
        let mut bytes = Vec::with_capacity(total);
        let mut fs = Vec::with_capacity(texts.len() + 1);
        fs.push(0u32);
        for t in texts {
            bytes.extend_from_slice(t.as_bytes());
            fs.push(bytes.len() as u32);
        }
        let mut limits = concorde_lex::LexLimits::for_source(bytes.len());
        limits.token_capacity = (bytes.len() / 2).max(4096);
        let out = if bytes.len() >= (64 << 10) && self.pool.threads() > 1 {
            CpuLexer::lex_blocking_on(self.pool, &bytes, &fs, limits)?
        } else {
            self.lexer_for(bytes.len()).lex_blocking_with(&bytes, &fs, limits)?
        };
        let (base, _) = self.src.add(&bytes);
        let mut map: Vec<u32> = (0..out.symbol_count() as u32).collect();
        for id in concorde_lex::sym::FIRST_DYNAMIC as usize..out.symbol_count() {
            let text = &bytes[out.sym_lo()[id] as usize..out.sym_hi()[id] as usize];
            map[id] = self.syms.intern(&mut self.src, text);
        }
        Ok((out, base, map))
    }

    /// Lexes several texts in one call and appends their tokens; token `i` of text `j` gets context `ctxs[j]`.
    /// Returns the token range of each text.
    pub fn add_synth_batch(&mut self, texts: &[&str], ctxs: &[u32]) -> Result<Vec<(usize, usize)>, String> {
        let (out, base, map) = self.lex_synth_batch(texts)?;
        let n = out.token_count();
        let first = self.toks.len();
        let t = &mut self.toks;
        t.kind.extend_from_slice(out.kind());
        t.flags.extend_from_slice(out.flags());
        t.lo.extend(out.lo().iter().map(|&x| x + base));
        t.hi.extend(out.hi().iter().map(|&x| x + base));
        t.aux.extend(out.kind().iter().zip(out.aux()).map(|(&k, &a)| {
            if k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && a != NO_SYM) {
                map[a as usize]
            } else {
                a
            }
        }));
        t.ctx.resize(first + n, 0);
        let mut ranges = Vec::with_capacity(texts.len());
        for (j, &ctx) in ctxs.iter().enumerate().take(texts.len()) {
            let (lo, hi) = (first + out.file_token_start[j] as usize, first + out.file_token_start[j + 1] as usize);
            t.ctx[lo..hi].fill(ctx);
            ranges.push((lo, hi));
        }
        Ok(ranges)
    }

    /// Reads `rel` relative to the directory of the file containing the outermost call site of `tok`
    /// (`expansion_cause`, matching rustc's `source_callsite` for `include!` / `include_str!` / `include_bytes!`).
    pub fn read_relative(&self, tok: usize, rel: &str) -> Result<(PathBuf, Vec<u8>), String> {
        let rel_path = std::path::Path::new(rel);
        let path = if rel_path.is_absolute() {
            rel_path.to_path_buf()
        } else {
            let cause = self.expansion_cause(tok as u32) as usize;
            let f = self
                .file_of_tok(cause)
                .or_else(|| self.file_of_tok(tok))
                .ok_or("the invocation is not in a source file")?;
            let dir = self.files[f].path.parent().ok_or("file without directory")?;
            dir.join(rel_path)
        };
        let bytes = std::fs::read(&path).map_err(|e| format!("couldn't read {}: {e}", path.display()))?;
        Ok((path, bytes))
    }

    /// The token whose position `line!`, `column!` and `file!` report for a call whose path is token `tok`: rustc's
    /// `expansion_cause`. While the token was written by a macro (its context is an expansion's), the walk goes to
    /// the call of that expansion; a token the user wrote, also one passed to a macro as an argument
    /// (`assert_eq!(column!(), 16)` reports `column!`'s own column), ends it, as does a token of an `include!`d file
    /// (lexed in the root context). Bounded by the number of expansions.
    pub fn expansion_cause(&self, tok: u32) -> u32 {
        let mut t = tok;
        for _ in 0..=self.hyg.expn.len() {
            let c = self.toks.ctx.get(t as usize).copied().unwrap_or(0);
            if c == 0 {
                break;
            }
            let e = self.hyg.ctx[c as usize].expn as usize;
            match self.hyg.expn.get(e) {
                Some(x) if (x.call_tok as usize) < self.toks.len() => t = x.call_tok,
                _ => break,
            }
        }
        t
    }

    /// A path as `file!` shows it: relative to the library root when under it; a user or library crate's root file as
    /// it was named on the command line, and its other files under that name's directory (`user_root`, `lib_roots`;
    /// the crate whose root's directory is the longest prefix of the path names it; the lowerer's `Location`s name
    /// them the same way).
    pub fn display_path(&self, p: &std::path::Path) -> String {
        let roots = || self.user_root.iter().chain(self.lib_roots.iter());
        if let Some((_, given)) = roots().find(|(root, _)| p == root) {
            return given.clone();
        }
        let mut best: Option<(usize, String)> = None;
        for (root, given) in roots() {
            let given = std::path::Path::new(given);
            if let (Some(dir), Some(gdir)) = (root.parent(), given.parent())
                && let Ok(rel) = p.strip_prefix(dir)
                && best.as_ref().is_none_or(|b| dir.as_os_str().len() > b.0)
            {
                best = Some((dir.as_os_str().len(), gdir.join(rel).to_string_lossy().to_string()));
            }
        }
        if let Some((_, s)) = best {
            return s;
        }
        let s = p.to_string_lossy().to_string();
        match s.find("/library/") {
            Some(i) => s[i + 1..].to_string(),
            None => s,
        }
    }

    /// `crate::a::b` as `module_path!` gives it: the crate name, then the enclosing inline and file modules.
    pub fn module_path(&self, node: u32) -> String {
        let mut parts = vec![];
        if node == NONE {
            return self.crates[0].name.clone();
        }
        let mut n = self.arena.parent[node as usize];
        while n != NONE {
            if self.arena.kind(n as usize) == k::MOD {
                parts.push(self.sym_text(self.arena.payload[n as usize]));
            }
            n = self.arena.parent[n as usize];
        }
        parts.push(self.crates[self.crate_of(node) as usize].name.clone());
        parts.reverse();
        parts.join("::")
    }
}

/// The `\n` bytes of `text`: 16 bytes a step on NEON when enabled (`Capabilities::has_neon`), scalar otherwise.
pub(crate) fn newlines(text: &[u8]) -> usize {
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let mut n = 0usize;
        let mut chunks = text.chunks_exact(16 * 255);
        let nl = unsafe { vdupq_n_u8(b'\n') };
        for big in chunks.by_ref() {
            // SAFETY: NEON is always present on aarch64; each load reads 16 bytes of `big` (whose length is 16 * 255).
            unsafe {
                let mut acc = vdupq_n_u8(0);
                for k in 0..255 {
                    let v = vld1q_u8(big.as_ptr().add(16 * k));
                    acc = vsubq_u8(acc, vceqq_u8(v, nl));
                }
                n += vaddlvq_u8(acc) as usize;
            }
        }
        let rest = chunks.remainder();
        let mut blocks = rest.chunks_exact(16);
        // SAFETY: as above, for at most 254 blocks of 16 bytes (each lane counts at most 254).
        unsafe {
            let mut acc = vdupq_n_u8(0);
            for b in blocks.by_ref() {
                acc = vsubq_u8(acc, vceqq_u8(vld1q_u8(b.as_ptr()), nl));
            }
            n += vaddlvq_u8(acc) as usize;
        }
        return n + blocks.remainder().iter().filter(|&&b| b == b'\n').count();
    }
    text.iter().filter(|&&b| b == b'\n').count()
}

#[cfg(test)]
mod tests {
    #[test]
    fn newlines_counts_like_the_byte_loop() {
        let mut text = vec![];
        let mut x = 12345u32;
        for len in [0usize, 1, 15, 16, 17, 4079, 4080, 4081, 9000, 70000] {
            text.clear();
            for _ in 0..len {
                x = x.wrapping_mul(1103515245).wrapping_add(12345);
                text.push(if x >> 28 < 3 { b'\n' } else { (x >> 16) as u8 });
            }
            assert_eq!(super::newlines(&text), text.iter().filter(|&&b| b == b'\n').count(), "length {len}");
        }
        let all = vec![b'\n'; 16 * 255 * 3 + 7];
        assert_eq!(super::newlines(&all), all.len());
    }
}
