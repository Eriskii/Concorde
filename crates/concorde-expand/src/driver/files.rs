//! Source files known to the expander: positions (`line!`, `file!`), `include!` and friends, and lexing a file that
//! was not part of the initial load.

use super::*;
use concorde_lex::cpu::CpuLexer;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// Cumulative newline index stride (`2048` bytes per entry): bounds every `line!()` scan to `<= 2047` bytes.
const LINE_BLOCK_SHIFT: usize = 11;
const LINE_BLOCK_BYTES: usize = 1 << LINE_BLOCK_SHIFT;
/// Direct-indexed `src.ext` dedup table for `line!()`/`column!()` integer literals `< 2048`.
const INT_SPAN_CACHE_LEN: usize = 2048;

/// Lazy per-`Expander` location caches for O(1) `file!()`, `line!()`, `column!()`, and `module_path!()` expansion.
/// Never serialized into `FrontSnapshot`; rebuilt lazily on demand with zero cost when no location builtins run.
#[derive(Default)]
pub(crate) struct LocCache {
    /// Fingerprint of `(user_root, lib_roots)` for which `display_paths` and `file_lit_span` were computed.
    roots_hash: u64,
    /// Cached `display_path(&files[f].path)` per file index.
    display_paths: Vec<Option<String>>,
    /// Per file index: cumulative `\n` counts at `0, 2048, 4096, ...` bytes from `files[f].start`.
    line_blocks: Vec<Vec<u32>>,
    /// Per file index: deduplicated `(lo, hi)` span in `src.ext` for quoted `file!()` literal (`(0, 0)` = uncached).
    file_lit_span: Vec<(u32, u32)>,
    /// Per enclosing module key (`enclosing_mod_node`): deduplicated `(lo, hi)` in `src.ext` for `module_path!()`.
    mod_lit_span: concorde_cpu::FxMap<u32, (u32, u32)>,
    /// Direct-indexed `(lo, hi)` in `src.ext` for `0..INT_SPAN_CACHE_LEN` `line!()`/`column!()` literals.
    int_lit_span: Vec<(u32, u32)>,
    /// Reusable scratch buffer for formatting quoted literals in `commit` (zero per-call heap allocations).
    scratch: Vec<u8>,
}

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

    /// `(file_idx, clamped_byte_lo)` for token `tok`, with zero newline scans and zero path cloning.
    #[inline]
    pub(crate) fn locate_tok_file_and_lo(&self, tok: usize) -> Option<(usize, usize)> {
        let lo = self.site_of(*self.toks.lo.get(tok)?);
        if lo >= EXT_BASE || self.files.is_empty() {
            return None;
        }
        let f = self.files.partition_point(|f| f.start <= lo).max(1) - 1;
        Some((f, (lo as usize).min(self.src.base.len())))
    }

    /// `(file_idx, clamped_byte_lo)` for a `line!`/`column!`/`file!` call, following `expansion_cause` with AST
    /// ancestor fallback when a synthetic token has no recorded span.
    pub(crate) fn locate_call_file_and_lo(&self, call: &crate::builtins::Call) -> Option<(usize, usize)> {
        let tok = self.expansion_cause(call.path_tok) as usize;
        if let Some(hit) = self.locate_tok_file_and_lo(tok) {
            return Some(hit);
        }
        let mut n = call.node;
        while n != NONE {
            if let Some(hit) = self.locate_tok_file_and_lo(self.arena.tok_lo[n as usize] as usize) {
                return Some(hit);
            }
            n = self.arena.parent[n as usize];
        }
        None
    }

    /// 1-based line number of byte offset `lo` inside file `f`, using the O(1) `line_blocks` index when built.
    #[inline]
    pub(crate) fn locate_line_at(&self, f: usize, lo: usize) -> u32 {
        let start = self.files[f].start as usize;
        let clamped = lo.max(start);
        if let Some(blocks) = self.loc_cache.line_blocks.get(f)
            && !blocks.is_empty()
        {
            let rel = clamped - start;
            let blk = rel >> LINE_BLOCK_SHIFT;
            if let Some(&base_lines) = blocks.get(blk) {
                let blk_start = start + (blk << LINE_BLOCK_SHIFT);
                return 1 + base_lines + newlines(&self.src.base[blk_start..clamped]) as u32;
            }
        }
        1 + newlines(&self.src.base[start..clamped]) as u32
    }

    /// 1-based column number of byte offset `lo` inside file `f` (reverse scan to `\n` only — zero forward scan).
    #[inline]
    pub(crate) fn locate_col_at(&self, f: usize, lo: usize) -> u32 {
        let start = self.files[f].start as usize;
        let text = &self.src.base[start..lo.max(start)];
        1 + text.iter().rev().take_while(|&&b| b != b'\n').count() as u32
    }

    /// `(file path, line, column)`, 1-based, of the first byte of token `tok`.
    pub fn locate(&self, tok: usize) -> Option<(PathBuf, u32, u32)> {
        let (f, lo) = self.locate_tok_file_and_lo(tok)?;
        let line = self.locate_line_at(f, lo);
        let col = self.locate_col_at(f, lo);
        Some((self.files[f].path.clone(), line, col))
    }

    fn roots_fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
            *h ^= 0xff;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
        if let Some((root, given)) = &self.user_root {
            mix(&mut h, root.as_os_str().as_encoded_bytes());
            mix(&mut h, given.as_bytes());
        }
        h ^= self.lib_roots.len() as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        for (root, given) in &self.lib_roots {
            mix(&mut h, root.as_os_str().as_encoded_bytes());
            mix(&mut h, given.as_bytes());
        }
        h
    }

    /// Ensures cumulative 2 KiB newline tables exist for every loaded file (or only `only_files` when `Some`),
    /// running across `self.pool` when indexing multiple files so `line!()` is O(1) across all rounds.
    pub(crate) fn ensure_line_blocks(&mut self, only_files: Option<&[u32]>) {
        let n_files = self.files.len();
        if self.loc_cache.line_blocks.len() < n_files {
            self.loc_cache.line_blocks.resize_with(n_files, Vec::new);
        }
        let mut todo: Vec<usize> = Vec::new();
        match only_files {
            Some(fs) => {
                for &f in fs {
                    let fi = f as usize;
                    if fi < n_files && self.loc_cache.line_blocks[fi].is_empty() {
                        todo.push(fi);
                    }
                }
                if todo.len() > 1 {
                    todo.sort_unstable();
                    todo.dedup();
                }
            }
            None => {
                for fi in 0..n_files {
                    if self.loc_cache.line_blocks[fi].is_empty() {
                        todo.push(fi);
                    }
                }
            }
        }
        if todo.is_empty() {
            return;
        }
        let base = &self.src.base;
        let files = &self.files;
        let build_one = |fi: usize| -> Vec<u32> {
            let start = (files[fi].start as usize).min(base.len());
            let end = files.get(fi + 1).map_or(base.len(), |nf| (nf.start as usize).min(base.len()));
            let len = end.saturating_sub(start);
            let n_blocks = (len >> LINE_BLOCK_SHIFT) + 1;
            let mut blocks = Vec::with_capacity(n_blocks);
            let mut acc = 0u32;
            blocks.push(0);
            let mut pos = start;
            for _ in 1..n_blocks {
                let next = pos + LINE_BLOCK_BYTES;
                acc += newlines(&base[pos..next]) as u32;
                blocks.push(acc);
                pos = next;
            }
            blocks
        };
        let built: Vec<Vec<u32>> = if todo.len() >= 8 && self.pool.threads() > 1 {
            let mut out: Vec<Vec<u32>> = vec![Vec::new(); todo.len()];
            let ptr = super::jobs::SyncSlotPtr::new(out.as_mut_ptr());
            self.pool.for_each_claimed(todo.len(), 2, |k| {
                // SAFETY: `k` is claimed once and exclusively owns `out[k]`.
                unsafe { ptr.write(k, build_one(todo[k])) };
            });
            out
        } else {
            todo.iter().map(|&fi| build_one(fi)).collect()
        };
        for (fi, blocks) in todo.into_iter().zip(built) {
            self.loc_cache.line_blocks[fi] = blocks;
        }
    }

    /// Invalidates cached `display_path` / `file_lit_span` entries if `user_root` or `lib_roots` changed.
    pub(crate) fn sync_file_root_cache(&mut self) {
        let sig = self.roots_fingerprint();
        if self.loc_cache.roots_hash != sig {
            self.loc_cache.roots_hash = sig;
            self.loc_cache.display_paths.clear();
            self.loc_cache.file_lit_span.clear();
        }
        let n_files = self.files.len();
        if self.loc_cache.display_paths.len() < n_files {
            self.loc_cache.display_paths.resize(n_files, None);
        }
        if self.loc_cache.file_lit_span.len() < n_files {
            self.loc_cache.file_lit_span.resize(n_files, (0, 0));
        }
    }

    /// Cached `display_path` for file `f` (borrows from `loc_cache` when cached; falls back to computing on miss).
    #[inline]
    pub(crate) fn display_path_of(&self, f: usize) -> Cow<'_, str> {
        if let Some(Some(s)) = self.loc_cache.display_paths.get(f) {
            return Cow::Borrowed(s.as_str());
        }
        Cow::Owned(self.display_path(&self.files[f].path))
    }

    /// Deduplicated `(lo, hi)` span in `src.ext` for a `LIT_INT` value (`line!()` / `column!()`).
    #[inline]
    pub(crate) fn intern_int_lit_span(&mut self, n: u32) -> (u32, u32) {
        let idx = n as usize;
        if idx < INT_SPAN_CACHE_LEN {
            if self.loc_cache.int_lit_span.is_empty() {
                self.loc_cache.int_lit_span.resize(INT_SPAN_CACHE_LEN, (0, 0));
            }
            let cached = self.loc_cache.int_lit_span[idx];
            if cached.1 != 0 {
                return cached;
            }
        }
        let mut buf = [0u8; 10];
        let mut i = buf.len();
        let mut v = n;
        loop {
            i -= 1;
            buf[i] = b'0' + (v % 10) as u8;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        let span = self.src.add(&buf[i..]);
        if idx < INT_SPAN_CACHE_LEN {
            self.loc_cache.int_lit_span[idx] = span;
        }
        span
    }

    /// Deduplicated `(lo, hi)` span in `src.ext` for quoted `file!()` of file index `f`.
    #[inline]
    pub(crate) fn intern_file_lit_span(&mut self, f: usize) -> (u32, u32) {
        if let Some(&cached) = self.loc_cache.file_lit_span.get(f)
            && cached.1 != 0
        {
            return cached;
        }
        let disp = if let Some(Some(s)) = self.loc_cache.display_paths.get(f) {
            s.clone()
        } else {
            let s = self.display_path(&self.files[f].path);
            if f < self.loc_cache.display_paths.len() {
                self.loc_cache.display_paths[f] = Some(s.clone());
            }
            s
        };
        let mut buf = std::mem::take(&mut self.loc_cache.scratch);
        buf.clear();
        crate::builtins::push_quoted_str_bytes(disp.as_bytes(), &mut buf);
        let span = self.src.add(&buf);
        self.loc_cache.scratch = buf;
        if f < self.loc_cache.file_lit_span.len() {
            self.loc_cache.file_lit_span[f] = span;
        }
        span
    }

    /// Nearest enclosing `MOD` ancestor (or crate-root `FILE` with `parent == NONE`) identifying `module_path!(node)`.
    #[inline]
    pub(crate) fn enclosing_mod_node(&self, node: u32) -> u32 {
        if node == NONE {
            return NONE;
        }
        let mut n = self.arena.parent[node as usize];
        while n != NONE {
            let p = self.arena.parent[n as usize];
            if self.arena.kind(n as usize) == k::MOD || p == NONE {
                return n;
            }
            n = p;
        }
        NONE
    }

    /// Deduplicated `(lo, hi)` span in `src.ext` for quoted `module_path!()` of module key `mod_key`.
    #[inline]
    pub(crate) fn intern_mod_lit_span(&mut self, mod_key: u32) -> (u32, u32) {
        if let Some(&span) = self.loc_cache.mod_lit_span.get(&mod_key) {
            return span;
        }
        let mut raw = Vec::with_capacity(64);
        if mod_key == NONE {
            raw.extend_from_slice(self.crates[0].name.as_bytes());
        } else {
            let mut syms = [0u32; 16];
            let mut n_inline = 0usize;
            let mut overflow: Vec<u32> = Vec::new();
            let mut n = mod_key;
            while n != NONE {
                if self.arena.kind(n as usize) == k::MOD {
                    let s = self.arena.payload[n as usize];
                    if n_inline < syms.len() {
                        syms[n_inline] = s;
                        n_inline += 1;
                    } else {
                        overflow.push(s);
                    }
                }
                n = self.arena.parent[n as usize];
            }
            raw.extend_from_slice(self.crates[self.crate_of(mod_key) as usize].name.as_bytes());
            let mut push_sym = |s: u32| {
                raw.extend_from_slice(b"::");
                let b = self.syms.text(&self.src, s);
                if std::str::from_utf8(b).is_ok() {
                    raw.extend_from_slice(b);
                } else {
                    raw.extend_from_slice(String::from_utf8_lossy(b).as_bytes());
                }
            };
            for &s in overflow.iter().rev() {
                push_sym(s);
            }
            for &s in syms[..n_inline].iter().rev() {
                push_sym(s);
            }
        }
        let mut buf = std::mem::take(&mut self.loc_cache.scratch);
        buf.clear();
        crate::builtins::push_quoted_str_bytes(&raw, &mut buf);
        let span = self.src.add(&buf);
        self.loc_cache.scratch = buf;
        self.loc_cache.mod_lit_span.insert(mod_key, span);
        span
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
        let out = if bytes.len() >= (64 << 10) && self.pool.threads() > 1 {
            CpuLexer::lex_blocking_on(self.pool, &bytes, &[0, bytes.len() as u32], limits)?
        } else {
            self.lexer_for(bytes.len()).lex_blocking_with(&bytes, &[0, bytes.len() as u32], limits)?
        };
        let base = self.src.base.len() as u32;
        self.src.base.extend_from_slice(&bytes);
        // Local symbol ids (>= the pre-seeded ones) are mapped to global ones by text in place (zero `src.ext` copy).
        let (slo, shi) = (out.sym_lo(), out.sym_hi());
        let mut map: Vec<u32> = (0..out.symbol_count() as u32).collect();
        for id in concorde_lex::sym::FIRST_DYNAMIC as usize..out.symbol_count() {
            map[id] = self.syms.intern_at(&self.src, base + slo[id], base + shi[id]);
        }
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

    /// Lexes a batch of newly loaded source files in one parallel `CpuLexer` pass and appends their bytes to
    /// `self.src.base`, file records to `self.files`, and tokens to `self.toks`. Returns `(lo, hi)` token ranges
    /// for each file in input order.
    pub(crate) fn add_sources_batch(
        &mut self,
        files: Vec<(PathBuf, Vec<u8>)>,
    ) -> Result<Vec<(usize, usize)>, String> {
        if files.is_empty() {
            return Ok(Vec::new());
        }
        let total: usize = files.iter().map(|(_, b)| b.len()).sum();
        let base = self.src.base.len() as u32;
        let mut fs: Vec<u32> = Vec::with_capacity(files.len() + 1);
        fs.push(0u32);
        self.src.base.reserve(total);
        self.files.reserve(files.len());
        let mut cur = 0u32;
        for (path, bytes) in files {
            self.files.push(FileMeta { path, start: base + cur });
            self.src.base.extend_from_slice(&bytes);
            cur = cur.checked_add(bytes.len() as u32).ok_or("source buffer exceeded 4 GiB")?;
            fs.push(cur);
        }
        if total == 0 {
            let first = self.toks.len();
            return Ok(vec![(first, first); fs.len() - 1]);
        }
        let mut limits = concorde_lex::LexLimits::for_source(total);
        limits.token_capacity = (total / 2).max(4096);
        let out = if total >= (16 << 10) && self.pool.threads() > 1 {
            CpuLexer::lex_blocking_on(self.pool, &self.src.base[base as usize..], &fs, limits)?
        } else {
            let lexer = if total < (64 << 10) {
                self.lexer1.get_or_insert_with(|| CpuLexer::new(1))
            } else {
                self.lexer.get_or_insert_with(|| CpuLexer::new(6))
            };
            lexer.lex_blocking_with(&self.src.base[base as usize..], &fs, limits)?
        };
        let end_sym = out.symbol_count();
        let first_dyn = concorde_lex::sym::FIRST_DYNAMIC as usize;
        let mut map: Vec<u32> = (0..end_sym as u32).collect();
        let (slo, shi) = (out.sym_lo(), out.sym_hi());
        let n_dyn = end_sym.saturating_sub(first_dyn);
        self.syms.prepare(&self.src);
        if n_dyn >= 1024 && self.pool.threads() > 1 {
            let unk_cnt = std::sync::atomic::AtomicUsize::new(0);
            let map_ptr = super::jobs::SyncSlotPtr::new(map.as_mut_ptr());
            let syms_ref = &self.syms;
            let src_ref = &self.src;
            let buf_ref = &src_ref.base[base as usize..];
            let n_chunks = n_dyn.div_ceil(256);
            self.pool.for_each_claimed(n_chunks, 0, |c| {
                let lo = first_dyn + c * 256;
                let hi = (lo + 256).min(end_sym);
                let mut local_unk = 0usize;
                for id in lo..hi {
                    let s = &buf_ref[slo[id] as usize..shi[id] as usize];
                    if let Some(gid) = syms_ref.peek(src_ref, s) {
                        // SAFETY: chunk `c` exclusively owns `lo..hi` in `map`.
                        unsafe { map_ptr.write(id, gid) };
                    } else {
                        // SAFETY: chunk `c` exclusively owns `lo..hi` in `map`.
                        unsafe { map_ptr.write(id, u32::MAX) };
                        local_unk += 1;
                    }
                }
                if local_unk > 0 {
                    unk_cnt.fetch_add(local_unk, std::sync::atomic::Ordering::Relaxed);
                }
            });
            if unk_cnt.into_inner() > 0 {
                for id in first_dyn..end_sym {
                    if map[id] == u32::MAX {
                        map[id] = self.syms.intern_at(&self.src, base + slo[id], base + shi[id]);
                    }
                }
            }
        } else {
            for id in first_dyn..end_sym {
                map[id] = self.syms.intern_at(&self.src, base + slo[id], base + shi[id]);
            }
        }
        let n = out.token_count();
        let first = self.toks.len();
        self.toks.reserve(n);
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
        let n_files = fs.len() - 1;
        let mut ranges = Vec::with_capacity(n_files);
        for j in 0..n_files {
            ranges.push((first + out.file_token_start[j] as usize, first + out.file_token_start[j + 1] as usize));
        }
        Ok(ranges)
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
        let end_sym = out.symbol_count();
        let first_dyn = concorde_lex::sym::FIRST_DYNAMIC as usize;
        let mut map: Vec<u32> = (0..end_sym as u32).collect();
        let (slo, shi) = (out.sym_lo(), out.sym_hi());
        let n_dyn = end_sym.saturating_sub(first_dyn);
        if n_dyn >= 1024 && self.pool.threads() > 1 {
            self.syms.prepare(&self.src);
            let unk_cnt = std::sync::atomic::AtomicUsize::new(0);
            let map_ptr = super::jobs::SyncSlotPtr::new(map.as_mut_ptr());
            let syms_ref = &self.syms;
            let src_ref = &self.src;
            let n_chunks = n_dyn.div_ceil(256);
            self.pool.for_each_claimed(n_chunks, 0, |c| {
                let lo = first_dyn + c * 256;
                let hi = (lo + 256).min(end_sym);
                let mut local_unk = 0usize;
                for id in lo..hi {
                    let s = &bytes[slo[id] as usize..shi[id] as usize];
                    if let Some(gid) = syms_ref.peek(src_ref, s) {
                        // SAFETY: chunk `c` exclusively owns `lo..hi` in `map`.
                        unsafe { map_ptr.write(id, gid) };
                    } else {
                        // SAFETY: chunk `c` exclusively owns `lo..hi` in `map`.
                        unsafe { map_ptr.write(id, u32::MAX) };
                        local_unk += 1;
                    }
                }
                if local_unk > 0 {
                    unk_cnt.fetch_add(local_unk, std::sync::atomic::Ordering::Relaxed);
                }
            });
            if unk_cnt.into_inner() > 0 {
                for id in first_dyn..end_sym {
                    if map[id] == u32::MAX {
                        map[id] = self.syms.intern_at(&self.src, base + slo[id], base + shi[id]);
                    }
                }
            }
        } else {
            for id in first_dyn..end_sym {
                map[id] = self.syms.intern_at(&self.src, base + slo[id], base + shi[id]);
            }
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
    pub fn display_path(&self, p: &Path) -> String {
        let roots = || self.user_root.iter().chain(self.lib_roots.iter());
        if let Some((_, given)) = roots().find(|(root, _)| p == root) {
            return given.clone();
        }
        let mut best: Option<(usize, &Path, &Path)> = None;
        for (root, given) in roots() {
            let given = Path::new(given);
            if let (Some(dir), Some(gdir)) = (root.parent(), given.parent())
                && best.as_ref().is_none_or(|b| dir.as_os_str().len() > b.0)
                && let Ok(rel) = p.strip_prefix(dir)
            {
                best = Some((dir.as_os_str().len(), gdir, rel));
            }
        }
        if let Some((_, gdir, rel)) = best {
            return gdir.join(rel).to_string_lossy().into_owned();
        }
        let s = p.to_string_lossy();
        match s.find("/library/") {
            Some(i) => s[i + 1..].to_string(),
            None => s.into_owned(),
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
